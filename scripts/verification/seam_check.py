"""seam_check.py

Within-product seam check for a tiled AutoFloods record (read only): are there nodata gaps between
neighbouring tiles inside the AOI, and how much do neighbouring tiles disagree where they overlap?

For one year: every tile's duration raster (band 1 flooded days, band 5 n_valid_dates) and one shared
date's class raster are warped (nearest) onto one 30 m grid in `crs` clipped to the state polygon. Per
pixel we count the tiles that cover it with a valid value, so gaps = state pixels with 0 valid tiles,
split into "no tile raster at all" vs "covered by a raster but nodata in every one". In overlap zones
(>= 2 valid tiles) we report, per neighbouring tile pair, the share of pixels where the two values differ
(duration: |diff| >= 1 day; date raster: class differs) alongside the symmetric difference of the two
tiles' date lists. Also finds the worst 2 km x 2 km seam window and dumps the arrays for a figure.

usage: seam_check.py <record_dir> <year> <date YYYYMMDD> <grid_gpkg> <state_gpkg> <out_dir>
"""
import glob
import itertools
import json
import os
import re
import sys
import time

import geopandas as gpd
import numpy as np
import pandas as pd
import rasterio
from rasterio.features import geometry_mask
from rasterio.transform import from_origin
from rasterio.warp import Resampling, reproject
from shapely.geometry import box

CRS = 'EPSG:32645'
RES = 30.0


def warp(path, band, tf, w, h, nodata_src, dtype=np.float32, fill=np.nan):
    with rasterio.open(path) as s:
        a = s.read(band).astype(np.float32)
        a = np.where(a == nodata_src, np.nan, a)
        dst = np.full((h, w), np.nan, np.float32)
        reproject(a, dst, src_transform=s.transform, src_crs=s.crs, src_nodata=np.nan, dst_transform=tf, dst_crs=CRS,
                  dst_nodata=np.nan, resampling=Resampling.nearest, init_dest_nodata=True)
        bounds = s.bounds, s.crs
    return dst, bounds


def main():
    record, year, date, grid_gpkg, state_gpkg, out_dir = sys.argv[1:7]
    year = int(year)
    os.makedirs(out_dir, exist_ok=True)
    t0 = time.time()
    st = gpd.read_file(state_gpkg)
    bh = st[st.State_Name.str.strip() == 'Bihar'].to_crs(CRS)
    xmin, ymin, xmax, ymax = bh.total_bounds
    xmin, ymax = np.floor(xmin / RES) * RES, np.ceil(ymax / RES) * RES
    w, h = int(np.ceil((xmax - xmin) / RES)), int(np.ceil((ymax - ymin) / RES))
    tf = from_origin(xmin, ymax, RES, RES)
    inside = ~geometry_mask(bh.geometry, (h, w), tf, invert=False)
    tiles = sorted(int(d[4:]) for d in os.listdir(os.path.join(record, str(year))) if d.startswith('tile'))
    grid = gpd.read_file(grid_gpkg)
    grid = grid[grid.ID.astype(int).isin(tiles)].copy()
    grid['ID'] = grid.ID.astype(int)
    grid_m = grid.to_crs(CRS).set_index('ID')
    print(f'grid {w}x{h}, Bihar pixels {inside.sum():,}, tiles {len(tiles)}', flush=True)

    # --- per tile layers on the common grid ---
    dur, nvd, cls, footprint, dates = {}, {}, {}, {}, {}
    for t in tiles:
        p = os.path.join(record, str(year), f'tile{t}', f'duration_{t}_{year}.tif')
        dur[t], (b, crs) = warp(p, 1, tf, w, h, 65535)
        dur[t] = dur[t] / 2.0
        nvd[t], _ = warp(p, 5, tf, w, h, 65535)
        fp = np.zeros((h, w), bool)   # raster rectangle footprint on the common grid
        src = np.ones((int((b.top - b.bottom) / RES), int((b.right - b.left) / RES)), np.float32)
        d = np.full((h, w), np.nan, np.float32)
        reproject(src, d, src_transform=rasterio.transform.from_origin(b.left, b.top, RES, RES), src_crs=crs, src_nodata=np.nan,
                  dst_transform=tf, dst_crs=CRS, dst_nodata=np.nan, resampling=Resampling.nearest, init_dest_nodata=True)
        footprint[t] = ~np.isnan(d)
        csv = pd.read_csv(os.path.join(record, str(year), f'tile{t}', 'flood_raster', f'dates_{t}.csv'))
        dates[t] = set(csv.query("status == 'ok'").date.astype(str))
        fp_date = glob.glob(os.path.join(record, str(year), f'tile{t}', 'flood_raster', f'floodextent_*_{date}.tif'))
        if fp_date:
            cls[t], _ = warp(fp_date[0], 1, tf, w, h, 255)
        print(f'tile {t}: warped in {time.time() - t0:.0f} s, dates {len(dates[t])}, has {date}: {bool(fp_date)}', flush=True)

    # --- coverage and gaps ---
    n_valid = sum((~np.isnan(dur[t])).astype(np.uint8) for t in tiles)
    n_fp = sum(footprint[t].astype(np.uint8) for t in tiles)
    gap_no_raster = inside & (n_fp == 0)
    gap_nodata = inside & (n_fp > 0) & (n_valid == 0)
    res = dict(year=year, date=date, bihar_pixels=int(inside.sum()), tiles=tiles,
               gap_no_raster_px=int(gap_no_raster.sum()), gap_nodata_in_all_covering_px=int(gap_nodata.sum()),
               covered_by_1=int((inside & (n_valid == 1)).sum()), covered_by_2=int((inside & (n_valid == 2)).sum()),
               covered_by_3plus=int((inside & (n_valid >= 3)).sum()))
    # where are the nodata-in-all pixels: nearest tile and whether in an overlap footprint
    if gap_nodata.any():
        ys, xs = np.nonzero(gap_nodata)
        px = xmin + xs * RES, ymax - ys * RES
        res['gap_nodata_bbox_utm45'] = [float(px[0].min()), float(px[1].min()), float(px[0].max()), float(px[1].max())]
        res['gap_nodata_in_overlap_footprint_px'] = int((gap_nodata & (n_fp >= 2)).sum())
        res['gap_nodata_by_tile_footprint'] = {str(t): int((gap_nodata & footprint[t]).sum()) for t in tiles if (gap_nodata & footprint[t]).any()}
    # --- pairwise disagreement in overlaps ---
    pairs = []
    worst = None
    for a, b in itertools.combinations(tiles, 2):
        both = inside & ~np.isnan(dur[a]) & ~np.isnan(dur[b])
        n = int(both.sum())
        if n < 100:
            continue
        diff = np.abs(dur[a][both] - dur[b][both])
        row = dict(a=a, b=b, overlap_px=n, dur_disagree_ge1day_pct=round(100 * float((diff >= 1).mean()), 3),
                   dur_mad_days=round(float(diff.mean()), 3),
                   nvalid_mean_a=round(float(np.nanmean(nvd[a][both])), 2), nvalid_mean_b=round(float(np.nanmean(nvd[b][both])), 2),
                   dates_a=len(dates[a]), dates_b=len(dates[b]), dates_symdiff=len(dates[a] ^ dates[b]),
                   dates_only_a=sorted(dates[a] - dates[b]), dates_only_b=sorted(dates[b] - dates[a]))
        if a in cls and b in cls:
            cb = both & ~np.isnan(cls[a]) & ~np.isnan(cls[b])
            if cb.sum() > 100:
                row['date_px'] = int(cb.sum())
                row['date_class_disagree_pct'] = round(100 * float((cls[a][cb] != cls[b][cb]).mean()), 3)
                row['date_flood_disagree_pct'] = round(100 * float(((cls[a][cb] == 1) != (cls[b][cb] == 1)).mean()), 3)
        pairs.append(row)
        # worst seam: 2 km window with the most |diff| >= 1 day pixels
        if (diff >= 1).sum() > 0:
            dm = np.zeros((h, w), bool); dm[both] = diff >= 1
            ys, xs = np.nonzero(dm)
            # coarse 2 km bins
            by, bx = ys // 67, xs // 67
            idx = by * 100000 + bx
            u, c = np.unique(idx, return_counts=True)
            k = c.argmax()
            if worst is None or c[k] > worst['count']:
                worst = dict(count=int(c[k]), a=a, b=b, row0=int(u[k] // 100000 * 67), col0=int(u[k] % 100000 * 67))
    res['pairs'] = sorted(pairs, key=lambda r: -r['dur_disagree_ge1day_pct'])
    res['worst_seam'] = worst
    with open(os.path.join(out_dir, f'seam_stats_{year}.json'), 'w') as fh:
        json.dump(res, fh, indent=1)
    # --- arrays for the figure: 12 km window around the worst seam ---
    if worst:
        r0, c0 = max(worst['row0'] - 200, 0), max(worst['col0'] - 200, 0)
        sl = (slice(r0, r0 + 400), slice(c0, c0 + 400))
        a, b = worst['a'], worst['b']
        np.savez_compressed(os.path.join(out_dir, f'worst_seam_{year}.npz'), dur_a=dur[a][sl], dur_b=dur[b][sl], n_valid=n_valid[sl],
                            inside=inside[sl], cls_a=cls.get(a, np.full((h, w), np.nan))[sl], cls_b=cls.get(b, np.full((h, w), np.nan))[sl],
                            origin=np.array([xmin + c0 * RES, ymax - r0 * RES]), a=a, b=b)
    np.savez_compressed(os.path.join(out_dir, f'coverage_{year}.npz'), n_valid=n_valid[::10, ::10], n_fp=n_fp[::10, ::10], inside=inside[::10, ::10])
    print(json.dumps({k: v for k, v in res.items() if k != 'pairs'}, indent=1), flush=True)
    for r in res['pairs'][:12]:
        print({k: v for k, v in r.items() if not k.startswith('dates_only')}, flush=True)
    print(f'done in {time.time() - t0:.0f} s', flush=True)


if __name__ == '__main__':
    main()
