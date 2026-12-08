"""duration_igp_compare.py

Compare AutoFloods flood duration (recomputed with the IGP window by duration_igp_window.py) with the IGP
pipeline's duration COGs (edge-flood-crop-impact, 25_flood_duration.py, v1 = 15 Jul to 31 Oct) for one year,
on a shared 30 m EPSG:32645 grid clipped to Bihar.

Mosaic rule (both products): tiles are pasted with nearest resampling, first valid pixel wins where tiles
overlap. Values are flooded days (band 1 / day_scale); nodata where no valid date. Pixels outside Bihar are
ignored. Statistics per year:
  share_ge{1,7,14,30,60}: % of Bihar pixels valid in that product with flooded days >= threshold
  agree_ge{k}: % of pixels valid in both products where both are >= k or both are < k
  mad_days: mean |AF - IGP| over pixels valid in both and flooded (> 0 days) in either
Writes <out>/compare/stats_<year>.json and <out>/compare/maps_<year>.npz (300 m means for the figure).

usage: duration_igp_compare.py <af_dur_dir> <igp_raster_root> <igp_tiles_gpkg> <state_gpkg> <out_dir> <year>
"""
import glob
import json
import os
import sys
import time

import geopandas as gpd
import numpy as np
import rasterio
from rasterio.features import geometry_mask
from rasterio.transform import from_origin
from rasterio.warp import Resampling, reproject

CRS = 'EPSG:32645'
RES = 30.0
THRESHOLDS = (1, 7, 14, 30, 60)
NODATA = 65535
COARSE = 10   # 300 m figure cells


def bihar(state_gpkg):
    st = gpd.read_file(state_gpkg)
    return st[st.State_Name.str.strip() == 'Bihar'].to_crs(CRS)


def grid_for(bounds):
    xmin, ymin, xmax, ymax = bounds
    xmin, ymax = np.floor(xmin / RES) * RES, np.ceil(ymax / RES) * RES
    w, h = int(np.ceil((xmax - xmin) / RES)), int(np.ceil((ymax - ymin) / RES))
    return from_origin(xmin, ymax, RES, RES), w, h


def mosaic(paths, tf, w, h):
    """Flooded days (float32, NaN = nodata) on the grid; first valid pixel wins."""
    out = np.full((h, w), np.nan, np.float32)
    used = 0
    for p in paths:
        with rasterio.open(p) as s:
            fd = s.read(1)
            scale = float(s.tags().get('day_scale', 2))
            src = np.where(fd == NODATA, np.nan, fd / scale).astype(np.float32)
            dst = np.full((h, w), np.nan, np.float32)
            reproject(src, dst, src_transform=s.transform, src_crs=s.crs, src_nodata=np.nan, dst_transform=tf,
                      dst_crs=CRS, dst_nodata=np.nan, resampling=Resampling.nearest, init_dest_nodata=True)
        fill = np.isnan(out) & ~np.isnan(dst)
        out[fill] = dst[fill]
        used += 1
    return out, used


def coarse_mean(a, inside):
    h, w = a.shape
    H, W = h // COARSE, w // COARSE
    v = np.where(inside, a, np.nan)[:H * COARSE, :W * COARSE].reshape(H, COARSE, W, COARSE)
    with np.errstate(all='ignore'):
        return np.nanmean(v, axis=(1, 3)).astype(np.float32)


def main():
    af_dir, igp_root, igp_gpkg, state_gpkg, out_dir, year = sys.argv[1:7]
    year = int(year)
    t0 = time.time()
    bh = bihar(state_gpkg)
    tf, w, h = grid_for(bh.total_bounds)
    inside = ~geometry_mask(bh.geometry, (h, w), tf, invert=False)
    print(f'{year}: grid {w}x{h} at {RES:.0f} m, Bihar pixels {int(inside.sum()):,}', flush=True)
    af_paths = sorted(glob.glob(os.path.join(af_dir, str(year), f'duration_*_{year}_{year}0715-{year}1031.tif')))
    tiles = gpd.read_file(igp_gpkg, ignore_geometry=True)
    tiles = tiles[tiles.touches_bihar.astype(str).isin(['1', 'True', 'true'])].tile_id.astype(str)
    igp_paths = [os.path.join(igp_root, str(year), f'261119_flood_duration_{t}_{year}0715-{year}1031_30m_v1.tif') for t in sorted(tiles)]
    missing = [p for p in igp_paths if not os.path.exists(p)]
    igp_paths = [p for p in igp_paths if os.path.exists(p)]
    AF, n_af = mosaic(af_paths, tf, w, h)
    IGP, n_igp = mosaic(igp_paths, tf, w, h)
    print(f'{year}: AF tiles {n_af}, IGP tiles {n_igp} (missing {len(missing)}), mosaics in {time.time() - t0:.0f} s', flush=True)
    vaf, vigp = inside & ~np.isnan(AF), inside & ~np.isnan(IGP)
    both = vaf & vigp
    stats = dict(year=year, af_tiles=n_af, igp_tiles=n_igp, igp_missing=[os.path.basename(p) for p in missing],
                 bihar_pixels=int(inside.sum()), af_valid_pct=round(100 * vaf.sum() / inside.sum(), 2),
                 igp_valid_pct=round(100 * vigp.sum() / inside.sum(), 2), both_valid_pct=round(100 * both.sum() / inside.sum(), 2))
    for k in THRESHOLDS:
        a, g = AF >= k, IGP >= k
        stats[f'af_share_ge{k}_pct'] = round(100 * float((a & vaf).sum()) / vaf.sum(), 3)
        stats[f'igp_share_ge{k}_pct'] = round(100 * float((g & vigp).sum()) / vigp.sum(), 3)
        stats[f'agree_ge{k}_pct'] = round(100 * float(((a == g) & both).sum()) / both.sum(), 3)
        stats[f'both_ge{k}_pct'] = round(100 * float((a & g & both).sum()) / both.sum(), 3)
        stats[f'af_only_ge{k}_pct'] = round(100 * float((a & ~g & both).sum()) / both.sum(), 3)
        stats[f'igp_only_ge{k}_pct'] = round(100 * float((~a & g & both).sum()) / both.sum(), 3)
    either = both & ((AF > 0) | (IGP > 0))
    diff = AF - IGP
    stats['flooded_either_pct'] = round(100 * either.sum() / both.sum(), 3)
    stats['mad_days_flooded_either'] = round(float(np.abs(diff[either]).mean()), 3)
    stats['mean_diff_days_flooded_either'] = round(float(diff[either].mean()), 3)
    stats['af_mean_days_valid'] = round(float(AF[vaf].mean()), 4)
    stats['igp_mean_days_valid'] = round(float(IGP[vigp].mean()), 4)
    os.makedirs(os.path.join(out_dir, 'compare'), exist_ok=True)
    with open(os.path.join(out_dir, 'compare', f'stats_{year}.json'), 'w') as fh:
        json.dump(stats, fh, indent=1)
    np.savez_compressed(os.path.join(out_dir, 'compare', f'maps_{year}.npz'), af=coarse_mean(AF, inside), igp=coarse_mean(IGP, inside),
                        diff=coarse_mean(np.where(both, diff, np.nan), inside), transform=np.array(tf.to_gdal()), coarse=COARSE)
    print(f'{year}: done in {time.time() - t0:.0f} s; ' + ', '.join(f'{k}={v}' for k, v in stats.items() if 'ge1_' in k or 'mad' in k), flush=True)


if __name__ == '__main__':
    main()
