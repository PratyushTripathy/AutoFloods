"""duration_state_mosaic.py: one state-wide flood-duration mosaic GeoTIFF (COG) per year from a campaign
record's per-tile duration rasters, so maps can be redrawn later without touching the tiles.

Grid: 30 m, the grid's dominant UTM zone (EPSG of the most tiles), covering the state polygon's bounding
box, origin snapped to 30 m. Overlap rule: tiles are warped with nearest resampling in sorted tile order and
the FIRST valid pixel wins (the same rule duration_igp_compare.py, seam_check.py, campaign_report.py and
duration_state_figure.py use). Pixels outside the state polygon are nodata.
Bands (uint16, nodata 65535): 1 flood_days x day_scale (2 = half days, as in the tiles), 2 n_valid_dates.
Verification per year: file opens, its bounds contain the polygon bounds, and the share of state pixels with
>= 1 day is printed for comparison with the campaign report.
usage: duration_state_mosaic.py <record_dir> <grid_gpkg> <state_gpkg> <state_name> <y0-y1> <out_dir>
"""
import glob
import json
import os
import sys

import geopandas as gpd
import numpy as np
import rasterio
from rasterio.features import geometry_mask
from rasterio.transform import from_origin
from rasterio.warp import Resampling, reproject

NODATA = 65535
RES = 30.0


def main():
    rec, grid_gpkg, state_gpkg, state, years, out_dir = sys.argv[1:7]
    y0, y1 = map(int, years.split('-')); years = list(range(y0, y1 + 1))
    os.makedirs(out_dir, exist_ok=True)
    epsg = int(gpd.read_file(grid_gpkg, ignore_geometry=True).epsg.astype(int).mode().iloc[0]); crs = f'EPSG:{epsg}'
    st = gpd.read_file(state_gpkg); poly = st[st.State_Name.str.strip() == state].to_crs(crs)
    xmin, ymin, xmax, ymax = poly.total_bounds
    xmin, ymax = np.floor(xmin / RES) * RES, np.ceil(ymax / RES) * RES
    w, h = int(np.ceil((xmax - xmin) / RES)), int(np.ceil((ymax - ymin) / RES)); tf = from_origin(xmin, ymax, RES, RES)
    inside = ~geometry_mask(poly.geometry, (h, w), tf, invert=False)
    summary = {'crs': crs, 'res_m': RES, 'width': w, 'height': h, 'state_pixels': int(inside.sum()),
               'overlap_rule': 'first valid tile wins, tiles in sorted order, nearest resampling', 'years': {}}
    for y in years:
        FD = np.full((h, w), NODATA, np.uint16); NV = np.full((h, w), NODATA, np.uint16)
        tiles = sorted(glob.glob(os.path.join(rec, str(y), 'tile*', f'duration_*_{y}.tif')))
        scales = set()
        for p in tiles:
            with rasterio.open(p) as s:
                scales.add(s.tags().get('day_scale', '2'))
                for band, dst_arr in ((1, FD), (5, NV)):
                    a = s.read(band)
                    d = np.full((h, w), NODATA, np.uint16)
                    reproject(a, d, src_transform=s.transform, src_crs=s.crs, src_nodata=NODATA, dst_transform=tf, dst_crs=crs,
                              dst_nodata=NODATA, resampling=Resampling.nearest, init_dest_nodata=True)
                    fill = (dst_arr == NODATA) & (d != NODATA)
                    dst_arr[fill] = d[fill]
        FD[~inside] = NODATA; NV[~inside] = NODATA
        assert scales == {'2'}, scales
        out = os.path.join(out_dir, f'{state.lower()}_flood_duration_{y}_30m.tif')
        profile = dict(driver='COG', dtype='uint16', count=2, width=w, height=h, crs=crs, transform=tf, nodata=NODATA,
                       compress='DEFLATE', predictor=2, overview_resampling='nearest')
        with rasterio.open(out, 'w', **profile) as dst:
            dst.write(FD, 1); dst.set_band_description(1, 'flood_days (days x 2)')
            dst.write(NV, 2); dst.set_band_description(2, 'n_valid_dates')
            dst.update_tags(day_scale='2', year=str(y), state=state, source_record=rec, n_tiles=str(len(tiles)),
                            overlap_rule=summary['overlap_rule'], nodata_rule='65535 outside the state or where no tile has a valid date')
        # verify
        with rasterio.open(out) as s:
            fd = s.read(1); b = s.bounds
            covers = b.left <= poly.total_bounds[0] and b.bottom <= poly.total_bounds[1] and b.right >= poly.total_bounds[2] and b.top >= poly.total_bounds[3]
            valid = inside & (fd != NODATA)
            share = {k: round(100 * float((fd[valid] / 2.0 >= k).mean()), 2) for k in (1, 7, 14, 30, 60)}
            gaps = int((inside & (fd == NODATA)).sum())
        summary['years'][y] = dict(path=out, size_mb=round(os.path.getsize(out) / 1e6, 1), n_tiles=len(tiles), covers_state_bounds=bool(covers),
                                   valid_pct=round(100 * valid.sum() / inside.sum(), 3), nodata_inside_px=gaps, share_ge_days_pct=share)
        print(y, json.dumps(summary['years'][y]), flush=True)
    json.dump(summary, open(os.path.join(out_dir, 'mosaic_summary.json'), 'w'), indent=1)
    print('total MB', round(sum(v['size_mb'] for v in summary['years'].values()), 1))


if __name__ == '__main__':
    main()
