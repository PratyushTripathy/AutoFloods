"""duration_igp_window.py

Recompute AutoFloods flood duration for every tile-year of a campaign record with the IGP window
(15 Jul to 31 Oct) so it can be compared with edge-flood-crop-impact's duration COGs. The record's own
duration_<tile>_<year>.tif (campaign postprocess, window 1 Jul to 31 Oct) is read-only here; outputs go to a
separate folder. Same algorithm and parameters as IGP's 25_flood_duration.py: flooded = class 1 (both bands),
gap_tol 1, min_episode_length 1, day_scale 2, only per-date rasters dated >= 15 Jul (IGP's list_dates rule).

usage: duration_igp_window.py <record_dir> <out_dir> <year> [workers]
"""
import datetime as dt
import glob
import os
import re
import sys
import time
from concurrent.futures import ProcessPoolExecutor

from autofloods.postprocessing.duration import flood_duration

START_MMDD, END_MMDD = (7, 15), (10, 31)


def one(args):
    record, out_dir, year, tile = args
    ws, we = dt.date(year, *START_MMDD), dt.date(year, *END_MMDD)
    paths = {}
    for p in glob.glob(os.path.join(record, str(year), f'tile{tile}', 'flood_raster', 'floodextent_*.tif')):
        d = dt.datetime.strptime(re.search(r'_(\d{8})\.tif$', p).group(1), '%Y%m%d').date()
        if ws <= d <= we:
            paths[d] = p
    out = os.path.join(out_dir, str(year), f'duration_{tile}_{year}_{year}0715-{year}1031.tif')
    if os.path.exists(out):
        return tile, len(paths), 'exists'
    if not paths:
        return tile, 0, 'no dates'
    t0 = time.time()
    flood_duration(paths, ws, we, out, flood_classes=(1,), gap_tol=1, min_episode_length=1, day_scale=2)
    return tile, len(paths), f'{time.time() - t0:.0f}s'


def main():
    record, out_dir, year = sys.argv[1], sys.argv[2], int(sys.argv[3])
    workers = int(sys.argv[4]) if len(sys.argv) > 4 else 4
    tiles = sorted(int(d[4:]) for d in os.listdir(os.path.join(record, str(year))) if d.startswith('tile'))
    os.makedirs(os.path.join(out_dir, str(year)), exist_ok=True)
    with ProcessPoolExecutor(workers) as ex:
        for tile, n, msg in ex.map(one, [(record, out_dir, year, t) for t in tiles]):
            print(f'{year} tile {tile}: {n} dates in window, {msg}', flush=True)


if __name__ == '__main__':
    main()
