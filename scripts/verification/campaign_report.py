"""campaign_report.py: timing, storage and completeness report for a finished campaign record.
usage: campaign_report.py <record_dir> <grid_gpkg> <state_gpkg> <state_name> <years e.g. 2017-2025> <out_json>
Timing from the campaign ledger (started/finished per tile-year) and sacct for the wave array jobs
(Submit/Start/End, MaxRSS, TotalCPU). Storage via du per component. Gap check: every tile-year's duration
raster warped onto a 30 m grid clipped to the state; a gap is a state pixel valid in no tile."""
import datetime as dt
import glob
import json
import os
import subprocess
import sys

import geopandas as gpd
import numpy as np
import rasterio
from rasterio.features import geometry_mask
from rasterio.transform import from_origin
from rasterio.warp import Resampling, reproject


def du(path):
    return int(subprocess.run(['du', '-sb', path], capture_output=True, text=True).stdout.split()[0]) if os.path.exists(path) else 0


def main():
    rec, grid_gpkg, state_gpkg, state, years, out_json = sys.argv[1:7]
    y0, y1 = map(int, years.split('-')); years = list(range(y0, y1 + 1))
    led = [json.load(open(p)) for p in glob.glob(os.path.join(rec, 'campaign', 'ledger', '*.json'))]
    run_s = [r['finished'] - r['started'] for r in led if r.get('finished') and r.get('started')]
    rep = dict(record=rec, tile_years_in_ledger=len(led),
               ledger_status={s: sum(1 for r in led if r.get('status') == s) for s in {r.get('status') for r in led}},
               tile_year_seconds=dict(n=len(run_s), min=round(min(run_s)), median=round(float(np.median(run_s))), max=round(max(run_s)), sum_hours=round(sum(run_s) / 3600, 2)))
    # sacct for every wave array job
    jobs = []
    for sb in glob.glob(os.path.join(rec, 'campaign', 'wave_*.sbatch')):
        name = os.path.basename(sb)[:-7]
        out = subprocess.run(['sacct', '--name', 'af_' + name, '-X', '-n', '-P', '-o', 'JobID,State,Submit,Start,End,Elapsed,MaxRSS,TotalCPU,AllocCPUS,NCPUS'], capture_output=True, text=True).stdout
        for line in out.strip().splitlines():
            f = line.split('|')
            if len(f) < 10 or not f[3] or f[3] in ('Unknown', 'None'):
                continue
            jobs.append(dict(wave=name, job=f[0], state=f[1], submit=f[2], start=f[3], end=f[4], elapsed=f[5], maxrss=f[6], totalcpu=f[7], cpus=int(f[8] or 0)))
    # MaxRSS lives on the step line; fetch per job
    for j in jobs:
        o = subprocess.run(['sacct', '-j', j['job'], '-n', '-P', '-o', 'MaxRSS,TotalCPU'], capture_output=True, text=True).stdout.strip().splitlines()
        rss = [l.split('|')[0] for l in o if l.split('|')[0]]
        def to_mb(s):
            s = s.strip(); 
            return float(s[:-1]) / 1024 if s.endswith('K') else float(s[:-1]) if s.endswith('M') else float(s[:-1]) * 1024 if s.endswith('G') else 0.0
        j['maxrss_mb'] = max((to_mb(r) for r in rss), default=0.0)
        cpu = [l.split('|')[1] for l in o if len(l.split('|')) > 1 and l.split('|')[1]]
        def to_s(t):
            d, _, hms = t.rpartition('-'); parts = hms.split(':')
            h, m, s = (['0'] * (3 - len(parts)) + parts)   # sacct prints MM:SS.mmm under an hour
            return (int(d) * 86400 if d else 0) + int(h) * 3600 + int(m) * 60 + float(s)
        j['totalcpu_s'] = max((to_s(c) for c in cpu), default=0.0)
    P = lambda s: dt.datetime.fromisoformat(s)
    if jobs:
        waits = [(P(j['start']) - P(j['submit'])).total_seconds() for j in jobs]
        runs = [(P(j['end']) - P(j['start'])).total_seconds() for j in jobs if j['end'] not in ('Unknown', '')]
        t0 = min(P(j['submit']) for j in jobs); t1 = max(P(j['end']) for j in jobs if j['end'] not in ('Unknown', ''))
        # max concurrency
        ev = sorted([(P(j['start']), 1) for j in jobs] + [(P(j['end']), -1) for j in jobs if j['end'] not in ('Unknown', '')])
        cur = mx = 0
        for _, d in ev:
            cur += d; mx = max(mx, cur)
        rep['slurm'] = dict(n_jobs=len(jobs), states={s: sum(1 for j in jobs if j['state'].startswith(s)) for s in {j['state'].split()[0] for j in jobs}},
                            wall_clock_submit_to_last_end_min=round((t1 - t0).total_seconds() / 60, 1),
                            queue_wait_s=dict(min=round(min(waits)), median=round(float(np.median(waits))), max=round(max(waits)), sum_min=round(sum(waits) / 60, 1)),
                            run_s=dict(min=round(min(runs)), median=round(float(np.median(runs))), max=round(max(runs)), sum_hours=round(sum(runs) / 3600, 2)),
                            max_running_at_once=mx, cpu_hours_allocated=round(sum((P(j['end']) - P(j['start'])).total_seconds() * j['cpus'] for j in jobs if j['end'] not in ('Unknown', '')) / 3600, 1),
                            cpu_hours_used_totalcpu=round(sum(j['totalcpu_s'] for j in jobs) / 3600, 1),
                            maxrss_mb=dict(min=round(min(j['maxrss_mb'] for j in jobs)), median=round(float(np.median([j['maxrss_mb'] for j in jobs]))), max=round(max(j['maxrss_mb'] for j in jobs))))
    # storage
    comp = {'scene_cache': 0, 'per_date_maps': 0, 'duration': 0, 'baselines': 0, 'monthly_and_other': 0}
    for y in years:
        for td in glob.glob(os.path.join(rec, str(y), 'tile*')):
            comp['scene_cache'] += du(os.path.join(td, 'dry_scenes_cache')) + du(os.path.join(td, 'wet_scenes_cache'))
            fr = os.path.join(td, 'flood_raster')
            comp['per_date_maps'] += sum(du(p) for p in glob.glob(os.path.join(fr, 'floodextent_*_*.tif')) if 'stacked' not in p)
            comp['duration'] += sum(du(p) for p in glob.glob(os.path.join(td, 'duration_*.tif')))
            comp['baselines'] += du(os.path.join(td, 'mean_std'))
    comp['slope'] = du(os.path.join(rec, 'slope')); comp['logs_campaign'] = du(os.path.join(rec, 'campaign')); comp['total'] = du(rec)
    comp['monthly_and_other'] = comp['total'] - sum(v for k, v in comp.items() if k not in ('total', 'monthly_and_other'))
    rep['storage_gb'] = {k: round(v / 1e9, 2) for k, v in comp.items()}
    # prep json dry counts, completeness
    preps = [json.load(open(p)) for y in years for p in glob.glob(os.path.join(rec, str(y), 'tile*', 'prep_*.json'))]
    nd = [p.get('n_dry_dates') for p in preps]
    rep['prep'] = dict(n=len(preps), n_dry_dates_min=min(nd), n_dry_dates_median=float(np.median(nd)), n_dry_dates_max=max(nd),
                       n_dry_at_fallback_3=sum(1 for v in nd if v == 3), status_counts={s: sum(1 for p in preps if str(p.get('status', '')).split(':')[0] == s) for s in {str(p.get('status', '')).split(':')[0] for p in preps}},
                       n_wet_dates_median=float(np.median([p.get('n_wet_dates', 0) for p in preps])), dates_skipped_total=sum(p.get('n_dates_skipped', 0) or 0 for p in preps))
    dur_files = {y: sorted(glob.glob(os.path.join(rec, str(y), 'tile*', 'duration_*.tif'))) for y in years}
    rep['duration_files_per_year'] = {y: len(v) for y, v in dur_files.items()}
    # gap check per year
    st = gpd.read_file(state_gpkg); poly = st[st.State_Name.str.strip() == state]
    epsg = gpd.read_file(grid_gpkg).epsg.astype(int).mode().iloc[0]; crs = f'EPSG:{epsg}'
    poly = poly.to_crs(crs); xmin, ymin, xmax, ymax = poly.total_bounds; res = 30.0
    xmin, ymax = np.floor(xmin / res) * res, np.ceil(ymax / res) * res
    w, h = int(np.ceil((xmax - xmin) / res)), int(np.ceil((ymax - ymin) / res)); tf = from_origin(xmin, ymax, res, res)
    inside = ~geometry_mask(poly.geometry, (h, w), tf, invert=False)
    rep['gap_check'] = dict(crs=crs, state_pixels=int(inside.sum()), gaps_px={}, covered_by_2plus_px={})
    for y in years:
        n = np.zeros((h, w), np.uint8)
        for p in dur_files[y]:
            with rasterio.open(p) as s:
                a = s.read(5).astype(np.float32); a[a == 65535] = np.nan
                d = np.full((h, w), np.nan, np.float32)
                reproject(a, d, src_transform=s.transform, src_crs=s.crs, src_nodata=np.nan, dst_transform=tf, dst_crs=crs, dst_nodata=np.nan, resampling=Resampling.nearest, init_dest_nodata=True)
            n += ~np.isnan(d)
        rep['gap_check']['gaps_px'][y] = int((inside & (n == 0)).sum()); rep['gap_check']['covered_by_2plus_px'][y] = int((inside & (n >= 2)).sum())
        print(y, 'gaps', rep['gap_check']['gaps_px'][y], flush=True)
    json.dump(rep, open(out_json, 'w'), indent=1, default=str); print(json.dumps(rep, indent=1, default=str))


if __name__ == '__main__':
    main()
