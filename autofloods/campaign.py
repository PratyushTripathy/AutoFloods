# autofloods/campaign.py

"""
Campaign driver: run many tile-years through the streaming pipeline with
file-derived state, retries and a give-up ledger, from Python (Jupyter)
or the `autofloods-campaign` CLI. Scheduler-agnostic core; two executors:

- LocalExecutor (default): a process pool on this machine.
- SlurmExecutor (--executor slurm): one Slurm array per wave, each task
  running `python -m autofloods.campaign task ...` for one tile-year,
  with an array throttle. Needs sbatch/sacct on PATH; imported lazily so
  the core never depends on Slurm.

State is derived from files under out_root/<year>/tile<id>/ every cycle:
  done     : the monthly raster exists (flood_mapper.is_fully_processed)
  nodata   : prep_<id>.json says fewer dry dates than the minimum
  pending  : otherwise
so stopping and restarting the driver loses nothing. A tile-year is tried
up to `max_tries` times, then written to out_root/campaign/gaveup.tsv.
Every task appends a JSON record to out_root/campaign/ledger/.

Usage (Python):
    from autofloods.campaign import Campaign
    c = Campaign(grid='grid.gpkg', years=[2019, 2020], config='base.yaml', out_root='out')
    c.plan()            # -> list of pending (tile, year)
    c.run(executor='local', max_workers=4)
    c.status()

CLI:
    autofloods-campaign run  --grid grid.gpkg --years 2019-2020 --config base.yaml --out-root out \\
                             [--tiles ID ...] [--executor local|slurm] [--max-workers 4] [--max-tries 4]
    autofloods-campaign grid --bbox W S E N --mode s2_mgrs|fishnet --out grid.gpkg [--dry-months 04,05]
    autofloods-campaign task --grid ... --tile ID --year 2020 --config base.yaml --out-root out
    autofloods-campaign status --out-root out

The YAML config holds everything but grid/tile/year/out_root: `source`
(type opera|mpc, download_workers), `detector`, `detection` (vv_thd,
vh_thd, slope_thd), `slope_dir` (a shared slope cache, default
<out_dir>/slope per tile-year), `dates` (dry_years_offset, wet_window as
'MM/DD-MM/DD', min_dry_dates, min_n), `streaming` (min_coverage,
cache_scenes), `postprocess` (flood_def, duration, smooth, polygonize,
render). See run_tile_year() for how each key is applied.
"""
import argparse
import datetime as dt
import json
import logging
import os
import subprocess
import sys
import time
import traceback

import geopandas as gpd
import yaml

logger = logging.getLogger(__name__)


# ----------------------------------------------------------------------------
# one tile-year (what an executor runs)
# ----------------------------------------------------------------------------
def tile_year_dir(out_root, tile, year):
    return os.path.join(out_root, str(year), f'tile{tile}')


def run_tile_year(grid, tile, year, config, out_root, id_col='ID'):
    """Run one tile-year end to end with the streaming pipeline and the
    config's post-processing. Returns an outcome dict; raises on failure
    (the executor records it)."""
    import autofloods
    from autofloods import streaming
    from autofloods.detectors import OtsuDetector, ZScoreDetector
    from autofloods.sources import MPCSource, OPERASource
    from autofloods.postprocessing import standalone
    from autofloods.postprocessing.duration import flood_duration

    cfg = yaml.safe_load(open(config)) if isinstance(config, str) else dict(config)
    src_cfg = cfg.get('source', {}); det_cfg = cfg.get('detector', {}); detect = cfg.get('detection', {})
    dates = cfg.get('dates', {}); strm = cfg.get('streaming', {}); post = cfg.get('postprocess', {})
    # `source: {retry_attempts, retry_base_seconds}` tune the per-request retry (autofloods.retry).
    retry_kw = {k: src_cfg[k] for k in ('retry_attempts', 'retry_base_seconds') if src_cfg.get(k) is not None}
    source = (MPCSource(**retry_kw) if src_cfg.get('type', 'opera') == 'mpc'
              else OPERASource(download_workers=int(src_cfg.get('download_workers', 4)), **retry_kw))
    detector = (OtsuDetector() if det_cfg.get('type', 'zscore') == 'otsu'
                else ZScoreDetector(vv_thd=detect.get('vv_thd', -2.5), vh_thd=detect.get('vh_thd', -2.5)))
    wet = dates.get('wet_window', '07/15-10/31')
    w0, w1 = wet.split('-')
    wet_duration = [f'{year}/{w0}', f'{year}/{w1}']
    dry_offset = int(dates.get('dry_years_offset', 0))
    out_dir = tile_year_dir(out_root, tile, year)
    gdf = gpd.read_file(grid)
    key = gdf[id_col].iloc[0]
    from autofloods.utils import aoi_id_key
    tile_key = aoi_id_key(tile) if not isinstance(key, str) else str(tile)   # native Python int or str
    fm = autofloods.flood_mapper(
        grid_shapefile=grid, grid_id_list=[tile_key], id_col=id_col, dry_date_col=dates.get('dry_date_col', 'dry_month'),
        dry_years=[year + dry_offset, year + dry_offset], wet_duration=wet_duration, source=source, detector=detector,
        output_dir=out_dir, slope_dir=cfg.get('slope_dir') or os.path.join(out_dir, 'slope'), cell_size=int(cfg.get('cell_size', 30)),
        cache_scenes=bool(strm.get('cache_scenes', False)))
    if fm.is_fully_processed(tile_key):
        return {'tile': tile, 'year': year, 'status': 'done', 'note': 'already processed'}
    fm.get_dry_dates(); fm.generate_dry_date_ranges()
    fm.get_s1_items(dry_wet='dry'); fm.get_s1_items(dry_wet='wet')
    if fm.detector.requires_slope_mask:
        fm.prepare_slope(dem_overview=int(cfg.get('slope', {}).get('dem_overview', 0)),
                         buffer=int(cfg.get('slope', {}).get('buffer', 500)))
    hook = standalone.hook(smooth=bool(post.get('smooth', False)), kernel_size=int(post.get('kernel_size', 3)),
                           polygonize=bool(post.get('polygonize', False)), render=bool(post.get('render', False)),
                           flood_classes=tuple(_flood_def(post.get('flood_def', '1'))))
    if fm.cache_scenes:
        fm.read_scenes(dry_wet='dry'); fm.generate_mean_std_by_aoi(min_n=dates.get('min_n'))
        fm.prepare_wet_scenes(); fm.map_floods(slope_thd=detect.get('slope_thd', 15))
        outcome = {'status': 'ok', 'mode': 'cached'}
    else:
        try:
            outcome = fm.run_streaming(slope_thd=detect.get('slope_thd', 15), min_n=dates.get('min_n'),
                                       min_coverage=strm.get('min_coverage'), min_dry_dates=dates.get('min_dry_dates'),
                                       per_date_hook=hook if any(post.get(k) for k in ('smooth', 'polygonize', 'render')) else None)[tile_key]
        except streaming.NoDryDataError as e:
            return {'tile': tile, 'year': year, 'status': 'nodata', 'note': str(e)}
    fc = tuple(_flood_def(post.get('flood_def', '1')))
    fm.merge_floods_by_date(export_raster=True); fm.generate_number_of_scenes(export_raster=True); fm.monthly_sum(flood_classes=fc)
    date_paths = {dt.datetime.strptime(streaming.date_of_pass(p), '%Y%m%d').date(): path for p, path in fm.flood_dict[tile_key].items()}
    if date_paths:
        standalone.tile_year_summary(list(date_paths.values()), os.path.join(out_dir, f'summary_{tile}_{year}.tif'), flood_classes=fc)
        if post.get('duration', True):
            ws, we = fm.wet_dates[0]
            flood_duration(date_paths, ws, we, os.path.join(out_dir, f'duration_{tile}_{year}.tif'), flood_classes=fc,
                           gap_tol=int(post.get('gap_tol', 1)), min_episode_length=int(post.get('min_episode_length', 1)))
    return {'tile': tile, 'year': year, **{k: v for k, v in outcome.items() if k not in ('grid', 'status')}, 'status': 'done'}


def _flood_def(text):
    import re
    codes = sorted({int(t) for t in re.split(r'[,+|]', str(text)) if t.strip()})
    if not codes or any(c not in (1, 2, 3) for c in codes):
        raise ValueError(f'flood_def must be made of class codes 1, 2, 3 (got {text!r})')
    return codes


# ----------------------------------------------------------------------------
# executors
# ----------------------------------------------------------------------------
class LocalExecutor:
    """Run tile-years in a process pool on this machine."""
    def __init__(self, max_workers=4):
        self.max_workers = max_workers

    def run(self, tasks, fn):
        import concurrent.futures
        results = {}
        with concurrent.futures.ProcessPoolExecutor(max_workers=self.max_workers) as ex:
            futs = {ex.submit(fn, *t): t for t in tasks}
            for f in concurrent.futures.as_completed(futs):
                t = futs[f]
                try:
                    results[t] = ('ok', f.result())
                except Exception as e:
                    results[t] = ('failed', f'{type(e).__name__}: {e}')
        return results


class SlurmExecutor:
    """Submit one Slurm array per wave (one task per tile-year), throttled,
    and wait for it. Only this class touches sbatch/sacct."""
    def __init__(self, throttle=20, cpus=4, mem='16G', time_limit='02:00:00', partition=None, python=sys.executable,
                 poll=20, extra_sbatch=()):
        self.throttle, self.cpus, self.mem, self.time_limit = throttle, cpus, mem, time_limit
        self.partition, self.python, self.poll, self.extra = partition, python, poll, list(extra_sbatch)

    def run(self, tasks, fn, campaign_dir=None, task_argv=None):
        """`fn` is ignored: each array task runs the CLI `task` subcommand
        built by `task_argv(tile, year)`; the task writes its own ledger
        record, which this method reads back."""
        os.makedirs(campaign_dir, exist_ok=True)
        wave = f'wave_{time.strftime("%y%m%d_%H%M%S")}'
        task_file = os.path.join(campaign_dir, f'{wave}.txt')
        with open(task_file, 'w') as fh:
            for tile, year in tasks:
                fh.write(' '.join(task_argv(tile, year)) + '\n')
        script = os.path.join(campaign_dir, f'{wave}.sbatch')
        with open(script, 'w') as fh:
            fh.write('#!/bin/bash\n')
            fh.write(f'#SBATCH --job-name=af_{wave}\n#SBATCH --cpus-per-task={self.cpus}\n#SBATCH --mem={self.mem}\n')
            fh.write(f'#SBATCH --time={self.time_limit}\n#SBATCH --output={campaign_dir}/{wave}_%a.out\n')
            if self.partition:
                fh.write(f'#SBATCH --partition={self.partition}\n')
            for e in self.extra:
                fh.write(f'#SBATCH {e}\n')
            fh.write(f'LINE=$(sed -n "${{SLURM_ARRAY_TASK_ID}}p" {task_file})\n')
            fh.write(f'{self.python} -m autofloods.campaign task $LINE\n')
        arr = f'1-{len(tasks)}%{self.throttle}'
        out = subprocess.run(['sbatch', '--parsable', f'--array={arr}', script], capture_output=True, text=True, check=True)
        job = out.stdout.strip().split(';')[0]
        while True:
            st = subprocess.run(['sacct', '-j', job, '-X', '-n', '-o', 'State', '-P'], capture_output=True, text=True).stdout.split()
            if st and all(s.split('+')[0] in ('COMPLETED', 'FAILED', 'CANCELLED', 'TIMEOUT', 'OUT_OF_MEMORY', 'NODE_FAIL') for s in st):
                break
            time.sleep(self.poll)
        results = {}
        for i, (tile, year) in enumerate(tasks, 1):
            rec = os.path.join(campaign_dir, 'ledger', f'{tile}_{year}.json')
            if os.path.exists(rec):
                r = json.load(open(rec))
                results[(tile, year)] = ('ok' if r.get('status') in ('done', 'nodata') else 'failed', r)
            else:
                results[(tile, year)] = ('failed', f'no ledger record (array task {i} of job {job})')
        return results


# ----------------------------------------------------------------------------
# campaign
# ----------------------------------------------------------------------------
class Campaign:
    def __init__(self, grid, years, config, out_root, tiles=None, id_col='ID', max_tries=4, retry_wait=60):
        """max_tries: times a tile-year is run before it is given up (1 = no
        run-level retry). retry_wait: seconds to pause before a wave that
        reruns failed tile-years (grows with the number of such waves, up to
        10 x), so a short catalog or download outage can pass first."""
        self.grid, self.config, self.out_root, self.id_col, self.max_tries = grid, config, out_root, id_col, max_tries
        self.retry_wait = float(retry_wait)
        self.years = list(years)
        gdf = gpd.read_file(grid, ignore_geometry=True)
        all_tiles = list(gdf[id_col])
        self.tiles = all_tiles if tiles is None else [t for t in all_tiles if str(t) in {str(x) for x in tiles}]
        self.campaign_dir = os.path.join(out_root, 'campaign')
        os.makedirs(os.path.join(self.campaign_dir, 'ledger'), exist_ok=True)
        self.attempts_path = os.path.join(self.campaign_dir, 'attempts.json')
        self.attempts = json.load(open(self.attempts_path)) if os.path.exists(self.attempts_path) else {}

    # ---- state from files ----
    def state(self, tile, year):
        d = tile_year_dir(self.out_root, tile, year)
        prep = os.path.join(d, f'prep_{tile}.json')
        if os.path.exists(prep):
            try:
                if str(json.load(open(prep)).get('status', '')).startswith('nodata'):
                    return 'nodata'
            except Exception:
                pass
        # monthly_sum() writes flood_raster/monthlyadded_<DRY..WET tag>/<...>_<tile>_monthly.tif
        import glob
        if glob.glob(os.path.join(glob.escape(d), 'flood_raster', 'monthlyadded*', f'*_{tile}_monthly.tif')):
            return 'done'
        return 'pending'

    def plan(self):
        pend = []
        for y in self.years:
            for t in self.tiles:
                k = f'{t}|{y}'
                if self.state(t, y) == 'pending' and self.attempts.get(k, 0) < self.max_tries:
                    pend.append((t, y))
        return pend

    def status(self):
        counts = {'done': 0, 'nodata': 0, 'pending': 0, 'gaveup': 0}
        for y in self.years:
            for t in self.tiles:
                s = self.state(t, y)
                if s == 'pending' and self.attempts.get(f'{t}|{y}', 0) >= self.max_tries:
                    s = 'gaveup'
                counts[s] += 1
        return counts

    def _record(self, tile, year, status, info):
        rec = {'tile': tile, 'year': year, 'status': status, 'info': info if isinstance(info, (dict, str)) else str(info),
               'finished': time.time()}
        with open(os.path.join(self.campaign_dir, 'ledger', f'{tile}_{year}.json'), 'w') as fh:
            json.dump(rec, fh)

    def run(self, executor='local', max_workers=4, once=False, **executor_kwargs):
        """Loop: plan -> run a wave -> record -> until nothing is pending
        (or once=True). Returns the final status counts. For the OPERA
        source (the default) the Earthdata/gdalbuildvrt preflight runs
        once here, before any task is started or submitted."""
        if self.config is not None:
            cfg = yaml.safe_load(open(self.config)) if isinstance(self.config, str) else dict(self.config)
            if cfg.get('source', {}).get('type', 'opera') != 'mpc':
                from autofloods.preflight import check_opera_setup
                check_opera_setup(require_vrt=(executor != 'slurm'))
        ex = (SlurmExecutor(**executor_kwargs) if executor == 'slurm' else LocalExecutor(max_workers=max_workers))
        retry_waves = 0
        while True:
            tasks = self.plan()
            if not tasks:
                break
            retries = [(t, y) for t, y in tasks if self.attempts.get(f'{t}|{y}', 0) > 0]
            if retries:
                retry_waves += 1
                self._log_retries(retries, retry_waves)
                wait = min(self.retry_wait * retry_waves, self.retry_wait * 10)
                if wait > 0:
                    logger.info('campaign: waiting %.0f s before rerunning %d failed tile-year(s)', wait, len(retries))
                    time.sleep(wait)
            for t, y in tasks:
                self.attempts[f'{t}|{y}'] = self.attempts.get(f'{t}|{y}', 0) + 1
            json.dump(self.attempts, open(self.attempts_path, 'w'))
            if executor == 'slurm':
                argv = lambda t, y: ['--grid', self.grid, '--tile', str(t), '--year', str(y), '--config', self.config,
                                     '--out-root', self.out_root, '--id-col', self.id_col]
                results = ex.run(tasks, None, campaign_dir=self.campaign_dir, task_argv=argv)
            else:
                results = ex.run(tasks, _task_entry_local(self.grid, self.config, self.out_root, self.id_col))
                for (t, y), (st, info) in results.items():
                    self._record(t, y, info.get('status') if st == 'ok' and isinstance(info, dict) else 'failed', info)
            gaveup = [(t, y) for t, y in tasks if self.state(t, y) == 'pending' and self.attempts[f'{t}|{y}'] >= self.max_tries]
            if gaveup:
                with open(os.path.join(self.campaign_dir, 'gaveup.tsv'), 'a') as fh:
                    for t, y in gaveup:
                        fh.write(f'{t}\t{y}\tgave up after {self.max_tries} tries\n')
            if once:
                break
        return self.status()

    def _failure_reason(self, tile, year):
        rec = os.path.join(self.campaign_dir, 'ledger', f'{tile}_{year}.json')
        try:
            info = json.load(open(rec)).get('info')
        except Exception:
            return 'no ledger record'
        return (info if isinstance(info, str) else json.dumps(info))[:300].replace('\n', ' ')

    def _log_retries(self, retries, wave_no):
        """Log every rerun with the reason of its last failure and append it
        to campaign/retries.tsv (tile, year, attempt, reason)."""
        with open(os.path.join(self.campaign_dir, 'retries.tsv'), 'a') as fh:
            for t, y in retries:
                n = self.attempts.get(f'{t}|{y}', 0)
                reason = self._failure_reason(t, y)
                logger.warning('campaign: retrying tile %s year %s (attempt %d of %d) after: %s', t, y, n + 1, self.max_tries, reason)
                fh.write(f'{t}\t{y}\t{n + 1}\t{reason}\n')


def _local_task(grid, config, out_root, id_col, tile, year):
    return run_tile_year(grid, tile, year, config, out_root, id_col=id_col)


def _task_entry_local(grid, config, out_root, id_col):
    """functools.partial of a module-level function: picklable for ProcessPoolExecutor."""
    import functools
    return functools.partial(_local_task, grid, config, out_root, id_col)


# ----------------------------------------------------------------------------
# CLI
# ----------------------------------------------------------------------------
def _years(text):
    out = []
    for part in str(text).split(','):
        if '-' in part:
            a, b = part.split('-'); out += list(range(int(a), int(b) + 1))
        else:
            out.append(int(part))
    return sorted(set(out))


def main(argv=None):
    ap = argparse.ArgumentParser(prog='autofloods-campaign', description='AutoFloods campaign driver')
    sub = ap.add_subparsers(dest='cmd', required=True)
    g = sub.add_parser('grid', help='write a tiling GeoPackage (s2_mgrs footprints by default, or a fishnet)')
    g.add_argument('--bbox', nargs=4, type=float, required=True, metavar=('W', 'S', 'E', 'N'))
    g.add_argument('--mode', default='s2_mgrs', choices=['s2_mgrs', 'fishnet', 'mgrs_approx'])
    g.add_argument('--tile-size-km', type=float, default=None); g.add_argument('--overlap-km', type=float, default=2.0)
    g.add_argument('--dry-months', default=None); g.add_argument('--id-from-label', action='store_true')
    g.add_argument('--out', required=True)
    for name in ('run', 'task'):
        p = sub.add_parser(name, help=('run every pending tile-year of a grid x years campaign (local pool by default, --executor slurm)'
                                        if name == 'run' else 'run one tile-year (what an executor launches)'))
        p.add_argument('--grid', required=True); p.add_argument('--config', required=True); p.add_argument('--out-root', required=True)
        p.add_argument('--id-col', default='ID')
        if name == 'run':
            p.add_argument('--years', required=True); p.add_argument('--tiles', nargs='*', default=None)
            p.add_argument('--executor', default='local', choices=['local', 'slurm']); p.add_argument('--max-workers', type=int, default=4)
            p.add_argument('--max-tries', type=int, default=4); p.add_argument('--once', action='store_true')
            p.add_argument('--retry-wait', type=float, default=60, help='seconds to pause before rerunning failed tile-years')
            p.add_argument('--throttle', type=int, default=20); p.add_argument('--partition', default=None)
            p.add_argument('--cpus', type=int, default=4); p.add_argument('--mem', default='16G'); p.add_argument('--time', default='02:00:00')
        else:
            p.add_argument('--tile', required=True); p.add_argument('--year', type=int, required=True)
    s = sub.add_parser('status'); s.add_argument('--out-root', required=True); s.add_argument('--grid', required=True)
    s.add_argument('--years', required=True); s.add_argument('--id-col', default='ID')
    a = ap.parse_args(argv)

    if a.cmd == 'grid':
        from autofloods.grid import generate_grid
        gdf = generate_grid(tuple(a.bbox), mode=a.mode, tile_size_km=a.tile_size_km, overlap_km=a.overlap_km,
                            output_path=a.out, dry_months=a.dry_months, id_from_label=a.id_from_label)
        print(f'wrote {len(gdf)} tiles to {a.out}'); return 0
    if a.cmd == 'task':
        tile = a.tile
        try:
            tile = int(tile)
        except ValueError:
            pass
        rec = {'tile': tile, 'year': a.year, 'started': time.time()}
        try:
            out = run_tile_year(a.grid, tile, a.year, a.config, a.out_root, id_col=a.id_col)
            rec.update(status=out.get('status', 'done'), info=out)
        except Exception as e:
            rec.update(status='failed', info=f'{type(e).__name__}: {e}', traceback=traceback.format_exc()[-2000:])
        rec['finished'] = time.time()
        d = os.path.join(a.out_root, 'campaign', 'ledger'); os.makedirs(d, exist_ok=True)
        json.dump(rec, open(os.path.join(d, f'{tile}_{a.year}.json'), 'w'))
        print(json.dumps({k: rec[k] for k in ('tile', 'year', 'status')}))
        return 0 if rec['status'] != 'failed' else 1
    if a.cmd == 'status':
        print(json.dumps(Campaign(a.grid, _years(a.years), None, a.out_root, id_col=a.id_col).status())); return 0
    c = Campaign(a.grid, _years(a.years), a.config, a.out_root, tiles=a.tiles, id_col=a.id_col, max_tries=a.max_tries,
                 retry_wait=a.retry_wait)
    kw = dict(throttle=a.throttle, partition=a.partition, cpus=a.cpus, mem=a.mem, time_limit=a.time) if a.executor == 'slurm' else {}
    print(json.dumps(c.run(executor=a.executor, max_workers=a.max_workers, once=a.once, **kw)))
    return 0


if __name__ == '__main__':
    sys.exit(main())
