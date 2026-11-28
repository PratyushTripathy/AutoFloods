# autofloods/streaming.py

"""
Streaming per-date pipeline: for each Sentinel-1 date, composite the
bursts straight onto the tile grid (sources.composite, via
OPERASource.read_vv_vh(target_grid=...)), convert to dB, classify, write
one uint8 class COG, and discard the inputs. Nothing but the per-date
class rasters (and the baseline, built the same way) is kept on disk.

This is flood_mapper's default from this version; the previous
per-scene NetCDF cache remains available with cache_scenes=True.

Coverage skip: a date whose valid coverage of the tile (pixels with a
finite z in both bands over the tile's own grid) is at or below
`min_coverage` (default 0.01) is skipped, logged and recorded in the
tile-year's dates.csv, and no raster is written for it.

Tile-level rule: a tile-year with fewer than `min_dry_dates` (default 3)
dry-season dates found is NOT processed; the outcome is recorded as
nodata in prep.json and raised as NoDryDataError so a driver can mark the
tile-year and move on.
"""
import csv
import logging
import os
import time

import numpy as np
import xarray as xr

from . import utils
from .detectors import CLASS_BOTH, CLASS_DESC, CLASS_NODATA
from .preprocessing import (NODATA_SENTINEL_THRESHOLD, _welford_finalize, _welford_init, _welford_update)

logger = logging.getLogger('autofloods')

DEFAULT_MIN_COVERAGE = 0.01
DEFAULT_MIN_DRY_DATES = 3


class NoDryDataError(RuntimeError):
    """Raised when a tile-year has fewer dry-season dates than the minimum
    needed for a baseline; the tile-year is all nodata by definition."""


def linear_pair_to_db(vv_da, vh_da):
    """(band, y, x) linear-power DataArrays -> 2D float32 dB arrays with the
    17 dB sentinel and non-positive values masked to NaN."""
    out = []
    for da in (vv_da, vh_da):
        v = np.asarray(da.values)[0].astype('float32')
        with np.errstate(divide='ignore', invalid='ignore'):
            d = np.where(v > 0, 10.0 * np.log10(v), np.nan).astype('float32')
        out.append(np.where(d >= NODATA_SENTINEL_THRESHOLD, np.nan, d).astype('float32'))
    return out[0], out[1]


def scene_dataarray(vv_db, vh_db, grid):
    """Wrap two 2D dB arrays as the (band=['vv_ds','vh_ds'], y, x) DataArray
    the detectors consume, on the grid's pixel-centre coordinates."""
    y = grid.top - (np.arange(grid.height) + 0.5) * grid.res
    x = grid.left + (np.arange(grid.width) + 0.5) * grid.res
    da = xr.DataArray(np.stack([vv_db, vh_db]), dims=('band', 'y', 'x'),
                      coords={'band': ['vv_ds', 'vh_ds'], 'y': y, 'x': x})
    return da.rio.write_crs(grid.crs)


def stream_baseline(source, passes, grid, min_n, read_kwargs=None, log_rows=None):
    """Fold every dry-season pass into a Welford baseline, one composite at a
    time. Returns the (band=['vv_mean','vv_std','vh_mean','vh_std'], y, x)
    DataArray and the per-pixel date count."""
    read_kwargs = read_kwargs or {}
    st_vv = st_vh = None
    for p in passes:
        t0 = time.time()
        vv, vh = source.read_vv_vh(p, target_grid=grid, **read_kwargs)
        a, b = linear_pair_to_db(vv, vh)
        del vv, vh
        a = xr.DataArray(a, dims=('y', 'x')); b = xr.DataArray(b, dims=('y', 'x'))
        st_vv = _welford_init(a) if st_vv is None else st_vv
        st_vh = _welford_init(b) if st_vh is None else st_vh
        st_vv = _welford_update(st_vv, a); st_vh = _welford_update(st_vh, b)
        frac = float(np.isfinite(a.values).mean())
        logger.info(f'baseline: folded {p.id} (valid {frac:.4f}, {time.time() - t0:.1f}s)')
        if log_rows is not None:
            log_rows.append({'pass_id': p.id, 'valid_frac': round(frac, 4), 'seconds': round(time.time() - t0, 1)})
        del a, b
    if st_vv is None:
        raise NoDryDataError('no dry-season passes to fold')
    vv_m, vv_s = _welford_finalize(st_vv, min_n=min_n)
    vh_m, vh_s = _welford_finalize(st_vh, min_n=min_n)
    count = st_vv['count'].values.astype('int32')
    y = grid.top - (np.arange(grid.height) + 0.5) * grid.res
    x = grid.left + (np.arange(grid.width) + 0.5) * grid.res
    base = xr.DataArray(np.stack([vv_m.values, vv_s.values, vh_m.values, vh_s.values]).astype('float32'),
                        dims=('band', 'y', 'x'),
                        coords={'band': ['vv_mean', 'vv_std', 'vh_mean', 'vh_std'], 'y': y, 'x': x})
    return base.rio.write_crs(grid.crs), count


def save_baseline(base, path):
    """Write the 4-band baseline DataArray to NetCDF without the rioxarray
    spatial_ref coordinate (xr.load_dataarray rejects multi-variable files);
    the grid, and so the CRS, is re-attached on load."""
    base.drop_vars([v for v in ('spatial_ref',) if v in base.coords]).to_netcdf(path)


def load_baseline(path, grid):
    """Inverse of save_baseline: the 4-band DataArray with the grid's CRS."""
    da = xr.load_dataarray(path)
    return da.rio.write_crs(grid.crs)


def load_slope_on_grid(path, grid):
    """Read a slope raster as a 2D float32 array on `grid`. If the file is
    already on the grid (same CRS, transform and shape) it is read as-is;
    otherwise it is warped with nearest neighbour through WarpedVRT, the
    same exact-transform warp the composite uses. Reading through
    rasterio (not xr.load_dataarray's rasterio engine) keeps the file's own
    geotransform, which is what a slope raster written by export_xarray
    carries; a half-pixel coordinate shift here would move the slope mask
    by one pixel relative to the class rasters."""
    import rasterio
    from rasterio.crs import CRS
    from .sources.composite import warp_file_to_grid
    with rasterio.open(path) as s:
        same = (s.width, s.height) == (grid.width, grid.height) and s.transform == grid.transform \
            and s.crs is not None and CRS.from_user_input(s.crs) == CRS.from_user_input(grid.crs)
        if same:
            a = s.read(1).astype('float32')
            if s.nodata is not None and not np.isnan(s.nodata):
                a[a == s.nodata] = np.nan
            return a
        if s.crs is None:
            # Slope files written by utils.export_xarray before 0.1.0a29 carry no
            # CRS. They were computed on the tile's own grid, so the tile CRS is
            # the right assumption; their geotransform is used as stored.
            logger.warning(f'{path} has no CRS; assuming the tile grid CRS {grid.crs} (legacy slope file)')
    out = np.full(grid.shape, np.nan, dtype='float32')
    placed = warp_file_to_grid(path, grid, src_crs=grid.crs)
    if placed is not None:
        r0, c0, arr = placed
        out[r0:r0 + arr.shape[0], c0:c0 + arr.shape[1]] = arr
    return out


def classify_and_write(detector, baseline, vv_db, vh_db, grid, slope, slope_thd, out_path, tags,
                       min_coverage=DEFAULT_MIN_COVERAGE):
    """Classify one date on the grid, apply the slope rule, and write the
    uint8 class COG unless coverage is at or below `min_coverage`.
    Returns (status, coverage, class_counts) where status is 'ok' or
    'skipped: below min coverage'. On a skip nothing is written."""
    wet = scene_dataarray(vv_db, vh_db, grid)
    cls = detector.detect(baseline, wet).values.astype('float32')
    del wet
    if slope is not None:
        cls = np.where(np.isnan(cls), np.nan, np.where(slope < slope_thd, cls, 0)).astype('float32')
    valid = np.isfinite(cls)
    coverage = float(valid.mean())
    if coverage <= min_coverage:
        return 'skipped: below min coverage', coverage, {}
    y = grid.top - (np.arange(grid.height) + 0.5) * grid.res
    x = grid.left + (np.arange(grid.width) + 0.5) * grid.res
    da = xr.DataArray(cls, dims=('y', 'x'), coords={'y': y, 'x': x}).rio.write_crs(grid.crs)
    utils.export_xarray(da, out_path, bandnames=[CLASS_DESC], dtype='uint8', nodata=CLASS_NODATA, tags=tags)
    u, c = np.unique(np.where(valid, cls, CLASS_NODATA).astype('uint8'), return_counts=True)
    return 'ok', coverage, {int(k): int(v) for k, v in zip(u, c)}


def write_dates_csv(path, rows):
    """One row per wet date: pass_id, date, status, coverage, n_bursts,
    seconds, class counts. Written whole each time (small)."""
    if not rows:
        return
    keys = sorted({k for r in rows for k in r})
    with open(path, 'w', newline='') as fh:
        w = csv.DictWriter(fh, fieldnames=keys); w.writeheader(); w.writerows(rows)


def date_of_pass(pass_id):
    """YYYYMMDD from an OperaPass id ('OPERA_PASS_20200717') or any id whose
    last underscore-token is the date."""
    tok = pass_id.rsplit('_', 1)[-1]
    return tok[:8] if len(tok) >= 8 and tok[:8].isdigit() else tok


def flood_count_summary(class_rasters, flood_classes=(CLASS_BOTH,)):
    """Per-pixel counts over the written per-date class rasters: valid
    dates, flood dates (any of `flood_classes`), VV-only, VH-only. Reads one
    raster at a time."""
    import rasterio
    n_valid = n_flood = n_vv = n_vh = None
    for p in class_rasters:
        with rasterio.open(p) as s:
            a = s.read(1)
        if n_valid is None:
            n_valid = np.zeros(a.shape, np.uint16); n_flood = np.zeros(a.shape, np.uint16)
            n_vv = np.zeros(a.shape, np.uint16); n_vh = np.zeros(a.shape, np.uint16)
        n_valid += (a != CLASS_NODATA); n_flood += np.isin(a, list(flood_classes)); n_vv += (a == 2); n_vh += (a == 3)
    return {'n_valid_dates': n_valid, 'n_flood_dates': n_flood, 'n_vv_only_dates': n_vv, 'n_vh_only_dates': n_vh}
