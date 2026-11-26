# autofloods/preprocessing/__init__.py

# import required libraries
import rioxarray
import geopandas as gpd
import xarray as xr
import numpy as np
import xrspatial
from ..utils import linear_to_decibel, zone_to_epsg
import concurrent.futures
import gc
import itertools

# Default concurrency for every max_workers parameter in this module
# when the caller leaves it at None -- mirrors autofloods.DEFAULT_MAX_WORKERS
# (kept as a separate constant here rather than imported, to avoid a
# circular import: autofloods/__init__.py imports this module). See
# that constant's module-level comment for the measured memory/
# throughput tradeoff (14.35GB vs 8.42GB peak RSS on a 49-scene
# tile-year, roughly 2x wall-clock, at (6,7) vs (2,2) workers) this
# default was chosen against. Previously these fell back to
# utils.default_max_workers() (CPU count - 1) instead -- that function
# is unchanged and still available for anyone who wants the old
# CPU-scaled behavior explicitly (pass it as the argument value).
_DEFAULT_MAX_WORKERS = 2


# define a function to read VV and VH tif files from the cloud and store all images in memory
def tile_target_grid(grid_shapefile_path, aoi_id, cell_size=30):
    """
    The fixed per-tile output grid clip_xarray_using_id() resamples onto,
    as an autofloods.sources.composite.TargetGrid: the AOI polygon's
    bounds in its own UTM zone (utils.zone_to_epsg of the grid row's
    `zone`), top-left at (x_min, y_max), `cell_size` pixels, extent
    rounded outward to whole pixels. If the grid row carries explicit
    `epsg`, `left`, `top`, `right`, `bottom` columns (an exact-footprint
    tile file, e.g. Sentinel-2 MGRS tiles) those are used verbatim.
    """
    from ..sources.composite import TargetGrid
    gdf = gpd.read_file(grid_shapefile_path)
    row = gdf.loc[gdf['ID'].isin([aoi_id])]
    if len(row) != 1:
        raise ValueError(f'AOI {aoi_id!r} not found exactly once in {grid_shapefile_path}')
    cols = ('epsg', 'left', 'top', 'right', 'bottom')
    if all(c in row.columns for c in cols) and row[list(cols)].notna().all(axis=None):
        r = row.iloc[0]
        return TargetGrid.from_bounds(f'EPSG:{int(r.epsg)}', float(r.left), float(r.bottom),
                                      float(r.right), float(r.top), float(cell_size))
    tile_utm_zone = zone_to_epsg(row['zone'].values[0])
    x_min, y_min, x_max, y_max = row.to_crs(tile_utm_zone).total_bounds
    return TargetGrid.from_bounds(tile_utm_zone, x_min, y_min, x_max, y_max, float(cell_size))


def read_sentinel1_stac(stac_item, source, overview_level=3, bbox=None, target_grid=None):
    """
    Read a STAC item's VV/VH bands and convert them from linear power to
    decibels (see utils.linear_to_decibel). Does NOT reproject -- every
    consumer of this function's output (reproject_clip_stac for
    dry-season scenes, clip_xarray_using_id for wet-season scenes)
    reprojects directly to the target tile's UTM zone itself.

    Parameters
    __________
    stac_item (dict)                : A STAC Item containing metadata and asset information.
    source (autofloods.sources.STACSource) : Data source used to resolve VV/VH asset hrefs
                                              for stac_item, regardless of catalog.
    overview_level (int, optional)  : The level of overviews to use for reading the data. Default is 3.
    target_grid (TargetGrid, optional): when given, passed through to a source that supports it
                                       (OPERASource) so bursts are warped and averaged straight
                                       onto the tile grid; the returned arrays then carry that
                                       grid's CRS and transform.
    bbox (tuple, optional)          : (minx, miny, maxx, maxy) in EPSG:4326, the AOI(s) actually
                                       being processed this run -- passed through to
                                       source.read_vv_vh() as an optional windowed-read hint
                                       (honored by MPCSource for a real network-transfer
                                       reduction; ignored by OPERASource, which downloads
                                       whole burst files by design). None (default) reads the
                                       item's full extent, unchanged from prior behavior.

    Returns
    _______
    tuple: A tuple containing the STAC Item ID and a dictionary of DataArrays,
           still in the source's native CRS.

    """
    # read the VV and VH bands (source-specific: a single file per band for
    # most catalogs, a same-pass burst mosaic for OPERA; either way this
    # returns one dataset per band covering the item's full extent, or a
    # windowed subset of it if bbox is given and the source supports it).
    # Bounded GDAL HTTP timeout + retry with backoff is applied inside each
    # source's implementation (see autofloods.utils.open_rasterio_with_retry).
    if target_grid is not None:
        vv_ds, vh_ds = source.read_vv_vh(stac_item, overview_level=overview_level, bbox=bbox,
                                         target_grid=target_grid)
    else:
        vv_ds, vh_ds = source.read_vv_vh(stac_item, overview_level=overview_level, bbox=bbox)

    # convert linear power to decibels; values <= 0 (and existing NaN)
    # are masked to NaN before the logarithm so no -inf/NaN-from-log
    # reaches downstream code
    vv_ds = linear_to_decibel(vv_ds.where(vv_ds > 0))
    vh_ds = linear_to_decibel(vh_ds.where(vh_ds > 0))

    return stac_item.id, {
        'vv_ds': vv_ds,
        'vh_ds': vh_ds
    }

# define a function to reproject (native CRS -> tile UTM zone) and clip scene data to the tile's extent
def reproject_clip_stac(reprojected_dict, aoi_scene_dict, grid_shapefile_path, id, max_workers=None):
    """
    Reproject each of AOI `id`'s scenes (native CRS, as returned by
    read_sentinel1_stac) directly to the tile's UTM zone -- the only
    reprojection each scene goes through -- and clip to the tile's exact
    extent from the grid shapefile.

    Scenes are reprojected+clipped concurrently via a thread pool (GDAL's
    warp releases the GIL, so this is genuine multi-core parallelism, not
    GIL-bound).

    Parameters
    __________
    reprojected_dict (dict)     : A dictionary containing native-CRS DataArrays with scene IDs as keys
                                   (despite the name, kept for backward compatibility -- these are no
                                   longer pre-reprojected to EPSG:4326).
    aoi_scene_dict (dict)       : A dictionary mapping AOI IDs to lists of scene IDs.
    id (str)                    : The AOI ID for which clipping should be performed.
    max_workers (int or None)   : Thread pool size for concurrent per-scene reprojection.
                                   None (default) resolves to _DEFAULT_MAX_WORKERS (2) --
                                   a conservative, memory-first default; see this module's
                                   own _DEFAULT_MAX_WORKERS comment for the measured tradeoff.

    Returns
    _______
    dict: A dictionary containing reprojected+clipped DataArrays for the specified AOI ID and scene IDs.

    """
    if max_workers is None:
        max_workers = _DEFAULT_MAX_WORKERS

    # read the shapefile and filter it to use for clipping
    gdf = gpd.read_file(grid_shapefile_path)
    gdf = gdf.loc[gdf['ID'].isin([id])]

    # extract the UTM zone from the tile, reproject the GDF to UTM
    tile_utm_zone = zone_to_epsg(gdf['zone'].values[0])
    gdf = gdf.to_crs(tile_utm_zone)

    def _reproject_clip_one(stac_id):
        return stac_id, {
            'vv_ds': reprojected_dict[stac_id]['vv_ds'].rio.reproject(tile_utm_zone).rio.clip(gdf.geometry),
            'vh_ds': reprojected_dict[stac_id]['vh_ds'].rio.reproject(tile_utm_zone).rio.clip(gdf.geometry),
        }

    out = {}
    with concurrent.futures.ThreadPoolExecutor(max_workers=max_workers) as executor:
        for stac_id, result in executor.map(_reproject_clip_one, aoi_scene_dict[id]):
            out[stac_id] = result
    return out


# define a function to stack all the images for a given tile
def stack_images(clipped_dict, grid_shapefile_path, id, max_workers=None, cell_size=30):
    """
    Stack every scene's clipped VV/VH into two multi-band DataArrays
    (one 'band' per scene), ready for Z-score baseline fitting.

    Re-clips each scene onto the explicit, forced `cell_size` grid
    (clip_xarray_using_id) before stacking -- even though
    reproject_clip_stac() already reprojected+clipped everything to the
    same UTM zone/extent, GDAL's reproject() computes its own output
    grid per call, so two scenes reprojected independently don't
    necessarily land on identical pixel grids. This second pass forces
    them onto one common, predictable grid so xr.concat() can actually
    stack them -- see clip_xarray_using_id's docstring for why cell_size
    is a forced parameter rather than derived from the data.

    The per-scene alignment runs concurrently via a thread pool for the
    same reason as reproject_clip_stac(). max_workers: None (default)
    resolves to _DEFAULT_MAX_WORKERS (2) -- see this module's own
    _DEFAULT_MAX_WORKERS comment for the measured tradeoff.

    Returns {'vv_stack': DataArray, 'vh_stack': DataArray}.
    """
    if max_workers is None:
        max_workers = _DEFAULT_MAX_WORKERS

    # create a list of dictionaries containing 'vv_ds' and 'vh_ds'
    stacked_images = [
        clipped_dict[stac_id]
        for stac_id in clipped_dict
    ]
    ref = stacked_images[0]['vv_ds']

    def _align_one(item):
        return {
            'vv_ds': clip_xarray_using_id(
                data_xarray=item['vv_ds'],
                grid_shapefile_path=grid_shapefile_path,
                aoi_id=id,
                ref_xarray=ref,
                cell_size=cell_size,
            ),
            'vh_ds': clip_xarray_using_id(
                data_xarray=item['vh_ds'],
                grid_shapefile_path=grid_shapefile_path,
                aoi_id=id,
                ref_xarray=ref,
                cell_size=cell_size,
            )
        }

    with concurrent.futures.ThreadPoolExecutor(max_workers=max_workers) as executor:
        stacked_images = list(executor.map(_align_one, stacked_images))

    # stack the data properly
    vv_stack = xr.concat([item['vv_ds'] for item in stacked_images], dim="band")
    vh_stack = xr.concat([item['vh_ds'] for item in stacked_images], dim="band")

    return {
        'vv_stack': vv_stack,
        'vh_stack': vh_stack
    }


# Stray large sentinel values (e.g. from an upstream nodata convention)
# masked to NaN before folding into the running baseline stats -- same
# threshold generate_mean_std_by_aoi() used to apply post-hoc, over the
# full in-memory stack, before this function existed.
NODATA_SENTINEL_THRESHOLD = 17  # dB; backscatter at or above this is treated as nodata.
# Single source of truth for that rule: flood_mapper's streaming paths
# (autofloods/__init__.py) read it from here rather than repeating the number.


def _welford_init(x):
    """Zeroed (count, mean, M2) accumulator state shaped like `x`."""
    zeros = xr.zeros_like(x, dtype=np.float64)
    return {'count': zeros.copy(), 'mean': zeros.copy(), 'm2': zeros.copy()}


def _welford_update(state, x):
    """
    One Welford's-algorithm update, folding one new scene `x` into
    `state` and returning the new state. NaN-aware per pixel (a NaN in
    `x` leaves that pixel's count/mean/M2 untouched), matching the
    skipna=True default of xarray's .mean()/.std() -- the old
    stack-then-reduce behavior this replaces.
    """
    mask = x.notnull()
    count = state['count'] + mask.astype(np.float64)
    # Divisor for masked-off pixels is never actually used (their delta
    # is forced to 0 below), so `1.0` here is just a safe placeholder to
    # avoid a NaN/inf from dividing by the unchanged (possibly still
    # zero) count.
    safe_count = count.where(mask, other=1.0)
    delta = (x - state['mean']).where(mask, other=0.0)
    mean = state['mean'] + delta / safe_count
    delta2 = (x - mean).where(mask, other=0.0)
    m2 = state['m2'] + delta * delta2
    return {'count': count, 'mean': mean, 'm2': m2}


DEFAULT_MIN_BASELINE_DATES = 3  # pixels seen on fewer valid dry dates get a NaN baseline


def _welford_finalize(state, min_n=DEFAULT_MIN_BASELINE_DATES):
    """
    (mean, std) DataArrays from a Welford accumulator state -- population
    std (ddof=0), matching xr.DataArray.std()'s default, which is what
    the old stack-then-.std(axis=0) path used. Pixels with zero valid
    (non-NaN) observations across every scene are NaN in both outputs,
    matching what an all-NaN slice's nanmean/nanstd would produce.
    """
    # Pixels with fewer than `min_n` valid (non-NaN) observations get NaN
    # mean and std: a standard deviation from one or two samples is not
    # usable as a baseline, and a zero std would make every anomaly
    # infinite. min_n=1 reproduces the previous count > 0 behaviour.
    valid = state['count'] >= max(1, int(min_n))
    mean = state['mean'].where(valid)
    variance = (state['m2'] / state['count'].where(valid, other=1.0)).where(valid)
    std = np.sqrt(variance)
    return mean, std


def compute_dry_baseline_stats(clipped_dict, grid_shapefile_path, id, max_workers=None, cell_size=30,
                               min_n=DEFAULT_MIN_BASELINE_DATES):
    """
    Per-pixel dry-season mean and standard deviation for VV and VH,
    computed via Welford's online algorithm one aligned scene at a time,
    instead of stack_images()'s xr.concat-then-.mean()/.std() over every
    scene held in memory simultaneously. Only the running (count, mean,
    M2) accumulators plus whichever scenes are concurrently in flight in
    the thread pool (bounded by max_workers) are ever resident at once,
    not the full dry-season stack -- this is what
    generate_mean_std_by_aoi() now calls instead of stack_images() for
    the actual baseline fit. stack_images() itself is unchanged and
    still used elsewhere (e.g. scripts/verification/
    benchmark_full_pipeline_comparison.py).

    The alignment step (clip_xarray_using_id, onto stack_images()'s same
    forced common grid -- see its docstring for why) still runs
    concurrently via a thread pool, since reprojection/read, not the
    stack+reduce, was the actual memory bottleneck; only the fold into
    the running accumulators is strictly one-scene-at-a-time.

    Verified to reproduce stack_images()-then-.mean()/.std() exactly
    (within floating-point tolerance) in
    tests/test_preprocessing.py::TestComputeDryBaselineStats.

    Returns
    -------
    dict with keys:
        'vv': {'mean': DataArray, 'std': DataArray}
        'vh': {'mean': DataArray, 'std': DataArray}
        'grid_ref': DataArray
            The first aligned VV scene (after its raster-artifact 'band'
            dim is squeezed off, see above) with a size-1 leading 'band'
            dim added back, to match stack_images()'s (band, y, x) shape
            -- kept only as a coords/CRS/grid reference for detectors
            that don't fit a real baseline (requires_baseline_fitting=
            False; see autofloods.generate_mean_std_by_aoi's docstring).
            Its pixel values are never read as statistics.
    """
    if max_workers is None:
        max_workers = _DEFAULT_MAX_WORKERS

    items = list(clipped_dict.values())
    ref = items[0]['vv_ds']

    def _align_one(item):
        return {
            'vv_ds': clip_xarray_using_id(
                data_xarray=item['vv_ds'],
                grid_shapefile_path=grid_shapefile_path,
                aoi_id=id,
                ref_xarray=ref,
                cell_size=cell_size,
            ),
            'vh_ds': clip_xarray_using_id(
                data_xarray=item['vh_ds'],
                grid_shapefile_path=grid_shapefile_path,
                aoi_id=id,
                ref_xarray=ref,
                cell_size=cell_size,
            )
        }

    vv_state = None
    vh_state = None
    grid_ref = None

    # A bounded sliding window, not executor.map(): map() submits every
    # task up front, so worker threads can (and in practice do) race
    # ahead of the main thread's fold loop and finish far more scenes
    # than have been consumed yet -- each finished-but-unconsumed result
    # sits fully in memory until read, which silently reproduces the
    # exact "everything in memory at once" problem this function exists
    # to avoid. Submitting only one replacement task per consumed result
    # caps in-flight + completed-but-unconsumed scenes at max_workers,
    # regardless of how many total scenes there are.
    with concurrent.futures.ThreadPoolExecutor(max_workers=max_workers) as executor:
        remaining = iter(items)
        in_flight = set()
        for item in itertools.islice(remaining, max_workers):
            in_flight.add(executor.submit(_align_one, item))

        while in_flight:
            done, in_flight = concurrent.futures.wait(
                in_flight, return_when=concurrent.futures.FIRST_COMPLETED
            )
            for future in done:
                aligned = future.result()
                vv = aligned['vv_ds'].where(aligned['vv_ds'] < NODATA_SENTINEL_THRESHOLD, np.nan)
                vh = aligned['vh_ds'].where(aligned['vh_ds'] < NODATA_SENTINEL_THRESHOLD, np.nan)

                # Every scene read via utils.open_rasterio_with_retry()
                # (both OPERASource and MPCSource) carries a real, incidental
                # 'band' dim of size 1 -- an artifact of opening a
                # single-band GeoTIFF/VRT via rioxarray, not a "which scene"
                # axis -- and clip_xarray_using_id()'s .interp() regrid
                # passes it through unchanged. Squeeze it off here so the
                # Welford accumulators end up as plain (y, x), matching the
                # old vv_stack.mean(axis=0)/.std(axis=0) contract exactly
                # (verified in tests/test_preprocessing.py::
                # TestComputeDryBaselineStats). Without this, grid_ref's
                # expand_dims(band=[0]) below raises "Dimension band
                # already exists" -- caught on a real Colab run, since
                # every synthetic test fixture used a (y, x)-only array
                # that never had this dim to begin with.
                if 'band' in vv.dims:
                    vv = vv.squeeze('band', drop=True)
                if 'band' in vh.dims:
                    vh = vh.squeeze('band', drop=True)

                if grid_ref is None:
                    grid_ref = vv.expand_dims(band=[0])

                vv_state = _welford_init(vv) if vv_state is None else vv_state
                vh_state = _welford_init(vh) if vh_state is None else vh_state
                vv_state = _welford_update(vv_state, vv)
                vh_state = _welford_update(vh_state, vh)
                del aligned, vv, vh
                # rioxarray/xarray objects (CRS, index caches) hold
                # internal reference cycles that plain refcounting can't
                # free -- without an explicit collect, discarded aligned
                # scenes pile up as cyclic garbage until Python's gen0
                # threshold happens to trigger, defeating the bounded
                # window above (confirmed via a real peak-memory
                # regression test: gc.collect() found hundreds of
                # collectable-but-uncollected objects after a 60-scene
                # run without this call).
                gc.collect()

                next_item = next(remaining, None)
                if next_item is not None:
                    in_flight.add(executor.submit(_align_one, next_item))

    vv_mean, vv_std = _welford_finalize(vv_state, min_n=min_n)
    vh_mean, vh_std = _welford_finalize(vh_state, min_n=min_n)

    return {
        'vv': {'mean': vv_mean, 'std': vv_std},
        'vh': {'mean': vh_mean, 'std': vh_std},
        'grid_ref': grid_ref,
    }


def compute_dry_baseline_stats_from_paths(path_dict, max_workers=None, min_n=DEFAULT_MIN_BASELINE_DATES):
    """
    Same Welford's-algorithm fold as compute_dry_baseline_stats(), but
    reading each scene from a persistent per-scene disk cache
    (flood_mapper.read_scenes()'s default streaming path -- one file per
    scene, band=['vv_ds', 'vh_ds'], already reprojected+clipped onto
    AOI `id`'s final grid and nodata-masked at cache-write time) instead
    of aligning an in-memory dict of arrays. No separate align step is
    needed here -- read_scenes() already put each cached scene on the
    correct grid via the same clip_xarray_using_id() call
    compute_dry_baseline_stats()'s own align step uses, so loading is
    the only per-scene work before folding. The nodata mask is
    re-applied anyway (harmless/idempotent on already-masked data) to
    keep this function's fold logic identical to the in-memory version,
    rather than relying on cache-write-time masking alone.

    Bounded sliding window, same pattern as compute_dry_baseline_stats():
    only the running accumulators plus whichever cached scenes are
    concurrently being loaded (bounded by max_workers) are ever resident
    at once.

    Parameters
    ----------
    path_dict : dict[str, str]
        {scene_id: path to that scene's cached .nc}.
    max_workers : int or None
        Thread pool size for concurrent per-scene cache loads. None
        (default) resolves to _DEFAULT_MAX_WORKERS (2) -- see this
        module's own _DEFAULT_MAX_WORKERS comment for the measured
        tradeoff.

    Returns
    -------
    Same shape as compute_dry_baseline_stats(): dict with 'vv', 'vh'
    (each {'mean':.., 'std':..}), and 'grid_ref'.
    """
    if max_workers is None:
        max_workers = _DEFAULT_MAX_WORKERS

    paths = list(path_dict.values())

    def _load_one(path):
        scene = xr.load_dataarray(path)
        return {'vv_ds': scene.sel(band='vv_ds'), 'vh_ds': scene.sel(band='vh_ds')}

    vv_state = None
    vh_state = None
    grid_ref = None

    with concurrent.futures.ThreadPoolExecutor(max_workers=max_workers) as executor:
        remaining = iter(paths)
        in_flight = set()
        for path in itertools.islice(remaining, max_workers):
            in_flight.add(executor.submit(_load_one, path))

        while in_flight:
            done, in_flight = concurrent.futures.wait(
                in_flight, return_when=concurrent.futures.FIRST_COMPLETED
            )
            for future in done:
                aligned = future.result()
                vv = aligned['vv_ds'].where(aligned['vv_ds'] < NODATA_SENTINEL_THRESHOLD, np.nan)
                vh = aligned['vh_ds'].where(aligned['vh_ds'] < NODATA_SENTINEL_THRESHOLD, np.nan)

                if 'band' in vv.dims:
                    vv = vv.squeeze('band', drop=True)
                if 'band' in vh.dims:
                    vh = vh.squeeze('band', drop=True)

                if grid_ref is None:
                    grid_ref = vv.expand_dims(band=[0])

                vv_state = _welford_init(vv) if vv_state is None else vv_state
                vh_state = _welford_init(vh) if vh_state is None else vh_state
                vv_state = _welford_update(vv_state, vv)
                vh_state = _welford_update(vh_state, vh)
                del aligned, vv, vh
                gc.collect()

                next_path = next(remaining, None)
                if next_path is not None:
                    in_flight.add(executor.submit(_load_one, next_path))

    vv_mean, vv_std = _welford_finalize(vv_state, min_n=min_n)
    vh_mean, vh_std = _welford_finalize(vh_state, min_n=min_n)

    return {
        'vv': {'mean': vv_mean, 'std': vv_std},
        'vh': {'mean': vh_mean, 'std': vh_std},
        'grid_ref': grid_ref,
    }


def clip_xarray_using_id(data_xarray, grid_shapefile_path, aoi_id, ref_xarray, buffer=None, slope=False, cell_size=30):
    """
    Reproject `data_xarray` to AOI `aoi_id`'s UTM zone and resample it
    onto a fixed, explicit pixel grid (`cell_size` meters, origin from
    the AOI polygon's own bounds) via .interp() -- this is what makes
    independently-reprojected scenes/layers stackable pixel-for-pixel,
    and what keeps a tile's grid identical across every run regardless
    of which scenes/years produced the input data.

    cell_size is always caller-supplied rather than derived from
    `ref_xarray`'s own metadata, since GDAL's reproject() computes a
    slightly different resolution per scene call, which would otherwise
    compound into cross-scene/cross-year grid drift. Default (30) matches
    OPERA RTC-S1's native resolution, the current primary data source;
    pass a different value for another source/resolution.

    buffer, if set, buffers the AOI polygon (in its own UTM, meters)
    before clipping -- used for slope, whose kernel needs pixels beyond
    the tile edge to avoid starving edge cells of neighbors.

    slope=True additionally resamples to ref_xarray's own bounds first
    (slope's DEM-derived grid needs this extra step; VV/VH scenes don't).

    Parameters
    ----------
    data_xarray : xarray.DataArray
        Array to reproject and resample; any input CRS.
    grid_shapefile_path : str
        Path to the tile grid shapefile/geopackage used to resolve aoi_id's UTM zone and bounds.
    aoi_id : str
        AOI/tile ID to clip to.
    ref_xarray : xarray.DataArray
        Reference array providing bounds when slope=True.
    buffer : float, optional
        Buffer distance in meters (AOI's own UTM), for slope's kernel padding.
    slope : bool, optional
        If True, resample to ref_xarray's own bounds before the final regrid.
    cell_size : float, optional
        Output pixel size in meters. Default 30 (OPERA RTC-S1 native resolution).

    Returns
    -------
    xarray.DataArray
        Reprojected array resampled onto the tile's fixed cell_size grid.
    """
    # extract target extent from the grid polygon
    gdf = gpd.read_file(grid_shapefile_path)
    gdf = gdf.loc[gdf['ID'].isin([aoi_id])]
    tile_utm_zone = zone_to_epsg(gdf['zone'].values[0])
    gdf = gdf.to_crs(tile_utm_zone)

    # perform buffer if required (for slope smoothing using kernel)
    if buffer:
        gdf['geometry'] = gdf.buffer(buffer)

    # clipping slope requires bounding box from ref xarray before using gdf extent
    # NOTE on fill_value='extrapolate': reproject() computes its output
    # grid from the transformed corner coordinates of the source array,
    # which can fall a hair short of the AOI's true bounding box at the
    # tile's edge (a reprojection rounding effect, not missing data).
    # Without extrapolation, .interp() returns NaN for any target grid
    # point that lands even slightly outside that computed source extent
    # -- producing a spurious 1-pixel-wide NaN column/row at the tile
    # boundary that silently propagates into the dry-season baseline and
    # then into the classified output as a false "not flooded" (0) rather
    # than real data. The gap is sub-pixel, so extrapolating from the
    # nearest valid neighbor is safe here.
    if slope:
        x_min, y_min, x_max, y_max = ref_xarray.rio.bounds()
        data_xarray = data_xarray.rio.reproject(tile_utm_zone).interp(
            x=np.arange(x_min, x_max, cell_size),
            y=np.arange(y_max, y_min, -cell_size),
            kwargs={'fill_value': 'extrapolate'},
            )
    x_min, y_min, x_max, y_max = gdf.total_bounds

    # Resample dem DataArray to the common extent and resolution
    return data_xarray.rio.reproject(tile_utm_zone).interp(
        x=np.arange(x_min, x_max, cell_size),
        y=np.arange(y_max, y_min, -cell_size),
        kwargs={'fill_value': 'extrapolate'},
    )

# define a function to calculate relative slope
def compute_slope(dem_xarray, grid_shapefile_path, aoi_id, ref_xarray, buffer=None, nodata=0, cell_size=30):
    """
    Compute raw (unsmoothed) slope from `dem_xarray` (xrspatial.slope,
    degrees). `nodata` fills any NaN slope pixel (from a DEM gap) so it
    doesn't get silently treated as "masked out, not flooded" wherever
    map_floods()'s relative-slope threshold is later applied (NaN <
    threshold is always False) -- kept for continuity with the prior
    behavior even without a neighborhood kernel to protect from NaN
    propagation. `buffer` (meters, in the AOI's own UTM zone) must
    match the buffer used when the DEM was downloaded (download_nasadem
    via a buffered bbox) -- kept in sync by flood_mapper.prepare_slope(),
    which passes the same buffer to both.

    Replaces the former smoothen_slope(), which additionally ran a
    buffer-sized mean-filter kernel over the slope via
    sklearn.feature_extraction.image.extract_patches_2d -- removed
    entirely (2026-09-05), not just skipped, because that function
    materializes a full-size array copy for every overlapping kernel
    window position rather than using an O(1)-memory sliding-window
    filter: for a real ~100km tile at the default buffer=500/cell_size=30
    (33x33 kernel), this required ~101 GB, an out-of-memory crash
    confirmed independent of (and much larger than) the dry-season-
    baseline and DEM-read memory issues fixed the same night. See
    CLAUDE.md's Future To-Dos for the slope_thd tuning caveat this
    leaves open: map_floods()'s default (15 degrees, matching Global
    Flood Mapper -- see that method's own docstring) was tuned against
    GFM's own (smoothed) slope computation, not necessarily validated
    against this codebase's raw/unsmoothed slope, and the deprecated
    autofloods.mapfloods.map_floods() free function's docstring does
    describe the threshold as applying to "smoothed relative slope" --
    flagged, not resolved here.

    cell_size is the same explicit, forced grid resolution used
    throughout this module (see clip_xarray_using_id's docstring).
    """
    # clip the dem to the buffered GDF
    dem_xarray_clipped = clip_xarray_using_id(
        data_xarray=dem_xarray,
        grid_shapefile_path=grid_shapefile_path,
        aoi_id=aoi_id,
        ref_xarray=ref_xarray,
        buffer=buffer,
        cell_size=cell_size,
    )

    # calculate the slope
    slope_xarray = xrspatial.slope(dem_xarray_clipped.squeeze())

    return slope_xarray.fillna(nodata)















