# autofloods/__init__.py

"""
Core orchestrator for the AutoFloods SAR flood-mapping pipeline.
See flood_mapper for the pipeline entry point and method call order.
"""

from importlib.metadata import version as _pkg_version

import geopandas as gpd
import autofloods.utils
import autofloods.preprocessing
import autofloods.postprocessing
import autofloods.mapfloods
import autofloods.sources as sources
import autofloods.detectors as detectors
import autofloods.grid as grid
from datetime import datetime
import os, json, shutil
import concurrent.futures
import gc
import itertools
import logging
import warnings
import xarray as xr
import numpy as np
import rasterio
from rasterio.enums import Resampling
from tqdm.auto import tqdm

__version__ = _pkg_version("autofloods")

# A real, named logger (not the root logger -- logging.basicConfig()
# is deliberately not used here, since that would mutate global
# logging state and could clobber a user's own app-wide configuration)
# with a default handler so one-line pipeline status messages print
# out of the box in a notebook/script with zero setup. Still fully
# standard logging: a user can silence this with
# logging.getLogger('autofloods').setLevel(logging.WARNING), redirect
# it by replacing .handlers, or mute it entirely with .disabled = True.
# `if not logger.handlers` guards against stacking duplicate handlers
# on a notebook re-import (e.g. autoreload).
logger = logging.getLogger('autofloods')
if not logger.handlers:
    _handler = logging.StreamHandler()
    _handler.setFormatter(logging.Formatter('%(message)s'))
    logger.addHandler(_handler)
logger.setLevel(logging.INFO)
logger.propagate = False
#DEM_OUTFILE = r'nasadem_aoi_id.nc'
SLOPE_OUTFILE = r'slope_aoi_id.nc'

# Default concurrency for every max_workers/reproject_max_workers
# parameter across this class (read_scenes, prepare_wet_scenes,
# generate_mean_std_by_aoi, prepare_slope) when the caller leaves them
# at None. Chosen for low memory use on an unknown machine, not
# throughput: a real sweep on a 49-scene tile-year measured 14.35 GB
# peak RSS at the old CPU-count-derived defaults (6, 7) versus 8.42 GB
# at (2, 2) -- roughly 2x wall-clock for that ~39% memory reduction.
# Peak memory in the bounded read/reproject pipeline is bounded by this
# concurrency window (see read_scenes()'s docstring), so this is the
# single knob that trades memory for speed. Previously these fell back
# to utils.default_max_workers() (CPU count - 1), which could default
# to a much wider window on a many-core shared node than a first run on
# an unfamiliar machine should risk -- that function is unchanged and
# still available for anyone who wants the old CPU-scaled behavior
# explicitly (pass it as the argument value).
DEFAULT_MAX_WORKERS = 2

# NOTE: the path templates below (JSON, mean/std, flood raster/vector/image
# outputs, and the folder list) are no longer module-level constants -- they
# are computed per-instance in flood_mapper.generate_defaults() from
# self.output_dir (or the historical '../output' / '../resources' relative
# paths if output_dir isn't given), so that every flood_mapper instance can
# write to its own isolated location. See generate_defaults() for the
# instance attributes this produces: self.output_base, self.resources_base,
# self.folders_to_create, and the *_outfile template attributes.


# create a class object to bring together all the pieces
def _json_default(o):
    """json.dump fallback for numpy scalars (e.g. an int32 AOI id read from a GeoPackage)."""
    if isinstance(o, np.generic):
        return o.item()
    raise TypeError(f'Object of type {type(o).__name__} is not JSON serializable')


class flood_mapper():
    """
    Orchestrates the full Z-score SAR flood-mapping pipeline for one or
    more AOI tiles: search + read dry-season Sentinel-1 scenes, fit a
    per-pixel VV/VH baseline, compute a terrain-slope mask, search + read
    wet-season scenes, classify them against the baseline, and aggregate
    the result into per-date, per-month, and per-scene-count rasters.

    Methods are called in this order for a full run (see scripts/
    run_autofloods.py or autofloods.campaign.run_tile_year for working
    examples). Default, the streaming pipeline (cache_scenes=False,
    OPERASource): no scene is cached, each date is composited onto the
    tile grid, classified and written as one uint8 class raster:

        get_dry_dates() -> generate_dry_date_ranges() -> get_s1_items('dry')
        -> get_s1_items('wet') -> prepare_slope() -> run_streaming()
        -> merge_floods_by_date() -> generate_number_of_scenes() -> monthly_sum()

    Cached pipeline (cache_scenes=True; required for MPCSource): every
    scene is reprojected once to a NetCDF cache, so map_floods() can be
    rerun with other thresholds without downloading again:

        get_dry_dates() -> generate_dry_date_ranges() -> get_s1_items('dry')
        -> read_scenes('dry') -> generate_mean_std_by_aoi() -> prepare_slope()
        -> prepare_wet_scenes() -> map_floods() -> merge_floods_by_date()
        -> generate_number_of_scenes() -> monthly_sum()

    Each stage's output is cached to disk under `output_dir` (mean/std
    and dry/wet-season scenes as NetCDF, everything else as GeoTIFF/COG)
    and reloaded rather than recomputed on a later run for the same
    tile/date range -- see is_fully_processed()/expected_monthly_outfile()
    to check a tile's completion status upfront, and
    already_processed_aoi_ids (set in generate_defaults()) for the
    per-baseline resume mechanism. read_scenes()'s per-(AOI, scene)
    cache (self.wet_scene_paths) means map_floods() can be re-run any
    number of times with different thresholds without re-triggering
    prepare_wet_scenes()'s read/reproject work.

    Swappable via `source`/`detector`: any autofloods.sources.STACSource
    (MPCSource, OPERASource) and any autofloods.detectors.FloodDetector
    (currently only ZScoreDetector) plug in without changing this class.
    """

    def __init__(self, grid_shapefile=None, grid_id_list=None, dry_date_col='dry_month', id_col='ID',
                 dry_years=list(range(2015, 2021)), wet_duration=['2020/07', '2020/09'], slope_dir=None,
                 source=None, detector=None, output_dir=None, cell_size=30,
                 aoi=None, grid_mode=None, grid_tile_size_km=None, grid_dry_months=None,
                 keep_intermediate_in_memory=False, cache_scenes=False):
        """
        Construct a flood_mapper and create its output directory tree.
        See the module-level pipeline overview in this class's docstring
        for the full method call sequence.

        Parameters
        __________
        grid_shapefile                  : str, optional
                                          Path to the shapefile containing grid information.
                                          Required unless `aoi` is given instead, in which case
                                          a grid is generated on the fly (see `aoi` below).
        grid_id_list                    : list, optional
                                          List of grid IDs to process. Required when
                                          `grid_shapefile` is given; if omitted when a grid is
                                          generated from `aoi`, defaults to every generated tile.
        dry_date_col                    : str
                                          Column name for dry month information in the shapefile (default: 'dry_month').
        id_col                          : str
                                          Column name for grid IDs in the shapefile (default: 'ID').
        dry_years                       : list
                                          List of dry years to consider (default: range from 2015 to 2020).
        wet_duration                    : list
                                          List of wet duration in the format 'YYYY/MM' (default: ['2020/07', '2020/09']).
        slope_dir                       : str
                                          Directory where slope calculated from the downloaded DEM will be stored. (default: None).
        source                          : autofloods.sources.STACSource
                                          STAC data source to search and retrieve imagery from
                                          (default: autofloods.sources.OPERASource(), which
                                          needs a NASA Earthdata Login in ~/.netrc -- run
                                          `autofloods-setup` once; MPCSource() needs no login
                                          but supports the cached pipeline only).
        detector                        : autofloods.detectors.FloodDetector
                                          Flood detection backend to fit a baseline and classify
                                          scenes with (default: autofloods.detectors.ZScoreDetector()).
        output_dir                      : str
                                          Root directory for all outputs and cache files (JSON
                                          scene caches, mean/std layers, slope masks, flood
                                          rasters/vectors/images). If None (default), preserves
                                          the historical behavior of writing under '../output/'
                                          and '../resources/' relative to the working directory.
                                          If set, everything is written under this single path
                                          instead -- intended for isolating concurrent SLURM jobs
                                          from each other, one output_dir per job.
        cell_size                       : int
                                          Pixel size in meters (in each tile's own UTM zone)
                                          that every reprojection in the pipeline is forced
                                          onto, regardless of source scene resolution -- keeps
                                          a tile's grid identical across runs/years (default
                                          30 matches OPERA RTC-S1's native resolution; see
                                          preprocessing.clip_xarray_using_id for details).
        aoi                              : str, geopandas.GeoDataFrame, or shapely geometry, optional
                                          Area of interest boundary to generate a tiling grid
                                          from, instead of supplying a pre-made `grid_shapefile`
                                          (see autofloods.grid.generate_grid, which this calls
                                          internally). Either `grid_shapefile` or `aoi` must be
                                          given, not neither. The generated grid is written to
                                          `resources_base/generated_grid.gpkg` and used as if it
                                          had been passed via `grid_shapefile`.
        grid_mode                       : str, optional
                                          's2_mgrs', 'fishnet' or 'mgrs_approx', passed to generate_grid when
                                          `aoi` is given. Defaults to 's2_mgrs' if `source` is an
                                          OPERASource (OPERA RTC-S1 is natively MGRS-tiled),
                                          otherwise 'fishnet'.
        grid_tile_size_km               : float, optional
                                          Tile size for grid_mode='fishnet', passed to
                                          generate_grid when `aoi` is given. Ignored for
                                          the MGRS modes (always 100km).
        grid_dry_months                 : str, optional
                                          Dry-season months (e.g. "04,05") stamped into every
                                          generated tile's `dry_date_col`, passed to
                                          generate_grid when `aoi` is given. Required in that
                                          case -- dry season is climate knowledge that can't be
                                          derived from AOI geometry alone.
        keep_intermediate_in_memory     : bool
                                          Default False -- the memory-conservative choice.
                                          read_scenes() never builds a full in-memory dict of
                                          every scene at all: it reads each dry/wet-season
                                          scene with bounded concurrency, reprojects it per AOI,
                                          writes it to a persistent per-(AOI, scene) disk cache
                                          (self.dry_scenes_cache_dir/self.wet_scenes_cache_dir),
                                          and discards it -- never more than max_workers raw
                                          scenes resident at once, regardless of how many
                                          scenes a tile-year has. self.slope (the per-tile
                                          slope raster) is likewise explicitly deleted (`del` +
                                          `gc.collect()`) once prepare_slope() finishes, and
                                          downstream steps that want that data again (e.g.
                                          map_floods()'s slope mask) re-read it from disk
                                          instead. This is the difference between crashing and
                                          not crashing on a memory-constrained environment
                                          (e.g. Google Colab's ~12-13GB), where this default is
                                          the safe choice.

                                          Set to True to keep every scene resident in memory
                                          instead (self.s1_dry_dict/self.s1_wet_dict, the
                                          original bulk-read behavior), and self.slope
                                          resident too: nothing is deleted, and downstream
                                          steps check the in-memory attribute first before
                                          falling back to a disk read. This trades memory for
                                          reduced repeated disk I/O -- recommended only on a
                                          machine with ample RAM (a dedicated HPC node, a local
                                          dev machine), where the extra memory this holds onto
                                          is not a concern. Do not use this on a constrained
                                          environment like Colab -- it is the opposite of what
                                          those environments need.

        Sets aoi_union/aoi_list (combined and per-AOI search bboxes), normalizes
        dry_years to a contiguous range, and populates already_processed_aoi_ids
        (AOIs whose dry-season baseline already exists on disk, set in
        generate_defaults()).

        `grid_shapefile` must have columns `id_col` (AOI ID), `dry_date_col`
        (comma-separated dry months, e.g. "04,05"), and `zone` (UTM zone number
        as a string, e.g. "45R") -- every tile's UTM target derives from `zone`.

        Examples
        --------
        >>> from autofloods import flood_mapper
        >>> fm = flood_mapper(
        ...     grid_shapefile='resources/india_utm_fishnet_buffer.gpkg',
        ...     grid_id_list=[321],
        ...     dry_years=[2024, 2024],
        ...     slope_dir='resources/slope/',
        ...     wet_duration=['2024/07', '2024/10'],
        ... )
        """
        self.id_key = id_col
        self.dry_date_col = dry_date_col
        self.keep_intermediate_in_memory = keep_intermediate_in_memory
        # cache_scenes=False (default): run_streaming() composites each date
        # straight onto the tile grid, classifies, writes one COG and
        # discards the inputs; no per-scene NetCDF cache is written.
        # cache_scenes=True: the previous read_scenes()/prepare_wet_scenes()/
        # map_floods() path, which keeps a reprojected NetCDF per scene.
        self.cache_scenes = cache_scenes
        # Set the first time _resolve_concurrency() falls back to the
        # default max_workers/reproject_max_workers for this instance,
        # so the "running with conservative defaults" notice logs once
        # per run (one flood_mapper instance, per this codebase's own
        # one-AOI-per-job convention) rather than once per call.
        self._default_concurrency_logged = False
        # OPERASource is the default since 0.1.0a29 (decision 2026-11-27): it is
        # the source the streaming pipeline and the published records use. It
        # needs a NASA Earthdata Login (see autofloods.preflight); MPCSource
        # remains available as an opt-in for cached reads without a login.
        self.source = source if source is not None else sources.OPERASource()
        self.detector = detector if detector is not None else detectors.ZScoreDetector(vv_thd=-2.5, vh_thd=-2.5)
        self.cell_size = cell_size
        self.dry_years = range(min(dry_years), max(dry_years)+1)
        self.wet_dates = [utils.string_to_date_range(wet_duration[0], wet_duration[1])]
        self.wet_yearmonths = [date_obj.strftime("%Y%m") for date_obj in self.wet_dates[0]]
        #self.dem_dir = dem_dir
        self.output_dir = output_dir
        # output_base and resources_base are historically two separate trees
        # ('../output' and '../resources'). When output_dir is set, both
        # collapse to that single root so every write for this instance
        # (cache files, mean/std, slope, flood outputs) is contained in one
        # isolated location.
        self.output_base = self.output_dir if self.output_dir else '../output'
        self.resources_base = self.output_dir if self.output_dir else '../resources'
        # slope_dir stays independently overridable, but if the caller didn't
        # set it explicitly and output_dir was given, default it inside
        # output_dir rather than the shared '../resources/slope' default.
        self.slope_dir = slope_dir if slope_dir is not None else (
            os.path.join(self.output_dir, 'slope') if self.output_dir else None
        )
        self.create_out_dirs()

        # grid_shapefile is required unless aoi is given, in which case a
        # grid is generated on the fly and used in its place -- additive
        # convenience path, doesn't change the grid_shapefile-based API.
        if grid_shapefile is None:
            if aoi is None:
                raise ValueError(
                    "Either grid_shapefile or aoi must be given. Pass an "
                    "existing grid file via grid_shapefile, or an AOI "
                    "boundary via aoi to generate one on the fly (see "
                    "autofloods.grid.generate_grid)."
                )
            if grid_dry_months is None:
                raise ValueError(
                    "grid_dry_months is required when generating a grid "
                    "from aoi -- dry season is climate knowledge that "
                    "can't be derived from AOI geometry alone (e.g. "
                    "grid_dry_months='04,05')."
                )
            resolved_mode = grid_mode if grid_mode is not None else (
                's2_mgrs' if isinstance(self.source, sources.OPERASource) else 'fishnet'
            )
            generated_grid_path = os.path.join(self.resources_base, 'generated_grid.gpkg')
            generated_grid = grid.generate_grid(
                aoi, mode=resolved_mode, tile_size_km=grid_tile_size_km,
                id_col=id_col, dry_date_col=dry_date_col,
            )
            # generate_grid() itself is purely geometric (geometry and
            # season-assignment are separate concerns) -- stamp the
            # single grid_dry_months value across every tile here, at
            # the flood_mapper convenience-layer level, then write the
            # file (output_path isn't passed to generate_grid() above
            # since the dry_date_col value has to be set first).
            generated_grid[dry_date_col] = grid_dry_months
            generated_grid.to_file(generated_grid_path)
            grid_shapefile = generated_grid_path
            if grid_id_list is None:
                grid_id_list = generated_grid[id_col].tolist()
        elif grid_id_list is None:
            raise ValueError("grid_id_list is required when grid_shapefile is given.")

        self.grid_shapefile_path = grid_shapefile
        self.selected_grid_id = grid_id_list

        self.generate_defaults()

    def create_out_dirs(self):
        """
        Build self.folders_to_create (the full output/resources directory tree
        for this instance) and create each folder on disk, including parents.
        """
        self.folders_to_create = [
            self.output_base,
            os.path.join(self.output_base, 'mean_std'),
            os.path.join(self.output_base, 'dry_scenes_cache'),
            os.path.join(self.output_base, 'wet_scenes_cache'),
            os.path.join(self.output_base, 'flood_raster'),
            os.path.join(self.output_base, 'flood_raster', 'monthlyadded'),
            os.path.join(self.output_base, 'flood_vector'),
            os.path.join(self.output_base, 'flood_image'),
            os.path.join(self.output_base, 'final_output'),
            os.path.join(self.resources_base, 'slope'),
        ]
        for folder in self.folders_to_create:
            # makedirs (not mkdir) so a fresh output_dir with missing parent
            # directories (e.g. a new per-job scratch path) is created
            # correctly in one step, not just its immediate leaf folder.
            os.makedirs(folder, exist_ok=True)

    def generate_defaults(self):
        """
        Compute per-instance search/output state derived from __init__ args:
        aoi_union/aoi_list (search bboxes), self.timestamp, the JSON cache and
        mean/std NetCDF path templates (dry/wet aoi_scene and scene_aoi JSON
        files, self.nc_outfile), and already_processed_aoi_ids -- AOI IDs whose
        dry-season baseline .nc already exists on disk and will be skipped and
        reloaded rather than recomputed. Called once at the end of __init__.
        """
        # this is for searching scenes
        self.aoi_union = utils.gpd_to_json(id_list=self.selected_grid_id, infile=self.grid_shapefile_path,
                                           separate=False, id_key=self.id_key)

        # this is to seggregate the search
        self.aoi_list = utils.gpd_to_json(id_list=self.selected_grid_id, infile=self.grid_shapefile_path,
                                          separate=True, id_key=self.id_key)

        # create timestamp to use later
        self.timestamp = datetime.now().strftime('%y%m%d_%H%M')

        # define export filenames
        dry_year_begin = min(self.dry_years)
        dry_year_end = max(self.dry_years)
        json_outfile = os.path.join(self.resources_base, '.json')
        nc_outfile = os.path.join(self.output_base, 'mean_std', 'aoi_id_vv_vh_mean_std.nc')
        self.dry_aoi_scene_json_file = json_outfile.replace('.json', f'{dry_year_begin}_{dry_year_end}_dry_aoi_scene.json')
        self.dry_scene_aoi_json_file = json_outfile.replace('.json', f'{dry_year_begin}_{dry_year_end}_dry_scene_aoi.json')
        self.wet_aoi_scene_json_file = json_outfile.replace('.json', f'{dry_year_begin}_{dry_year_end}_wet_aoi_scene.json')
        self.wet_scene_aoi_json_file = json_outfile.replace('.json', f'{dry_year_begin}_{dry_year_end}_wet_scene_aoi.json')
        self.nc_outfile = nc_outfile.replace('aoi_', f'{dry_year_begin}_{dry_year_end}_aoi_')
        self.dry_scenes_cache_dir = os.path.join(self.output_base, 'dry_scenes_cache')
        self.wet_scenes_cache_dir = os.path.join(self.output_base, 'wet_scenes_cache')

        # An AOI counts as "already processed" (dry-season baseline can be
        # skipped and reloaded from disk) only if its mean/std NetCDF
        # actually exists -- NOT if it merely appears as a key in the
        # dry-season scene-SEARCH cache (dry_aoi_scene_json_file). That
        # search cache is written by generate_scene_aoi_dict()/get_s1_items()
        # right after the STAC search completes -- long before the actual
        # (slow, network-bound, failure-prone) scene reads and baseline
        # computation happen. Using it as the "done" signal meant a job
        # killed or crashed anywhere after the search but before
        # generate_mean_std_by_aoi() finished left a resumed run believing
        # the AOI was fully done, silently skipping it -- which then
        # crashed generate_dry_date_ranges() with "min() arg is an empty
        # sequence" once dry_months lost its entry for that "already
        # processed" AOI. Checking for the .nc file itself -- the actual
        # completion artifact generate_mean_std_by_aoi() writes only after
        # it succeeds -- fixes this: a killed/restarted run now correctly
        # re-does exactly the AOIs that never finished, and skips (reloads
        # from disk via load_mean_std_by_aoi()) exactly the ones that did.
        self.old_dry_aoi_scene_dict = dict()
        if os.path.exists(self.dry_aoi_scene_json_file):
            with open(self.dry_aoi_scene_json_file) as f:
                self.old_dry_aoi_scene_dict = json.load(f)

        self.already_processed_aoi_ids = [
            id for id in self.selected_grid_id
            if os.path.exists(self.nc_outfile.replace('_id_', f'_{id}_'))
        ]

        if self.already_processed_aoi_ids:
            print(
                'Following AOI IDs have a completed dry-season baseline (.nc) on disk already. '
                'Will be skipped and reloaded from disk.\n',
                self.already_processed_aoi_ids
            )

    def get_dry_dates(self):
        """
        Read each AOI's dry season (grid_shapefile's `dry_date_col`, e.g.
        "04,05" -> [4, 5]) into self.dry_months, after dropping any AOI in
        already_processed_aoi_ids -- so an AOI whose baseline is already
        done contributes nothing to generate_dry_date_ranges()'s combined
        date range.

        Sets
        ----
        self.aoi_ids_to_process : list
            AOI IDs actually being (re)computed this run -- every
            requested ID minus already_processed_aoi_ids.
        self.dry_months : dict
            {aoi_id: [month_int, ...]}, sorted, only for AOIs in
            aoi_ids_to_process, e.g. {321: [4, 5]}.
        """

        gdf = gpd.read_file(self.grid_shapefile_path)
        gdf = gdf.loc[gdf[self.id_key].isin(self.selected_grid_id)]

        # remove polygons that have already been processed to save time
        if not self.already_processed_aoi_ids == None:
            gdf = gdf.loc[~gdf[self.id_key].isin(self.already_processed_aoi_ids)]

        self.aoi_ids_to_process = gdf[self.id_key].tolist()

        # extract dry months from the grid shapefile
        self.dry_months = gdf[
            [self.id_key, self.dry_date_col]
        ].groupby(self.id_key).first()[self.dry_date_col].to_dict()

        # convert months to number
        self.dry_months = {
            key: sorted([
                int(item)
                for item in (self.dry_months[key].split('-')[0].split('/')[0:1] + self.dry_months[key].split('-')[1].split('/')[0:1]
                             if '-' in self.dry_months[key] and '/' in self.dry_months[key]
                             else self.dry_months[key].split(','))
                ])
            for key in self.dry_months.keys()
        }

        logger.info(f'Dry season set for {len(self.dry_months)} AOI(s): {self.dry_months}')

    def generate_dry_date_ranges(self):
        """
        Turn self.dry_months (per-AOI) into self.dry_dates: one
        (start, end) date range per year in dry_years, covering the union
        of every AOI's dry months -- i.e. if different AOIs in this batch
        have different dry months, the earliest-to-latest month across
        all of them is used for every AOI's search, not each AOI's own
        narrower window. Fine when processing one AOI at a time (the
        production pattern -- see scripts/bihar2024_tile.py); worth
        knowing if you pass grid_id_list with AOIs on very different
        dry-season calendars.

        Sets
        ----
        self.dry_dates : list
            One (start_date, end_date) tuple per year in dry_years,
            covering the union of every AOI's dry months. `[]` (empty)
            if every requested AOI was already fully processed (see
            self.dry_months, set by get_dry_dates()) -- downstream
            get_s1_items(dry_wet='dry')/read_scenes(dry_wet='dry') then
            run as harmless no-ops on that empty range.
        """

        if not self.dry_months:
            # Every requested AOI already has a completed dry-season
            # baseline on disk (see already_processed_aoi_ids in
            # generate_defaults()), so get_dry_dates() filtered all of
            # them out of self.dry_months -- there's no dry-season date
            # range left to generate. This is the partial-resume case: a
            # tile whose baseline finished in a prior run but crashed
            # before completing wet-season processing. Skipping here
            # (instead of crashing on min()/max() of an empty sequence)
            # lets get_s1_items()/read_scenes(dry_wet='dry') run as
            # harmless no-ops on an empty date range, and
            # generate_mean_std_by_aoi() reload the baseline from disk
            # via load_mean_std_by_aoi() as usual.
            self.dry_dates = []
            logger.info(
                'All requested AOIs already have a completed dry-season baseline -- '
                'skipping dry-season date range generation.'
            )
            return

        month_start = min([
            item
            for list_item in self.dry_months.values()
            for item in list_item
        ])
        month_end = max([
            item
            for list_item in self.dry_months.values()
            for item in list_item
        ])

        self.dry_dates = [
            utils.string_to_date_range(
                f'{year}/{month_start:02d}',
                f'{year}/{month_end:02d}'
            )
            for year in self.dry_years
            ]

        logger.info(
            f'Dry-season search range: {self.dry_dates[0][0]} to {self.dry_dates[-1][1]} '
            f'({len(self.dry_years)} year(s))'
        )

    def get_s1_items(self, dry_wet='dry', verbose=False):
        """
        STAC-search `self.source` over the combined AOI bbox (aoi_union)
        for dry_dates or wet_dates (per `dry_wet`), then split the results
        back out per-AOI via generate_scene_aoi_dict() -- one combined
        search rather than one per AOI, since AOIs in the same batch
        typically have overlapping/adjacent footprints.

        Sets (dry_wet='dry' shown; dry_wet='wet' sets the wet_ equivalents)
        ----
        self.dry_s1_scenes : list
            Flat list of found scenes (pystac.Item, or OperaPass for
            OPERASource) -- NOT the raw dict this method builds
            internally; generate_scene_aoi_dict() (called at the end of
            this method) replaces it with this flat list, which is what
            read_scenes() actually consumes.
        self.dry_aoi_scene_dict : dict
            {aoi_id: [scene_id, ...]} -- merged with any existing
            on-disk cache (self.dry_aoi_scene_json_file) rather than
            overwriting it, so scenes found in an earlier run for a
            different date range stay recorded.
        self.dry_scene_aoi_dict : dict
            {scene_id: [aoi_id, ...]}, same merge behavior.
        self.dry_skipped_ids : list
            AOI IDs whose prior cache entry was replaced by this run's
            (re-)search results.

        Writes
        ------
        self.dry_aoi_scene_json_file, self.dry_scene_aoi_json_file
            (or the wet_ equivalents) -- JSON mirrors of the two dicts
            above, under self.resources_base (== output_dir when set).
        """
        if dry_wet == 'dry':
            dates = self.dry_dates
        elif dry_wet == 'wet':
            dates = self.wet_dates

        s1_scenes = {
            aoi['properties'][self.id_key]:
            [
                item2
                for item1 in[
                self.source.search_sentinel1(
                    bbox=aoi,
                    start_date=date_start,
                    end_date=date_end
                )
                for (date_start, date_end) in dates
                ]
                for item2 in item1
                ]
            for aoi in self.aoi_union
            }

        
        if dry_wet == 'dry':
            self.dry_s1_scenes = s1_scenes
        elif dry_wet == 'wet':
            self.wet_s1_scenes = s1_scenes

        # generate scene_aoi dictionaries
        # It could be that the ID does not have any wet scene, this is a bug and needs to be fixed later
        self.generate_scene_aoi_dict(dry_wet=dry_wet, verbose=verbose)

        found_scenes = self.dry_s1_scenes if dry_wet == 'dry' else self.wet_s1_scenes
        logger.info(f'Found {len(found_scenes)} {dry_wet}-season scene(s)')


    def generate_scene_aoi_dict(self, dry_wet='dry', verbose=False):
        """
        Cross-reference this run's search results against each AOI's
        footprint (utils.seggregate_sentinel_search), then merge the
        result into the on-disk scene-lookup cache (dry_*_json_file or
        wet_*_json_file) rather than overwriting it -- so scenes found in
        an earlier run for a different date range stay recorded. Sets
        self.dry_aoi_scene_dict/self.dry_scene_aoi_dict (or the wet
        equivalents) as the final, merged mapping read_scenes() and
        downstream steps use -- these differ from the raw dicts
        seggregate_sentinel_search() returns once an on-disk cache exists.
        """
        if dry_wet == 'dry':
            aoi_scene_dict, scene_aoi_dict = utils.seggregate_sentinel_search(
                self.aoi_list, self.dry_s1_scenes
            )
            self.dry_s1_scenes = [item for item in list(self.dry_s1_scenes.values())[0]]
            aoi_scene_json_file = self.dry_aoi_scene_json_file
            scene_aoi_json_file = self.dry_scene_aoi_json_file
        elif dry_wet == 'wet':
            aoi_scene_dict, scene_aoi_dict = utils.seggregate_sentinel_search(
                self.aoi_list, self.wet_s1_scenes
            )
            self.wet_s1_scenes = [item for item in list(self.wet_s1_scenes.values())[0]]
            aoi_scene_json_file = self.wet_aoi_scene_json_file
            scene_aoi_json_file = self.wet_scene_aoi_json_file

        # export both aoi_scene and scene_aoi dictionaries
        ## neatly hand and export aoi_scene_json first
        skipped_ids = list()
        final_json_data = aoi_scene_dict
        if os.path.exists(aoi_scene_json_file):
            with open(aoi_scene_json_file) as f:
                old_content = json.load(f)

                # remove IDs in the old_json that are in the current search (deleting duplicates).
                # An EMPTY new list for an AOI that already has a persisted list is a
                # resume (the search was skipped because its baseline exists), not a
                # real 'no scenes' result: keep the old list in that case.
                for key in list(aoi_scene_dict.keys()):
                    if str(key) in old_content.keys():
                        if not aoi_scene_dict[key] and old_content[str(key)]:
                            del aoi_scene_dict[key]
                            continue
                        del old_content[str(key)]
                        skipped_ids.append(key)

                # merge new info with old content
                #final_json_data = old_content | aoi_scene_dict
                final_json_data = {**old_content, **aoi_scene_dict}

        # sort the dictionaries and the json files
        final_json_data = {utils.aoi_id_key(key): final_json_data[key] for key in final_json_data.keys()}
        final_json_data = {key: sorted(final_json_data[key]) for key in sorted(final_json_data)}

        with open(aoi_scene_json_file, 'w') as f:
            f.write(
                json.dumps(
                    final_json_data, indent=4)
            )
            f.write('\n')

        # repeat the same process for scene_aoi_json
        final_json_data = scene_aoi_dict
        if os.path.exists(scene_aoi_json_file):
            with open(scene_aoi_json_file) as f:
                old_content = json.load(f)

            # remove IDs in the old_json that are in the current search
            for key in scene_aoi_dict.keys():
                if key in old_content.keys():
                    scene_aoi_dict[key] = list(set(
                        scene_aoi_dict[key] + old_content[key]
                    ))
                    del old_content[key]

            #final_json_data = old_content | scene_aoi_dict
            final_json_data = {**old_content, **scene_aoi_dict}

        # sort the dictionaries and the json files
        final_json_data = {key: sorted(final_json_data[key]) for key in sorted(final_json_data)}

        with open(scene_aoi_json_file, 'w') as f:
            f.write(
                json.dumps(
                    final_json_data, indent=4)
            )
            f.write('\n')


        if verbose == True:
            for id in self.selected_grid_id:
                print(
                    f'ID: {id}, {len(aoi_scene_dict[id])} scenes found.'
                )

        if dry_wet == 'dry':
            self.dry_aoi_scene_dict, self.dry_scene_aoi_dict = aoi_scene_dict, scene_aoi_dict
            self.dry_skipped_ids = skipped_ids
        elif dry_wet == 'wet':
            self.wet_aoi_scene_dict, self.wet_scene_aoi_dict = aoi_scene_dict, scene_aoi_dict
            self.wet_skipped_ids = skipped_ids

    def _resolve_concurrency(self, **kwargs):
        """
        Resolve any of max_workers/reproject_max_workers left at their
        None default to DEFAULT_MAX_WORKERS, logging a one-time INFO
        notice the first time this instance falls back to the default
        for any of them. Values the caller passed explicitly (non-None)
        are returned unchanged and never trigger the notice or count
        toward it -- pass exactly the kwargs relevant to the calling
        method (e.g. only reproject_max_workers=... for
        generate_mean_std_by_aoi(), which has no max_workers of its
        own).

        Returns a dict with the same keys, each resolved to a concrete
        int.
        """
        resolved = {}
        used_default = False
        for name, value in kwargs.items():
            if value is None:
                resolved[name] = DEFAULT_MAX_WORKERS
                used_default = True
            else:
                resolved[name] = value
        if used_default and not self._default_concurrency_logged:
            logger.info(
                f'Running with max_workers={DEFAULT_MAX_WORKERS}, '
                f'reproject_max_workers={DEFAULT_MAX_WORKERS} for low memory use; '
                'on a machine with more RAM available, raising these will speed up '
                'processing considerably.'
            )
            self._default_concurrency_logged = True
        return resolved

    def _aoi_union_bounds_4326(self):
        """
        (minx, miny, maxx, maxy) in EPSG:4326 covering every AOI this
        flood_mapper instance is processing -- the same combined extent
        already used for the STAC search itself (self.aoi_union, a
        single-element GeoJSON-Polygon-like list from
        utils.gpd_to_json(separate=False)). Used to pass a windowed-read
        hint into read_scenes() -> preprocessing.read_sentinel1_stac() ->
        source.read_vv_vh() -- see MPCSource.read_vv_vh() for the source
        that actually honors it.
        """
        coords = self.aoi_union[0]['coordinates'][0]
        xs = [c[0] for c in coords]
        ys = [c[1] for c in coords]
        return (min(xs), min(ys), max(xs), max(ys))

    def read_scenes(self, dry_wet='dry', overview_level=3, max_workers=None, reproject_max_workers=None):
        """
        Download+read every scene found by get_s1_items() (self.dry_s1_scenes
        or self.wet_s1_scenes) via `self.source`, concurrently.
        `overview_level` is source-dependent -- MPCSource's COGs have an
        internal pyramid (lower = higher resolution); OPERASource ignores
        it (no pyramid, always native 30m). `max_workers` bounds read
        concurrency; `reproject_max_workers` bounds concurrent per-scene
        reprojection. Both default to None, resolved to
        DEFAULT_MAX_WORKERS (2) if left unset -- see that constant's
        module-level comment for the memory/throughput tradeoff this
        default was measured against. A one-time INFO log notes when
        this default is actually in use (see _resolve_concurrency()).

        keep_intermediate_in_memory=False (default): bounded two-stage
        pipeline -- reads are bounded by max_workers, and as each scene's
        raw read completes, it is immediately reprojected+clipped onto
        every AOI that needs it (bounded by reproject_max_workers),
        written to a persistent per-(AOI, scene) disk cache
        (self.dry_scenes_cache_dir/self.wet_scenes_cache_dir), and
        discarded -- never holding more than max_workers raw scenes (plus
        reproject_max_workers in-flight reprojections) resident at once,
        the same bounded-sliding-window pattern already used by
        preprocessing.compute_dry_baseline_stats()/utils.download_nasadem()/
        prepare_wet_scenes()'s own cache. A scene needed by more than one
        AOI in this run (rare -- production runs one AOI per job) is read
        from the network exactly once and fanned out, not re-read per
        AOI. The cache is resumable: a scene already cached (from an
        earlier run, or one interrupted mid-tile) is loaded from disk
        rather than re-read/re-reprojected.

        keep_intermediate_in_memory=True: unchanged, original behavior --
        bulk concurrent read, every scene resident at once, still in
        native CRS (see preprocessing.read_sentinel1_stac). For wet,
        prepare_wet_scenes() still separately builds self.wet_scene_paths
        from this bulk dict afterward, exactly as before -- map_floods()
        always reads scene_paths (file paths), regardless of this flag.

        Passes this run's combined AOI bounds (_aoi_union_bounds_4326())
        through to each raw read as a windowed-read hint -- MPCSource uses
        it to fetch only the intersecting portion of its COG assets over
        the network instead of the full scene; OPERASource ignores it.

        Sets (dry_wet='dry' shown; dry_wet='wet' sets the wet_ equivalents)
        ----
        Default (keep_intermediate_in_memory=False):

        self.dry_scene_paths : dict
            {aoi_id: {scene_id: path to that (AOI, scene)'s cached
            .nc}} -- what map_floods()/generate_mean_std_by_aoi()
            actually read from; there is no in-memory array form in
            this (default) path.
        self._dry_scene_valid_count_by_aoi : dict (private)
            {aoi_id: 2D numpy int array}, a per-pixel count of scenes
            with a VALID (non-NaN) observation, folded in one scene at
            a time. generate_number_of_scenes() reads the wet
            equivalent of this directly.

        keep_intermediate_in_memory=True:

        self.s1_dry_dict : dict
            {scene_id: {'vv_ds': DataArray, 'vh_ds': DataArray}},
            native CRS, every scene resident at once. self.dry_scene_paths
            is NOT set by this branch. generate_mean_std_by_aoi() deletes
            this attribute once it's done with it (unless
            keep_intermediate_in_memory is True, in which case it's left
            resident for the rest of this instance's life).

        Writes
        ------
        self.dry_scenes_cache_dir/self.wet_scenes_cache_dir : one
            reprojected NetCDF per (AOI, scene) -- only in the default
            (keep_intermediate_in_memory=False) path; nothing is written
            to this cache directory when the flag is True.
        """
        resolved = self._resolve_concurrency(max_workers=max_workers, reproject_max_workers=reproject_max_workers)
        max_workers, reproject_max_workers = resolved['max_workers'], resolved['reproject_max_workers']

        if dry_wet == 'dry':
            s1_scenes = self.dry_s1_scenes
            aoi_scene_dict = self.dry_aoi_scene_dict
        elif dry_wet == 'wet':
            s1_scenes = self.wet_s1_scenes
            aoi_scene_dict = self.wet_aoi_scene_dict

        aoi_bbox_4326 = self._aoi_union_bounds_4326()

        if self.keep_intermediate_in_memory:
            # Original bulk behavior, unchanged. This is I/O-bound
            # (network reads of remote COGs), not CPU-bound, so a thread
            # pool is used rather than a process pool: threads release
            # the GIL during I/O, and avoid the pickling/IPC cost of
            # shipping large xarray/rasterio objects back across process
            # boundaries. Each individual read already has its own
            # bounded timeout and retry (see
            # autofloods.utils.open_rasterio_with_retry); this adds
            # concurrency across scenes on top of that. max_workers is
            # kept modest (not unbounded) to avoid hammering the data
            # source with too many simultaneous requests.
            s1_combined = {}
            with concurrent.futures.ThreadPoolExecutor(max_workers=max_workers) as executor:
                futures = [
                    executor.submit(
                        preprocessing.read_sentinel1_stac, item, self.source, overview_level, aoi_bbox_4326,
                    )
                    for item in s1_scenes
                ]
                for future in tqdm(
                    concurrent.futures.as_completed(futures), total=len(futures),
                    desc=f'Reading {dry_wet}-season scenes', disable=None,
                ):
                    stac_id, stac_ds = future.result()
                    s1_combined[stac_id] = stac_ds

            if dry_wet == 'dry':
                self.s1_dry_dict = s1_combined
            elif dry_wet == 'wet':
                self.s1_wet_dict = s1_combined

            logger.info(f'Read {len(s1_combined)} {dry_wet}-season scene(s)')
            return

        self._stream_read_reproject_cache(
            dry_wet, s1_scenes, aoi_scene_dict, aoi_bbox_4326,
            overview_level, max_workers, reproject_max_workers,
        )

    def _stream_read_reproject_cache(self, dry_wet, s1_scenes, aoi_scene_dict, aoi_bbox_4326,
                                      overview_level, max_workers, reproject_max_workers):
        """
        Shared bounded two-stage read+reproject+cache pipeline behind
        read_scenes()'s default (keep_intermediate_in_memory=False) path
        -- see that method's docstring for the full contract. Used
        identically by both dry and wet. max_workers/reproject_max_workers
        are already resolved to concrete ints by read_scenes() before
        this is called.
        """
        cache_dir = self.dry_scenes_cache_dir if dry_wet == 'dry' else self.wet_scenes_cache_dir
        cache_prefix = 'dryscene' if dry_wet == 'dry' else 'wetscene'

        def _cache_path(aoi_id, scene_id):
            return os.path.join(cache_dir, f'{cache_prefix}_{aoi_id}_{scene_id}.nc')

        # (aoi_id, scene_id) pending pairs. A scene needed by 2+ AOIs in
        # this run (rare -- production runs one AOI per job) is read
        # from the network once and reprojected once per AOI, not
        # re-read per AOI -- `raw` is shared via ordinary Python
        # reference counting across every (aoi_id, scene_id) task that
        # needs it (each holds its own reference via closure/tuple), so
        # it's released automatically once the last one consumes it,
        # with no separate bookkeeping required.
        scene_id_to_item = {item.id: item for item in s1_scenes}
        pending_scene_ids = [
            scene_id for aoi_id in aoi_scene_dict for scene_id in aoi_scene_dict[aoi_id]
        ]
        aoi_ids_by_scene = {}
        for aoi_id in aoi_scene_dict:
            for scene_id in aoi_scene_dict[aoi_id]:
                aoi_ids_by_scene.setdefault(scene_id, []).append(aoi_id)

        def _cache_hit_aoi_ids(scene_id):
            return [aoi_id for aoi_id in aoi_ids_by_scene[scene_id] if os.path.exists(_cache_path(aoi_id, scene_id))]

        def _read_one(scene_id):
            _, raw = preprocessing.read_sentinel1_stac(
                scene_id_to_item[scene_id], self.source, overview_level, aoi_bbox_4326,
            )
            return scene_id, raw

        # Per-AOI UTM zone/clip geometry, computed once and reused across
        # every scene for that AOI -- only needed for dry's rough-reproject
        # step below (mirrors reproject_clip_stac()'s own per-id setup).
        _dry_gdf_cache = {}

        def _dry_gdf_and_zone(aoi_id):
            if aoi_id not in _dry_gdf_cache:
                gdf = gpd.read_file(self.grid_shapefile_path)
                gdf = gdf.loc[gdf[self.id_key].isin([aoi_id])]
                tile_utm_zone = autofloods.utils.tile_epsg(gdf.iloc[0])
                gdf = gdf.to_crs(tile_utm_zone)
                _dry_gdf_cache[aoi_id] = (gdf, tile_utm_zone)
            return _dry_gdf_cache[aoi_id]

        def _reproject_and_cache_one(aoi_id, scene_id, raw):
            cache_path = _cache_path(aoi_id, scene_id)
            if os.path.exists(cache_path):
                scene = xr.load_dataarray(cache_path)
            else:
                if dry_wet == 'dry':
                    # Dry's existing (keep_intermediate_in_memory=True)
                    # path does TWO regrid passes -- reproject_clip_stac()'s
                    # rough native->tile-UTM reproject+clip, THEN
                    # compute_dry_baseline_stats()'s own clip_xarray_using_id
                    # align onto the final explicit grid. Replicated here
                    # exactly (not collapsed into one pass) so this
                    # streaming path's output is bit-identical to that
                    # existing sequence, not just numerically close --
                    # clip_xarray_using_id's own resampling is not
                    # perfectly idempotent, so doing it once from native
                    # CRS instead of once-after-a-rough-reproject would
                    # give a different (still correct, but not identical)
                    # result. Wet has no such prior two-pass history --
                    # its own pre-existing single clip_xarray_using_id
                    # call is preserved unchanged in the else branch.
                    gdf, tile_utm_zone = _dry_gdf_and_zone(aoi_id)
                    rough_vv = raw['vv_ds'].rio.reproject(tile_utm_zone).rio.clip(gdf.geometry)
                    rough_vh = raw['vh_ds'].rio.reproject(tile_utm_zone).rio.clip(gdf.geometry)
                    vv_source, vh_source = rough_vv, rough_vh
                else:
                    vv_source, vh_source = raw['vv_ds'], raw['vh_ds']

                scene = xr.concat(
                    [
                        preprocessing.clip_xarray_using_id(
                            data_xarray=vv_source, grid_shapefile_path=self.grid_shapefile_path,
                            aoi_id=aoi_id, ref_xarray=vv_source, cell_size=self.cell_size,
                        ),
                        preprocessing.clip_xarray_using_id(
                            data_xarray=vh_source, grid_shapefile_path=self.grid_shapefile_path,
                            aoi_id=aoi_id, ref_xarray=vh_source, cell_size=self.cell_size,
                        ),
                    ], dim='band').assign_coords(band=['vv_ds', 'vh_ds'])
                scene = scene.where(scene < autofloods.preprocessing.NODATA_SENTINEL_THRESHOLD, np.nan)
                scene.to_netcdf(cache_path)
            valid_mask = ~np.any(np.isnan(scene.values), axis=0)
            return aoi_id, scene_id, cache_path, valid_mask

        scene_paths = {}
        valid_count_by_aoi = {}

        # Resumability at the read level, not just the reproject level:
        # a scene whose cache already exists for EVERY AOI needing it
        # skips the network read entirely (previously -- see wet's prior
        # cache-based design this generalizes -- a resumed run still
        # re-read every scene from the network even when every one of
        # its cache files already existed, only skipping the reproject).
        # Scenes needing at least one real read go through the bounded
        # read+reproject pipeline below; fully-cached scenes are loaded
        # straight from disk (still bounded by reproject_max_workers, no
        # network I/O at all).
        unique_scene_ids = list(dict.fromkeys(pending_scene_ids))
        fully_cached_scene_ids = [
            scene_id for scene_id in unique_scene_ids
            if len(_cache_hit_aoi_ids(scene_id)) == len(aoi_ids_by_scene[scene_id])
        ]
        scene_ids_needing_read = [s for s in unique_scene_ids if s not in set(fully_cached_scene_ids)]
        remaining_reads = iter(scene_ids_needing_read)

        with concurrent.futures.ThreadPoolExecutor(max_workers=max_workers) as read_executor, \
                concurrent.futures.ThreadPoolExecutor(max_workers=reproject_max_workers) as reproject_executor, \
                tqdm(total=len(pending_scene_ids), desc=f'Reading {dry_wet}-season scenes', disable=None) as pbar:

            reads_in_flight = {}
            # (aoi_id, scene_id, raw-or-None) reproject/cache-load tasks
            # not yet submitted because reproject_executor was already
            # at reproject_max_workers capacity.
            reproject_backlog = [
                (aoi_id, scene_id, None) for scene_id in fully_cached_scene_ids for aoi_id in aoi_ids_by_scene[scene_id]
            ]
            reprojects_in_flight = set()
            # Total raw-scene residency is bounded by max_workers (reads
            # in flight) + this cap on the reproject stage's own backlog
            # -- NOT by the number of scenes. Without this cap, reads
            # would race ahead of (typically slower, CPU-bound) reproject
            # work and pile up an unbounded number of completed-but-not-
            # yet-reprojected raw arrays in reproject_backlog, silently
            # reproducing the exact unbounded-residency bug this method
            # exists to fix. Caught via real before/after peak-memory
            # measurement on a real tile-year (2026-09-06): an earlier
            # version of this loop submitted a new read unconditionally
            # whenever any read completed, and measured HIGHER peak RSS
            # than the old bulk-read code it was meant to replace.
            backlog_cap = max(reproject_max_workers, 1)

            def _submit_from_backlog():
                while reproject_backlog and len(reprojects_in_flight) < reproject_max_workers:
                    aoi_id, scene_id, raw = reproject_backlog.pop(0)
                    reprojects_in_flight.add(
                        reproject_executor.submit(_reproject_and_cache_one, aoi_id, scene_id, raw)
                    )

            def _try_submit_reads():
                while (len(reads_in_flight) < max_workers
                       and len(reproject_backlog) + len(reprojects_in_flight) < backlog_cap):
                    next_scene_id = next(remaining_reads, None)
                    if next_scene_id is None:
                        return
                    reads_in_flight[read_executor.submit(_read_one, next_scene_id)] = next_scene_id

            _submit_from_backlog()
            _try_submit_reads()

            while reads_in_flight or reprojects_in_flight or reproject_backlog:
                pending_futures = set(reads_in_flight) | reprojects_in_flight
                done, _ = concurrent.futures.wait(pending_futures, return_when=concurrent.futures.FIRST_COMPLETED)

                for future in done:
                    if future in reads_in_flight:
                        scene_id = reads_in_flight.pop(future)
                        _, raw = future.result()
                        for aoi_id in aoi_ids_by_scene[scene_id]:
                            reproject_backlog.append((aoi_id, scene_id, raw))
                    else:
                        reprojects_in_flight.discard(future)
                        aoi_id, scene_id, cache_path, valid_mask = future.result()

                        scene_paths.setdefault(aoi_id, {})[scene_id] = cache_path
                        if aoi_id not in valid_count_by_aoi:
                            valid_count_by_aoi[aoi_id] = np.zeros(valid_mask.shape, dtype=int)
                        valid_count_by_aoi[aoi_id] += valid_mask.astype(int)
                        pbar.update(1)

                _submit_from_backlog()
                _try_submit_reads()

        n_scenes = sum(len(v) for v in scene_paths.values())
        if dry_wet == 'dry':
            self.dry_scene_paths = scene_paths
            self._dry_scene_valid_count_by_aoi = valid_count_by_aoi
        else:
            self.wet_scene_paths = scene_paths
            self._wet_scene_valid_count_by_aoi = valid_count_by_aoi

        logger.info(f'Read {n_scenes} {dry_wet}-season scene(s)')

    def generate_mean_std_by_aoi(self, reproject_max_workers=None, min_n=None):
        """
        Fit each AOI's dry-season Z-score baseline (self.detector.fit_baseline)

        min_n (int, optional): minimum number of valid dry-season dates a
        pixel needs for a baseline; pixels below it get NaN mean and std
        and therefore nodata in every classification. Defaults to
        preprocessing.DEFAULT_MIN_BASELINE_DATES (3). Recorded on the
        instance as self.baseline_min_n and written into output tags.
        from its dry scenes, write it to NetCDF, and load it into
        self.mean_std_by_aoi -- alongside any already-processed AOIs
        reloaded from disk (load_mean_std_by_aoi()).

        Per-pixel dry-season mean/std are computed by
        preprocessing.compute_dry_baseline_stats() via Welford's online
        algorithm, one aligned scene at a time -- not by concatenating
        every dry scene into one in-memory stack first (the old
        stack_images()-then-.mean()/.std() path, which held the full
        dry-season stack for a tile in memory at once; see that
        function's docstring for the previous behavior, still used
        elsewhere). Scenes are in decibels by this point, and any value at
        or above preprocessing.NODATA_SENTINEL_THRESHOLD (17 dB) is
        treated as nodata and masked to NaN per scene before it is folded
        into the running stats.

        If self.detector.requires_baseline_fitting is False, fit_baseline()
        is never called and no baseline .nc is written; mean_std_by_aoi[id]
        is set instead to compute_dry_baseline_stats()'s 'grid_ref' (the
        tile's first aligned dry-season VV scene), used purely as a
        CRS/grid reference by prepare_slope(), map_floods(),
        merge_floods_by_date(), and generate_number_of_scenes() -- it is NOT
        a statistical baseline and must not be read as one.

        reproject_max_workers is passed through to
        preprocessing.reproject_clip_stac()/compute_dry_baseline_stats()'s
        thread pools (CPU-bound reprojection concurrency) when
        keep_intermediate_in_memory=True (self.s1_dry_dict present) --
        defaults to None, resolved to DEFAULT_MAX_WORKERS (2) if left
        unset (see that constant's module-level comment). When False
        (default), read_scenes() has already read+reprojected+cached
        every dry scene per AOI (self.dry_scene_paths); this method just
        streams from that cache one scene at a time
        (preprocessing.compute_dry_baseline_stats_from_paths()), bounded
        by this same reproject_max_workers value (now governing
        concurrent cache-file loads rather than reprojections, since
        reprojection already happened at cache-write time).

        Sets
        ----
        self.mean_std_by_aoi : dict
            {aoi_id: DataArray}, for every AOI in self.selected_grid_id
            -- both newly fit this call AND any already-processed AOI
            reloaded from disk (load_mean_std_by_aoi(), called at the
            end of this method). If self.detector.requires_baseline_fitting
            is True (the normal case), each DataArray is a real Z-score
            baseline (band=['vv_mean', 'vv_std', 'vh_mean', 'vh_std']).
            If False, it's instead just compute_dry_baseline_stats()'s
            'grid_ref' array -- a CRS/grid reference, NOT a statistical
            baseline; do not read its pixel values as mean/std.

        Writes
        ------
        self.nc_outfile pattern (mean_std/<dry_year_begin>_<dry_year_end>_
            <id>_vv_vh_mean_std.nc) : one NetCDF per newly-fit AOI --
            only when requires_baseline_fitting is True. AOIs reloaded
            from disk via load_mean_std_by_aoi() aren't rewritten.

        Deletes
        -------
        self.s1_dry_dict, if present (i.e. keep_intermediate_in_memory
            was True during read_scenes()) -- deleted (with gc.collect())
            at the end of this call, UNLESS keep_intermediate_in_memory
            is True, in which case it's left resident for the rest of
            this flood_mapper instance's life.
        """
        self.baseline_min_n = int(min_n) if min_n is not None else preprocessing.DEFAULT_MIN_BASELINE_DATES
        reproject_max_workers = self._resolve_concurrency(
            reproject_max_workers=reproject_max_workers)['reproject_max_workers']
        ids_to_fit = [id for id in self.selected_grid_id if not id in self.already_processed_aoi_ids]

        if hasattr(self, 's1_dry_dict'):
            # keep_intermediate_in_memory=True: original behavior,
            # unchanged -- reproject from the bulk in-memory dict.
            reprojected_clipped_dry = {
                id: preprocessing.reproject_clip_stac(self.s1_dry_dict, self.dry_aoi_scene_dict,
                                                      self.grid_shapefile_path, id,
                                                      max_workers=reproject_max_workers)
                for id in tqdm(ids_to_fit, desc='Reprojecting dry-season scenes', disable=None)
            }
            dry_stats = {
                id: preprocessing.compute_dry_baseline_stats(
                    reprojected_clipped_dry[id], self.grid_shapefile_path, id,
                    max_workers=reproject_max_workers, cell_size=self.cell_size,
                    min_n=self.baseline_min_n,
                )
                for id in tqdm(reprojected_clipped_dry, desc='Fitting dry-season baseline', disable=None)
            }
        else:
            # Default: stream from read_scenes()'s persistent per-scene
            # disk cache (self.dry_scene_paths[id]) -- no separate align
            # step needed, since read_scenes() already put each cached
            # scene on the correct final grid.
            dry_stats = {
                id: preprocessing.compute_dry_baseline_stats_from_paths(
                    self.dry_scene_paths[id], max_workers=reproject_max_workers,
                    min_n=self.baseline_min_n,
                )
                for id in tqdm(ids_to_fit, desc='Fitting dry-season baseline', disable=None)
            }

        # calculate cell level baseline (Z-score: mean and std) for the dry scenes.
        # Skipped for detectors that don't fit a per-tile baseline at all
        # (e.g. a pretrained model that loads weights once, globally).
        if self.detector.requires_baseline_fitting:
            self.mean_std_by_aoi = {
                id: self.detector.fit_baseline(dry_stats[id]['vv'], dry_stats[id]['vh'])
                for id in dry_stats.keys()
            }
        else:
            # No real baseline is fit -- fit_baseline() is never called --
            # but downstream steps still need a CRS/grid reference for
            # this tile-year (see this method's docstring).
            self.mean_std_by_aoi = {
                id: dry_stats[id]['grid_ref'] for id in dry_stats.keys()
            }
        dry_stats = None


        # save the cell level mean and std to different files (separate for each ID)
        if self.detector.requires_baseline_fitting:
            for id in self.mean_std_by_aoi:
                outfile = self.nc_outfile.replace('_id_', f'_{id}_')
                self.mean_std_by_aoi[id].to_netcdf(outfile)

        self.load_mean_std_by_aoi()

        # self.s1_dry_dict (every dry-season scene's raw VV/VH arrays,
        # set by read_scenes() only when keep_intermediate_in_memory=True
        # -- the default path never creates it at all, streaming from
        # self.dry_scene_paths instead) is never read again after the
        # reprojected_clipped_dry comprehension above -- nothing else in
        # the pipeline references it. Left alive, it stays fully
        # resident for the rest of this flood_mapper instance's life
        # (prepare_slope(), map_floods(), everything after), for no
        # reason. gc.collect() matters here, not just del: xarray/
        # rioxarray objects (CRS wrappers, index caches) hold internal
        # reference cycles plain refcounting can't free promptly --
        # confirmed with the same measurement approach (real .nbytes
        # sums, not just "deleted") when this was fixed for
        # compute_dry_baseline_stats()'s per-scene fold loop.
        # keep_intermediate_in_memory=True skips this -- nothing
        # downstream currently reads self.s1_dry_dict again either way,
        # so True's only effect here is simply not freeing it (see the
        # constructor docstring for the memory/IO tradeoff this flag is
        # for).
        if not self.keep_intermediate_in_memory and hasattr(self, 's1_dry_dict'):
            del self.s1_dry_dict
            gc.collect()

        logger.info(
            f'Baseline fit complete for {len(self.mean_std_by_aoi)} AOI(s): '
            f'{sorted(self.mean_std_by_aoi.keys())}'
        )

    def load_mean_std_by_aoi(self):
        """
        Load each already_processed_aoi_ids AOI's baseline NetCDF from
        disk into self.mean_std_by_aoi, skipping any already present
        (e.g. just fit in this same run). A load failure (file present
        per already_processed_aoi_ids but corrupt/unreadable) is caught
        and only printed, not raised -- that AOI is silently left out of
        mean_std_by_aoi, which will surface as a KeyError in a later
        step rather than here.
        """
        if not hasattr(self, 'mean_std_by_aoi'):
            self.mean_std_by_aoi = dict()

        # Read the mean and std stacked raster if already processed
        # and save in the existing self.mean_std_by_aoi dictionary
        for id in self.already_processed_aoi_ids:
            key = utils.aoi_id_key(id)
            if not key in self.mean_std_by_aoi.keys():
                infile = self.nc_outfile.replace('_id_', f'_{id}_')
                try:
                    self.mean_std_by_aoi[key] = xr.load_dataarray(infile)
                    self.mean_std_by_aoi[key] = self.mean_std_by_aoi[key].where(self.mean_std_by_aoi[key] != 3.4028234663852886e+38, np.nan)
                    print(f'Previously processed {infile} read successfully!')
                except:
                    print(f'{infile} present in JSON as processed but .nc file is missing.')

    def _persisted_dry_count(self, aoi_id, prep_path=None):
        """Number of dry-season dates that went into an existing baseline,
        recovered from what the previous run left on disk, in order of
        trust: the per-AOI list in <dry>_dry_aoi_scene.json, then the
        scene->AOI map in <dry>_dry_scene_aoi.json (which survived the
        pre-0.1.0a29 resume bug that emptied the per-AOI list), then the
        previous prep_<id>.json when it holds a count above the minimum.
        Returns (count, source) or (None, None)."""
        key = str(aoi_id)
        for path, how in ((getattr(self, 'dry_aoi_scene_json_file', None), 'aoi_scene'),
                          (getattr(self, 'dry_scene_aoi_json_file', None), 'scene_aoi')):
            if not path or not os.path.exists(path):
                continue
            try:
                with open(path) as fh:
                    data = json.load(fh)
            except (OSError, ValueError):
                continue
            if how == 'aoi_scene':
                scenes = data.get(key) or []
            else:
                scenes = [s for s, aois in data.items() if key in {str(a) for a in aois}]
            if scenes:
                return len(scenes), os.path.basename(path)
        if prep_path and os.path.exists(prep_path):
            try:
                with open(prep_path) as fh:
                    prev = json.load(fh)
                n = prev.get('n_dry_dates')
                if n and int(n) > int(prev.get('min_dry_dates') or 0):
                    return int(n), os.path.basename(prep_path)
            except (OSError, ValueError):
                pass
        return None, None

    def _slope_reference(self, id):
        """Reference DataArray the slope is regridded onto: the cached
        dry-season baseline when one is in memory (cached pipeline), else
        an empty array on the tile's target grid (streaming pipeline, where
        no baseline exists yet when prepare_slope() runs). Both are the same
        grid: tile bounds at cell_size in the tile's UTM zone."""
        cached = getattr(self, 'mean_std_by_aoi', {})
        if id in cached:
            return cached[id]
        from .preprocessing import tile_target_grid
        from .sources.composite import composite_to_dataarray
        grid = tile_target_grid(self.grid_shapefile_path, id, cell_size=self.cell_size, id_col=self.id_key)
        return composite_to_dataarray(np.zeros((grid.height, grid.width), 'float32'), grid)

    def prepare_slope(self, dem_overview=1, nodata=0.0, buffer=500, max_workers=None):
        """
        Compute (or reload from `slope_dir` if already cached) a raw
        (unsmoothed) relative-slope raster per AOI, used by the
        detector's slope mask to suppress false-positive floods on
        steep terrain. Downloads DEM tiles via `self.source` only for
        AOIs missing a cached slope file -- already-cached AOIs are
        skipped entirely, no DEM download.

        No longer smoothed with a neighborhood-averaging kernel (see
        preprocessing.compute_slope()'s docstring, and the former
        preprocessing.smoothen_slope() it replaces, removed 2026-09-05):
        that kernel required ~101 GB for a real ~100km tile, an
        out-of-memory crash confirmed independent of this method's own
        DEM-read fix. `map_floods()`'s `slope_thd` default was never
        documented in this (non-deprecated) code path as tuned
        specifically for smoothed vs. raw slope -- flagged as an open
        question in CLAUDE.md's Future To-Dos, not resolved here.

        `buffer` (meters, in the AOI's own UTM zone) is used both for
        the DEM download's own buffer and passed through to
        preprocessing.compute_slope(). `max_workers` is DEM download
        concurrency (network-bound, passed to utils.download_nasadem)
        -- separate from the CPU-bound reprojection thread pools
        elsewhere in this class. Defaults to None, resolved to
        DEFAULT_MAX_WORKERS (2) if left unset.

        Sets
        ----
        self.slope : dict
            {aoi_id: DataArray}, one entry per AOI in self.selected_grid_id
            (freshly computed for AOIs that needed a DEM download, reloaded
            from `slope_dir` for AOIs that already had one cached) --
            DELETED (with gc.collect()) at the end of this call unless
            keep_intermediate_in_memory is True, in which case it's left
            resident and map_floods() reads it directly instead of
            re-reading from disk.

        Writes
        ------
        self.slope_dir/slope_aoi_<id>.nc : one NetCDF per AOI, only for
            AOIs that didn't already have one cached (slope_id_to_process).
        """
        max_workers = self._resolve_concurrency(max_workers=max_workers)['max_workers']
        slope_id_to_process = [
            id
            for id in self.selected_grid_id
            if not os.path.exists(os.path.join(
                self.slope_dir, SLOPE_OUTFILE.replace('_id.nc', f'_{id}.nc')
            ))
        ]

        if len(slope_id_to_process) > 0:
            # download DEM for select IDs
            bbox_for_dem_download = utils.gpd_to_json(id_list=slope_id_to_process, infile=self.grid_shapefile_path,
                                                      separate=False, id_key=self.id_key, buffer=buffer)
            dem_merged_xarray = autofloods.utils.download_nasadem(
                bbox_for_dem_download[0], self.source, overview_level=dem_overview,
                nodata=nodata, max_workers=max_workers,
            )

            # for each ID, clip using the buffered GDF, calculate relative slope
            # and then clip to the actual tile extent
            self.slope = dict()
            for id in tqdm(slope_id_to_process, desc='Computing slope', disable=None):
                print(f'Slope for tile ID {id} not found. Downloading DEM...')
                self.slope[id] = autofloods.preprocessing.compute_slope(
                    dem_xarray=dem_merged_xarray,
                    grid_shapefile_path=self.grid_shapefile_path,
                    aoi_id=id,
                    ref_xarray=self._slope_reference(id),
                    buffer=buffer,
                    nodata=nodata,
                    cell_size=self.cell_size,
                )

            # for each of the ids, clip slope and export to the .nc file
            for id in tqdm(slope_id_to_process, desc='Clipping and exporting slope', disable=None):
                self.slope[id] = autofloods.preprocessing.clip_xarray_using_id(
                    data_xarray=self.slope[id],
                    grid_shapefile_path=self.grid_shapefile_path,
                    aoi_id=id,
                    ref_xarray=self._slope_reference(id),
                    buffer=None,
                    slope=True,
                    cell_size=self.cell_size,
                )

                outfile = os.path.join(self.slope_dir, SLOPE_OUTFILE.replace('_id.nc', f'_{id}.nc'))
                autofloods.utils.export_xarray(self.slope[id], outfile)

        else: # load the slope if already present
            for id in self.selected_grid_id:
                print(f'Slope for tile ID {id} found, will not be downloaded.')
                self.slope = {
                    id: xr.load_dataarray(os.path.join(self.slope_dir, SLOPE_OUTFILE.replace('_id.nc', f'_{id}.nc')), engine='rasterio')
                    for id in self.selected_grid_id
                }

        logger.info(
            f'Slope prepared for {len(self.selected_grid_id)} AOI(s) '
            f'({len(slope_id_to_process)} newly computed)'
        )

        # self.slope is only ever read within this method (written,
        # exported to disk, done) -- map_floods() independently
        # re-reads the slope raster from disk rather than using
        # self.slope, so left alive it's dead weight for the rest of
        # this instance's life. keep_intermediate_in_memory=True keeps
        # it around instead, and map_floods() checks for it before
        # falling back to its own disk read -- see this class's
        # __init__ docstring for the memory/IO tradeoff.
        if not self.keep_intermediate_in_memory:
            del self.slope
            gc.collect()

    def prepare_wet_scenes(self, overview_level=3, max_workers=None, reproject_max_workers=None):
        """
        Search, read, reproject, and clip every wet-season scene for each
        AOI onto that AOI's baseline grid -- must run after
        generate_mean_std_by_aoi().

        Default (keep_intermediate_in_memory=False): read_scenes() does
        all the real work -- its own bounded two-stage read+reproject
        pipeline reads each scene once (bounded by max_workers),
        reprojects+clips it per AOI (bounded by reproject_max_workers),
        writes it to a persistent per-(AOI, scene) cache file
        (self.wet_scenes_cache_dir/wetscene_<aoi_id>_<scene_id>.nc), and
        discards it -- never a full in-memory dict of every wet scene,
        which is what actually caused the OOM risk this replaces. The
        cache is resumable: a scene whose .nc already exists (from an
        earlier run, or a run interrupted mid-tile) is loaded rather
        than re-read/re-reprojected, and survives a crash anywhere later
        in the pipeline (map_floods(), etc.). read_scenes() sets
        self.wet_scene_paths ({aoi_id: {scene_id: cache path}} --
        map_floods() reads from this, not from an in-memory dict, and
        can be called/re-called with different thresholds any number of
        times without re-triggering any of this) and a private
        self._wet_scene_valid_count_by_aoi ({aoi_id: 2D numpy int
        array}, a per-pixel count of scenes with a VALID (non-NaN)
        observation -- generate_number_of_scenes() reads this directly).

        keep_intermediate_in_memory=True: read_scenes() only bulk-reads
        into self.s1_wet_dict (original behavior); this method then
        reprojects+caches from that bulk dict itself via the same
        bounded-sliding-window loop it always used, still producing
        self.wet_scene_paths/self._wet_scene_valid_count_by_aoi (needed
        downstream regardless of the flag).

        max_workers controls read_scenes()'s download concurrency
        (network-bound); reproject_max_workers bounds per-scene
        reprojection concurrency -- same GIL-releasing-GDAL-warp pattern
        as preprocessing.reproject_clip_stac(). Both default to None,
        resolved to DEFAULT_MAX_WORKERS (2) if left unset -- see that
        constant's module-level comment for the memory/throughput
        tradeoff this default was measured against.

        Sets
        ----
        Also sets everything get_s1_items(dry_wet='wet') sets
        (self.wet_s1_scenes, self.wet_aoi_scene_dict, etc. -- see that
        method's own Sets section) as an internal first step.

        self.wet_scene_paths : dict
            {aoi_id: {scene_id: path to that (AOI, scene)'s cached
            .nc}} -- what map_floods() actually reads from. Set either
            by read_scenes() directly (default path) or by this
            method's own reproject+cache loop (keep_intermediate_in_memory
            path) -- present either way once this call returns.
        self._wet_scene_valid_count_by_aoi : dict (private)
            {aoi_id: 2D numpy int array}, a per-pixel count of scenes
            with a VALID (non-NaN) observation. generate_number_of_scenes()
            reads this directly.

        keep_intermediate_in_memory=True only: self.s1_wet_dict (set by
        the internal read_scenes() call, {scene_id: {'vv_ds':...,
        'vh_ds':...}}, native CRS, every wet scene resident at once)
        remains set on this instance after this method returns --
        unlike self.s1_dry_dict (deleted by generate_mean_std_by_aoi()),
        nothing in this pipeline currently deletes self.s1_wet_dict.

        Writes
        ------
        self.wet_scenes_cache_dir/wetscene_<aoi_id>_<scene_id>.nc : one
            reprojected NetCDF per (AOI, scene), regardless of
            keep_intermediate_in_memory.
        """
        resolved = self._resolve_concurrency(max_workers=max_workers, reproject_max_workers=reproject_max_workers)
        max_workers, reproject_max_workers = resolved['max_workers'], resolved['reproject_max_workers']
        # call the previouisly defined method to get S1 scenes for the wet period
        self.get_s1_items(dry_wet='wet')
        self.read_scenes(dry_wet='wet', overview_level=overview_level, max_workers=max_workers,
                          reproject_max_workers=reproject_max_workers)

        if hasattr(self, 's1_wet_dict'):
            # keep_intermediate_in_memory=True: original bounded
            # reproject+cache loop, consuming the bulk in-memory dict
            # read_scenes() just populated -- unchanged from before this
            # fix, since read_scenes() itself only handled the bulk read
            # in this branch, not the reproject/cache step.
            def _cache_path(aoi_id, scene_id):
                return os.path.join(self.wet_scenes_cache_dir, f'wetscene_{aoi_id}_{scene_id}.nc')

            def _process_one_scene(aoi_id, scene_id):
                cache_path = _cache_path(aoi_id, scene_id)
                if os.path.exists(cache_path):
                    scene = xr.load_dataarray(cache_path)
                else:
                    scene = xr.concat(
                        [
                            autofloods.preprocessing.clip_xarray_using_id(
                                data_xarray=self.s1_wet_dict[scene_id]['vv_ds'],
                                grid_shapefile_path=self.grid_shapefile_path,
                                aoi_id=aoi_id,
                                ref_xarray=self.mean_std_by_aoi[aoi_id],
                                cell_size=self.cell_size,
                            ),
                            autofloods.preprocessing.clip_xarray_using_id(
                                data_xarray=self.s1_wet_dict[scene_id]['vh_ds'],
                                grid_shapefile_path=self.grid_shapefile_path,
                                aoi_id=aoi_id,
                                ref_xarray=self.mean_std_by_aoi[aoi_id],
                                cell_size=self.cell_size,
                            )
                        ], dim='band').assign_coords(band=['vv_ds', 'vh_ds'])
                    scene = scene.where(scene < autofloods.preprocessing.NODATA_SENTINEL_THRESHOLD, np.nan)
                    scene.to_netcdf(cache_path)

                valid_mask = ~np.any(np.isnan(scene.values), axis=0)
                return aoi_id, scene_id, cache_path, valid_mask

            self.wet_scene_paths = {}
            self._wet_scene_valid_count_by_aoi = {}

            pending = [
                (aoi_id, scene_id)
                for aoi_id in self.wet_aoi_scene_dict
                for scene_id in self.wet_aoi_scene_dict[aoi_id]
            ]
            remaining = iter(pending)

            with concurrent.futures.ThreadPoolExecutor(max_workers=reproject_max_workers) as executor, \
                    tqdm(total=len(pending), desc='Preparing wet-season scenes', disable=None) as pbar:
                in_flight = set()
                for aoi_id, scene_id in itertools.islice(remaining, reproject_max_workers):
                    in_flight.add(executor.submit(_process_one_scene, aoi_id, scene_id))

                while in_flight:
                    done, in_flight = concurrent.futures.wait(
                        in_flight, return_when=concurrent.futures.FIRST_COMPLETED
                    )
                    for future in done:
                        aoi_id, scene_id, cache_path, valid_mask = future.result()

                        self.wet_scene_paths.setdefault(aoi_id, {})[scene_id] = cache_path

                        if aoi_id not in self._wet_scene_valid_count_by_aoi:
                            self._wet_scene_valid_count_by_aoi[aoi_id] = np.zeros(valid_mask.shape, dtype=int)
                        self._wet_scene_valid_count_by_aoi[aoi_id] += valid_mask.astype(int)
                        pbar.update(1)

                        next_item = next(remaining, None)
                        if next_item is not None:
                            in_flight.add(executor.submit(_process_one_scene, *next_item))

            # self.s1_wet_dict (every wet-season scene's raw VV/VH arrays)
            # is never read again after the reproject loop above, but is
            # deliberately NOT deleted here: this whole branch only runs
            # when keep_intermediate_in_memory is True (that's the only
            # way s1_wet_dict gets created at all -- see read_scenes()),
            # so a "delete unless keep_intermediate_in_memory" guard
            # inside it can never fire. It stays resident for the rest
            # of this flood_mapper instance's life, matching the
            # documented tradeoff for that flag.
        # else: default path -- read_scenes() already built
        # self.wet_scene_paths/self._wet_scene_valid_count_by_aoi
        # directly via its own bounded read+reproject+cache pipeline.
        # Nothing more to do here.

        n_scenes = sum(len(v) for v in self.wet_scene_paths.values())
        logger.info(
            f'Wet-season scenes prepared for {len(self.wet_scene_paths)} AOI(s), '
            f'{n_scenes} scene(s) total'
        )

    def map_floods(self, vv_thd=None, vh_thd=None, slope_thd=15, export_vector=False, export_maps=False,
                   smooth=False, smooth_kernel_size=3, rel_slope_thd=None):
        """
        Classify every wet-season scene against its AOI's baseline
        (self.detector.detect()), apply the slope mask if the detector
        needs one, and export each scene's classified flood raster to
        disk one at a time (0/1/2/3 encoding -- see detectors.ZScoreDetector
        -- baked into the exported raster's pixel values).

        slope_thd defaults to 15 (degrees), matching Global Flood
        Mapper -- the method AutoFloods inherits its detection approach
        from -- though see preprocessing.compute_slope()'s docstring
        for an open caveat: that value was tuned against GFM's own
        (smoothed) slope, not necessarily validated against this
        codebase's current raw/unsmoothed slope. It's compared as a
        flat absolute per-pixel cutoff (preprocessing.compute_slope()'s
        plain degrees, nothing normalized against a neighborhood,
        percentile, or tile-wide reference) -- named `slope_thd` since
        0.1.0a26 (previously `rel_slope_thd`; that name implied a
        relative/normalized comparison this never was). `rel_slope_thd`
        is still accepted as a deprecated alias -- passing it emits a
        DeprecationWarning and forwards to slope_thd, so existing
        scripts/configs keep working; it will be removed in a future
        release.

        smooth=True (off by default) applies
        postprocessing.smoothen_flood_raster() -- a majority/mode
        filter, the correct choice for this discrete categorical class
        data (not a mean/Gaussian filter) -- to each scene's classified
        raster right after slope-masking and before export, removing
        isolated single-pixel speckle misclassifications while
        preserving real class boundaries and NaN data gaps (resolved
        from valid neighbors where possible, left NaN where a gap's
        entire neighborhood is also gap -- see that function's
        docstring). smooth_kernel_size (must be a positive odd integer,
        default 3) is passed through as its kernel_size. The logged
        "high-confidence flooded pixels" count reflects the POST-
        smoothing raster when smooth=True, since that's what's actually
        written to disk.

        Reads one wet scene at a time from prepare_wet_scenes()'s
        persistent disk cache (self.wet_scene_paths), classifies it,
        slope-masks it, writes it, and discards it before moving to the
        next -- never holding more than one scene's classified array in
        memory. The wet-scene cache doesn't depend on vv_thd/vh_thd/
        slope_thd, so this method is safe to call again with
        different thresholds without re-triggering prepare_wet_scenes()'s
        read/reproject work -- each call just re-reads the same cached
        scenes and overwrites its own output files.

        Raster export is no longer optional (make this the only path --
        there's no in-memory classified array left to keep around if it
        weren't written, and merge_floods_by_date()/generate_number_of_
        scenes() now read self.flood_dict's paths from disk). export_vector/
        export_maps (still optional, off by default) reload a scene's
        just-written raster from disk one at a time when requested.
        Per-scene output filenames use the full scene_id (sanitized for
        filesystem safety via utils.sanitize_scene_id_for_filename) as
        their suffix -- not a positional token slice. An earlier version
        derived the suffix from scene_id.split('_')[4:], which silently
        collapsed every OPERA-style scene_id ("OPERA_PASS_{date}", 3
        tokens) to an empty suffix, so every scene in a run overwrote
        the same output path (found 2026-09-06; confirmed dormant in the
        published Bihar production record only because that run used
        export_raster=False -- see tests.test_map_floods_filenames for
        the regression coverage).

        Sets
        ----
        self.flood_dict : dict
            {aoi_id: {scene_id: path to that scene's exported classified
            .tif}} -- a dict of file paths, not arrays. Always set,
            regardless of export_vector/export_maps.
        self.flood_gdf_dict : dict, only if export_vector=True
            {aoi_id: {scene_id: GeoDataFrame}} -- one entry per scene
            that had at least one high-confidence-flood (class 3) cell;
            a scene with none is skipped (printed, not added).

        Writes
        ------
        output_base/flood_raster/floodextent_DRY_<...>_WET_<...>_<id>_
            <sanitized_scene_id>.tif : one per scene, always.
        output_base/flood_vector/floodextent_..._<sanitized_scene_id>.gpkg :
            one per scene with flood cells, only if export_vector=True.
        output_base/flood_image/floodmap_..._<sanitized_scene_id>.png :
            one per scene, only if export_maps=True (no new attribute
            set for this one -- files only).
        """
        # Thresholds default to the detector's own (ZScoreDetector: -2.5),
        # so the API, the detector and the CLI agree; pass a value to override.
        if vv_thd is None:
            vv_thd = getattr(self.detector, 'vv_thd', -2.5)
        if vh_thd is None:
            vh_thd = getattr(self.detector, 'vh_thd', -2.5)
        if rel_slope_thd is not None:
            warnings.warn(
                "map_floods()'s rel_slope_thd parameter is deprecated and will be "
                "removed in a future release -- renamed to slope_thd, since the value "
                "is compared as a flat absolute per-pixel slope cutoff in degrees, "
                "nothing relative. Pass slope_thd= instead.",
                DeprecationWarning, stacklevel=2,
            )
            slope_thd = rel_slope_thd

        # keep backward-compatible per-call threshold overrides for detectors
        # that expose them (e.g. ZScoreDetector); a detector without these
        # attributes ignores the override and uses its own configuration.
        if hasattr(self.detector, 'vv_thd'):
            self.detector.vv_thd = vv_thd
        if hasattr(self.detector, 'vh_thd'):
            self.detector.vh_thd = vh_thd

        dry_year_begin = min(self.dry_years)
        dry_year_end = max(self.dry_years)
        wet_yearmonth_begin = self.wet_yearmonths[0]
        wet_yearmonth_end = self.wet_yearmonths[-1]
        flood_raster_outfile = os.path.join(self.output_base, 'flood_raster', 'floodextent_id.tif')

        self.flood_dict = {}
        n_scenes = 0
        n_flooded = 0

        for id in self.wet_scene_paths:
            slope_xarray = None
            if self.detector.requires_slope_mask:
                slope_path = os.path.join(self.slope_dir, SLOPE_OUTFILE)
                # keep_intermediate_in_memory=True keeps prepare_slope()'s
                # self.slope resident specifically so this doesn't have
                # to re-read the same data from disk -- see __init__'s
                # docstring for the tradeoff. Falls back to the disk
                # read whenever the in-memory copy isn't there (default
                # mode, or this id's slope was never computed/kept this
                # run).
                if self.keep_intermediate_in_memory and hasattr(self, 'slope') and id in self.slope:
                    slope_xarray = self.slope[id]
                else:
                    slope_xarray = xr.load_dataarray(slope_path.replace('_id.nc', f'_{id}.nc'), engine='rasterio')
                # xr.load_dataarray(..., engine='rasterio') does not wire
                # up rioxarray's CRS accessor the way rioxarray.open_rasterio()
                # does, even though the file has a spatial_ref coordinate --
                # slope_xarray.rio.crs is None here despite being
                # georeferenced, which reproject_match() below requires.
                # Every existing use of this loading pattern only ever read
                # .values (plain numpy, no CRS needed), so this was never
                # hit before reproject_match() was added. Slope and the
                # dry-season baseline are always in the same tile UTM zone,
                # so borrowing mean_std_by_aoi[id]'s (properly populated,
                # since it comes from a native rioxarray reproject chain)
                # CRS is correct, not a workaround.
                slope_xarray = slope_xarray.rio.write_crs(self.mean_std_by_aoi[id].rio.crs)
                # Slope is DEM-derived and cached once per tile (terrain
                # doesn't change), reused across every year that tile is
                # processed -- but each year's dry-season baseline
                # (mean_std_by_aoi[id]) can land on a slightly different
                # pixel grid, since GDAL's .rio.reproject() isn't
                # perfectly deterministic across different scene sets
                # (observed: off by 1-4 pixels at the edge between years,
                # first surfaced running a multi-year batch against the
                # same slope cache for the first time). Align slope onto
                # THIS year's actual flood-raster grid before masking --
                # reproject_match handles CRS/transform/shape together;
                # 'nearest' is appropriate since this is a threshold
                # comparison, not a value needing smoothing.
                slope_xarray = slope_xarray.rio.reproject_match(
                    self.mean_std_by_aoi[id], resampling=Resampling.nearest
                )

            scene_out = {}
            for scene_id, wet_scene_path in tqdm(
                self.wet_scene_paths[id].items(), total=len(self.wet_scene_paths[id]),
                desc=f'Classifying scenes for AOI {id}', disable=None,
            ):
                wet_scene = xr.load_dataarray(wet_scene_path)
                classified = self.detector.detect(self.mean_std_by_aoi[id], wet_scene)
                del wet_scene

                if slope_xarray is not None:
                    classified = classified.where(slope_xarray.values[0, :, :] < slope_thd, 0)

                if smooth:
                    classified = autofloods.postprocessing.smoothen_flood_raster(
                        classified, kernel_size=smooth_kernel_size
                    )

                n_scenes += 1
                n_flooded += int((classified == autofloods.detectors.CLASS_BOTH).sum())

                outfile_flood = flood_raster_outfile.replace(
                    '_id.tif',
                    f'_DRY_{dry_year_begin}_{dry_year_end}_WET_{wet_yearmonth_begin}_{wet_yearmonth_end}_{id}_{autofloods.utils.sanitize_scene_id_for_filename(scene_id)}.tif'
                )
                autofloods.utils.export_xarray(
                    classified, outfile_flood,
                    bandnames=[autofloods.detectors.CLASS_DESC],
                    dtype='uint8', nodata=autofloods.detectors.CLASS_NODATA,
                    tags={
                        'class_codes': '0=neither;1=both VV and VH (flood);2=VV only;3=VH only;255=nodata',
                        'rule': f'VV z<{vv_thd} and/or VH z<{vh_thd}; classes 1-3 only where slope<{slope_thd}',
                        'vv_thd': vv_thd, 'vh_thd': vh_thd, 'slope_thd': slope_thd,
                        'baseline_min_n': getattr(self, 'baseline_min_n', 'unknown'),
                        'detector': type(self.detector).__name__,
                        'units': 'dB',
                        'autofloods_version': __version__,
                    },
                )
                scene_out[scene_id] = outfile_flood
                del classified

            self.flood_dict[id] = scene_out

        logger.info(
            f'Flood maps generated for {len(self.flood_dict)} AOI(s), {n_scenes} scene(s): '
            f'{n_flooded} high-confidence flooded pixels'
        )

        # polygonize the flood rasters, one scene at a time from the
        # just-written classified raster (opt-in, off by default)
        if export_vector == True:
            self.flood_gdf_dict = {id: {} for id in self.flood_dict}

            flood_vector_outfile = os.path.join(self.output_base, 'flood_vector', 'floodextent_id.gpkg')
            for id in self.flood_dict:
                for scene_id, flood_path in self.flood_dict[id].items():
                    # xr.load_dataarray(..., engine='rasterio') returns a
                    # (band, y, x) array (band=1) and doesn't wire up a
                    # CRS, same as the slope-reload case above -- squeeze
                    # the band dim and borrow the CRS from mean_std_by_aoi
                    # (same tile/UTM zone) rather than the export writing
                    # one itself (export_xarray() never writes CRS).
                    classified = xr.load_dataarray(flood_path, engine='rasterio').squeeze('band', drop=True)
                    classified = classified.rio.write_crs(self.mean_std_by_aoi[id].rio.crs)
                    gdf = autofloods.postprocessing.polygonize_flood_raster(classified)
                    outfile_flood = flood_vector_outfile.replace('_id.gpkg', f'_DRY_{dry_year_begin}_{dry_year_end}_WET_{wet_yearmonth_begin}_{wet_yearmonth_end}_{id}_{autofloods.utils.sanitize_scene_id_for_filename(scene_id)}.gpkg')
                    # export only if the GDF has any flood cells
                    if gdf.shape[0] > 0:
                        gdf.to_crs("EPSG:4326").to_file(outfile_flood, index=False)
                        self.flood_gdf_dict[id][scene_id] = gdf
                    else:
                        print(f'Flood cells not found in {id}_{scene_id}.')

        # export flood maps as images, one scene at a time from the
        # just-written classified raster (opt-in, off by default)
        if export_maps == True:
            flood_map_outfile = os.path.join(self.output_base, 'flood_image', 'floodmap_id.png')
            for id in self.flood_dict:
                for scene_id, flood_path in self.flood_dict[id].items():
                    # squeeze the (band, y, x) shape engine='rasterio' reload
                    # gives back down to (y, x) -- flood_images() expects
                    # exactly 2D, matching what it always got in the old
                    # in-memory (pre-streaming) architecture. Also borrow
                    # the CRS from mean_std_by_aoi[id] (same tile/UTM
                    # zone), same as the export_vector reload above --
                    # export_xarray() never writes CRS into the file, and
                    # flood_images() needs a real CRS to reproject to
                    # WGS84 for lon/lat axes.
                    classified = xr.load_dataarray(flood_path, engine='rasterio').squeeze('band', drop=True)
                    classified = classified.rio.write_crs(self.mean_std_by_aoi[id].rio.crs)
                    outfile_flood = flood_map_outfile.replace('_id.png', f'_DRY_{dry_year_begin}_{dry_year_end}_WET_{wet_yearmonth_begin}_{wet_yearmonth_end}_{id}_{autofloods.utils.sanitize_scene_id_for_filename(scene_id)}.png')

                    mapfloods.flood_images(
                        flood_xarray=classified,
                        outfile_flood=outfile_flood
                    )

    # ------------------------------------------------------------------
    # Streaming per-date pipeline (default since 0.1.0a29)
    # ------------------------------------------------------------------
    def run_streaming(self, vv_thd=None, vh_thd=None, slope_thd=15, min_n=None,
                      min_coverage=None, min_dry_dates=None, per_date_hook=None, overwrite=False):
        """
        Produce every per-date class raster for each AOI without caching
        any scene: for each date, bursts are composited straight onto the
        AOI's tile grid (sources.composite, averaging overlaps), converted
        to dB, classified by self.detector against a baseline built the
        same way from the dry season, slope-masked, written as a uint8 COG
        with class tags, and discarded. Requires a source that accepts
        target_grid= (OPERASource); MPCSource is not supported here yet
        and raises NotImplementedError.

        Baseline: a tile-year with fewer than `min_dry_dates` (default
        streaming.DEFAULT_MIN_DRY_DATES = 3) dry-season dates found is not
        processed; prep_<id>.json records the outcome and NoDryDataError
        is raised so a driver can mark the tile-year and move on. Pixels
        seen on fewer than `min_n` (default
        preprocessing.DEFAULT_MIN_BASELINE_DATES = 3) dates are NaN in the
        baseline, so nodata in every class raster. The baseline is set on
        self.mean_std_by_aoi[id] and written to disk as before.

        Coverage: a date whose valid classified coverage of the tile is at
        or below `min_coverage` (default streaming.DEFAULT_MIN_COVERAGE =
        0.01) is skipped and logged; no raster is written for it. Every
        date's outcome goes to <output_base>/flood_raster/dates_<id>.csv.

        per_date_hook(path, date, row), if given, is called after each
        raster is written (e.g. to polygonize or render it); it is not
        called for skipped dates. Resumable: a date whose raster already
        exists, or whose dates.csv row says skipped, is not re-done unless
        overwrite=True.

        Sets self.flood_dict ({aoi_id: {pass_id: path}}) and
        self._wet_scene_valid_count_by_aoi exactly as prepare_wet_scenes()
        + map_floods() do, so merge_floods_by_date(),
        generate_number_of_scenes() and monthly_sum() run unchanged.
        Returns {aoi_id: outcome dict}.
        """
        import csv
        import inspect
        import time
        from . import streaming
        from .preprocessing import tile_target_grid, DEFAULT_MIN_BASELINE_DATES
        if vv_thd is None:
            vv_thd = getattr(self.detector, 'vv_thd', -2.5)
        if vh_thd is None:
            vh_thd = getattr(self.detector, 'vh_thd', -2.5)
        if hasattr(self.detector, 'vv_thd'):
            self.detector.vv_thd = vv_thd
        if hasattr(self.detector, 'vh_thd'):
            self.detector.vh_thd = vh_thd
        min_n = int(min_n) if min_n is not None else DEFAULT_MIN_BASELINE_DATES
        min_coverage = streaming.DEFAULT_MIN_COVERAGE if min_coverage is None else float(min_coverage)
        min_dry_dates = streaming.DEFAULT_MIN_DRY_DATES if min_dry_dates is None else int(min_dry_dates)
        self.baseline_min_n = min_n
        if 'target_grid' not in inspect.signature(self.source.read_vv_vh).parameters:
            raise NotImplementedError(
                f'{type(self.source).__name__}.read_vv_vh does not accept target_grid; the streaming '
                'pipeline currently supports OPERASource only. Use cache_scenes=True for this source.')

        yearmonthtag = self._yearmonthtag()
        flood_raster_dir = os.path.join(self.output_base, 'flood_raster')
        os.makedirs(flood_raster_dir, exist_ok=True)
        self.flood_dict = {}
        self._wet_scene_valid_count_by_aoi = {}
        if not hasattr(self, 'mean_std_by_aoi'):
            self.mean_std_by_aoi = {}
        if not hasattr(self, 'wet_scene_paths'):
            self.wet_scene_paths = {}
        self.streaming_outcome = {}

        for aoi_id in self.selected_grid_id:
            grid = tile_target_grid(self.grid_shapefile_path, aoi_id, cell_size=self.cell_size, id_col=self.id_key)
            prep_path = os.path.join(self.output_base, f'prep_{aoi_id}.json')
            dates_csv = os.path.join(flood_raster_dir, f'dates_{aoi_id}.csv')
            n_dry = len(self.dry_aoi_scene_dict.get(aoi_id, []))
            n_wet = len(self.wet_aoi_scene_dict.get(aoi_id, []))
            baseline_path = os.path.join(
                self.output_base, 'mean_std',
                f'{min(self.dry_years)}_{max(self.dry_years)}_aoi_{aoi_id}_vv_vh_mean_std.nc')
            if n_dry == 0 and os.path.exists(baseline_path) and not overwrite:
                # Resume: the baseline is on disk, so get_s1_items() skipped the
                # dry search for this AOI (already_processed_aoi_ids) and the
                # in-memory dry list is empty. The baseline itself proves the dry
                # dates existed; take their count from the previous prep file.
                n_dry, n_dry_source = self._persisted_dry_count(aoi_id, prep_path)
                if n_dry is None:
                    n_dry, n_dry_source = min_dry_dates, 'fallback (min_dry_dates)'
                logger.info(f'AOI {aoi_id}: baseline exists, dry search skipped; n_dry_dates={n_dry} from {n_dry_source}')
            outcome = {'aoi_id': aoi_id, 'n_dry_dates': n_dry, 'n_wet_dates': n_wet,
                       'min_dry_dates': min_dry_dates, 'min_n': min_n, 'min_coverage': min_coverage,
                       'grid': dict(grid.__dict__)}
            if n_dry < min_dry_dates:
                outcome['status'] = f'nodata: only {n_dry} dry-season date(s) found (need {min_dry_dates})'
                self.streaming_outcome[aoi_id] = outcome
                with open(prep_path, 'w') as fh:
                    json.dump(outcome, fh, indent=1, default=_json_default)
                logger.warning(f'AOI {aoi_id}: {outcome["status"]} -- tile-year is all nodata, not processed')
                raise streaming.NoDryDataError(outcome['status'])
            outcome['status'] = 'ok'
            with open(prep_path, 'w') as fh:
                json.dump(outcome, fh, indent=1, default=_json_default)

            # ---- baseline (streamed, one composite at a time) ----
            if os.path.exists(baseline_path) and not overwrite:
                base = streaming.load_baseline(baseline_path, grid)
                logger.info(f'AOI {aoi_id}: baseline reloaded from {baseline_path}')
            else:
                dry_by_id = {p.id: p for p in self.dry_s1_scenes}
                dry_passes = sorted((dry_by_id[s] for s in self.dry_aoi_scene_dict[aoi_id]), key=lambda p: p.id)
                base, _ = streaming.stream_baseline(self.source, dry_passes, grid, min_n)
                os.makedirs(os.path.dirname(baseline_path), exist_ok=True)
                streaming.save_baseline(base, baseline_path)
            self.mean_std_by_aoi[aoi_id] = base

            # ---- slope on the same grid ----
            slope = None
            if self.detector.requires_slope_mask:
                slope_path = os.path.join(self.slope_dir, SLOPE_OUTFILE).replace('_id.nc', f'_{aoi_id}.nc')
                slope = streaming.load_slope_on_grid(slope_path, grid)

            # ---- per-date loop ----
            rows, done = [], {}
            if os.path.exists(dates_csv) and not overwrite:
                with open(dates_csv) as fh:
                    for r in csv.DictReader(fh):
                        done[r['pass_id']] = r
            wet_by_id = {p.id: p for p in self.wet_s1_scenes}
            wet_passes = sorted((wet_by_id[s] for s in self.wet_aoi_scene_dict[aoi_id]), key=lambda p: p.id)
            out = {}
            valid_count = np.zeros(grid.shape, dtype=int)
            tags_base = {
                'class_codes': '0=neither;1=both VV and VH (flood);2=VV only;3=VH only;255=nodata',
                'rule': f'VV z<{vv_thd} and/or VH z<{vh_thd}; classes 1-3 only where slope<{slope_thd}',
                'vv_thd': vv_thd, 'vh_thd': vh_thd, 'slope_thd': slope_thd, 'baseline_min_n': min_n,
                'min_coverage': min_coverage, 'detector': type(self.detector).__name__, 'units': 'dB',
                'composite': 'per-burst WarpedVRT nearest, overlaps averaged in linear power',
                'autofloods_version': __version__,
            }
            for p in tqdm(wet_passes, desc=f'Streaming dates for AOI {aoi_id}', disable=None):
                out_path = os.path.join(
                    flood_raster_dir,
                    f'floodextent_{yearmonthtag}_{aoi_id}_'
                    f'{autofloods.utils.sanitize_scene_id_for_filename(p.id)}.tif')
                prior = done.get(p.id)
                if prior is not None and not overwrite and (
                        (prior['status'] == 'ok' and os.path.exists(out_path))
                        or str(prior['status']).startswith('skipped')):
                    rows.append(prior)
                    if prior['status'] == 'ok':
                        out[p.id] = out_path
                        with rasterio.open(out_path) as s:
                            valid_count += (s.read(1) != autofloods.detectors.CLASS_NODATA)
                    continue
                t0 = time.time()
                vv, vh = self.source.read_vv_vh(p, target_grid=grid)
                vv_db, vh_db = streaming.linear_pair_to_db(vv, vh)
                del vv, vh
                status, coverage, counts = streaming.classify_and_write(
                    self.detector, base, vv_db, vh_db, grid, slope, slope_thd, out_path,
                    dict(tags_base, pass_id=p.id, date=streaming.date_of_pass(p.id)),
                    min_coverage=min_coverage)
                del vv_db, vh_db
                row = {'pass_id': p.id, 'date': streaming.date_of_pass(p.id), 'status': status,
                       'coverage': round(coverage, 4), 'n_bursts': len(getattr(p, 'bursts', [])),
                       'seconds': round(time.time() - t0, 1),
                       **{f'px_class_{k}': v for k, v in counts.items()}}
                rows.append(row)
                if status == 'ok':
                    out[p.id] = out_path
                    with rasterio.open(out_path) as s:
                        valid_count += (s.read(1) != autofloods.detectors.CLASS_NODATA)
                    if per_date_hook is not None:
                        per_date_hook(out_path, row['date'], row)
                else:
                    logger.info(f'AOI {aoi_id}: {p.id} {status} (coverage {coverage:.4f})')
                streaming.write_dates_csv(dates_csv, rows)
            streaming.write_dates_csv(dates_csv, rows)
            self.flood_dict[aoi_id] = out
            self._wet_scene_valid_count_by_aoi[aoi_id] = valid_count
            self.wet_scene_paths[aoi_id] = {}
            n_skip = sum(1 for r in rows if str(r['status']).startswith('skipped'))
            outcome.update(n_dates_written=len(out), n_dates_skipped=n_skip)
            self.streaming_outcome[aoi_id] = outcome
            with open(prep_path, 'w') as fh:
                json.dump(outcome, fh, indent=1, default=_json_default)
            logger.info(f'AOI {aoi_id}: streamed {len(out)} date(s), skipped {n_skip}')
        return self.streaming_outcome

    def _yearmonthtag(self):
        """Shared dry/wet date-range tag used to name every downstream
        output file (flood_raster stacks, monthly aggregates). Factored
        out so expected_monthly_outfile()/is_fully_processed() compute
        the exact same tag merge_floods_by_date() uses, rather than a
        second, driftable copy of this string logic."""
        dry_year_begin = min(self.dry_years)
        dry_year_end = max(self.dry_years)
        wet_yearmonth_begin = self.wet_yearmonths[0]
        wet_yearmonth_end = self.wet_yearmonths[-1]
        return f'DRY_{dry_year_begin}_{dry_year_end}_WET_{wet_yearmonth_begin}_{wet_yearmonth_end}'

    def expected_monthly_outfile(self, id):
        """
        Deterministic path to AOI `id`'s final monthly-aggregated flood
        raster -- computed the same way merge_floods_by_date()/
        monthly_sum()/postprocessing.aggregate_monthly() derive it, but
        WITHOUT running any of the actual pipeline. Only depends on
        __init__-time state (output_base, dry_years, wet_yearmonths), so
        it's safe to call immediately after construction, before any
        search/read/compute has happened -- see is_fully_processed().
        """
        yearmonthtag = self._yearmonthtag()
        flood_raster_stacked_outfile = os.path.join(self.output_base, 'flood_raster', 'floodextentstacked_id.tif')
        folder_to_create = os.path.split(flood_raster_stacked_outfile)[0].replace(
            '/flood_raster', f'/flood_raster/floodextentstacked_{yearmonthtag}/'
        )
        stacked_outfile = os.path.join(
            folder_to_create,
            os.path.split(flood_raster_stacked_outfile)[-1].replace('_id.tif', f'{yearmonthtag}_{id}.tif')
        )
        # matches aggregate_monthly()'s own default outfile derivation
        return stacked_outfile.replace('/flood_raster/floodextentstacked', '/flood_raster/monthlyadded').replace('.tif', '_monthly.tif')

    def is_fully_processed(self, id):
        """
        True if AOI `id`'s entire pipeline (through monthly aggregation)
        already completed in a prior run for these exact dry_years/
        wet_duration settings -- i.e. it's safe to skip the whole tile
        rather than resuming mid-pipeline. Intended to be checked right
        after constructing flood_mapper, before calling any other method,
        so a production script can skip already-finished tiles cheaply
        (recovering from a killed/restarted batch without redoing tiles
        that already finished). Mid-pipeline resumption for a tile that's partially done (e.g.
        dry-season baseline computed but wet-season detection not yet
        run) is handled separately -- see already_processed_aoi_ids in
        generate_defaults(), which skips the (expensive, network-bound)
        dry-season baseline recomputation specifically once its .nc file
        exists, independent of whether the rest of the tile is done.
        """
        return os.path.exists(self.expected_monthly_outfile(id))

    def merge_floods_by_date(self, export_raster=False):
        """
        Collapse map_floods()'s per-scene classifications into one band
        per observed DATE per AOI (utils.flood_data_3dstack_from_paths --
        same-date scenes are merged per pixel by flood-evidence rank,
        detectors.base.CLASS_MERGE_RANK, so the scene with the strongest
        flag wins for that date and nodata never beats a valid value). Reads map_floods()'s exported
        classified rasters from disk (self.flood_dict's paths) one
        date's worth at a time -- typically 1 scene, occasionally a
        handful for same-day multi-track coverage -- never the whole
        wet season's scenes at once. This is the file
        expected_monthly_outfile()/is_fully_processed() check for (via
        its monthly-aggregated form) to decide whether an AOI needs
        (re)processing at all.

        Sets
        ----
        self.flood_by_date : dict
            {aoi_id: DataArray}, dims=['date', 'y', 'x'], one band per
            observed date (band/coord values are sorted YYYYMMDD
            strings). Always set (regardless of export_raster) for
            every AOI in self.flood_dict that has at least one scene.
        self.flood_raster_dict : dict, only if export_raster=True
            {aoi_id: path to that AOI's exported floodextentstacked
            .tif} -- what monthly_sum() reads from.

        Writes
        ------
        output_base/flood_raster/floodextentstacked_<tag>/floodextentstacked
            <tag>_<id>.tif : one per AOI, only if export_raster=True
            (band descriptions are the sorted date strings).
        """
        self.flood_by_date = dict()

        for id in tqdm(self.flood_dict, desc='Merging floods by date', disable=None):
            if len(self.flood_dict[id]) > 0: # process only if there is a wet scene (throws error otherwise)
                dates_list, floods_stacked = autofloods.utils.flood_data_3dstack_from_paths(self.flood_dict[id])
                self.flood_by_date[id] = xr.DataArray(
                    floods_stacked,
                    dims=['date', 'y', 'x'],
                    coords = {'date': dates_list,
                              **{
                                  'y':self.mean_std_by_aoi[id].coords['y'],
                                  'x':self.mean_std_by_aoi[id].coords['x']
                              }}
                )

        n_dates = sum(v.sizes['date'] for v in self.flood_by_date.values())
        logger.info(
            f'Merged floods by date for {len(self.flood_by_date)} AOI(s), {n_dates} date(s) total'
        )

        # export if the export parameter is true
        yearmonthtag = self._yearmonthtag()

        if export_raster:
            flood_raster_stacked_outfile = os.path.join(self.output_base, 'flood_raster', 'floodextentstacked_id.tif')
            folder_to_create = os.path.split(flood_raster_stacked_outfile)[0].replace('/flood_raster', f'/flood_raster/floodextentstacked_{yearmonthtag}/')
            if not os.path.exists(folder_to_create):
                os.makedirs(folder_to_create, exist_ok=True)

            self.flood_raster_dict = dict()
            for id in tqdm(self.flood_by_date, desc='Exporting merged-by-date rasters', disable=None):
                outfile_flood = os.path.join(
                    folder_to_create,
                    os.path.split(flood_raster_stacked_outfile)[-1].replace('_id.tif', f'{yearmonthtag}_{id}.tif')
                )
                autofloods.utils.export_xarray(self.flood_by_date[id], outfile_flood,
                                           sorted(self.flood_by_date[id].date.to_dict()['data'])
                                           )
                self.project_flood_raster(outfile_flood, id)
                self.flood_raster_dict[id] = outfile_flood

    def generate_number_of_scenes(self, export_raster=False):
        """
        Per-pixel count, across all of an AOI's wet-season scenes, of how
        many scenes had a VALID (non-NaN) observation at that pixel --
        the denominator needed to normalize monthly_sum()'s per-month
        flood-day count (e.g. "flooded on 3 of N valid dates" requires
        knowing N per pixel). Writes
        'floodvalidscenecount_<DRY_..._WET_...>_<id>.tif' if export_raster.

        Fixed 2026-09-05 (0.1.0a21): this previously computed the
        opposite -- a per-pixel GAP count (scenes with a missing/NaN
        observation), inverted from what the method name and its use as
        monthly_sum()'s normalizer actually require. A longstanding bug,
        not something the wet-season streaming rewrite (0.1.0a19)
        introduced -- the pre-streaming stack-then-reduce implementation
        computed the identical gap count from the same
        np.any(np.isnan(...), axis=0) logic, just materializing the full
        stack first instead of accumulating it. See CHANGELOG.md for the
        full writeup.

        Reads self._wet_scene_valid_count_by_aoi -- a per-pixel running
        count folded in one scene at a time by prepare_wet_scenes(), as
        each wet scene was processed -- rather than re-deriving this
        from a full in-memory dict of every wet scene's array (which no
        longer exists; see prepare_wet_scenes()'s docstring). Same
        result as a stack-then-sum would give, just accumulated instead
        of materialized: sum is associative regardless of processing
        order.

        Sets
        ----
        self.scene_count : dict
            {aoi_id: DataArray}, one entry per AOI in
            self._wet_scene_valid_count_by_aoi that has at least one
            wet scene. Always set, regardless of export_raster.

        Writes
        ------
        output_base/flood_raster/floodvalidscenecount_<tag>/
            floodvalidscenecount_<tag>_<id>.tif : one per AOI, only if
            export_raster=True (no new attribute for this -- files only).
        """
        self.scene_count = dict()

        for id in tqdm(self._wet_scene_valid_count_by_aoi, desc='Computing valid-observation-count raster', disable=None):
            has_scenes = (id in self.wet_scene_paths and len(self.wet_scene_paths[id]) > 0) or \
                         (id in getattr(self, 'flood_dict', {}) and len(self.flood_dict[id]) > 0)
            if has_scenes:  # process only if there is a wet scene (throws error otherwise)
                self.scene_count[id] = xr.DataArray(
                    self._wet_scene_valid_count_by_aoi[id],
                    dims=self.mean_std_by_aoi[id].dims[1:],
                    coords={
                        'y':self.mean_std_by_aoi[id].coords['y'],
                        'x':self.mean_std_by_aoi[id].coords['x']
                    }
                )

        logger.info(f'Valid-observation-count raster computed for {len(self.scene_count)} AOI(s)')

        # export if the export parameter is true
        dry_year_begin = min(self.dry_years)
        dry_year_end = max(self.dry_years)
        wet_yearmonth_begin = self.wet_yearmonths[0]
        wet_yearmonth_end = self.wet_yearmonths[-1]

        if export_raster:
            flood_scenes_count_outfile = os.path.join(self.output_base, 'flood_raster', 'floodvalidscenecount_id.tif')
            yearmonthtag = f'DRY_{dry_year_begin}_{dry_year_end}_WET_{wet_yearmonth_begin}_{wet_yearmonth_end}'
            folder_to_create = os.path.split(flood_scenes_count_outfile)[0].replace('/flood_raster', f'/flood_raster/floodvalidscenecount_{yearmonthtag}/')
            if not os.path.exists(folder_to_create):
                os.makedirs(folder_to_create, exist_ok=True)

            for id in tqdm(self.scene_count, desc='Exporting valid-observation-count rasters', disable=None):
                outfile_flood = os.path.join(
                    folder_to_create,
                    os.path.split(flood_scenes_count_outfile)[-1].replace('_id.tif', f'{yearmonthtag}_{id}.tif')
                )
                autofloods.utils.export_xarray(self.scene_count[id], outfile_flood)
                self.project_flood_raster(outfile_flood, id)


    def project_flood_raster(self, infile, tile_id):
        """
        Stamp `infile`'s CRS tag as `tile_id`'s UTM zone (in place --
        pixel data untouched). export_xarray() writes rasters without
        embedding a CRS, since the reprojected/clipped input DataArray's
        own CRS metadata isn't always reliably attached by that point in
        the pipeline; this fixes that up afterward from the grid
        shapefile's authoritative `zone` column instead.
        """
        # Define the correct projection
        gdf = gpd.read_file(self.grid_shapefile_path)
        new_crs = utils.tile_epsg(gdf.loc[gdf[self.id_key] == tile_id].iloc[0])

        # Open the input GeoTIFF file and get its metadata. Since
        # export_xarray() started writing COGs (see autofloods.utils),
        # GDAL refuses in-place edits of a COG-layout file by default --
        # even a metadata-only one like this CRS-tag assignment -- to
        # protect the optimized tiling/overview layout from a rewrite
        # that could break it. A CRS tag update alone never touches
        # pixel data, tiling, or overviews, so IGNORE_COG_LAYOUT_BREAK is
        # genuinely safe here, not a real layout compromise.
        with rasterio.open(infile, 'r+', IGNORE_COG_LAYOUT_BREAK='YES') as src:
            src.crs = new_crs


    def monthly_sum(self, flood_classes=(1,)):
        """
        Aggregate every AOI's per-date flood stack (merge_floods_by_date()'s
        output, self.flood_raster_dict) into a per-month flood-day-count
        raster via postprocessing.aggregate_monthly() -- the final output
        expected_monthly_outfile()/is_fully_processed() check for.

        Sets
        ----
        Nothing on self -- disk output only (see Writes below). Reads
        self.flood_raster_dict, set by merge_floods_by_date(export_raster=True).

        Writes
        ------
        output_base/flood_raster/monthlyadded/floodextentstacked<tag>_<id>
            _monthly.tif : one per AOI in self.flood_raster_dict --
            pixel values are the per-month COUNT of dates a pixel was
            high-confidence flooded (nodata=255 wherever a pixel had
            zero valid observations all month, not a false 0).
        """
        for id in tqdm(self.flood_raster_dict, desc='Aggregating monthly sums', disable=None):
            autofloods.postprocessing.aggregate_monthly(self.flood_raster_dict[id], flood_classes=flood_classes)

        logger.info(f'Monthly aggregation complete for {len(self.flood_raster_dict)} AOI(s)')


    def flush_output(self, remove_slope=False):
        """
        Delete this run's intermediate output folders and scene-lookup
        JSON caches (NOT the final monthly/flood_raster outputs -- see
        create_out_dirs() for folder order; folders_to_create[-1] is
        the DEM/slope cache, excluded unless remove_slope=True since
        slope is expensive to recompute and reusable across years for
        the same AOI). This includes dry_scenes_cache/ and
        wet_scenes_cache/ (read_scenes()'s persistent per-(AOI, scene)
        cache, one reprojected NetCDF per scene -- can be sizeable,
        since it holds every scene at full tile resolution).
        Destructive and immediate --
        no confirmation, no recycle bin. Not currently called anywhere
        in this package; provided for callers who want to reclaim disk
        space between runs.
        """
        if remove_slope:
            folders_to_delete = self.folders_to_create[1:]
        else:
            folders_to_delete = self.folders_to_create[1:-1]

        # add json files to the delete list
        folders_to_delete = folders_to_delete + [
            self.dry_aoi_scene_json_file,
            self.dry_scene_aoi_json_file,
            self.wet_aoi_scene_json_file,
            self.wet_scene_aoi_json_file
        ]

        for folder in folders_to_delete:
            if os.path.isfile(folder):
                os.remove(folder)
            elif os.path.exists(folder):
                shutil.rmtree(folder, ignore_errors=True)





