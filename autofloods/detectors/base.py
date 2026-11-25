# autofloods/detectors/base.py

from abc import ABC, abstractmethod

# Per-pixel flood class encoding shared by every FloodDetector and every
# consumer in this package (merge, aggregation, smoothing, polygonize,
# visualize). Changed in 0.1.0a29 from the previous 0/1/2/3 =
# none/VH/VV/both scheme so that the smallest non-zero code is the flood
# product itself and so that per-date rasters can be written as uint8
# with a real nodata value.
CLASS_NEITHER = 0      # neither band flagged (or flagged on a steep pixel)
CLASS_BOTH = 1         # VV and VH both flagged: the flood definition
CLASS_VV_ONLY = 2      # VV flagged only
CLASS_VH_ONLY = 3      # VH flagged only
CLASS_NODATA = 255     # no valid observation (NaN in memory, 255 on disk)
CLASS_DESC = 'flood_class: 0 neither, 1 both VV and VH (flood), 2 VV only, 3 VH only, 255 no data'
# Merge rank for same-date scenes: the class with the strongest flood
# evidence wins per pixel (both > single band > neither); nodata never
# beats a valid observation.
CLASS_MERGE_RANK = {CLASS_NEITHER: 1, CLASS_VV_ONLY: 2, CLASS_VH_ONLY: 2, CLASS_BOTH: 3}


import xarray as xr


class FloodDetector(ABC):
    """
    Contract a flood-classification method must satisfy so that
    autofloods.flood_mapper can run it without knowing which detection
    method it is.
    """

    @abstractmethod
    def fit_baseline(self, vv_stats: dict, vh_stats: dict) -> xr.DataArray:
        """
        Given the dry-season VV and VH per-pixel statistics for one tile
        (as produced by autofloods.preprocessing.compute_dry_baseline_stats
        -- each a dict with 'mean' and 'std' DataArray keys, computed via
        Welford's online algorithm rather than a fully-materialized
        stack), return whatever per-pixel baseline this method needs
        (Z-score: mean+std per band). If requires_baseline_fitting is
        False, this may be a no-op returning an empty/marker DataArray --
        callers should check that flag rather than assume this always
        does real work.
        """

    @abstractmethod
    def detect(self, baseline: xr.DataArray, wet_scene: xr.DataArray) -> xr.DataArray:
        """
        Given the baseline from fit_baseline() and one wet-season scene
        (a DataArray with band=['vv_ds', 'vh_ds']), return a classified
        DataArray using this package's existing 0/1/2/3
        (neither/both/VV-only/VH-only) encoding: CLASS_NEITHER=0,
        CLASS_BOTH=1 (the flood definition), CLASS_VV_ONLY=2,
        CLASS_VH_ONLY=3; NaN where no valid observation (written as
        CLASS_NODATA=255 on disk).
        """

    @property
    @abstractmethod
    def requires_slope_mask(self) -> bool:
        """
        Whether detect()'s output should still go through the existing
        slope-masking post-step.
        """

    @property
    @abstractmethod
    def requires_baseline_fitting(self) -> bool:
        """
        Whether this detector needs a per-tile dry-season baseline at
        all. False for e.g. a pretrained deep-learning backend that loads
        weights once, globally, rather than fitting per-AOI. When False,
        callers should skip fit_baseline() entirely rather than call it
        and discard the result.
        """
