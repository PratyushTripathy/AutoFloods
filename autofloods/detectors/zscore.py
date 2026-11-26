# autofloods/detectors/zscore.py

import numpy as np
import xarray as xr

from .base import FloodDetector



def _combine_band_flags(floods_vv, floods_vh):
    """Fold two 0/1 per-band flag DataArrays into the package class
    encoding (see detectors.base): CLASS_BOTH where both flag,
    CLASS_VV_ONLY / CLASS_VH_ONLY where one does, CLASS_NEITHER otherwise."""
    from .base import CLASS_BOTH, CLASS_NEITHER, CLASS_VH_ONLY, CLASS_VV_ONLY
    vv = floods_vv.values == 1
    vh = floods_vh.values == 1
    combined = floods_vv * 0 + CLASS_NEITHER
    combined = combined.where(~(vv & ~vh), CLASS_VV_ONLY)
    combined = combined.where(~(vh & ~vv), CLASS_VH_ONLY)
    combined = combined.where(~(vv & vh), CLASS_BOTH)
    return combined

class ZScoreDetector(FloodDetector):
    """
    Z-score anomaly detection on VV/VH backscatter, adapted from Tripathy
    & Malladi (2022) / Global Flood Mapper. A pixel is flagged as flooded
    where its wet-season Z-score (relative to the dry-season per-pixel
    mean and standard deviation) falls below a threshold. Pixels flagged
    in both VV and VH are the flood class (1); pixels flagged in only one
    band are VV-only (2) or VH-only (3) -- see detectors.base. This is the pipeline's default and only field-validated
    detector.
    """

    def __init__(self, vv_thd: float = -2.5, vh_thd: float = -2.5):
        """
        Parameters
        ----------
        vv_thd, vh_thd : float
            Z-score thresholds for the VV and VH bands; a pixel is
            flagged flooded in that band when its anomaly is <= this
            value (more negative = stricter).
        """
        self.vv_thd = vv_thd
        self.vh_thd = vh_thd

    def fit_baseline(self, vv_stats, vh_stats):
        """
        Per-pixel dry-season mean and standard deviation for each band
        (already computed by
        autofloods.preprocessing.compute_dry_baseline_stats), concatenated
        along a new `band` coordinate
        ['vv_mean', 'vv_std', 'vh_mean', 'vh_std'].
        """
        return xr.concat(
            [
                vv_stats['mean'],
                vv_stats['std'],
                vh_stats['mean'],
                vh_stats['std'],
            ],
            dim='band',
        ).assign_coords(band=['vv_mean', 'vv_std', 'vh_mean', 'vh_std'])

    def detect(self, baseline, wet_scene):
        """
        Classify `wet_scene` against `baseline` using per-band Z-score
        thresholds (self.vv_thd, self.vh_thd). Returns the 0/1/2/3
        (neither/both/VV-only/VH-only) encoding described in
        FloodDetector.detect. Pixels where either band's anomaly is NaN
        (e.g. a tile-edge artifact or missing input data) are set to NaN
        in the output rather than 0, so gaps aren't misread as "not
        flooded".
        """
        # calculate anomaly and flood cells for VV band
        anomaly_vv = (wet_scene.loc['vv_ds'] - baseline.loc['vv_mean']) / baseline.loc['vv_std']
        floods_vv = (anomaly_vv < self.vv_thd).astype(int)

        # calculate anomaly and flood cells for VH band
        anomaly_vh = (wet_scene.loc['vh_ds'] - baseline.loc['vh_mean']) / baseline.loc['vh_std']
        floods_vh = (anomaly_vh < self.vh_thd).astype(int)

        combined_floods = _combine_band_flags(floods_vv, floods_vh)

        # `NaN < threshold` evaluates to False, so a NaN baseline or
        # wet-scene pixel (e.g. a tile-edge interpolation artifact, or a
        # genuine data gap) would otherwise silently resolve to a
        # valid-looking 0 ("not flooded") via .astype(int) above --
        # indistinguishable from a real negative observation. Re-mask
        # with NaN wherever either band's input was actually invalid, so
        # it exports and aggregates as nodata instead of a false zero.
        # A zero-std baseline pixel yields an infinite anomaly; treat it as
        # invalid like NaN (the baseline's min_n floor normally prevents it).
        invalid = (anomaly_vv.isnull() | anomaly_vh.isnull()
                   | ~np.isfinite(anomaly_vv.values) | ~np.isfinite(anomaly_vh.values))
        combined_floods = combined_floods.where(~invalid.values)

        return combined_floods

    @property
    def requires_slope_mask(self):
        return True

    @property
    def requires_baseline_fitting(self):
        return True
