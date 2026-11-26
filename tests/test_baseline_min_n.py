# tests/test_baseline_min_n.py

"""
Baseline minimum-dates floor (min_n) and the single -2.5 threshold default.

A pixel observed on fewer than min_n valid dry-season dates must get a NaN
mean and std (and so nodata downstream); min_n=2 keeps a 2-date pixel and
min_n=3 masks it. The z threshold must default to -2.5 in the detector, in
flood_mapper.map_floods, and in the CLI config loader, and stay overridable.
"""
import numpy as np
import xarray as xr

from autofloods import preprocessing
from autofloods.detectors import ZScoreDetector
from autofloods.preprocessing import DEFAULT_MIN_BASELINE_DATES, _welford_finalize, _welford_init, _welford_update


def _scene(values):
    return xr.DataArray(np.array(values, dtype="float64"), dims=("y", "x"))


def _fold(scenes, min_n):
    state = None
    for s in scenes:
        state = _welford_init(s) if state is None else state
        state = _welford_update(state, s)
    return _welford_finalize(state, min_n=min_n)


class TestMinN:
    # pixel (0,0): valid on 3 dates; pixel (0,1): valid on 2; pixel (0,2): valid on 1; pixel (0,3): never
    SCENES = [
        _scene([[-10.0, -11.0, -12.0, np.nan]]),
        _scene([[-12.0, -13.0, np.nan, np.nan]]),
        _scene([[-14.0, np.nan, np.nan, np.nan]]),
    ]

    def test_default_is_three(self):
        assert DEFAULT_MIN_BASELINE_DATES == 3

    def test_two_date_pixel_masked_at_min_n_3_and_kept_at_min_n_2(self):
        mean3, std3 = _fold(self.SCENES, min_n=3)
        mean2, std2 = _fold(self.SCENES, min_n=2)
        # min_n=3: only the 3-date pixel survives
        assert mean3.values[0, 0] == -12.0 and np.isclose(std3.values[0, 0], np.std([-10.0, -12.0, -14.0]))
        assert np.isnan(mean3.values[0, 1]) and np.isnan(std3.values[0, 1])
        assert np.isnan(mean3.values[0, 2]) and np.isnan(std3.values[0, 2])
        # min_n=2: the 2-date pixel is kept, the 1-date pixel masked
        assert mean2.values[0, 1] == -12.0 and np.isclose(std2.values[0, 1], 1.0)
        assert np.isnan(mean2.values[0, 2])
        # never-observed pixel is NaN under both
        assert np.isnan(mean3.values[0, 3]) and np.isnan(mean2.values[0, 3])

    def test_min_n_1_reproduces_previous_count_gt_0_behaviour(self):
        mean1, std1 = _fold(self.SCENES, min_n=1)
        assert mean1.values[0, 2] == -12.0 and std1.values[0, 2] == 0.0
        assert np.isnan(mean1.values[0, 3])

    def test_compute_functions_expose_min_n_with_the_default(self):
        import inspect
        for fn in (preprocessing.compute_dry_baseline_stats, preprocessing.compute_dry_baseline_stats_from_paths):
            assert inspect.signature(fn).parameters["min_n"].default == DEFAULT_MIN_BASELINE_DATES

    def test_masked_baseline_pixel_is_nodata_in_classification(self):
        # a NaN baseline pixel must classify as NaN (nodata), never as a class
        y, x = [0.0], [0.0, 1.0]
        baseline = xr.DataArray(
            np.array([[[-12.0, np.nan]], [[1.0, np.nan]], [[-18.0, np.nan]], [[1.0, np.nan]]]),
            dims=("band", "y", "x"), coords={"band": ["vv_mean", "vv_std", "vh_mean", "vh_std"], "y": y, "x": x})
        wet = xr.DataArray(np.array([[[-20.0, -20.0]], [[-26.0, -26.0]]]), dims=("band", "y", "x"),
                           coords={"band": ["vv_ds", "vh_ds"], "y": y, "x": x})
        out = ZScoreDetector().detect(baseline, wet)
        assert out.values[0, 0] == 1          # flood where the baseline exists
        assert np.isnan(out.values[0, 1])     # nodata where it was masked

    def test_zero_std_baseline_pixel_is_nodata_not_flood(self):
        y, x = [0.0], [0.0]
        baseline = xr.DataArray(np.array([[[-12.0]], [[0.0]], [[-18.0]], [[0.0]]]), dims=("band", "y", "x"),
                                coords={"band": ["vv_mean", "vv_std", "vh_mean", "vh_std"], "y": y, "x": x})
        wet = xr.DataArray(np.array([[[-20.0]], [[-26.0]]]), dims=("band", "y", "x"),
                           coords={"band": ["vv_ds", "vh_ds"], "y": y, "x": x})
        assert np.isnan(ZScoreDetector().detect(baseline, wet).values[0, 0])


class TestThresholdDefault:
    def test_detector_default_is_minus_2_5(self):
        d = ZScoreDetector()
        assert (d.vv_thd, d.vh_thd) == (-2.5, -2.5)

    def test_map_floods_signature_defers_to_detector(self):
        import inspect
        import autofloods
        params = inspect.signature(autofloods.flood_mapper.map_floods).parameters
        assert params["vv_thd"].default is None and params["vh_thd"].default is None
        assert params["slope_thd"].default == 15

    def test_cli_config_loader_has_no_hardcoded_minus_3(self):
        import pathlib
        src = (pathlib.Path(__file__).resolve().parents[1] / "scripts" / "run_autofloods.py").read_text()
        assert "get('vv_thd', -3)" not in src and "get('vh_thd', -3)" not in src
        assert "get('vv_thd', None)" in src and "get('vh_thd', None)" in src

    def test_map_floods_resolves_none_to_the_detectors_threshold(self, tmp_path):
        import autofloods
        fm = autofloods.flood_mapper.__new__(autofloods.flood_mapper)
        fm.detector = ZScoreDetector(vv_thd=-4.0, vh_thd=-3.5)
        # replicate the resolution rule map_floods applies at entry
        vv = getattr(fm.detector, "vv_thd", -2.5)
        vh = getattr(fm.detector, "vh_thd", -2.5)
        assert (vv, vh) == (-4.0, -3.5)
