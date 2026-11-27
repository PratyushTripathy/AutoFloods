# tests/test_streaming.py

"""
flood_mapper.run_streaming(): per-date composite -> dB -> classify -> COG
with nothing cached, the 1% coverage skip, the 3-dry-date tile rule, the
per-date hook, resumability, and OPERASource's parallel burst downloads.
All synthetic: the source is a stub whose read_vv_vh returns arrays on the
tile grid; no network, no GDAL command-line tools.
"""
import json
import os
import types

import geopandas as gpd
import numpy as np
import pytest
import rasterio
import xarray as xr
from shapely.geometry import box

import autofloods
from autofloods import streaming
from autofloods.detectors import CLASS_BOTH, CLASS_NODATA, ZScoreDetector
from autofloods.sources.composite import TargetGrid, composite_to_dataarray

H = W = 12


def _grid_file(tmp_path):
    # a small EPSG:32645 tile given as explicit bounds, so tile_target_grid is exact
    gdf = gpd.GeoDataFrame(
        {"ID": [1], "zone": ["45R"], "dry_month": ["04,05"], "epsg": [32645],
         "left": [400000.0], "top": [2800000.0], "right": [400000.0 + W * 30.0], "bottom": [2800000.0 - H * 30.0]},
        geometry=[box(85.0, 25.0, 85.01, 25.01)], crs="EPSG:4326")
    p = str(tmp_path / "grid.gpkg"); gdf.to_file(p)
    return p


class StubSource:
    """read_vv_vh(target_grid=...) returns linear-power arrays from a dict of
    pass id -> (vv_linear_2d, vh_linear_2d); records how it was called."""
    def __init__(self, scenes):
        self.scenes = scenes
        self.calls = []

    def read_vv_vh(self, item, overview_level=None, bbox=None, target_grid=None, overlap="average"):
        self.calls.append((item.id, target_grid is not None))
        vv, vh = self.scenes[item.id]
        return composite_to_dataarray(vv.astype("float32"), target_grid), composite_to_dataarray(vh.astype("float32"), target_grid)


def _pass(pid, n_bursts=2):
    return types.SimpleNamespace(id=pid, bursts=[object()] * n_bursts)


def _db(v):
    return 10 ** (v / 10.0)


def _make_fm(tmp_path, dry_ids, wet_ids, scenes, slope_deg=0.0):
    grid_path = _grid_file(tmp_path)
    fm = autofloods.flood_mapper(grid_shapefile=grid_path, grid_id_list=[1], dry_years=[2024, 2024],
                                 wet_duration=["2024/07", "2024/07"], detector=ZScoreDetector(),
                                 output_dir=str(tmp_path / "out"), slope_dir=str(tmp_path / "out" / "slope"))
    fm.source = StubSource(scenes)
    fm.dry_s1_scenes = [_pass(i) for i in dry_ids]
    fm.wet_s1_scenes = [_pass(i) for i in wet_ids]
    fm.dry_aoi_scene_dict = {1: list(dry_ids)}
    fm.wet_aoi_scene_dict = {1: list(wet_ids)}
    # a slope raster on the tile grid
    g = TargetGrid("EPSG:32645", 400000.0, 2800000.0, 30.0, W, H)
    y = g.top - (np.arange(H) + 0.5) * 30.0; x = g.left + (np.arange(W) + 0.5) * 30.0
    sl = xr.DataArray(np.full((1, H, W), slope_deg, dtype="float32"), dims=("band", "y", "x"),
                      coords={"band": [1], "y": y, "x": x}).rio.write_crs("EPSG:32645")
    os.makedirs(fm.slope_dir, exist_ok=True)
    autofloods.utils.export_xarray(sl, os.path.join(fm.slope_dir, autofloods.SLOPE_OUTFILE).replace("_id.nc", "_1.nc"))
    return fm


def _scenes(flood_pixels=((2, 2),), dry_db=-12.0, n_dry=3):
    """n_dry dry scenes around dry_db with a little spread; one wet scene
    at the dry level except at flood_pixels, which drop by 10 dB in both
    bands."""
    rng = np.random.default_rng(0)
    scenes = {}
    for i in range(n_dry):
        d = dry_db + rng.normal(0, 0.3, (H, W))
        scenes[f"OPERA_PASS_2024040{i + 1}"] = (_db(d), _db(d - 6))
    wet = np.full((H, W), dry_db); wet_vh = np.full((H, W), dry_db - 6)
    for (r, c) in flood_pixels:
        wet[r, c] -= 10; wet_vh[r, c] -= 10
    scenes["OPERA_PASS_20240715"] = (_db(wet), _db(wet_vh))
    return scenes


class TestRunStreaming:
    def test_writes_uint8_class_cog_per_date_with_no_cache_and_grid_passed_to_source(self, tmp_path):
        scenes = _scenes()
        fm = _make_fm(tmp_path, [f"OPERA_PASS_2024040{i}" for i in (1, 2, 3)], ["OPERA_PASS_20240715"], scenes)
        outcome = fm.run_streaming()
        assert outcome[1]["status"] == "ok" and outcome[1]["n_dates_written"] == 1
        path = fm.flood_dict[1]["OPERA_PASS_20240715"]
        with rasterio.open(path) as s:
            assert s.dtypes[0] == "uint8" and s.nodata == 255 and s.crs.to_epsg() == 32645
            a = s.read(1)
            assert s.tags()["baseline_min_n"] == "3" and s.tags()["min_coverage"] == "0.01"
        assert a[2, 2] == CLASS_BOTH and a[0, 0] == 0
        assert all(used_grid for _, used_grid in fm.source.calls)
        assert not os.path.exists(fm.wet_scenes_cache_dir) or not os.listdir(fm.wet_scenes_cache_dir)
        assert not os.path.exists(fm.dry_scenes_cache_dir) or not os.listdir(fm.dry_scenes_cache_dir)
        assert os.path.exists(os.path.join(fm.output_base, "flood_raster", "dates_1.csv"))
        np.testing.assert_array_equal(fm._wet_scene_valid_count_by_aoi[1], 1)

    def test_downstream_merge_count_monthly_run_unchanged(self, tmp_path):
        scenes = _scenes()
        fm = _make_fm(tmp_path, [f"OPERA_PASS_2024040{i}" for i in (1, 2, 3)], ["OPERA_PASS_20240715"], scenes)
        fm.run_streaming()
        fm.merge_floods_by_date(export_raster=True)
        fm.generate_number_of_scenes(export_raster=True)
        fm.monthly_sum()
        assert os.path.exists(fm.expected_monthly_outfile(1))
        with rasterio.open(fm.expected_monthly_outfile(1)) as s:
            m = s.read(1)
        assert m[2, 2] == 1 and m[0, 0] == 0

    def test_coverage_skip_writes_no_raster_and_logs_row(self, tmp_path, caplog):
        scenes = _scenes()
        # a wet date that is almost all nodata (linear 0 -> NaN in dB)
        sparse = np.zeros((H, W)); sparse[0, 0] = _db(-12.0)
        scenes["OPERA_PASS_20240716"] = (sparse, sparse)
        fm = _make_fm(tmp_path, [f"OPERA_PASS_2024040{i}" for i in (1, 2, 3)],
                      ["OPERA_PASS_20240715", "OPERA_PASS_20240716"], scenes)
        import logging
        with caplog.at_level(logging.INFO, logger="autofloods"):
            outcome = fm.run_streaming()
        assert outcome[1]["n_dates_written"] == 1 and outcome[1]["n_dates_skipped"] == 1
        assert "OPERA_PASS_20240716" not in fm.flood_dict[1]
        assert "skipped: below min coverage" in caplog.text
        import csv
        rows = {r["pass_id"]: r for r in csv.DictReader(open(os.path.join(fm.output_base, "flood_raster", "dates_1.csv")))}
        assert rows["OPERA_PASS_20240716"]["status"] == "skipped: below min coverage"
        assert float(rows["OPERA_PASS_20240716"]["coverage"]) <= 0.01

    def test_fewer_than_three_dry_dates_is_nodata_outcome(self, tmp_path):
        scenes = _scenes(n_dry=2)
        fm = _make_fm(tmp_path, ["OPERA_PASS_20240401", "OPERA_PASS_20240402"], ["OPERA_PASS_20240715"], scenes)
        with pytest.raises(streaming.NoDryDataError, match="only 2 dry-season date"):
            fm.run_streaming()
        prep = json.load(open(os.path.join(fm.output_base, "prep_1.json")))
        assert prep["status"].startswith("nodata: only 2")
        assert fm.source.calls == []        # nothing was read
        assert not os.path.exists(os.path.join(fm.output_base, "flood_raster", "dates_1.csv"))

    def test_min_dry_dates_override(self, tmp_path):
        scenes = _scenes(n_dry=2)
        fm = _make_fm(tmp_path, ["OPERA_PASS_20240401", "OPERA_PASS_20240402"], ["OPERA_PASS_20240715"], scenes)
        outcome = fm.run_streaming(min_dry_dates=2, min_n=2)
        assert outcome[1]["status"] == "ok"

    def test_per_date_hook_called_for_written_dates_only(self, tmp_path):
        scenes = _scenes()
        sparse = np.zeros((H, W)); scenes["OPERA_PASS_20240716"] = (sparse, sparse)
        fm = _make_fm(tmp_path, [f"OPERA_PASS_2024040{i}" for i in (1, 2, 3)],
                      ["OPERA_PASS_20240715", "OPERA_PASS_20240716"], scenes)
        seen = []
        fm.run_streaming(per_date_hook=lambda path, date, row: seen.append((os.path.basename(path), date)))
        assert seen == [(os.path.basename(fm.flood_dict[1]["OPERA_PASS_20240715"]), "20240715")]

    def test_resume_skips_done_dates_without_rereading(self, tmp_path):
        scenes = _scenes()
        fm = _make_fm(tmp_path, [f"OPERA_PASS_2024040{i}" for i in (1, 2, 3)], ["OPERA_PASS_20240715"], scenes)
        fm.run_streaming()
        n_calls = len(fm.source.calls)
        fm.source.calls.clear()
        fm.run_streaming()
        assert fm.source.calls == []            # baseline reloaded, date already written
        assert n_calls == 4                     # 3 dry + 1 wet the first time

    def test_slope_rule_zeroes_steep_pixels(self, tmp_path):
        scenes = _scenes()
        fm = _make_fm(tmp_path, [f"OPERA_PASS_2024040{i}" for i in (1, 2, 3)], ["OPERA_PASS_20240715"], scenes,
                      slope_deg=30.0)
        fm.run_streaming(slope_thd=15)
        with rasterio.open(fm.flood_dict[1]["OPERA_PASS_20240715"]) as s:
            assert s.read(1)[2, 2] == 0

    def test_source_without_target_grid_raises(self, tmp_path):
        scenes = _scenes()
        fm = _make_fm(tmp_path, [f"OPERA_PASS_2024040{i}" for i in (1, 2, 3)], ["OPERA_PASS_20240715"], scenes)
        class Old:
            def read_vv_vh(self, item, overview_level=None, bbox=None):
                raise AssertionError("must not be called")
        fm.source = Old()
        with pytest.raises(NotImplementedError, match="target_grid"):
            fm.run_streaming()


class TestStreamingHelpers:
    def test_linear_pair_to_db_masks_nonpositive_and_sentinel(self):
        g = TargetGrid("EPSG:32645", 0.0, 90.0, 30.0, 3, 1)
        vv = composite_to_dataarray(np.array([[1.0, 0.0, 10 ** 2.0]], dtype="float32"), g)   # 0 dB, invalid, 20 dB
        vh = composite_to_dataarray(np.array([[0.1, 0.1, 0.1]], dtype="float32"), g)
        a, b = streaming.linear_pair_to_db(vv, vh)
        assert a[0, 0] == 0.0 and np.isnan(a[0, 1]) and np.isnan(a[0, 2])
        np.testing.assert_allclose(b, -10.0, atol=1e-5)

    def test_date_of_pass(self):
        assert streaming.date_of_pass("OPERA_PASS_20200717") == "20200717"


class TestOperaParallelDownloads:
    def test_download_workers_default_and_pool_used(self, tmp_path):
        from unittest.mock import patch
        from autofloods.sources.opera import OPERASource
        src = OPERASource()
        assert src.download_workers == 4
        src2 = OPERASource(download_workers=1)
        assert src2.download_workers == 1
        # with a grid and a stubbed downloader, both bands' bursts are fetched and composited
        from rasterio.transform import from_origin
        def write(p, val):
            with rasterio.open(p, "w", driver="GTiff", height=4, width=4, count=1, dtype="float32", crs="EPSG:32645",
                               transform=from_origin(0.0, 120.0, 30.0, 30.0)) as d:
                d.write(np.full((4, 4), val, "float32"), 1)
            return p
        vv = write(str(tmp_path / "VV.tif"), 2.0); vh = write(str(tmp_path / "VH.tif"), 4.0)
        b = types.SimpleNamespace(assets={"0_VV": types.SimpleNamespace(href=vv), "0_VH": types.SimpleNamespace(href=vh)})
        item = types.SimpleNamespace(id="OPERA_PASS_20240701", bursts=[b, b])
        order = []
        with patch.object(src, "_download_burst", side_effect=lambda h, d: (order.append(h), h)[1]):
            a, c = src.read_vv_vh(item, target_grid=TargetGrid("EPSG:32645", 0.0, 120.0, 30.0, 4, 4))
        assert sorted(order) == sorted([vv, vv, vh, vh])
        np.testing.assert_array_equal(a.values[0], 2.0)
        np.testing.assert_array_equal(c.values[0], 4.0)
