# tests/test_opera_target_grid.py

"""
OPERASource.read_vv_vh(target_grid=...): bursts are warped straight onto
the tile grid and averaged where they overlap, with no gdalbuildvrt
involved; without target_grid the previous VRT-mosaic path is untouched.
Downloads are replaced by local synthetic GeoTIFFs; no network.
"""
import numpy as np
import rasterio
from rasterio.transform import from_origin
from unittest.mock import MagicMock, patch

from autofloods import preprocessing
from autofloods.sources.composite import TargetGrid
from autofloods.sources.opera import OPERASource

CRS = "EPSG:32645"
RES = 30.0


def _write(path, data, left, top):
    data = np.asarray(data, dtype="float32")
    with rasterio.open(str(path), "w", driver="GTiff", height=data.shape[0], width=data.shape[1], count=1,
                       dtype="float32", crs=CRS, transform=from_origin(left, top, RES, RES), nodata=0.0) as dst:
        dst.write(data, 1)
    return str(path)


def _pass_with_local_bursts(tmp_path, burst_values):
    """An OperaPass-like item whose `bursts` carry asset hrefs that resolve
    to local files; _download_burst is patched to return the local path
    (the href) unchanged."""
    bursts = []
    for i, (val, left) in enumerate(burst_values):
        vv = _write(tmp_path / f"b{i}_VV.tif", np.full((10, 6), val), left, 300.0)
        vh = _write(tmp_path / f"b{i}_VH.tif", np.full((10, 6), val / 10.0), left, 300.0)
        b = MagicMock()
        b.assets = {"0_VV": MagicMock(href=vv), "0_VH": MagicMock(href=vh)}
        bursts.append(b)
    item = MagicMock()
    item.bursts = bursts
    item.id = "OPERA_PASS_20240701"
    return item


class TestReadVvVhWithTargetGrid:
    def test_averages_overlapping_bursts_onto_the_grid_without_gdalbuildvrt(self, tmp_path):
        item = _pass_with_local_bursts(tmp_path, [(2.0, 0.0), (6.0, 120.0)])  # columns 0-5 and 4-9
        grid = TargetGrid(CRS, 0.0, 300.0, RES, 10, 10)
        src = OPERASource()
        with patch.object(src, "_download_burst", side_effect=lambda href, tmp_dir: href), \
             patch.object(src, "_build_vrt") as mock_vrt:
            vv, vh = src.read_vv_vh(item, target_grid=grid)
        mock_vrt.assert_not_called()
        assert vv.dims == ("band", "y", "x") and vv.shape == (1, 10, 10)
        assert vv.rio.crs.to_epsg() == 32645 and vv.rio.transform() == grid.transform
        v = vv.values[0]
        np.testing.assert_array_equal(v[:, :4], 2.0)
        np.testing.assert_array_equal(v[:, 4:6], 4.0)   # mean of 2 and 6 on the overlap
        np.testing.assert_array_equal(v[:, 6:], 6.0)
        np.testing.assert_allclose(vh.values[0][:, 4:6], 0.4)

    def test_overlap_first_uses_the_vrt_mosaic_and_still_lands_on_the_grid(self, tmp_path):
        item = _pass_with_local_bursts(tmp_path, [(2.0, 0.0)])
        grid = TargetGrid(CRS, 0.0, 300.0, RES, 10, 10)
        src = OPERASource()
        vv_local = item.bursts[0].assets["0_VV"].href
        vh_local = item.bursts[0].assets["0_VH"].href
        with patch.object(src, "_download_burst", side_effect=lambda href, tmp_dir: href), \
             patch.object(src, "_build_vrt", side_effect=lambda paths: paths[0]) as mock_vrt:
            vv, _ = src.read_vv_vh(item, target_grid=grid, overlap="first")
        assert mock_vrt.call_count == 2
        assert mock_vrt.call_args_list[0].args[0] == [vv_local]
        assert mock_vrt.call_args_list[1].args[0] == [vh_local]
        np.testing.assert_array_equal(vv.values[0][:, :6], 2.0)
        assert np.isnan(vv.values[0][:, 6:]).all()

    def test_invalid_overlap_rejected(self, tmp_path):
        item = _pass_with_local_bursts(tmp_path, [(2.0, 0.0)])
        src = OPERASource()
        try:
            src.read_vv_vh(item, target_grid=TargetGrid(CRS, 0.0, 300.0, RES, 10, 10), overlap="max")
        except ValueError as e:
            assert "overlap" in str(e)
        else:
            raise AssertionError("expected ValueError")

    def test_without_target_grid_the_vrt_path_is_unchanged(self, tmp_path):
        item = _pass_with_local_bursts(tmp_path, [(2.0, 0.0)])
        src = OPERASource()
        with patch.object(src, "_download_burst", side_effect=lambda href, tmp_dir: href), \
             patch.object(src, "_build_vrt", side_effect=lambda paths: paths[0]) as mock_vrt, \
             patch("autofloods.utils.open_rasterio_with_retry", return_value=MagicMock()) as mock_open:
            src.read_vv_vh(item)
        assert mock_vrt.call_count == 2 and mock_open.call_count == 2


class TestReadSentinel1StacTargetGrid:
    def test_passes_target_grid_only_when_given(self):
        source = MagicMock()
        import xarray as xr
        da = xr.DataArray(np.array([[1.0]]))
        source.read_vv_vh.return_value = (da, da)
        item = MagicMock(); item.id = "s"
        grid = TargetGrid(CRS, 0.0, 300.0, RES, 1, 1)
        preprocessing.read_sentinel1_stac(item, source, overview_level=None, target_grid=grid)
        assert source.read_vv_vh.call_args.kwargs["target_grid"] is grid
        source.reset_mock()
        preprocessing.read_sentinel1_stac(item, source, overview_level=None)
        assert "target_grid" not in source.read_vv_vh.call_args.kwargs


class TestTileTargetGrid:
    def test_from_zone_polygon_matches_clip_xarray_using_id_rule(self, tmp_path):
        import geopandas as gpd
        from shapely.geometry import box
        # a polygon in EPSG:4326 whose UTM-45N bounds define the grid
        gdf = gpd.GeoDataFrame({"ID": [7], "zone": ["45R"], "dry_month": ["04,05"]},
                               geometry=[box(85.0, 25.0, 85.05, 25.04)], crs="EPSG:4326")
        p = str(tmp_path / "grid.gpkg"); gdf.to_file(p)
        g = preprocessing.tile_target_grid(p, 7, cell_size=30)
        x_min, y_min, x_max, y_max = gdf.to_crs("EPSG:32645").total_bounds
        assert g.crs == "EPSG:32645"
        assert g.left == x_min and g.top == y_max
        assert g.width == int(np.ceil((x_max - x_min) / 30 - 1e-9))
        assert g.height == int(np.ceil((y_max - y_min) / 30 - 1e-9))

    def test_explicit_tile_bounds_columns_are_used_verbatim(self, tmp_path):
        import geopandas as gpd
        from shapely.geometry import box
        gdf = gpd.GeoDataFrame({"ID": [1], "zone": ["45R"], "epsg": [32645], "left": [399960.0], "top": [2900040.0],
                                "right": [509760.0], "bottom": [2790240.0]},
                               geometry=[box(85.0, 25.0, 86.0, 26.0)], crs="EPSG:4326")
        p = str(tmp_path / "s2.gpkg"); gdf.to_file(p)
        g = preprocessing.tile_target_grid(p, 1, cell_size=30)
        assert (g.crs, g.left, g.top, g.width, g.height) == ("EPSG:32645", 399960.0, 2900040.0, 3660, 3660)
