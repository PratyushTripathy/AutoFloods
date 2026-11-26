# tests/test_composite.py

"""
autofloods.sources.composite: warping single files onto a fixed target
grid and averaging overlapping files. Synthetic GeoTIFFs only, no
network, no GDAL command-line tools.
"""
import numpy as np
import pytest
import rasterio
from rasterio.transform import from_origin

from autofloods.sources.composite import (TargetGrid, composite_files_to_grid,
                                          composite_to_dataarray, warp_file_to_grid)

CRS = "EPSG:32645"
RES = 30.0


def _write(path, data, left, top, res=RES, crs=CRS, nodata=None):
    data = np.asarray(data, dtype="float32")
    with rasterio.open(str(path), "w", driver="GTiff", height=data.shape[0], width=data.shape[1], count=1,
                       dtype="float32", crs=crs, transform=from_origin(left, top, res, res), nodata=nodata) as dst:
        dst.write(data, 1)
    return str(path)


def _grid(left=0.0, top=300.0, width=10, height=10):
    return TargetGrid(CRS, left, top, RES, width, height)


class TestTargetGrid:
    def test_properties(self):
        g = _grid()
        assert (g.right, g.bottom) == (300.0, 0.0)
        assert g.shape == (10, 10)
        assert g.transform == from_origin(0.0, 300.0, RES, RES)

    def test_from_bounds_rounds_outward_to_whole_pixels(self):
        g = TargetGrid.from_bounds(CRS, 0.0, 0.0, 295.0, 301.0, RES)
        assert (g.width, g.height) == (10, 11)
        assert g.left == 0.0 and g.top == 301.0


class TestWarpFileToGrid:
    def test_aligned_file_lands_exactly_without_resampling_artifacts(self, tmp_path):
        data = np.arange(100, dtype="float32").reshape(10, 10) + 1.0
        p = _write(tmp_path / "a.tif", data, 0.0, 300.0)
        r0, c0, arr = warp_file_to_grid(p, _grid())
        assert (r0, c0) == (0, 0)
        np.testing.assert_array_equal(arr, data)

    def test_offset_file_is_placed_at_the_right_window(self, tmp_path):
        # a 4x4 file whose top-left is 3 px right and 2 px down from the grid origin
        data = np.full((4, 4), 7.0, dtype="float32")
        p = _write(tmp_path / "b.tif", data, 90.0, 240.0)
        r0, c0, arr = warp_file_to_grid(p, _grid())
        assert (r0, c0) == (2, 3)
        assert arr.shape == (4, 4)
        np.testing.assert_array_equal(arr, 7.0)

    def test_file_outside_grid_returns_none(self, tmp_path):
        p = _write(tmp_path / "far.tif", np.ones((4, 4)), 5000.0, 5000.0)
        assert warp_file_to_grid(p, _grid()) is None

    def test_file_partly_outside_grid_is_clipped(self, tmp_path):
        data = np.full((4, 4), 2.0, dtype="float32")
        p = _write(tmp_path / "edge.tif", data, 240.0, 60.0)  # extends 2 px past the right and bottom
        r0, c0, arr = warp_file_to_grid(p, _grid())
        assert (r0, c0) == (8, 8)
        assert arr.shape == (2, 2)

    def test_nodata_becomes_nan(self, tmp_path):
        data = np.full((4, 4), 5.0, dtype="float32")
        data[0, 0] = -9999.0
        p = _write(tmp_path / "nd.tif", data, 0.0, 300.0, nodata=-9999.0)
        _, _, arr = warp_file_to_grid(p, _grid())
        assert np.isnan(arr[0, 0]) and arr[0, 1] == 5.0

    def test_cross_crs_warp_is_nearest_and_lands_on_grid(self, tmp_path):
        # a file in the neighbouring UTM zone (44N) covering a 45N grid near
        # the zone boundary: place it by transforming the grid's own bounds
        # into 44N, so the overlap is guaranteed whatever the zone offset is
        from rasterio.warp import transform_bounds
        grid = TargetGrid(CRS, 200_000.0, 2_900_000.0, RES, 20, 20)
        l, b, r, t = transform_bounds(CRS, "EPSG:32644", grid.left, grid.bottom, grid.right, grid.top, densify_pts=21)
        left44, top44 = l - 5 * RES, t + 5 * RES
        n = int(np.ceil((r - l) / RES)) + 10
        with rasterio.open(str(tmp_path / "z44.tif"), "w", driver="GTiff", height=n, width=n, count=1,
                           dtype="float32", crs="EPSG:32644",
                           transform=from_origin(left44, top44, RES, RES)) as dst:
            dst.write(np.full((n, n), 3.0, dtype="float32"), 1)
        placed = warp_file_to_grid(str(tmp_path / "z44.tif"), grid)
        assert placed is not None
        _, _, arr = placed
        vals = arr[np.isfinite(arr)]
        assert vals.size > 0
        np.testing.assert_array_equal(vals, 3.0)  # nearest never blends values


class TestCompositeFilesToGrid:
    def test_single_file_mean_equals_file(self, tmp_path):
        data = np.full((10, 10), 4.0, dtype="float32")
        p = _write(tmp_path / "one.tif", data, 0.0, 300.0)
        mean, counts = composite_files_to_grid([p], _grid())
        np.testing.assert_array_equal(mean, 4.0)
        np.testing.assert_array_equal(counts, 1)

    def test_overlap_is_averaged_and_counts_track_contributors(self, tmp_path):
        a = _write(tmp_path / "a.tif", np.full((10, 6), 2.0), 0.0, 300.0)      # columns 0-5
        b = _write(tmp_path / "b.tif", np.full((10, 6), 6.0), 120.0, 300.0)    # columns 4-9
        mean, counts = composite_files_to_grid([a, b], _grid())
        np.testing.assert_array_equal(mean[:, :4], 2.0)
        np.testing.assert_array_equal(mean[:, 4:6], 4.0)   # overlap: (2 + 6) / 2
        np.testing.assert_array_equal(mean[:, 6:], 6.0)
        np.testing.assert_array_equal(counts[:, 4:6], 2)
        np.testing.assert_array_equal(counts[:, :4], 1)

    def test_nodata_and_nonpositive_never_enter_the_mean(self, tmp_path):
        a_data = np.full((10, 10), 2.0, dtype="float32")
        a_data[0, 0] = -9999.0      # declared nodata
        a_data[0, 1] = 0.0          # non-positive linear power
        a_data[0, 2] = np.nan       # NaN
        a = _write(tmp_path / "a.tif", a_data, 0.0, 300.0, nodata=-9999.0)
        b = _write(tmp_path / "b.tif", np.full((10, 10), 6.0), 0.0, 300.0)
        mean, counts = composite_files_to_grid([a, b], _grid())
        # where a is invalid the mean is b alone, not (invalid + 6) / 2
        assert mean[0, 0] == 6.0 and mean[0, 1] == 6.0 and mean[0, 2] == 6.0
        assert counts[0, 0] == 1 and counts[0, 1] == 1 and counts[0, 2] == 1
        assert mean[5, 5] == 4.0 and counts[5, 5] == 2

    def test_unobserved_pixels_are_nan_with_zero_count(self, tmp_path):
        a = _write(tmp_path / "a.tif", np.full((5, 5), 2.0), 0.0, 300.0)  # top-left quarter only
        mean, counts = composite_files_to_grid([a], _grid())
        assert np.isnan(mean[9, 9]) and counts[9, 9] == 0
        assert mean[0, 0] == 2.0

    def test_file_outside_grid_is_skipped(self, tmp_path):
        a = _write(tmp_path / "a.tif", np.full((10, 10), 2.0), 0.0, 300.0)
        far = _write(tmp_path / "far.tif", np.full((4, 4), 9.0), 9000.0, 9000.0)
        mean, _ = composite_files_to_grid([a, far], _grid())
        np.testing.assert_array_equal(mean, 2.0)

    def test_custom_valid_predicate(self, tmp_path):
        a = _write(tmp_path / "a.tif", np.full((10, 10), -1.0), 0.0, 300.0)
        mean, counts = composite_files_to_grid([a], _grid(), valid=np.isfinite)
        np.testing.assert_array_equal(mean, -1.0)
        np.testing.assert_array_equal(counts, 1)


class TestCompositeToDataArray:
    def test_coordinates_are_pixel_centres_and_crs_is_set(self):
        g = _grid()
        mean = np.zeros(g.shape, dtype="float32")
        da = composite_to_dataarray(mean, g)
        assert da.dims == ("band", "y", "x")
        assert da.rio.crs.to_epsg() == 32645
        assert da.x.values[0] == pytest.approx(15.0) and da.y.values[0] == pytest.approx(285.0)
        assert da.rio.transform() == g.transform
