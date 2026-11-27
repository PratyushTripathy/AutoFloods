# tests/test_class_codes.py

"""
The per-pixel flood class encoding (autofloods.detectors.base): 0 neither,
1 both VV and VH (the flood definition), 2 VV only, 3 VH only, 255 nodata
on disk / NaN in memory. Covers the shared band-flag combiner every
detector uses, the rank-based same-date merge, and export_xarray's
CRS / dtype / nodata / tag handling for class rasters.
"""
import numpy as np
import pytest
import rasterio
import rioxarray  # noqa: F401 -- registers the .rio accessor
import xarray as xr

from autofloods import utils
from autofloods.detectors import (CLASS_BOTH, CLASS_DESC, CLASS_NEITHER, CLASS_NODATA,
                                  CLASS_VH_ONLY, CLASS_VV_ONLY, ZScoreDetector)
from autofloods.detectors.zscore import _combine_band_flags


def _flags(values):
    return xr.DataArray(np.array(values), dims=('y', 'x'))


class TestEncoding:
    def test_constants(self):
        assert (CLASS_NEITHER, CLASS_BOTH, CLASS_VV_ONLY, CLASS_VH_ONLY, CLASS_NODATA) == (0, 1, 2, 3, 255)
        assert CLASS_DESC.startswith('flood_class: 0 neither, 1 both')

    def test_combiner_maps_every_flag_pair(self):
        vv = _flags([[0, 1, 0, 1]])
        vh = _flags([[0, 0, 1, 1]])
        out = _combine_band_flags(vv, vh)
        np.testing.assert_array_equal(out.values, [[CLASS_NEITHER, CLASS_VV_ONLY, CLASS_VH_ONLY, CLASS_BOTH]])

    def test_zscore_detect_uses_the_encoding_and_nan_for_invalid(self):
        y, x = [1.0, 0.0], [0.0, 1.0, 2.0, 3.0, 4.0]
        baseline = xr.DataArray(
            np.stack([np.zeros((2, 5)), np.ones((2, 5)), np.zeros((2, 5)), np.ones((2, 5))]),
            dims=('band', 'y', 'x'), coords={'band': ['vv_mean', 'vv_std', 'vh_mean', 'vh_std'], 'y': y, 'x': x})
        # columns: neither, VV only, VH only, both, invalid (NaN VV)
        vv = np.array([[0, -5, 0, -5, np.nan]] * 2, dtype=float)
        vh = np.array([[0, 0, -5, -5, 0]] * 2, dtype=float)
        wet = xr.DataArray(np.stack([vv, vh]), dims=('band', 'y', 'x'),
                           coords={'band': ['vv_ds', 'vh_ds'], 'y': y, 'x': x})
        out = ZScoreDetector(vv_thd=-2.5, vh_thd=-2.5).detect(baseline, wet)
        np.testing.assert_array_equal(out.values[0, :4], [0, 2, 3, 1])
        assert np.isnan(out.values[0, 4])


class TestRankMerge:
    def test_strongest_evidence_wins_and_nodata_never_beats_valid(self):
        a = np.array([[1, 2, 0, np.nan, np.nan, 3]], dtype=float)
        b = np.array([[0, 3, 0, 2, np.nan, 2]], dtype=float)
        out = utils.merge_class_arrays([a, b])
        # both > VV; VV vs VH is a tie so the first input is kept; 0 vs 0;
        # a valid class beats NaN; all-NaN stays NaN; VH vs VV tie keeps first
        np.testing.assert_array_equal(out[0, :4], [1, 2, 0, 2])
        assert np.isnan(out[0, 4])
        assert out[0, 5] == 3
        assert out.dtype == np.float32

    def test_uint8_inputs_use_255_as_nodata(self):
        a = np.array([[255, 1]], dtype=np.uint8)
        b = np.array([[2, 255]], dtype=np.uint8)
        out = utils.merge_class_arrays([a, b])
        np.testing.assert_array_equal(out, [[2, 1]])
        assert out.dtype == np.uint8

    def test_stack_from_paths_reads_uint8_class_rasters_as_float_with_nan(self, tmp_path):
        y, x = np.array([60.0, 30.0]), np.array([0.0, 30.0])

        def write(name, arr):
            da = xr.DataArray(arr.astype(float), dims=('y', 'x'), coords={'y': y, 'x': x}).rio.write_crs('EPSG:32645')
            p = str(tmp_path / name)
            utils.export_xarray(da, p, dtype='uint8', nodata=CLASS_NODATA)
            return p

        p1 = write('flood_20240715_a.tif', np.array([[1, np.nan], [0, 2]]))
        p2 = write('flood_20240715_b.tif', np.array([[0, 3], [np.nan, np.nan]]))
        dates, stack = utils.flood_data_3dstack_from_paths(
            {'S1_X_20240715_a': p1, 'S1_X_20240715_b': p2}, date_index=-2)
        assert dates == ['20240715']
        np.testing.assert_array_equal(stack[0, 0], [1, 3])
        np.testing.assert_array_equal(stack[0, 1], [0, 2])
        assert stack.dtype == np.float32


class TestExportXarrayMetadata:
    def _da(self, values):
        y = np.arange(values.shape[0], 0, -1) * 30.0
        x = np.arange(values.shape[1]) * 30.0
        return xr.DataArray(values, dims=('y', 'x'), coords={'y': y, 'x': x}).rio.write_crs('EPSG:32645')

    def test_class_raster_is_uint8_with_255_nodata_crs_and_tags(self, tmp_path):
        da = self._da(np.array([[1.0, np.nan], [0.0, 3.0]]))
        path = str(tmp_path / 'cls.tif')
        utils.export_xarray(da, path, bandnames=[CLASS_DESC], dtype='uint8', nodata=CLASS_NODATA,
                            tags={'class_codes': 'x', 'rule': 'y'})
        with rasterio.open(path) as src:
            assert src.dtypes[0] == 'uint8'
            assert src.nodata == 255
            assert src.crs.to_epsg() == 32645
            assert src.descriptions[0] == CLASS_DESC
            assert src.tags()['class_codes'] == 'x' and src.tags()['rule'] == 'y'
            np.testing.assert_array_equal(src.read(1), [[1, 255], [0, 3]])

    def test_float_default_keeps_nan_nodata_and_writes_crs(self, tmp_path):
        da = self._da(np.array([[1.5, np.nan]]))
        path = str(tmp_path / 'f.tif')
        utils.export_xarray(da, path)
        with rasterio.open(path) as src:
            assert src.dtypes[0] == 'float32'
            assert np.isnan(src.nodata)
            assert src.crs.to_epsg() == 32645
            arr = src.read(1)
            assert arr[0, 0] == np.float32(1.5) and np.isnan(arr[0, 1])

    def test_no_crs_on_input_writes_none_without_error(self, tmp_path):
        da = xr.DataArray(np.zeros((2, 2)), dims=('y', 'x'), coords={'y': [60.0, 30.0], 'x': [0.0, 30.0]})
        path = str(tmp_path / 'nocrs.tif')
        utils.export_xarray(da, path)
        with rasterio.open(path) as src:
            assert src.crs is None

    def test_integer_dtype_without_nodata_raises(self, tmp_path):
        da = self._da(np.zeros((2, 2)))
        with pytest.raises(ValueError, match='nodata'):
            utils.export_xarray(da, str(tmp_path / 'bad.tif'), dtype='uint8')


class TestExportXarrayTransform:
    def test_pixel_centre_coordinates_give_edge_aligned_transform(self, tmp_path):
        # 4 x 3 pixels of 30 m whose coordinates are pixel CENTRES: the file's
        # origin must be half a pixel outside the first centre, and the pixel
        # must be exactly 30 m, not (span / n)
        y = 2999985.0 - np.arange(3) * 30.0
        x = 399975.0 + np.arange(4) * 30.0
        da = xr.DataArray(np.zeros((3, 4), dtype="float32"), dims=("y", "x"), coords={"y": y, "x": x}).rio.write_crs("EPSG:32645")
        path = str(tmp_path / "t.tif")
        utils.export_xarray(da, path)
        with rasterio.open(path) as src:
            assert (src.transform.c, src.transform.f) == (399960.0, 3000000.0)
            assert src.res == (30.0, 30.0)
            assert (src.width, src.height) == (4, 3)
