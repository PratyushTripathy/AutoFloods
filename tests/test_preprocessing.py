# tests/test_preprocessing.py

"""
Tests for autofloods.preprocessing's deterministic array/geometry math
(clip_xarray_using_id's reprojection+regridding, smoothen_slope's
kernel-smoothing math) and the read/reproject/stack pipeline functions
against synthetic in-memory data (no live STAC search, no real
Sentinel-1/DEM downloads, no network access).

read_sentinel1_stac is exercised with a fully mocked `source` object
(source.read_vv_vh is mocked, matching the sources tests' own
convention) since the function itself is pure glue around whatever the
source returns.

reproject_clip_stac / stack_images are exercised against synthetic
xarray DataArrays with a real CRS, reprojected/clipped for real via
rioxarray -- these functions don't touch the network themselves, only
their upstream callers (STAC search / actual Sentinel-1 reads) do.
"""

from unittest.mock import MagicMock

import geopandas as gpd
import numpy as np
import pytest
import rioxarray  # noqa: F401 -- registers the .rio accessor
import xarray as xr
import xrspatial
from shapely.geometry import box

from autofloods import preprocessing, utils


def _make_grid_file(tmp_path, zone='45R', bounds=(85.0, 25.0, 85.5, 25.5), filename='grid.gpkg'):
    """A small synthetic tile grid geopackage, matching the schema
    clip_xarray_using_id/reproject_clip_stac read (ID, zone, geometry)."""
    gdf = gpd.GeoDataFrame(
        {
            'ID': ['tile1'],
            'zone': [zone],
            'geometry': [box(*bounds)],
        },
        crs='EPSG:4326',
    )
    path = tmp_path / filename
    gdf.to_file(path)
    return str(path)


def _make_source_dataarray(bounds=(84.9, 24.9, 85.6, 25.6), size=40, fill=None):
    """A synthetic EPSG:4326 DataArray, comfortably covering `bounds`
    (bigger than the grid tile from _make_grid_file), for reprojection
    into the tile's UTM zone.

    Carries a real, incidental leading 'band' dim of size 1, matching
    what rioxarray.open_rasterio(masked=True) actually returns for a
    single-band GeoTIFF/VRT (the shape autofloods.utils.
    open_rasterio_with_retry() -- used by both OPERASource and
    MPCSource -- produces in production). An earlier version of this
    fixture used a (y, x)-only array, which every test built on it
    passed against despite a real 'Dimension band already exists' crash
    in compute_dry_baseline_stats() on real data (grid_ref's
    expand_dims(band=[0]) assumed no 'band' dim existed yet) -- 139
    tests green, real bug shipped. `fill`, if given, is still a plain
    (size, size) 2D array; the leading band dim is added here so every
    call site doesn't need updating.
    """
    x_min, y_min, x_max, y_max = bounds
    xs = np.linspace(x_min, x_max, size)
    ys = np.linspace(y_max, y_min, size)  # descending, north -> south
    if fill is None:
        data = np.ones((size, size), dtype='float64')
    else:
        data = fill
    da = xr.DataArray(
        data[np.newaxis, :, :], dims=('band', 'y', 'x'),
        coords={'band': [1], 'y': ys, 'x': xs},
    )
    da.rio.write_crs('EPSG:4326', inplace=True)
    return da


class TestClipXarrayUsingId:
    def test_reprojects_to_tile_utm_zone(self, tmp_path):
        grid_path = _make_grid_file(tmp_path)
        data = _make_source_dataarray()
        ref = data  # not used unless slope=True

        result = preprocessing.clip_xarray_using_id(
            data_xarray=data,
            grid_shapefile_path=grid_path,
            aoi_id='tile1',
            ref_xarray=ref,
            cell_size=30,
        )

        assert result.rio.crs.to_epsg() == 32645  # zone '45R' -> EPSG:32645

    def test_output_grid_matches_cell_size(self, tmp_path):
        grid_path = _make_grid_file(tmp_path)
        data = _make_source_dataarray()

        cell_size = 100
        result = preprocessing.clip_xarray_using_id(
            data_xarray=data,
            grid_shapefile_path=grid_path,
            aoi_id='tile1',
            ref_xarray=data,
            cell_size=cell_size,
        )

        xs = result['x'].values
        ys = result['y'].values
        # explicit forced grid: spacing == cell_size, y descending
        np.testing.assert_allclose(np.diff(xs), cell_size, rtol=1e-6)
        np.testing.assert_allclose(np.diff(ys), -cell_size, rtol=1e-6)

    def test_buffer_expands_bounds(self, tmp_path):
        grid_path = _make_grid_file(tmp_path)
        data = _make_source_dataarray()

        no_buffer = preprocessing.clip_xarray_using_id(
            data_xarray=data, grid_shapefile_path=grid_path,
            aoi_id='tile1', ref_xarray=data, cell_size=100,
        )
        with_buffer = preprocessing.clip_xarray_using_id(
            data_xarray=data, grid_shapefile_path=grid_path,
            aoi_id='tile1', ref_xarray=data, buffer=1000, cell_size=100,
        )

        # a buffered tile polygon covers strictly more area, so its
        # regridded output must span more pixels in each direction
        assert with_buffer.sizes['x'] > no_buffer.sizes['x']
        assert with_buffer.sizes['y'] > no_buffer.sizes['y']

    def test_resolves_southern_hemisphere_epsg_from_band_letter(self, tmp_path):
        """
        clip_xarray_using_id resolves the UTM EPSG prefix via
        utils.zone_to_epsg, which reads the MGRS latitude band letter
        to pick EPSG:326xx (Northern, bands N-X) vs EPSG:327xx
        (Southern, bands C-M) -- it no longer hardcodes 326 regardless
        of hemisphere (see CLAUDE.md's Future To-Dos, fixed 2026-09-03).

        Zone '45C' uses band 'C', the southernmost MGRS band, so this
        must resolve to EPSG:32745, not EPSG:32645.
        """
        grid_path = _make_grid_file(tmp_path, zone='45C')
        data = _make_source_dataarray()

        result = preprocessing.clip_xarray_using_id(
            data_xarray=data,
            grid_shapefile_path=grid_path,
            aoi_id='tile1',
            ref_xarray=data,
            cell_size=100,
        )

        assert result.rio.crs.to_epsg() == 32745

    def test_slope_true_uses_ref_xarray_bounds(self, tmp_path):
        grid_path = _make_grid_file(tmp_path)
        data = _make_source_dataarray()
        # a smaller reference extent than the tile itself
        ref = _make_source_dataarray(bounds=(85.05, 25.05, 85.45, 25.45), size=10)

        result = preprocessing.clip_xarray_using_id(
            data_xarray=data,
            grid_shapefile_path=grid_path,
            aoi_id='tile1',
            ref_xarray=ref,
            slope=True,
            cell_size=100,
        )
        assert result.rio.crs.to_epsg() == 32645
        assert result.sizes['x'] > 0 and result.sizes['y'] > 0


class TestComputeSlope:
    """
    compute_slope() replaces the former smoothen_slope() (removed
    2026-09-05): it computes raw, unsmoothed slope only -- no
    neighborhood-averaging kernel. The kernel was removed entirely
    (not just skipped) because sklearn.feature_extraction.image.
    extract_patches_2d materializes a full array copy per overlapping
    window position -- ~101 GB for a real ~100km tile at the default
    buffer=500/cell_size=30, an out-of-memory crash confirmed
    independent of the dry-season-baseline and DEM-read memory fixes
    from the same night. These tests confirm compute_slope() returns
    xrspatial.slope()'s raw output (with nodata-fill for DEM gaps)
    unchanged, via the same clip_xarray_using_id reprojection step
    smoothen_slope() used, without ever exercising the removed kernel
    (nothing here should be able to reintroduce it).
    """

    def test_returns_raw_slope_unchanged(self, tmp_path, monkeypatch):
        grid_path = _make_grid_file(tmp_path)
        dem = _make_source_dataarray()

        fake_slope_values = np.arange(25, dtype='float64').reshape(5, 5)
        fake_slope = xr.DataArray(
            fake_slope_values,
            dims=('y', 'x'),
            coords={'y': np.arange(5), 'x': np.arange(5)},
        )

        monkeypatch.setattr(preprocessing.xrspatial, 'slope', lambda _arr: fake_slope)

        result = preprocessing.compute_slope(
            dem_xarray=dem,
            grid_shapefile_path=grid_path,
            aoi_id='tile1',
            ref_xarray=dem,
            buffer=90,
            cell_size=30,
        )

        # unsmoothed: exactly xrspatial.slope()'s own output, not a
        # neighborhood average of it
        np.testing.assert_array_equal(result.values, fake_slope_values)
        assert result.dims == fake_slope.dims
        np.testing.assert_array_equal(result['x'].values, fake_slope['x'].values)
        np.testing.assert_array_equal(result['y'].values, fake_slope['y'].values)

    def test_nodata_fills_nan_slope_pixels(self, tmp_path, monkeypatch):
        grid_path = _make_grid_file(tmp_path)
        dem = _make_source_dataarray()

        values = np.ones((5, 5), dtype='float64')
        values[2, 2] = np.nan
        fake_slope = xr.DataArray(
            values, dims=('y', 'x'),
            coords={'y': np.arange(5), 'x': np.arange(5)},
        )

        monkeypatch.setattr(preprocessing.xrspatial, 'slope', lambda _arr: fake_slope)

        result = preprocessing.compute_slope(
            dem_xarray=dem, grid_shapefile_path=grid_path, aoi_id='tile1',
            ref_xarray=dem, buffer=90, cell_size=30, nodata=0,
        )

        # A NaN slope pixel (DEM gap) must not survive: map_floods()'s
        # rel_slope_thd comparison treats NaN as "masked out, not
        # flooded" (NaN < threshold is always False), so an unfilled
        # gap would silently behave differently from a filled one.
        assert not np.isnan(result.values).any()
        expected = np.where(np.isnan(values), 0, values)
        np.testing.assert_array_equal(result.values, expected)

    def test_real_xrspatial_slope_end_to_end(self, tmp_path):
        """
        Not-mocked sanity check: a synthetic DEM with a real, gentle
        constant east-west gradient run through the real xrspatial.slope
        (no smoothing kernel involved at all) should produce a small,
        finite slope field (no NaNs).
        """
        grid_path = _make_grid_file(tmp_path)
        x_min, y_min, x_max, y_max = (84.9, 24.9, 85.6, 25.6)
        size = 40
        xs = np.linspace(x_min, x_max, size)
        ys = np.linspace(y_max, y_min, size)
        xx, _ = np.meshgrid(xs, ys)
        dem_values = (xx - x_min) * 1000.0  # gentle linear ramp, meters-ish
        dem = xr.DataArray(dem_values, dims=('y', 'x'), coords={'y': ys, 'x': xs})
        dem.rio.write_crs('EPSG:4326', inplace=True)

        result = preprocessing.compute_slope(
            dem_xarray=dem,
            grid_shapefile_path=grid_path,
            aoi_id='tile1',
            ref_xarray=dem,
            buffer=90,
            cell_size=30,
        )

        assert np.isfinite(result.values).all()
        assert (result.values >= 0).all()  # xrspatial.slope is in degrees, non-negative

    def test_does_not_import_sklearn_patch_extraction(self):
        """
        Regression guard for the actual fix: the removed kernel used
        sklearn.feature_extraction.image.extract_patches_2d. Confirms
        that dependency is no longer imported by this module at all --
        the memory bomb can't be silently reintroduced via a stray
        import surviving the removal.
        """
        assert not hasattr(preprocessing, 'image')
        assert not hasattr(preprocessing, 'deepcopy')


class TestReadSentinel1Stac:
    def test_converts_linear_to_decibel_and_preserves_item_id(self):
        """OPERA RTC-S1 and Planetary Computer RTC deliver gamma0 in LINEAR
        power; read_sentinel1_stac converts it to dB (utils.linear_to_decibel)
        so the Z-score baseline and anomaly are computed on the same scale as
        the reference implementations. Values <= 0 cannot be log-scaled and
        are masked to NaN first, never -inf or a sentinel."""
        vv_linear = xr.DataArray(np.array([[0.0, 10.0], [20.0, 0.0]]))
        vh_linear = xr.DataArray(np.array([[10.0, 0.0], [0.0, 10.0]]))

        source = MagicMock()
        source.read_vv_vh.return_value = (vv_linear, vh_linear)

        stac_item = MagicMock()
        stac_item.id = 'scene123'

        item_id, out = preprocessing.read_sentinel1_stac(stac_item, source, overview_level=2)

        assert item_id == 'scene123'
        source.read_vv_vh.assert_called_once_with(stac_item, overview_level=2, bbox=None)

        # positive inputs: the real conversion function, applied to the
        # positive entries only (10 -> 10 dB, 20 -> ~13.01 dB)
        positive = vv_linear.values > 0
        np.testing.assert_allclose(
            out['vv_ds'].values[positive],
            utils.linear_to_decibel(vv_linear.values[positive]))
        positive_vh = vh_linear.values > 0
        np.testing.assert_allclose(
            out['vh_ds'].values[positive_vh],
            utils.linear_to_decibel(vh_linear.values[positive_vh]))

        # non-positive inputs (the zeros in both fixtures) come back as NaN,
        # not -inf and not a numeric sentinel
        assert np.all(np.isnan(out['vv_ds'].values[~positive]))
        assert np.all(np.isnan(out['vh_ds'].values[~positive_vh]))
        assert not np.any(np.isinf(out['vv_ds'].values))
        assert not np.any(np.isinf(out['vh_ds'].values))

    def test_passes_bbox_through_to_source(self):
        source = MagicMock()
        source.read_vv_vh.return_value = (
            xr.DataArray(np.array([[0.0]])), xr.DataArray(np.array([[0.0]])),
        )
        stac_item = MagicMock()
        stac_item.id = 'scene123'
        bbox = (84.9, 24.9, 85.6, 25.6)

        preprocessing.read_sentinel1_stac(stac_item, source, overview_level=2, bbox=bbox)

        source.read_vv_vh.assert_called_once_with(stac_item, overview_level=2, bbox=bbox)


class TestReprojectClipStac:
    def test_reprojects_and_clips_each_scene(self, tmp_path):
        grid_path = _make_grid_file(tmp_path)
        vv = _make_source_dataarray()
        vh = _make_source_dataarray()

        reprojected_dict = {'scene1': {'vv_ds': vv, 'vh_ds': vh}}
        aoi_scene_dict = {'tile1': ['scene1']}

        out = preprocessing.reproject_clip_stac(
            reprojected_dict, aoi_scene_dict, grid_path, 'tile1', max_workers=1,
        )

        assert set(out.keys()) == {'scene1'}
        assert out['scene1']['vv_ds'].rio.crs.to_epsg() == 32645
        assert out['scene1']['vh_ds'].rio.crs.to_epsg() == 32645
        # clipped output should be smaller than the (larger) source extent
        assert out['scene1']['vv_ds'].sizes['x'] < vv.sizes['x']

    def test_multiple_scenes_all_processed(self, tmp_path):
        grid_path = _make_grid_file(tmp_path)
        reprojected_dict = {
            'scene1': {'vv_ds': _make_source_dataarray(), 'vh_ds': _make_source_dataarray()},
            'scene2': {'vv_ds': _make_source_dataarray(), 'vh_ds': _make_source_dataarray()},
        }
        aoi_scene_dict = {'tile1': ['scene1', 'scene2']}

        out = preprocessing.reproject_clip_stac(
            reprojected_dict, aoi_scene_dict, grid_path, 'tile1', max_workers=2,
        )
        assert set(out.keys()) == {'scene1', 'scene2'}


class TestStackImages:
    def test_stacks_scenes_along_band_dimension(self, tmp_path):
        grid_path = _make_grid_file(tmp_path)
        clipped_dict = {
            'scene1': {'vv_ds': _make_source_dataarray(fill=np.full((40, 40), 1.0)),
                       'vh_ds': _make_source_dataarray(fill=np.full((40, 40), 2.0))},
            'scene2': {'vv_ds': _make_source_dataarray(fill=np.full((40, 40), 3.0)),
                       'vh_ds': _make_source_dataarray(fill=np.full((40, 40), 4.0))},
        }

        result = preprocessing.stack_images(
            clipped_dict, grid_path, 'tile1', max_workers=1, cell_size=100,
        )

        assert 'vv_stack' in result and 'vh_stack' in result
        assert result['vv_stack'].sizes['band'] == 2
        assert result['vh_stack'].sizes['band'] == 2
        # constant-fill inputs -> constant-value scenes after regridding
        np.testing.assert_allclose(result['vv_stack'].isel(band=0).values, 1.0, rtol=1e-6)
        np.testing.assert_allclose(result['vh_stack'].isel(band=1).values, 4.0, rtol=1e-6)


class TestComputeDryBaselineStats:
    """
    compute_dry_baseline_stats() replaces stack_images()-then-.mean()/
    .std() for generate_mean_std_by_aoi()'s actual baseline fit, folding
    each scene into a running Welford accumulator instead of holding
    every scene in memory as one concatenated stack (see its docstring
    for why). These tests confirm the two are numerically equivalent
    before relying on the incremental path in production.
    """

    def test_sentinel_threshold_is_17_db_and_masks_values_between_17_and_50(self, tmp_path):
        """Pins the nodata sentinel on the dB scale. Since e87eff5 scenes are
        in decibels and anything >= 17 dB is treated as nodata (real RTC
        gamma0 over Bihar tops out near 30 dB VV at the parts-per-million
        level, so this masks only stray sentinels / point targets). The
        pre-dB rule was >= 50 (linear); a value of 25 is masked under the
        current rule and would have been kept under the old one, so this
        test fails if the threshold ever reverts."""
        assert preprocessing.NODATA_SENTINEL_THRESHOLD == 17

        grid_path = _make_grid_file(tmp_path)
        clipped_dict = {}
        for i in range(3):
            vv_fill = np.full((40, 40), 1.0)
            vh_fill = np.full((40, 40), 2.0)
            if i == 1:
                vv_fill[0:3, 0:3] = 25.0  # between the old (50) and new (17) thresholds
            clipped_dict[f'scene{i}'] = {
                'vv_ds': _make_source_dataarray(fill=vv_fill),
                'vh_ds': _make_source_dataarray(fill=vh_fill),
            }

        stats = preprocessing.compute_dry_baseline_stats(
            clipped_dict, grid_path, 'tile1', max_workers=1, cell_size=100,
        )

        # the 25.0 patch is masked, so the mean there is the mean of the
        # other two scenes (1.0), not (1 + 25 + 1) / 3 = 9.0, and the std
        # stays 0 rather than picking up the masked value's spread
        np.testing.assert_allclose(stats['vv']['mean'].values, 1.0, rtol=1e-6)
        np.testing.assert_allclose(stats['vv']['std'].values, 0.0, atol=1e-6)
        # VH carried no sentinel: unchanged either way
        np.testing.assert_allclose(stats['vh']['mean'].values, 2.0, rtol=1e-6)

    def test_matches_stack_then_reduce(self, tmp_path):
        grid_path = _make_grid_file(tmp_path)
        rng = np.random.default_rng(0)
        n_scenes = 5
        clipped_dict = {}
        for i in range(n_scenes):
            vv_fill = rng.normal(1.0, 0.1, size=(40, 40))
            vh_fill = rng.normal(2.0, 0.2, size=(40, 40))
            # A couple of scenes carry stray large sentinel values (an
            # upstream nodata artifact), same as compute_dry_baseline_stats()
            # is documented to mask to NaN before folding -- exercises the
            # NaN-aware (skipna=True-equivalent) accumulation path, not
            # just the plain-mean/std case.
            if i in (1, 3):
                vv_fill[0:3, 0:3] = 99.0
            clipped_dict[f'scene{i}'] = {
                'vv_ds': _make_source_dataarray(fill=vv_fill),
                'vh_ds': _make_source_dataarray(fill=vh_fill),
            }

        stacked = preprocessing.stack_images(
            clipped_dict, grid_path, 'tile1', max_workers=1, cell_size=100,
        )
        thr = preprocessing.NODATA_SENTINEL_THRESHOLD
        vv_stack = stacked['vv_stack'].where(stacked['vv_stack'] < thr, np.nan)
        vh_stack = stacked['vh_stack'].where(stacked['vh_stack'] < thr, np.nan)
        expected_vv_mean = vv_stack.mean(axis=0)
        expected_vv_std = vv_stack.std(axis=0)
        expected_vh_mean = vh_stack.mean(axis=0)
        expected_vh_std = vh_stack.std(axis=0)

        result = preprocessing.compute_dry_baseline_stats(
            clipped_dict, grid_path, 'tile1', max_workers=1, cell_size=100,
        )

        # Explicit shape checks, not just assert_allclose: a (1, y, x)
        # vs. (y, x) mismatch broadcasts silently in assert_allclose and
        # would have hidden the real "Dimension band already exists"
        # regression (grid_ref's expand_dims assumed the incidental
        # 'band' dim clip_xarray_using_id() passes through was already
        # squeezed off mean/std) -- confirm the dims explicitly so a
        # shape regression here fails loudly, not silently.
        assert result['vv']['mean'].dims == ('y', 'x')
        assert result['vv']['std'].dims == ('y', 'x')
        assert result['vh']['mean'].dims == ('y', 'x')
        assert result['vh']['std'].dims == ('y', 'x')

        np.testing.assert_allclose(result['vv']['mean'].values, expected_vv_mean.values, rtol=1e-8, atol=1e-10)
        np.testing.assert_allclose(result['vv']['std'].values, expected_vv_std.values, rtol=1e-8, atol=1e-10)
        np.testing.assert_allclose(result['vh']['mean'].values, expected_vh_mean.values, rtol=1e-8, atol=1e-10)
        np.testing.assert_allclose(result['vh']['std'].values, expected_vh_std.values, rtol=1e-8, atol=1e-10)

    def test_grid_ref_has_leading_band_dim_and_crs(self, tmp_path):
        grid_path = _make_grid_file(tmp_path)
        clipped_dict = {
            'scene1': {'vv_ds': _make_source_dataarray(fill=np.full((40, 40), 1.0)),
                       'vh_ds': _make_source_dataarray(fill=np.full((40, 40), 2.0))},
        }

        result = preprocessing.compute_dry_baseline_stats(
            clipped_dict, grid_path, 'tile1', max_workers=1, cell_size=100,
        )

        assert result['grid_ref'].sizes['band'] == 1
        assert result['grid_ref'].rio.crs is not None
        assert 'y' in result['grid_ref'].coords and 'x' in result['grid_ref'].coords

    def test_pixel_nan_in_every_scene_stays_nan(self, tmp_path):
        grid_path = _make_grid_file(tmp_path)
        vv_fill = np.full((40, 40), 99.0)  # sentinel in every scene, every pixel
        vh_fill = np.full((40, 40), 2.0)
        clipped_dict = {
            'scene1': {'vv_ds': _make_source_dataarray(fill=vv_fill), 'vh_ds': _make_source_dataarray(fill=vh_fill)},
            'scene2': {'vv_ds': _make_source_dataarray(fill=vv_fill), 'vh_ds': _make_source_dataarray(fill=vh_fill)},
        }

        result = preprocessing.compute_dry_baseline_stats(
            clipped_dict, grid_path, 'tile1', max_workers=1, cell_size=100,
            min_n=1,  # a 2-scene fixture: this test is about NaN propagation, not the min_n floor
        )

        assert np.isnan(result['vv']['mean'].values).all()
        assert np.isnan(result['vv']['std'].values).all()
        # VH had no sentinel values -- confirms the NaN masking is per-band
        np.testing.assert_allclose(result['vh']['mean'].values, 2.0, rtol=1e-6)
