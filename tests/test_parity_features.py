# tests/test_parity_features.py

"""
The final IGP-parity features: grid modes (fishnet with overlap, deprecated
mgrs_approx, s2_mgrs through a stubbed STAC), string AOI ids and optional
zone, day-resolution windows, selectable flood definition in monthly
summaries and the tile-year summary, flood duration in days, standalone
post-processing and the per-date hook, and the Campaign driver (local
executor) end to end on synthetic data. No network, no Slurm.
"""
import csv
import datetime as dt
import json
import os
import types

import geopandas as gpd
import numpy as np
import pytest
import rasterio
import xarray as xr
from rasterio.transform import from_origin
from shapely.geometry import box

import autofloods
from autofloods import grid as gridmod, utils
from autofloods.detectors import CLASS_BOTH, CLASS_NODATA
from autofloods.postprocessing import aggregate_monthly, duration, standalone
from autofloods.sources.composite import TargetGrid, composite_to_dataarray


# ----------------------------------------------------------------------------- grid
class TestGrid:
    def test_fishnet_bounds_overlap_and_schema(self):
        g = gridmod.generate_grid((85.0, 25.0, 85.6, 25.5), mode='fishnet', tile_size_km=50, overlap_km=1, dry_months='04,05')
        assert set(['ID', 'tile_id', 'zone', 'epsg', 'left', 'top', 'right', 'bottom', 'res', 'dry_month']) <= set(g.columns)
        assert (g['dry_month'] == '04,05').all() and g['ID'].tolist() == list(range(1, len(g) + 1))
        r = g.iloc[0]
        assert r.epsg == 32645 and r.zone == '45R'
        # core 50 km + 1 km overlap each side = 52 km, snapped to 30 m
        assert pytest.approx(r.right - r.left, abs=30) == 52_000 and pytest.approx(r.top - r.bottom, abs=30) == 52_000
        assert (r.left % 30 == 0) and (r.top % 30 == 0)
        assert r.tile_id.startswith('fishnet_45R_')

    def test_fishnet_default_size_is_100km(self):
        g = gridmod.generate_grid((85.0, 25.0, 85.3, 25.2), mode='fishnet', overlap_km=0)
        r = g.iloc[0]
        assert pytest.approx(r.right - r.left, abs=30) == 100_000

    def test_old_mgrs_mode_warns_and_maps_to_mgrs_approx(self):
        with pytest.warns(DeprecationWarning, match='mgrs_approx'):
            g = gridmod.generate_grid((85.0, 25.0, 85.3, 25.2), mode='mgrs')
        assert 'mgrs_tile' in g.columns and g.iloc[0].tile_id == g.iloc[0].mgrs_tile
        assert pytest.approx(g.iloc[0].right - g.iloc[0].left) == 100_000

    def test_tile_size_rejected_for_mgrs_modes(self):
        with pytest.raises(ValueError, match='tile_size_km'):
            gridmod.generate_grid((85.0, 25.0, 85.3, 25.2), mode='mgrs_approx', tile_size_km=50)

    def test_s2_mgrs_uses_stac_footprints_and_id_from_label(self, monkeypatch):
        tiles = [dict(tile_id='45RVK', epsg=32645, left=399960.0, top=3000000.0, right=509760.0, bottom=2890200.0, res=10.0),
                 dict(tile_id='99ZZZ', epsg=32645, left=0.0, top=0.0, right=1.0, bottom=-1.0, res=10.0)]   # far away, dropped
        monkeypatch.setattr(gridmod, 's2_mgrs_tiles', lambda bbox, stac_url=None: tiles)
        g = gridmod.generate_grid((86.0, 26.1, 86.5, 26.5), mode='s2_mgrs', id_from_label=True)
        assert g['ID'].tolist() == ['45RVK'] and g.iloc[0].zone == '45R'
        assert (g.iloc[0].right - g.iloc[0].left) / 30 == 3660
        assert g.crs.to_epsg() == 4326

    def test_bbox_tuple_file_and_gdf_inputs(self, tmp_path):
        gdf = gpd.GeoDataFrame(geometry=[box(85.0, 25.0, 85.3, 25.2)], crs='EPSG:4326')
        p = str(tmp_path / 'aoi.gpkg'); gdf.to_file(p)
        a = gridmod.generate_grid((85.0, 25.0, 85.3, 25.2), mode='fishnet', overlap_km=0)
        b = gridmod.generate_grid(p, mode='fishnet', overlap_km=0)
        c = gridmod.generate_grid(gdf, mode='fishnet', overlap_km=0)
        assert len(a) == len(b) == len(c)


# ---------------------------------------------------------- string ids / optional zone
class TestStringIdsAndOptionalZone:
    def test_aoi_id_key(self):
        assert utils.aoi_id_key('318') == 318 and utils.aoi_id_key(318) == 318 and utils.aoi_id_key('45RVK') == '45RVK'

    def test_tile_epsg_prefers_epsg_column_then_zone(self):
        import pandas as pd
        assert utils.tile_epsg(pd.Series({'epsg': 32645, 'zone': '44R'})) == 'EPSG:32645'
        assert utils.tile_epsg(pd.Series({'zone': '44R'})) == 'EPSG:32644'
        assert utils.tile_epsg(pd.Series({'epsg': float('nan'), 'zone': '44R'})) == 'EPSG:32644'

    def test_tile_target_grid_with_string_id_and_no_zone(self, tmp_path):
        from autofloods.preprocessing import tile_target_grid
        gdf = gpd.GeoDataFrame({'ID': ['45RVK'], 'epsg': [32645], 'left': [399960.0], 'top': [3000000.0],
                                'right': [509760.0], 'bottom': [2890200.0], 'dry_month': ['04,05']},
                               geometry=[box(86.0, 26.1, 87.1, 27.1)], crs='EPSG:4326')
        p = str(tmp_path / 'g.gpkg'); gdf.to_file(p)
        g = tile_target_grid(p, '45RVK', 30)
        assert (g.crs, g.width, g.height) == ('EPSG:32645', 3660, 3660)

    def test_seggregate_sentinel_search_keeps_string_ids(self):
        import types
        from shapely.geometry import mapping
        aoi = {'type': 'Polygon', 'coordinates': [[[86.0, 26.0], [87.0, 26.0], [87.0, 27.0], [86.0, 27.0], [86.0, 26.0]]],
               'properties': {'ID': '45RVK', 'zone': '45R'}}
        item = types.SimpleNamespace(id='S1_X', geometry=mapping(box(86.2, 26.2, 86.8, 26.8)), bbox=[86.2, 26.2, 86.8, 26.8])
        aoi_scene, scene_aoi = utils.seggregate_sentinel_search([aoi], (None, [item]))
        assert aoi_scene == {'45RVK': ['S1_X']} and scene_aoi == {'S1_X': ['45RVK']}
        assert utils.seggregate_sentinel_search([aoi], (None, []))[0] == {'45RVK': []}

    def test_gpd_to_json_without_zone_column(self, tmp_path):
        gdf = gpd.GeoDataFrame({'ID': ['45RVK'], 'epsg': [32645]}, geometry=[box(86.0, 26.1, 87.1, 27.1)], crs='EPSG:4326')
        p = str(tmp_path / 'g.gpkg'); gdf.to_file(p)
        out = utils.gpd_to_json(['45RVK'], p)
        assert out[0]['properties']['ID'] == '45RVK' and out[0]['properties']['zone'] == '45R'


class TestSlopeReference:
    def test_reference_is_baseline_when_cached_else_target_grid(self, tmp_path):
        gdf = gpd.GeoDataFrame({'ID': ['T1'], 'epsg': [32645], 'left': [400000.0], 'top': [2800000.0], 'right': [400300.0],
                                'bottom': [2799700.0], 'dry_month': ['04,05']}, geometry=[box(85.0, 25.0, 85.01, 25.01)], crs='EPSG:4326')
        p = str(tmp_path / 'g.gpkg'); gdf.to_file(p)
        fm = autofloods.flood_mapper(grid_shapefile=p, grid_id_list=['T1'], dry_years=[2020, 2020],
                                     wet_duration=['2020/07', '2020/10'], output_dir=str(tmp_path / 'o'))
        ref = fm._slope_reference('T1')
        assert ref.shape == (1, 10, 10) and ref.rio.crs.to_epsg() == 32645
        assert float(ref.x[0]) == 400015.0 and float(ref.y[0]) == 2799985.0
        fm.mean_std_by_aoi = {'T1': 'sentinel'}
        assert fm._slope_reference('T1') == 'sentinel'


class TestLegacySlopeFile:
    def test_crs_less_slope_file_is_read_on_the_tile_crs(self, tmp_path):
        """resources/slope/*.nc from older releases carry no CRS (utils.export_xarray wrote none);
        the streaming loader assumes the tile grid CRS instead of raising CRSError."""
        from autofloods import streaming
        grid = TargetGrid('EPSG:32645', 400000.0, 2800000.0, 30.0, 10, 10)
        arr = np.arange(100, dtype='float32').reshape(10, 10)
        p = str(tmp_path / 'legacy_slope.tif')
        with rasterio.open(p, 'w', driver='GTiff', height=10, width=10, count=1, dtype='float32',
                           transform=from_origin(400000.0, 2800000.0, 30.0, 30.0)) as d:   # no crs=
            d.write(arr, 1)
        with rasterio.open(p) as s:
            assert s.crs is None
        out = streaming.load_slope_on_grid(p, grid)
        assert out.shape == (10, 10) and np.allclose(out, arr)


# ----------------------------------------------------------------- date windows
class TestDayResolutionWindows:
    def test_month_and_day_forms(self):
        assert utils.string_to_date_range('2020/07', '2020/10') == (dt.date(2020, 7, 1), dt.date(2020, 10, 31))
        assert utils.string_to_date_range('2020/07/15', '2020/10/31') == (dt.date(2020, 7, 15), dt.date(2020, 10, 31))
        assert utils.string_to_date_range('2020-02', '2020-02') == (dt.date(2020, 2, 1), dt.date(2020, 2, 29))
        assert utils.string_to_date_range('2020/12', '2020/12') == (dt.date(2020, 12, 1), dt.date(2020, 12, 31))

    def test_flood_mapper_wet_window_at_day_resolution(self, tmp_path):
        gdf = gpd.GeoDataFrame({'ID': [1], 'zone': ['45R'], 'dry_month': ['04/01-05/31']},
                               geometry=[box(85.0, 25.0, 85.01, 25.01)], crs='EPSG:4326')
        p = str(tmp_path / 'g.gpkg'); gdf.to_file(p)
        fm = autofloods.flood_mapper(grid_shapefile=p, grid_id_list=[1], dry_years=[2020, 2020],
                                     wet_duration=['2020/07/15', '2020/10/31'], output_dir=str(tmp_path / 'o'))
        assert fm.wet_dates[0] == (dt.date(2020, 7, 15), dt.date(2020, 10, 31))
        fm.get_dry_dates(); fm.generate_dry_date_ranges()
        assert fm.dry_dates == [(dt.date(2020, 4, 1), dt.date(2020, 5, 31))]


# ---------------------------------------------------------------- summaries
def _write_class(path, arr, left=0.0, top=90.0):
    with rasterio.open(path, 'w', driver='GTiff', height=arr.shape[0], width=arr.shape[1], count=1, dtype='uint8',
                       crs='EPSG:32645', transform=from_origin(left, top, 30.0, 30.0), nodata=255) as d:
        d.write(arr.astype('uint8'), 1)
    return path


class TestSelectableFloodDefinition:
    def _stack(self, tmp_path):
        # 3 dates, 1 x 3 pixels: px0 both/both/vv-only, px1 vh-only x3, px2 nodata x3
        bands = [np.array([[1, 3, 255]]), np.array([[1, 3, 255]]), np.array([[2, 3, 255]])]
        p = str(tmp_path / 'stack.tif')
        with rasterio.open(p, 'w', driver='GTiff', height=1, width=3, count=3, dtype='float32', crs='EPSG:32645',
                           transform=from_origin(0, 30, 30, 30), nodata=np.nan) as d:
            for i, (nm, b) in enumerate(zip(['20240715_a', '20240720_b', '20240801_c'], bands), 1):
                d.write(np.where(b == 255, np.nan, b).astype('float32'), i); d.set_band_description(i, nm)
        return p

    def test_monthly_counts_follow_the_definition(self, tmp_path):
        p = self._stack(tmp_path)
        out1 = aggregate_monthly(p, outfile=str(tmp_path / 'm1.tif'))                      # default: class 1
        out2 = aggregate_monthly(p, outfile=str(tmp_path / 'm2.tif'), flood_classes=(1, 2, 3))
        with rasterio.open(str(tmp_path / 'm1.tif')) as s: a = s.read()
        with rasterio.open(str(tmp_path / 'm2.tif')) as s: b = s.read()
        assert a[0, 0, 0] == 2 and a[0, 0, 1] == 0 and a[0, 0, 2] == 255 and a[1, 0, 0] == 0
        assert b[0, 0, 0] == 2 and b[0, 0, 1] == 2 and b[1, 0, 0] == 1 and b[1, 0, 1] == 1

    def test_tile_year_summary_bands(self, tmp_path):
        paths = [_write_class(str(tmp_path / f'd{i}.tif'), a) for i, a in enumerate([np.array([[1, 3, 255]]), np.array([[2, 3, 255]])])]
        out = standalone.tile_year_summary(paths, str(tmp_path / 'summary.tif'), flood_classes=(1,))
        with rasterio.open(out) as s:
            v = s.read(); names = s.descriptions
        assert names == ('n_valid_dates', 'n_flood_dates', 'share_flooded', 'n_vv_only_dates', 'n_vh_only_dates')
        assert v[0, 0, 0] == 2 and v[1, 0, 0] == 1 and v[2, 0, 0] == 0.5 and v[3, 0, 0] == 1 and v[4, 0, 1] == 2
        assert np.isnan(v[0, 0, 2])


# ----------------------------------------------------------------- duration
class TestFloodDuration:
    def _dates(self, tmp_path, seq):
        """seq: list of (date, code) for one pixel; a second pixel is always dry; a third always nodata."""
        paths = {}
        for d, code in seq:
            paths[d] = _write_class(str(tmp_path / f'f_{d:%Y%m%d}.tif'), np.array([[code, 0, 255]]))
        return paths

    def test_single_flooded_date_gets_midpoint_interval(self, tmp_path):
        start, end = dt.date(2020, 7, 15), dt.date(2020, 10, 31)
        seq = [(dt.date(2020, 7, 20), 0), (dt.date(2020, 7, 30), 1), (dt.date(2020, 8, 9), 0)]
        r = duration.compute_duration(self._dates(tmp_path, seq), start, end)
        # flooded at day 15.5, neighbours at 5.5 and 25.5: interval = 10 days
        assert r['flood_days'][0, 0] == pytest.approx(10.0) and r['n_episodes'][0, 0] == 1
        assert r['first_flood_doy'][0, 0] == dt.date(2020, 7, 30).timetuple().tm_yday
        assert r['flood_days'][0, 1] == 0 and r['n_valid_dates'][0, 1] == 3
        assert not r['have'][0, 2] and r['n_valid_dates'][0, 2] == 0

    def test_gap_tol_merges_one_dry_date_and_min_length_drops_blips(self, tmp_path):
        start, end = dt.date(2020, 7, 15), dt.date(2020, 10, 31)
        days = [dt.date(2020, 7, 15) + dt.timedelta(days=10 * i) for i in range(5)]
        seq = list(zip(days, [1, 0, 1, 0, 0]))            # F D F D D
        paths = self._dates(tmp_path, seq)
        merged = duration.compute_duration(paths, start, end, gap_tol=1)
        split = duration.compute_duration(paths, start, end, gap_tol=0)
        assert merged['n_episodes'][0, 0] == 1 and split['n_episodes'][0, 0] == 2
        assert merged['flood_days'][0, 0] > split['flood_days'][0, 0]
        dropped = duration.compute_duration(paths, start, end, gap_tol=0, min_episode_length=2)
        assert dropped['n_episodes'][0, 0] == 0 and dropped['flood_days'][0, 0] == 0

    def test_last_flooded_date_runs_to_window_end_and_file_roundtrip(self, tmp_path):
        start, end = dt.date(2020, 7, 15), dt.date(2020, 10, 31)
        seq = [(dt.date(2020, 10, 21), 0), (dt.date(2020, 10, 31), 1)]
        paths = self._dates(tmp_path, seq)
        out = duration.flood_duration(paths, start, end, str(tmp_path / 'dur.tif'), day_scale=2)
        with rasterio.open(out) as s:
            v = s.read(); assert s.nodata == 65535 and s.descriptions[0] == 'flood_days' and s.tags()['day_scale'] == '2'
        # flooded at day 108.5 (Oct 31 noon), previous at 98.5: left half 5, then to Nov 1 00:00 (day 109): 0.5 -> 5.5 days -> 11 half-days
        assert v[0, 0, 0] == 11 and v[1, 0, 0] == 1 and v[0, 0, 2] == 65535


# ---------------------------------------------------- standalone post-processing + hook
class TestStandalonePostprocessing:
    def _cls(self, tmp_path):
        a = np.zeros((9, 9), dtype='uint8'); a[:, 5:] = 1; a[2, 1] = 1; a[0, 0] = 255
        return _write_class(str(tmp_path / 'cls.tif'), a)

    def test_smooth_writes_new_uint8_cog_and_removes_speckle(self, tmp_path):
        p = self._cls(tmp_path)
        out = standalone.smooth_class_raster(p, kernel_size=3)
        assert out.endswith('_smooth3.tif') and os.path.exists(p)
        with rasterio.open(out) as s:
            v = s.read(1); assert s.dtypes[0] == 'uint8' and s.nodata == 255 and 'smoothed' in s.tags()
        assert v[2, 1] == 0 and v[4, 7] == 1

    def test_polygonize_and_render(self, tmp_path):
        p = self._cls(tmp_path)
        gp = standalone.polygonize_class_raster(p)
        assert gp.endswith('.gpkg') and len(gpd.read_file(gp)) >= 1 and gpd.read_file(gp).crs.to_epsg() == 4326
        png = standalone.render_class_raster(p)
        assert png.endswith('.png') and os.path.getsize(png) > 0
        assert standalone.polygonize_class_raster(_write_class(str(tmp_path / 'empty.tif'), np.zeros((4, 4), 'uint8'))) is None

    def test_hook_runs_selected_steps(self, tmp_path):
        p = self._cls(tmp_path)
        standalone.hook(smooth=True, polygonize=True)(p, '20240715', {})
        assert os.path.exists(p.replace('.tif', '_smooth3.tif')) and os.path.exists(p.replace('.tif', '.gpkg'))
        assert not os.path.exists(p.replace('.tif', '.png'))


# --------------------------------------------------------------- campaign (local)
H = W = 10


class _StubSource:
    def __init__(self, scenes): self.scenes = scenes
    def read_vv_vh(self, item, overview_level=None, bbox=None, target_grid=None, overlap='average'):
        vv, vh = self.scenes[item.id]
        return composite_to_dataarray(vv.astype('float32'), target_grid), composite_to_dataarray(vh.astype('float32'), target_grid)


def _synthetic_campaign(tmp_path, monkeypatch):
    """Grid of one 10x10 tile; stub the network pieces so run_tile_year runs for real."""
    gdf = gpd.GeoDataFrame({'ID': ['T1'], 'epsg': [32645], 'left': [400000.0], 'top': [2800000.0], 'right': [400000.0 + W * 30.0],
                            'bottom': [2800000.0 - H * 30.0], 'dry_month': ['04,05']},
                           geometry=[box(85.0, 25.0, 85.01, 25.01)], crs='EPSG:4326')
    grid_path = str(tmp_path / 'grid.gpkg'); gdf.to_file(grid_path)
    rng = np.random.default_rng(1)
    scenes = {}
    for i in range(3):
        d = -12 + rng.normal(0, 0.3, (H, W)); scenes[f'OPERA_PASS_2020040{i + 1}'] = (10 ** (d / 10), 10 ** ((d - 6) / 10))
    for i, day in enumerate(['0716', '0728', '0809']):
        wet = np.full((H, W), -12.0); wet_vh = np.full((H, W), -18.0)
        if i < 2: wet[3, 3] -= 10; wet_vh[3, 3] -= 10
        scenes[f'OPERA_PASS_2020{day}'] = (10 ** (wet / 10), 10 ** (wet_vh / 10))
    dry_ids = [k for k in scenes if '202004' in k]; wet_ids = [k for k in scenes if '202007' in k or '202008' in k]

    def fake_search(self, bbox, start_date, end_date):
        ids = dry_ids if start_date.month < 6 else wet_ids
        return [types.SimpleNamespace(id=i, bursts=[object()], geometry=bbox) for i in ids]
    from autofloods.sources import opera
    monkeypatch.setattr(opera.OPERASource, 'authenticate', lambda self: None)
    monkeypatch.setattr(opera.OPERASource, 'search_sentinel1', fake_search)
    def fake_read(self, item, overview_level=None, bbox=None, target_grid=None, overlap='average'):
        return _StubSource(scenes).read_vv_vh(item, overview_level=overview_level, bbox=bbox, target_grid=target_grid, overlap=overlap)
    monkeypatch.setattr(opera.OPERASource, 'read_vv_vh', fake_read)
    monkeypatch.setattr(utils, 'seggregate_sentinel_search',
                        lambda aoi_list, search_items: ({'T1': [i.id for i in search_items[1]]}, {i.id: ['T1'] for i in search_items[1]}))
    # slope: a flat raster where prepare_slope would write it; and skip prepare_slope itself
    def fake_prepare_slope(self, **kw):
        g = TargetGrid('EPSG:32645', 400000.0, 2800000.0, 30.0, W, H)
        y = g.top - (np.arange(H) + 0.5) * 30.0; x = g.left + (np.arange(W) + 0.5) * 30.0
        sl = xr.DataArray(np.zeros((1, H, W), 'float32'), dims=('band', 'y', 'x'), coords={'band': [1], 'y': y, 'x': x}).rio.write_crs(g.crs)
        os.makedirs(self.slope_dir, exist_ok=True)
        utils.export_xarray(sl, os.path.join(self.slope_dir, autofloods.SLOPE_OUTFILE).replace('_id.nc', '_T1.nc'))
    monkeypatch.setattr(autofloods.flood_mapper, 'prepare_slope', fake_prepare_slope)
    cfg = {'source': {'type': 'opera'}, 'dates': {'wet_window': '07/15-10/31'}, 'postprocess': {'duration': True, 'flood_def': '1', 'render': True}}
    cfg_path = str(tmp_path / 'cfg.yaml')
    import yaml; yaml.safe_dump(cfg, open(cfg_path, 'w'))
    return grid_path, cfg_path


class TestCampaign:
    def test_run_tile_year_end_to_end_with_duration_summary_and_hook(self, tmp_path, monkeypatch):
        from autofloods import campaign
        grid_path, cfg_path = _synthetic_campaign(tmp_path, monkeypatch)
        out = campaign.run_tile_year(grid_path, 'T1', 2020, cfg_path, str(tmp_path / 'out'))
        assert out['status'] == 'done' and out['n_dates_written'] == 3
        d = campaign.tile_year_dir(str(tmp_path / 'out'), 'T1', 2020)
        assert os.path.exists(os.path.join(d, 'duration_T1_2020.tif')) and os.path.exists(os.path.join(d, 'summary_T1_2020.tif'))
        pngs = [f for f in os.listdir(os.path.join(d, 'flood_raster')) if f.endswith('.png')]
        assert len(pngs) == 3
        with rasterio.open(os.path.join(d, 'duration_T1_2020.tif')) as s:
            v = s.read()
        assert v[1, 3, 3] == 1 and v[0, 3, 3] > 0 and v[1, 0, 0] == 0

    def test_campaign_plan_status_and_resume(self, tmp_path, monkeypatch):
        from autofloods import campaign
        grid_path, cfg_path = _synthetic_campaign(tmp_path, monkeypatch)
        c = campaign.Campaign(grid_path, [2020], cfg_path, str(tmp_path / 'out'))
        assert c.plan() == [('T1', 2020)] and c.status()['pending'] == 1
        # local executor would fork; run the task inline the way the executor does, then re-plan
        campaign.run_tile_year(grid_path, 'T1', 2020, cfg_path, str(tmp_path / 'out'))
        assert c.plan() == [] and c.status()['done'] == 1
        assert campaign.run_tile_year(grid_path, 'T1', 2020, cfg_path, str(tmp_path / 'out'))['note'] == 'already processed'

    def test_cli_grid_and_status_subcommands(self, tmp_path, monkeypatch):
        from autofloods import campaign
        monkeypatch.setattr(gridmod, 's2_mgrs_tiles', lambda bbox, stac_url=None: [
            dict(tile_id='45RVK', epsg=32645, left=399960.0, top=3000000.0, right=509760.0, bottom=2890200.0, res=10.0)])
        out = str(tmp_path / 'g.gpkg')
        assert campaign.main(['grid', '--bbox', '86.0', '26.1', '86.5', '26.5', '--out', out, '--dry-months', '04,05', '--id-from-label']) == 0
        g = gpd.read_file(out); assert g['ID'].tolist() == ['45RVK'] and g.iloc[0].dry_month == '04,05'
        assert campaign.main(['status', '--out-root', str(tmp_path / 'o'), '--grid', out, '--years', '2020']) == 0

    def test_shared_slope_dir_from_config(self, tmp_path, monkeypatch):
        from autofloods import campaign
        import yaml
        grid_path, cfg_path = _synthetic_campaign(tmp_path, monkeypatch)
        cfg = yaml.safe_load(open(cfg_path)); cfg['slope_dir'] = str(tmp_path / 'shared_slope'); yaml.safe_dump(cfg, open(cfg_path, 'w'))
        out = campaign.run_tile_year(grid_path, 'T1', 2020, cfg_path, str(tmp_path / 'out'))
        assert out['status'] == 'done'
        assert os.path.exists(str(tmp_path / 'shared_slope' / 'slope_aoi_T1.nc'))
        # flood_mapper always creates <out_dir>/slope, but nothing is written there
        assert os.listdir(os.path.join(campaign.tile_year_dir(str(tmp_path / 'out'), 'T1', 2020), 'slope')) == []

    def test_int32_grid_ids_serialize(self, tmp_path, monkeypatch):
        """A GeoPackage int32 ID column (resources/india_utm_fishnet_buffer.gpkg) must not break the prep JSON."""
        from autofloods import campaign
        import geopandas as gpd
        grid_path, cfg_path = _synthetic_campaign(tmp_path, monkeypatch)
        g = gpd.read_file(grid_path); g['ID'] = np.array([7], dtype='int32'); g.to_file(grid_path)
        monkeypatch.setattr(utils, 'seggregate_sentinel_search',
                            lambda aoi_list, search_items: ({7: [i.id for i in search_items[1]]}, {i.id: [7] for i in search_items[1]}))
        orig = autofloods.flood_mapper.prepare_slope
        def fake_prepare_slope(self, **kw):
            orig(self, **kw)
            os.rename(os.path.join(self.slope_dir, 'slope_aoi_T1.nc'), os.path.join(self.slope_dir, 'slope_aoi_7.nc'))
        monkeypatch.setattr(autofloods.flood_mapper, 'prepare_slope', fake_prepare_slope)
        out = campaign.run_tile_year(grid_path, 7, 2020, cfg_path, str(tmp_path / 'out'))
        assert out['status'] == 'done' and out['n_dates_written'] == 3
        prep = json.load(open(os.path.join(campaign.tile_year_dir(str(tmp_path / 'out'), 7, 2020), 'prep_7.json')))
        assert prep['aoi_id'] == 7

    def test_resume_with_existing_baseline_is_not_nodata(self, tmp_path, monkeypatch):
        """Bihar reprocessing bug: a retry of a tile-year whose baseline file already exists
        skipped the dry search, saw 0 dry dates and was recorded as nodata."""
        from autofloods import campaign
        import shutil
        grid_path, cfg_path = _synthetic_campaign(tmp_path, monkeypatch)
        out_root = str(tmp_path / 'out')
        assert campaign.run_tile_year(grid_path, 'T1', 2020, cfg_path, out_root)['status'] == 'done'
        d = campaign.tile_year_dir(out_root, 'T1', 2020)
        shutil.rmtree(os.path.join(d, 'flood_raster'))          # simulate a crash after the baseline step
        assert os.path.exists(os.path.join(d, 'mean_std', '2020_2020_aoi_T1_vv_vh_mean_std.nc'))
        # the dry search is skipped on resume: make the stubbed search return nothing for the dry window
        from autofloods.sources import opera
        real = opera.OPERASource.search_sentinel1
        monkeypatch.setattr(opera.OPERASource, 'search_sentinel1',
                            lambda self, bbox, start_date, end_date: [] if start_date.month < 6 else real(self, bbox, start_date, end_date))
        out = campaign.run_tile_year(grid_path, 'T1', 2020, cfg_path, out_root)
        assert out['status'] == 'done' and out['n_dates_written'] == 3 and out['n_dry_dates'] == 3
        assert json.load(open(os.path.join(d, '2020_2020_dry_aoi_scene.json')))['T1'] != []

    def test_flood_def_parsing(self):
        from autofloods.campaign import _flood_def
        assert _flood_def('1') == [1] and _flood_def('1|2|3') == [1, 2, 3] and _flood_def('2,1') == [1, 2]
        with pytest.raises(ValueError):
            _flood_def('4')
