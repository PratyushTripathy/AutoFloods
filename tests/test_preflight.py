# tests/test_preflight.py

"""
OPERA as the default source (decision 2026-11-27), the preflight check that
fails early with setup steps, and the first-time setup walkthrough. No
network; every netrc path is a tmp file; the user's own ~/.netrc is never
touched or read (HOME is redirected where the default path matters).
"""
import os
from unittest.mock import patch

import geopandas as gpd
import pytest
from shapely.geometry import box

import autofloods
from autofloods import preflight
from autofloods.sources import MPCSource, OPERASource


def _write_netrc(path, text):
    path.write_text(text)
    os.chmod(str(path), 0o600)
    return str(path)


# ------------------------------------------------------------------ default source
class TestDefaultSource:
    def _grid(self, tmp_path):
        gdf = gpd.GeoDataFrame({'ID': [1], 'zone': ['45R'], 'dry_month': ['04,05']},
                               geometry=[box(85.0, 25.0, 85.01, 25.01)], crs='EPSG:4326')
        p = str(tmp_path / 'g.gpkg'); gdf.to_file(p); return p

    def test_flood_mapper_defaults_to_opera(self, tmp_path):
        fm = autofloods.flood_mapper(grid_shapefile=self._grid(tmp_path), grid_id_list=[1], dry_years=[2020, 2020],
                                     wet_duration=['2020/07', '2020/10'], output_dir=str(tmp_path / 'o'))
        assert isinstance(fm.source, OPERASource)

    def test_mpc_is_still_an_explicit_opt_in(self, tmp_path):
        fm = autofloods.flood_mapper(grid_shapefile=self._grid(tmp_path), grid_id_list=[1], dry_years=[2020, 2020],
                                     wet_duration=['2020/07', '2020/10'], output_dir=str(tmp_path / 'o'), source=MPCSource())
        assert isinstance(fm.source, MPCSource)

    def test_yaml_cli_defaults_to_opera(self):
        """scripts/run_autofloods.py: a config without a `source:` block means OPERA."""
        import re
        text = open(os.path.join(os.path.dirname(autofloods.__file__), '..', 'scripts', 'run_autofloods.py')).read()
        assert re.search(r"cfg\.get\('source', \{'type': 'opera'\}\)", text)
        assert re.search(r"source_cfg\.get\('type', 'opera'\)", text)
        assert "'mpc'" in text   # still selectable

    def test_campaign_config_defaults_to_opera(self):
        text = open(os.path.join(os.path.dirname(autofloods.__file__), 'campaign.py')).read()
        assert "src_cfg.get('type', 'opera')" in text


# ------------------------------------------------------------------ preflight
class TestPreflight:
    def test_missing_netrc_reports_steps(self, tmp_path, monkeypatch):
        monkeypatch.setattr(preflight.shutil, 'which', lambda name: '/usr/bin/gdalbuildvrt')
        r = preflight.check_opera_setup(netrc_path=str(tmp_path / 'none'), raise_on_fail=False)
        assert not r['ok'] and not r['netrc_exists'] and not r['earthdata_entry'] and r['gdalbuildvrt']
        assert len(r['problems']) == 1 and 'autofloods-setup' in r['problems'][0] and 'urs.earthdata.nasa.gov' in r['problems'][0]

    def test_netrc_without_earthdata_entry(self, tmp_path, monkeypatch):
        monkeypatch.setattr(preflight.shutil, 'which', lambda name: '/usr/bin/gdalbuildvrt')
        p = _write_netrc(tmp_path / '.netrc', 'machine example.com\n  login a\n  password b\n')
        r = preflight.check_opera_setup(netrc_path=p, raise_on_fail=False)
        assert r['netrc_exists'] and not r['earthdata_entry'] and not r['ok']
        assert "has no 'urs.earthdata.nasa.gov' entry" in r['problems'][0]

    def test_complete_setup_passes_and_never_exposes_the_password(self, tmp_path, monkeypatch):
        monkeypatch.setattr(preflight.shutil, 'which', lambda name: '/usr/bin/gdalbuildvrt')
        p = _write_netrc(tmp_path / '.netrc', 'machine urs.earthdata.nasa.gov\n  login alice\n  password s3cret\n')
        r = preflight.check_opera_setup(netrc_path=p)
        assert r['ok'] and r['earthdata_entry'] and r['problems'] == []
        assert 's3cret' not in str(r) and 's3cret' not in preflight.describe(r)

    def test_missing_gdalbuildvrt_is_its_own_problem(self, tmp_path, monkeypatch):
        monkeypatch.setattr(preflight.shutil, 'which', lambda name: None)
        p = _write_netrc(tmp_path / '.netrc', 'machine urs.earthdata.nasa.gov\n  login alice\n  password s3cret\n')
        r = preflight.check_opera_setup(netrc_path=p, raise_on_fail=False)
        assert not r['ok'] and r['earthdata_entry'] and 'conda install -c conda-forge gdal' in r['problems'][0]
        assert preflight.check_opera_setup(netrc_path=p, require_vrt=False)['ok']

    def test_raises_setup_error_by_default(self, tmp_path, monkeypatch):
        monkeypatch.setattr(preflight.shutil, 'which', lambda name: None)
        with pytest.raises(preflight.SetupError) as e:
            preflight.check_opera_setup(netrc_path=str(tmp_path / 'none'))
        msg = str(e.value)
        assert 'Earthdata Login missing' in msg and 'gdalbuildvrt' in msg

    def test_opera_source_authenticate_uses_the_preflight(self, tmp_path, monkeypatch):
        monkeypatch.setenv('HOME', str(tmp_path))
        monkeypatch.setattr(preflight.shutil, 'which', lambda name: '/usr/bin/gdalbuildvrt')
        with patch('autofloods.sources.opera.pystac_client.Client.open'):
            with pytest.raises(preflight.SetupError, match='Earthdata Login missing'):
                OPERASource().authenticate()
            _write_netrc(tmp_path / '.netrc', 'machine urs.earthdata.nasa.gov\n  login alice\n  password s3cret\n')
            OPERASource().authenticate()   # passes once the entry exists

    def test_campaign_run_preflights_before_submitting(self, tmp_path, monkeypatch):
        """Campaign.run() with the default OPERA source fails before any task starts."""
        from autofloods import campaign
        import yaml
        gdf = gpd.GeoDataFrame({'ID': ['T1'], 'zone': ['45R'], 'dry_month': ['04,05']},
                               geometry=[box(85.0, 25.0, 85.01, 25.01)], crs='EPSG:4326')
        grid = str(tmp_path / 'g.gpkg'); gdf.to_file(grid)
        cfg = str(tmp_path / 'c.yaml'); yaml.safe_dump({'source': {'type': 'opera'}}, open(cfg, 'w'))
        monkeypatch.setenv('HOME', str(tmp_path))
        c = campaign.Campaign(grid, [2020], cfg, str(tmp_path / 'out'))
        with pytest.raises(preflight.SetupError):
            c.run(executor='local', once=True)
        assert not os.path.exists(str(tmp_path / 'out' / 'campaign' / 'ledger' / 'T1_2020.json'))


# ------------------------------------------------------------------ first-time setup
class TestFirstTimeSetup:
    def test_walkthrough_writes_entry_and_reports_ready(self, tmp_path, monkeypatch):
        from autofloods.authenticate import first_time_setup
        monkeypatch.setattr(preflight.shutil, 'which', lambda name: '/usr/bin/gdalbuildvrt')
        p = str(tmp_path / '.netrc'); out = []
        r = first_time_setup(netrc_path=p, input_fn=lambda prompt: 'alice', getpass_fn=lambda prompt: 's3cret',
                             print_fn=out.append)
        assert r['ok'] and os.path.exists(p)
        text = open(p).read()
        assert 'machine urs.earthdata.nasa.gov' in text and 'login alice' in text and 'password s3cret' in text
        assert oct(os.stat(p).st_mode & 0o777) == '0o600'
        printed = '\n'.join(out)
        assert 'urs.earthdata.nasa.gov/users/new' in printed and 'Ready' in printed and 's3cret' not in printed

    def test_existing_entry_is_kept_unless_confirmed(self, tmp_path, monkeypatch):
        from autofloods.authenticate import first_time_setup
        monkeypatch.setattr(preflight.shutil, 'which', lambda name: '/usr/bin/gdalbuildvrt')
        p = _write_netrc(tmp_path / '.netrc', 'machine urs.earthdata.nasa.gov\n  login old\n  password pw\n')
        r = first_time_setup(netrc_path=p, input_fn=lambda prompt: 'n', getpass_fn=lambda prompt: 'x', print_fn=lambda s: None)
        assert r['ok'] and 'login old' in open(p).read()

    def test_cli_check_mode(self, tmp_path, monkeypatch, capsys):
        from autofloods.authenticate import main
        monkeypatch.setattr(preflight.shutil, 'which', lambda name: None)
        assert main(['--check', '--netrc', str(tmp_path / 'none')]) == 1
        assert 'MISSING' in capsys.readouterr().out
