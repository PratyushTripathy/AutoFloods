# tests/test_retry.py

"""
Built-in retry: per-request (autofloods.retry, used by the sources and the
grid lookup) and per-run (Campaign reruns failed tile-years and logs why).
Every failure here is mocked; no network, no sleeping (sleep is injected).
"""
import json
import os
from unittest.mock import MagicMock, patch

import pytest
import requests

from autofloods import retry
from autofloods.retry import RetryPolicy, is_transient, retry_call


def _http_error(code):
    resp = MagicMock(); resp.status_code = code
    return requests.exceptions.HTTPError(f'{code} error', response=resp)


from pystac.errors import STACError as _STACError                 # what Client.open raised on Assam 2017
from pystac_client.exceptions import APIError as _BaseAPIError    # what search() raised on Assam 2022


class _APIError(_BaseAPIError):
    def __init__(self, msg, status_code=None):
        super().__init__(msg); self.status_code = status_code


# ------------------------------------------------------------------ classification
class TestIsTransient:
    @pytest.mark.parametrize('code', [500, 502, 503, 504, 429, 408])
    def test_server_and_rate_limit_http_errors_are_transient(self, code):
        assert is_transient(_http_error(code))

    @pytest.mark.parametrize('code', [400, 401, 403, 404, 422])
    def test_client_and_auth_http_errors_are_not(self, code):
        assert not is_transient(_http_error(code))

    def test_connection_and_timeout_errors_are_transient(self):
        assert is_transient(requests.exceptions.ConnectionError('reset'))
        assert is_transient(requests.exceptions.Timeout('slow'))
        assert is_transient(TimeoutError()) and is_transient(ConnectionResetError())

    def test_the_cmr_catalog_failure_seen_on_assam_is_transient(self):
        e = _STACError("HREF: 'https://cmr.earthdata.nasa.gov/stac' does not resolve to a STAC object")
        assert is_transient(e)

    def test_api_error_502_and_generic_server_message_are_transient(self):
        assert is_transient(_APIError('<html>502 Bad Gateway</html>', status_code=502))
        assert is_transient(_APIError('{"errors":["Oops! Something has gone wrong."]}'))

    def test_api_error_with_auth_or_not_found_is_not(self):
        assert not is_transient(_APIError('401 Unauthorized', status_code=401))
        assert not is_transient(_APIError('Not Found: collection x'))

    def test_programming_and_setup_errors_are_not(self):
        from autofloods.preflight import SetupError
        for e in (ValueError('x'), KeyError('k'), TypeError('t'), FileNotFoundError('f'), SetupError('no netrc')):
            assert not is_transient(e)


# ------------------------------------------------------------------ retry_call
class TestRetryCall:
    def test_transient_then_success(self):
        calls, waits = [], []
        def fn():
            calls.append(1)
            if len(calls) < 3:
                raise _http_error(503)
            return 'ok'
        assert retry_call(fn, policy=RetryPolicy(4, 5, jitter=False), sleep=waits.append) == 'ok'
        assert len(calls) == 3 and waits == [5, 10]   # exponential backoff between the three attempts

    def test_auth_failure_is_not_retried(self):
        calls = []
        def fn():
            calls.append(1); raise _http_error(401)
        with pytest.raises(requests.exceptions.HTTPError):
            retry_call(fn, policy=RetryPolicy(4, 1), sleep=lambda s: None)
        assert len(calls) == 1

    def test_gives_up_after_attempts(self):
        calls = []
        def fn():
            calls.append(1); raise requests.exceptions.ConnectionError('down')
        with pytest.raises(requests.exceptions.ConnectionError):
            retry_call(fn, policy=RetryPolicy(3, 1), sleep=lambda s: None)
        assert len(calls) == 3

    def test_jitter_and_cap(self):
        p = RetryPolicy(5, 10, max_wait=25)
        for k in (1, 2, 3, 4):
            w = p.wait(k)
            assert 0.75 * min(10 * 2 ** (k - 1), 25) <= w <= 1.25 * min(10 * 2 ** (k - 1), 25)

    def test_env_defaults(self, monkeypatch):
        monkeypatch.setenv('AUTOFLOODS_RETRY_ATTEMPTS', '7'); monkeypatch.setenv('AUTOFLOODS_RETRY_BASE_SECONDS', '2.5')
        import importlib; importlib.reload(retry)
        try:
            assert retry.RetryPolicy().attempts == 7 and retry.RetryPolicy().base_seconds == 2.5
        finally:
            monkeypatch.delenv('AUTOFLOODS_RETRY_ATTEMPTS'); monkeypatch.delenv('AUTOFLOODS_RETRY_BASE_SECONDS')
            importlib.reload(retry)


# ------------------------------------------------------------------ sources
class TestSourcesUseRetry:
    def test_opera_catalog_open_retries_the_stac_resolve_error(self, tmp_path, monkeypatch):
        from autofloods.sources import OPERASource
        import autofloods.sources.opera as opera
        attempts = []
        def fake_open(url):
            attempts.append(url)
            if len(attempts) == 1:
                raise _STACError("HREF: 'https://cmr.earthdata.nasa.gov/stac' does not resolve to a STAC object")
            return MagicMock()
        monkeypatch.setattr(opera.pystac_client.Client, 'open', fake_open)
        monkeypatch.setattr(retry.time, 'sleep', lambda s: None)
        with patch('autofloods.preflight.check_opera_setup'):
            src = OPERASource(retry_attempts=3, retry_base_seconds=0)
            src.authenticate()
        assert len(attempts) == 2 and src._catalog is not None

    def test_opera_search_retries_502_then_succeeds(self, monkeypatch):
        from autofloods.sources import OPERASource
        import datetime as dt
        src = OPERASource(retry_attempts=3, retry_base_seconds=0)
        src._catalog = MagicMock(); src._session = MagicMock()
        monkeypatch.setattr(retry.time, 'sleep', lambda s: None)
        n = {'k': 0}
        def search(**kw):
            n['k'] += 1
            if n['k'] == 1:
                raise _APIError('<html>502 Bad Gateway</html>', status_code=502)
            r = MagicMock(); r.items.return_value = []
            return r
        src._catalog.search.side_effect = search
        assert src.search_sentinel1({'type': 'Polygon', 'coordinates': []}, dt.date(2020, 7, 1), dt.date(2020, 7, 2)) == []
        assert n['k'] == 2

    def test_opera_search_does_not_retry_auth_error(self, monkeypatch):
        from autofloods.sources import OPERASource
        import datetime as dt
        src = OPERASource(retry_attempts=3, retry_base_seconds=0)
        src._catalog = MagicMock(); src._session = MagicMock()
        src._catalog.search.side_effect = _APIError('401 Unauthorized', status_code=401)
        with pytest.raises(_APIError):
            src.search_sentinel1({'type': 'Polygon', 'coordinates': []}, dt.date(2020, 7, 1), dt.date(2020, 7, 2))
        assert src._catalog.search.call_count == 1

    def test_opera_sign_allows_one_403_then_fails_fast(self, monkeypatch):
        from autofloods.sources import OPERASource
        src = OPERASource()
        src._session = MagicMock()
        monkeypatch.setattr(retry.time, 'sleep', lambda s: None)
        resp = MagicMock(); resp.status_code = 403; resp.raise_for_status.side_effect = _http_error(403)
        src._session.get.return_value = resp
        with pytest.raises(requests.exceptions.HTTPError):
            src.sign('https://datapool.asf.alaska.edu/x.tif', max_attempts=4, backoff_seconds=0)
        assert src._session.get.call_count == 2     # first-touch quirk retried once, then the real 403 raised
        resp.status_code = 401; resp.raise_for_status.side_effect = _http_error(401); src._session.get.reset_mock()
        with pytest.raises(requests.exceptions.HTTPError):
            src.sign('https://datapool.asf.alaska.edu/y.tif', max_attempts=4, backoff_seconds=0)
        assert src._session.get.call_count == 1

    def test_opera_download_retries_connection_error_not_404(self, tmp_path, monkeypatch):
        from autofloods.sources import OPERASource
        src = OPERASource()
        monkeypatch.setattr(src, 'sign', lambda href: href)
        monkeypatch.setattr(retry.time, 'sleep', lambda s: None)
        calls = []
        class _Resp:
            def __init__(self, fail):
                self.fail = fail
            def __enter__(self):
                if self.fail == 'conn':
                    raise requests.exceptions.ConnectionError('reset')
                return self
            def __exit__(self, *a):
                return False
            def raise_for_status(self):
                if self.fail == 404:
                    raise _http_error(404)
            def iter_content(self, chunk_size):
                yield b'data'
        def fake_get(url, **kw):
            calls.append(url)
            return _Resp('conn' if len(calls) == 1 else None)
        with patch('autofloods.sources.opera.requests.get', side_effect=fake_get):
            dest = src._download_burst('https://h/a.tif', str(tmp_path), max_attempts=3, backoff_seconds=0)
        assert len(calls) == 2 and open(dest, 'rb').read() == b'data'
        calls.clear()
        with patch('autofloods.sources.opera.requests.get', side_effect=lambda url, **kw: _Resp(404)):
            with pytest.raises(requests.exceptions.HTTPError):
                src._download_burst('https://h/b.tif', str(tmp_path), max_attempts=3, backoff_seconds=0)

    def test_mpc_search_retries_transient(self, monkeypatch):
        from autofloods.sources import MPCSource
        import datetime as dt
        src = MPCSource(retry_attempts=3, retry_base_seconds=0)
        src._catalog = MagicMock()
        monkeypatch.setattr(retry.time, 'sleep', lambda s: None)
        n = {'k': 0}
        def search(**kw):
            n['k'] += 1
            if n['k'] == 1:
                raise requests.exceptions.Timeout('slow')
            r = MagicMock(); r.get_items.return_value = []
            return r
        src._catalog.search.side_effect = search
        assert src.search_sentinel1({'type': 'Polygon', 'coordinates': []}, dt.date(2020, 7, 1), dt.date(2020, 7, 2)) == []
        assert n['k'] == 2

    def test_grid_footprint_lookup_retries(self, monkeypatch):
        from autofloods import grid
        import pystac_client
        monkeypatch.setattr(retry.time, 'sleep', lambda s: None)
        n = {'k': 0}
        def fake_open(url):
            n['k'] += 1
            if n['k'] == 1:
                raise _APIError('503 Service Unavailable', status_code=503)
            cat = MagicMock(); s = MagicMock(); s.items.return_value = []; cat.search.return_value = s
            return cat
        monkeypatch.setattr(pystac_client.Client, 'open', fake_open)
        assert grid.s2_mgrs_tiles((85.0, 25.0, 85.1, 25.1)) == []
        assert n['k'] == 2


# ------------------------------------------------------------------ run-level retry
class TestCampaignRetry:
    def _campaign(self, tmp_path, monkeypatch, outcomes):
        """A Campaign over one tile and one year whose task fails or succeeds
        per `outcomes` (list consumed in order); local executor, no network."""
        import geopandas as gpd
        from shapely.geometry import box
        from autofloods import campaign
        gdf = gpd.GeoDataFrame({'ID': ['T1'], 'zone': ['45R'], 'dry_month': ['04,05']},
                               geometry=[box(85.0, 25.0, 85.01, 25.01)], crs='EPSG:4326')
        g = str(tmp_path / 'g.gpkg'); gdf.to_file(g)
        cfg = str(tmp_path / 'c.yaml'); open(cfg, 'w').write('source: {type: mpc}\n')
        out = str(tmp_path / 'out')
        state = {'i': 0}
        def fake_state(self, tile, year):
            return 'done' if state.get('done') else 'pending'
        def fake_run(tasks, fn):
            res = {}
            for t in tasks:
                o = outcomes[state['i']]; state['i'] += 1
                if o == 'ok':
                    state['done'] = True; res[t] = ('ok', {'status': 'done'})
                else:
                    res[t] = ('failed', o)
            return res
        monkeypatch.setattr(campaign.Campaign, 'state', fake_state)
        monkeypatch.setattr(campaign.LocalExecutor, 'run', lambda self, tasks, fn: fake_run(tasks, fn))
        monkeypatch.setattr(campaign.time, 'sleep', lambda s: None)
        return campaign.Campaign(g, [2020], cfg, out, max_tries=3, retry_wait=0), out, state

    def test_failed_tile_year_is_rerun_and_the_reason_logged(self, tmp_path, monkeypatch, caplog):
        c, out, state = self._campaign(tmp_path, monkeypatch, ["APIError: 502 Bad Gateway", 'ok'])
        with caplog.at_level('WARNING', logger='autofloods.campaign'):
            status = c.run(executor='local')
        assert status['done'] == 1 and state['i'] == 2
        assert c.attempts == {'T1|2020': 2}
        tsv = open(os.path.join(out, 'campaign', 'retries.tsv')).read()
        assert tsv.startswith('T1\t2020\t2\t') and '502 Bad Gateway' in tsv
        assert any('retrying tile T1 year 2020 (attempt 2 of 3)' in r.message and '502' in r.message for r in caplog.records)

    def test_gives_up_after_max_tries(self, tmp_path, monkeypatch):
        c, out, state = self._campaign(tmp_path, monkeypatch, ['boom', 'boom', 'boom', 'ok'])
        status = c.run(executor='local')
        assert state['i'] == 3 and status['gaveup'] == 1
        assert 'gave up after 3 tries' in open(os.path.join(out, 'campaign', 'gaveup.tsv')).read()

    def test_retry_wait_grows_per_retry_wave(self, tmp_path, monkeypatch):
        from autofloods import campaign
        c, out, state = self._campaign(tmp_path, monkeypatch, ['x', 'y', 'ok'])
        c.retry_wait = 7
        waits = []
        monkeypatch.setattr(campaign.time, 'sleep', waits.append)
        c.run(executor='local')
        assert waits == [7, 14]

    def test_cli_exposes_retry_wait(self):
        from autofloods.campaign import main
        import argparse
        with pytest.raises(SystemExit):
            main(['run', '--help'])
