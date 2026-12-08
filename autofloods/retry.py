# autofloods/retry.py

"""
Per-request retry for the network calls AutoFloods makes (NASA CMR STAC
catalog, OPERA/Earthdata asset signing and downloads, Planetary Computer
STAC, Element 84 STAC for grid footprints): exponential backoff with
jitter on *transient* errors only. Authentication errors (401/403),
missing data (404) and programming errors fail at once.

    from autofloods.retry import retry_call
    items = retry_call(lambda: list(catalog.search(...).items()), label='CMR search')

Defaults (attempts=4, base 5 s, waits 5, 10, 20 s with +-25 % jitter,
capped at 120 s) can be changed per call, per source
(OPERASource(retry_attempts=...)), or for a whole process with the
environment variables AUTOFLOODS_RETRY_ATTEMPTS and
AUTOFLOODS_RETRY_BASE_SECONDS.
"""
import logging
import os
import random
import socket
import time

logger = logging.getLogger(__name__)

DEFAULT_ATTEMPTS = int(os.environ.get('AUTOFLOODS_RETRY_ATTEMPTS', 4))
DEFAULT_BASE_SECONDS = float(os.environ.get('AUTOFLOODS_RETRY_BASE_SECONDS', 5))
DEFAULT_MAX_WAIT = 120.0

TRANSIENT_STATUS = {408, 425, 429, 500, 502, 503, 504}
FATAL_STATUS_MARKERS = ('401', '403', '404', 'unauthorized', 'forbidden', 'not found')
TRANSIENT_MESSAGE_MARKERS = ('does not resolve to a stac object', 'bad gateway', 'gateway time', 'service unavailable',
                             'something has gone wrong', 'timed out', 'timeout', 'temporarily', 'connection reset',
                             'connection aborted', 'remote end closed', 'too many requests', 'rate limit')


def _status_of(exc):
    resp = getattr(exc, 'response', None)
    code = getattr(resp, 'status_code', None)
    if code is None:
        code = getattr(exc, 'status_code', None)
    return int(code) if isinstance(code, int) else None


def is_transient(exc):
    """True for errors a short wait is likely to fix; False for auth,
    missing-data and programming errors."""
    try:
        import requests
        req_exc = requests.exceptions
    except ImportError:  # pragma: no cover
        req_exc = None
    if req_exc is not None:
        if isinstance(exc, req_exc.HTTPError):
            code = _status_of(exc)
            return code in TRANSIENT_STATUS
        if isinstance(exc, (req_exc.ConnectionError, req_exc.Timeout, req_exc.ChunkedEncodingError,
                            req_exc.ContentDecodingError)):
            return True
    code = _status_of(exc)
    if code is not None:
        return code in TRANSIENT_STATUS
    if isinstance(exc, (socket.timeout, TimeoutError, ConnectionError)):
        return True
    names = {c.__name__ for c in type(exc).__mro__}
    msg = str(exc).lower()
    if names & {'APIError', 'STACError', 'ProtocolError', 'ReadTimeoutError', 'MaxRetryError', 'NewConnectionError',
                'RemoteDisconnected', 'IncompleteRead'}:
        if any(m in msg for m in FATAL_STATUS_MARKERS):
            return False
        if 'APIError' in names:
            return True   # CMR/MPC server-side error with no status attached
        return any(m in msg for m in TRANSIENT_MESSAGE_MARKERS)
    return False


class RetryPolicy:
    """attempts: total tries (1 = no retry). Wait before retry k (1-based)
    is base_seconds * 2**(k-1), +-25 % jitter, capped at max_wait."""
    def __init__(self, attempts=None, base_seconds=None, max_wait=DEFAULT_MAX_WAIT, jitter=True):
        self.attempts = max(1, int(DEFAULT_ATTEMPTS if attempts is None else attempts))
        self.base_seconds = float(DEFAULT_BASE_SECONDS if base_seconds is None else base_seconds)
        self.max_wait, self.jitter = float(max_wait), bool(jitter)

    def wait(self, k):
        w = min(self.base_seconds * (2 ** (k - 1)), self.max_wait)
        return w * random.uniform(0.75, 1.25) if self.jitter else w


def retry_call(fn, *args, policy=None, label=None, is_transient_fn=None, sleep=time.sleep, **kwargs):
    """Call fn(*args, **kwargs); on a transient error wait and try again,
    up to policy.attempts times. Non-transient errors propagate at once.
    is_transient_fn(exc, attempt) may widen or narrow the default rule."""
    policy = policy or RetryPolicy()
    label = label or getattr(fn, '__name__', 'call')
    for attempt in range(1, policy.attempts + 1):
        try:
            return fn(*args, **kwargs)
        except Exception as exc:
            transient = is_transient_fn(exc, attempt) if is_transient_fn else is_transient(exc)
            if not transient or attempt >= policy.attempts:
                if transient:
                    logger.warning('%s: attempt %d/%d failed (%r); giving up.', label, attempt, policy.attempts, exc)
                raise
            w = policy.wait(attempt)
            logger.warning('%s: attempt %d/%d failed (%r); retrying in %.0f s.', label, attempt, policy.attempts, exc, w)
            sleep(w)
