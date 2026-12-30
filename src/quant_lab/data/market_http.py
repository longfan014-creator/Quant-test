"""HTTP for the fixed market-data providers used by the daily commands."""

from threading import local
from urllib.parse import urlsplit

import requests

_thread = local()


def market_get(url, **options):
    """Retry an unreachable system proxy directly, scoped to this thread and HTTPS host."""
    target = urlsplit(url)
    if target.scheme != "https":
        raise ValueError("HTTPS is required for market data")
    if not hasattr(_thread, "direct"):
        _thread.direct = {}
    if target.netloc not in _thread.direct:
        try:
            return requests.get(url, **options)
        except requests.exceptions.ProxyError:
            direct = requests.Session()
            direct.trust_env = False
            _thread.direct[target.netloc] = direct
    return _thread.direct[target.netloc].get(url, **options)
