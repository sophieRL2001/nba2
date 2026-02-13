"""Disk cache and API call counter."""
from __future__ import annotations
import hashlib
import logging
import os
import pickle
import time
from pathlib import Path

from nba_parlay.config import REQ_DELAY
from nba_parlay.utils import get_api_kwargs

log = logging.getLogger("nba_parlay")


class APICounter:
    """Track API calls for rate-limit awareness."""
    def __init__(self):
        self.calls = 0
        self.start_time = time.time()

    def tick(self):
        self.calls += 1

    @property
    def rate(self):
        elapsed = max(time.time() - self.start_time, 1)
        return self.calls / (elapsed / 60)

    def summary(self):
        return f"{self.calls} calls ({self.rate:.1f}/min)"


api_counter = APICounter()

CACHE_DIR = Path(os.environ.get("NBA_PROPS_CACHE_DIR", ".nba_props_cache"))
DEFAULT_CACHE_AGE = int(os.environ.get("NBA_PROPS_CACHE_TTL", str(6 * 3600)))


def set_cache_ttl(ttl: int):
    global DEFAULT_CACHE_AGE
    DEFAULT_CACHE_AGE = ttl


try:
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
except OSError as e:
    log.warning(f"Could not create cache dir: {e}")


def _ckey(n: str, p: dict) -> str:
    raw = n + "|" + "|".join(f"{k}={p.get(k)}" for k in sorted(p))
    return hashlib.sha1(raw.encode()).hexdigest()


def cache_get(n: str, p: dict, age: int | None = None):
    if age is None:
        age = DEFAULT_CACHE_AGE
    try:
        f = CACHE_DIR / f"{_ckey(n, p)}.pkl"
        if f.exists() and (time.time() - f.stat().st_mtime) <= age:
            with f.open("rb") as fh:
                return pickle.load(fh)
    except (OSError, pickle.UnpicklingError, EOFError) as e:
        log.debug(f"Cache read error: {e}")
    return None


def cache_set(n: str, p: dict, o):
    try:
        with (CACHE_DIR / f"{_ckey(n, p)}.pkl").open("wb") as fh:
            pickle.dump(o, fh, protocol=pickle.HIGHEST_PROTOCOL)
    except (OSError, pickle.PicklingError) as e:
        log.debug(f"Cache write error: {e}")


def _try_endpoint(cls, kw_list, cn, cp, age=None):
    if age is None:
        age = DEFAULT_CACHE_AGE
    cached = cache_get(cn, cp, age)
    if cached is not None:
        return cached
    akw = get_api_kwargs()
    for kw in kw_list:
        try:
            time.sleep(REQ_DELAY)
            api_counter.tick()
            dfs = cls(**kw, **akw).get_data_frames()
            if dfs:
                cache_set(cn, cp, dfs)
                return dfs
        except TypeError:
            try:
                time.sleep(REQ_DELAY)
                api_counter.tick()
                dfs = cls(**kw).get_data_frames()
                if dfs:
                    cache_set(cn, cp, dfs)
                    return dfs
            except (TypeError, ValueError, KeyError) as e:
                log.debug(f"Endpoint {cn} fallback failed: {e}")
        except (ValueError, KeyError, ConnectionError, TimeoutError) as e:
            log.debug(f"Endpoint {cn} failed: {e}")
        except Exception as e:
            log.debug(f"Endpoint {cn} unexpected error: {e}")
    return []
