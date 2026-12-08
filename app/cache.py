"""Tiny async TTL cache for source fetches.

shortcut: per-process memory, swap for Redis when running more than one instance.
"""

import functools
import time
from collections.abc import Callable


def ttl_cache(ttl_s: Callable[[], int], max_entries: int = 1024):
    """Cache an async function's result by its arguments for ttl_s() seconds. Errors are not cached.

    Expired entries are dropped on each write, and the oldest go first past max_entries, so memory stays bounded.
    """

    def deco(fn):
        store: dict[tuple, tuple[float, object]] = {}

        @functools.wraps(fn)
        async def wrapper(*args, **kwargs):
            key = (args, tuple(sorted(kwargs.items())))
            hit = store.get(key)
            if hit and hit[0] > time.monotonic():
                return hit[1]
            value = await fn(*args, **kwargs)
            now = time.monotonic()
            for k in [k for k, (expires, _) in store.items() if expires <= now]:
                del store[k]
            store.pop(key, None)  # re-insert so dict order stays oldest-first
            store[key] = (now + ttl_s(), value)
            while len(store) > max_entries:
                del store[next(iter(store))]
            return value

        wrapper.cache_clear = store.clear
        return wrapper

    return deco
