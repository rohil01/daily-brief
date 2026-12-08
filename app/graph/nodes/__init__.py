"""Graph nodes. Each node is an async function (state) -> partial state update, wrapped by @timed."""

import functools
import logging
import time

from app.logs import log

logger = logging.getLogger("graph")


def timed(fn):
    """Record the node's duration in state.node_ms and log name/duration/outcome."""

    @functools.wraps(fn)
    async def wrapper(state):
        start = time.perf_counter()
        outcome = "ok"
        try:
            update = await fn(state) or {}
            return {**update, "node_ms": {fn.__name__: int((time.perf_counter() - start) * 1000)}}
        except Exception as exc:
            outcome = type(exc).__name__
            raise
        finally:
            log(logger, "node", node=fn.__name__, outcome=outcome,
                ms=int((time.perf_counter() - start) * 1000))

    return wrapper
