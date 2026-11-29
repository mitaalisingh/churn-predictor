"""Tiny helper to measure how long each stage of one request takes."""
import time
from contextlib import contextmanager
from contextvars import ContextVar

_current = ContextVar("stage_times", default=None)


def start_collecting():
    """Begin a fresh set of timings for one request and return the dict they fill."""
    times = {}
    _current.set(times)
    return times


@contextmanager
def timed(stage):
    """Add the time spent inside the with-block to the given stage."""
    start = time.perf_counter()
    try:
        yield
    finally:
        times = _current.get()
        if times is not None:
            times[stage] = times.get(stage, 0.0) + time.perf_counter() - start
