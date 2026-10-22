"""Isolate synchronous infrastructure I/O from the training Python RNG.

The audited training path is single-threaded; this is not a lock for concurrent
users of the process-global random generator. Torch and NumPy are untouched.
"""
from contextlib import contextmanager
import random


@contextmanager
def preserve_python_rng():
    state = random.getstate()
    try:
        yield
    finally:
        random.setstate(state)
