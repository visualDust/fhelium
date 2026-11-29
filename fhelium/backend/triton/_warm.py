"""Shared thread pool for concurrent Triton kernel compilation."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from functools import cache

from fhelium import knobs


@cache
def _executor() -> ThreadPoolExecutor:
    """The compilation pool, created at the first compilation with :data:`fhelium.knobs.compile_threads` workers."""
    # Triton releases the GIL inside its compiler passes, so threads overlap compilations.
    return ThreadPoolExecutor(
        max_workers=knobs.compile_threads,
        thread_name_prefix="fhelium-triton-compile",
    )
