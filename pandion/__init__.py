"""Pandion's synthetic Stage 0 research components."""

import os

# Spawned workers each start NumPy's OpenBLAS threads, which compete for CPU time.
# OpenBLAS also honors OMP_NUM_THREADS as a fallback, so keep that choice.
if "OMP_NUM_THREADS" not in os.environ:
    os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

from .aircraft import run_episode  # noqa: E402

__all__ = ["run_episode"]
