"""Container memory (cgroup v2) helpers.

The workspace container has a hard RAM limit and memory.oom.group=1: going
over it kills *every* process in the container (VS Code, the UI, jobs) and
the container restarts. Long jobs use these helpers to size their batches
from the RAM that is actually free and to stop cleanly before the limit.
"""
from __future__ import annotations

import os
import resource
from pathlib import Path

CGROUP = Path("/sys/fs/cgroup")
MB = 1024 * 1024


def limit_mb() -> float:
    """Container RAM limit in MB (falls back to physical RAM)."""
    try:
        v = (CGROUP / "memory.max").read_text().strip()
        if v != "max":
            return int(v) / MB
    except OSError:
        pass
    return os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES") / MB


def used_mb() -> float:
    """RAM that cannot be given back: anonymous memory of the whole container
    (page cache is excluded, the kernel drops it before an OOM kill)."""
    try:
        for line in (CGROUP / "memory.stat").read_text().splitlines():
            k, v = line.split()
            if k == "anon":
                return int(v) / MB
    except OSError:
        pass
    return peak_rss_mb()


def free_mb(reserve_mb: float) -> float:
    """RAM still usable by this job, keeping `reserve_mb` for everything else
    (VS Code, the UI answering requests, ...)."""
    return limit_mb() - used_mb() - reserve_mb


def peak_rss_mb() -> float:
    """Peak RSS of this process (Linux reports KB)."""
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024
