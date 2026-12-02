"""Turn running out of a SLURM job's memory into a `MemoryError` Python can handle.

SLURM enforces `--mem` through the job's cgroup: a task that goes over it is
killed outright (SIGKILL, state OUT_OF_MEMORY), so the batch loop never hears
about it and the sessions after the one that ran out never run. Capping the
process's own data segment (`RLIMIT_DATA`: heap and private anonymous mappings,
which is where numpy and MNE arrays live) a little below the job's memory makes
an allocation past it fail with `MemoryError` instead, while the cgroup still
has room for the process to recover, record the session and carry on.

The cap counts memory as it is reserved, not as it is touched, so it can trip
slightly earlier than the cgroup would; the headroom covers what the cgroup
counts that the cap does not (shared libraries, page tables).
"""

from __future__ import annotations

import os
import resource

GIB = 1024**3
MIN_HEADROOM_BYTES = 1 * GIB
HEADROOM_FRACTION = 0.10


def slurm_memory_bytes(environ: dict[str, str] | None = None) -> int | None:
    """This SLURM job's memory allocation, or None outside SLURM or when unset.

    `--mem` sets SLURM_MEM_PER_NODE; `--mem-per-cpu` sets SLURM_MEM_PER_CPU,
    which counts once per CPU of the task. Both are in megabytes.
    """
    env = os.environ if environ is None else environ
    try:
        if env.get("SLURM_MEM_PER_NODE"):
            return int(env["SLURM_MEM_PER_NODE"]) * 1024**2
        if env.get("SLURM_MEM_PER_CPU"):
            cpus = int(env.get("SLURM_CPUS_PER_TASK") or 1)
            return int(env["SLURM_MEM_PER_CPU"]) * cpus * 1024**2
    except ValueError:
        return None
    return None


def data_limit_for(job_bytes: int) -> int:
    """The data-segment cap for a job with `job_bytes` of memory."""
    headroom = max(MIN_HEADROOM_BYTES, int(job_bytes * HEADROOM_FRACTION))
    return max(job_bytes - headroom, job_bytes // 2)


def apply_slurm_memory_limit(environ: dict[str, str] | None = None) -> int | None:
    """Cap this process's data segment below the SLURM job's memory.

    Returns the job's memory in bytes when a cap was set, None when not running
    under SLURM with a memory allocation (nothing is changed then). Only the
    soft limit moves, and never above the hard limit.
    """
    job_bytes = slurm_memory_bytes(environ)
    if job_bytes is None:
        return None
    limit = data_limit_for(job_bytes)
    soft, hard = resource.getrlimit(resource.RLIMIT_DATA)
    if hard != resource.RLIM_INFINITY:
        limit = min(limit, hard)
    if soft != resource.RLIM_INFINITY and soft <= limit:
        return job_bytes
    resource.setrlimit(resource.RLIMIT_DATA, (limit, hard))
    print(
        f"Memory: job has {job_bytes / GIB:.1f} GiB; Python capped at {limit / GIB:.1f} GiB "
        "so a session that runs out is skipped instead of the task being killed."
    )
    return job_bytes


def is_out_of_memory(exc: BaseException) -> bool:
    """Whether `exc`, or the error a failed step wrapped, is a `MemoryError`."""
    seen: set[int] = set()
    current: BaseException | None = exc
    while current is not None and id(current) not in seen:
        if isinstance(current, MemoryError):
            return True
        seen.add(id(current))
        current = getattr(current, "error", None) or current.__cause__
    return False
