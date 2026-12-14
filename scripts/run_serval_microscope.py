#!/usr/bin/env python3
"""Mode-B Quiet Microscope Diagnostic Runner for catid/serval (Wave-1 Cycle-0 / Cycle-1 / Final).

Hardened host-contention, CPU-pinning, RAM-admission, and per-thread /proc contamination
contract (RECONCILED_SPEC.md R5 §§1.1 & 5.2):

  - Quiet-window pre-flight (fail-closed):
      * Sustained 1-minute /proc/loadavg <= 0.15 over full monotonic quiet_seconds (>= 30s)
      * Sufficient free RAM (--min-free-ram-gib, strict /proc/meminfo kB/bounds validation)
      * Zero competing external compute processes (15-byte /proc/<pid>/comm AND argv[0])
      * Zero non-self user task tick deltas & EVERY monitored CPU (incl. SMT siblings) idle >= 97%
  - Per-thread external core contamination guard during every timed sample:
      * Parent monitor pinned OFF monitored physical cores & SMT siblings when < 64T
        (revalidating live parent affinity before every attempt & failing closed on restore error)
      * Polls /proc/<pid>/task/<tid>/stat (validating parsed_pid == tid, flags/ut/st >= 0) +
        per-TID os.sched_getaffinity(tid), cross-checked against os.wait4 rusage and full-target
        /proc/stat deltas
      * Zero <20-tick dilution fallback; monitors SMT peers independently
      * Fail-closed on incomplete/skewed per-CPU counters, unobserved affinity, empty observed_cpus,
        malformed /proc stat, or case timeout (checked even when child exits on same poll)
      * Re-qualifies full quiet window + free RAM on retries AND after exhausted retries
  - Exact affinity & 63T-alongside-64T policy:
      * 1T runs pinned strictly to CPU 16 (or last non-CPU0 physical core on smaller hosts)
      * <= 63T runs exclude CPU 0 and its SMT sibling (CPU 64)
      * 64T v1 diode runs ALWAYS paired with a 63T sibling excluding CPU 0/64
  - Strict result & artifact integrity:
      * Single-line, unknown-key-free, duplicate-free, finite-numeric, cross-field-verified
        bench_serval_v2 validation (exact M2/R4/T32/PC counts, reorder inversions, combined_ns, RAM)
      * Exclusive run-scoped raw CSV directory with isolated per-attempt dirs (promoted only on PASS)
      * Complete-grid empirical R4 c* crossover calculation (distinguishing missing_data vs no_crossover)
      * Incremental fsync'd atomic JSON checkpointing + JSON-before-CSV atomic report commit

Usage (always invoke with `python3 -B` to guarantee 0 __pycache__ artifacts):
  python3 -B scripts/run_serval_microscope.py --self-test
  python3 -B scripts/run_serval_microscope.py --dry-run
  python3 -B scripts/run_serval_microscope.py \\
      --build-dir /path/to/hooks_off_release \\
      --competitors-dir /home/catid/stream/build-competitors \\
      --output-dir /tmp/serval_microscope_0
"""

from __future__ import annotations

import argparse
import csv
import dataclasses
import datetime
import hashlib
import json
import math
import os
import pathlib
import re
import shutil
import socket
import subprocess
import sys
import tempfile
import time
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

sys.dont_write_bytecode = True

DEFAULT_GROUPS: Tuple[str, ...] = (
    "m2_dec",
    "r4_sender",
    "t32_tiny",
    "pc_block",
    "v1_nonreg",
)

OPTIONAL_GROUPS: Tuple[str, ...] = (
    "siamese_comp",
)

ALL_GROUPS: Tuple[str, ...] = DEFAULT_GROUPS + OPTIONAL_GROUPS

R4_FULL_CADENCES: Tuple[int, ...] = (2, 4, 6, 10, 16, 32, 64, 128, 166, 179, 256)
R4_ANCHOR_CADENCES: Tuple[int, ...] = (4, 16, 166, 179)

R4_PERIOD_BY_W: Dict[int, int] = {
    64: 15,
    128: 15,
    1024: 85,
    4096: 255,
    16384: 255,
}

CANONICAL_ISAS: Set[str] = {
    "scalar",
    "neon",
    "ssse3",
    "avx128",
    "avx2",
    "avx2_gfni",
    "avx512",
    "avx512_gfni",
}

# External compute process names forbidden during Mode-B quiet windows.
COMPUTE_PROCESS_NAMES: Set[str] = {
    "cc1",
    "cc1plus",
    "clang",
    "clang++",
    "clang-20",
    "g++",
    "gcc",
    "ld",
    "ld.bfd",
    "ld.lld",
    "gold",
    "ninja",
    "make",
    "cmake",
    "lean",
    "lake",
    "ctest",
    "bench_ab",
    "bench_rateless",
    "bench_serval_v2",
    "bench_siamese",
    "bench_ccat",
    "bench_swif",
    "lynx_bench_harness",
    "bench_adapter_lynx",
    "pgo_train_cheetah",
    "pgo_train_serval",
    "test_serval_v2_stream",
    "test_serval_v2_fountain",
    "test_serval_v2_fountain_shared",
    "test_fountain",
    "test_stream",
    "test_c_api",
    "test_ec_candidate",
    "test_runtime",
    "test_quotient32",
    "test_clay_b1",
    "test_lrc_d0",
}

COMPUTE_COMM_MATCHES: Set[str] = {name[:15] for name in COMPUTE_PROCESS_NAMES}


def _require(cond: bool, msg: str) -> None:
    """Assertion helper that ALWAYS runs (never stripped by `python3 -O`)."""
    if not cond:
        raise AssertionError(msg)


def is_compute_process_identity(comm: str, cmdline_raw: bytes = b"") -> bool:
    if comm in COMPUTE_COMM_MATCHES or comm.startswith("fuzz_"):
        return True
    if cmdline_raw:
        argv0 = cmdline_raw.split(b"\x00", 1)[0].decode("latin-1").strip()
        if argv0:
            base = os.path.basename(argv0)
            if base in COMPUTE_PROCESS_NAMES or base.startswith("fuzz_"):
                return True
    return False


@dataclasses.dataclass
class HostTopology:
    online_cpus: List[int]
    allowed_cpus: List[int]
    physical_cpus: List[int]
    smt_siblings_of_cpu0: Set[int]
    smt_siblings_map: Dict[int, List[int]]
    ccds: List[List[int]]
    mem_total_mib: float
    mem_available_mib: float
    cpu_model: str


@dataclasses.dataclass
class ServalBenchCase:
    case_id: str
    group: str
    label: str
    tool: str  # "bench_serval_v2" | "bench_rateless" | "bench_siamese"
    affinity_policy: str  # "1t_cpu16" | "mt_no_cpu0" | "mt_64t_full"
    threads: int
    extra_args: Tuple[str, ...]
    isa: str = "avx512_gfni"
    params: Dict[str, Any] = dataclasses.field(default_factory=dict)
    notes: str = ""


def parse_cpu_list(spec: str) -> List[int]:
    stripped = spec.strip()
    if not stripped:
        raise ValueError("empty CPU list specification")
    cpus: Set[int] = set()
    for part in stripped.split(","):
        tok = part.strip()
        if not tok:
            raise ValueError(f"empty token in CPU list '{spec}'")
        if "-" in tok:
            bounds = tok.split("-")
            if len(bounds) != 2 or not bounds[0].isdigit() or not bounds[1].isdigit():
                raise ValueError(f"malformed CPU range '{tok}' in '{spec}'")
            lo = int(bounds[0])
            hi = int(bounds[1])
            if hi < lo:
                raise ValueError(f"inverted CPU range '{tok}' in '{spec}'")
            cpus.update(range(lo, hi + 1))
        else:
            if not tok.isdigit():
                raise ValueError(f"malformed CPU id '{tok}' in '{spec}'")
            cpus.add(int(tok))
    if not cpus:
        raise ValueError(f"parsed empty CPU list from '{spec}'")
    return sorted(cpus)


def format_cpu_list(cpus: Sequence[int]) -> str:
    if not cpus:
        return ""
    ordered = sorted(set(cpus))
    ranges: List[str] = []
    start = prev = ordered[0]
    for c in ordered[1:]:
        if c == prev + 1:
            prev = c
        else:
            ranges.append(f"{start}-{prev}" if start != prev else str(start))
            start = prev = c
    ranges.append(f"{start}-{prev}" if start != prev else str(start))
    return ",".join(ranges)


def validate_smt_siblings_map(
    online_cpus: Sequence[int],
    smt_siblings_map: Dict[int, List[int]],
) -> None:
    """Verify full coverage, self-membership, and symmetry of smt_siblings_map ([SC0-R2-P1-6])."""
    online_set = set(online_cpus)
    if set(smt_siblings_map.keys()) != online_set:
        raise RuntimeError("smt_siblings_map keys do not match online_cpus")
    for cpu, sibs in smt_siblings_map.items():
        if not sibs or cpu not in sibs:
            raise RuntimeError(f"smt_siblings_map[{cpu}] missing self membership: {sibs}")
        for peer in sibs:
            if peer not in online_set:
                raise RuntimeError(f"smt_siblings_map[{cpu}] references offline CPU {peer}")
            if cpu not in smt_siblings_map.get(peer, []):
                raise RuntimeError(
                    f"asymmetric smt_siblings_map: {peer} in sibs[{cpu}] but {cpu} not in sibs[{peer}]"
                )


def read_meminfo_mib(meminfo_path: pathlib.Path = pathlib.Path("/proc/meminfo")) -> Tuple[float, float]:
    total_kib: Optional[float] = None
    avail_kib: Optional[float] = None
    try:
        with open(meminfo_path, "r", encoding="utf-8") as fh:
            for line in fh:
                parts = line.split()
                if not parts:
                    continue
                if parts[0] == "MemTotal:":
                    if total_kib is not None:
                        raise RuntimeError(f"duplicate MemTotal in {meminfo_path}")
                    if len(parts) < 3 or parts[2] != "kB":
                        raise RuntimeError(f"invalid MemTotal unit/format in {meminfo_path}: {line!r}")
                    total_kib = float(parts[1])
                elif parts[0] == "MemAvailable:":
                    if avail_kib is not None:
                        raise RuntimeError(f"duplicate MemAvailable in {meminfo_path}")
                    if len(parts) < 3 or parts[2] != "kB":
                        raise RuntimeError(f"invalid MemAvailable unit/format in {meminfo_path}: {line!r}")
                    avail_kib = float(parts[1])
    except (OSError, ValueError, IndexError) as exc:
        raise RuntimeError(f"failed to read {meminfo_path}: {exc}") from exc
    if (
        total_kib is None
        or avail_kib is None
        or not math.isfinite(total_kib)
        or not math.isfinite(avail_kib)
        or total_kib <= 0.0
        or avail_kib <= 0.0
        or avail_kib > total_kib
    ):
        raise RuntimeError(
            f"invalid MemTotal ({total_kib}) / MemAvailable ({avail_kib}) in {meminfo_path}"
        )
    return total_kib / 1024.0, avail_kib / 1024.0


def check_free_ram_gib(
    min_free_ram_gib: float,
    meminfo_path: pathlib.Path = pathlib.Path("/proc/meminfo"),
) -> Tuple[bool, float, float]:
    total_mib, avail_mib = read_meminfo_mib(meminfo_path)
    total_gib = total_mib / 1024.0
    avail_gib = avail_mib / 1024.0
    return (avail_gib >= min_free_ram_gib), avail_gib, total_gib


def read_cpu_model() -> str:
    try:
        with open("/proc/cpuinfo", "r", encoding="utf-8") as fh:
            for line in fh:
                if line.startswith("model name"):
                    return line.split(":", 1)[1].strip()
    except OSError:
        pass
    return "unknown"


def discover_host_topology() -> HostTopology:
    if not hasattr(os, "sched_getaffinity") or not hasattr(os, "sched_setaffinity"):
        raise RuntimeError("Linux os.sched_getaffinity/sched_setaffinity are required for Mode-B pinning")
    allowed = sorted(os.sched_getaffinity(0))
    if not allowed:
        raise RuntimeError("empty os.sched_getaffinity(0)")

    sys_cpu = pathlib.Path("/sys/devices/system/cpu")
    online_path = sys_cpu / "online"
    try:
        online = parse_cpu_list(online_path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise RuntimeError(f"failed to read {online_path}: {exc}") from exc
    online_set = set(online)

    physical_set: Set[int] = set()
    smt_cpu0: Set[int] = set()
    smt_siblings_map: Dict[int, List[int]] = {}
    l3_groups: Dict[Tuple[int, ...], List[int]] = {}

    for cpu in online:
        sib_path = sys_cpu / f"cpu{cpu}" / "topology" / "thread_siblings_list"
        try:
            raw_sibs = parse_cpu_list(sib_path.read_text(encoding="utf-8"))
        except (OSError, ValueError) as exc:
            raise RuntimeError(f"failed to read {sib_path}: {exc}") from exc
        sibs = sorted(c for c in raw_sibs if c in online_set)
        if not sibs or cpu not in sibs:
            raise RuntimeError(f"invalid thread_siblings_list for cpu{cpu}: {raw_sibs}")
        physical_set.add(sibs[0])
        smt_siblings_map[cpu] = sibs
        if 0 in sibs:
            smt_cpu0.update(sibs)

    validate_smt_siblings_map(online, smt_siblings_map)
    physical = sorted(physical_set)
    if not physical:
        raise RuntimeError("no physical CPUs discovered")
    if 0 in online_set and not smt_cpu0:
        raise RuntimeError("failed to resolve CPU 0 SMT siblings")

    for cpu in physical:
        l3_path = sys_cpu / f"cpu{cpu}" / "cache" / "index3" / "shared_cpu_list"
        if l3_path.exists():
            try:
                shared = tuple(
                    c for c in parse_cpu_list(l3_path.read_text(encoding="utf-8")) if c in physical_set
                )
                if shared:
                    l3_groups[shared] = list(shared)
            except (OSError, ValueError):
                pass

    ccds = [l3_groups[k] for k in sorted(l3_groups.keys())] if l3_groups else [physical]
    mem_total, mem_avail = read_meminfo_mib()
    return HostTopology(
        online_cpus=online,
        allowed_cpus=allowed,
        physical_cpus=physical,
        smt_siblings_of_cpu0=smt_cpu0,
        smt_siblings_map=smt_siblings_map,
        ccds=ccds,
        mem_total_mib=mem_total,
        mem_available_mib=mem_avail,
        cpu_model=read_cpu_model(),
    )


def resolve_affinity_cpus(topo: HostTopology, policy: str, threads: int) -> List[int]:
    if threads < 1:
        raise ValueError(f"threads must be >= 1 (got {threads})")
    phys_no_0 = [c for c in topo.physical_cpus if c not in topo.smt_siblings_of_cpu0]

    if policy == "1t_cpu16":
        if threads != 1:
            raise ValueError(f"1t_cpu16 requires threads=1 (got {threads})")
        if not phys_no_0:
            raise RuntimeError("no non-CPU0 physical cores available for 1t_cpu16")
        return [16] if 16 in phys_no_0 else [phys_no_0[-1]]
    if policy == "mt_no_cpu0":
        if len(phys_no_0) < threads:
            raise RuntimeError(
                f"insufficient non-CPU0 physical cores for {threads}T mt_no_cpu0 "
                f"(have {len(phys_no_0)})"
            )
        return phys_no_0
    if policy == "mt_64t_full":
        if len(topo.physical_cpus) < threads:
            raise RuntimeError(
                f"insufficient physical cores for {threads}T mt_64t_full "
                f"(have {len(topo.physical_cpus)})"
            )
        return list(topo.physical_cpus)
    raise ValueError(f"Unknown affinity policy: {policy}")


def expand_smt_monitored_cpus(
    cpus: Sequence[int],
    smt_siblings_map: Optional[Dict[int, List[int]]],
) -> Tuple[Set[int], Set[int]]:
    """Return (target_cpus, smt_peers) where smt_peers excludes target_cpus."""
    target_set = set(cpus)
    smt_peers: Set[int] = set()
    if smt_siblings_map:
        for c in target_set:
            if c not in smt_siblings_map:
                raise RuntimeError(f"CPU {c} missing from smt_siblings_map")
            for s in smt_siblings_map[c]:
                if s not in target_set:
                    smt_peers.add(s)
    return target_set, smt_peers


def compute_quiet_cpu_stats(
    monitored_cpus: Set[int],
    prev_jiff: Dict[int, Tuple[int, int]],
    cur_jiff: Dict[int, Tuple[int, int]],
    ancestor_ticks_by_cpu: Optional[Dict[int, int]] = None,
) -> Tuple[bool, float, float]:
    """Fail-closed per-CPU & aggregate idle computation across all monitored CPUs.

    Subtracts own-ancestor (e.g. agy/runner) CPU ticks per core before computing idle
    so the orchestrator itself cannot false-positive on an otherwise idle host.
    """
    if not monitored_cpus:
        return False, 0.0, 0.0
    anc_map = ancestor_ticks_by_cpu or {}
    busy_d = 0
    total_d = 0
    min_per_cpu_idle = 100.0
    for c in monitored_cpus:
        if c not in cur_jiff or c not in prev_jiff:
            return False, 0.0, 0.0
        bd = cur_jiff[c][0] - prev_jiff[c][0]
        ad = cur_jiff[c][1] - prev_jiff[c][1]
        if ad <= 0 or bd < 0 or bd > ad:
            return False, 0.0, 0.0
        anc_c = max(0, int(anc_map.get(c, 0)))
        adj_bd = bd - min(bd, anc_c)
        per_cpu_idle = 100.0 * (1.0 - (float(adj_bd) / float(ad)))
        if per_cpu_idle < min_per_cpu_idle:
            min_per_cpu_idle = per_cpu_idle
        busy_d += adj_bd
        total_d += ad
    agg_idle = 100.0 * (1.0 - (float(busy_d) / float(total_d))) if total_d > 0 else 0.0
    return True, agg_idle, min_per_cpu_idle


def read_loadavg_1m() -> float:
    with open("/proc/loadavg", "r", encoding="utf-8") as fh:
        val = float(fh.read().split()[0])
    if not math.isfinite(val) or val < 0.0:
        raise RuntimeError(f"invalid /proc/loadavg value: {val}")
    return val


PF_KTHREAD = 0x00200000


def read_proc_text_lossy(path: pathlib.Path) -> str:
    return path.read_bytes().decode("latin-1")


def parse_proc_stat_line(raw: str) -> Optional[Tuple[int, str, str, int, int, int, int]]:
    """Parse /proc/<pid>/stat with strict semantic bounds ([SC0-R2-P1-8])."""
    lp = raw.find("(")
    rp = raw.rfind(")")
    if lp < 0 or rp <= lp:
        return None
    try:
        pid = int(raw[:lp].strip())
        comm = raw[lp + 1 : rp]
        after = raw[rp + 2 :].split()
        if len(after) < 37:
            return None
        state = after[0]
        flags = int(after[6])
        utime = int(after[11])
        stime = int(after[12])
        processor = int(after[36])
        if pid <= 0 or flags < 0 or utime < 0 or stime < 0 or processor < 0:
            return None
        return pid, comm, state, flags, utime, stime, processor
    except (ValueError, IndexError):
        return None


def read_system_cpu_jiffies() -> Dict[int, Tuple[int, int]]:
    out: Dict[int, Tuple[int, int]] = {}
    with open("/proc/stat", "r", encoding="utf-8") as fh:
        for line in fh:
            if not line.startswith("cpu"):
                continue
            parts = line.split()
            tag = parts[0]
            if tag == "cpu" or not tag[3:].isdigit():
                continue
            cpu_id = int(tag[3:])
            vals = [int(x) for x in parts[1:]]
            if len(vals) < 4 or any(v < 0 for v in vals):
                raise RuntimeError(f"malformed /proc/stat line for {tag}")
            idle = vals[3] + (vals[4] if len(vals) > 4 else 0)
            busy = vals[0] + vals[1] + vals[2]
            if len(vals) > 5:
                busy += vals[5]
            if len(vals) > 6:
                busy += vals[6]
            if len(vals) > 7:
                busy += vals[7]
            out[cpu_id] = (busy, busy + idle)
    return out


def own_ancestor_pids() -> Set[int]:
    ancestors: Set[int] = set()
    cur = os.getpid()
    while cur > 1 and cur not in ancestors:
        ancestors.add(cur)
        try:
            raw = read_proc_text_lossy(pathlib.Path(f"/proc/{cur}/stat"))
            rp = raw.rfind(")")
            if rp < 0:
                break
            cur = int(raw[rp + 2 :].split()[1])
        except (OSError, ValueError, IndexError):
            break
    return ancestors


def snapshot_all_tasks(exclude_pids: Set[int]) -> Dict[Tuple[int, int], Tuple[str, int, int]]:
    snap: Dict[Tuple[int, int], Tuple[str, int, int]] = {}
    proc_root = pathlib.Path("/proc")
    try:
        entries = os.listdir(proc_root)
    except OSError as exc:
        raise RuntimeError(f"failed to list /proc: {exc}") from exc
    for name in entries:
        if not name.isdigit():
            continue
        pid = int(name)
        if pid in exclude_pids:
            continue
        task_dir = proc_root / name / "task"
        try:
            tids = os.listdir(task_dir)
        except (FileNotFoundError, ProcessLookupError):
            continue
        except OSError as exc:
            raise RuntimeError(f"failed to list {task_dir}: {exc}") from exc
        for tname in tids:
            if not tname.isdigit():
                continue
            tid = int(tname)
            stat_path = task_dir / tname / "stat"
            try:
                raw = read_proc_text_lossy(stat_path)
            except (FileNotFoundError, ProcessLookupError):
                continue
            except OSError as exc:
                raise RuntimeError(f"failed to read {stat_path}: {exc}") from exc
            parsed = parse_proc_stat_line(raw)
            if parsed is None:
                raise RuntimeError(f"malformed proc stat line in {stat_path}")
            parsed_pid, comm, state, flags, ut, st, cpu = parsed
            if parsed_pid != tid:
                raise RuntimeError(f"stat pid mismatch in {stat_path}: parsed {parsed_pid} != tid {tid}")
            if state == "Z" or (flags & PF_KTHREAD) != 0:
                continue
            snap[(pid, tid)] = (comm, ut + st, cpu)
    return snap


def detect_external_compute_processes(exclude_pids: Set[int]) -> List[str]:
    found: List[str] = []
    proc_root = pathlib.Path("/proc")
    try:
        entries = os.listdir(proc_root)
    except OSError as exc:
        raise RuntimeError(f"failed to list /proc: {exc}") from exc
    for name in entries:
        if not name.isdigit():
            continue
        pid = int(name)
        if pid in exclude_pids:
            continue
        stat_path = proc_root / name / "stat"
        try:
            parsed = parse_proc_stat_line(read_proc_text_lossy(stat_path))
            if parsed is None:
                raise RuntimeError(f"malformed proc stat line in {stat_path}")
            parsed_pid, _, state, flags, _, _, _ = parsed
            if parsed_pid != pid:
                raise RuntimeError(f"stat pid mismatch in {stat_path}: parsed {parsed_pid} != pid {pid}")
            if state == "Z" or (flags & PF_KTHREAD) != 0:
                continue
            comm = read_proc_text_lossy(proc_root / name / "comm").strip()
            cmdline_raw = b""
            try:
                cmdline_raw = (proc_root / name / "cmdline").read_bytes()
            except (FileNotFoundError, ProcessLookupError):
                pass
        except (FileNotFoundError, ProcessLookupError):
            continue
        except OSError as exc:
            raise RuntimeError(f"failed to inspect /proc/{pid}: {exc}") from exc
        if is_compute_process_identity(comm, cmdline_raw):
            found.append(f"{comm}({pid})")
    return sorted(found)


def snapshot_tasks_for_pids(include_pids: Set[int]) -> Dict[Tuple[int, int], Tuple[str, int, int]]:
    """Snapshot live non-zombie non-kthread tasks for a specific set of PIDs (e.g. own ancestors)."""
    snap: Dict[Tuple[int, int], Tuple[str, int, int]] = {}
    proc_root = pathlib.Path("/proc")
    for pid in include_pids:
        task_dir = proc_root / str(pid) / "task"
        try:
            tids = os.listdir(task_dir)
        except (FileNotFoundError, ProcessLookupError):
            continue
        except OSError as exc:
            raise RuntimeError(f"failed to list {task_dir}: {exc}") from exc
        for tname in tids:
            if not tname.isdigit():
                continue
            tid = int(tname)
            stat_path = task_dir / tname / "stat"
            try:
                raw = read_proc_text_lossy(stat_path)
            except (FileNotFoundError, ProcessLookupError):
                continue
            except OSError as exc:
                raise RuntimeError(f"failed to read {stat_path}: {exc}") from exc
            parsed = parse_proc_stat_line(raw)
            if parsed is None:
                raise RuntimeError(f"malformed proc stat line in {stat_path}")
            parsed_pid, comm, state, flags, ut, st, cpu = parsed
            if parsed_pid != tid:
                raise RuntimeError(f"stat pid mismatch in {stat_path}: parsed {parsed_pid} != tid {tid}")
            if state == "Z" or (flags & PF_KTHREAD) != 0:
                continue
            snap[(pid, tid)] = (comm, ut + st, cpu)
    return snap


def compute_task_ticks_by_cpu(
    tasks_before: Dict[Tuple[int, int], Tuple[str, int, int]],
    tasks_after: Dict[Tuple[int, int], Tuple[str, int, int]],
    filter_cpus: Optional[Set[int]] = None,
) -> Tuple[Dict[int, int], Dict[str, int], int]:
    ticks_by_cpu: Dict[int, int] = {}
    culprits: Dict[str, int] = {}
    total_delta = 0
    for key, (comm, ticks, cpu) in tasks_after.items():
        if filter_cpus is not None and cpu not in filter_cpus:
            continue
        prev = tasks_before.get(key)
        dt = (ticks - prev[1]) if prev is not None else ticks
        if dt > 0:
            ticks_by_cpu[cpu] = ticks_by_cpu.get(cpu, 0) + dt
            culprits[comm] = culprits.get(comm, 0) + dt
            total_delta += dt
    return ticks_by_cpu, culprits, total_delta


def evaluate_quiet_sample(
    monitored_cpus: Set[int],
    now_load: float,
    loadavg_max: float,
    ram_ok: bool,
    ext_compute: Sequence[str],
    prev_jiff: Dict[int, Tuple[int, int]],
    cur_jiff: Dict[int, Tuple[int, int]],
    prev_ext_tasks: Dict[Tuple[int, int], Tuple[str, int, int]],
    cur_ext_tasks: Dict[Tuple[int, int], Tuple[str, int, int]],
    prev_anc_tasks: Dict[Tuple[int, int], Tuple[str, int, int]],
    cur_anc_tasks: Dict[Tuple[int, int], Tuple[str, int, int]],
    min_idle_pct: float = 97.0,
    min_per_cpu_idle_threshold: float = 95.0,
    max_ext_task_pct: float = 5.0,
    check_loadavg: bool = True,
) -> Dict[str, Any]:
    """Evaluate one 1-second quiet-host sample with ancestor credit & Linux HZ=100 tolerance."""
    anc_by_cpu, _, anc_ticks_delta = compute_task_ticks_by_cpu(prev_anc_tasks, cur_anc_tasks)
    ext_by_cpu, ext_culprits, ext_ticks_delta = compute_task_ticks_by_cpu(
        prev_ext_tasks, cur_ext_tasks, filter_cpus=monitored_cpus
    )
    all_cpus_valid, idle_pct, min_per_cpu_idle_pct = compute_quiet_cpu_stats(
        monitored_cpus, prev_jiff, cur_jiff, ancestor_ticks_by_cpu=anc_by_cpu
    )
    max_per_cpu_ext_task_pct = 0.0
    for c, ext_t in ext_by_cpu.items():
        if c in cur_jiff and c in prev_jiff:
            ad = cur_jiff[c][1] - prev_jiff[c][1]
        else:
            ad = 0
        pct = (100.0 * float(ext_t) / float(ad)) if ad > 0 else 100.0
        if pct > max_per_cpu_ext_task_pct:
            max_per_cpu_ext_task_pct = pct

    boundary_clean = (((not check_loadavg) or (now_load <= loadavg_max)) and len(ext_compute) == 0 and ram_ok)
    interval_clean = (
        all_cpus_valid
        and boundary_clean
        and idle_pct >= min_idle_pct
        and min_per_cpu_idle_pct >= min_per_cpu_idle_threshold
        and max_per_cpu_ext_task_pct <= max_ext_task_pct
    )
    return {
        "all_cpus_valid": all_cpus_valid,
        "boundary_clean": boundary_clean,
        "interval_clean": interval_clean,
        "idle_pct": idle_pct,
        "min_per_cpu_idle_pct": min_per_cpu_idle_pct,
        "max_per_cpu_ext_task_pct": max_per_cpu_ext_task_pct,
        "ext_ticks_delta": ext_ticks_delta,
        "anc_ticks_delta": anc_ticks_delta,
        "ext_culprits": ext_culprits,
    }


def wait_for_quiet_host(
    target_cpus: Sequence[int],
    loadavg_max: float,
    quiet_seconds: int,
    timeout_seconds: int,
    min_idle_pct: float = 97.0,
    min_per_cpu_idle_threshold: float = 95.0,
    max_ext_task_pct: float = 5.0,
    min_free_ram_gib: float = 4.0,
    smt_siblings_map: Optional[Dict[int, List[int]]] = None,
    online_cpus: Optional[Sequence[int]] = None,
    check_loadavg: bool = True,
) -> Dict[str, Any]:
    exclude = own_ancestor_pids()
    orig_aff: Optional[Set[int]] = None
    if online_cpus and 64 in set(online_cpus) and hasattr(os, "sched_getaffinity") and hasattr(os, "sched_setaffinity"):
        cur_aff = set(os.sched_getaffinity(0))
        if 64 in cur_aff and len(cur_aff) > 1:
            orig_aff = cur_aff
            os.sched_setaffinity(0, {64})

    try:
        try:
            target_set, smt_peers = expand_smt_monitored_cpus(target_cpus, smt_siblings_map)
            monitored_cpus = target_set | smt_peers
            t_start = time.monotonic()
            init_load = read_loadavg_1m()
            init_ext_compute = detect_external_compute_processes(exclude)
            init_ram_ok, _init_avail_gib, _ = check_free_ram_gib(min_free_ram_gib)
            prev_jiff = read_system_cpu_jiffies()
            prev_tasks = snapshot_all_tasks(exclude)
            prev_anc = snapshot_tasks_for_pids(exclude)
        except (OSError, RuntimeError, ValueError, IndexError) as exc:
            return {
                "passed": False,
                "error": str(exc),
                "quiet_seconds_achieved": 0.0,
                "final_loadavg_1m": -1.0,
                "final_idle_pct": 0.0,
                "final_min_per_cpu_idle_pct": 0.0,
                "final_avail_ram_gib": 0.0,
                "wait_elapsed_s": 0.0,
                "recent_samples": [],
            }

        prev_boundary_clean = (
            ((not check_loadavg) or (init_load <= loadavg_max)) and len(init_ext_compute) == 0 and init_ram_ok
        )
        quiet_streak_start: Optional[float] = t_start if prev_boundary_clean else None
        streak_samples = 0
        samples: List[Dict[str, Any]] = []

        while True:
            time.sleep(1.0)
            try:
                now_load = read_loadavg_1m()
                ram_ok, avail_gib, _ = check_free_ram_gib(min_free_ram_gib)
                cur_jiff = read_system_cpu_jiffies()
                cur_tasks = snapshot_all_tasks(exclude)
                cur_anc = snapshot_tasks_for_pids(exclude)
                ext_compute = detect_external_compute_processes(exclude)
            except (OSError, RuntimeError, ValueError, IndexError) as exc:
                err_mono = time.monotonic()
                return {
                    "passed": False,
                    "error": str(exc),
                    "quiet_seconds_achieved": round(
                        (err_mono - quiet_streak_start) if quiet_streak_start is not None else 0.0, 2
                    ),
                    "final_loadavg_1m": -1.0,
                    "final_idle_pct": 0.0,
                    "final_min_per_cpu_idle_pct": 0.0,
                    "final_avail_ram_gib": 0.0,
                    "wait_elapsed_s": round(err_mono - t_start, 2),
                    "recent_samples": samples[-10:],
                }

            now_mono = time.monotonic()
            qev = evaluate_quiet_sample(
                monitored_cpus=monitored_cpus,
                now_load=now_load,
                loadavg_max=loadavg_max,
                ram_ok=ram_ok,
                ext_compute=ext_compute,
                prev_jiff=prev_jiff,
                cur_jiff=cur_jiff,
                prev_ext_tasks=prev_tasks,
                cur_ext_tasks=cur_tasks,
                prev_anc_tasks=prev_anc,
                cur_anc_tasks=cur_anc,
                min_idle_pct=min_idle_pct,
                min_per_cpu_idle_threshold=min_per_cpu_idle_threshold,
                max_ext_task_pct=max_ext_task_pct,
                check_loadavg=check_loadavg,
            )

            boundary_clean = qev["boundary_clean"]
            interval_clean = qev["interval_clean"]
            idle_pct = qev["idle_pct"]
            min_per_cpu_idle_pct = qev["min_per_cpu_idle_pct"]

            if interval_clean and prev_boundary_clean:
                if quiet_streak_start is None:
                    quiet_streak_start = now_mono
                streak_samples += 1
            elif boundary_clean:
                quiet_streak_start = now_mono
                streak_samples = 0
            else:
                quiet_streak_start = None
                streak_samples = 0

            prev_boundary_clean = boundary_clean
            quiet_elapsed_s = (now_mono - quiet_streak_start) if quiet_streak_start is not None else 0.0
            total_elapsed_s = now_mono - t_start
            samples.append(
                {
                    "elapsed_s": round(total_elapsed_s, 2),
                    "loadavg_1m": round(now_load, 4),
                    "avail_ram_gib": round(avail_gib, 2),
                    "idle_pct": round(idle_pct, 2),
                    "min_per_cpu_idle_pct": round(min_per_cpu_idle_pct, 2),
                    "max_per_cpu_ext_task_pct": round(qev["max_per_cpu_ext_task_pct"], 2),
                    "all_cpus_valid": qev["all_cpus_valid"],
                    "ext_compute": ext_compute,
                    "ext_ticks_delta": qev["ext_ticks_delta"],
                    "anc_ticks_delta": qev["anc_ticks_delta"],
                    "quiet_elapsed_s": round(quiet_elapsed_s, 2),
                    "streak_samples": streak_samples,
                }
            )
            prev_jiff = cur_jiff
            prev_tasks = cur_tasks
            prev_anc = cur_anc

            # Re-read monotonic clock right before deadline check!
            check_elapsed_s = time.monotonic() - t_start
            if check_elapsed_s > float(timeout_seconds):
                return {
                    "passed": False,
                    "error": f"preflight deadline exceeded ({check_elapsed_s:.2f}s > {timeout_seconds}s)",
                    "quiet_seconds_achieved": round(quiet_elapsed_s, 2),
                    "final_loadavg_1m": round(now_load, 4),
                    "final_idle_pct": round(idle_pct, 2),
                    "final_min_per_cpu_idle_pct": round(min_per_cpu_idle_pct, 2),
                    "final_avail_ram_gib": round(avail_gib, 2),
                    "wait_elapsed_s": round(check_elapsed_s, 2),
                    "recent_samples": samples[-10:],
                }
            if streak_samples >= quiet_seconds and quiet_elapsed_s >= float(quiet_seconds):
                return {
                    "passed": True,
                    "quiet_seconds_achieved": round(quiet_elapsed_s, 2),
                    "final_loadavg_1m": round(now_load, 4),
                    "final_idle_pct": round(idle_pct, 2),
                    "final_min_per_cpu_idle_pct": round(min_per_cpu_idle_pct, 2),
                    "final_avail_ram_gib": round(avail_gib, 2),
                    "wait_elapsed_s": round(check_elapsed_s, 2),
                    "recent_samples": samples[-5:],
                }
    finally:
        if orig_aff is not None:
            os.sched_setaffinity(0, orig_aff)


def evaluate_contamination(
    pinned_cpus: Sequence[int],
    observed_cpus: Set[int],
    observed_affinity: Optional[List[int]],
    jiff_before: Dict[int, Tuple[int, int]],
    jiff_after: Dict[int, Tuple[int, int]],
    ext_tasks_before: Dict[Tuple[int, int], Tuple[str, int, int]],
    ext_tasks_after: Dict[Tuple[int, int], Tuple[str, int, int]],
    bench_ticks_rusage: float,
    contamination_max_pct: float,
    smt_siblings_map: Optional[Dict[int, List[int]]] = None,
    require_affinity_check: bool = False,
    require_observed_cpus: bool = False,
    affinity_seen_mismatch: bool = False,
    monitor_error: Optional[str] = None,
    ancestor_ticks_by_cpu: Optional[Dict[int, int]] = None,
) -> Dict[str, Any]:
    pinned_sorted = sorted(set(pinned_cpus))
    pinned_set = set(pinned_sorted)
    try:
        target_cpus, smt_peers = expand_smt_monitored_cpus(
            pinned_set | set(observed_cpus), smt_siblings_map
        )
    except RuntimeError as exc:
        target_cpus = pinned_set | set(observed_cpus)
        smt_peers = set()
        if monitor_error is None:
            monitor_error = str(exc)
    monitored_cpus = target_cpus | smt_peers

    cpu_busy_d: Dict[int, int] = {}
    cpu_all_d: Dict[int, int] = {}
    total_busy_d = 0
    total_all_d = 0
    incomplete_cpu_counters = len(monitored_cpus) == 0
    for c in monitored_cpus:
        if c not in jiff_after or c not in jiff_before:
            incomplete_cpu_counters = True
            continue
        bd = jiff_after[c][0] - jiff_before[c][0]
        ad = jiff_after[c][1] - jiff_before[c][1]
        if ad <= 0 or bd < 0 or bd > ad:
            incomplete_cpu_counters = True
            continue
        cpu_busy_d[c] = bd
        cpu_all_d[c] = ad
        if c in target_cpus:
            total_busy_d += bd
            total_all_d += ad

    zero_tick_sample = incomplete_cpu_counters or (total_all_d == 0) or (len(target_cpus) == 0)

    ext_ticks_by_cpu, ext_culprits, _ = compute_task_ticks_by_cpu(
        ext_tasks_before, ext_tasks_after, filter_cpus=monitored_cpus
    )

    max_per_cpu_ext_task_pct = 0.0
    worst_ext_cpu: Optional[int] = None
    for c, ext_t in ext_ticks_by_cpu.items():
        ad = cpu_all_d.get(c, 0)
        pct = (100.0 * float(ext_t) / float(ad)) if ad > 0 else 100.0
        if pct > max_per_cpu_ext_task_pct:
            max_per_cpu_ext_task_pct = pct
            worst_ext_cpu = c

    # Keep 1T (CPU 16 + SMT 80) 100% strict; credit ancestor ticks ONLY on multi-core MT runs!
    is_mt = len(target_cpus) > 1
    anc_map = (ancestor_ticks_by_cpu or {}) if is_mt else {}

    if not zero_tick_sample:
        ancestor_target_ticks = sum(
            min(cpu_busy_d[c], max(0, int(anc_map.get(c, 0)))) for c in target_cpus
        )
        min_target_core_all_d = min(cpu_all_d[c] for c in target_cpus)
        # Allow 1.0 tick of Linux HZ=100 /proc/stat-vs-rusage jiffy quantization on short runs (< 1s)
        # ONLY when zero external task ticks were observed!
        quant_credit = (
            (1.0 + 0.08 * float(len(target_cpus) - 1))
            if (max_per_cpu_ext_task_pct == 0.0 and min_target_core_all_d < 100)
            else 0.0
        )
        total_ext_busy = max(
            0.0,
            float(total_busy_d) - bench_ticks_rusage - float(ancestor_target_ticks) - quant_credit,
        )
        procstat_ext_pct = 100.0 * total_ext_busy / float(total_all_d)
        procstat_single_core_bound_pct = 100.0 * total_ext_busy / float(min_target_core_all_d)
    else:
        procstat_ext_pct = 100.0
        procstat_single_core_bound_pct = 100.0

    # Restrict max_unobserved_cpu_busy_pct to 1T so 63T/64T worker scheduling isn't mislabeled as external load!
    max_unobserved_cpu_busy_pct = 0.0
    if observed_cpus and len(pinned_set) == 1:
        for c in pinned_set - observed_cpus:
            ad = cpu_all_d.get(c, 0)
            if ad > 0:
                pct = 100.0 * float(cpu_busy_d.get(c, 0)) / float(ad)
                if pct > max_unobserved_cpu_busy_pct:
                    max_unobserved_cpu_busy_pct = pct

    max_smt_sibling_busy_pct = 0.0
    for c in smt_peers:
        ad = cpu_all_d.get(c, 0)
        if ad > 0:
            raw_bd = cpu_busy_d.get(c, 0)
            adj_bd = raw_bd - min(raw_bd, max(0, int(anc_map.get(c, 0))))
            pct = 100.0 * float(adj_bd) / float(ad)
        else:
            pct = 100.0
        if pct > max_smt_sibling_busy_pct:
            max_smt_sibling_busy_pct = pct
            if pct > max_per_cpu_ext_task_pct:
                worst_ext_cpu = c

    external_core_util_pct = max(
        procstat_ext_pct,
        procstat_single_core_bound_pct,
        max_per_cpu_ext_task_pct,
        max_unobserved_cpu_busy_pct,
        max_smt_sibling_busy_pct,
    )
    is_mt_run = len(pinned_sorted) > 1
    affinity_violation = sorted(set(observed_cpus) - pinned_set)
    affinity_unobserved = bool(require_affinity_check and observed_affinity is None)
    if observed_affinity is None:
        obs_aff_mismatch = False
    elif is_mt_run:
        # MT pools (e.g. bench_rateless --placement compact on 63T/64T) intentionally pin
        # individual worker threads to distinct CPUs strictly inside pinned_set.
        obs_aff_mismatch = (len(observed_affinity) == 0) or (
            not set(observed_affinity).issubset(pinned_set)
        )
    else:
        obs_aff_mismatch = sorted(observed_affinity) != pinned_sorted
    affinity_mask_mismatch = bool(affinity_seen_mismatch or obs_aff_mismatch)
    observed_cpus_empty = bool(require_observed_cpus and len(observed_cpus) == 0)
    contaminated = (
        zero_tick_sample
        or (external_core_util_pct > contamination_max_pct)
        or (len(affinity_violation) > 0)
        or affinity_unobserved
        or affinity_mask_mismatch
        or observed_cpus_empty
        or (monitor_error is not None)
    )
    return {
        "target_cpu_total_ticks": total_all_d,
        "target_cpu_busy_ticks": total_busy_d,
        "incomplete_cpu_counters": incomplete_cpu_counters,
        "zero_tick_sample": zero_tick_sample,
        "procstat_ext_util_pct": round(procstat_ext_pct, 3),
        "procstat_single_core_bound_pct": round(procstat_single_core_bound_pct, 3),
        "max_per_cpu_ext_task_pct": round(max_per_cpu_ext_task_pct, 3),
        "max_unobserved_cpu_busy_pct": round(max_unobserved_cpu_busy_pct, 3),
        "max_smt_sibling_busy_pct": round(max_smt_sibling_busy_pct, 3),
        "worst_ext_cpu": worst_ext_cpu,
        "external_core_util_pct": round(external_core_util_pct, 3),
        "external_culprits": ext_culprits,
        "affinity_violation_cpus": affinity_violation,
        "affinity_unobserved": affinity_unobserved,
        "affinity_mask_mismatch": affinity_mask_mismatch,
        "observed_cpus_empty": observed_cpus_empty,
        "monitor_error": monitor_error,
        "contaminated": contaminated,
    }


def run_monitored_command(
    cmd: List[str],
    pinned_cpus: List[int],
    contamination_max_pct: float,
    poll_interval_s: float = 0.010,
    smt_siblings_map: Optional[Dict[int, List[int]]] = None,
    online_cpus: Optional[Sequence[int]] = None,
    case_timeout_seconds: float = 600.0,
) -> Dict[str, Any]:
    if not hasattr(os, "sched_getaffinity") or not hasattr(os, "sched_setaffinity"):
        raise RuntimeError("Linux os.sched_getaffinity/sched_setaffinity are required")
    clk_tck = float(os.sysconf("SC_CLK_TCK"))
    pinned_sorted = sorted(set(pinned_cpus))
    pinned_set = set(pinned_sorted)
    is_mt_run = len(pinned_sorted) > 1
    exclude_base = own_ancestor_pids()

    target_set, smt_peers = expand_smt_monitored_cpus(pinned_sorted, smt_siblings_map)
    monitored_cpus = target_set | smt_peers

    # [SC0-R2-P1-7] Pin parent monitor OFF monitored CPUs whenever monitored < online (prefer CPU 64, SMT of CPU 0)
    orig_parent_aff: Optional[Set[int]] = None
    if online_cpus:
        online_set = set(online_cpus)
        if len(monitored_cpus) < len(online_set):
            off_cpus = sorted(online_set - monitored_cpus)
            if not off_cpus:
                raise RuntimeError("empty off-target CPU set for parent monitor pinning")
            monitor_cpu = 64 if 64 in off_cpus else off_cpus[0]
            orig_parent_aff = set(os.sched_getaffinity(0))
            os.sched_setaffinity(0, {monitor_cpu})

    try:
        jiff_before = read_system_cpu_jiffies()
        ext_tasks_before = snapshot_all_tasks(exclude_base)
        anc_tasks_before = snapshot_tasks_for_pids(exclude_base)

        def _apply_affinity() -> None:
            if pinned_cpus:
                os.sched_setaffinity(0, pinned_set)

        with tempfile.TemporaryFile(mode="w+b") as out_f, tempfile.TemporaryFile(mode="w+b") as err_f:
            t0 = time.monotonic()
            proc = subprocess.Popen(cmd, stdout=out_f, stderr=err_f, preexec_fn=_apply_affinity)
            child_pid = proc.pid
            observed_cpus: Set[int] = set()
            observed_affinity: Optional[List[int]] = None
            affinity_seen_mismatch = False
            monitor_error: Optional[str] = None
            timed_out = False
            tid_ticks: Dict[int, int] = {}
            poll_count = 0
            status = 0
            rusage = None
            try:
                while True:
                    task_dir = pathlib.Path(f"/proc/{child_pid}/task")
                    try:
                        cur_aff = sorted(os.sched_getaffinity(child_pid))
                        observed_affinity = cur_aff
                        if is_mt_run:
                            if not cur_aff or not set(cur_aff).issubset(pinned_set):
                                affinity_seen_mismatch = True
                        elif cur_aff != pinned_sorted:
                            affinity_seen_mismatch = True
                    except (ProcessLookupError, FileNotFoundError):
                        pass
                    except OSError as exc:
                        if monitor_error is None:
                            monitor_error = f"sched_getaffinity(pid) failed: {exc}"
                    try:
                        tids = os.listdir(task_dir)
                    except (FileNotFoundError, ProcessLookupError):
                        tids = []
                    except OSError as exc:
                        tids = []
                        if monitor_error is None:
                            monitor_error = f"failed to list {task_dir}: {exc}"
                    for tname in tids:
                        if not tname.isdigit():
                            continue
                        tid = int(tname)
                        try:
                            tid_aff = sorted(os.sched_getaffinity(tid))
                            if observed_affinity is None:
                                observed_affinity = tid_aff
                            if is_mt_run:
                                if not tid_aff or not set(tid_aff).issubset(pinned_set):
                                    affinity_seen_mismatch = True
                            elif tid_aff != pinned_sorted:
                                affinity_seen_mismatch = True
                        except (ProcessLookupError, FileNotFoundError):
                            pass
                        except OSError as exc:
                            if monitor_error is None:
                                monitor_error = f"sched_getaffinity(tid={tid}) failed: {exc}"
                        try:
                            raw = read_proc_text_lossy(task_dir / tname / "stat")
                        except (FileNotFoundError, ProcessLookupError):
                            continue
                        except OSError as exc:
                            if monitor_error is None:
                                monitor_error = f"failed to read {task_dir / tname / 'stat'}: {exc}"
                            continue
                        parsed = parse_proc_stat_line(raw)
                        if parsed is None:
                            if monitor_error is None:
                                monitor_error = f"malformed /proc/{child_pid}/task/{tid}/stat"
                            continue
                        parsed_pid, _comm, _state, _flags, ut, st, cpu = parsed
                        if parsed_pid != tid:
                            if monitor_error is None:
                                monitor_error = f"stat pid mismatch ({parsed_pid} != {tid})"
                            continue
                        observed_cpus.add(cpu)
                        if ut + st > tid_ticks.get(tid, 0):
                            tid_ticks[tid] = ut + st
                    poll_count += 1
                    wpid, status, rusage = os.wait4(child_pid, os.WNOHANG)
                    if wpid == child_pid:
                        break
                    if (time.monotonic() - t0) > case_timeout_seconds:
                        timed_out = True
                        monitor_error = f"case timed out after {case_timeout_seconds:.1f}s"
                        proc.kill()
                        _, status, rusage = os.wait4(child_pid, 0)
                        break
                    time.sleep(poll_interval_s)
            except BaseException:
                try:
                    proc.kill()
                    os.wait4(child_pid, 0)
                    proc.returncode = -9
                except OSError:
                    pass
                raise

            wall_s = time.monotonic() - t0
            # [SC0-R2-P1-9] Also catch timeout if child exited on the same poll after exceeding budget!
            if not timed_out and wall_s > case_timeout_seconds:
                timed_out = True
                if monitor_error is None:
                    monitor_error = f"case exceeded timeout ({wall_s:.2f}s > {case_timeout_seconds:.1f}s)"

            jiff_after = read_system_cpu_jiffies()
            ext_tasks_after = snapshot_all_tasks(exclude_base | {child_pid})
            anc_tasks_after = snapshot_tasks_for_pids(exclude_base)
            out_f.seek(0)
            err_f.seek(0)
            stdout_text = out_f.read().decode("utf-8", errors="replace")
            stderr_text = err_f.read().decode("utf-8", errors="replace")
    finally:
        # [SC0-R2-P1-7] Never silently swallow parent affinity restoration failure!
        if orig_parent_aff is not None:
            os.sched_setaffinity(0, orig_parent_aff)

    if timed_out:
        returncode = -9
    elif os.WIFEXITED(status):
        returncode = os.WEXITSTATUS(status)
    elif os.WIFSIGNALED(status):
        returncode = -os.WTERMSIG(status)
    else:
        returncode = 1
    proc.returncode = returncode

    bench_cpu_s = (rusage.ru_utime + rusage.ru_stime) if rusage is not None else 0.0
    bench_ticks_rusage = bench_cpu_s * clk_tck
    anc_ticks_by_cpu, _, _ = compute_task_ticks_by_cpu(anc_tasks_before, anc_tasks_after)
    contam = evaluate_contamination(
        pinned_cpus=pinned_cpus,
        observed_cpus=observed_cpus,
        observed_affinity=observed_affinity,
        jiff_before=jiff_before,
        jiff_after=jiff_after,
        ext_tasks_before=ext_tasks_before,
        ext_tasks_after=ext_tasks_after,
        bench_ticks_rusage=bench_ticks_rusage,
        contamination_max_pct=contamination_max_pct,
        smt_siblings_map=smt_siblings_map,
        require_affinity_check=True,
        require_observed_cpus=(returncode == 0),
        affinity_seen_mismatch=affinity_seen_mismatch,
        monitor_error=monitor_error,
        ancestor_ticks_by_cpu=anc_ticks_by_cpu,
    )
    return {
        "returncode": returncode,
        "timed_out": timed_out,
        "wall_s": round(wall_s, 4),
        "peak_rss_kib": int(rusage.ru_maxrss) if rusage is not None else 0,
        "bench_cpu_s": round(bench_cpu_s, 4),
        "poll_count": poll_count,
        "pinned_cpus": format_cpu_list(pinned_cpus),
        "observed_affinity": format_cpu_list(observed_affinity or []),
        "observed_cpus": format_cpu_list(sorted(observed_cpus)),
        "stdout": stdout_text,
        "stderr": stderr_text,
        **contam,
    }


# ---------------------------------------------------------------------------
# Strict bench_serval_v2 Output Parser & Cross-Field Validator ([SC0-P0-4], [SC0-R2-P0-3], [SC0-R2-P1-5])
# ---------------------------------------------------------------------------

REQUIRED_V2_SCHEMA: Dict[str, Dict[str, str]] = {
    "m2": {
        "suite": "str",
        "isa": "str",
        "W": "int",
        "S": "int",
        "loss": "int",
        "reorder": "int",
        "reorder_inversions": "int",
        "enc_ws": "int",
        "dec_ws": "int",
        "lost": "int",
        "lost_recovered": "int",
        "lost_unrecovered": "int",
        "popped": "int",
        "add_src_n": "int",
        "add_rep_n": "int",
        "pop_n": "int",
        "add_src_p10_ns": "float_or_na",
        "add_src_p50_ns": "float_or_na",
        "add_src_p90_ns": "float_or_na",
        "add_src_p99_ns": "float_or_na",
        "add_rep_p10_ns": "float_or_na",
        "add_rep_p50_ns": "float_or_na",
        "add_rep_p90_ns": "float_or_na",
        "add_rep_p99_ns": "float_or_na",
        "pop_p50_ns": "float_or_na",
        "pop_p99_ns": "float_or_na",
        "dec_gbs": "float",
        "verified": "int",
    },
    "r4": {
        "suite": "str",
        "isa": "str",
        "law": "str",
        "W": "int",
        "S": "int",
        "cadence": "int",
        "rollovers_req": "int",
        "rollovers_done": "int",
        "enc_ws": "int",
        "emits": "int",
        "add_total": "int",
        "late_rx_n": "int",
        "add_p50_ns": "float",
        "add_p99_ns": "float",
        "add_mean_ns": "float",
        "copy_p50_ns": "float",
        "copy_mean_ns": "float",
        "add_minus_copy_p50_ns": "float",
        "emit_p50_ns": "float",
        "emit_p90_ns": "float",
        "emit_p99_ns": "float",
        "emit_max_ns": "float",
        "emit_mean_ns": "float",
        "combined_ns": "float",
        "late_rx_p50_ns": "float",
        "late_rx_p99_ns": "float",
        "verified": "int",
    },
    "t32": {
        "suite": "str",
        "isa": "str",
        "W": "int",
        "S": "int",
        "burst": "int",
        "enc_ws": "int",
        "dec_ws": "int",
        "emits": "int",
        "t32_wire_bytes_emitted": "int",
        "len_mix_mask": "hex_int",
        "add_p50_ns": "float",
        "add_p99_ns": "float",
        "emit_p10_ns": "float",
        "emit_p50_ns": "float",
        "emit_p90_ns": "float",
        "emit_p99_ns": "float",
        "emit_max_ns": "float",
        "dec_rep_p50_ns": "float",
        "dec_rep_p99_ns": "float",
        "pop_p50_ns": "float",
        "verified": "int",
    },
    "pc": {
        "suite": "str",
        "isa": "str",
        "K": "int",
        "S": "int",
        "g": "int",
        "loss": "int",
        "ovh": "int",
        "lost_cnt": "int",
        "enc_rep_cnt": "int",
        "ws_bytes": "int",
        "logical_ram_bytes": "int",
        "padded_ram_bytes": "int",
        "ram_ratio": "float",
        "enc_p50_us": "float",
        "enc_p99_us": "float",
        "enc_gbs": "float",
        "dec_p10_us": "float",
        "dec_p50_us": "float",
        "dec_p90_us": "float",
        "dec_p99_us": "float",
        "dec_gbs": "float",
        "dec_cyc_per_pkt": "float_or_na",
        "tsc_ghz": "float_or_na",
        "verified": "int",
    },
}

GROUP_TO_V2_SUITE: Dict[str, str] = {
    "m2_dec": "m2",
    "r4_sender": "r4",
    "t32_tiny": "t32",
    "pc_block": "pc",
}

V2_LINE_RE = re.compile(r"^\s*bench_serval_v2(?:\s|$)")


def _parse_typed_value(raw: str, kind: str) -> Tuple[bool, Any]:
    low = raw.lower()
    if kind == "str":
        if not raw or low in ("nan", "inf", "-inf", "+inf", "infinity", "-infinity", "+infinity"):
            return False, None
        return True, raw
    if kind == "int":
        if not re.fullmatch(r"-?\d+", raw):
            return False, None
        return True, int(raw)
    if kind == "hex_int":
        if not re.fullmatch(r"0x[0-9a-fA-F]+", raw):
            return False, None
        return True, int(raw, 16)
    if kind in ("float", "float_or_na"):
        if kind == "float_or_na" and raw == "NA":
            return True, None
        if low in ("nan", "inf", "-inf", "+inf", "infinity", "-infinity", "+infinity"):
            return False, None
        if not re.fullmatch(r"-?\d+(?:\.\d+)?", raw):
            return False, None
        val = float(raw)
        if not math.isfinite(val):
            return False, None
        return True, val
    return False, None


def parse_and_validate_v2_output(
    stdout_text: str,
    case: ServalBenchCase,
    allow_na_tsc: bool = False,
    allow_smoke_sizes: bool = False,
) -> Tuple[Optional[Dict[str, Any]], Optional[str]]:
    """Strictly parse and cross-validate bench_serval_v2 stdout against expected case."""
    expected_suite = GROUP_TO_V2_SUITE.get(case.group)
    if expected_suite is None:
        return None, f"not a bench_serval_v2 group: {case.group}"

    # Match any line starting with bench_serval_v2 (even tab-separated or bare!)
    matching_lines = [line.strip() for line in stdout_text.splitlines() if V2_LINE_RE.match(line)]
    if len(matching_lines) != 1:
        return None, f"expected exactly 1 bench_serval_v2 line, found {len(matching_lines)}"

    tokens = matching_lines[0].split()
    if len(tokens) < 2 or tokens[0] != "bench_serval_v2":
        return None, f"malformed bench_serval_v2 header line: {matching_lines[0]!r}"

    raw_kv: Dict[str, str] = {}
    for tok in tokens[1:]:
        if "=" not in tok:
            return None, f"malformed token without '=': {tok!r}"
        k, v = tok.split("=", 1)
        if not k or not v:
            return None, f"empty key or value in token: {tok!r}"
        if k in raw_kv:
            return None, f"duplicate key in bench_serval_v2 output: {k!r}"
        raw_kv[k] = v

    schema = REQUIRED_V2_SCHEMA[expected_suite]
    missing = [k for k in schema.keys() if k not in raw_kv]
    if missing:
        return None, f"missing required keys for suite={expected_suite}: {', '.join(missing)}"
    extra = [k for k in raw_kv.keys() if k not in schema]
    if extra:
        return None, f"unexpected extra keys for suite={expected_suite}: {', '.join(extra)}"

    parsed: Dict[str, Any] = {}
    for k, kind in schema.items():
        ok, val = _parse_typed_value(raw_kv[k], kind)
        if not ok:
            return None, f"invalid {kind} value for {k}={raw_kv[k]!r}"
        parsed[k] = val

    if parsed["suite"] != expected_suite:
        return None, f"suite mismatch: got {parsed['suite']!r}, expected {expected_suite!r}"
    if parsed["isa"] not in CANONICAL_ISAS:
        return None, f"invalid canonical isa={parsed['isa']!r}"
    if case.isa != "auto" and parsed["isa"] != case.isa:
        return None, f"isa mismatch: got {parsed['isa']!r}, expected {case.isa!r}"
    if parsed["verified"] != 1:
        return None, f"verified={parsed['verified']} (expected 1)"

    p = case.params
    if expected_suite == "m2":
        for ck, pk in (("W", "w"), ("S", "s"), ("loss", "loss"), ("reorder", "reorder")):
            if parsed[ck] != p[pk]:
                return None, f"m2 {ck} mismatch: got {parsed[ck]}, expected {p[pk]}"
        if (
            parsed["enc_ws"] <= 0
            or parsed["dec_ws"] <= 0
            or parsed["lost"] < 0
            or parsed["lost_recovered"] != parsed["lost"]
            or parsed["lost_unrecovered"] != 0
            or parsed["popped"] < parsed["lost_recovered"]
            or parsed["pop_n"] != parsed["popped"]
            or parsed["add_src_n"] <= 0
            or parsed["add_rep_n"] <= 0
            or parsed["reorder_inversions"] < 0
            or parsed["dec_gbs"] <= 0.0
        ):
            return None, "m2 invalid counts, recovery invariant, or throughput"
        if not allow_smoke_sizes and (parsed["add_src_n"] + parsed["lost"]) != (4 * p["w"]):
            return None, (
                f"m2 add_src_n({parsed['add_src_n']}) + lost({parsed['lost']}) != 4*W ({4 * p['w']})"
            )
        if p["reorder"] > 0 and parsed["reorder_inversions"] <= 0:
            return None, f"m2 reorder={p['reorder']} reported reorder_inversions=0"
        for k_req in (
            "add_src_p10_ns", "add_src_p50_ns", "add_src_p90_ns", "add_src_p99_ns",
            "add_rep_p10_ns", "add_rep_p50_ns", "add_rep_p90_ns", "add_rep_p99_ns",
        ):
            if parsed[k_req] is None or parsed[k_req] < 0.0:
                return None, f"m2 invalid/missing {k_req}"
        if parsed["pop_n"] > 0:
            if parsed["pop_p50_ns"] is None or parsed["pop_p99_ns"] is None:
                return None, "m2 pop_n > 0 but pop_p50_ns/pop_p99_ns is NA"
            if parsed["pop_p50_ns"] < 0.0 or parsed["pop_p99_ns"] < 0.0:
                return None, "m2 negative pop latency"
        else:
            if parsed["pop_p50_ns"] is not None or parsed["pop_p99_ns"] is not None:
                return None, "m2 pop_n == 0 but pop_p50_ns/pop_p99_ns is not NA"
    elif expected_suite == "r4":
        for ck, pk in (("W", "w"), ("S", "s"), ("law", "law"), ("cadence", "cadence")):
            if parsed[ck] != p[pk]:
                return None, f"r4 {ck} mismatch: got {parsed[ck]!r}, expected {p[pk]!r}"
        req_roll = p["rollovers"]
        l_period = R4_PERIOD_BY_W.get(p["w"], 0)
        if parsed["rollovers_req"] != req_roll or parsed["rollovers_done"] != req_roll:
            return None, (
                f"r4 rollover mismatch: req={parsed['rollovers_req']} "
                f"done={parsed['rollovers_done']} expected={req_roll}"
            )
        expected_emits = req_roll * l_period
        if l_period <= 0 or parsed["emits"] != expected_emits:
            return None, f"r4 emits={parsed['emits']} != expected {expected_emits}"
        if parsed["add_total"] != expected_emits * p["cadence"]:
            return None, f"r4 add_total={parsed['add_total']} != expected {expected_emits * p['cadence']}"
        if p["w"] >= 64 and parsed["late_rx_n"] != 16:
            return None, f"r4 late_rx_n={parsed['late_rx_n']} != expected 16"
        if (
            parsed["enc_ws"] <= 0
            or parsed["add_mean_ns"] < 0.0
            or parsed["emit_mean_ns"] < 0.0
            or parsed["copy_p50_ns"] < 0.0
            or parsed["combined_ns"] <= 0.0
        ):
            return None, "r4 invalid workspace or non-positive latency"
        expected_comb = parsed["add_mean_ns"] + (parsed["emit_mean_ns"] / float(p["cadence"]))
        if abs(parsed["combined_ns"] - expected_comb) > 0.05:
            return None, (
                f"r4 combined_ns={parsed['combined_ns']:.2f} disagrees with "
                f"add_mean+emit_mean/c={expected_comb:.2f}"
            )
    elif expected_suite == "t32":
        for ck, pk in (("W", "w"), ("S", "s"), ("burst", "burst")):
            if parsed[ck] != p[pk]:
                return None, f"t32 {ck} mismatch: got {parsed[ck]}, expected {p[pk]}"
        if parsed["enc_ws"] <= 0 or parsed["dec_ws"] <= 0:
            return None, "t32 invalid workspace sizes"
        reps_exp = p.get("reps")
        if not allow_smoke_sizes and reps_exp is not None:
            expected_emits = int(reps_exp) * (160 // (12 + int(p["burst"]))) * int(p["burst"])
            if parsed["emits"] != expected_emits:
                return None, f"t32 emits={parsed['emits']} != expected {expected_emits} (reps={reps_exp})"
        if parsed["emits"] <= 0 or parsed["t32_wire_bytes_emitted"] != parsed["emits"] * 67:
            return None, "t32 invalid emits or t32_wire_bytes_emitted"
        if parsed["len_mix_mask"] != 0x1F:
            return None, f"t32 len_mix_mask=0x{parsed['len_mix_mask']:x} != 0x1f"
    elif expected_suite == "pc":
        for ck, pk in (("K", "k"), ("S", "s"), ("g", "g"), ("loss", "loss"), ("ovh", "overhead")):
            if parsed[ck] != p[pk]:
                return None, f"pc {ck} mismatch: got {parsed[ck]}, expected {p[pk]}"
        expected_lost = p["k"] if p["loss"] >= 100 else (p["k"] * p["loss"] + 50) // 100
        expected_enc_rep = max(1, expected_lost + p["overhead"])
        if parsed["lost_cnt"] != expected_lost:
            return None, f"pc lost_cnt={parsed['lost_cnt']} != expected {expected_lost}"
        if parsed["enc_rep_cnt"] != expected_enc_rep:
            return None, f"pc enc_rep_cnt={parsed['enc_rep_cnt']} != expected {expected_enc_rep}"
        row_bytes = p["s"] * p["g"]
        slot_stride = (row_bytes + 63) & ~63
        expected_logical = parsed["ws_bytes"] + (p["k"] + 2) * row_bytes
        expected_padded = parsed["ws_bytes"] + (p["k"] + 2) * slot_stride
        expected_ratio = float(expected_logical) / float(p["k"] * row_bytes)
        if parsed["ws_bytes"] <= 0:
            return None, "pc ws_bytes <= 0"
        if parsed["logical_ram_bytes"] != expected_logical:
            return None, f"pc logical_ram_bytes={parsed['logical_ram_bytes']} != {expected_logical}"
        if parsed["padded_ram_bytes"] != expected_padded:
            return None, f"pc padded_ram_bytes={parsed['padded_ram_bytes']} != {expected_padded}"
        if abs(parsed["ram_ratio"] - expected_ratio) > 1e-4:
            return None, f"pc ram_ratio={parsed['ram_ratio']:.5f} != expected {expected_ratio:.5f}"
        if parsed["enc_gbs"] <= 0.0 or parsed["dec_gbs"] <= 0.0:
            return None, "pc non-positive throughput"
        if not allow_na_tsc:
            if (
                parsed["dec_cyc_per_pkt"] is None
                or parsed["tsc_ghz"] is None
                or parsed["dec_cyc_per_pkt"] <= 0.0
                or parsed["tsc_ghz"] <= 0.0
            ):
                return None, "pc missing/non-positive dec_cyc_per_pkt or tsc_ghz in timed run"

    return parsed, None


# ---------------------------------------------------------------------------
# Complete-Grid Empirical R4 c* Crossover Computation ([SC0-P1-12])
# ---------------------------------------------------------------------------

def compute_r4_empirical_crossovers(
    records: Sequence[Dict[str, Any]],
    planned_cases: Optional[Sequence[ServalBenchCase]] = None,
) -> Dict[str, Any]:
    """Compute empirical crossover c* requiring a complete expected cadence grid."""
    expected_grid: Dict[Tuple[str, str], Set[int]] = {}
    if planned_cases is not None:
        for c in planned_cases:
            if c.group == "r4_sender":
                expected_grid.setdefault((c.isa, str(c.params["law"])), set()).add(int(c.params["cadence"]))

    by_isa_law: Dict[Tuple[str, str], Dict[int, float]] = {}
    for rec in records:
        if rec.get("group") != "r4_sender" or rec.get("status") != "ok":
            continue
        p = rec.get("metrics", {})
        isa = str(p.get("isa", rec.get("isa", "")))
        law = str(p.get("law", ""))
        cad = p.get("cadence")
        comb = p.get("combined_ns")
        r_req = p.get("rollovers_req")
        r_done = p.get("rollovers_done")
        if (
            isinstance(cad, int)
            and isinstance(comb, (int, float))
            and math.isfinite(float(comb))
            and r_req is not None
            and r_done == r_req
        ):
            by_isa_law.setdefault((isa, law), {})[cad] = float(comb)

    isas = sorted(
        {isa for isa, _ in expected_grid.keys()} | {isa for isa, _ in by_isa_law.keys()}
    )
    crossovers: Dict[str, Any] = {}
    for isa in isas:
        lazy = by_isa_law.get((isa, "lazy_full_scan"), {})
        exp_lazy = expected_grid.get(
            (isa, "lazy_full_scan"),
            set(R4_FULL_CADENCES if isa == "avx512_gfni" else R4_ANCHOR_CADENCES),
        )
        isa_res: Dict[str, Any] = {}
        for law in ("default", "r4_d5"):
            paired = by_isa_law.get((isa, law), {})
            exp_law = expected_grid.get((isa, law), exp_lazy)
            req_grid = sorted(exp_law | exp_lazy)
            missing_law = [c for c in req_grid if c not in paired]
            missing_lazy = [c for c in req_grid if c not in lazy]
            if not req_grid or missing_law or missing_lazy:
                isa_res[f"{law}_vs_lazy"] = {
                    "status": "missing_data",
                    "c_star": None,
                    "grid_size": len(req_grid),
                    "missing_law_cadences": missing_law,
                    "missing_lazy_cadences": missing_lazy,
                }
                continue
            c_star: Optional[int] = None
            for c in req_grid:
                if lazy[c] < paired[c]:
                    c_star = c
                    break
            isa_res[f"{law}_vs_lazy"] = {
                "status": "crossover_found" if c_star is not None else "no_crossover_in_grid",
                "c_star": c_star,
                "grid_size": len(req_grid),
                "missing_law_cadences": [],
                "missing_lazy_cadences": [],
            }
        crossovers[isa] = isa_res
    return crossovers


# ---------------------------------------------------------------------------
# Artifact Validation & Run-Scoped Promotion ([SC0-P0-5], [SC0-R2-P0-4], P2-5)
# ---------------------------------------------------------------------------

def validate_csv_file_nonempty(csv_path: pathlib.Path) -> Tuple[bool, int, Optional[str]]:
    if not csv_path.is_file():
        return False, 0, f"missing expected CSV artifact: {csv_path}"
    try:
        with open(csv_path, "r", encoding="utf-8", newline="") as fh:
            rows = [row for row in csv.reader(fh) if any(cell.strip() for cell in row)]
    except (OSError, UnicodeDecodeError, csv.Error) as exc:
        return False, 0, f"failed to parse CSV {csv_path}: {exc}"
    if len(rows) < 2:
        return False, len(rows), f"CSV artifact has <2 non-empty rows (header + data): {csv_path}"
    hdr_len = len(rows[0])
    if hdr_len < 1:
        return False, 0, f"CSV artifact has empty header: {csv_path}"
    for ridx, row in enumerate(rows[1:], start=2):
        if len(row) != hdr_len:
            return False, 0, (
                f"CSV column count mismatch at row {ridx} in {csv_path}: "
                f"got {len(row)}, expected {hdr_len}"
            )
    return True, len(rows) - 1, None


def validate_and_promote_artifacts(
    case: ServalBenchCase,
    attempt_dir: pathlib.Path,
    run_raw_csv_dir: pathlib.Path,
) -> Tuple[bool, Optional[str], Dict[str, Any]]:
    if case.tool == "bench_serval_v2":
        return True, None, {}
    if case.tool == "bench_rateless":
        csv_files = sorted(attempt_dir.glob("*.csv"))
        if not csv_files:
            return False, f"bench_rateless produced 0 CSV files in {attempt_dir}", {}
        total_rows = 0
        file_names: List[str] = []
        for cf in csv_files:
            ok, nrows, err = validate_csv_file_nonempty(cf)
            if not ok:
                return False, err, {}
            total_rows += nrows
            file_names.append(cf.name)
        dest_dir = run_raw_csv_dir / case.case_id
        if dest_dir.exists():
            shutil.rmtree(dest_dir)
        dest_dir.mkdir(parents=True, exist_ok=True)
        promoted: List[str] = []
        for cf in csv_files:
            dst = dest_dir / cf.name
            shutil.copy2(cf, dst)
            promoted.append(str(dst))
        return True, None, {
            "csv_files": file_names,
            "promoted_paths": promoted,
            "csv_data_rows": total_rows,
        }
    if case.tool == "bench_siamese":
        src_csv = attempt_dir / "siamese_progressive.csv"
        ok, nrows, err = validate_csv_file_nonempty(src_csv)
        if not ok:
            return False, err, {}
        run_raw_csv_dir.mkdir(parents=True, exist_ok=True)
        dest_csv = run_raw_csv_dir / "siamese_progressive.csv"
        shutil.copy2(src_csv, dest_csv)
        return True, None, {
            "csv_files": [dest_csv.name],
            "promoted_paths": [str(dest_csv)],
            "csv_data_rows": nrows,
        }
    return False, f"unknown tool {case.tool}", {}


# ---------------------------------------------------------------------------
# Cycle-0 Serval Microscope Case Builder
# ---------------------------------------------------------------------------

def build_microscope_cases(
    selected_groups: Sequence[str],
    reps_override: Optional[int] = None,
    rollovers_override: Optional[int] = None,
) -> List[ServalBenchCase]:
    cases: List[ServalBenchCase] = []
    wanted = set(selected_groups)
    # Honor explicit --reps-override verbatim across all suites; apply sensible default caps only when None (P2-2).
    pc_default_reps = 15
    t32_reps = reps_override if reps_override is not None else 20
    r4_rollovers = rollovers_override if rollovers_override is not None else 300

    # Sweep 1: M2-DEC (W in {128, 1024} matching live r4_get_profile_params & Siamese,
    # S=1408, loss 5/10/15/25%, reorder 0/16)
    if "m2_dec" in wanted:
        for w in (128, 1024):
            for loss in (5, 10, 15, 25):
                for reord in (0, 16):
                    cases.append(
                        ServalBenchCase(
                            case_id=f"m2_W{w}_S1408_L{loss}_R{reord}_avx512_gfni",
                            group="m2_dec",
                            label=f"M2-DEC W={w} S=1408 loss={loss}% reorder={reord}",
                            tool="bench_serval_v2",
                            affinity_policy="1t_cpu16",
                            threads=1,
                            isa="avx512_gfni",
                            extra_args=(
                                "--suite", "m2", "--isa", "avx512_gfni",
                                "--w", str(w), "--s", "1408",
                                "--loss", str(loss), "--reorder", str(reord),
                            ),
                            params={"w": w, "s": 1408, "loss": loss, "reorder": reord},
                            notes="Cycle-0 M2-DEC <=3.00MiB baseline (W=128/1024 matches Siamese)",
                        )
                    )
        for reord in (0, 16):
            cases.append(
                ServalBenchCase(
                    case_id=f"m2_W1024_S1408_L10_R{reord}_avx2_gfni",
                    group="m2_dec",
                    label=f"M2-DEC W=1024 S=1408 loss=10% reorder={reord} avx2_gfni",
                    tool="bench_serval_v2",
                    affinity_policy="1t_cpu16",
                    threads=1,
                    isa="avx2_gfni",
                    extra_args=(
                        "--suite", "m2", "--isa", "avx2_gfni",
                        "--w", "1024", "--s", "1408", "--loss", "10", "--reorder", str(reord),
                    ),
                    params={"w": 1024, "s": 1408, "loss": 10, "reorder": reord},
                    notes="AVX2_GFNI M2-DEC anchor",
                )
            )

    # Sweep 2: Delayed-Pair R4 (D=3, D=5, LAZY_FULL_SCAN), W=1024, S=1408, full rollovers
    if "r4_sender" in wanted:
        for isa, cad_list in (
            ("avx512_gfni", R4_FULL_CADENCES),
            ("avx2_gfni", R4_ANCHOR_CADENCES),
            ("scalar", R4_ANCHOR_CADENCES),
        ):
            for law in ("default", "r4_d5", "lazy_full_scan"):
                for cad in cad_list:
                    cases.append(
                        ServalBenchCase(
                            case_id=f"r4_W1024_S1408_{law}_c{cad}_{isa}",
                            group="r4_sender",
                            label=f"R4 W=1024 {law} c={cad} {isa}",
                            tool="bench_serval_v2",
                            affinity_policy="1t_cpu16",
                            threads=1,
                            isa=isa,
                            extra_args=(
                                "--suite", "r4", "--isa", isa, "--law", law,
                                "--w", "1024", "--s", "1408",
                                "--cadence", str(cad), "--rollovers", str(r4_rollovers),
                            ),
                            params={
                                "w": 1024,
                                "s": 1408,
                                "law": law,
                                "cadence": cad,
                                "rollovers": r4_rollovers,
                            },
                            notes="Cycle-0 R4 <1.0us emit & empirical Mode 2B c* crossover",
                        )
                    )

    # Sweep 3: 67 B T32 variable-length framing (W=64, 0..64 B mix, burst e in {1,2,3})
    if "t32_tiny" in wanted:
        for isa in ("avx512_gfni", "avx2_gfni", "scalar"):
            for burst in (1, 2, 3):
                cases.append(
                    ServalBenchCase(
                        case_id=f"t32_W64_S64_e{burst}_{isa}",
                        group="t32_tiny",
                        label=f"T32 W=64 S=64 burst={burst} {isa}",
                        tool="bench_serval_v2",
                        affinity_policy="1t_cpu16",
                        threads=1,
                        isa=isa,
                        extra_args=(
                            "--suite", "t32", "--isa", isa,
                            "--w", "64", "--s", "64", "--burst", str(burst),
                            "--reps", str(t32_reps),
                        ),
                        params={"w": 64, "s": 64, "burst": burst, "reps": t32_reps},
                        notes="Cycle-0 67B T32 <0.45us emit target across full 5-length mix",
                    )
                )

    # Sweep 4: PC6 / PC5 BLOCK_PC (K=1024/4096/16384, S=1408 loss 5..100% +0..+2, + S=64 g=1 baseline)
    if "pc_block" in wanted:
        for k in (1024, 4096, 16384):
            reps_k = (
                reps_override
                if reps_override is not None
                else (7 if k == 16384 else pc_default_reps)
            )
            for loss in (5, 50, 95, 99, 100):
                ovhs = (0, 1, 2) if loss == 99 else (0,)
                for ovh in ovhs:
                    cases.append(
                        ServalBenchCase(
                            case_id=f"pc_K{k}_S1408_g1_L{loss}_p{ovh}_avx512_gfni",
                            group="pc_block",
                            label=f"PC K={k} S=1408 loss={loss}% +{ovh} avx512_gfni",
                            tool="bench_serval_v2",
                            affinity_policy="1t_cpu16",
                            threads=1,
                            isa="avx512_gfni",
                            extra_args=(
                                "--suite", "pc", "--isa", "avx512_gfni",
                                "--k", str(k), "--s", "1408", "--g", "1",
                                "--loss", str(loss), "--overhead", str(ovh),
                                "--reps", str(reps_k),
                            ),
                            params={"k": k, "s": 1408, "g": 1, "loss": loss, "overhead": ovh, "reps": reps_k},
                            notes="Cycle-0 PC6/PC5 baseline toward <=477 ctrl cyc/pkt & 5 GB/s",
                        )
                    )
            for isa in ("avx2_gfni", "scalar"):
                reps_isa = (
                    reps_override
                    if reps_override is not None
                    else (min(reps_k, 5) if isa == "scalar" else reps_k)
                )
                cases.append(
                    ServalBenchCase(
                        case_id=f"pc_K{k}_S1408_g1_L99_p0_{isa}",
                        group="pc_block",
                        label=f"PC K={k} S=1408 loss=99% +0 {isa}",
                        tool="bench_serval_v2",
                        affinity_policy="1t_cpu16",
                        threads=1,
                        isa=isa,
                        extra_args=(
                            "--suite", "pc", "--isa", isa,
                            "--k", str(k), "--s", "1408", "--g", "1",
                            "--loss", "99", "--overhead", "0",
                            "--reps", str(reps_isa),
                        ),
                        params={"k": k, "s": 1408, "g": 1, "loss": 99, "overhead": 0, "reps": reps_isa},
                        notes="Differential ISA anchor",
                    )
                )
            cases.append(
                ServalBenchCase(
                    case_id=f"pc_K{k}_S64_g1_L99_p0_avx512_gfni",
                    group="pc_block",
                    label=f"PC K={k} S=64 g=1 loss=99% +0 avx512_gfni",
                    tool="bench_serval_v2",
                    affinity_policy="1t_cpu16",
                    threads=1,
                    isa="avx512_gfni",
                    extra_args=(
                        "--suite", "pc", "--isa", "avx512_gfni",
                        "--k", str(k), "--s", "64", "--g", "1",
                        "--loss", "99", "--overhead", "0",
                        "--reps", str(reps_k),
                    ),
                    params={"k": k, "s": 64, "g": 1, "loss": 99, "overhead": 0, "reps": reps_k},
                    notes="Cycle-0 S=64B g=1 baseline ahead of Cycle-1 g=2..32 batching",
                )
            )

    # Sweep 5: Serval v1 Non-Regression (1T streaming_file + 1T/63T/64T optical diode)
    if "v1_nonreg" in wanted:
        cases.append(
            ServalBenchCase(
                case_id="v1_streaming_file_1T_avx512_gfni",
                group="v1_nonreg",
                label="Serval v1 streaming_file 1T avx512_gfni",
                tool="bench_rateless",
                affinity_policy="1t_cpu16",
                threads=1,
                isa="avx512_gfni",
                extra_args=("--suite", "streaming_file", "--isa", "avx512_gfni", "--threads", "1"),
                params={"suite": "streaming_file", "threads": 1},
                notes="v1 0.0% non-regression gate (1T setup + Mode 1/2)",
            )
        )
        for t_cnt, pol, note in (
            (1, "1t_cpu16", "v1 1T diode baseline"),
            (63, "mt_no_cpu0", "v1 63T diode excl. CPU 0/64 (paired with 64T)"),
            (64, "mt_64t_full", "v1 64T full-chip diode (paired with 63T)"),
        ):
            cases.append(
                ServalBenchCase(
                    case_id=f"v1_diode_{t_cnt}T_avx512_gfni",
                    group="v1_nonreg",
                    label=f"Serval v1 optical diode {t_cnt}T avx512_gfni",
                    tool="bench_rateless",
                    affinity_policy=pol,
                    threads=t_cnt,
                    isa="avx512_gfni",
                    extra_args=(
                        "--suite", "diode", "--isa", "avx512_gfni",
                        "--threads", str(t_cnt), "--placement", "compact",
                    ),
                    params={"suite": "diode", "threads": t_cnt},
                    notes=note,
                )
            )

    # Optional Sweep 6: Siamese Mode-2 Comparator
    if "siamese_comp" in wanted:
        cases.append(
            ServalBenchCase(
                case_id="siamese_mode2_1T_progressive",
                group="siamese_comp",
                label="Siamese Mode-2 1T progressive comparator",
                tool="bench_siamese",
                affinity_policy="1t_cpu16",
                threads=1,
                isa="native",
                extra_args=("--progressive-only", "--placement", "compact"),
                params={"comparator": "siamese"},
                notes="Matched Mode-2 Siamese comparator (bench/competitors/mode2)",
            )
        )

    return cases


def build_command_for_case(
    case: ServalBenchCase,
    build_dir: pathlib.Path,
    competitors_dir: pathlib.Path,
    attempt_dir: pathlib.Path,
) -> List[str]:
    if case.tool == "bench_serval_v2":
        return [str((build_dir / "bench_serval_v2").resolve()), *case.extra_args]
    if case.tool == "bench_rateless":
        return [
            str((build_dir / "bench_rateless").resolve()),
            *case.extra_args,
            "--csv-dir",
            str(attempt_dir.resolve()),
        ]
    if case.tool == "bench_siamese":
        return [
            str((competitors_dir / "mode2" / "bench_siamese").resolve()),
            *case.extra_args,
            "--progressive-out",
            str((attempt_dir / "siamese_progressive.csv").resolve()),
        ]
    raise ValueError(f"Unknown tool: {case.tool}")


CSV_COLUMNS: Tuple[str, ...] = (
    "case_id",
    "group",
    "label",
    "tool",
    "status",
    "isa",
    "threads",
    "pinned_cpus",
    "observed_cpus",
    "codec_ws_bytes",
    "codec_logical_ram_bytes",
    "codec_padded_ram_bytes",
    "ram_ratio",
    "primary_metric_name",
    "primary_metric_val",
    "secondary_metric_name",
    "secondary_metric_val",
    "p50_metric_name",
    "p50_val",
    "p99_metric_name",
    "p99_val",
    "max_metric_name",
    "max_val",
    "verified",
    "artifact_verified",
    "external_core_util_pct",
    "retries",
    "peak_rss_kib",
    "notes",
)


def summarize_primary_metrics(
    case: ServalBenchCase,
    metrics: Dict[str, Any],
    artifact_verified: Optional[bool],
) -> Dict[str, Any]:
    # Leave unsupported logical/padded RAM columns blank (None) on non-PC suites (P2-3)!
    if case.group == "m2_dec":
        return {
            "codec_ws_bytes": metrics.get("dec_ws"),
            "codec_logical_ram_bytes": None,
            "codec_padded_ram_bytes": None,
            "ram_ratio": None,
            "primary_metric_name": "dec_gbs",
            "primary_metric_val": metrics.get("dec_gbs"),
            "secondary_metric_name": "add_src_p50_ns",
            "secondary_metric_val": metrics.get("add_src_p50_ns"),
            "p50_metric_name": "add_rep_p50_ns",
            "p50_val": metrics.get("add_rep_p50_ns"),
            "p99_metric_name": "add_rep_p99_ns",
            "p99_val": metrics.get("add_rep_p99_ns"),
            "max_metric_name": None,
            "max_val": None,
            "verified": metrics.get("verified"),
            "artifact_verified": None,
        }
    if case.group == "r4_sender":
        return {
            "codec_ws_bytes": metrics.get("enc_ws"),
            "codec_logical_ram_bytes": None,
            "codec_padded_ram_bytes": None,
            "ram_ratio": None,
            "primary_metric_name": "combined_ns",
            "primary_metric_val": metrics.get("combined_ns"),
            "secondary_metric_name": "add_minus_copy_p50_ns",
            "secondary_metric_val": metrics.get("add_minus_copy_p50_ns"),
            "p50_metric_name": "emit_p50_ns",
            "p50_val": metrics.get("emit_p50_ns"),
            "p99_metric_name": "emit_p99_ns",
            "p99_val": metrics.get("emit_p99_ns"),
            "max_metric_name": "emit_max_ns",
            "max_val": metrics.get("emit_max_ns"),
            "verified": metrics.get("verified"),
            "artifact_verified": None,
        }
    if case.group == "t32_tiny":
        return {
            "codec_ws_bytes": metrics.get("dec_ws"),
            "codec_logical_ram_bytes": None,
            "codec_padded_ram_bytes": None,
            "ram_ratio": None,
            "primary_metric_name": "emit_p50_ns",
            "primary_metric_val": metrics.get("emit_p50_ns"),
            "secondary_metric_name": "dec_rep_p50_ns",
            "secondary_metric_val": metrics.get("dec_rep_p50_ns"),
            "p50_metric_name": "emit_p50_ns",
            "p50_val": metrics.get("emit_p50_ns"),
            "p99_metric_name": "emit_p99_ns",
            "p99_val": metrics.get("emit_p99_ns"),
            "max_metric_name": "emit_max_ns",
            "max_val": metrics.get("emit_max_ns"),
            "verified": metrics.get("verified"),
            "artifact_verified": None,
        }
    if case.group == "pc_block":
        return {
            "codec_ws_bytes": metrics.get("ws_bytes"),
            "codec_logical_ram_bytes": metrics.get("logical_ram_bytes"),
            "codec_padded_ram_bytes": metrics.get("padded_ram_bytes"),
            "ram_ratio": metrics.get("ram_ratio"),
            "primary_metric_name": "dec_gbs",
            "primary_metric_val": metrics.get("dec_gbs"),
            "secondary_metric_name": "dec_cyc_per_pkt",
            "secondary_metric_val": metrics.get("dec_cyc_per_pkt"),
            "p50_metric_name": "dec_p50_us",
            "p50_val": metrics.get("dec_p50_us"),
            "p99_metric_name": "dec_p99_us",
            "p99_val": metrics.get("dec_p99_us"),
            "max_metric_name": None,
            "max_val": None,
            "verified": metrics.get("verified"),
            "artifact_verified": None,
        }
    return {
        "codec_ws_bytes": None,
        "codec_logical_ram_bytes": None,
        "codec_padded_ram_bytes": None,
        "ram_ratio": None,
        "primary_metric_name": "wall_s",
        "primary_metric_val": None,
        "secondary_metric_name": None,
        "secondary_metric_val": None,
        "p50_metric_name": None,
        "p50_val": None,
        "p99_metric_name": None,
        "p99_val": None,
        "max_metric_name": None,
        "max_val": None,
        "verified": None,
        "artifact_verified": artifact_verified,
    }


def write_csv_report(csv_path: pathlib.Path, records: Sequence[Dict[str, Any]]) -> str:
    """Atomic fsync'd CSV commit returning SHA-256 hex digest (P2-6)."""
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = csv_path.with_suffix(csv_path.suffix + f".tmp.{os.getpid()}")
    try:
        with open(tmp_path, "w", encoding="utf-8", newline="") as fh:
            writer = csv.DictWriter(fh, fieldnames=list(CSV_COLUMNS), extrasaction="ignore")
            writer.writeheader()
            for rec in records:
                writer.writerow(rec)
            fh.flush()
            os.fsync(fh.fileno())
        digest = hashlib.sha256(tmp_path.read_bytes()).hexdigest()
        os.replace(tmp_path, csv_path)
        return digest
    except BaseException:
        if tmp_path.exists():
            try:
                tmp_path.unlink()
            except OSError:
                pass
        raise


def write_json_atomic(json_path: pathlib.Path, payload: Dict[str, Any]) -> None:
    """Atomic fsync'd JSON commit (P2-6)."""
    json_path.parent.mkdir(parents=True, exist_ok=True)
    rendered = json.dumps(payload, indent=2, allow_nan=False) + "\n"
    tmp_path = json_path.with_suffix(json_path.suffix + f".tmp.{os.getpid()}")
    try:
        with open(tmp_path, "w", encoding="utf-8") as fh:
            fh.write(rendered)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp_path, json_path)
    except BaseException:
        if tmp_path.exists():
            try:
                tmp_path.unlink()
            except OSError:
                pass
        raise


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(
        description="Mode-B Quiet Microscope Diagnostic Runner for catid/serval.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    ap.add_argument("--build-dir", type=pathlib.Path, default=pathlib.Path("build"),
                    help="Hooks-OFF Release build dir containing bench_serval_v2 & bench_rateless")
    ap.add_argument("--competitors-dir", type=pathlib.Path, default=pathlib.Path("build-competitors"),
                    help="Optional competitor build dir containing mode2/bench_siamese")
    ap.add_argument("--output-dir", type=pathlib.Path, default=pathlib.Path("results/microscope"),
                    help="Output directory for JSON and CSV reports")
    ap.add_argument("--tag", type=str, default="cycle0",
                    help="Run tag embedded in report filenames (e.g. cycle0, checkpoint1, final)")
    ap.add_argument("--groups", type=str, default=",".join(DEFAULT_GROUPS),
                    help="Comma-separated groups or 'all' (default: " + ",".join(DEFAULT_GROUPS) +
                         "; optional: " + ",".join(OPTIONAL_GROUPS) + ")")
    ap.add_argument("--loadavg-max", type=float, default=0.15,
                    help="Max sustained 1-min /proc/loadavg before Mode-B start (default: 0.15)")
    ap.add_argument("--quiet-seconds", type=int, default=30,
                    help="Consecutive quiet seconds required (default: 30)")
    ap.add_argument("--preflight-timeout", type=int, default=300,
                    help="Max quiet preflight wait seconds (default: 300)")
    ap.add_argument("--contamination-max-pct", type=float, default=5.0,
                    help="Max external core utilization pct per sample (default: 5.0)")
    ap.add_argument("--min-free-ram-gib", type=float, default=4.0,
                    help="Minimum MemAvailable in GiB required at preflight & before every attempt (default: 4.0)")
    ap.add_argument("--case-timeout-seconds", type=float, default=600.0,
                    help="Max wall seconds per single benchmark attempt before kill (default: 600.0)")
    ap.add_argument("--max-retries", type=int, default=3,
                    help="Max retries on contaminated sample (default: 3)")
    ap.add_argument("--reps-override", type=int, default=None,
                    help="Exact repetition override for ALL T32 & PC cases (1..100000; honored verbatim)")
    ap.add_argument("--rollovers-override", type=int, default=None,
                    help="Exact rollover count override for ALL R4 cases (1..100000)")
    ap.add_argument("--dry-run", action="store_true",
                    help="Print full pinned execution plan WITHOUT running timed benchmarks")
    ap.add_argument("--self-test", action="store_true",
                    help="Run offline parser, contamination, topology, RAM, artifact, and schema self-tests")
    return ap.parse_args(argv)


def validate_args(args: argparse.Namespace) -> Optional[str]:
    if args.dry_run and args.self_test:
        return "--dry-run and --self-test are mutually exclusive"
    if not args.tag or not re.fullmatch(r"[A-Za-z0-9._-]+", args.tag):
        return f"invalid --tag '{args.tag}'"
    if not math.isfinite(args.loadavg_max) or not (0.0 < args.loadavg_max <= 0.15):
        return f"--loadavg-max must be in (0.0, 0.15] (got {args.loadavg_max})"
    if args.quiet_seconds < 30:
        return f"--quiet-seconds must be >= 30 (got {args.quiet_seconds})"
    if args.preflight_timeout < args.quiet_seconds:
        return "--preflight-timeout must be >= --quiet-seconds"
    if not math.isfinite(args.contamination_max_pct) or not (0.0 < args.contamination_max_pct <= 5.0):
        return f"--contamination-max-pct must be in (0.0, 5.0] (got {args.contamination_max_pct})"
    if not math.isfinite(args.min_free_ram_gib) or args.min_free_ram_gib <= 0.0:
        return f"--min-free-ram-gib must be finite > 0 (got {args.min_free_ram_gib})"
    if not math.isfinite(args.case_timeout_seconds) or args.case_timeout_seconds <= 0.0:
        return f"--case-timeout-seconds must be finite > 0 (got {args.case_timeout_seconds})"
    if args.max_retries < 0:
        return "--max-retries must be >= 0"
    if args.reps_override is not None and not (1 <= args.reps_override <= 100000):
        return "--reps-override must be in [1, 100000]"
    if args.rollovers_override is not None and not (1 <= args.rollovers_override <= 100000):
        return "--rollovers-override must be in [1, 100000]"
    if args.groups.strip().lower() != "all":
        parts = args.groups.split(",")
        if not parts or any(not tok.strip() for tok in parts):
            return f"empty or malformed --groups token: {args.groups!r}"
        raw_groups = [g.strip() for g in parts]
        if len(raw_groups) != len(set(raw_groups)):
            return f"duplicate --groups: {args.groups}"
        bad = [g for g in raw_groups if g not in ALL_GROUPS]
        if bad:
            return f"unknown --groups: {', '.join(bad)}"
    return None


def _expect_raises(exc_type: type, fn: Any, msg: str) -> None:
    try:
        fn()
    except exc_type:
        return
    raise AssertionError(msg)


def run_self_test() -> int:
    """Offline unit self-test (executes ZERO timed benchmarks; never disabled under python3 -O)."""
    # 1. /proc/stat parser (spaces, parens, non-UTF8, negative-field semantic rejections)
    synth = (
        "999 (serval (v2) \xff) R 1 999 999 0 -1 4194304 "
        "0 0 0 0 55 12 0 0 20 0 1 0 100 200 50 18446744073709551615 "
        "0 0 0 0 0 0 0 0 0 0 0 0 17 16 0 0 0 0 0"
    )
    _require(
        parse_proc_stat_line(synth) == (999, "serval (v2) \xff", "R", 4194304, 55, 12, 16),
        "parse_proc_stat_line failed on synthetic stat",
    )
    _require(parse_proc_stat_line("malformed line") is None, "malformed proc stat must return None")
    _require(
        parse_proc_stat_line(synth.replace(" 55 ", " -1 ", 1)) is None,
        "negative utime must return None",
    )
    _require(
        parse_proc_stat_line(synth.replace("4194304", "-4", 1)) is None,
        "negative flags must return None",
    )
    self_p = parse_proc_stat_line(read_proc_text_lossy(pathlib.Path("/proc/self/stat")))
    _require(self_p is not None and self_p[0] == os.getpid(), "failed to parse /proc/self/stat")

    # 2. CPU list & SMT symmetry & CLI validation
    _require(parse_cpu_list("0,2-4") == [0, 2, 3, 4], "parse_cpu_list basic failed")
    _expect_raises(ValueError, lambda: parse_cpu_list("0,,1"), "empty CPU token must fail")
    _expect_raises(ValueError, lambda: parse_cpu_list(""), "empty CPU string must fail")
    _expect_raises(
        RuntimeError,
        lambda: validate_smt_siblings_map([0, 1], {0: [0, 1], 1: [1]}),
        "asymmetric smt_siblings_map must fail",
    )
    _require(validate_args(parse_args(["--loadavg-max", "0.2"])) is not None, "must reject loadavg > 0.15")
    _require(validate_args(parse_args(["--quiet-seconds", "10"])) is not None, "must reject quiet < 30")
    _require(validate_args(parse_args(["--contamination-max-pct", "5.1"])) is not None, "must reject contam > 5")
    _require(validate_args(parse_args(["--groups", "pc_block,pc_block"])) is not None, "must reject dup groups")
    _require(validate_args(parse_args(["--groups", "m2_dec,,pc_block"])) is not None, "must reject empty group token")
    _require(validate_args(parse_args(["--reps-override", "100001"])) is not None, "must cap reps-override at 100000")
    _require(validate_args(parse_args(["--rollovers-override", "100001"])) is not None, "must cap rollovers-override")
    _require(validate_args(parse_args(["--min-free-ram-gib", "0"])) is not None, "must reject 0 RAM")
    _require(validate_args(parse_args(["--dry-run", "--self-test"])) is not None, "dry-run + self-test exclusive")
    _require(validate_args(parse_args(["--dry-run"])) is None, "valid --dry-run rejected")
    _require(is_compute_process_identity("bench_serval_v2"), "comm match bench_serval_v2 failed")
    _require(is_compute_process_identity("pgo_train_serva"), "15B truncated comm match failed")
    _require(is_compute_process_identity("python3", b"/tmp/build/bench_siamese\x00--out\x00"), "argv0 match failed")
    _require(not is_compute_process_identity("sshd", b"/usr/sbin/sshd\x00"), "sshd false positive")

    # 3. Hardened contamination guard
    cpus63 = list(range(1, 64))
    j0 = {c: (1000, 10000) for c in cpus63}
    j1_peg = {c: (1000 + (90 if c == 7 else 0), 10100) for c in cpus63}
    c_peg = evaluate_contamination(
        cpus63, {1, 2}, cpus63, j0, j1_peg,
        {(42, 42): ("cc1plus", 10, 7)}, {(42, 42): ("cc1plus", 100, 7)}, 0.0, 5.0
    )
    _require(c_peg["contaminated"] and c_peg["max_per_cpu_ext_task_pct"] == 90.0, "pegged core missed")
    c_van = evaluate_contamination(cpus63, set(cpus63), cpus63, j0, j1_peg, {}, {}, 0.0, 5.0)
    _require(c_van["contaminated"] and c_van["procstat_single_core_bound_pct"] == 90.0, "vanished burner missed")
    j1_short = {c: (1000 + (8 if c == 9 else 0), 10010) for c in cpus63}
    c_short = evaluate_contamination(cpus63, set(cpus63), cpus63, j0, j1_short, {}, {}, 0.0, 5.0)
    # 8 ticks - 1.0 HZ=100 quantization credit = 7.0 / 10 = 70.0% >> 5.0% (zero 63x dilution!)
    _require(c_short["contaminated"] and c_short["procstat_single_core_bound_pct"] > 15.0, "short-window dilution bug")
    # Single 1-tick HZ=100 quantization jitter on short run with 0 external tasks passes; 2-tick fails!
    j1_q1 = {c: (1000 + (1 if c == 9 else 0), 10015) for c in cpus63}
    c_q1 = evaluate_contamination(cpus63, set(cpus63), cpus63, j0, j1_q1, {}, {}, 0.0, 5.0)
    _require(not c_q1["contaminated"], "1-tick HZ=100 quantization should be tolerated")
    j1_q2 = {16: (1002, 10015)}
    c_q2 = evaluate_contamination([16], {16}, [16], {16: (1000, 10000)}, j1_q2, {}, {}, 0.0, 5.0)
    _require(c_q2["contaminated"], "2-tick vanished work over 15 ticks on 1T (6.67%) must fail closed")
    # MT ancestor credit on 63T/64T & MT unobserved pinned_set migration NOT false-positived!
    j1_mt_anc = {c: (1000 + (6 if c == 2 else 0), 10100) for c in cpus63}
    c_mt_anc = evaluate_contamination(
        cpus63, {1}, cpus63, j0, j1_mt_anc, {}, {}, 0.0, 5.0,
        ancestor_ticks_by_cpu={2: 6},
    )
    _require(not c_mt_anc["contaminated"], "MT ancestor credit + worker migration should not false-positive")
    # MT compact per-thread subset pinning (e.g. [17] inside 1..63) passes; out-of-set ([0, 17]) fails!
    c_mt_sub = evaluate_contamination(
        cpus63, {17}, [17], j0, j1_q1, {}, {}, 0.0, 5.0,
        require_affinity_check=True,
    )
    _require(
        (not c_mt_sub["contaminated"]) and (not c_mt_sub["affinity_mask_mismatch"]),
        "MT per-thread subset affinity inside pinned_set must not trigger affinity_mask_mismatch",
    )
    c_mt_esc = evaluate_contamination(
        cpus63, {17}, [0, 17], j0, j1_q1, {}, {}, 0.0, 5.0,
        require_affinity_check=True,
    )
    _require(
        c_mt_esc["contaminated"] and c_mt_esc["affinity_mask_mismatch"],
        "MT affinity escaping pinned_set must fail closed",
    )
    c_mt_empty = evaluate_contamination(
        cpus63, {17}, [], j0, j1_q1, {}, {}, 0.0, 5.0,
        require_affinity_check=True,
    )
    _require(
        c_mt_empty["contaminated"] and c_mt_empty["affinity_mask_mismatch"],
        "MT empty observed_affinity must fail closed",
    )
    c_mt_trans = evaluate_contamination(
        cpus63, {17}, [17], j0, j1_q1, {}, {}, 0.0, 5.0,
        require_affinity_check=True, affinity_seen_mismatch=True,
    )
    _require(
        c_mt_trans["contaminated"] and c_mt_trans["affinity_mask_mismatch"],
        "MT transient worker affinity_seen_mismatch must fail closed",
    )
    c_1t_esc = evaluate_contamination(
        [16], {16}, [16, 17], {16: (10, 100)}, {16: (60, 200)},
        {}, {}, 50.0, 5.0, require_affinity_check=True,
    )
    _require(
        c_1t_esc["contaminated"] and c_1t_esc["affinity_mask_mismatch"],
        "1T affinity widening beyond exact pinned_sorted must fail closed",
    )
    # 1T stays 100% strict even if ancestor_ticks_by_cpu passed!
    smt_map = {16: [16, 80], 80: [16, 80]}
    c_1t_strict = evaluate_contamination(
        [16], {16}, [16],
        {16: (10, 100), 80: (0, 100)}, {16: (60, 200), 80: (10, 200)},
        {}, {}, 50.0, 5.0, smt_siblings_map=smt_map, require_affinity_check=True,
        ancestor_ticks_by_cpu={80: 10},
    )
    _require(c_1t_strict["contaminated"] and c_1t_strict["max_smt_sibling_busy_pct"] == 10.0, "1T SMT must stay strict")
    c_smt = evaluate_contamination(
        [16], {16}, [16],
        {16: (10, 100), 80: (0, 100)}, {16: (60, 200), 80: (80, 200)},
        {}, {}, 50.0, 5.0, smt_siblings_map=smt_map, require_affinity_check=True,
    )
    _require(c_smt["contaminated"] and c_smt["max_smt_sibling_busy_pct"] == 80.0, "SMT sibling burner missed")
    c_inc = evaluate_contamination(
        [16], {16}, [16], {16: (10, 100)}, {16: (60, 200)},
        {}, {}, 50.0, 5.0, smt_siblings_map=smt_map, require_affinity_check=True,
    )
    _require(c_inc["contaminated"] and c_inc["incomplete_cpu_counters"], "missing SMT counter missed")
    c_skew = evaluate_contamination(
        [16], {16}, [16], {16: (10, 100)}, {16: (250, 200)}, {}, {}, 0.0, 5.0,
    )
    _require(c_skew["contaminated"] and c_skew["incomplete_cpu_counters"], "busy_d > all_d skew not rejected")
    c_unobs = evaluate_contamination(
        [16], {16}, None, {16: (10, 100)}, {16: (60, 200)},
        {}, {}, 50.0, 5.0, require_affinity_check=True,
    )
    _require(c_unobs["contaminated"] and c_unobs["affinity_unobserved"], "unobserved affinity missed")
    c_empty_obs = evaluate_contamination(
        [16], set(), [16], {16: (10, 100)}, {16: (60, 200)},
        {}, {}, 50.0, 5.0, require_observed_cpus=True,
    )
    _require(c_empty_obs["contaminated"] and c_empty_obs["observed_cpus_empty"], "empty observed_cpus missed")
    c_merr = evaluate_contamination(
        [16], {16}, [16], {16: (10, 100)}, {16: (60, 200)},
        {}, {}, 50.0, 5.0, require_affinity_check=True, monitor_error="malformed stat",
    )
    _require(c_merr["contaminated"] and c_merr["monitor_error"] == "malformed stat", "monitor_error missed")
    c_ok = evaluate_contamination(
        [16], {16}, [16],
        {16: (10, 100), 80: (0, 100)}, {16: (60, 200), 80: (0, 200)},
        {}, {}, 50.0, 5.0, smt_siblings_map=smt_map, require_affinity_check=True, require_observed_cpus=True,
    )
    _require(not c_ok["contaminated"] and c_ok["external_core_util_pct"] == 0.0, "clean sample false positive")
    all64 = set(range(64))
    q_valid, q_agg, q_min = compute_quiet_cpu_stats(
        all64, {c: (0, 1000) for c in all64}, {c: ((50 if c == 33 else 0), 1100) for c in all64}
    )
    _require(q_valid and q_agg > 99.0 and q_min == 50.0, "per-CPU quiet gate missed 1/64 burner")
    q_skew, _, _ = compute_quiet_cpu_stats({0}, {0: (0, 100)}, {0: (200, 150)})
    _require(not q_skew, "compute_quiet_cpu_stats accepted busy_d > all_d")
    # evaluate_quiet_sample: ancestor credit + 1t sshd passes; >5% external daemon or vanished burner fails!
    q_anc = evaluate_quiet_sample(
        monitored_cpus=all64,
        now_load=0.11,
        loadavg_max=0.15,
        ram_ok=True,
        ext_compute=[],
        prev_jiff={c: (0, 1000) for c in all64},
        cur_jiff={c: ((8 if c == 2 else (1 if c == 10 else 0)), 1100) for c in all64},
        prev_ext_tasks={(500, 500): ("sshd", 10, 10)},
        cur_ext_tasks={(500, 500): ("sshd", 11, 10)},
        prev_anc_tasks={(99, 99): ("agy", 100, 2)},
        cur_anc_tasks={(99, 99): ("agy", 108, 2)},
    )
    _require(q_anc["interval_clean"] and q_anc["min_per_cpu_idle_pct"] >= 99.0, "quiet ancestor/1t-sshd false positive")
    q_bad_ext = evaluate_quiet_sample(
        monitored_cpus=all64,
        now_load=0.11,
        loadavg_max=0.15,
        ram_ok=True,
        ext_compute=[],
        prev_jiff={c: (0, 1000) for c in all64},
        cur_jiff={c: ((10 if c == 10 else 0), 1100) for c in all64},
        prev_ext_tasks={(500, 500): ("daemon", 10, 10)},
        cur_ext_tasks={(500, 500): ("daemon", 20, 10)},
        prev_anc_tasks={},
        cur_anc_tasks={},
    )
    _require(not q_bad_ext["interval_clean"], "10% external daemon must fail quiet sample")

    # 4. Topology & affinity resolution
    topo = discover_host_topology()
    validate_smt_siblings_map(topo.online_cpus, topo.smt_siblings_map)
    synth_topo = HostTopology(
        online_cpus=list(range(128)),
        allowed_cpus=list(range(128)),
        physical_cpus=list(range(64)),
        smt_siblings_of_cpu0={0, 64},
        smt_siblings_map={c: [c % 64, (c % 64) + 64] for c in range(128)},
        ccds=[list(range(i * 8, (i + 1) * 8)) for i in range(8)],
        mem_total_mib=65536.0,
        mem_available_mib=32768.0,
        cpu_model="synthetic",
    )
    _require(resolve_affinity_cpus(synth_topo, "1t_cpu16", 1) == [16], "1t_cpu16 != [16]")
    aff63 = resolve_affinity_cpus(synth_topo, "mt_no_cpu0", 63)
    aff64 = resolve_affinity_cpus(synth_topo, "mt_64t_full", 64)
    _require(len(aff63) == 63 and 0 not in aff63 and 64 not in aff63, "63T affinity invalid")
    _require(len(aff64) == 64 and aff64 == list(range(64)), "64T affinity invalid")
    tiny_topo = dataclasses.replace(
        synth_topo, online_cpus=[0, 1], allowed_cpus=[0, 1], physical_cpus=[0],
        smt_siblings_of_cpu0={0, 1}, smt_siblings_map={0: [0, 1], 1: [0, 1]}, ccds=[[0]],
    )
    _expect_raises(RuntimeError, lambda: resolve_affinity_cpus(tiny_topo, "1t_cpu16", 1), "empty phys_no_0 must fail")
    _expect_raises(RuntimeError, lambda: resolve_affinity_cpus(synth_topo, "mt_no_cpu0", 64), "under-sized mt must fail")

    # 5. Strict bench_serval_v2 parser + ALL R3 cross-field negative checks
    cases = build_microscope_cases(ALL_GROUPS)
    by_id = {c.case_id: c for c in cases}

    s_m2 = (
        "bench_serval_v2 suite=m2 isa=avx512_gfni W=1024 S=1408 loss=10 reorder=16 reorder_inversions=1234 "
        "enc_ws=1718080 dec_ws=3017600 lost=410 lost_recovered=410 lost_unrecovered=0 popped=426 "
        "add_src_n=3686 add_rep_n=590 pop_n=426 "
        "add_src_p10_ns=40.0 add_src_p50_ns=55.0 add_src_p90_ns=80.0 add_src_p99_ns=120.0 "
        "add_rep_p10_ns=200.0 add_rep_p50_ns=350.0 add_rep_p90_ns=600.0 add_rep_p99_ns=900.0 "
        "pop_p50_ns=30.0 pop_p99_ns=65.0 dec_gbs=4.1234 verified=1\n"
    )
    p_m2, e_m2 = parse_and_validate_v2_output(s_m2, by_id["m2_W1024_S1408_L10_R16_avx512_gfni"])
    _require(e_m2 is None and p_m2 is not None and p_m2["reorder_inversions"] == 1234, f"m2 err: {e_m2}")
    for bad_label, bad_out in (
        ("empty", ""),
        ("two_lines", s_m2 + s_m2),
        ("extra_bare_line", "bench_serval_v2\n" + s_m2),
        ("extra_tab_line", "bench_serval_v2\tgarbage\n" + s_m2),
        ("extra_key", s_m2.strip() + " extra_bad=nan\n"),
        ("dup_key", s_m2.replace("verified=1", "verified=1 verified=1")),
        ("nan_val", s_m2.replace("dec_gbs=4.1234", "dec_gbs=nan")),
        ("inf_val", s_m2.replace("dec_gbs=4.1234", "dec_gbs=inf")),
        ("unrecovered", s_m2.replace("lost_unrecovered=0", "lost_unrecovered=1")),
        ("zero_inversions", s_m2.replace("reorder_inversions=1234", "reorder_inversions=0")),
        ("wrong_total_srcs", s_m2.replace("add_src_n=3686", "add_src_n=1000")),
        ("verified_zero", s_m2.replace("verified=1", "verified=0")),
        ("param_mismatch", s_m2.replace("W=1024", "W=128")),
    ):
        _, err = parse_and_validate_v2_output(bad_out, by_id["m2_W1024_S1408_L10_R16_avx512_gfni"])
        _require(err is not None, f"parser accepted invalid m2 output ({bad_label})")

    # Exact consistent R4 fixture (combined_ns == add_mean_ns + emit_mean_ns / cad!)
    def _mk_r4_rec(isa: str, law: str, cad: int, add_mean: float, emit_mean: float) -> Dict[str, Any]:
        comb = add_mean + emit_mean / float(cad)
        line = (
            f"bench_serval_v2 suite=r4 isa={isa} law={law} W=1024 S=1408 cadence={cad} "
            f"rollovers_req=300 rollovers_done=300 enc_ws=1718080 emits=25500 add_total={25500 * cad} late_rx_n=16 "
            f"add_p50_ns=140.0 add_p99_ns=210.0 add_mean_ns={add_mean:.2f} "
            f"copy_p50_ns=28.0 copy_mean_ns=29.00 add_minus_copy_p50_ns=112.0 "
            f"emit_p50_ns=820.0 emit_p90_ns=860.0 emit_p99_ns=890.0 emit_max_ns=930.0 emit_mean_ns={emit_mean:.2f} "
            f"combined_ns={comb:.2f} late_rx_p50_ns=60.0 late_rx_p99_ns=110.0 verified=1\n"
        )
        cid = f"r4_W1024_S1408_{law}_c{cad}_{isa}"
        m, err = parse_and_validate_v2_output(line, by_id[cid])
        _require(err is None and m is not None, f"r4 fixture {cid} failed: {err}")
        return {"group": "r4_sender", "status": "ok", "isa": isa, "metrics": m}

    # Verify R4 combined_ns inconsistency is rejected
    bad_r4_comb = (
        "bench_serval_v2 suite=r4 isa=avx2_gfni law=default W=1024 S=1408 cadence=4 "
        "rollovers_req=300 rollovers_done=300 enc_ws=1718080 emits=25500 add_total=102000 late_rx_n=16 "
        "add_p50_ns=140.0 add_p99_ns=210.0 add_mean_ns=145.00 "
        "copy_p50_ns=28.0 copy_mean_ns=29.00 add_minus_copy_p50_ns=112.0 "
        "emit_p50_ns=820.0 emit_p90_ns=860.0 emit_p99_ns=890.0 emit_max_ns=930.0 emit_mean_ns=825.00 "
        "combined_ns=200.00 late_rx_p50_ns=60.0 late_rx_p99_ns=110.0 verified=1\n"
    )
    _, err_r4c = parse_and_validate_v2_output(bad_r4_comb, by_id["r4_W1024_S1408_default_c4_avx2_gfni"])
    _require(err_r4c is not None, "R4 inconsistent combined_ns must be rejected")

    r4_recs_full: List[Dict[str, Any]] = []
    for cad in R4_ANCHOR_CADENCES:
        r4_recs_full.append(_mk_r4_rec("avx2_gfni", "default", cad, 195.0, 800.0))
        r4_recs_full.append(_mk_r4_rec("avx2_gfni", "r4_d5", cad, 175.0, 800.0))
        # lazy: 30 + 27500/c -> c=16: 1748.75; c=166: 195.66 < default(199.82); c=179: 183.63 > r4_d5(179.47)
        r4_recs_full.append(_mk_r4_rec("avx2_gfni", "lazy_full_scan", cad, 30.0, 27500.0))
    cx = compute_r4_empirical_crossovers(r4_recs_full, [c for c in cases if c.isa == "avx2_gfni"])
    _require(
        cx["avx2_gfni"]["default_vs_lazy"]["status"] == "crossover_found"
        and cx["avx2_gfni"]["default_vs_lazy"]["c_star"] == 166,
        f"unexpected crossover result: {cx}",
    )
    _require(
        cx["avx2_gfni"]["r4_d5_vs_lazy"]["status"] == "no_crossover_in_grid"
        and cx["avx2_gfni"]["r4_d5_vs_lazy"]["c_star"] is None,
        "expected no_crossover_in_grid for r4_d5",
    )
    cx_miss = compute_r4_empirical_crossovers(r4_recs_full[1:], [c for c in cases if c.isa == "avx2_gfni"])
    _require(
        cx_miss["avx2_gfni"]["default_vs_lazy"]["status"] == "missing_data"
        and 4 in cx_miss["avx2_gfni"]["default_vs_lazy"]["missing_law_cadences"],
        "incomplete c* grid must report missing_data",
    )

    # T32 exact emits check (reps=20, burst=3 -> 20 * (160 // 15) * 3 = 600 emits; smoke emits=60 MUST FAIL!)
    s_t32 = (
        "bench_serval_v2 suite=t32 isa=avx512_gfni W=64 S=64 burst=3 enc_ws=5440 dec_ws=24448 "
        "emits=600 t32_wire_bytes_emitted=40200 len_mix_mask=0x1f "
        "add_p50_ns=22.0 add_p99_ns=40.0 emit_p10_ns=180.0 emit_p50_ns=260.0 emit_p90_ns=340.0 "
        "emit_p99_ns=410.0 emit_max_ns=440.0 dec_rep_p50_ns=510.0 dec_rep_p99_ns=820.0 pop_p50_ns=15.0 verified=1\n"
    )
    p_t32, e_t32 = parse_and_validate_v2_output(s_t32, by_id["t32_W64_S64_e3_avx512_gfni"])
    _require(e_t32 is None and p_t32 is not None and p_t32["emits"] == 600, f"t32 err: {e_t32}")
    _, e_t32_smoke = parse_and_validate_v2_output(
        s_t32.replace("emits=600 t32_wire_bytes_emitted=40200", "emits=60 t32_wire_bytes_emitted=4020"),
        by_id["t32_W64_S64_e3_avx512_gfni"],
    )
    _require(e_t32_smoke is not None, "T32 smoke-sized emits=60 must fail on reps=20 case")

    # PC exact cross-field check (145856 + 1026 * 1408 = 1590464, ram_ratio = 1.10312)
    s_pc = (
        "bench_serval_v2 suite=pc isa=avx512_gfni K=1024 S=1408 g=1 loss=99 ovh=0 "
        "lost_cnt=1014 enc_rep_cnt=1014 ws_bytes=145856 logical_ram_bytes=1590464 padded_ram_bytes=1590464 ram_ratio=1.10312 "
        "enc_p50_us=285.10 enc_p99_us=295.00 enc_gbs=5.0571 "
        "dec_p10_us=290.00 dec_p50_us=295.40 dec_p90_us=305.00 dec_p99_us=312.00 "
        "dec_gbs=4.8808 dec_cyc_per_pkt=1298.50 tsc_ghz=4.5000 verified=1\n"
    )
    p_pc, e_pc = parse_and_validate_v2_output(s_pc, by_id["pc_K1024_S1408_g1_L99_p0_avx512_gfni"])
    _require(e_pc is None and p_pc is not None and p_pc["logical_ram_bytes"] == 1590464, f"pc err: {e_pc}")
    for bad_lbl, bad_pc in (
        ("na_tsc", s_pc.replace("dec_cyc_per_pkt=1298.50", "dec_cyc_per_pkt=NA")),
        ("bad_lost_cnt", s_pc.replace("lost_cnt=1014", "lost_cnt=999")),
        ("bad_padded", s_pc.replace("padded_ram_bytes=1590464", "padded_ram_bytes=1590528")),
        ("bad_ratio", s_pc.replace("ram_ratio=1.10312", "ram_ratio=1.25000")),
    ):
        _, e_b = parse_and_validate_v2_output(bad_pc, by_id["pc_K1024_S1408_g1_L99_p0_avx512_gfni"])
        _require(e_b is not None, f"PC parser accepted {bad_lbl}")

    # 6. Case suite completeness, explicit 63T/64T existence & verbatim reps_override
    ids = [c.case_id for c in cases]
    _require(len(ids) == len(set(ids)), "duplicate case_id")
    _require("v1_diode_63T_avx512_gfni" in by_id and "v1_diode_64T_avx512_gfni" in by_id, "missing 63T/64T pair")
    ovr_cases = build_microscope_cases(["pc_block"], reps_override=25)
    _require(all(c.params["reps"] == 25 for c in ovr_cases), "explicit reps_override must not be silently capped")
    for c in cases:
        if c.threads == 64:
            _require(c.affinity_policy == "mt_64t_full", "64T must use mt_64t_full")
            _require(c.case_id.replace("_64T", "_63T") in by_id, "64T missing paired 63T")
        if c.threads == 63:
            _require(c.affinity_policy == "mt_no_cpu0", "63T must use mt_no_cpu0")
    for grp in ALL_GROUPS:
        _require(any(c.group == grp for c in cases), f"empty group {grp}")

    # 7. Strict meminfo parsing, ragged CSV rejection, artifact promotion, and full CSV round-trip
    with tempfile.TemporaryDirectory(prefix="serval_microscope_selftest_") as td:
        td_p = pathlib.Path(td)
        fake_mem = td_p / "meminfo"
        fake_mem.write_text("MemTotal:       16777216 kB\nMemAvailable:    2097152 kB\n", encoding="utf-8")
        ok_ram, avail_g, _ = check_free_ram_gib(4.0, fake_mem)
        _require(not ok_ram and abs(avail_g - 2.0) < 1e-6, "RAM admission failed to reject 2GiB < 4GiB")
        ok_ram2, _, _ = check_free_ram_gib(1.5, fake_mem)
        _require(ok_ram2, "RAM admission false rejection")
        # Bad meminfo cases: non-kB unit, duplicate, Avail > Total, NaN
        for bad_m_lbl, bad_m_txt in (
            ("non_kB", "MemTotal: 16777216 MB\nMemAvailable: 2097152 kB\n"),
            ("dup", "MemTotal: 16777216 kB\nMemTotal: 16777216 kB\nMemAvailable: 2097152 kB\n"),
            ("avail_gt_total", "MemTotal: 1000 kB\nMemAvailable: 2000 kB\n"),
            ("nan", "MemTotal: nan kB\nMemAvailable: 2000 kB\n"),
        ):
            bm = td_p / f"mem_{bad_m_lbl}"
            bm.write_text(bad_m_txt, encoding="utf-8")
            _expect_raises(RuntimeError, lambda p=bm: read_meminfo_mib(p), f"meminfo accepted {bad_m_lbl}")

        att_dir = td_p / "att"
        att_dir.mkdir()
        final_raw = td_p / "raw_csv_run"
        siamese_case = by_id["siamese_mode2_1T_progressive"]
        ok_art0, _, _ = validate_and_promote_artifacts(siamese_case, att_dir, final_raw)
        _require(not ok_art0, "missing siamese CSV must fail")
        (att_dir / "siamese_progressive.csv").write_text("col1,col2\n", encoding="utf-8")
        ok_art1, _, _ = validate_and_promote_artifacts(siamese_case, att_dir, final_raw)
        _require(not ok_art1, "header-only CSV must fail")
        # Ragged column count must fail (P2-5)
        (att_dir / "siamese_progressive.csv").write_text("col1,col2\n10,20,30\n", encoding="utf-8")
        ok_art_rag, _, _ = validate_and_promote_artifacts(siamese_case, att_dir, final_raw)
        _require(not ok_art_rag, "ragged CSV row must fail")
        (att_dir / "siamese_progressive.csv").write_text("col1,col2\n10,20\n", encoding="utf-8")
        ok_art2, err_art2, meta2 = validate_and_promote_artifacts(siamese_case, att_dir, final_raw)
        _require(
            ok_art2 and err_art2 is None and meta2["csv_data_rows"] == 1
            and (final_raw / "siamese_progressive.csv").is_file(),
            "valid artifact promotion failed",
        )

        # Full CSV value round-trip (verify blank logical/padded RAM on M2!)
        csv_p = td_p / "out.csv"
        m2_sum = summarize_primary_metrics(by_id["m2_W1024_S1408_L10_R16_avx512_gfni"], p_m2, None)
        _require(
            m2_sum["codec_logical_ram_bytes"] is None and m2_sum["codec_padded_ram_bytes"] is None,
            "M2 must leave logical/padded RAM blank",
        )
        rec_sample = {
            "case_id": "pc_K1024_S1408_g1_L99_p0_avx512_gfni",
            "group": "pc_block",
            "status": "ok",
            **summarize_primary_metrics(by_id["pc_K1024_S1408_g1_L99_p0_avx512_gfni"], p_pc, None),
        }
        digest = write_csv_report(csv_p, [rec_sample])
        _require(len(digest) == 64, "invalid CSV SHA-256")
        with open(csv_p, "r", encoding="utf-8", newline="") as fh:
            rows = list(csv.DictReader(fh))
        _require(len(rows) == 1, "expected 1 CSV data row")
        _require(
            rows[0]["case_id"] == rec_sample["case_id"]
            and rows[0]["codec_logical_ram_bytes"] == "1590464"
            and rows[0]["primary_metric_val"] == "4.8808"
            and rows[0]["p50_metric_name"] == "dec_p50_us"
            and rows[0]["verified"] == "1",
            f"CSV value round-trip mismatch: {rows[0]}",
        )

    print(
        f"SELF_TEST PASS: {len(cases)} Serval Microscope-0 cases across {len(ALL_GROUPS)} groups "
        f"(phys_cpus={len(topo.physical_cpus)}, 63T/64T paired, -O-safe, all R3 invariants verified)."
    )
    return 0


def _build_report_payload(
    args: argparse.Namespace,
    ts: str,
    csv_name: str,
    csv_sha256: str,
    raw_csv_dir_name: str,
    topo: HostTopology,
    preflight: Dict[str, Any],
    cases: Sequence[ServalBenchCase],
    records: Sequence[Dict[str, Any]],
) -> Dict[str, Any]:
    planned_count = len(cases)
    completed_count = len(records)
    return {
        "schema_version": 3,
        "tag": args.tag,
        "timestamp_utc": ts,
        "csv_file": csv_name,
        "csv_sha256": csv_sha256,
        "raw_csv_dir": raw_csv_dir_name,
        "host": {
            "hostname": socket.gethostname(),
            "cpu_model": topo.cpu_model,
            "physical_cpus": format_cpu_list(topo.physical_cpus),
            "online_cpus": format_cpu_list(topo.online_cpus),
            "ccd_count": len(topo.ccds),
            "cpu0_smt_siblings": sorted(topo.smt_siblings_of_cpu0),
            "mem_total_mib": round(topo.mem_total_mib, 2),
            "mem_available_mib": round(topo.mem_available_mib, 2),
        },
        "preflight": preflight,
        "summary": {
            "planned_cases": planned_count,
            "completed_cases": completed_count,
            "skipped_cases": max(0, planned_count - completed_count),
            "ok_cases": sum(1 for r in records if r["status"] == "ok"),
            "failed_cases": sum(1 for r in records if r["status"] != "ok"),
            "r4_empirical_crossovers": compute_r4_empirical_crossovers(records, cases),
        },
        "records": list(records),
    }


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = parse_args(argv)
    err = validate_args(args)
    if err is not None:
        print(f"ERROR: {err}", file=sys.stderr)
        return 2
    if args.self_test:
        return run_self_test()

    if args.groups.strip().lower() == "all":
        selected_groups = list(ALL_GROUPS)
    else:
        selected_groups = [g.strip() for g in args.groups.split(",")]

    try:
        topo = discover_host_topology()
    except RuntimeError as exc:
        print(f"ERROR: topology discovery failed: {exc}", file=sys.stderr)
        return 1

    cases = build_microscope_cases(selected_groups, args.reps_override, args.rollovers_override)

    resolved_cpus_by_id: Dict[str, List[int]] = {}
    for c in cases:
        try:
            resolved_cpus_by_id[c.case_id] = resolve_affinity_cpus(topo, c.affinity_policy, c.threads)
        except (RuntimeError, ValueError) as exc:
            print(f"ERROR: affinity resolution failed for {c.case_id}: {exc}", file=sys.stderr)
            return 2

    if args.dry_run:
        counts: Dict[str, int] = {}
        for c in cases:
            counts[c.group] = counts.get(c.group, 0) + 1
        dry_run_raw_dir = args.output_dir / f"raw_csv_{args.tag}_<utc>_{os.getpid()}"
        print(f"=== Serval Mode-B Microscope Dry-Run (tag={args.tag}) ===")
        print(f"host            : {socket.gethostname()} | {topo.cpu_model}")
        print(
            f"topology        : {len(topo.physical_cpus)} physical cores / "
            f"{len(topo.online_cpus)} online CPUs ({len(topo.allowed_cpus)} allowed) / "
            f"{len(topo.ccds)} CCDs (CPU0+SMT={sorted(topo.smt_siblings_of_cpu0)})"
        )
        print(
            f"quiet_gate      : loadavg_1m <= {args.loadavg_max:.2f} sustained {args.quiet_seconds}s, "
            f"free_ram >= {args.min_free_ram_gib:.1f} GiB, 0 external compute, "
            f"contamination <= {args.contamination_max_pct:.1f}% (max_retries={args.max_retries})"
        )
        siamese_bin = (args.competitors_dir / "mode2" / "bench_siamese").resolve()
        print(f"bench_serval_v2 : {(args.build_dir / 'bench_serval_v2').resolve()}")
        print(f"bench_rateless  : {(args.build_dir / 'bench_rateless').resolve()}")
        print(f"bench_siamese   : {siamese_bin} (exists={siamese_bin.exists()})")
        print(f"run_raw_csv_dir : {dry_run_raw_dir.resolve()} (exclusive per-run isolation)")
        print(f"total_cases     : {len(cases)} across {len(selected_groups)} groups")
        for g in selected_groups:
            print(f"  - {g:<16s}: {counts.get(g, 0):3d} cases")
        print("\nSample pinned commands (first 2 per v2 sweep, ALL v1_nonreg & siamese_comp):")
        shown: Dict[str, int] = {}
        for c in cases:
            limit = 100 if c.group in ("v1_nonreg", "siamese_comp") else 2
            n = shown.get(c.group, 0)
            if n >= limit:
                continue
            shown[c.group] = n + 1
            cpus = resolved_cpus_by_id[c.case_id]
            sample_att = dry_run_raw_dir / ".attempts" / f"{c.case_id}_attempt1"
            cmd = build_command_for_case(c, args.build_dir, args.competitors_dir, sample_att)
            print(f"  [{c.case_id}] taskset -c {format_cpu_list(cpus)} {' '.join(cmd)}")
        print("\nDRY_RUN OK (0 benchmarks executed).")
        return 0

    # Live Mode-B preconditions (exact online == allowed check!)
    if set(topo.allowed_cpus) != set(topo.online_cpus):
        print(
            f"ERROR: Mode-B microscope must be launched unpinned ({len(topo.allowed_cpus)}/"
            f"{len(topo.online_cpus)} online CPUs currently allowed).",
            file=sys.stderr,
        )
        return 2

    needed_tools = {c.tool for c in cases}
    for tool in sorted(needed_tools):
        p = (
            (args.competitors_dir / "mode2" / "bench_siamese").resolve()
            if tool == "bench_siamese"
            else (args.build_dir / tool).resolve()
        )
        if not p.is_file():
            print(f"ERROR: required binary not found: {p}", file=sys.stderr)
            return 1

    print(
        f"[preflight] Waiting for quiet Mode-B window: 1-min loadavg <= {args.loadavg_max:.2f} "
        f"for {args.quiet_seconds}s, free_ram >= {args.min_free_ram_gib:.1f} GiB, 0 external compute...",
        flush=True,
    )
    preflight = wait_for_quiet_host(
        topo.physical_cpus,
        args.loadavg_max,
        args.quiet_seconds,
        args.preflight_timeout,
        min_free_ram_gib=args.min_free_ram_gib,
        smt_siblings_map=topo.smt_siblings_map,
        online_cpus=topo.online_cpus,
    )
    if not preflight["passed"]:
        print(f"ERROR: Quiet pre-flight failed: {preflight}", file=sys.stderr)
        return 1
    print(
        f"[preflight] PASS in {preflight['wait_elapsed_s']}s "
        f"(loadavg={preflight['final_loadavg_1m']}, idle={preflight['final_idle_pct']}%, "
        f"min_cpu_idle={preflight['final_min_per_cpu_idle_pct']}%, "
        f"avail_ram={preflight['final_avail_ram_gib']} GiB).",
        flush=True,
    )

    ts = datetime.datetime.now(datetime.timezone.utc).strftime("%Y%m%d_%H%M%SZ")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    # [SC0-R2-P0-4] Exclusive run-scoped artifact directory (no cross-run overwrite or race!)
    run_raw_dir = args.output_dir / f"raw_csv_{args.tag}_{ts}_{os.getpid()}"
    run_raw_dir.mkdir(parents=True, exist_ok=False)
    attempts_root = run_raw_dir / ".attempts"
    attempts_root.mkdir(parents=True, exist_ok=False)

    json_path = args.output_dir / f"serval_microscope_{args.tag}_{ts}_{os.getpid()}.json"
    csv_path = args.output_dir / f"serval_microscope_{args.tag}_{ts}_{os.getpid()}.csv"
    ckpt_path = args.output_dir / f"serval_microscope_{args.tag}_{ts}_{os.getpid()}.checkpoint.json"

    records: List[Dict[str, Any]] = []
    any_failure = False
    abort_noisy = False

    for idx, case in enumerate(cases, start=1):
        cpus = resolved_cpus_by_id[case.case_id]
        attempts: List[Dict[str, Any]] = []
        quiet_requals: List[Dict[str, Any]] = []
        final_run: Optional[Dict[str, Any]] = None
        final_attempt_dir: Optional[pathlib.Path] = None
        final_cmd: List[str] = []
        low_ram_error: Optional[str] = None
        monitor_exc_error: Optional[str] = None
        metrics: Dict[str, Any] = {}
        parse_error: Optional[str] = None
        artifact_verified: Optional[bool] = None
        artifact_meta: Dict[str, Any] = {}
        status = "monitor_exception"

        # [SC0-R2-P1-10] Full per-case exception boundary so failing case & retry logs are ALWAYS persisted!
        try:
            for attempt in range(1, args.max_retries + 2):
                # [SC0-R2-P1-11] Clear stale final_run before starting attempt k!
                final_run = None
                final_attempt_dir = None

                # [SC0-R2-P1-7] Revalidate live parent affinity before every attempt!
                live_parent_aff = set(os.sched_getaffinity(0))
                if live_parent_aff != set(topo.online_cpus):
                    monitor_exc_error = (
                        f"parent affinity drifted before attempt {attempt}: "
                        f"{format_cpu_list(sorted(live_parent_aff))} != {format_cpu_list(topo.online_cpus)}"
                    )
                    attempts.append({"attempt": attempt, "status": "monitor_exception", "error": monitor_exc_error})
                    break

                ram_ok, avail_gib, _ = check_free_ram_gib(args.min_free_ram_gib)
                if not ram_ok:
                    low_ram_error = (
                        f"free RAM {avail_gib:.2f} GiB < required {args.min_free_ram_gib:.2f} GiB"
                    )
                    attempts.append({"attempt": attempt, "status": "low_ram_aborted", "error": low_ram_error})
                    break

                attempt_dir = attempts_root / f"{case.case_id}_attempt{attempt}"
                if attempt_dir.exists():
                    shutil.rmtree(attempt_dir)
                attempt_dir.mkdir(parents=True, exist_ok=True)
                cmd = build_command_for_case(case, args.build_dir, args.competitors_dir, attempt_dir)
                final_cmd = cmd
                final_attempt_dir = attempt_dir

                run_res = run_monitored_command(
                    cmd,
                    cpus,
                    args.contamination_max_pct,
                    smt_siblings_map=topo.smt_siblings_map,
                    online_cpus=topo.online_cpus,
                    case_timeout_seconds=args.case_timeout_seconds,
                )
                # [SC0-R2-P1-11] Persist complete per-attempt diagnostics
                attempts.append(
                    {
                        "attempt": attempt,
                        "returncode": run_res["returncode"],
                        "timed_out": run_res["timed_out"],
                        "wall_s": run_res["wall_s"],
                        "bench_cpu_s": run_res["bench_cpu_s"],
                        "poll_count": run_res["poll_count"],
                        "peak_rss_kib": run_res["peak_rss_kib"],
                        "observed_affinity": run_res["observed_affinity"],
                        "observed_cpus": run_res["observed_cpus"],
                        "target_cpu_total_ticks": run_res["target_cpu_total_ticks"],
                        "target_cpu_busy_ticks": run_res["target_cpu_busy_ticks"],
                        "worst_ext_cpu": run_res["worst_ext_cpu"],
                        "external_core_util_pct": run_res["external_core_util_pct"],
                        "procstat_ext_util_pct": run_res["procstat_ext_util_pct"],
                        "procstat_single_core_bound_pct": run_res["procstat_single_core_bound_pct"],
                        "max_per_cpu_ext_task_pct": run_res["max_per_cpu_ext_task_pct"],
                        "max_unobserved_cpu_busy_pct": run_res["max_unobserved_cpu_busy_pct"],
                        "max_smt_sibling_busy_pct": run_res["max_smt_sibling_busy_pct"],
                        "zero_tick_sample": run_res["zero_tick_sample"],
                        "incomplete_cpu_counters": run_res["incomplete_cpu_counters"],
                        "affinity_unobserved": run_res["affinity_unobserved"],
                        "affinity_mask_mismatch": run_res["affinity_mask_mismatch"],
                        "affinity_violation_cpus": run_res["affinity_violation_cpus"],
                        "observed_cpus_empty": run_res["observed_cpus_empty"],
                        "monitor_error": run_res["monitor_error"],
                        "contaminated": run_res["contaminated"],
                        "external_culprits": run_res["external_culprits"],
                    }
                )
                final_run = run_res
                if run_res["returncode"] != 0 or not run_res["contaminated"]:
                    break
                if attempt <= args.max_retries:
                    print(
                        f"  [retry {attempt}/{args.max_retries}] {case.case_id} contaminated "
                        f"(ext={run_res['external_core_util_pct']:.2f}%); re-qualifying quiet window...",
                        flush=True,
                    )
                    recheck = wait_for_quiet_host(
                        topo.physical_cpus,
                        args.loadavg_max,
                        min(args.quiet_seconds, 10),
                        args.preflight_timeout,
                        min_free_ram_gib=args.min_free_ram_gib,
                        smt_siblings_map=topo.smt_siblings_map,
                        online_cpus=topo.online_cpus,
                        check_loadavg=False,
                    )
                    quiet_requals.append({"phase": f"retry_{attempt}", **recheck})
                    if not recheck["passed"]:
                        abort_noisy = True
                        break

            # Classify this case's own outcome before post-exhaustion requalification
            if low_ram_error is not None:
                status = "low_ram_aborted"
                abort_noisy = True
            elif monitor_exc_error is not None or final_run is None:
                status = "monitor_exception"
            elif final_run["timed_out"]:
                status = "timeout_error"
            elif final_run["returncode"] != 0:
                status = "exec_error"
            elif final_run["contaminated"]:
                status = "host_noisy_aborted" if abort_noisy else "contaminated_aborted"
            elif case.tool == "bench_serval_v2":
                parsed_m, p_err = parse_and_validate_v2_output(
                    final_run["stdout"], case, allow_na_tsc=False, allow_smoke_sizes=False
                )
                if p_err is not None or parsed_m is None:
                    status = "parse_or_verify_error"
                    parse_error = p_err
                else:
                    metrics = parsed_m
                    status = "ok"
            else:
                _require(final_attempt_dir is not None, "missing final_attempt_dir")
                ok_art, err_art, meta_art = validate_and_promote_artifacts(
                    case, final_attempt_dir, run_raw_dir  # type: ignore[arg-type]
                )
                artifact_verified = ok_art
                artifact_meta = meta_art
                if not ok_art:
                    status = "missing_or_empty_artifact"
                    parse_error = err_art
                else:
                    status = "ok"

            if (
                final_run is not None
                and final_run["contaminated"]
                and not abort_noisy
                and idx < len(cases)
            ):
                print(
                    f"  [post-exhaustion quiet gate] {case.case_id} remained contaminated; "
                    f"re-qualifying full quiet window before next case...",
                    flush=True,
                )
                recheck_post = wait_for_quiet_host(
                    topo.physical_cpus,
                    args.loadavg_max,
                    min(args.quiet_seconds, 10),
                    args.preflight_timeout,
                    min_free_ram_gib=args.min_free_ram_gib,
                    smt_siblings_map=topo.smt_siblings_map,
                    online_cpus=topo.online_cpus,
                    check_loadavg=False,
                )
                quiet_requals.append({"phase": "post_exhaustion", **recheck_post})
                if not recheck_post["passed"]:
                    abort_noisy = True
        except Exception as exc:  # noqa: BLE001 - intentional fail-closed case boundary
            monitor_exc_error = f"{type(exc).__name__}: {exc}"
            status = "monitor_exception"
            attempts.append({"attempt": len(attempts) + 1, "status": "monitor_exception", "error": monitor_exc_error})

        if status != "ok":
            any_failure = True

        summary_cols = summarize_primary_metrics(case, metrics, artifact_verified)
        if case.tool != "bench_serval_v2" and final_run is not None:
            summary_cols["primary_metric_val"] = final_run["wall_s"]

        rec: Dict[str, Any] = {
            "case_id": case.case_id,
            "group": case.group,
            "label": case.label,
            "tool": case.tool,
            "status": status,
            "isa": metrics.get("isa", case.isa),
            "threads": case.threads,
            "pinned_cpus": final_run["pinned_cpus"] if final_run is not None else format_cpu_list(cpus),
            "observed_cpus": final_run["observed_cpus"] if final_run is not None else "",
            **summary_cols,
            "external_core_util_pct": final_run["external_core_util_pct"] if final_run is not None else None,
            "retries": max(0, len(attempts) - 1),
            "peak_rss_kib": final_run["peak_rss_kib"] if final_run is not None else 0,
            "wall_s": final_run["wall_s"] if final_run is not None else 0.0,
            "cmdline": (
                f"taskset -c {format_cpu_list(cpus)} {' '.join(final_cmd)}" if final_cmd else ""
            ),
            "notes": case.notes,
            "metrics": metrics,
            "artifact_meta": artifact_meta,
            "monitor_attempts": attempts,
            "quiet_requalifications": quiet_requals,
        }
        if parse_error is not None:
            rec["parse_error"] = parse_error
        if low_ram_error is not None:
            rec["low_ram_error"] = low_ram_error
        if monitor_exc_error is not None:
            rec["monitor_exception"] = monitor_exc_error
        if status != "ok" and final_run is not None:
            rec["stderr"] = final_run["stderr"][-1024:]
        records.append(rec)

        write_json_atomic(
            ckpt_path,
            _build_report_payload(
                args, ts, csv_path.name, "", run_raw_dir.name, topo, preflight, cases, records
            ),
        )

        ext_s = (
            f"{final_run['external_core_util_pct']:.2f}%"
            if final_run is not None
            else "NA"
        )
        print(
            f"[{idx}/{len(cases)}] {status:<24s} {case.case_id:<44s} "
            f"{summary_cols['primary_metric_name']}={summary_cols['primary_metric_val']} ext={ext_s}",
            flush=True,
        )
        if abort_noisy:
            break

    # Validate JSON serializability (allow_nan=False) BEFORE committing CSV, and clean up orphaned CSV on error (P2-6)!
    prelim_report = _build_report_payload(
        args, ts, csv_path.name, "", run_raw_dir.name, topo, preflight, cases, records
    )
    _ = json.dumps(prelim_report, indent=2, allow_nan=False)
    csv_sha256 = write_csv_report(csv_path, records)
    try:
        final_report = _build_report_payload(
            args, ts, csv_path.name, csv_sha256, run_raw_dir.name, topo, preflight, cases, records
        )
        write_json_atomic(json_path, final_report)
    except BaseException:
        if csv_path.exists():
            try:
                csv_path.unlink()
            except OSError:
                pass
        raise
    if ckpt_path.exists():
        ckpt_path.unlink()

    print(f"\nWrote JSON: {json_path}")
    print(f"Wrote CSV : {csv_path} (sha256={csv_sha256})")
    return 1 if any_failure else 0


if __name__ == "__main__":
    raise SystemExit(main())
