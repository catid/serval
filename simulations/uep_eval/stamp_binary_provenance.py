#!/usr/bin/env python3
# Copyright (c) 2026 Christopher A. Taylor.  All rights reserved.
# BSD-3-Clause License — see License.md.
"""Record digest-bound build provenance (`<bin>.provenance.json`) at build time (`R43-P2-8`)."""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import subprocess
import sys
from pathlib import Path


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    data_len = 0
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            h.update(chunk)
            data_len += len(chunk)
    if data_len == 0:
        raise RuntimeError(f"Refusing to stamp empty binary: {path}")
    return h.hexdigest()


def git_sha_dirty(worktree: Path) -> str:
    sha = subprocess.check_output(
        ["git", "rev-parse", "--short=12", "HEAD"], cwd=worktree, text=True
    ).strip()
    if not re.fullmatch(r"[0-9a-f]{12}", sha):
        raise RuntimeError(f"Invalid git HEAD SHA '{sha}' in {worktree}")
    dirty = subprocess.check_output(
        ["git", "status", "--porcelain", "-uall"], cwd=worktree, text=True
    ).strip()
    return f"{sha}-dirty" if dirty else sha


def main() -> int:
    ap = argparse.ArgumentParser(description="Write digest-bound <bin>.provenance.json manifest")
    ap.add_argument("--worktree", required=True, help="Exact git source worktree used to build --bin")
    ap.add_argument("--bin", required=True, help="Built binary path to hash and bind")
    ap.add_argument("--out", default="", help="Optional output manifest path (default: <bin>.provenance.json)")
    ap.add_argument("--require-clean", action="store_true", help="Fail closed if worktree is -dirty")
    args = ap.parse_args()

    wt = Path(args.worktree).resolve()
    bpath = Path(args.bin).resolve()
    if not bpath.is_file():
        raise RuntimeError(f"Binary does not exist: {bpath}")
    gsha = git_sha_dirty(wt)
    if args.require_clean and gsha.endswith("-dirty"):
        raise RuntimeError(f"Worktree {wt} is dirty ({gsha}); refusing --require-clean provenance stamp")
    bsha = sha256_file(bpath)
    out_path = Path(args.out).resolve() if args.out else Path(f"{bpath}.provenance.json")
    payload = {
        "git_sha": gsha,
        "bin_sha256": bsha,
        "binary_name": bpath.name,
    }
    out_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
