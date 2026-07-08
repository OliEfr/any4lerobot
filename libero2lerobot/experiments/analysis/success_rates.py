"""Success-rate / telemetry summary for regeneration metainfo JSONs.

Works on both formats (same two-level nesting, success leaf):
  - standard regen:  {task(.name or language): {demo_i: {success, start_error, track_err_*, ...}}}
  - plus regen:      {base_task: {"<instance_bddl>::demo_i": {success, ...}}}

Usage:
    python success_rates.py <metainfo.json | dir | glob> [...] [--per-task]

Example (pilot go/no-go):
    python success_rates.py ~/repos/lam-repos/liberoplus_regen/pilot_*_metainfo.json
"""

import argparse
import glob
import json
import os
import sys

import numpy as np


def collect(path):
    with open(path) as f:
        data = json.load(f)
    rows = []
    for task, eps in data.items():
        for key, e in eps.items():
            rows.append((task, key, e))
    return rows


def summarize(name, rows, per_task=False):
    def stats(rs):
        done = [e for _, _, e in rs if "success" in e]
        succ = sum(e["success"] for e in done)
        skipped = sum(1 for e in done if e.get("skipped_unreachable_start"))
        errors = sum(1 for _, _, e in rs if "error" in e)
        replayed = len(done) - skipped
        parts = [f"{succ}/{replayed} success ({succ / replayed * 100:.1f}%)" if replayed else "0 replayed"]
        if skipped:
            parts.append(f"{skipped} skipped-unreachable")
        if errors:
            parts.append(f"{errors} errors")
        tr = [e["track_err_mean"] for e in done if "track_err_mean" in e]
        cf = [e["clipped_frac"] for e in done if "clipped_frac" in e]
        tail = [e["tail_steps_used"] for e in done if e.get("tail_steps_used")]
        if tr:
            parts.append(f"track_err {np.mean(tr):.3f}m")
        if cf:
            parts.append(f"clipped {np.mean(cf) * 100:.1f}%")
        if tail:
            parts.append(f"tail used in {len(tail)} eps")
        return " | ".join(parts)

    print(f"{name}: {stats(rows)}")
    if per_task:
        by_task = {}
        for task, key, e in rows:
            by_task.setdefault(task, []).append((task, key, e))
        for task in sorted(by_task):
            print(f"  {task[:70]:<70} {stats(by_task[task])}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("paths", nargs="+", help="metainfo JSON files, dirs, or globs")
    ap.add_argument("--per-task", action="store_true")
    args = ap.parse_args()

    files = []
    for p in args.paths:
        if os.path.isdir(p):
            files += sorted(glob.glob(os.path.join(p, "*metainfo*.json")))
        else:
            files += sorted(glob.glob(p)) or [p]
    if not files:
        sys.exit("no metainfo files matched")
    for f in files:
        summarize(os.path.basename(f).replace("_metainfo.json", ""), collect(f), args.per_task)


if __name__ == "__main__":
    main()
