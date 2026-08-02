"""Report which lighting conditions a LIBERO-Plus dataset actually contains.

Two modes:
  static   - decode the grid parameters a bddl tree's `_light_N` variants select, per task and per
             suite. Answers "what did we ask for" without rendering anything.
  measured - sample one frame per episode of a converted LeRobot dataset and report the brightness
             and colour-cast distribution. Answers "what did we get". With the converter's
             `meta/regen_provenance.json` present it also groups the measurements by the recorded
             diffuse value, which is the end-to-end check that the grid reached the pixels.

Usage:
    python lighting_coverage.py --mode static --bddl-root <.../bddl_files> --suite libero_10
    python lighting_coverage.py --mode measured --dataset <.../xxx_lerobot> [--camera image]

`measured` needs ffmpeg on PATH and pyarrow (the `lam-policies` env); `static` needs neither.
"""

import argparse
import json
import subprocess
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "libero_utils"))

import lighting_grid as lg  # noqa: E402


def static(bddl_root: Path, suite: str):
    per_task = defaultdict(list)
    for path in sorted((bddl_root / suite).glob("*_light_*.bddl")):
        index = lg.index_of(path)
        if index is None:
            continue
        family = lg.family_of(path)
        base = path.stem.rsplit("_light_", 1)[0]
        per_task[base].append(lg.index_to_params(family, index))

    if not per_task:
        print(f"no _light_ bddls under {bddl_root / suite}")
        return
    print(f"{'task':46s} {'n':>4} {'diffuse levels present':>22} {'dirs':>5} {'lit dirs':>8}")
    suite_diffuse = Counter()
    for task, params in sorted(per_task.items()):
        diffuse = Counter(p.diffuse for p in params)
        suite_diffuse.update(diffuse)
        dirs = {p.dir for p in params}
        lit = sum(1 for d in dirs if float(d.split()[2]) < 0)
        print(f"{task[:44]:46s} {len(params):4d} {len(diffuse):22d} {len(dirs):5d} {lit:8d}")
    total = sum(suite_diffuse.values())
    print(f"\n{suite}: {total} variants over {len(per_task)} tasks")
    for value in lg.DIFFUSE:
        count = suite_diffuse.get(value, 0)
        print(f"   diffuse={value:14s} {count:5d}  {count / total:6.1%}"
              f"{'   <-- ABSENT' if not count else ''}")


def _frame(video: Path, frame_index: int) -> np.ndarray | None:
    proc = subprocess.run(
        ["ffmpeg", "-v", "quiet", "-i", str(video), "-vf", f"select=eq(n\\,{frame_index})",
         "-vframes", "1", "-f", "rawvideo", "-pix_fmt", "rgb24", "pipe:"],
        capture_output=True,
    )
    array = np.frombuffer(proc.stdout, dtype=np.uint8)
    return array.reshape(-1, 3).astype(np.float32) if array.size else None


def measured(dataset: Path, camera: str, frame_index: int):
    videos = sorted((dataset / "videos" / f"observation.images.{camera}").rglob("file-*.mp4"))
    if not videos:
        raise SystemExit(f"no videos under {dataset}/videos/observation.images.{camera}")
    stats = []
    for video in videos:
        pixels = _frame(video, frame_index)
        if pixels is None:
            continue
        stats.append((int(video.stem.split("-")[1]), pixels.mean(),
                      pixels[:, 0].mean(), pixels[:, 1].mean(), pixels[:, 2].mean()))
    arr = np.array([s[1:] for s in stats])
    luma = arr[:, 0]
    cast = arr.max(axis=1) - arr.min(axis=1)
    print(f"{len(stats)} episodes measured from {dataset.name}\n")
    print(f"mean luma  min {luma.min():.1f}  p5 {np.percentile(luma, 5):.1f}  "
          f"median {np.median(luma):.1f}  p95 {np.percentile(luma, 95):.1f}  max {luma.max():.1f}")
    print(f"share below luma 60: {(luma < 60).mean():.1%}      above 100: {(luma > 100).mean():.1%}")
    print(f"visible colour cast (max-min channel > 30): {(cast > 30).mean():.1%}")
    edges = np.histogram(luma, bins=10)
    print("\nluma histogram:")
    for lo, count in zip(edges[1], edges[0]):
        print(f"   {lo:6.1f}  {'#' * max(1, round(40 * count / edges[0].max())):40s} {count}")

    provenance = dataset / "meta" / "regen_provenance.json"
    if not provenance.exists():
        print("\n(no meta/regen_provenance.json — cannot group by recorded light params)")
        return
    recorded = json.loads(provenance.read_text())
    groups = defaultdict(list)
    for episode_index, luma_value, r, g, b in stats:
        entry = recorded.get(str(episode_index), {})
        light = json.loads(entry["light_params"]) if "light_params" in entry else None
        if light:
            groups[light["diffuse"]].append((luma_value, max(r, g, b) - min(r, g, b)))
    if not groups:
        print("\n(provenance present but carries no light_params — upstream-variant dataset)")
        return
    print(f"\n{'recorded diffuse':18s} {'n':>5} {'mean luma':>10} {'mean cast':>10}")
    for value in lg.DIFFUSE:
        rows = groups.get(value)
        if rows:
            a = np.array(rows)
            print(f"{value:18s} {len(rows):5d} {a[:, 0].mean():10.1f} {a[:, 1].mean():10.1f}")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--mode", required=True, choices=["static", "measured"])
    p.add_argument("--bddl-root", type=Path)
    p.add_argument("--suite", default="libero_10")
    p.add_argument("--dataset", type=Path)
    p.add_argument("--camera", default="image", help="LeRobot camera key suffix")
    p.add_argument("--frame-index", type=int, default=20)
    a = p.parse_args()
    if a.mode == "static":
        if a.bddl_root is None:
            raise SystemExit("--bddl-root is required for --mode static")
        static(a.bddl_root, a.suite)
    else:
        if a.dataset is None:
            raise SystemExit("--dataset is required for --mode measured")
        measured(a.dataset, a.camera, a.frame_index)
