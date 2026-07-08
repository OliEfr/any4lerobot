"""Enumerate LIBERO-Plus perturbation work items for regeneration.

A work item pairs one perturbation instance with one source Panda demo. It is the unit the
regenerator replays: build the perturbed env, replay the base task's demo actions, record.

Two perturbation families match how the LIBERO-Plus fork applies them:
  - lighting / texture are backed by bddl files. The perturbation lives in the scene, so we enumerate
    the actual ``*_light_*`` / ``*_table_*`` / ``*_tb_*`` bddls and strip the suffix to recover the
    base task. These scene-level changes render into every camera.
  - camera / noise have no bddl files. The fork applies them at runtime from the task name (camera)
    or as a post-render blur (noise), and both affect only ``agentview``. We sample parameters per
    (base task, demo) and generate them only for the default camera set.

This module is pure file/string logic (no robosuite) so it can be unit-tested offline against the
on-disk ``bddl_files`` tree.
"""

import random
import re
from dataclasses import dataclass
from pathlib import Path

# Base task suites we regenerate (libero_90 dropped, matching LIBERO-Plus).
ALL_SUITES = ["libero_object", "libero_spatial", "libero_goal", "libero_10"]

# Perturbation-token -> render dimension. `_table_` and `_tb_` are both "Background Texture".
TEXTURE_TOKENS = ("table", "tb")
LIGHT_TOKENS = ("light",)

# Matches trailing perturbation suffixes such as `_light_44`, `_table_15`, `_tb_21`.
_SUFFIX_RE = re.compile(r"_(light|table|tb)_(\d+)$")

# Camera viewpoint sampling ranges (mirror the LIBERO-Plus perturbation magnitudes).
_CAM_AZIMUTH = (15, 75)      # horizon_view degrees (rotate_around_z)
_CAM_ELEVATION = (15, 75)    # vertical_view degrees (rotate_around_y)
_CAM_SCALE = (1.01, 2.0)     # distance/zoom scale factor
_CAM_ENDROT = (2, 10)        # end_point_rot degrees
_CAM_ENDVERT = (2, 10)       # end_point_vertical degrees

# Sensor-noise severity buckets (1-50): 1-10 motion, 11-20 gaussian, 21-30 zoom, 31-40 fog, 41-50 glass.
_NOISE_MIN, _NOISE_MAX = 1, 50


@dataclass(frozen=True)
class WorkItem:
    """One perturbation instance to replay."""

    dim: str            # "lighting" | "texture" | "camera" | "noise"
    base_suite: str     # e.g. "libero_object"
    base_task: str      # base task name, no perturbation suffix, no "_demo"
    demo_index: int     # which demo_{i} in the base task's source hdf5
    bddl_path: str      # bddl to instantiate (perturbed file for light/texture; base bddl otherwise)
    params: tuple | int | None  # camera: 5-tuple; noise: severity int; light/texture: None


def strip_perturbation_suffix(stem: str) -> tuple[str, str, int] | None:
    """`pick..._light_44` -> ("pick...", "lighting", 44). None if no light/texture suffix."""
    m = _SUFFIX_RE.search(stem)
    if not m:
        return None
    token, idx = m.group(1), int(m.group(2))
    dim = "lighting" if token in LIGHT_TOKENS else "texture"
    return stem[: m.start()], dim, idx


def _base_task_names(bddl_root: Path, suite: str) -> set[str]:
    """Return true base tasks for a suite, derived from its perturbation files.

    Every base task has `_light_`/`_table_`/`_tb_` variants, so the set of names obtained by
    stripping those suffixes is the base-task set. This avoids maintaining an exclusion list for
    other variants (`_add_`, ` copy`, etc.) that also live in the folder.
    """
    names = set()
    for p in (bddl_root / suite).glob("*.bddl"):
        parsed = strip_perturbation_suffix(p.stem)
        if parsed is not None:
            names.add(parsed[0])
    return names


def _bddl_dirs(suite: str, include_mix: bool) -> list[str]:
    return [suite, "libero_mix"] if include_mix else [suite]


def _enumerate_scene_dim(
    dim: str, suite: str, bddl_root: Path, valid_bases: set[str], include_mix: bool
) -> list[WorkItem]:
    """lighting/texture: enumerate perturbed bddl files, map each to its base task by suffix."""
    tokens = LIGHT_TOKENS if dim == "lighting" else TEXTURE_TOKENS
    items: list[WorkItem] = []
    for folder in _bddl_dirs(suite, include_mix):
        d = bddl_root / folder
        if not d.is_dir():
            continue
        for p in sorted(d.glob("*.bddl")):
            parsed = strip_perturbation_suffix(p.stem)
            if parsed is None:
                continue
            base, parsed_dim, idx = parsed
            if parsed_dim != dim:
                continue
            token = _SUFFIX_RE.search(p.stem).group(1)
            if token not in tokens:
                continue
            if base not in valid_bases:
                # `libero_mix` holds tasks from all suites; only keep items owned by this suite.
                continue
            items.append(
                WorkItem(
                    dim=dim,
                    base_suite=suite,
                    base_task=base,
                    demo_index=idx,  # pair variant N with demo N (regenerator clamps to demo count)
                    bddl_path=str(p),
                    params=None,
                )
            )
    return items


def _sample_camera_params(rng: random.Random) -> tuple[int, int, int, int, int]:
    """(horizon, vertical, scale100, end_rot, end_vert) — ints, scale as int(scale*100)."""
    h = rng.randint(*_CAM_AZIMUTH)
    v = rng.randint(*_CAM_ELEVATION)
    scale100 = int(round(rng.uniform(*_CAM_SCALE) * 100))
    endrot = rng.randint(*_CAM_ENDROT)
    endvert = rng.randint(*_CAM_ENDVERT)
    return (h, v, scale100, endrot, endvert)


def _enumerate_runtime_dim(
    dim: str, suite: str, bddl_root: Path, valid_bases: set[str], samples_per_demo: int,
    demos_per_task: int, rng: random.Random,
) -> list[WorkItem]:
    """camera/noise: sample params per (base task, demo). No bddl files exist for these dims.

    `demos_per_task` bounds how many demos we sample per base task; the regenerator clamps
    demo_index to the source hdf5's actual demo count at run time.
    """
    items: list[WorkItem] = []
    for base in sorted(valid_bases):
        base_bddl = bddl_root / suite / f"{base}.bddl"
        for demo_index in range(demos_per_task):
            for _ in range(samples_per_demo):
                if dim == "camera":
                    params: tuple | int = _sample_camera_params(rng)
                else:  # noise
                    params = rng.randint(_NOISE_MIN, _NOISE_MAX)
                items.append(
                    WorkItem(
                        dim=dim, base_suite=suite, base_task=base, demo_index=demo_index,
                        bddl_path=str(base_bddl), params=params,
                    )
                )
    return items


def enumerate_work_items(
    dim: str,
    suite: str,
    bddl_root,
    *,
    include_mix: bool = True,
    cap_per_dim: int | None = None,
    demos_per_task: int = 50,
    seed: int = 0,
) -> list[WorkItem]:
    """Enumerate work items for one (dim, suite).

    - lighting/texture: iterate the perturbed bddls (per-suite [+ libero_mix]); one item per file.
    - camera/noise: sample params per (base task, demo); `include_mix` doubles samples_per_demo
      (1 -> 2) to roughly match the ~2x instance count that mix adds to the scene dims.
    """
    bddl_root = Path(bddl_root)
    valid_bases = _base_task_names(bddl_root, suite)
    rng = random.Random((seed, dim, suite).__hash__())

    if dim in ("lighting", "texture"):
        items = _enumerate_scene_dim(dim, suite, bddl_root, valid_bases, include_mix)
    elif dim in ("camera", "noise"):
        samples_per_demo = 2 if include_mix else 1
        items = _enumerate_runtime_dim(
            dim, suite, bddl_root, valid_bases, samples_per_demo, demos_per_task, rng
        )
    else:
        raise ValueError(f"unknown dim {dim!r}")

    if cap_per_dim is not None and len(items) > cap_per_dim:
        items = rng.sample(items, cap_per_dim)
    return items


if __name__ == "__main__":
    # Offline self-test against the on-disk bddl tree.
    import argparse
    from collections import Counter

    ap = argparse.ArgumentParser()
    ap.add_argument("--bddl-root", required=True, help="path to libero/libero/bddl_files")
    ap.add_argument("--suite", default="libero_object", choices=ALL_SUITES)
    ap.add_argument("--include-mix", action="store_true", default=True)
    ap.add_argument("--no-include-mix", dest="include_mix", action="store_false")
    ap.add_argument("--cap-per-dim", type=int, default=None)
    args = ap.parse_args()

    root = Path(args.bddl_root)
    print(f"base tasks in {args.suite}: {len(_base_task_names(root, args.suite))}")
    for dim in ("lighting", "texture", "camera", "noise"):
        items = enumerate_work_items(
            dim, args.suite, root, include_mix=args.include_mix, cap_per_dim=args.cap_per_dim
        )
        by_task = Counter(it.base_task for it in items)
        ex = items[0] if items else None
        print(f"\n[{dim}] {len(items)} items across {len(by_task)} base tasks")
        if ex:
            print(f"  example: base={ex.base_task!r} demo={ex.demo_index} "
                  f"params={ex.params} bddl={Path(ex.bddl_path).name}")
