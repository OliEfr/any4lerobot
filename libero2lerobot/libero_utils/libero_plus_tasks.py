"""Enumerate LIBERO-Plus perturbation work items for regeneration.

A work item pairs one perturbation instance with one source Panda demo. It is the unit the
regenerator replays: build the perturbed env, replay the base task's demo actions, record.

Two perturbation families match how the LIBERO-Plus fork applies them:
  - lighting / texture / language are backed by bddl files. We enumerate the actual
    ``*_light_*`` / ``*_table_*`` / ``*_tb_*`` / ``*_language_*`` bddls and strip the suffix to
    recover the base task. lighting/texture change the scene (render into every camera); language
    changes only the instruction (physics identical to the base scene).
  - camera / noise have no bddl files. The fork applies them at runtime from the task name (camera)
    or as a post-render blur (noise), and both affect only ``agentview``. We assign parameters per
    (base task, demo); valid for any camera set that includes agentview.

This module is pure file/string logic (no robosuite) so it can be unit-tested offline against the
on-disk ``bddl_files`` tree.
"""

import json
import random
import re
from dataclasses import dataclass
from pathlib import Path

import lighting_grid

# Base task suites we regenerate (libero_90 dropped, matching LIBERO-Plus).
ALL_SUITES = ["libero_object", "libero_spatial", "libero_goal", "libero_10"]

# Scene/instruction dims backed by bddl files. Each maps to the filename tokens that identify its
# perturbed variants (`_table_`/`_tb_` are both "Background Texture"; language changes only the
# instruction; add-object adds one free-body distractor, so the perturbed env has one extra object
# joint and the runner must transplant the demo state onto it — see init_add_object_episode).
SCENE_DIM_TOKENS = {
    "lighting": ("light",),
    "texture": ("table", "tb"),
    "language": ("language",),
    "add_object": ("add",),
}
# Inverse: perturbation token -> dim.
_TOKEN_TO_DIM = {tok: dim for dim, toks in SCENE_DIM_TOKENS.items() for tok in toks}

# Which scene dims could pull libero_mix if it were re-enabled (off by default; see enumerate_work_items).
DIM_INCLUDES_MIX = {"lighting": True, "texture": True, "language": False, "add_object": False}

# Distinct source demos replayed per scene-dim variant (2 -> 1000/dim: 500 variants x 2 trajectories).
DEMOS_PER_VARIANT_DEFAULT = 2
_NOMINAL_DEMOS = 50  # demos/base task in standard LIBERO; only spreads the demo picks apart.

# Episodes per task under `lighting_variants="grid"`. 50 cells (7 lit diffuse levels x 7 downward
# directions, plus one lamps-off cell) x 2 reps. see lighting_grid.stratified_indices
LIGHTING_GRID_PER_TASK_DEFAULT = 100

# camera/noise viewpoints / severities sampled per (base task, demo); fixed, independent of the mix flag.
RUNTIME_SAMPLES_PER_DEMO = 2

# Matches trailing perturbation suffixes such as `_light_44`, `_table_15`, `_tb_21`, `_language_7`.
_SUFFIX_RE = re.compile(r"_(" + "|".join(_TOKEN_TO_DIM) + r")_(\d+)$")

# Runtime dims (no bddl files; synthesized in the task name at replay time).
RUNTIME_DIMS = ("camera", "noise")

# Sensor-noise severity buckets (1-50): 1-10 motion, 11-20 gaussian, 21-30 zoom, 31-40 fog, 41-50 glass.
_NOISE_MIN, _NOISE_MAX = 1, 50


@dataclass(frozen=True)
class WorkItem:
    """One perturbation instance to replay."""

    dim: str            # "lighting" | "texture" | "language" | "camera" | "noise"
    base_suite: str     # e.g. "libero_object"
    base_task: str      # base task name, no perturbation suffix, no "_demo"
    demo_index: int     # which demo_{i} in the base task's source hdf5
    bddl_path: str      # bddl to instantiate (perturbed file for scene dims; base bddl otherwise)
    params: tuple | int | None  # camera: 5-tuple; noise: severity int; scene dims: None


def strip_perturbation_suffix(stem: str) -> tuple[str, str, int] | None:
    """`pick..._light_44` -> ("pick...", "lighting", 44). None if no scene-dim suffix.

    Recognizes lighting/texture/language/add_object tokens (SCENE_DIM_TOKENS). Other variants
    (` copy`, `_levelX_sampleY`, robot-init) don't match and leave the base name intact.
    """
    m = _SUFFIX_RE.search(stem)
    if not m:
        return None
    token, idx = m.group(1), int(m.group(2))
    return stem[: m.start()], _TOKEN_TO_DIM[token], idx


def _base_task_names(bddl_root: Path, suite: str) -> set[str]:
    """Return true base tasks for a suite, derived from its perturbation files.

    Every base task has `_light_`/`_table_`/`_tb_` variants, so the set of names obtained by
    stripping perturbation suffixes is the base-task set. This avoids maintaining an exclusion list
    for other variants (` copy`, `_levelX_sampleY`, etc.) that also live in the folder.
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
    dim: str, suite: str, bddl_root: Path, valid_bases: set[str], include_mix: bool,
    demos_per_variant: int = DEMOS_PER_VARIANT_DEFAULT,
) -> list[WorkItem]:
    """lighting/texture/language: enumerate perturbed bddl files, map each to its base task by suffix.

    Each variant is replayed against `demos_per_variant` distinct source demos (same perturbed scene,
    different recorded trajectory). Demo picks are spread across the demo range so the extra demo is a
    genuinely different trajectory, not an adjacent one; the runner takes demo_index % real_demo_count.
    """
    tokens = SCENE_DIM_TOKENS[dim]
    stride = max(1, _NOMINAL_DEMOS // demos_per_variant)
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
            for j in range(demos_per_variant):
                items.append(
                    WorkItem(
                        dim=dim,
                        base_suite=suite,
                        base_task=base,
                        demo_index=idx + j * stride,  # distinct demo per replay (runner mods by count)
                        bddl_path=str(p),
                        params=None,
                    )
                )
    return items


_CAM_DEFAULT = (0, 0, 100, 0, 0)  # neutral viewpoint (no camera move)
_VIEW_RE = re.compile(r"_view_(\d+)_(\d+)_(\d+)_(\d+)_(\d+)_initstate_")


def official_camera_tuples(bddl_root: Path, suite: str) -> list[tuple[int, int, int, int, int]]:
    """Distinct official (horizon, vertical, scale100, end_rot, end_vert) viewpoints for a suite.

    Camera perturbations have no bddl files; the fork lists them as synthetic task names in
    benchmark/libero_suite_task_map.py. We parse that suite's section so our sampled viewpoints
    match the benchmark's empirical distribution instead of an ad-hoc range.
    """
    task_map = bddl_root.parent / "benchmark" / "libero_suite_task_map.py"
    m = re.search(rf'"{re.escape(suite)}"\s*:\s*\[(.*?)\]', task_map.read_text(), re.DOTALL)
    section = m.group(1) if m else ""
    tuples = {tuple(int(x) for x in mm.groups()) for mm in _VIEW_RE.finditer(section)}
    tuples.discard(_CAM_DEFAULT)
    return sorted(tuples)


def _camera_param_sequence(bddl_root: Path, suite: str, total: int, rng: random.Random) -> list[tuple]:
    """`total` camera viewpoints: every official viewpoint at least once (benchmark-pose coverage),
    then the remainder sampled from the same empirical set (diversity)."""
    pool = official_camera_tuples(bddl_root, suite)
    if not pool:
        raise RuntimeError(f"no official camera viewpoints parsed for {suite} (check task map path)")
    seq = list(pool)
    seq += [pool[rng.randrange(len(pool))] for _ in range(max(0, total - len(seq)))]
    rng.shuffle(seq)
    return seq[:total]


def _enumerate_runtime_dim(
    dim: str, suite: str, bddl_root: Path, valid_bases: set[str], samples_per_demo: int,
    demos_per_task: int, rng: random.Random,
) -> list[WorkItem]:
    """camera/noise: assign params per (base task, demo). No bddl files exist for these dims.

    camera draws from the official empirical viewpoint set (hybrid coverage + sampling); noise
    samples a uniform severity 1-50 (matches the benchmark). `demos_per_task` bounds how many demos
    we sample per base task; the regenerator clamps demo_index to the source hdf5's demo count.
    """
    bases = sorted(valid_bases)
    total = len(bases) * demos_per_task * samples_per_demo
    cam_params = _camera_param_sequence(bddl_root, suite, total, rng) if dim == "camera" else None

    items: list[WorkItem] = []
    k = 0
    for base in bases:
        base_bddl = bddl_root / suite / f"{base}.bddl"
        for demo_index in range(demos_per_task):
            for _ in range(samples_per_demo):
                params: tuple | int = cam_params[k] if dim == "camera" else rng.randint(_NOISE_MIN, _NOISE_MAX)
                items.append(
                    WorkItem(
                        dim=dim, base_suite=suite, base_task=base, demo_index=demo_index,
                        bddl_path=str(base_bddl), params=params,
                    )
                )
                k += 1
    return items


def metainfo_tag(suite: str, robot: str, cameras: str = "all", dim: str = "lighting") -> str:
    """The regen output tag, mirroring regenerate_and_convert_libero_plus.sh's TAG."""
    tag = f"{suite.replace('libero_', 'libero_plus_')}_{dim}_{cameras}"
    return tag if robot == "Panda" else f"{tag}_{robot.lower()}"


def good_demos(metainfo_path) -> dict[str, list[int]]:
    """Per-task demo indices that replayed successfully, from a previous run's metainfo.

    Replay success is a pure function of (task, demo, robot): verified across all 20 lighting runs,
    10,000 of 10,000 (task, demo) pairs replayed under two different light variants agreed on the
    outcome. That makes a past run a valid oracle for which demos will land in the success dataset
    and which in `_failures` — used only by `--lighting_stream_split`, to give both streams their
    own balanced grid coverage. Nothing here filters demos; every demo is still replayed.
    """
    with open(metainfo_path) as f:
        metainfo = json.load(f)
    out = {}
    for task, episodes in metainfo.items():
        demos = {int(key.split("::demo_")[1]) for key, e in episodes.items() if e.get("success")}
        if demos:
            out[task] = sorted(demos)
    return out


def _enumerate_lighting_grid(
    suite: str, bddl_root: Path, valid_bases: set[str], n_per_task: int, synth_dir,
    seed: int, good: dict[str, list[int]] | None, demos_per_task: int,
    dir_indices=None, collapse_dark: bool = True, stream_split: bool = False,
) -> list[WorkItem]:
    """lighting, addressed by grid index instead of by upstream's bddl blocks.

    Upstream points each task at ~50 *consecutive* grid indices. Diffuse is the slowest axis, so a
    block that size lands a whole task in one brightness band, and never on red or green at all.
    Here each task gets a balanced stratified assignment instead, and consecutive tasks get
    consecutive rotation blocks so the union tiles the grid evenly.
    """
    items = []
    for cell, base in enumerate(sorted(valid_bases)):
        base_bddl = bddl_root / suite / f"{base}.bddl"
        if not base_bddl.exists():
            continue
        family = lighting_grid.family_of(base_bddl)
        indices = lighting_grid.stratified_indices(
            n_per_task, seed=seed, block=cell % 8, dir_indices=dir_indices,
            collapse_dark=collapse_dark,
        )
        rng = random.Random((seed, suite, base).__hash__() & 0xFFFFFFFF)
        block_size = lighting_grid.n_cells(dir_indices, collapse_dark)
        pools = (_demo_pools(indices, good, base, demos_per_task, block_size) if stream_split
                 else [(list(range(demos_per_task)), indices)])
        for pool, chunk in pools:
            # Shuffle the lighting -> demo pairing. A modular pairing would tie each lighting to
            # the same trajectory in every suite and robot.
            order = list(range(len(chunk)))
            rng.shuffle(order)
            for slot, index in enumerate(chunk):
                items.append(
                    WorkItem(
                        dim="lighting", base_suite=suite, base_task=base,
                        demo_index=pool[order[slot] % len(pool)],
                        bddl_path=str(lighting_grid.synth_bddl(base_bddl, index, synth_dir, family)),
                        params=index,
                    )
                )
    return items


def _demo_pools(indices, good, base, demos_per_task, block_size):
    """Split a task's lighting assignment between the demos that replay and the ones that don't.

    Replay success is a property of (task, demo, robot), so a prior run tells us which demos land in
    the success dataset and which land in `_failures`. Both are trained on, so neither pool is ever
    dropped — the split only decides *which* lighting goes where, in whole balanced blocks, so each
    output dataset gets grid coverage by construction instead of whatever survives the filter.

    Off by default: block granularity is len(indices)/block_size, so at the default 100/task there
    are only two blocks and the success/failure ratio gets forced to ~50/50 rather than following
    the demos' own replay rate. Worth enabling at 200+/task, where quarters track it closely.
    """
    all_demos = list(range(demos_per_task))
    if not good or base not in good:
        return [(all_demos, indices)]
    keep = good[base]
    drop = [d for d in all_demos if d not in set(keep)]
    # Whole blocks only: stratified_indices is rep-major, so each run of block_size is one
    # balanced pass over the (diffuse, dir) cells and both streams stay balanced by construction.
    blocks = [indices[i:i + block_size] for i in range(0, len(indices), block_size)]
    if not keep or not drop or len(blocks) < 2:
        # One block cannot be split without unbalancing it; keep the assignment whole.
        return [(keep or drop or all_demos, indices)]
    n_keep = min(len(blocks) - 1, max(1, round(len(blocks) * len(keep) / demos_per_task)))
    return [(keep, [i for b in blocks[:n_keep] for i in b]),
            (drop, [i for b in blocks[n_keep:] for i in b])]


def enumerate_work_items(
    dim: str,
    suite: str,
    bddl_root,
    *,
    include_mix: bool = False,
    cap_per_dim: int | None = None,
    demos_per_task: int = 50,
    demos_per_variant: int = DEMOS_PER_VARIANT_DEFAULT,
    seed: int = 0,
    lighting_variants: str = "upstream",
    lighting_variants_per_task: int = LIGHTING_GRID_PER_TASK_DEFAULT,
    lighting_synth_dir=None,
    lighting_good_demos: dict[str, list[int]] | None = None,
    lighting_stream_split: bool = False,
) -> list[WorkItem]:
    """Enumerate work items for one (dim, suite).

    - lighting/texture/language: iterate the perturbed bddls, replaying each variant against
      `demos_per_variant` distinct demos (500 variants * 2 -> 1000/dim by default). libero_mix is a
      byte-identical duplicate of the per-suite bddls and stays OFF (include_mix=False) so it does not
      re-generate identical episodes.
    - camera/noise: assign params per (base task, demo); RUNTIME_SAMPLES_PER_DEMO viewpoints/severities
      per demo (~1000/suite), independent of include_mix.
    """
    bddl_root = Path(bddl_root)
    valid_bases = _base_task_names(bddl_root, suite)
    rng = random.Random((seed, dim, suite).__hash__())

    if dim == "lighting" and lighting_variants == "grid":
        if lighting_synth_dir is None:
            raise ValueError("lighting_variants='grid' needs lighting_synth_dir")
        items = _enumerate_lighting_grid(
            suite, bddl_root, valid_bases, lighting_variants_per_task, lighting_synth_dir,
            seed, lighting_good_demos, demos_per_task, stream_split=lighting_stream_split,
        )
    elif dim in SCENE_DIM_TOKENS:
        effective_mix = include_mix and DIM_INCLUDES_MIX[dim]
        items = _enumerate_scene_dim(
            dim, suite, bddl_root, valid_bases, effective_mix, demos_per_variant
        )
    elif dim in RUNTIME_DIMS:
        items = _enumerate_runtime_dim(
            dim, suite, bddl_root, valid_bases, RUNTIME_SAMPLES_PER_DEMO, demos_per_task, rng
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
    ap.add_argument("--include-mix", dest="include_mix", action="store_true", default=False,
                    help="re-enable the libero_mix duplicate (off by default; adds no diversity)")
    ap.add_argument("--no-include-mix", dest="include_mix", action="store_false")
    ap.add_argument("--demos-per-variant", type=int, default=DEMOS_PER_VARIANT_DEFAULT)
    ap.add_argument("--cap-per-dim", type=int, default=None)
    args = ap.parse_args()

    root = Path(args.bddl_root)
    print(f"base tasks in {args.suite}: {len(_base_task_names(root, args.suite))}")
    for dim in ("lighting", "texture", "language", "add_object", "camera", "noise"):
        items = enumerate_work_items(
            dim, args.suite, root, include_mix=args.include_mix, cap_per_dim=args.cap_per_dim,
            demos_per_variant=args.demos_per_variant,
        )
        by_task = Counter(it.base_task for it in items)
        ex = items[0] if items else None
        print(f"\n[{dim}] {len(items)} items across {len(by_task)} base tasks")
        if ex:
            print(f"  example: base={ex.base_task!r} demo={ex.demo_index} "
                  f"params={ex.params} bddl={Path(ex.bddl_path).name}")
