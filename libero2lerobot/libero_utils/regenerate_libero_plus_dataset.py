"""Regenerate LIBERO-Plus perturbation datasets as HDF5.

This is the LIBERO-Plus counterpart to `regenerate_libero_dataset.py`. The standard
script iterates a task suite; this one iterates perturbation work items for one render
dimension, replays the matching base-task Panda demo in the chosen robot/camera env,
success-filters the result, and writes one `<base>_demo.hdf5` per base task.

Perturbation dims:
  - lighting / texture / language are backed by bddl files (scene-level or instruction-only); they
    render into every camera, so any camera set is valid.
  - camera / noise have no bddl files — the fork applies them at runtime from the synthesized task
    name (`_view_..._initstate_0[_noise_<m>]`) and both affect agentview only. Valid for camera sets
    that include agentview (`default`, `all`); other views in `all` stay clean. Refused for
    `additional` (frontview + sideview only).

Reuses the standard script's proven replay/init helpers (imported, not duplicated). Must run inside
the `libero_plus` env (the fork replaces vanilla libero; robosuite==1.4.0; needs `custom_robots`).

Usage:
    python libero_utils/regenerate_libero_plus_dataset.py \
        --perturbation_dim lighting --libero_task_suite libero_object \
        --robot Panda --cameras additional \
        --libero_raw_data_root <.../libero_datasets> --libero_target_dir <out> \
        --cap-per-dim 20 --max_demos_per_task 2      # small pilot
"""

import argparse
import json
import os
from collections import defaultdict
from functools import lru_cache
from pathlib import Path

import h5py
import tqdm
from libero.libero.envs import OffScreenRenderEnv
from libero.libero.envs.env_wrapper import ControlEnv

import lighting_grid
from config import CAMERA_SETS
from libero_plus_tasks import (
    ALL_SUITES,
    DEMOS_PER_VARIANT_DEFAULT,
    LIGHTING_GRID_PER_TASK_DEFAULT,
    enumerate_work_items,
    good_demos,
    metainfo_tag,
)
from regenerate_libero_dataset import (
    ROBOT_JOINT_DIMS,
    AddObjectStateMismatch,
    init_add_object_episode,
    init_episode,
    replay_demo,
    write_demo_h5,
)

import custom_robots  # noqa: F401  (registers Mounted{robot} embodiments with robosuite)

# Dims that perturb agentview only, so they need a camera set that includes it (default/all, not additional).
AGENTVIEW_ONLY_DIMS = ("camera", "noise")

# Dims whose perturbation is synthesized in the task name at runtime (no bddl file on disk).
RUNTIME_DIMS = ("camera", "noise")


@lru_cache(maxsize=None)
def bddl_language(bddl_path: str) -> str:
    """Task instruction from a bddl's `(:language ...)` line (fork's canonical parser, cached).

    For language variants this is the perturbed instruction; for every other dim it is the base
    task's instruction. Recorded per episode so the converter can set the LeRobot `task` field
    from the actual instance rather than the base task's filename.
    """
    from libero.libero.envs.bddl_utils import get_problem_info

    return get_problem_info(bddl_path)["language_instruction"]


def synth_perturbed_bddl(base_bddl: str, dim: str, params) -> str:
    """Build the fork's virtual task name so ControlEnv applies camera/noise natively to agentview.

    The fork parses `<base>_view_<h>_<v>_<scale100>_<endrot>_<endvert>_initstate_<n>[_noise_<m>]`,
    strips it back to `<base>.bddl`, and applies the perturbation. We keep robot-init at 0 (that
    physics dim is out of scope) and only vary camera OR noise.
    """
    stem = base_bddl[:-5] if base_bddl.endswith(".bddl") else base_bddl
    if dim == "camera":
        h, v, scale100, endrot, endvert = params
        return f"{stem}_view_{int(h)}_{int(v)}_{int(scale100)}_{int(endrot)}_{int(endvert)}_initstate_0.bddl"
    if dim == "noise":
        # neutral view (no camera move) + noise severity m
        return f"{stem}_view_0_0_100_0_0_initstate_0_noise_{int(params)}.bddl"
    raise ValueError(f"synth_perturbed_bddl called for non-runtime dim {dim!r}")


def env_bddl_for(item) -> str:
    """The bddl_file_name to pass to the env for this work item."""
    if item.dim in RUNTIME_DIMS:
        return synth_perturbed_bddl(item.bddl_path, item.dim, item.params)  # virtual camera/noise name
    return item.bddl_path  # a real perturbed scene file (lighting/texture/language)


def build_env(bddl_file_name: str, robot: str, resolution: int, cameras: str):
    camera_names = [c.render_cam for c in CAMERA_SETS[cameras]]
    env = OffScreenRenderEnv(
        bddl_file_name=bddl_file_name,
        robots=[robot],
        camera_heights=resolution,
        camera_widths=resolution,
        camera_names=camera_names,
    )
    env.seed(0)
    return env


def build_source_panda_env(base_bddl: str):
    """State-only Panda env on the UNPERTURBED base scene (init + absolute-replay reference)."""
    env = ControlEnv(
        bddl_file_name=base_bddl,
        use_camera_obs=False,
        has_renderer=False,
        has_offscreen_renderer=False,
    )
    env.seed(0)
    return env


def replay_item(item, robot, replay_mode, resolution, cameras, cam_specs, source_demo,
                skip_unreachable_start=0.05, settle_tail_steps=40, exec_recorded_delta=False):
    """Replay one work item via the shared replay core (init_episode + replay_demo).

    Returns (success, demo_dict, telemetry): (None, None, telemetry) when skipped (all-no-op
    demo, or start pose unreachable — telemetry then has skipped_unreachable_start=True).
    """
    orig_actions = source_demo["actions"][()]
    orig_states = source_demo["states"][()]
    is_add_object = item.dim == "add_object"

    env = build_env(env_bddl_for(item), robot, resolution, cameras)
    # Base scene for the Panda reference; needed for non-Panda init or absolute replay. For add_object
    # the reference MUST be the unperturbed base bddl (the _add_N env has +13 state slots that
    # orig_states[0] can't fill), and it is required for every robot (joint addressing + drive goal).
    if is_add_object:
        base_bddl = str(Path(item.bddl_path).parent / f"{item.base_task}.bddl")
        source_env = build_source_panda_env(base_bddl)
    elif robot != "Panda" or replay_mode == "absolute":
        source_env = build_source_panda_env(item.bddl_path)
    else:
        source_env = None
    try:
        if is_add_object:
            try:
                obs, init_state, start_error = init_add_object_episode(
                    env, source_env, robot, orig_states[0], replay_mode, exec_recorded_delta=exec_recorded_delta
                )
            except AddObjectStateMismatch as e:
                return None, None, {"skipped_add_state_mismatch": True, "reason": str(e)}
        else:
            obs, init_state, start_error = init_episode(
                env, source_env, robot, orig_states[0], replay_mode, exec_recorded_delta=exec_recorded_delta
            )
        if skip_unreachable_start > 0 and start_error > skip_unreachable_start:
            return None, None, {"skipped_unreachable_start": True, "start_error": round(start_error, 5)}

        success, demo, telemetry = replay_demo(
            env, source_env, robot, replay_mode, orig_actions, init_state, obs, cam_specs,
            panda_robot_state0=source_demo["robot_states"][0] if robot == "Panda" else None,
            settle_tail_steps=settle_tail_steps, exec_recorded_delta=exec_recorded_delta,
        )
        telemetry["start_error"] = round(start_error, 5)
        return success, demo, telemetry
    finally:
        env.close()
        if source_env is not None:
            source_env.close()


def lighting_params_of(item):
    """Decode a grid-mode work item's light settings, for provenance."""
    family = lighting_grid.family_of(item.bddl_path)
    return lighting_grid.index_to_params(family, item.params)


def write_demo(grp, idx, demo, item):
    ep = write_demo_h5(grp, idx, demo)
    ep.attrs["perturbation_dim"] = item.dim
    ep.attrs["source_suite"] = item.base_suite
    ep.attrs["source_task"] = item.base_task
    ep.attrs["source_demo_index"] = item.demo_index
    ep.attrs["instance_bddl"] = os.path.basename(item.bddl_path)
    ep.attrs["params"] = json.dumps(item.params) if item.params is not None else "{}"
    if item.dim == "lighting" and isinstance(item.params, int):
        ep.attrs["light_params"] = json.dumps(lighting_params_of(item)._asdict())
    # Per-episode instruction (perturbed for language, base otherwise); the converter prefers it over the filename.
    ep.attrs["language_instruction"] = bddl_language(item.bddl_path)


def main(args):
    if args.cameras == "additional" and args.perturbation_dim in AGENTVIEW_ONLY_DIMS:
        raise SystemExit(
            f"--perturbation_dim {args.perturbation_dim} only affects agentview, but --cameras "
            f"additional renders frontview+sideview (no agentview). Use --cameras default or all "
            f"(agentview perturbed; wrist/frontview/sideview stay clean), or pick lighting/texture/language."
        )

    print(
        f"Regenerating LIBERO-Plus [{args.perturbation_dim}] {args.libero_task_suite} | "
        f"robot={args.robot} cameras={args.cameras} replay={args.replay_mode}"
    )
    os.makedirs(args.libero_target_dir, exist_ok=True)
    failures_dir = args.libero_target_dir.rstrip("/") + "_failures"
    os.makedirs(failures_dir, exist_ok=True)

    from libero.libero import get_libero_path

    bddl_root = get_libero_path("bddl_files")
    cam_specs = CAMERA_SETS[args.cameras]
    raw_root = Path(args.libero_raw_data_root)

    good = None
    synth_dir = None
    if args.perturbation_dim == "lighting" and args.lighting_variants == "grid":
        synth_dir = args.libero_target_dir.rstrip("/") + "_bddl"
        if args.lighting_stream_split:
            source = args.good_demos_from or os.path.join(
                os.path.dirname(args.libero_target_dir.rstrip("/")),
                metainfo_tag(args.libero_task_suite, args.robot, args.cameras) + "_metainfo.json",
            )
            if os.path.exists(source):
                good = good_demos(source)
                print(f"Stream split from {source}: "
                      f"{sum(len(v) for v in good.values())} replayable demos over {len(good)} tasks")
            else:
                print(f"--lighting_stream_split needs a prior run's metainfo and none is at {source}"
                      " — spreading each task's lightings over all demos instead")

    items = enumerate_work_items(
        args.perturbation_dim, args.libero_task_suite, bddl_root,
        include_mix=args.include_mix, cap_per_dim=args.cap_per_dim,
        demos_per_task=args.max_demos_per_task or 50,
        demos_per_variant=args.demos_per_variant, seed=args.seed,
        lighting_variants=args.lighting_variants,
        lighting_variants_per_task=args.lighting_variants_per_task,
        lighting_synth_dir=synth_dir, lighting_good_demos=good,
        lighting_stream_split=args.lighting_stream_split,
    )
    print(f"Enumerated {len(items)} work items")
    if synth_dir is not None and args.cap_per_dim is None:
        # --cap-per-dim subsamples the item list, which is no longer a balanced assignment.
        per_task = defaultdict(list)
        for it in items:
            per_task[it.base_task].append(it.params)
        report = None
        for indices in per_task.values():
            report = lighting_grid.assert_coverage(indices)
        print(f"Lighting grid coverage asserted for {len(per_task)} tasks: {report}")

    by_task = defaultdict(list)
    for it in items:
        by_task[it.base_task].append(it)

    # Cache source demo counts so work-item demo indices can wrap safely.
    demo_counts: dict[str, int] = {}

    # Per-item telemetry, rewritten after every item so long runs can be resumed.
    metainfo_path = args.libero_target_dir.rstrip("/") + "_metainfo.json"
    metainfo = {}
    if os.path.exists(metainfo_path):
        with open(metainfo_path) as f:
            metainfo = json.load(f)

    num_replays = num_success = num_skipped = 0
    for base_task, task_items in by_task.items():
        out_path = os.path.join(args.libero_target_dir, f"{base_task}_demo.hdf5")
        fail_path = os.path.join(failures_dir, f"{base_task}_demo.hdf5")
        if os.path.exists(out_path):
            print(f"Skipping '{base_task}' — output exists")
            continue

        out_file = h5py.File(out_path, "w"); out_grp = out_file.create_group("data")
        fail_file = h5py.File(fail_path, "w"); fail_grp = fail_file.create_group("data")
        succ_idx = fail_idx = 0

        demo_path = raw_root / task_items[0].base_suite / f"{base_task}_demo.hdf5"
        if not demo_path.exists():
            print(f"  MISSING source demos for '{base_task}': {demo_path} — skipping task")
            out_file.close(); fail_file.close()
            os.remove(out_path); os.remove(fail_path)
            continue

        with h5py.File(demo_path, "r") as f:
            n_demos = len(f["data"].keys())
            demo_counts[base_task] = n_demos
            for it in tqdm.tqdm(task_items, desc=base_task):
                src = f["data"][f"demo_{it.demo_index % n_demos}"]
                item_key = f"{os.path.basename(it.bddl_path)}::demo_{it.demo_index % n_demos}"
                entry = metainfo.setdefault(base_task, {}).setdefault(item_key, {})
                try:
                    success, demo, telemetry = replay_item(
                        it, args.robot, args.replay_mode, args.resolution, args.cameras, cam_specs, src,
                        skip_unreachable_start=args.skip_unreachable_start,
                        settle_tail_steps=args.settle_tail_steps,
                        exec_recorded_delta=args.exec_recorded_delta,
                    )
                except Exception as e:  # one bad scene must not kill the combo
                    print(f"  ERROR {base_task}/{os.path.basename(it.bddl_path)} demo_{it.demo_index}: {e}")
                    entry["error"] = str(e)
                    with open(metainfo_path, "w") as mf:
                        json.dump(metainfo, mf, indent=2)
                    continue
                entry.update({k: v for k, v in telemetry.items() if k != "num_noops"})
                if it.dim == "lighting" and isinstance(it.params, int):
                    entry["light"] = lighting_params_of(it)._asdict()
                if demo is None:
                    if telemetry.get("skipped_unreachable_start"):
                        num_skipped += 1
                        print(f"  skipped demo_{it.demo_index} of {base_task}: start pose unreachable "
                              f"(residual {telemetry['start_error']:.3f} m)")
                    entry["success"] = False
                else:
                    entry["success"] = bool(success)
                    if success:
                        write_demo(out_grp, succ_idx, demo, it); succ_idx += 1; num_success += 1
                    else:
                        write_demo(fail_grp, fail_idx, demo, it); fail_idx += 1
                    num_replays += 1
                with open(metainfo_path, "w") as mf:
                    json.dump(metainfo, mf, indent=2)
                if num_replays and num_replays % 10 == 0:
                    print(f"  replayed {num_replays}, success {num_success} "
                          f"({num_success / num_replays * 100:.1f}%), skipped unreachable {num_skipped}")

        for data_file, data_path in [(out_file, out_path), (fail_file, fail_path)]:
            empty = len(data_file["data"]) == 0
            data_file.close()
            if empty:
                os.remove(data_path)

    print(f"Done. {num_success}/{num_replays} successful, {num_skipped} skipped (unreachable start). "
          f"Output: {args.libero_target_dir}")
    print(f"Failures: {failures_dir}")
    print(f"Metainfo: {metainfo_path}")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--resolution", type=int, default=256)
    p.add_argument("--perturbation_dim", required=True,
                   choices=["camera", "lighting", "texture", "noise", "language", "add_object"])
    p.add_argument("--robot", default="Panda", choices=list(ROBOT_JOINT_DIMS.keys()))
    p.add_argument("--replay_mode", default="delta", choices=["delta", "absolute"])
    p.add_argument("--exec_recorded_delta", action="store_true",
                   help="absolute mode (B1+B2): execute the recorded delta in delta mode with goal-hold "
                   "catch-up so the label == the executed command. Recommended for cross-embodiment.")
    p.add_argument("--cameras", default="default", choices=list(CAMERA_SETS.keys()),
                   help="default: agentview+wrist; all: +frontview+sideview; additional: frontview+sideview "
                   "(no agentview, so camera/noise are refused for it). camera/noise perturb agentview only.")
    p.add_argument("--libero_task_suite", required=True, choices=ALL_SUITES)
    p.add_argument("--libero_raw_data_root", required=True,
                   help="Root with original per-suite Panda demos, e.g. .../libero_datasets")
    p.add_argument("--libero_target_dir", required=True)
    p.add_argument("--include-mix", dest="include_mix", action="store_true", default=False,
                   help="re-enable the libero_mix duplicate scenes (OFF by default; they are "
                   "byte-identical to the per-suite bddls and only re-generate identical episodes).")
    p.add_argument("--no-include-mix", dest="include_mix", action="store_false")
    p.add_argument("--demos_per_variant", type=int, default=DEMOS_PER_VARIANT_DEFAULT,
                   help="scene dims (texture/lighting/language): distinct demos replayed per perturbed "
                   "scene. Default 2 -> 1000 items/dim (500 variants x 2). Runtime dims ignore this.")
    p.add_argument("--cap-per-dim", dest="cap_per_dim", type=int, default=None)
    p.add_argument("--max_demos_per_task", type=int, default=None,
                   help="camera/noise: demos sampled per base task (default 50).")
    p.add_argument("--skip_unreachable_start", type=float, default=0.05,
                   help="Skip items whose start pose the target arm cannot reach (residual EEF "
                   "distance in meters after drive-to-start). <= 0 disables. Panda never skips.")
    p.add_argument("--settle_tail_steps", type=int, default=40,
                   help="absolute mode: extra recorded steps tracking the final goal so a lagging "
                   "arm can finish; stops early on success. 0 disables.")
    p.add_argument("--lighting_variants", default="upstream", choices=["upstream", "grid"],
                   help="upstream: replay the fork's own _light_N bddls, each task's ~50 variants a "
                   "contiguous grid block (one brightness band per task, never red/green). "
                   "grid: address the lighting grid directly with a balanced stratified assignment.")
    p.add_argument("--lighting_variants_per_task", type=int, default=LIGHTING_GRID_PER_TASK_DEFAULT,
                   help="grid mode: episodes per task; must be a multiple of 50 cells.")
    p.add_argument("--lighting_stream_split", action="store_true",
                   help="grid mode: give the success and _failures datasets each their own balanced "
                   "grid coverage, in whole blocks. Only worth it at >=200 variants/task; at 100 the "
                   "two blocks force a ~50/50 split instead of the demos' own replay rate.")
    p.add_argument("--good_demos_from", default=None,
                   help="grid mode: metainfo JSON naming the demos that replay successfully, so "
                   "every render lands on one. Defaults to this suite/robot's previous run.")
    p.add_argument("--seed", type=int, default=0)
    main(p.parse_args())
