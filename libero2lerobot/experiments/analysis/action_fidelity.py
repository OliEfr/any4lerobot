"""Measure how faithfully recorded action labels reproduce a regenerated demo (B0 harness).

Re-executes each demo's recorded ``actions`` (delta OSC labels) in a fresh sim env from the
recorded initial state and reports whether the label stream still reaches task success and how far
it drifts from the recorded trajectory. This quantifies the cross-embodiment "labels drift" problem
on existing data and scores fixes (direction-preserving clip C1, exec_recorded_delta + goal-hold
B1+B2). It is a diagnostic, not part of the generation pipeline.

Two views, both stepping the recorded deltas in the standard delta OSC mode (use_delta=True):
  - open-loop: execute the whole action stream from the recorded start; report success rate (vs the
    recorded success flag) and final end-effector deviation from the recorded trajectory.
  - chunked (k): every k steps re-sync the env to the recorded mujoco state, then execute the next
    k actions open-loop; report end-of-chunk EEF drift. Mimics a policy that emits k-step action
    chunks and only re-observes at chunk boundaries (e.g. smolVLA with an 8-step action horizon).

Physics depends only on the base scene (objects + robot), which is identical across every
perturbation variant, so the env is built from the base task bddl (source_suite/source_task attrs).

Must run in the `libero_plus` env. Reads raw regenerated HDF5 (pre-conversion), which stores
`actions`, `states`, `obs/ee_states`, `rewards`, and per-episode attrs.

Usage:
    MUJOCO_GL=egl python experiments/analysis/action_fidelity.py \
        --raw ~/repos/lam-repos/liberoplus_regen/libero_10_texture_all_ur5e --robot UR5e \
        --max-demos-per-file 5 --chunk 8
"""

import argparse
import glob
import os
import sys
from pathlib import Path

import h5py
import numpy as np

# Reuse the regenerator's custom-robot registration (Mounted{UR5e,Kinova3,IIWA,Sawyer}).
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "libero_utils"))

DUMMY_ACTION = [0, 0, 0, 0, 0, 0, -1]
SETTLE_STEPS = 10  # matches init_episode's post-init settle


def build_env(base_bddl: str, robot: str):
    from libero.libero.envs.env_wrapper import ControlEnv

    env = ControlEnv(
        bddl_file_name=base_bddl,
        robots=[robot],
        use_camera_obs=False,
        has_renderer=False,
        has_offscreen_renderer=False,
    )
    env.seed(0)
    return env


def _ee_pos(obs):
    return np.asarray(obs["robot0_eef_pos"])


def rollout_openloop(env, init_state, actions):
    """Execute the whole delta stream from the recorded (pre-settle) init state."""
    env.reset()
    obs = env.set_init_state(init_state)
    for _ in range(SETTLE_STEPS):
        obs, _, done, _ = env.step(DUMMY_ACTION)
    done = False
    for a in actions:
        obs, _, done, _ = env.step(a.tolist())
    return bool(done), _ee_pos(obs)


def rollout_chunked(env, states, actions, ee_states, k):
    """End-of-chunk EEF drift: re-sync to the recorded state every k steps, execute k deltas."""
    drifts = []
    n = len(actions)
    for s in range(0, n, k):
        env.reset()
        obs = env.set_init_state(states[s])
        if s == 0:
            for _ in range(SETTLE_STEPS):
                obs, _, _, _ = env.step(DUMMY_ACTION)
        end = min(s + k, n)
        for t in range(s, end):
            obs, _, _, _ = env.step(actions[t].tolist())
        rec_ee = ee_states[min(end, len(ee_states) - 1)][:3]
        drifts.append(float(np.linalg.norm(_ee_pos(obs) - rec_ee)))
    return drifts


def evaluate_file(path: Path, robot: str, bddl_root: str, max_demos: int, chunk: int):
    rows = []
    with h5py.File(path, "r") as f:
        demos = list(f["data"].keys())
        if max_demos:
            demos = demos[:max_demos]
        for name in demos:
            demo = f["data"][name]
            src_suite = demo.attrs.get("source_suite")
            src_task = demo.attrs.get("source_task")
            if src_suite is None or src_task is None:
                # Non-plus raw (no attrs): fall back to the filename's task name.
                src_suite = path.parent.name
                src_task = path.stem.replace("_demo", "")
            src_suite = src_suite.decode() if isinstance(src_suite, bytes) else str(src_suite)
            src_task = src_task.decode() if isinstance(src_task, bytes) else str(src_task)
            base_bddl = os.path.join(bddl_root, src_suite, f"{src_task}.bddl")
            if not os.path.exists(base_bddl):
                print(f"  skip {path.name}/{name}: base bddl not found ({base_bddl})")
                continue

            actions = demo["actions"][()]
            states = demo["states"][()]
            ee_states = demo["obs/ee_states"][()]
            recorded_success = bool(np.asarray(demo["rewards"])[-1]) if "rewards" in demo else True

            env = build_env(base_bddl, robot)
            try:
                ol_success, ol_ee = rollout_openloop(env, states[0], actions)
                final_dev = float(np.linalg.norm(ol_ee - ee_states[-1][:3]))
                chunk_drift = rollout_chunked(env, states, actions, ee_states, chunk) if chunk else []
            finally:
                env.close()

            rows.append({
                "file": path.name, "demo": name, "dim": _attr(demo, "perturbation_dim"),
                "n_steps": len(actions), "recorded_success": recorded_success,
                "openloop_success": ol_success, "final_ee_dev": final_dev,
                "chunk_drift_mean": float(np.mean(chunk_drift)) if chunk_drift else None,
                "chunk_drift_p95": float(np.percentile(chunk_drift, 95)) if chunk_drift else None,
            })
    return rows


def _attr(demo, key):
    v = demo.attrs.get(key)
    return v.decode() if isinstance(v, bytes) else (str(v) if v is not None else "")


def summarize(rows, chunk):
    if not rows:
        print("no demos evaluated")
        return
    rec = [r for r in rows if r["recorded_success"]]
    reproduced = sum(r["openloop_success"] for r in rec)
    print(f"\n=== {len(rows)} demos evaluated ({len(rec)} recorded-success) ===")
    if rec:
        print(f"open-loop reproduces success: {reproduced}/{len(rec)} "
              f"({reproduced / len(rec) * 100:.1f}%)")
    devs = np.array([r["final_ee_dev"] for r in rows])
    print(f"final EEF deviation (m): mean {devs.mean():.3f}  median {np.median(devs):.3f}  "
          f"p95 {np.percentile(devs, 95):.3f}  max {devs.max():.3f}")
    if chunk:
        cd = np.array([r["chunk_drift_mean"] for r in rows if r["chunk_drift_mean"] is not None])
        if len(cd):
            print(f"{chunk}-step chunk EEF drift (m): mean {cd.mean():.3f}  p95 {np.percentile(cd, 95):.3f}")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--raw", nargs="+", required=True,
                   help="raw regenerated HDF5 dir(s) or glob(s) (pre-conversion, with per-demo attrs)")
    p.add_argument("--robot", required=True,
                   choices=["Panda", "UR5e", "Kinova3", "IIWA", "Sawyer"],
                   help="robot the raw data was generated with (not stored in the HDF5)")
    p.add_argument("--bddl-root", default=None,
                   help="path to bddl_files; defaults to the fork's get_libero_path('bddl_files')")
    p.add_argument("--max-demos-per-file", type=int, default=5)
    p.add_argument("--chunk", type=int, default=8, help="chunk size for the drift view; 0 disables")
    args = p.parse_args()

    import custom_robots  # noqa: F401  (registers non-Panda embodiments)

    bddl_root = args.bddl_root
    if bddl_root is None:
        from libero.libero import get_libero_path

        bddl_root = get_libero_path("bddl_files")

    files = []
    for entry in args.raw:
        if os.path.isdir(entry):
            files.extend(sorted(glob.glob(os.path.join(entry, "*.hdf5"))))
        else:
            files.extend(sorted(glob.glob(entry)))
    if not files:
        raise SystemExit(f"no HDF5 files found under {args.raw}")

    all_rows = []
    for fp in files:
        print(f"[{os.path.basename(fp)}]")
        all_rows.extend(evaluate_file(Path(fp), args.robot, bddl_root, args.max_demos_per_file, args.chunk))
    summarize(all_rows, args.chunk)


if __name__ == "__main__":
    main()
