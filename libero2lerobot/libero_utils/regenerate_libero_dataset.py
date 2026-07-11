"""
Adapted from https://github.com/openvla/openvla/blob/main/experiments/robot/libero/regenerate_libero_dataset.py

Regenerates a LIBERO dataset (HDF5 files) by replaying demonstrations in the environments.

Notes:
    - We save image observations at 256x256px resolution (instead of 128x128).
    - We filter out transitions with "no-op" (zero) actions that do not change the robot's state.
    - We filter out unsuccessful demonstrations.
    - In the LIBERO HDF5 data -> RLDS data conversion (not shown here), we rotate the images by
    180 degrees because we observe that the environments return images that are upside down
    on our platform.

Usage:
    python experiments/robot/libero/regenerate_libero_dataset.py \
        --libero_task_suite [ libero_spatial | libero_object | libero_goal | libero_10 ] \
        --libero_raw_data_dir <PATH TO RAW HDF5 DATASET DIR> \
        --libero_target_dir <PATH TO TARGET DIR>

    Example (LIBERO-Spatial):
        python experiments/robot/libero/regenerate_libero_dataset.py \
            --libero_task_suite libero_spatial \
            --libero_raw_data_dir ./LIBERO/libero/datasets/libero_spatial \
            --libero_target_dir ./LIBERO/libero/datasets/libero_spatial_no_noops

"""

import argparse
import json
import os
from typing import Any

import h5py
import numpy as np
import robosuite.utils.transform_utils as T
import tqdm
from libero.libero import benchmark, get_libero_path
from libero.libero.envs import OffScreenRenderEnv
from libero.libero.envs.env_wrapper import ControlEnv

from config import CAMERA_SETS

import custom_robots  # noqa: F401  (registers non-Panda embodiments with robosuite)

ROBOT_JOINT_DIMS = {"Panda": 7, "UR5e": 6, "Kinova3": 7, "IIWA": 7, "Sawyer": 7}


def get_libero_dummy_action(model_family: str):
    """Get dummy/no-op action, used to roll out the simulation while the robot does nothing."""
    return [0, 0, 0, 0, 0, 0, -1]


def get_libero_env(task, robot, resolution=256, cameras="default"):
    """Initializes and returns the LIBERO environment, along with the task description."""
    task_description = task.language
    task_bddl_file = os.path.join(get_libero_path("bddl_files"), task.problem_folder, task.bddl_file)
    camera_names = [cam.render_cam for cam in CAMERA_SETS[cameras]]
    env_args = {"bddl_file_name": task_bddl_file, "robots": [robot], "camera_heights": resolution, "camera_widths": resolution, "camera_names": camera_names}
    env = OffScreenRenderEnv(**env_args)
    env.seed(0)  # Object placement can still depend on the seed, even with a fixed init state.
    return env, task_description


def get_source_panda_env(task):
    """State-only Panda env (no rendering) that replays the original demo alongside the target env.

    Provides the Panda's settled initial EEF goal for initializing other embodiments, and the
    per-step absolute EEF goal actions for --replay_mode absolute.
    """
    task_bddl_file = os.path.join(get_libero_path("bddl_files"), task.problem_folder, task.bddl_file)
    env = ControlEnv(
        bddl_file_name=task_bddl_file,
        use_camera_obs=False,
        has_renderer=False,
        has_offscreen_renderer=False,
    )
    env.seed(0)
    return env


def set_controller_absolute(env, absolute):
    """Toggle the OSC controller between delta and absolute EEF targets.

    robosuite's OSC controller only reads `use_delta` inside `set_goal`, so flipping it at
    runtime is equivalent to loading a controller config with control_delta=False. Must be
    re-applied after env.reset() because hard resets re-create the controller.
    """
    env.env.robots[0].controller.use_delta = not absolute


def get_eef_goal_action(env, gripper_action):
    """Absolute OSC_POSE action (pos, axis-angle, gripper) for env's current controller EEF goal."""
    controller = env.env.robots[0].controller
    goal_ori = T.quat2axisangle(T.mat2quat(controller.goal_ori))
    return np.concatenate([controller.goal_pos, goal_ori, [gripper_action]])


def get_eef_goal(env):
    """(goal_pos, goal_ori_mat) of env's current controller EEF goal."""
    controller = env.env.robots[0].controller
    return np.array(controller.goal_pos), np.array(controller.goal_ori)


def compute_delta_action(env, goal_pos, goal_ori_mat, gripper_action):
    """Delta-equivalent OSC_POSE action that commands `goal` from env's current EEF pose.

    Inverse of robosuite's delta set_goal (pos: goal = ee_pos + action[:3] * scale_pos;
    ori: goal_ori = axisangle(action[3:6] * scale_ori) @ ee_ori). Both dpos and dori are in
    normalized action units where 1.0 == one full delta step (scale_pos=0.05 m, scale_ori=0.5 rad).

    Returns (action, clipped, step_lag) where step_lag is the largest absolute component across
    the 6 pose axes: step_lag > 1 means the goal is more than one delta step away and the exact
    delta cannot be represented in the [-1, 1] range. When that happens we saturate the whole
    6-vector by dividing by step_lag (direction-preserving) rather than clipping each axis
    independently, which would bend the commanded motion.
    """
    controller = env.env.robots[0].controller
    # set_goal() re-reads the EEF pose via update() before interpreting a delta action, so the
    # inverse must be computed against that same freshly-updated pose to be exact
    controller.update(force=True)
    scale = (np.asarray(controller.output_max) - np.asarray(controller.output_min)) / 2.0
    dpos = (goal_pos - controller.ee_pos) / scale[:3]
    rel_ori = goal_ori_mat @ controller.ee_ori_mat.T
    dori = T.quat2axisangle(T.mat2quat(rel_ori)) / scale[3:6]
    delta = np.concatenate([dpos, dori])
    step_lag = float(np.abs(delta).max())
    clipped = step_lag > 1.0
    if clipped:
        delta = delta / step_lag
    return np.concatenate([delta, [gripper_action]]), clipped, step_lag


def drive_to_start_and_splice(env, source_env, orig_state0, n_joints, max_steps=60, tol=0.01):
    """Initialize a non-Panda env to match a Panda demo's initial state (Adapt3R's procedure).

    Drives the robot's EEF to the settled Panda's initial EEF goal with absolute OSC actions
    (until within `tol` meters or `max_steps`), then splices a mujoco init state combining the
    new robot's joint configuration with the demo's gripper + object state.
    Returns (obs, spliced_init_state, start_error); a large residual start_error means the arm
    cannot reach the demo's start pose (empirical reachability signal).
    """
    start_action = get_eef_goal_action(source_env, gripper_action=-1.0)
    goal_pos = start_action[:3]
    env.reset()
    set_controller_absolute(env, True)
    start_error = np.inf
    for _ in range(max_steps):
        env.step(start_action.tolist())
        start_error = float(np.linalg.norm(env.env.robots[0].controller.ee_pos - goal_pos))
        if start_error < tol:
            break
    set_controller_absolute(env, False)

    # Flattened mujoco state layout: [time(1), robot qpos(n), gripper+object qpos(n_scene),
    # robot qvel(n), gripper+object qvel(n_scene)]
    new_state = env.sim.get_state().flatten()
    n_scene = (len(new_state) - 1) // 2 - n_joints
    n_joints_orig = (len(orig_state0) - 1) // 2 - n_scene
    init_state = np.concatenate(
        [
            orig_state0[:1],
            new_state[1 : 1 + n_joints],
            orig_state0[1 + n_joints_orig : 1 + n_joints_orig + n_scene],
            np.zeros(n_joints),
            orig_state0[1 + 2 * n_joints_orig + n_scene :],
        ]
    )
    obs = env.set_init_state(init_state)
    return obs, init_state, start_error


def init_episode(env, source_env, robot, orig_state0, replay_mode, exec_recorded_delta=False):
    """Reset + initialize both envs for one demo replay (shared by both regen scripts).

    Returns (obs, init_state, start_error). start_error is the residual EEF distance to the
    Panda start goal after drive_to_start (0 for Panda itself) — feed to --skip_unreachable_start.

    The target controller is left in delta mode except for plain absolute replay
    (replay_mode="absolute" and not exec_recorded_delta), where it tracks absolute EEF goals.
    With exec_recorded_delta the recorded delta itself is executed, so delta mode is kept.
    """
    if source_env is not None:
        # Settle the Panda source env at the demo's initial state (its controller then
        # holds the Panda's initial EEF goal)
        source_env.reset()
        source_env.set_init_state(orig_state0)
        for _ in range(10):
            source_env.step(get_libero_dummy_action("llava"))
    if robot == "Panda":
        env.reset()
        env.set_init_state(orig_state0)
        init_state = orig_state0
        start_error = 0.0
    else:
        _, init_state, start_error = drive_to_start_and_splice(env, source_env, orig_state0, ROBOT_JOINT_DIMS[robot])
    obs = None
    for _ in range(10):
        obs, reward, done, info = env.step(get_libero_dummy_action("llava"))
    if replay_mode == "absolute" and not exec_recorded_delta:
        set_controller_absolute(env, True)
    return obs, init_state, start_error


class AddObjectStateMismatch(Exception):
    """The add-object env is not a joint-superset of the base scene (some base joint is missing).

    Raised by init_add_object_episode so the runner can skip the item (recorded in metainfo)
    instead of silently mis-transplanting joints in a scene whose structure we don't understand.
    """


def _flat_joint_slice(model, name, kind):
    """Slice of a named joint's values inside the FLATTENED mujoco state [time(1), qpos, qvel].

    get_joint_q{pos,vel}_addr return offsets into the qpos/qvel arrays (an int for 1-dof joints or a
    (start, end) tuple for multi-dof free joints); the flat state prepends `time`, so qpos is offset
    by 1 and qvel by 1 + nq. nq differs between the base and add models, so this must be per-model.
    """
    if kind == "qpos":
        addr, base = model.get_joint_qpos_addr(name), 1
    else:
        addr, base = model.get_joint_qvel_addr(name), 1 + model.nq
    if isinstance(addr, (tuple, list)):
        return slice(base + int(addr[0]), base + int(addr[1]))
    return slice(base + int(addr), base + int(addr) + 1)


def _robot_owned_joints(env):
    """Names of the robot's arm + gripper joints (everything that is NOT a scene object)."""
    robot = env.env.robots[0]
    names = set(robot.robot_joints)
    gripper = getattr(robot, "gripper", None)
    if gripper is not None:
        names.update(getattr(gripper, "joints", []) or [])
    return names


def init_add_object_episode(env, base_env, robot, orig_state0, replay_mode, exec_recorded_delta=False):
    """Initialize an add-object (`_add_N`) env from a base-scene demo, for any embodiment.

    The perturbed env adds one or more free-body distractors (each +13 state slots: 7 qpos + 6 qvel),
    so its flattened mujoco state is longer than the base demo's `orig_state0`. Blind-index
    `set_init_state` would misalign every object after the first insertion, so we transplant
    joint-by-joint *by name*:

      - object joints shared with the base scene get the demo's recorded pose/velocity;
      - the added object(s) keep the perturbed env's own (reset/settled) pose;
      - robot+gripper joints come from the demo for Panda (same joints) or from a drive-to-start for
        cross-embodiment robots (the Panda demo's joint values don't apply to a different arm).

    `base_env` is a state-only Panda env on the *unperturbed* base bddl; its joint addressing matches
    `orig_state0` and, for non-Panda targets, its settled controller supplies the start EEF goal.
    Returns (obs, init_state, start_error) like init_episode. Raises AddObjectStateMismatch if the
    add env is not a joint-superset of the base scene.
    """
    # Settle the base Panda env at the demo's initial state so its controller holds the start goal
    # and its model can decode orig_state0 by joint name.
    base_env.reset()
    base_env.set_init_state(orig_state0)
    for _ in range(10):
        base_env.step(get_libero_dummy_action("llava"))

    if robot == "Panda":
        env.reset()
        start_error = 0.0
    else:
        # Drive the target arm to the settled Panda EEF goal (same procedure as drive_to_start_and_splice).
        start_action = get_eef_goal_action(base_env, gripper_action=-1.0)
        goal_pos = start_action[:3]
        env.reset()
        set_controller_absolute(env, True)
        start_error = np.inf
        for _ in range(60):
            env.step(start_action.tolist())
            start_error = float(np.linalg.norm(env.env.robots[0].controller.ee_pos - goal_pos))
            if start_error < 0.01:
                break
        set_controller_absolute(env, False)

    # Template = the add env's own flattened state (correct add-env layout, added objects placed).
    template = env.sim.get_state().flatten()

    base_model, add_model = base_env.sim.model, env.sim.model
    add_joint_names = {add_model.joint_id2name(i) for i in range(add_model.njnt)}
    skip_names = set() if robot == "Panda" else _robot_owned_joints(base_env)
    transplant = [base_model.joint_id2name(i) for i in range(base_model.njnt)
                  if base_model.joint_id2name(i) not in skip_names]
    missing = [n for n in transplant if n not in add_joint_names]
    if missing or len(template) < len(orig_state0):
        raise AddObjectStateMismatch(
            f"base joints absent from add env: {missing}" if missing
            else f"add-env state {len(template)} shorter than base {len(orig_state0)}"
        )
    for name in transplant:
        for kind in ("qpos", "qvel"):
            template[_flat_joint_slice(add_model, name, kind)] = orig_state0[_flat_joint_slice(base_model, name, kind)]
    template[0] = orig_state0[0]  # simulation time

    obs = env.set_init_state(template)
    for _ in range(10):
        obs, reward, done, info = env.step(get_libero_dummy_action("llava"))
    if replay_mode == "absolute" and not exec_recorded_delta:
        set_controller_absolute(env, True)
    return obs, template, start_error


def replay_demo(env, source_env, robot, replay_mode, orig_actions, init_state, obs, cam_specs,
                panda_robot_state0=None, settle_tail_steps=40, exec_recorded_delta=False,
                hold_max_per_event=10, hold_max_per_episode=40,
                hold_enter=1.0, hold_release=0.8, hold_blocked_window=3, hold_blocked_min_improve=0.05):
    """Replay one demo's (no-op-filtered) actions on an env prepared by init_episode.

    Returns (success, demo_dict, telemetry); (None, None, telemetry) if every action was a no-op.

    Absolute mode records delta-equivalent OSC actions in `actions` (standard LIBERO action space,
    reconstructed per step against the target arm's actual EEF pose) and the executed absolute EEF
    goals in `actions_abs`. Two absolute sub-modes:
      - default (exec_recorded_delta=False): the env is driven by the absolute goal; the recorded
        delta is a label only, and a goal further than one delta step away yields a clipped label
        that was never actually executed.
      - exec_recorded_delta=True: the env is driven by the recorded delta itself (delta mode),
        so the label is exactly the executed command. Goal-hold catch-up machanism: when a step's delta
        would clip (step_lag > hold_enter) the source goal is held and extra catch-up steps are
        inserted (bounded by hold_max_per_event / hold_max_per_episode) until the arm is within
        hold_release, stops improving over hold_blocked_window steps (intended contact), or the
        budget runs out — re-timing the trajectory for slower arms so subsequent labels stop clipping.
    After the source trajectory ends, the target keeps tracking the final goal for up to
    settle_tail_steps extra (recorded) steps so a lagging arm can finish, stopping early on success.
    """
    states, actions, actions_abs = [], [], []
    ee_states, gripper_states, joint_states, robot_states = [], [], [], []
    images = {cam.hdf5_rgb_key: [] for cam in cam_specs}
    track_errors = []
    num_clipped = 0
    num_noops = 0
    tail_steps_used = 0
    hold_events = hold_steps_total = hold_exhausted = hold_blocked = 0
    done = False
    use_recorded_delta = replay_mode == "absolute" and exec_recorded_delta

    def record(obs, rec_action, exec_action):
        if not states:
            # In the first timestep, record the state the environment was initialized with
            states.append(init_state)
            robot_states.append(
                panda_robot_state0
                if panda_robot_state0 is not None
                else np.concatenate([obs["robot0_gripper_qpos"], obs["robot0_eef_pos"], obs["robot0_eef_quat"]])
            )
        else:
            states.append(env.sim.get_state().flatten())
            robot_states.append(
                np.concatenate([obs["robot0_gripper_qpos"], obs["robot0_eef_pos"], obs["robot0_eef_quat"]])
            )
        actions.append(rec_action)
        if replay_mode == "absolute":
            actions_abs.append(exec_action)
        if "robot0_gripper_qpos" in obs:
            gripper_states.append(obs["robot0_gripper_qpos"])
        joint_states.append(obs["robot0_joint_pos"])
        ee_states.append(np.hstack((obs["robot0_eef_pos"], T.quat2axisangle(obs["robot0_eef_quat"]))))
        for cam in cam_specs:
            images[cam.hdf5_rgb_key].append(np.ascontiguousarray(obs[cam.obs_image_key][::-1, ::-1]))

    def command_goal(goal_pos, goal_ori, gripper):
        """Record + execute one step toward an absolute EEF goal; returns (clipped, step_lag).

        `actions` stores the delta-equivalent label and `actions_abs` the absolute goal. The env is
        stepped with the recorded delta (delta mode) when exec_recorded_delta, else with the goal.
        """
        nonlocal obs, done, num_clipped
        rec_action, clipped, step_lag = compute_delta_action(env, goal_pos, goal_ori, gripper)
        num_clipped += int(clipped)
        abs_action = np.concatenate([goal_pos, T.quat2axisangle(T.mat2quat(goal_ori)), [gripper]])
        record(obs, rec_action, abs_action)
        step_cmd = rec_action if use_recorded_delta else abs_action
        obs, _, done, _ = env.step(step_cmd.tolist())
        track_errors.append(float(np.linalg.norm(env.env.robots[0].controller.ee_pos - goal_pos)))
        return clipped, step_lag

    prev_action = None
    for action in orig_actions:
        # Skip transitions with no-op actions
        if is_noop(action, prev_action):
            num_noops += 1
            continue

        if replay_mode == "absolute":
            # Mirror the original demo on the Panda source env; the target tracks its EEF goal.
            source_env.step(action.tolist())
            goal_pos, goal_ori = get_eef_goal(source_env)
            gripper = action[-1]
            _, step_lag = command_goal(goal_pos, goal_ori, gripper)

            # goal-hold catch-up mechanism: only meaningful when we actually execute the recorded delta.
            if use_recorded_delta and step_lag > hold_enter and hold_steps_total < hold_max_per_episode:
                lag_hist = [step_lag]
                event_steps = 0
                while (step_lag > hold_release and event_steps < hold_max_per_event
                       and hold_steps_total < hold_max_per_episode and not done):
                    # Contact/stall (lag not improving over the window) -> release, let the goal advance.
                    if len(lag_hist) > hold_blocked_window:
                        ref = lag_hist[-hold_blocked_window - 1]
                        if (ref - step_lag) / max(ref, 1e-6) < hold_blocked_min_improve:
                            hold_blocked += 1
                            break
                    _, step_lag = command_goal(goal_pos, goal_ori, gripper)
                    hold_steps_total += 1
                    event_steps += 1
                    lag_hist.append(step_lag)
                if event_steps > 0:
                    hold_events += 1
                if event_steps >= hold_max_per_event or hold_steps_total >= hold_max_per_episode:
                    hold_exhausted += 1
        else:
            record(obs, action, action)
            obs, _, done, _ = env.step(action.tolist())
        prev_action = action

    # Tail catch-up: hold the final goal so an arm that tracks with lag can still finish
    if replay_mode == "absolute" and actions and not done and settle_tail_steps > 0:
        goal_pos, goal_ori = get_eef_goal(source_env)
        assert prev_action is not None
        gripper = prev_action[-1]
        for _ in range(settle_tail_steps):
            command_goal(goal_pos, goal_ori, gripper)
            tail_steps_used += 1
            if done:
                break

    telemetry: dict[str, Any] = {"num_noops": num_noops}
    if not actions:
        return None, None, telemetry

    telemetry["n_steps"] = len(actions)
    if replay_mode == "absolute":
        errs = np.array(track_errors)
        telemetry.update(
            tail_steps_used=tail_steps_used,
            clipped_frac=round(num_clipped / len(actions), 4),
            track_err_mean=round(float(errs.mean()), 5),
            track_err_p95=round(float(np.percentile(errs, 95)), 5),
            track_err_max=round(float(errs.max()), 5),
        )
        if exec_recorded_delta:
            telemetry.update(
                exec_recorded_delta=True,
                hold_events=hold_events,
                hold_steps_total=hold_steps_total,
                hold_exhausted=hold_exhausted,
                hold_blocked=hold_blocked,
            )

    dones = np.zeros(len(actions), dtype=np.uint8)
    dones[-1] = 1
    rewards = np.zeros(len(actions), dtype=np.uint8)
    if done:
        rewards[-1] = 1

    demo = {
        "gripper_states": np.stack(gripper_states, axis=0),
        "joint_states": np.stack(joint_states, axis=0),
        "ee_states": np.stack(ee_states, axis=0),
        "actions": np.array(actions),
        "states": np.stack(states),
        "robot_states": np.stack(robot_states, axis=0),
        "rewards": rewards,
        "dones": dones,
        "images": {k: np.stack(v, axis=0) for k, v in images.items()},
    }
    if actions_abs:
        demo["actions_abs"] = np.array(actions_abs)
    return bool(done), demo, telemetry


def write_demo_h5(grp, idx, demo):
    """Write one replayed demo dict (from replay_demo) as data/demo_<idx> in LIBERO HDF5 layout."""
    ep = grp.create_group(f"demo_{idx}")
    obs_grp = ep.create_group("obs")
    for key in ("gripper_states", "joint_states", "ee_states"):
        obs_grp.create_dataset(key, data=demo[key])
    obs_grp.create_dataset("ee_pos", data=demo["ee_states"][:, :3])
    obs_grp.create_dataset("ee_ori", data=demo["ee_states"][:, 3:])
    for rgb_key, arr in demo["images"].items():
        obs_grp.create_dataset(rgb_key, data=arr)
    for key in ("actions", "states", "robot_states", "rewards", "dones"):
        ep.create_dataset(key, data=demo[key])
    if "actions_abs" in demo:
        ep.create_dataset("actions_abs", data=demo["actions_abs"])
    return ep


def is_noop(action, prev_action=None, threshold=1e-4):
    """
    Returns whether an action is a no-op action.

    A no-op action satisfies two criteria:
        (1) All action dimensions, except for the last one (gripper action), are near zero.
        (2) The gripper action is equal to the previous timestep's gripper action.

    Explanation of (2):
        Naively filtering out actions with just criterion (1) is not good because you will
        remove actions where the robot is staying still but opening/closing its gripper.
        So you also need to consider the current state (by checking the previous timestep's
        gripper action as a proxy) to determine whether the action really is a no-op.
    """
    # Special case: Previous action is None if this is the first action in the episode
    # Then we only care about criterion (1)
    if prev_action is None:
        return np.linalg.norm(action[:-1]) < threshold

    # Normal case: Check both criteria (1) and (2)
    gripper_action = action[-1]
    prev_gripper_action = prev_action[-1]
    return np.linalg.norm(action[:-1]) < threshold and gripper_action == prev_gripper_action


def main(args):
    print(f"Regenerating {args.libero_task_suite} dataset with robot {args.robot} ({args.replay_mode} replay)!")

    # Create target directory
    if os.path.isdir(args.libero_target_dir):
        user_input = input(
            f"Target directory already exists at path: {args.libero_target_dir}\nEnter 'y' to overwrite the directory, or anything else to exit: "
        )
        if user_input != "y":
            exit()
    os.makedirs(args.libero_target_dir, exist_ok=True)

    # Failed replays go to a sibling directory with identical file layout, so the same
    # conversion tooling works on either directory
    failures_dir = args.libero_target_dir.rstrip("/") + "_failures"
    os.makedirs(failures_dir, exist_ok=True)

    # Prepare JSON file to record success/false and initial states per episode
    metainfo_json_dict = {}
    variant = "" if (args.robot == "Panda" and args.replay_mode == "delta") else f"_{args.robot.lower()}_{args.replay_mode}"
    metainfo_json_out_path = f"./experiments/robot/libero/{args.libero_task_suite}{variant}_metainfo.json"
    metainfo_dir = os.path.dirname(metainfo_json_out_path)
    os.makedirs(metainfo_dir, exist_ok=True)

    # Create file first if it does not exist
    if not os.path.exists(metainfo_json_out_path):
        with open(metainfo_json_out_path, "x") as f:
            json.dump({}, f)

    with open(metainfo_json_out_path, "w") as f:
        # Just test that we can write to this file (we overwrite it later)
        json.dump(metainfo_json_dict, f)

    # Get task suite
    benchmark_dict = benchmark.get_benchmark_dict()
    task_suite = benchmark_dict[args.libero_task_suite]()
    num_tasks_in_suite = task_suite.n_tasks

    # Setup
    cam_specs = CAMERA_SETS[args.cameras]
    num_replays = 0
    num_success = 0
    num_noops = 0
    num_skipped = 0

    for task_id in tqdm.tqdm(range(num_tasks_in_suite)):
        # Get task in suite
        task = task_suite.get_task(task_id)
        env, task_description = get_libero_env(task, args.robot, resolution=args.resolution, cameras=args.cameras)
        source_env = get_source_panda_env(task) if (args.robot != "Panda" or args.replay_mode == "absolute") else None

        # Get dataset for task
        orig_data_path = os.path.join(args.libero_raw_data_dir, f"{task.name}_demo.hdf5")
        assert os.path.exists(orig_data_path), f"Cannot find raw data file {orig_data_path}."
        orig_data_file = h5py.File(orig_data_path, "r")
        orig_data = orig_data_file["data"]

        # Skip task if output file already exists
        new_data_path = os.path.join(args.libero_target_dir, f"{task.name}_demo.hdf5")
        if os.path.exists(new_data_path):
            print(f"Skipping task '{task.name}' — output file already exists: {new_data_path}")
            continue

        # Create new HDF5 files for regenerated demos (successes and failures separately)
        new_data_file = h5py.File(new_data_path, "w")
        grp = new_data_file.create_group("data")
        failures_data_path = os.path.join(failures_dir, f"{task.name}_demo.hdf5")
        failures_data_file = h5py.File(failures_data_path, "w")
        failures_grp = failures_data_file.create_group("data")

        num_demos = len(orig_data.keys())
        if args.max_demos_per_task is not None:
            num_demos = min(num_demos, args.max_demos_per_task)
        for i in range(num_demos):
            # Get demo data
            demo_data = orig_data[f"demo_{i}"]
            orig_actions = demo_data["actions"][()]
            orig_states = demo_data["states"][()]

            # Metainfo keyed by task.name (task language is NOT unique across scenes in libero_90)
            episode_entry = metainfo_json_dict.setdefault(task.name, {}).setdefault(f"demo_{i}", {})
            episode_entry["task_description"] = task_description

            obs, init_state, start_error = init_episode(
                env, source_env, args.robot, orig_states[0], args.replay_mode,
                exec_recorded_delta=args.exec_recorded_delta,
            )
            episode_entry["start_error"] = round(start_error, 5)

            if args.skip_unreachable_start > 0 and start_error > args.skip_unreachable_start:
                # The arm cannot even reach the demo's start pose — record as skipped, not failed
                num_skipped += 1
                episode_entry["success"] = False
                episode_entry["skipped_unreachable_start"] = True
                print(f"\tSkipping demo_{i}: start pose unreachable (residual {start_error:.3f} m)")
            else:
                success, demo, telemetry = replay_demo(
                    env, source_env, args.robot, args.replay_mode, orig_actions, init_state, obs, cam_specs,
                    panda_robot_state0=demo_data["robot_states"][0] if args.robot == "Panda" else None,
                    settle_tail_steps=args.settle_tail_steps,
                    exec_recorded_delta=args.exec_recorded_delta,
                )
                num_noops += int(telemetry.get("num_noops", 0))
                if success is None:
                    print(f"\tSkipping demo_{i}: all actions were no-ops")
                    continue

                # Save the replayed trajectory: successes to the main file, failures to the
                # parallel failures file (reward stays 0 there)
                write_demo_h5(grp if success else failures_grp, i, demo)
                if success:
                    num_success += 1
                num_replays += 1

                episode_entry["success"] = bool(success)
                episode_entry.update({k: v for k, v in telemetry.items() if k != "num_noops"})
                episode_entry["initial_state"] = init_state.tolist()

            # Write metainfo dict to JSON file
            # (We repeatedly overwrite, rather than doing this once at the end, just in case the script crashes midway)
            with open(metainfo_json_out_path, "w") as f:
                json.dump(metainfo_json_dict, f, indent=2)

            # Count total number of successful replays so far
            if num_replays:
                print(
                    f"Total # episodes replayed: {num_replays}, Total # successes: {num_success} "
                    f"({num_success / num_replays * 100:.1f} %), skipped unreachable: {num_skipped}"
                )

            # Report total number of no-op actions filtered out so far
            print(f"  Total # no-op actions filtered out: {num_noops}")

        # Close HDF5 files, dropping any that stayed empty
        orig_data_file.close()
        for data_file, data_path in [(new_data_file, new_data_path), (failures_data_file, failures_data_path)]:
            is_empty = len(data_file["data"]) == 0
            data_file.close()
            if is_empty:
                os.remove(data_path)
        env.close()
        if source_env is not None:
            source_env.close()
        print(f"Saved regenerated demos for task '{task_description}' at: {new_data_path}")

    print(f"Dataset regeneration complete! Saved new dataset at: {args.libero_target_dir}")
    print(f"Saved failed replays at: {failures_dir}")
    print(f"Saved metainfo JSON at: {metainfo_json_out_path}")


if __name__ == "__main__":
    # Parse command-line arguments
    parser = argparse.ArgumentParser()
    parser.add_argument("--resolution", type=int, default=256, help="Resolution of the images. Example: 256")
    parser.add_argument(
        "--robot",
        type=str,
        default="Panda",
        choices=list(ROBOT_JOINT_DIMS.keys()),
        help="Robot embodiment to replay the demos with. Example: UR5e",
    )
    parser.add_argument(
        "--replay_mode",
        type=str,
        default="delta",
        choices=["delta", "absolute"],
        help="delta: replay the original EEF delta actions. absolute: track the Panda's EEF goal "
        "trajectory with absolute OSC_POSE targets (recorded actions are then absolute EEF goals).",
    )
    parser.add_argument(
        "--cameras",
        type=str,
        default="default",
        choices=list(CAMERA_SETS.keys()),
        help="Camera set to render. default: agentview + robot0_eye_in_hand; additional: frontview + sideview.",
    )
    parser.add_argument(
        "--max_demos_per_task",
        type=int,
        default=None,
        help="Optionally limit the number of demos replayed per task (for quick success-rate estimates).",
    )
    parser.add_argument(
        "--skip_unreachable_start",
        type=float,
        default=0.05,
        help="Skip a demo (recorded as 'skipped', not 'failed') when the target arm's residual EEF "
        "distance to the Panda start pose after drive-to-start exceeds this many meters — an "
        "empirical reachability pre-filter. <= 0 disables. Never applies to Panda.",
    )
    parser.add_argument(
        "--settle_tail_steps",
        type=int,
        default=40,
        help="absolute mode only: after the source trajectory ends, keep tracking the final EEF goal "
        "for up to this many extra (recorded) steps so a lagging arm can finish; stops early on "
        "success. 0 disables.",
    )
    parser.add_argument(
        "--exec_recorded_delta",
        action="store_true",
        help="absolute mode only: drive the arm with the recorded delta-equivalent action in "
        "delta mode (so the label == the executed command) instead of the absolute goal, with "
        "goal-hold catch-up when a delta would clip. Recommended for cross-embodiment training data.",
    )
    parser.add_argument(
        "--libero_task_suite",
        type=str,
        choices=["libero_spatial", "libero_object", "libero_goal", "libero_10", "libero_90"],
        help="LIBERO task suite. Example: libero_spatial",
        required=True,
    )
    parser.add_argument(
        "--libero_raw_data_dir",
        type=str,
        help="Path to directory containing raw HDF5 dataset. Example: ./LIBERO/libero/datasets/libero_spatial",
        required=True,
    )
    parser.add_argument(
        "--libero_target_dir",
        type=str,
        help="Path to regenerated dataset directory. Example: ./LIBERO/libero/datasets/libero_spatial_no_noops",
        required=True,
    )
    args = parser.parse_args()

    # Start data regeneration
    main(args)
