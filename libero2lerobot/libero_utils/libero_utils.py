import warnings
from pathlib import Path

import numpy as np
from h5py import File

from libero_utils.config import CAMERA_SETS


# Provenance attrs stamped per demo by the regenerators' write_demo(), used to identify the
# original demo and the perturbation instance that produced it.
_PROVENANCE_ATTRS = ("instance_bddl", "source_task", "source_demo_index", "params", "light_params")


def load_demo_provenance(input_h5: Path) -> list[dict]:
    """Per-demo regeneration provenance, in load_local_episodes' order and with its skip rule.

    The raw HDF5 is deleted after conversion, so without this the published dataset carries no
    record of which perturbation instance produced which episode.
    """
    out = []
    with File(input_h5, "r") as f:
        for name in f["data"]:
            try:
                demo = f["data"][name]
                len(demo["obs/ee_states"])
            except (KeyError, OSError, TypeError):
                continue
            out.append({k: demo.attrs[k].item() if hasattr(demo.attrs[k], "item") else demo.attrs[k]
                        for k in _PROVENANCE_ATTRS if k in demo.attrs})
    return out


def load_local_episodes(input_h5: Path, cameras: str = "default"):
    cam_specs = CAMERA_SETS[cameras]
    with File(input_h5, "r") as f:
        for name in f["data"]:
            # A demo left half-written by an interrupted/killed regeneration shows up as a
            # dangling object: h5py yields None from .values() or raises on access. Skip it
            # (with a warning) so one corrupt episode doesn't abort the whole conversion.
            try:
                demo = f["data"][name]
                demo_len = len(demo["obs/ee_states"])
            except (KeyError, OSError, TypeError) as e:
                warnings.warn(f"Skipping unreadable demo '{name}' in {input_h5.name}: {e}")
                continue
            action = np.array(demo["actions"])
            # NOTE the below transforms the action to [0,1] as originally used by OpenVLA, however we do not require this.
            # (-1: open, 1: close) -> (0: close, 1: open)
            # action = np.concatenate(
            #     [
            #         action[:, :6],
            #         (1 - np.clip(action[:, -1], 0, 1))[:, None],
            #     ],
            #     axis=1,
            # )
            state = np.concatenate(
                [
                    np.array(demo["obs/ee_states"]),
                    np.array(demo["obs/gripper_states"]),
                ],
                axis=1,
            )
            episode = {
                "observation.state": np.array(state, dtype=np.float32),
                "observation.states.ee_state": np.array(demo["obs/ee_states"], dtype=np.float32),
                "observation.states.joint_state": np.array(demo["obs/joint_states"], dtype=np.float32),
                "observation.states.gripper_state": np.array(demo["obs/gripper_states"], dtype=np.float32),
                "action": np.array(action, dtype=np.float32),
            }
            for cam in cam_specs:
                episode[cam.lerobot_feature_key] = np.array(demo[f"obs/{cam.hdf5_rgb_key}"])
            # Per-episode instruction, written by the plus regenerator (perturbed for the language
            # dim, base otherwise). Absent on legacy raws -> caller falls back to the filename.
            lang = demo.attrs.get("language_instruction")
            if lang is not None and not isinstance(lang, str):
                lang = lang.decode() if isinstance(lang, bytes) else str(lang)
            frames = [{k: v[i] for k, v in episode.items()} for i in range(demo_len)]
            if lang:
                for frame in frames:
                    frame["task"] = lang
            yield frames
