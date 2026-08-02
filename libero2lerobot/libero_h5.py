import argparse
import inspect
import json
import os
import re
import shutil
from pathlib import Path

import ray
from datatrove.executor import LocalPipelineExecutor, RayPipelineExecutor
from datatrove.pipeline.base import PipelineStep
from lerobot.datasets.aggregate import aggregate_datasets
from lerobot.datasets.lerobot_dataset import LeRobotDataset
from libero_utils.config import CAMERA_SETS, ROBOT_JOINT_DIMS, get_libero_features
from libero_utils.libero_utils import load_demo_provenance, load_local_episodes
from ray.runtime_env import RuntimeEnv


def setup_logger():
    import sys

    from datatrove.utils.logging import logger

    logger.remove()
    logger.add(sys.stdout, level="INFO", colorize=True)
    return logger


def force_one_video_file_per_episode(meta) -> None:
    """Make LeRobot write each episode to its own video file (never accumulate).

    lerobot's default packs episodes into ~200 MB video files by repeatedly calling
    concatenate_video_files() to append each new episode onto the current file. That
    concat path intermittently emits an mp4 whose moov atom is missing/misplaced, and the
    NEXT episode's concat then dies reading it back ("moov atom not found" -> av.InvalidData).
    It is codec-independent (both libsvtav1 and h264 hit it) and surfaces on multi-episode
    datasets (e.g. the _failures repos, ~29 episodes). Setting the per-file size cap to ~0
    forces the size check to always start a fresh file (a plain shutil.move), so the fragile
    concat is never taken. Same override is applied to aggregation. Downside: more, smaller
    mp4s — harmless for LeRobot (episode->file is recorded in metadata) and for training.
    """
    meta.info["video_files_size_in_mb"] = 1e-6


class SaveLerobotDataset(PipelineStep):
    name = "Save Temp LerobotDataset"
    type = "libero2lerobot"

    def __init__(self, tasks: list[tuple[Path, Path, str]], robot_type: str = "franka", cameras: str = "default",
                 vcodec: str = "libsvtav1"):
        super().__init__()
        self.tasks = tasks
        self.robot_type = robot_type
        self.cameras = cameras
        self.vcodec = vcodec

    def run(self, data=None, rank: int = 0, world_size: int = 1):
        logger = setup_logger()

        input_h5, output_path, task_instruction = self.tasks[rank]

        if output_path.exists():
            shutil.rmtree(output_path)

        create_kwargs = dict(
            repo_id=f"{input_h5.parent.name}/{input_h5.name}",
            root=output_path,
            fps=20,
            robot_type=self.robot_type,
            features=get_libero_features(self.robot_type, self.cameras),
        )
        if "vcodec" in inspect.signature(LeRobotDataset.create).parameters:
            create_kwargs["vcodec"] = self.vcodec
        dataset = LeRobotDataset.create(**create_kwargs)
        force_one_video_file_per_episode(dataset.meta)

        logger.info(f"start processing for {input_h5}, saving to {output_path}")

        raw_dataset = load_local_episodes(input_h5, self.cameras)
        for episode_index, episode_data in enumerate(raw_dataset):
            with self.track_time("saving episode"):
                for frame_data in episode_data:
                    # Prefer per-episode instruct from the HDF5 (from load_local_episodes for lang variants). Else fall back to the filename-derived task
                    frame_data.setdefault("task", task_instruction)
                    dataset.add_frame(frame_data)
                dataset.save_episode(parallel_encoding=False)
                logger.info(f"process done for {dataset.repo_id}, episode {episode_index}, len {len(episode_data)}")

        dataset.finalize()
        (output_path / "regen_provenance.json").write_text(
            json.dumps(load_demo_provenance(input_h5), indent=2)
        )


def merge_provenance(raw_dirs: list[Path], aggregated_dir: Path) -> None:
    """Concatenate the per-task provenance in aggregation order, keyed by global episode index."""
    merged, episode_index = {}, 0
    for raw_dir in raw_dirs:
        sidecar = raw_dir / "regen_provenance.json"
        if not sidecar.exists():
            continue
        for entry in json.loads(sidecar.read_text()):
            merged[str(episode_index)] = entry
            episode_index += 1
    if merged:
        (aggregated_dir / "meta" / "regen_provenance.json").write_text(json.dumps(merged, indent=2))


def create_aggr_dataset(raw_dirs: list[Path], aggregated_dir: Path):
    if aggregated_dir.exists():
        shutil.rmtree(aggregated_dir)

    repo_ids = [f"{d.parent.name}/{d.name}" for d in raw_dirs]
    aggr_repo_id = f"{aggregated_dir.parent.name}/{aggregated_dir.name}"

    aggregate_datasets(
        repo_ids=repo_ids,
        aggr_repo_id=aggr_repo_id,
        roots=raw_dirs,
        aggr_root=aggregated_dir,
        # keep one video file per episode here  — aggregate_videos() otherwise re-concats avoiding fragile concatenate_video_files().
        video_files_size_in_mb=1e-6,
    )


def delete_temp_data(temp_dirs: list[Path]):
    logger = setup_logger()
    logger.info("Delete temp data_dir")
    for temp_dir in temp_dirs:
        shutil.rmtree(temp_dir)


def main(
    src_paths: list[Path],
    output_path: Path,
    executor: str,
    cpus_per_task: int,
    tasks_per_job: int,
    workers: int,
    resume_dir: Path = None,
    debug: bool = False,
    repo_id: str = None,
    push_to_hub: bool = False,
    robot_type: str = "franka",
    cameras: str = "default",
    vcodec: str = "libsvtav1",
):
    tasks = []
    pattern1 = re.compile(r"_SCENE\d+_(.*?)_demo\.hdf5")
    pattern2 = re.compile(r"(.*?)_demo\.hdf5")
    for src_path in src_paths:
        for input_h5 in src_path.glob("*.hdf5"):
            match = pattern1.search(input_h5.name)
            if match is None:
                match = pattern2.search(input_h5.name)
                if match is None:
                    continue
            tasks.append(
                (
                    input_h5,
                    (output_path / (src_path.name + "_temp") / input_h5.stem).resolve(),
                    match.group(1).replace("_", " "),
                )
            )
    if len(src_paths) > 1:
        aggregate_output_path = output_path / (
            "_".join([src_path.name for src_path in src_paths]) + "_aggregated_lerobot"
        )
    else:
        aggregate_output_path = output_path / f"{src_paths[0].name}_lerobot"
    aggregate_output_path = aggregate_output_path.resolve()

    if debug:
        executor = "local"
        workers = 1
        tasks = tasks[:2]
        push_to_hub = False

    match executor:
        case "local":
            workers = os.cpu_count() // cpus_per_task if workers == -1 else workers
            executor = LocalPipelineExecutor
        case "ray":
            runtime_env = RuntimeEnv(
                env_vars={
                    "HDF5_USE_FILE_LOCKING": "FALSE",
                    "HF_DATASETS_DISABLE_PROGRESS_BARS": "TRUE",
                    "SVT_LOG": "1",
                },
            )
            ray.init(runtime_env=runtime_env)
            executor = RayPipelineExecutor
        case _:
            raise ValueError(f"Executor {executor} not supported")

    executor_config = {
        "tasks": len(tasks),
        "workers": workers,
        **({"cpus_per_task": cpus_per_task, "tasks_per_job": tasks_per_job} if executor is RayPipelineExecutor else {}),
    }

    executor(
        pipeline=[SaveLerobotDataset(tasks, robot_type, cameras, vcodec)], **executor_config, logging_dir=resume_dir
    ).run()
    create_aggr_dataset([task[1] for task in tasks], aggregate_output_path)
    merge_provenance([task[1] for task in tasks], aggregate_output_path)
    delete_temp_data([task[1] for task in tasks])

    for task in tasks:
        shutil.rmtree(task[1].parent, ignore_errors=True)

    if push_to_hub:
        assert repo_id is not None
        tags = ["LeRobot", "libero", robot_type]
        tags.extend([src_path.name for src_path in src_paths])
        LeRobotDataset(
            repo_id=repo_id,
            root=aggregate_output_path,
        ).push_to_hub(
            tags=tags,
            private=False,
            push_videos=True,
            license="apache-2.0",
            upload_large_folder=False,
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--src-paths", type=Path, nargs="+", required=True)
    parser.add_argument("--output-path", type=Path, required=True)
    parser.add_argument("--executor", type=str, choices=["local", "ray"], default="local")
    parser.add_argument("--cpus-per-task", type=int, default=1)
    parser.add_argument(
        "--tasks-per-job", type=int, default=1, help="number of concurrent tasks per job, only used for ray"
    )
    parser.add_argument("--workers", type=int, default=-1, help="number of concurrent jobs to run")
    parser.add_argument("--resume-dir", type=Path, help="logs directory to resume")
    parser.add_argument("--debug", action="store_true")
    parser.add_argument("--repo-id", type=str, help="required when push-to-hub is True")
    parser.add_argument("--push-to-hub", action="store_true", help="upload to hub")
    parser.add_argument(
        "--robot-type",
        type=str,
        default="franka",
        choices=list(ROBOT_JOINT_DIMS.keys()),
        help="robot embodiment the demos were regenerated with (sets dataset metadata and joint feature dims)",
    )
    parser.add_argument(
        "--cameras",
        type=str,
        default="default",
        choices=list(CAMERA_SETS.keys()),
        help="Camera set the demos were regenerated with; must match the regeneration. "
        "default: agentview + wrist; additional: frontview + sideview.",
    )
    parser.add_argument(
        "--vcodec",
        type=str,
        default="libsvtav1",
        choices=["h264", "hevc", "libsvtav1", "auto"],
        help="Video codec for the LeRobot mp4s. Default h264 (ffmpeg libx264) — libsvtav1 (AV1) intermittently "
        "produces unfinalized mp4s ('moov atom not found') during lerobot's per-episode concat, "
        "which crashes conversion on multi-episode datasets (e.g. the _failures repos).",
    )
    args = parser.parse_args()

    main(**vars(args))
