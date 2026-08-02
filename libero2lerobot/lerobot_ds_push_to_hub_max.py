#!/usr/bin/env python3
"""Push LIBERO-Plus LeRobot datasets to Hugging Face Hub (+ optional collection).

Usage (env: lam-policies):
    cd ~/repos/lam-repos/any4lerobot/libero2lerobot

    # Force-push all libero_goal ur5e dims (success + failures):
    python lerobot_ds_push_to_hub_max.py --robot ur5e --suite libero_goal --force

    # Panda only, one dim:
    python lerobot_ds_push_to_hub_max.py --robot panda --suite libero_goal --dim texture --force

    # Verify what's on Hub vs local (no upload):
    python lerobot_ds_push_to_hub_max.py --robot iiwa --suite libero_goal --verify-only

    # Push successes only:
    python lerobot_ds_push_to_hub_max.py --robot ur5e --suite libero_goal --force --no-failures
"""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path

from huggingface_hub import HfApi
from huggingface_hub.errors import RepositoryNotFoundError
from lerobot.datasets.lerobot_dataset import LeRobotDataset

# --- defaults (maxchr workstation) ---
DEFAULT_OUT = Path("/home/maxchr/repos/lam-repos/liberoplus_lerobot")
DEFAULT_SUCCESS_HF_NAMESPACE = "max-chr"
DEFAULT_FAILURE_HF_NAMESPACE = "LSY-lab"
DEFAULT_COLLECTION_SUCCESS = "max-chr/libero-plus-xemb-multicam-6a4f61d01b2047a847f866e8"
DEFAULT_COLLECTION_FAILURES = (
    "LSY-lab/libero-plus-xemb-multicam-failures-6a5c98c5a5f7ad08cc079735"
)

PANDA_DIMS = ["texture", "lighting", "language", "camera", "noise", "add_object"]
CROSS_EMB_DIMS = ["texture", "lighting", "camera", "noise", "add_object"]


@dataclass
class PushResult:
    dim: str
    kind: str  # success | failures
    repo_id: str
    local_root: Path
    status: str  # ok | skipped | failed | verify_ok | verify_missing
    local_episodes: int | None = None
    local_frames: int | None = None
    local_mp4: int | None = None
    local_bytes: int | None = None
    hub_files: int | None = None
    hub_last_modified: str | None = None
    error: str | None = None


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Push LIBERO-Plus LeRobot datasets to Hugging Face Hub.")
    p.add_argument("--robot", required=True, help="Robot tag: panda, ur5e, iiwa, sawyer, kinova3, …")
    p.add_argument("--suite", default="libero_goal", help="Task suite prefix (default: libero_goal)")
    p.add_argument(
        "--dim",
        action="append",
        dest="dims",
        help="Perturbation dim(s). Repeat or omit for robot default set.",
    )
    p.add_argument("--out", type=Path, default=DEFAULT_OUT, help="Local liberoplus_lerobot root")
    p.add_argument(
        "--hf-user",
        default=DEFAULT_SUCCESS_HF_NAMESPACE,
        help="Hugging Face namespace for successful datasets",
    )
    p.add_argument(
        "--hf-failures-user",
        default=DEFAULT_FAILURE_HF_NAMESPACE,
        help="Hugging Face namespace for failure datasets",
    )
    p.add_argument("--force", action="store_true", help="Delete Hub repo before upload (full overwrite)")
    p.add_argument("--verify-only", action="store_true", help="Report Hub vs local; do not upload")
    p.add_argument("--no-successes", action="store_true", help="Skip success datasets")
    p.add_argument("--no-failures", action="store_true", help="Skip failure datasets")
    p.add_argument("--no-collection", action="store_true", help="Do not add repos to HF collections")
    p.add_argument(
        "--collection-success",
        default=DEFAULT_COLLECTION_SUCCESS,
        help="HF collection slug for successes",
    )
    p.add_argument(
        "--collection-failures",
        default=DEFAULT_COLLECTION_FAILURES,
        help="HF collection slug for failures",
    )
    p.add_argument("--private", action="store_true", help="Create private repos (default: public)")
    return p.parse_args()


def robot_lc(robot: str) -> str:
    return "panda" if robot.lower() == "panda" else robot.lower()


def default_dims(robot: str) -> list[str]:
    return PANDA_DIMS if robot_lc(robot) == "panda" else CROSS_EMB_DIMS


def hub_suite_tag(suite: str) -> str:
    """libero_goal -> libero_plus_goal, libero_10 -> libero_plus_10."""
    if suite.startswith("libero_"):
        return "libero_plus_" + suite[len("libero_") :]
    return f"libero_plus_{suite}"


def _local_tag(suite: str, dim: str, robot: str, failures: bool, *, use_plus_prefix: bool) -> str:
    suite_part = hub_suite_tag(suite) if use_plus_prefix else suite
    tag = f"{suite_part}_{dim}_all"
    if robot_lc(robot) != "panda":
        tag = f"{tag}_{robot_lc(robot)}"
    if failures:
        tag = f"{tag}_failures"
    return tag


def local_dir(out: Path, suite: str, dim: str, robot: str, failures: bool) -> Path:
    # Prefer libero_plus_* (new regen layout); fall back to legacy libero_* on disk.
    for use_plus in (True, False):
        path = out / f"{_local_tag(suite, dim, robot, failures, use_plus_prefix=use_plus)}_lerobot"
        if path.is_dir():
            return path
    return out / f"{_local_tag(suite, dim, robot, failures, use_plus_prefix=True)}_lerobot"


def hub_repo_id(hf_user: str, suite: str, dim: str, robot: str, failures: bool) -> str:
    tag = f"{hub_suite_tag(suite)}_{dim}_all"
    if robot_lc(robot) != "panda":
        tag = f"{tag}_{robot_lc(robot)}"
    if failures:
        tag = f"{tag}_failures"
    return f"{hf_user}/{tag}"


def dir_size_bytes(path: Path) -> int:
    return sum(f.stat().st_size for f in path.rglob("*") if f.is_file())


def count_mp4(path: Path) -> int:
    if not path.exists():
        return 0
    return sum(1 for _ in path.rglob("*.mp4"))


def load_local_meta(root: Path) -> dict:
    info_path = root / "meta" / "info.json"
    with open(info_path) as f:
        return json.load(f)


def hub_info(api: HfApi, repo_id: str) -> tuple[int | None, str | None]:
    try:
        info = api.dataset_info(repo_id, files_metadata=False)
    except RepositoryNotFoundError:
        return None, None
    n_files = len(info.siblings) if info.siblings else 0
    lm = info.last_modified.isoformat() if info.last_modified else None
    return n_files, lm


def push_one(
    api: HfApi,
    *,
    root: Path,
    repo_id: str,
    dim: str,
    kind: str,
    robot: str,
    force: bool,
    verify_only: bool,
    private: bool,
    collection_slug: str | None,
) -> PushResult:
    res = PushResult(dim=dim, kind=kind, repo_id=repo_id, local_root=root, status="failed")

    if not root.is_dir():
        res.status = "verify_missing" if verify_only else "failed"
        res.error = f"local dir missing: {root}"
        return res

    meta = load_local_meta(root)
    res.local_episodes = meta.get("total_episodes")
    res.local_frames = meta.get("total_frames")
    res.local_mp4 = count_mp4(root)
    res.local_bytes = dir_size_bytes(root)

    if verify_only:
        hub_files, hub_lm = hub_info(api, repo_id)
        res.hub_files = hub_files
        res.hub_last_modified = hub_lm
        res.status = "verify_ok" if hub_files is not None else "verify_missing"
        return res

    if force:
        try:
            api.delete_repo(repo_id=repo_id, repo_type="dataset")
            print(f"  deleted old Hub repo: {repo_id}")
        except RepositoryNotFoundError:
            print(f"  no existing Hub repo: {repo_id}")

    print(f"  uploading {repo_id} …")
    ds = LeRobotDataset(repo_id=repo_id, root=root)
    ds.push_to_hub(
        private=private,
        push_videos=True,
        tags=["LeRobot", "libero", "libero-plus", robot_lc(robot), "multicam", dim],
        license="apache-2.0",
    )
    api.update_repo_settings(repo_id, repo_type="dataset", private=private)

    if collection_slug:
        api.add_collection_item(
            collection_slug=collection_slug,
            item_id=repo_id,
            item_type="dataset",
            exists_ok=True,
        )

    hub_files, hub_lm = hub_info(api, repo_id)
    res.hub_files = hub_files
    res.hub_last_modified = hub_lm
    res.status = "ok"
    return res


def fmt_bytes(n: int | None) -> str:
    if n is None:
        return "-"
    for unit in ("B", "KB", "MB", "GB", "TB"):
        if n < 1024:
            return f"{n:.1f}{unit}" if unit != "B" else f"{n}{unit}"
        n /= 1024
    return f"{n:.1f}PB"


def print_report(results: list[PushResult], *, verify_only: bool) -> None:
    mode = "VERIFY" if verify_only else "PUSH"
    print(f"\n{'=' * 100}")
    print(f"{mode} REPORT  ({datetime.now(timezone.utc).strftime('%Y-%m-%d %H:%M UTC')})")
    print(f"{'=' * 100}")
    hdr = (
        f"{'dim':<12} {'kind':<9} {'status':<14} {'eps':>5} {'mp4':>6} "
        f"{'local':>8} {'hub_files':>9} {'hub_modified':<26} repo_id"
    )
    print(hdr)
    print("-" * len(hdr))

    ok = fail = missing = 0
    for r in results:
        if r.status in ("ok", "verify_ok"):
            ok += 1
        elif r.status in ("verify_missing",):
            missing += 1
        else:
            fail += 1
        print(
            f"{r.dim:<12} {r.kind:<9} {r.status:<14} "
            f"{r.local_episodes or '-':>5} {r.local_mp4 or '-':>6} "
            f"{fmt_bytes(r.local_bytes):>8} {r.hub_files or '-':>9} "
            f"{(r.hub_last_modified or '-'):<26} {r.repo_id}"
        )
        if r.error:
            print(f"             └─ {r.error}")

    print("-" * len(hdr))
    print(f"summary: {ok} ok, {missing} missing on Hub, {fail} failed  (total {len(results)})")
    print(f"{'=' * 100}\n")

    if fail > 0 or missing > 0:
        sys.exit(1)


def main() -> None:
    args = parse_args()
    robot = robot_lc(args.robot)
    dims = args.dims or default_dims(robot)
    api = HfApi()

    kinds: list[tuple[str, bool, str | None]] = []
    if not args.no_successes:
        coll = None if args.no_collection else args.collection_success
        kinds.append(("success", False, coll))
    if not args.no_failures:
        coll = None if args.no_collection else args.collection_failures
        kinds.append(("failures", True, coll))

    print(f"robot={robot}  suite={args.suite}  dims={dims}")
    print(f"mode={'verify-only' if args.verify_only else ('force-push' if args.force else 'push')}")
    print(f"success namespace: {args.hf_user}")
    print(f"failure namespace: {args.hf_failures_user}")
    print(f"local root: {args.out}\n")

    results: list[PushResult] = []
    for dim in dims:
        for kind, is_failures, collection_slug in kinds:
            root = local_dir(args.out, args.suite, dim, robot, is_failures)
            namespace = args.hf_failures_user if is_failures else args.hf_user
            repo_id = hub_repo_id(namespace, args.suite, dim, robot, is_failures)
            print(f"\n=== {kind} / {dim} ===")
            print(f"  local: {root}")
            print(f"  hub:   {repo_id}")
            try:
                res = push_one(
                    api,
                    root=root,
                    repo_id=repo_id,
                    dim=dim,
                    kind=kind,
                    robot=robot,
                    force=args.force,
                    verify_only=args.verify_only,
                    private=args.private,
                    collection_slug=collection_slug,
                )
            except Exception as exc:
                res = PushResult(
                    dim=dim,
                    kind=kind,
                    repo_id=repo_id,
                    local_root=root,
                    status="failed",
                    error=str(exc),
                )
            results.append(res)

    print_report(results, verify_only=args.verify_only)


if __name__ == "__main__":
    main()
