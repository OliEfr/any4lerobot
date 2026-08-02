"""Address the LIBERO-Plus pre-baked lighting grid, and build balanced coverage over it.

LIBERO-Plus does not sample lighting at runtime. Its generator
(`libero/libero/assets/scenes/lights/light.sh`) sweeps a 4-deep nested loop over
8 diffuse x 16 dir x 4 specular x 2 castshadow and writes 1024 static scene XMLs per scene
family, one auto-generated `@register_problem` class per XML. A bddl's `(define (problem ...))`
header is the only thing that selects one. So the grid index decomposes as

    index = diffuse_i * 128 + dir_i * 8 + specular_i * 2 + castshadow_i

Upstream's own bddls point each task at a *contiguous* block of ~50 consecutive indices. Because
diffuse is the slowest axis, one block sits inside a single diffuse band -> every episode of a task
renders at the same brightness, and red/green are never referenced by any bddl at all. This module
exists to address the grid directly instead: pick indices, synthesize the one-line bddl header that
selects them, and prove the coverage before spending compute.

All 1024 XMLs, problem classes and region-sampler entries already exist on disk for every family;
only ~half are reachable from any bddl.
"""

import random
import re
from collections import Counter, namedtuple
from pathlib import Path

# Grid axes, verbatim from light.sh. Order is load-bearing: it defines the index decomposition.
DIFFUSE = [
    "0.0 0.0 0.0",
    "0.3 0.3 0.3",
    "0.5 0.5 0.5",
    "0.7 0.7 0.7",
    "1.0 1.0 1.0",
    "1.0 0.0 0.0",
    "0.0 1.0 0.0",
    "0.0 0.0 1.0",
]
DIRECTIONS = [
    "0 0 -1", "0 0 1", "0 -1 0", "0 1 0", "-1 0 0", "1 0 0",
    "0.5 0.5 -1", "0.5 -0.5 -1", "-0.5 0.5 -1", "-0.5 -0.5 -1",
    "0.5 0.5 1", "0.5 -0.5 1", "-0.5 0.5 1", "-0.5 -0.5 1",
    "0 -0.15 -1", "0 -0.3 -0.8",
]
CASTSHADOW = ["true", "false"]

# The 4th specular value is the family's own base highlight, so kitchen differs from the rest.
_SPECULAR_HEAD = ["0.0 0.0 0.0", "0.3 0.3 0.3", "0.7 0.7 0.7"]
_SPECULAR_TAIL = {"kitchen": "0.8 0.8 0.8"}
_SPECULAR_TAIL_DEFAULT = "1.0 1.0 1.0"

GRID_SIZE = len(DIFFUSE) * len(DIRECTIONS) * 4 * len(CASTSHADOW)  # 1024

# The lights sit above the scene (pos z=4.0) and light1/light2 are `directional="false"`, i.e.
# spotlights with MuJoCo's default 45 deg cone. Only directions with z<0 aim that cone at the
# table; the rest leave the scene on ambient/headlight alone whatever `diffuse` says.
DOWNWARD_DIR_INDICES = [i for i, d in enumerate(DIRECTIONS) if float(d.split()[2]) < 0]

# Scene family <-> problem-class prefix. The base task's own bddl header names the family; the
# perturbed classes reuse that prefix with the family token and grid index appended.
FAMILY_BY_BASE_PROBLEM = {
    "libero_kitchen_tabletop_manipulation": "kitchen",
    "libero_living_room_tabletop_manipulation": "liv",
    "libero_study_tabletop_manipulation": "study",
    "libero_tabletop_manipulation": "tabletop",
    "libero_floor_manipulation": "floor",
}
CLASS_PREFIX_BY_FAMILY = {
    "kitchen": "Libero_Kitchen_Tabletop_Manipulation",
    "liv": "Libero_Living_Room_Tabletop_Manipulation",
    "study": "Libero_Study_Tabletop_Manipulation",
    "tabletop": "Libero_Tabletop_Manipulation",
    "floor": "Libero_Floor_Manipulation",
}

LightParams = namedtuple("LightParams", ["diffuse", "dir", "specular", "castshadow"])

_PROBLEM_RE = re.compile(r"\(define\s*\(problem\s+(\S+?)\)")


def specular_values(family: str) -> list[str]:
    return _SPECULAR_HEAD + [_SPECULAR_TAIL.get(family, _SPECULAR_TAIL_DEFAULT)]


def index_to_params(family: str, index: int) -> LightParams:
    if not 0 <= index < GRID_SIZE:
        raise ValueError(f"grid index {index} out of range [0, {GRID_SIZE})")
    d, rem = divmod(index, 128)
    r, rem = divmod(rem, 8)
    s, h = divmod(rem, 2)
    return LightParams(DIFFUSE[d], DIRECTIONS[r], specular_values(family)[s], CASTSHADOW[h])


def axis_indices(index: int) -> tuple[int, int, int, int]:
    """(diffuse_i, dir_i, specular_i, castshadow_i) — for coverage checks that ignore family."""
    d, rem = divmod(index, 128)
    r, rem = divmod(rem, 8)
    s, h = divmod(rem, 2)
    return d, r, s, h


def problem_name_of(bddl_path) -> str:
    with open(bddl_path) as f:
        m = _PROBLEM_RE.search(f.readline())
    if m is None:
        raise ValueError(f"no (problem ...) header in {bddl_path}")
    return m.group(1)


_PERTURBED_RE = re.compile(r"_((?:kitchen|liv|study|tabletop|floor))_light_sync_modified_(\d+)$")


def family_of(bddl_path) -> str:
    """Scene family from a bddl's problem header — base task or perturbed variant."""
    name = problem_name_of(bddl_path).lower()
    perturbed = _PERTURBED_RE.search(name)
    if perturbed:
        return perturbed.group(1)
    try:
        return FAMILY_BY_BASE_PROBLEM[name]
    except KeyError:
        raise ValueError(f"unknown scene family for problem {name!r} in {bddl_path}") from None


def index_of(bddl_path) -> int | None:
    """Grid index a perturbed bddl selects, or None for an unperturbed task."""
    perturbed = _PERTURBED_RE.search(problem_name_of(bddl_path).lower())
    return int(perturbed.group(2)) if perturbed else None


def perturbed_problem_name(family: str, index: int) -> str:
    return f"{CLASS_PREFIX_BY_FAMILY[family]}_{family}_light_sync_modified_{index}"


def synth_bddl(base_bddl_path, index: int, out_dir, family: str = None) -> Path:
    """Write `<base>_light_<index>.bddl`, identical to the base task but for the problem header.

    Keeping the `_light_<n>` suffix matters: `strip_perturbation_suffix` recovers the base task
    name from it, so the rest of the enumeration path is unchanged.
    """
    base_bddl_path = Path(base_bddl_path)
    family = family or family_of(base_bddl_path)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / f"{base_bddl_path.stem}_light_{index}.bddl"
    text = base_bddl_path.read_text()
    header = _PROBLEM_RE.search(text)
    if header is None:
        raise ValueError(f"no (problem ...) header in {base_bddl_path}")
    out_path.write_text(
        text[: header.start(1)] + perturbed_problem_name(family, index) + text[header.end(1) :]
    )
    return out_path


def scene_xml_relpath(family: str, index: int) -> str:
    return f"scenes/lights/{family}_light_sync_modified_{index}.xml"


def verify_against_assets(assets_root, family: str, indices=None) -> int:
    """Assert index_to_params matches the on-disk XMLs. Returns how many were checked."""
    light_re = re.compile(r'<light name="(?:light1|light2|light_kitchen)"[^>]*>')
    indices = range(GRID_SIZE) if indices is None else list(indices)
    for index in indices:
        xml = Path(assets_root) / scene_xml_relpath(family, index)
        element = light_re.search(xml.read_text()).group(0)
        actual = LightParams(
            *(re.search(rf'{a}="([^"]*)"', element).group(1)
              for a in ("diffuse", "dir", "specular", "castshadow"))
        )
        expected = index_to_params(family, index)
        if actual != expected:
            raise AssertionError(f"{xml.name}: expected {expected}, XML has {actual}")
    return len(indices)


def _cell_list(dir_indices, collapse_dark):
    """(diffuse, dir) cells worth rendering. At diffuse=0 the lamps are off, so dir is a no-op."""
    cells = []
    for d in range(len(DIFFUSE)):
        cells += [(d, r) for r in (dir_indices[:1] if d == 0 and collapse_dark else dir_indices)]
    return cells


def stratified_indices(n: int, seed: int, block: int = 0, dir_indices=None,
                       collapse_dark: bool = True) -> list[int]:
    """`n` grid indices covering every (diffuse, dir) cell, with specular/shadow balanced.

    Stratify the factor of interest, randomize the nuisance factors: which lightings appear and how
    often is fixed and balanced (drawing n of 1024 at random would leave per-task diffuse counts at
    mean n/8 with std ~sqrt(n/8), a >2x imbalance), while *which* of the 8 (specular, castshadow)
    combinations lands on each (diffuse, dir) cell comes from a seeded RNG, so specular is not a
    deterministic function of the other two axes.

    `block` rotates that assignment, so consecutive (suite, robot, task) cells tile the grid evenly
    rather than scattering over it as independent per-cell draws would.

    Defaults follow the measured render sweep (`experiments/analysis/lighting_render_sweep.py`):
    only `DOWNWARD_DIR_INDICES` are used because the other 9 aim the spotlight cone away from the
    scene and render pixel-identical to lamps-off, and `collapse_dark` gives the diffuse=0 row a
    single slot for the same reason.
    """
    dir_indices = DOWNWARD_DIR_INDICES if dir_indices is None else list(dir_indices)
    cells = _cell_list(dir_indices, collapse_dark)
    if n % len(cells):
        raise ValueError(f"n={n} must be a multiple of {len(cells)} cells "
                         f"(8 diffuse x {len(dir_indices)} dir"
                         f"{', dark row collapsed' if collapse_dark else ''})")
    reps = n // len(cells)
    # One balanced (specular, castshadow) offset per cell, shared by every block so the rotation
    # stays a clean partition; the shuffle is what removes the arithmetic structure.
    base = [z for z in range(8) for _ in range(len(cells) // 8)]
    base += random.Random(seed).sample(range(8), len(cells) - len(base))
    random.Random(seed).shuffle(base)
    # Rep-major, so each consecutive run of len(cells) is itself one balanced pass over the grid
    # and callers can split the assignment into whole balanced blocks by slicing.
    out = []
    for j in range(reps):
        for slot, (d, r) in enumerate(cells):
            s, h = divmod((base[slot] + block + j) % 8, 2)
            out.append(d * 128 + r * 8 + s * 2 + h)
    return out


def n_cells(dir_indices=None, collapse_dark: bool = True) -> int:
    """Size of one balanced pass over the grid, i.e. the block size for splitting assignments."""
    dir_indices = DOWNWARD_DIR_INDICES if dir_indices is None else list(dir_indices)
    return len(_cell_list(dir_indices, collapse_dark))


def assert_coverage(indices, dir_indices=None, collapse_dark: bool = True) -> dict:
    """Check the marginals of one cell's assignment. Cheap, and runs before any compute."""
    dir_indices = DOWNWARD_DIR_INDICES if dir_indices is None else list(dir_indices)
    cells = _cell_list(dir_indices, collapse_dark)
    if len(indices) % len(cells):
        raise AssertionError(f"{len(indices)} indices is not a whole number of {len(cells)} cells")
    reps = len(indices) // len(cells)
    axes = [axis_indices(i) for i in indices]
    got = Counter((a[0], a[1]) for a in axes)
    expected = Counter({c: reps for c in cells})
    if got != expected:
        missing = {c: expected[c] for c in expected if got[c] != expected[c]}
        raise AssertionError(f"(diffuse, dir) cells not covered exactly {reps}x: {missing}")
    # The construction balances the 8 (specular, castshadow) pairs, their marginals follow from that
    # Exact balance needs cells % 8 == 0, and each cell contributing `reps` consecutive
    # combinations widens the achievable bound to `reps` hence the tolerance rather than 1
    pairs = Counter((a[2], a[3]) for a in axes)
    if len(pairs) != 8 or max(pairs.values()) - min(pairs.values()) > max(1, reps):
        raise AssertionError(f"(specular, castshadow) pairs imbalanced: {dict(pairs)}")
    return {"n": len(indices), "cells": len(cells), "reps": reps,
            "per_diffuse": dict(Counter(a[0] for a in axes)),
            "specular": dict(Counter(a[2] for a in axes)),
            "castshadow": dict(Counter(a[3] for a in axes))}


if __name__ == "__main__":
    # Offline self-test: the hardcoded axes above must still match the installed scene XMLs, and a
    # default assignment must cover every cell. Run this after any assets.zip change.
    import argparse

    ap = argparse.ArgumentParser(description="verify the grid decode against the installed assets")
    ap.add_argument("--assets-root", required=True, help="path to libero/libero/assets")
    ap.add_argument("--per-task", type=int, default=100)
    args = ap.parse_args()

    for scene_family in CLASS_PREFIX_BY_FAMILY:
        checked = verify_against_assets(args.assets_root, scene_family)
        print(f"{scene_family:9s} {checked}/{GRID_SIZE} scene XMLs match index_to_params")
    print(f"\ndownward directions: {DOWNWARD_DIR_INDICES} ({len(DOWNWARD_DIR_INDICES)}/{len(DIRECTIONS)})")
    print(f"assignment coverage: {assert_coverage(stratified_indices(args.per_task, seed=0))}")
