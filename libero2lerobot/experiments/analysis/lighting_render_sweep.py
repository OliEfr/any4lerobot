"""Render one scene per LIBERO-Plus scene family across the lighting grid's four axes.

The grid is large (1024 points/family) but its axes are not equally visible, and how visible each
one is depends on the scene: `light1`/`light2` are `directional="false"` spotlights at z=4.0 with
MuJoCo's default 45 deg cone, so directions pointing away from the table change nothing, and a
family whose render is dominated by ambient barely responds to `diffuse` at all. Budgeting episodes
across the grid without knowing that is guesswork, so this measures it first.

Renders the same reset state under a probe set per family, writes a contact sheet per family, and
prints mean luma / per-channel stats so the useful axes can be picked before any regeneration run.

Must run in the `libero_plus` env.

Usage:
    python lighting_render_sweep.py --out /tmp/sweep [--resolution 256]
"""

import argparse
import json
import sys
import tempfile
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "libero_utils"))

import lighting_grid as lg  # noqa: E402

# One representative task per family. Ordinary base tasks: the tree also holds ` copy N` duplicates
# and perturbation variants, neither of which we want here.
FAMILY_TASKS = {
    "kitchen": "libero_10/KITCHEN_SCENE3_turn_on_the_stove_and_put_the_moka_pot_on_it.bddl",
    "liv": "libero_10/LIVING_ROOM_SCENE1_put_both_the_alphabet_soup_and_the_cream_cheese_box_in_the_basket.bddl",
    "study": "libero_10/STUDY_SCENE1_pick_up_the_book_and_place_it_in_the_back_compartment_of_the_caddy.bddl",
    "tabletop": "libero_goal/open_the_middle_drawer_of_the_cabinet.bddl",
    "floor": "libero_object/pick_up_the_alphabet_soup_and_place_it_in_the_basket.bddl",
}

_BASE_DIR = 14  # "0 -0.15 -1", the unperturbed light1/light2 direction
_BASE_SPEC = 1  # "0.3 0.3 0.3", the unperturbed light1/light2 specular
_NO_SHADOW = 1  # castshadow="false", the unperturbed default


def probe_set(family: str) -> list[tuple[str, int]]:
    """(label, grid index) probes isolating one axis at a time."""
    spec_names = lg.specular_values(family)
    probes = [
        (f"diffuse={lg.DIFFUSE[d]}", d * 128 + _BASE_DIR * 8 + _BASE_SPEC * 2 + _NO_SHADOW)
        for d in range(len(lg.DIFFUSE))
    ]
    probes += [
        (f"dir={lg.DIRECTIONS[r]}{'' if r in lg.DOWNWARD_DIR_INDICES else ' (up/side)'}",
         4 * 128 + r * 8 + _BASE_SPEC * 2 + _NO_SHADOW)
        for r in range(len(lg.DIRECTIONS))
    ]
    probes += [
        (f"specular={spec_names[s]}", 4 * 128 + _BASE_DIR * 8 + s * 2 + _NO_SHADOW)
        for s in range(4)
    ]
    probes += [
        (f"castshadow={lg.CASTSHADOW[h]}", 4 * 128 + _BASE_DIR * 8 + _BASE_SPEC * 2 + h)
        for h in range(2)
    ]
    return probes


def render(bddl_path: str, resolution: int) -> np.ndarray:
    from libero.libero.envs import OffScreenRenderEnv

    env = OffScreenRenderEnv(
        bddl_file_name=str(bddl_path), camera_heights=resolution, camera_widths=resolution,
        camera_names=["agentview"],
    )
    env.seed(0)
    try:
        obs = env.reset()
        return obs["agentview_image"][::-1].copy()  # robosuite renders bottom-up
    finally:
        env.close()


def contact_sheet(images, labels, cols=6):
    h, w = images[0].shape[:2]
    rows = (len(images) + cols - 1) // cols
    pad = 16
    sheet = Image.new("RGB", (cols * w, rows * (h + pad)), "black")
    draw = ImageDraw.Draw(sheet)
    for i, (img, label) in enumerate(zip(images, labels)):
        x, y = (i % cols) * w, (i // cols) * (h + pad)
        sheet.paste(Image.fromarray(img), (x, y + pad))
        draw.text((x + 2, y + 3), label[:38], fill="white")
    return sheet


def main(args):
    bddl_root = Path(args.bddl_root)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    summary = {}

    for family, rel in FAMILY_TASKS.items():
        base = bddl_root / rel
        if not base.exists():
            print(f"  SKIP {family}: missing {base}")
            continue
        probes = probe_set(family)
        images, labels, stats = [], [], []
        with tempfile.TemporaryDirectory() as tmp:
            baseline = render(base, args.resolution)
            images.append(baseline)
            labels.append("UNPERTURBED")
            for label, index in probes:
                path = lg.synth_bddl(base, index, tmp, family=family)
                img = render(path, args.resolution)
                images.append(img)
                labels.append(label)
                a = img.reshape(-1, 3).astype(np.float32)
                stats.append({
                    "label": label, "index": index, "luma": round(float(a.mean()), 1),
                    "r": round(float(a[:, 0].mean()), 1), "g": round(float(a[:, 1].mean()), 1),
                    "b": round(float(a[:, 2].mean()), 1),
                    "delta_vs_baseline": round(float(np.abs(img.astype(np.float32)
                                                            - baseline.astype(np.float32)).mean()), 2),
                })
        contact_sheet(images, labels).save(out / f"{family}_sweep.png")
        summary[family] = stats
        print(f"\n=== {family}  ({rel})  baseline luma {baseline.mean():.1f} ===")
        print(f"{'probe':34s} {'luma':>6} {'R':>6} {'G':>6} {'B':>6} {'mean|delta|':>11}")
        for s in stats:
            print(f"{s['label']:34s} {s['luma']:6.1f} {s['r']:6.1f} {s['g']:6.1f} {s['b']:6.1f} "
                  f"{s['delta_vs_baseline']:11.2f}")

    (out / "sweep_stats.json").write_text(json.dumps(summary, indent=2))
    print(f"\nContact sheets + stats -> {out}")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--out", required=True)
    p.add_argument("--resolution", type=int, default=256)
    p.add_argument("--bddl_root", default=None,
                   help="defaults to the installed fork's bddl_files")
    a = p.parse_args()
    if a.bddl_root is None:
        from libero.libero import get_libero_path

        a.bddl_root = get_libero_path("bddl_files")
    main(a)
