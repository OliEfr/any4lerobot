# LIBERO-Plus Regeneration & Conversion Pipeline

This pipeline regenerates the [LIBERO-Plus](https://github.com/) perturbation benchmark as training
data: it replays the original LIBERO Panda demonstrations inside perturbed environments — across
multiple perturbation types, camera sets, and robot embodiments — and converts the result to LeRobot
v3 datasets for policy training.

It runs in **two stages across two conda environments**:


| Stage         | Script                                           | Environment    | Output                        |
| ------------- | ------------------------------------------------ | -------------- | ----------------------------- |
| 1. Regenerate | `libero_utils/regenerate_libero_plus_dataset.py` | `libero_plus`  | raw HDF5 (per base task)      |
| 2. Convert    | `libero_h5.py`                                   | `lam-policies` | aggregated LeRobot v3 dataset |


The wrapper `regenerate_and_convert_libero_plus.sh` runs both stages end-to-end. The two stages
cannot share one environment: Stage 1 needs the LIBERO-Plus fork's `libero` package, which conflicts
with the LeRobot stack used in Stage 2.

---



## 1. Repository map

Everything lives under `any4lerobot/libero2lerobot/`.


| Path                                             | Role                                                                                                                                                                                |
| ------------------------------------------------ | ----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `libero_utils/libero_plus_tasks.py`              | **Work-item selector.** Enumerates perturbation instances per (dim, suite). Pure file/string logic, no simulator — offline-testable.                                                |
| `libero_utils/regenerate_libero_plus_dataset.py` | **Stage-1 runner.** Builds the perturbed env, replays the base demo, success-filters, writes HDF5 + per-item telemetry.                                                             |
| `libero_utils/regenerate_libero_dataset.py`      | **Shared replay core** (`init_episode`, `replay_demo`, `compute_delta_action`, `drive_to_start_and_splice`, `write_demo_h5`). Also the standalone regenerator for *vanilla* LIBERO. |
| `libero_utils/config.py`                         | Camera sets (`CAMERA_SETS`), robot joint dims, LeRobot feature schema.                                                                                                              |
| `libero_utils/custom_robots/`                    | Registers the non-Panda arms (Mounted/OnTheGround UR5e, Kinova3, IIWA, Sawyer) with robosuite.                                                                                      |
| `libero_h5.py` + `libero_utils/libero_utils.py`  | **Stage-2 converter** (HDF5 → LeRobot v3).                                                                                                                                          |
| `regenerate_and_convert_libero_plus.sh`          | **Wrapper**: regen → convert → cleanup per (robot × suite × dim), sequential.                                                                                                       |
| `experiments/analysis/success_rates.py`          | Summarize any regen metainfo JSON (success rates, telemetry).                                                                                                                       |
| `experiments/analysis/action_fidelity.py`        | Re-execute recorded action labels in-sim to measure label fidelity (see §6.2).                                                                                                      |
| `logs/embodiment_plus/`                          | Wrapper run logs.                                                                                                                                                                   |


The perturbation source is the fork at `LIBERO-plus-ext/` (perturbed BDDLs, init states, benchmark
task map, and the noise/camera/lighting env code).

---



## 2. Environments



### 2.1 `libero_plus` (Stage 1 — regeneration)

```bash
conda create -n libero_plus python=3.10 -y
conda activate libero_plus

# Build prerequisite: robosuite's egl_probe dep builds with cmake. Its CMakeLists declares a pre-3.5
# minimum, which cmake>=4 refuses. Use a 3.x cmake, or keep cmake>=4 and export the policy override.
conda install -c conda-forge "cmake<4" -y          # OR: pip install cmake && export CMAKE_POLICY_VERSION_MINIMUM=3.5

# Fork's libero package (install_requires is empty; deps come next)
pip install -e ~/repos/lam-repos/LIBERO-plus-ext

# Dependencies (live in the requirements files, not setup.py)
conda install -c conda-forge imagemagick -y        # MagickWand system lib for `wand`
pip install -r ~/repos/lam-repos/LIBERO-plus-ext/requirements.txt         # robosuite==1.4.0, robomimic, bddl, gym, egl_probe...
pip install -r ~/repos/lam-repos/LIBERO-plus-ext/extra_requirements.txt   # wand, scikit-image
pip install imagecorruptions                        # sensor-noise dim

# Version pins (required):
pip install "numpy==1.26.4"    # >=1.24 for scikit-image, <2 for the cv2/mujoco ABI
pip install "mujoco==2.3.2"    # robosuite 1.4.0 needs mujoco 2.3.x; 3.x breaks mj_fullM at controller reset
```

Verify: `python -c "import libero, robosuite, wand, imagecorruptions; print(robosuite.__version__)"` → `1.4.0`.

LeRobot is **not** installed here; conversion runs in `lam-policies`.

### 2.2 `lam-policies` (Stage 2 — conversion; one-time)

The converter (`libero_h5.py`) hard-imports `datatrove` and `ray`:

```bash
conda activate lam-policies
# setup your normal lerobot install first here
pip install datatrove ray
# datatrove pins huggingface-hub<1.0, which breaks transformers/lerobot/smolVLA. Restore it
# (datatrove runs fine at 1.8.0 despite its pin):
pip install "huggingface-hub==1.8.0"
python -c "from datatrove.executor import LocalPipelineExecutor; import lerobot, transformers; print('convert env OK')"
```

> **Convert/train coexistence:** `datatrove` and `transformers`/lerobot disagree on `huggingface-hub`
> and pip flips the version on every re-resolve. Either (a) after converting, run
> `pip uninstall -y datatrove ray && pip install "huggingface-hub==1.8.0"` before training, or
> (b) keep a separate convert-only env. `--executor local` never uses `ray` at runtime.

---



## 3. One-time configuration



### 3.1 libero config + env vars

`libero` reads one config file (default `~/.libero/config.yaml`, override with `LIBERO_CONFIG_PATH`).
A repo-local config is provided at `LIBERO-plus-ext/.libero_config/config.yaml` so the fork does not
disturb any existing multiView config. Its keys (note `init_states`, not `init_files`):

```yaml
benchmark_root: .../LIBERO-plus-ext/libero/libero
bddl_files:     .../LIBERO-plus-ext/libero/libero/bddl_files
init_states:    .../LIBERO-plus-ext/libero/libero/init_files
assets:         .../LIBERO_multiView/libero/libero/assets   # or the full LIBERO-Plus assets (§3.2)
datasets:       .../libero_datasets                          # source demos (§3.3)
```

Set two env vars, scoped to the `libero_plus` env and persistent across reboots. `PYTHONPATH` must
point at the fork root because the editable install exposes no top-level package (`import libero`
otherwise fails outside the fork directory):

```bash
conda activate libero_plus
conda env config vars set \
  LIBERO_CONFIG_PATH=~/repos/lam-repos/LIBERO-plus-ext/.libero_config \
  PYTHONPATH=~/repos/lam-repos/LIBERO-plus-ext
conda deactivate && conda activate libero_plus
# verify from any directory:
cd ~ && python -c "from libero.libero import get_libero_path; print(get_libero_path('bddl_files'))"
```



### 3.2 Assets

Rendering requires assets. **Either/or, not both:**

- **Full LIBERO-Plus assets (all dims).** The `assets.zip` from HF `Sylvest/LIBERO-plus` is
self-contained (base assets + LIBERO-Plus `new_objects/`). robosuite resolves scene XML from the
*package path* `LIBERO-plus-ext/libero/libero/assets/`, so symlink the unpacked dir there:
  ```bash
  hf download Sylvest/LIBERO-plus assets.zip --repo-type dataset --local-dir ~/repos/lam-repos/libero_plus_assets_dl
  cd ~/repos/lam-repos/libero_plus_assets_dl && unzip assets.zip
  REAL=$(find . -type d -name assets | head -1)   # the zip nests assets/ under a deep prefix
  ln -sfn "$REAL" ~/repos/lam-repos/LIBERO-plus-ext/libero/libero/assets
  ```
- **multiView base only (camera/noise pilots, zero download).** Point `assets:` at
`LIBERO_multiView/libero/libero/assets`. Lacks LIBERO-Plus textures/objects, so lighting/texture
will fail — use only for a quick camera/noise check.



### 3.3 Source Panda demonstrations

The pipeline replays the *original* LIBERO Panda demos (not a pre-made LIBERO-Plus dataset — those
are 2-camera outputs and cannot substitute). Download with the fork's script:

```bash
conda activate libero_plus
cd ~/repos/lam-repos/LIBERO-plus-ext/benchmark_scripts
python download_libero_datasets.py --datasets all --use-huggingface \
  --download-dir ~/repos/lam-repos/libero_datasets     # must match config `datasets:`
```

`--datasets` accepts `libero_object|libero_goal|libero_spatial|libero_100|all` (`libero_100` covers
`libero_10`). Produces `<download-dir>/<suite>/<base_task>_demo.hdf5`.

---



## 4. Perturbation dimensions

Five dimensions are implemented. Each (robot × suite × dim) is a separate generation combo.


| Dim        | Source                     | Scope               | Items/suite (default)         | Cross-embodiment |
| ---------- | -------------------------- | ------------------- | ----------------------------- | ---------------- |
| `texture`  | `_table_N` / `_tb_N` BDDLs | scene (all cameras) | 1000 (500 scenes × 2 demos)   | ✅                |
| `lighting` | `_light_N` BDDLs           | scene (all cameras) | 1000 (500 scenes × 2 demos)   | ✅                |
| `language` | `_language_N` BDDLs        | instruction only    | 1000 (500 scenes × 2 demos)   | ❌ Panda-only     |
| `add_object` | `_add_N` BDDLs           | scene (all cameras) | 600 (300 scenes × 2 demos)    | ✅                |
| `camera`   | synthesized task name      | agentview viewpoint | 1000 (sampled)                | ✅                |
| `noise`    | synthesized task name      | agentview image     | 1000 (sampled)                | ✅                |

Scene dims (texture/lighting/language/add_object) replay each perturbed scene against `--demos_per_variant`
distinct source demos (default **2** → 1000/dim). Extra demos add trajectory/action diversity under a
fixed visual condition; scene variety stays bddl-capped at 500/dim. **`libero_mix` is OFF by default**:
its files are byte-identical to the per-suite bddls, so folding it in only re-generates duplicate
episodes. Pass `--include-mix` to the runner only to intentionally re-add those duplicates (the wrapper
never enables it). Tune volume with `--demos_per_variant` / `DEMOS_PER_VARIANT` (scene dims) and
`--cap-per-dim` / `CAP_PER_DIM` (all dims).

#### 4d. Lighting: `upstream` vs `grid` variants

The fork's lighting perturbation is not sampled at runtime. `light.sh` sweeps 8 diffuse × 16 dir ×
4 specular × 2 castshadow into 1024 static scene XMLs per scene family, and a bddl's
`(define (problem ...))` header picks one. Upstream's own bddls point each task at ~50 *consecutive*
indices; because diffuse is the slowest axis (stride 128), a whole task lands in a single brightness
band. Across all four suites the shipped bddls reference 522 of 1024 points and **never a red or
green light**, which is why `_lighting_` datasets look like one dim setting repeated.

`LIGHTING_VARIANTS=grid` addresses the grid directly instead. Per task it builds a balanced
stratified assignment — every (diffuse, dir) cell covered equally, specular/castshadow drawn from a
seeded RNG so they are not a function of the other axes — and gives consecutive tasks consecutive
rotation blocks, so the union over tasks tiles the grid evenly rather than clumping. Item count,
demos replayed and success/failure totals are unchanged from `upstream`; only the lighting each
episode carries differs. Output lands under `..._lightinggrid_...` so it never overwrites the
upstream repos.

Defaults come from `experiments/analysis/lighting_render_sweep.py`, which renders one scene per
family across each axis: only 7 of the 16 directions aim the spotlight cone at the table (the other
9 render identically to lamps-off), specular moves mean luma by ~0.1, and at diffuse=0 direction is
a no-op. So the default 100/task is 50 cells (7 lit diffuse levels × 7 downward directions, plus one
lamps-off cell) × 2 reps. Verify a converted dataset with
`experiments/analysis/lighting_coverage.py --mode measured`.


- **language**: physics identical to the base scene; only `(:language …)` changes. Each episode
stores its own instruction in the HDF5 attr `language_instruction`, which the converter uses for
the LeRobot `task` field (falling back to the filename-derived string for legacy raws).
- **camera**: viewpoints are drawn from the benchmark's own empirical set (parsed from
`benchmark/libero_suite_task_map.py`) — every official viewpoint appears at least once, then the
budget is filled by sampling from the same set. Perturbs `agentview` only.
- **noise**: uniform severity 1–50 (motion/gaussian/zoom/fog/glass blur). Perturbs the
`agentview` image only.
- **add_object**: one or more free-body distractors are added to the base scene (each grows the
flattened mujoco state by 13 slots: 7 qpos + 6 qvel; higher `_add_N` indices add more objects). The
runner (`init_add_object_episode`) transplants the demo's joint values onto the add-env state **by
joint name** (robosuite `get_joint_qpos_addr`/`get_joint_qvel_addr`): shared objects get the demo
pose, the added object(s) keep the perturbed env's own placement, and robot/gripper joints come from
the demo (Panda) or from a drive-to-start (cross-embodiment). Actions stay 7-dim. The `.pruned_init`
files are intentionally **not** used — they encode a different base-scene arrangement than the
specific demo being replayed, which would desync the scene from the trajectory. Variants where the
add env is not a joint-superset of the base scene are skipped and counted in metainfo
(`skipped_add_state_mismatch`).

**Excluded:** `_levelX_sampleY` (layout) and robot-init (`initstate≠0`) are permanently out of scope.

### Dim × camera-set validity (enforced by the runner)


| Dim                           | `default` (agentview+wrist) | `all` (+frontview+sideview)              | `additional` (frontview+sideview) |
| ----------------------------- | --------------------------- | ---------------------------------------- | --------------------------------- |
| texture / lighting / language / add_object | ✅              | ✅                                        | ✅                                 |
| camera / noise                | ✅ agentview perturbed       | ✅ agentview perturbed, other views clean | ❌ refused — no agentview          |


Camera/noise are applied natively via the synthesized task name, so with `all` only agentview is
perturbed while wrist/frontview/sideview stay clean.

---



## 5. Cross-embodiment generation (UR5e / Kinova3 / IIWA / Sawyer)

`libero_utils/custom_robots/` registers Mounted/OnTheGround variants of the four arms (auto-imported
by both regen scripts). **Sawyer**: the vendored XML marks head meshes `inertia="shell"` (a mujoco≥3
attribute) which mujoco 2.3.2 rejects; `custom_robots/sawyer_xml.py` generates a version-appropriate
`robot_legacy.xml` automatically.

Cross-embodiment robots are restricted to `texture lighting camera noise add_object` (the
`CROSS_EMB_DIMS` allowlist); only `language` is Panda-only. The restriction lives solely in
the wrapper — the runner accepts any robot × dim combination directly.

### 5.1 Replay strategy

- **All arms keep the PandaGripper** — grasping physics transfer directly; only arm positioning differs.
- **Init** (`drive_to_start_and_splice`): drive the arm's EEF to the settled Panda start goal
(converge ≤1 cm, cap 60 steps), then splice `[new-arm joints + demo gripper/object state]` into a
mujoco init state.
- **Absolute replay** (`--replay_mode absolute`, automatic for non-Panda): a hidden state-only Panda
env replays the original demo on the unperturbed base scene; the target arm tracks the Panda
controller's absolute EEF goal each step (self-correcting, so drift does not compound). Panda keeps
`delta` (its recorded actions are the original demo deltas).
- **Reachability skip** (`--skip_unreachable_start`, default 0.05 m): demos whose start pose the arm
cannot reach are *skipped* (not counted as failures). Never applies to Panda.
- **Tail catch-up** (`--settle_tail_steps`, default 40): after the source trajectory ends, keep
tracking the final goal for up to N recorded steps so a lagging arm can finish; stops on success.



### 5.2 Faithful delta labels (`--exec_recorded_delta`)

Recorded actions stay in the standard LIBERO delta space (`actions`; the executed absolute goal is
also stored in `actions_abs`) so converted datasets mix with the Panda corpus and run in the stock
delta eval env. Plain absolute replay drives the arm with the *absolute goal* while recording a
*delta* label, so when the arm lags the goal by more than one delta step the label saturates and no
longer equals the executed command. `--exec_recorded_delta` (wrapper: `EXEC_RECORDED_DELTA=1`)
corrects this:

**Additional improvements to avoid laggy tracking**

- **direction-preserving clip** (always on): a saturated delta is scaled down as a whole
6-vector rather than clipped per-axis, preserving the commanded direction.
- **execute-what-you-record**: the arm is driven by the recorded delta itself (delta mode), so
the label equals the executed command and the success filter certifies the delta stream.
- **goal-hold catch-up**: when a step's delta would saturate (`step_lag > 1.0`, the pre-clip max
of the six normalized axes), the source goal is held and extra recorded catch-up steps are inserted
(≤10 per event, ≤40 per episode) until `step_lag ≤ 0.8` (hysteresis), the arm stops improving over
3 steps (intended contact → release), or the budget is exhausted. Telemetry: `hold_events`,
`hold_steps_total`, `hold_exhausted`, `hold_blocked`.

Validate with the fidelity harness (§6.2) before adopting for a full run.

---



## 6. Running the pipeline



### 6.1 Wrapper (recommended for full runs)

`regenerate_and_convert_libero_plus.sh` runs regen → convert → cleanup per combo, strictly
sequentially (raw HDF5 is large; see §7). All options are environment variables.

```bash
cd ~/repos/lam-repos/any4lerobot/libero2lerobot

# Panda, all dims, one suite:
ROBOTS="Panda" DIMS="texture lighting language camera noise add_object" SUITES="libero_10" \
  bash regenerate_and_convert_libero_plus.sh

# Cross-embodiment (absolute), allowed dims only, with faithful deltas:
ROBOTS="UR5e Kinova3 IIWA Sawyer" DIMS="texture lighting camera noise add_object" SUITES="libero_10" \
  EXEC_RECORDED_DELTA=1 bash regenerate_and_convert_libero_plus.sh
```


| Variable              | Default                    | Meaning                                              |
| --------------------- | -------------------------- | ---------------------------------------------------- |
| `ROBOTS`              | `UR5e Kinova3 IIWA Sawyer` | Robots to generate.                                  |
| `SUITES`              | `libero_10`                | Task suites.                                         |
| `DIMS`                | `texture`                  | Perturbation dims (space-separated).                 |
| `CAMERAS`             | `all`                      | Camera set (`default`/`additional`/`all`).           |
| `CROSS_EMB_DIMS`      | `texture lighting camera noise add_object` | Dims allowed for non-Panda robots (all but `language`). |
| `EXEC_RECORDED_DELTA` | `0`                        | `1` = absolute robots execute recorded delta (§5.2). |
| `CAP_PER_DIM`         | (empty)                    | Cap items/dim (e.g. `500`); empty = full ~1000.      |
| `DEMOS_PER_VARIANT`   | (empty → 2)                | Scene dims: distinct demos replayed per scene (2 → 1000/dim). |
| `LIGHTING_VARIANTS`   | `upstream`                 | `grid` = address the lighting grid directly (§4d).   |
| `LIGHTING_PER_TASK`   | (empty → 100)              | Grid mode: episodes/task; multiple of the 50 cells.  |
| `LIGHTING_STREAM_SPLIT` | `0`                      | `1` = balance success and `_failures` separately (≥200/task). |
| `SKIP_START`          | `0.05`                     | `--skip_unreachable_start` (m).                      |
| `TAIL_STEPS`          | `40`                       | `--settle_tail_steps`.                               |
| `CONVERT_FAILURES`    | `1`                        | Also convert the `_failures` raw.                    |
| `KEEP_RAW`            | `0`                        | `1` = keep raw HDF5 after convert.                   |
| `NEED_GB`             | `120`                      | Free-disk gate before each combo.                    |


Behavior: output tag is `<suite>_<dim>_<cams>[_<robot>]` (Panda stays un-suffixed for backward
compatibility), so combos never collide. Per-robot replay mode is automatic (Panda→delta,
non-Panda→absolute). Skipped combos (e.g. `language` for a non-Panda robot) are logged. The metainfo
JSON is kept after raw cleanup.

### 6.2 Manual two-stage (to watch a single stage)

```bash
SUITE=libero_10; DIM=texture
RAW=~/repos/lam-repos/liberoplus_regen/${SUITE}_${DIM}_all
OUT=~/repos/lam-repos/liberoplus_lerobot

# Stage 1 — regenerate (env: libero_plus)
conda activate libero_plus; export MUJOCO_GL=egl
cd ~/repos/lam-repos/any4lerobot/libero2lerobot
python libero_utils/regenerate_libero_plus_dataset.py \
  --perturbation_dim $DIM --libero_task_suite $SUITE \
  --robot Panda --cameras all --replay_mode delta \
  --libero_raw_data_root ~/repos/lam-repos/libero_datasets \
  --libero_target_dir $RAW
# writes $RAW/*_demo.hdf5 (successes), ${RAW}_failures/*_demo.hdf5, ${RAW}_metainfo.json

# Stage 2 — convert (env: lam-policies)
conda activate lam-policies
export HDF5_USE_FILE_LOCKING=FALSE HF_DATASETS_DISABLE_PROGRESS_BARS=TRUE SVT_LOG=1
python libero_h5.py --src-paths $RAW --output-path $OUT \
  --robot-type franka --cameras all --executor local
# -> $OUT/${SUITE}_${DIM}_all_lerobot   (--robot-type must match the arm: ur5e|kinova3|iiwa|sawyer)

# Stage 3 — reclaim disk
rm -rf $RAW ${RAW}_failures
```

### 6.3 Why per-dim datasets, and how to merge them

Each (robot × suite × dim) is generated and converted into its **own** LeRobot dataset (tag
`<suite>_<dim>_<cams>[_robot]_lerobot`). This is deliberate:

- **Bounded disk / resumability** — raw HDF5 is large (§9); one combo at a time keeps peak disk to a
  single combo and lets `RESUME_SKIP_EXISTING` skip already-finished combos.
- **Filename collisions** — within a suite every dim writes the same `<base_task>_demo.hdf5` names,
  so different dims cannot share one raw directory; they must be separate dirs.

To train on everything as **one dataset per (robot, suite)**, merge the per-dim datasets afterward.
Keep the raw during generation (`KEEP_RAW=1`), then run a single conversion over all the per-dim raw
directories — the converter aggregates multiple `--src-paths` into one LeRobot dataset (each dim's
episodes keep their own task string, including the perturbed language instructions):

```bash
conda activate lam-policies
RAWROOT=~/repos/lam-repos/liberoplus_regen
python libero_h5.py --cameras all --robot-type franka --executor local \
  --output-path ~/repos/lam-repos/liberoplus_lerobot \
  --src-paths $RAWROOT/libero_10_texture_all $RAWROOT/libero_10_lighting_all \
              $RAWROOT/libero_10_language_all $RAWROOT/libero_10_camera_all \
              $RAWROOT/libero_10_noise_all
# -> one aggregated LeRobot dataset combining all dims (name = joined src names + _aggregated_lerobot;
#    rename the output dir if you want a shorter name).
```

Already-converted per-dim datasets can instead be combined with lerobot's `aggregate_datasets` without
re-converting, but the raw-merge path above reuses the standard converter and needs no extra code.

---



## 7. Testing & verification

Run from `libero2lerobot/` so `config`, `libero_plus_tasks`, and `custom_robots` import as top-level.

**1. Enumerator dry-run (no simulator).** Confirms work-item counts per dim:

```bash
python libero_utils/libero_plus_tasks.py \
  --bddl-root ~/repos/lam-repos/LIBERO-plus-ext/libero/libero/bddl_files --suite libero_10
# expected (default): every dim 1000 -- scene dims 500 scenes x 2 demos, camera/noise sampled
# --demos-per-variant 1  -> scene dims 500 (one demo each); --include-mix -> scene dims 2000 (duplicates)
```

**2. Single-item smoke replays** (env: `libero_plus`, `MUJOCO_GL=egl`, `--cap-per-dim 1`):

```bash
# language — verify the perturbed instruction is stored per episode
python libero_utils/regenerate_libero_plus_dataset.py --perturbation_dim language \
  --libero_task_suite libero_10 --robot Panda --replay_mode delta --cameras all --cap-per-dim 1 \
  --libero_raw_data_root ~/repos/lam-repos/libero_datasets --libero_target_dir /tmp/lang_smoke
# then check the HDF5 attr `language_instruction` matches the instance BDDL's (:language) line.

# camera with --cameras all is accepted; --cameras additional is refused (no agentview).
```

**3. Action-fidelity harness** (env: `libero_plus`). Re-executes recorded labels open-loop and in
k-step chunks; reports how often the label stream reproduces success and how far the EEF drifts. Use
it to compare label schemes (plain absolute vs `--exec_recorded_delta`) before a full run:

```bash
MUJOCO_GL=egl python experiments/analysis/action_fidelity.py \
  --raw ~/repos/lam-repos/liberoplus_regen/libero_10_texture_all_ur5e --robot UR5e --chunk 8
```

**4. Success-rate / telemetry summary** (any env with numpy). Works on both metainfo formats:

```bash
python experiments/analysis/success_rates.py <metainfo.json | dir | glob> [--per-task]
```

**5. Cross-embodiment pilot** before committing an overnight run (~10–15 min per robot × suite):

```bash
conda activate libero_plus; export MUJOCO_GL=egl
for R in UR5e Kinova3 IIWA Sawyer; do
  python libero_utils/regenerate_libero_plus_dataset.py --perturbation_dim texture \
    --libero_task_suite libero_goal --robot $R --replay_mode absolute --cameras all --cap-per-dim 40 \
    --libero_raw_data_root ~/repos/lam-repos/libero_datasets \
    --libero_target_dir ~/repos/lam-repos/liberoplus_regen/pilot_goal_$R
done
python experiments/analysis/success_rates.py ~/repos/lam-repos/liberoplus_regen/pilot_goal_*_metainfo.json
```

Include a combo in the full run if it clears **≥60% of the Panda replay ceiling** for that suite.
Eyeball a few episodes: `python libero_utils/export_h5_videos.py --src <pilot_dir> --out <videos> --max-demos-per-task 2`.

---



## 8. Verify the data trains (smolVLA)

`smolvla_base` expects 3 cameras named `camera1/2/3`; a 4-camera dataset needs a `--rename_map` that
maps three streams onto those names (which also skips the strict feature-count check, so the 4th
stream is loaded-but-unused):

```bash
lerobot-train --policy.path=lerobot/smolvla_base \
  --dataset.repo_id=local/${SUITE}_texture_all --dataset.root=$OUT/${SUITE}_texture_all_lerobot \
  --rename_map='{"observation.images.image":"observation.images.camera1","observation.images.wrist_image":"observation.images.camera2","observation.images.frontview_image":"observation.images.camera3"}' \
  --batch_size=32 --steps=20000 --save_freq=5000 --policy.push_to_hub=false \
  --output_dir=~/repos/lam-repos/smolvla_train_${SUITE}_texture
```

For **live in-loop eval** (rolls out in LIBERO every `--eval_freq` steps, logs `pc_success` + video to
wandb), add an `--env` and make the eval env emit the dataset's camera key names so one `rename_map`
serves both dataset and env:

```bash
  --env.type=libero --env.task=libero_10 \
  --env.camera_name="agentview_image,robot0_eye_in_hand_image,frontview_image" \
  --env.camera_name_mapping='{"agentview_image":"image","robot0_eye_in_hand_image":"wrist_image","frontview_image":"frontview_image"}' \
  --eval_freq=5000 --eval.n_episodes=20 --eval.batch_size=10 \
  --wandb.enable=true --wandb.project=libero-plus-smolvla
```

Notes: set `--policy.scheduler_decay_steps` = `--steps` (or the LR floors early). To train from
scratch on all 4 cameras, use `--policy.type=smolvla` and drop `--rename_map` (converges slower).
Cross-embodiment datasets share the same features/action space; only
`observation.states.joint_state` dim differs (6 for UR5e), which smolVLA ignores.

---



## 9. Reference



### Cost & disk (measured, 4 cameras)

- Regen ~5–20 s/item; a full ~1000-item combo ≈ 2–6 h.
- Raw HDF5 ~~10–20 GB per long-horizon task, **~~145 GB/suite** (+ ~55 GB `_failures`).
- Converted LeRobot output ~3 GB/suite.

Raw HDF5 is uncompressed — regenerate → convert → delete one combo before the next. The wrapper does
this and gates on `NEED_GB` free space.

### Telemetry

Every run writes `<target_dir>_metainfo.json` (kept after cleanup): per item `success`,
`skipped_unreachable_start`, `start_error`, `track_err_{mean,p95,max}`, `clipped_frac`,
`tail_steps_used`; with `--exec_recorded_delta` also `hold_events`, `hold_steps_total`,
`hold_exhausted`, `hold_blocked`.

### Conversion robustness (automatic)

- `moov atom not found` **/** `av.InvalidDataError`: lerobot's per-episode video concat intermittently
emits an unfinalized mp4. The converter forces one video file per episode
(`force_one_video_file_per_episode`), skipping the concat. Costs nothing for training.
- `NoneType` **object is not subscriptable**: demos left half-written by an interrupted regen are
skipped with a warning instead of aborting the dataset.

`--vcodec` (default `libsvtav1`; `h264` encodes faster) is available but is not related to either fix.

### Caveats

- **The vanilla** `regenerate_libero_dataset.py` **cannot run in** `libero_plus` — the fork's benchmark
enumerates the ~2.6k perturbed variants, not the base tasks. Always use
`regenerate_libero_plus_dataset.py` here. The vanilla script is for standard-LIBERO envs.
- **Failures** go to `${RAW}_failures` (and `<tag>_failures_lerobot`). Keep them separate; do not mix
into the success dataset unless training explicitly needs negative examples.
- **Conversion** `--robot-type` **must match the robot** (the wrapper handles this) — it sets the
joint-state feature dim and the dataset's robot tag.

