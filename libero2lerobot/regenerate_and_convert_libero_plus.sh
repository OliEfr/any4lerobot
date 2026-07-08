#!/bin/bash
# LIBERO-Plus regeneration -> LeRobot conversion -> cleanup, one (robot x suite) combo at a time.
#

# Extended for cross-embodiment generation:
#   - ROBOTS may list Panda UR5e Kinova3 IIWA Sawyer.
#   - Non-Panda robots replay in `absolute` mode (self-correcting EEF-goal tracking; rescues
#     Sawyer, see experiments/analysis) but record delta-equivalent `actions` and `actions_abs`.
#     Panda keeps proven `delta` replay (its recorded actions are the original demo actions).
#   - Unreachable-start demos are skipped (not counted as failures); per-item telemetry goes
#     to <raw>_metainfo.json, which is KEPT after cleanup (it is tiny and feeds the analysis).
#
# Combos run sequentially because raw 4-camera HDF5 is uncompressed
# (~150-250 GB per full libero_10-scale combo).
#
# Failure policy: regen failures delete partial raw and continue; convert failures keep
# artifacts and stop, so the next combo does not fill the disk.

set -u

# ---------------- config ----------------
ROBOTS=(${ROBOTS:-UR5e Kinova3 IIWA Sawyer})
SUITES=(${SUITES:-libero_goal libero_10})
DIM="${DIM:-texture}"                 # texture|lighting (scene-level; ok for --cameras all)
CAMERAS="${CAMERAS:-all}"             # all = agentview+wrist+frontview+sideview
CAP_PER_DIM="${CAP_PER_DIM:-}"        # empty = full (~1000 items/suite); set e.g. 500 to halve
SKIP_START="${SKIP_START:-0.05}"      # --skip_unreachable_start (m); <=0 disables
TAIL_STEPS="${TAIL_STEPS:-40}"        # --settle_tail_steps (absolute mode)
CONVERT_FAILURES="${CONVERT_FAILURES:-1}"  # also convert the *_failures raw (separate dataset)
KEEP_RAW="${KEEP_RAW:-0}"             # 1 = do not delete raw HDF5 after successful convert
NEED_GB="${NEED_GB:-300}"             # free-disk gate before each combo
CONVERT_WORKERS="${CONVERT_WORKERS:--1}"    # -1 = all CPUs (os.cpu_count()); set 1 if fs issues return
CONVERT_VCODEC="${CONVERT_VCODEC:-h264}"    # h264 is the most stable in current runs
RESUME_SKIP_EXISTING="${RESUME_SKIP_EXISTING:-1}"  # skip combo if final output already exists
CONTINUE_ON_CONVERT_FAIL="${CONTINUE_ON_CONVERT_FAIL:-0}"  # 1 = keep regenerating even if conversion fails

BASE=/home/maxchr/repos/lam-repos
SRC=$BASE/any4lerobot/libero2lerobot
DATA=$BASE/libero_datasets
RAWROOT=$BASE/liberoplus_regen
OUT=$BASE/liberoplus_lerobot
LOGDIR=$SRC/logs/embodiment_plus
mkdir -p "$LOGDIR" "$RAWROOT" "$OUT"

REGEN_ENV=libero_plus
CONVERT_ENV=lam-policies

log() { echo "[$(date +%F_%T)] $*"; }

check_disk() { # args: label
    local free_gb
    free_gb=$(df --output=avail -BG "$BASE" | tail -1 | tr -dc '0-9')
    if [ "$free_gb" -lt "$NEED_GB" ]; then
        log "ABORT before $1: ${free_gb}G free < ${NEED_GB}G required"
        exit 1
    fi
    log "START $1 (${free_gb}G free)"
}

scan_zero_block() { # args: dir label; detect lost-writeback files
    # A file with apparent size >0 but 0 allocated blocks ("sparse zero") means its data was
    # silently dropped by the filesystem (e.g. ext4 "bad block bitmap checksum" / EBADMSG on
    # writeback). Treat it as corrupt even though it "exists".
    local dir="$1" label="$2" bad
    [ -d "$dir" ] || return 0
    bad=$(find "$dir" -type f -printf '%s %b %p\n' 2>/dev/null | awk '$1>0 && $2==0 {print $3}')
    if [ -n "$bad" ]; then
        log "CORRUPTION $label: lost-writeback (size>0, 0 blocks) files in $dir:"
        echo "$bad" | sed 's/^/    /'
        log "This indicates filesystem/hardware corruption. Check: journalctl -k | grep EXT4-fs"
        log "ABORTING — raw kept for re-convert after fsck. Discard outputs from this run."
        exit 2
    fi
    log "integrity OK $label (no zero-block files in $dir)"
}

regen() { # args: robot suite mode raw_dir logfile
    MUJOCO_GL=egl conda run --no-capture-output -n $REGEN_ENV \
      python "$SRC/libero_utils/regenerate_libero_plus_dataset.py" \
        --perturbation_dim "$DIM" --libero_task_suite "$2" \
        --robot "$1" --replay_mode "$3" --cameras "$CAMERAS" \
        ${CAP_PER_DIM:+--cap-per-dim "$CAP_PER_DIM"} \
        --skip_unreachable_start "$SKIP_START" --settle_tail_steps "$TAIL_STEPS" \
        --libero_raw_data_root "$DATA" --libero_target_dir "$4" \
        </dev/null >"$5" 2>&1
}

convert() { # args: raw_dir robot_lc logfile
    HDF5_USE_FILE_LOCKING=FALSE HF_DATASETS_DISABLE_PROGRESS_BARS=TRUE SVT_LOG=1 \
    conda run --no-capture-output -n $CONVERT_ENV \
      python "$SRC/libero_h5.py" \
        --src-paths "$1" --output-path "$OUT" \
        --robot-type "$2" --cameras "$CAMERAS" --executor local \
        --vcodec "$CONVERT_VCODEC" --workers "$CONVERT_WORKERS" \
        </dev/null >"$3" 2>&1
}

# ---------------- main ----------------
cd "$SRC"
for ROBOT in "${ROBOTS[@]}"; do
    robot_lc=$(echo "$ROBOT" | tr '[:upper:]' '[:lower:]')
    [ "$ROBOT" = "Panda" ] && robot_lc=franka
    MODE=$([ "$ROBOT" = "Panda" ] && echo delta || echo absolute)

    for SUITE in "${SUITES[@]}"; do
        # Panda keeps the historical un-suffixed tag (libero_10_texture_all etc.)
        TAG="${SUITE}_${DIM}_${CAMERAS}"
        [ "$ROBOT" != "Panda" ] && TAG="${TAG}_$(echo "$ROBOT" | tr '[:upper:]' '[:lower:]')"
        RAW=$RAWROOT/$TAG
        DONE_MAIN=$OUT/${TAG}_lerobot
        DONE_FAIL=$OUT/${TAG}_failures_lerobot

        if [ "$RESUME_SKIP_EXISTING" = "1" ] && [ -d "$DONE_MAIN" ]; then
            if [ "$CONVERT_FAILURES" != "1" ] || [ -d "$DONE_FAIL" ]; then
                log "skip $TAG: found existing output(s) (resume mode)"
                continue
            fi
        fi

        check_disk "$TAG"
        if ! regen "$ROBOT" "$SUITE" "$MODE" "$RAW" "$LOGDIR/${TAG}_regen.log"; then
            log "regen FAILED $TAG (see ${TAG}_regen.log) — deleting partial raw, skipping combo"
            rm -rf "$RAW" "${RAW}_failures"
            continue
        fi
        log "regen OK $TAG: $(grep -oE 'Done\. [0-9]+/[0-9]+ successful[^.]*' "$LOGDIR/${TAG}_regen.log" | tail -1)"

        if convert "$RAW" "$robot_lc" "$LOGDIR/${TAG}_convert.log"; then
            log "convert OK $TAG -> $OUT/${TAG}_lerobot"
            scan_zero_block "$DONE_MAIN" "$TAG"
        else
            if [ "$CONTINUE_ON_CONVERT_FAIL" = "1" ]; then
                log "convert FAILED $TAG (see ${TAG}_convert.log) — artifacts kept, CONTINUING"
                continue
            fi
            log "convert FAILED $TAG (see ${TAG}_convert.log) — artifacts kept, ABORTING"
            exit 1
        fi

        if [ "$CONVERT_FAILURES" = "1" ] && [ -d "${RAW}_failures" ] && [ -n "$(ls -A "${RAW}_failures" 2>/dev/null)" ]; then
            if convert "${RAW}_failures" "$robot_lc" "$LOGDIR/${TAG}_convert_failures.log"; then
                log "convert OK $TAG failures -> $OUT/${TAG}_failures_lerobot"
                scan_zero_block "$DONE_FAIL" "${TAG}_failures"
            else
                if [ "$CONTINUE_ON_CONVERT_FAIL" = "1" ]; then
                    log "convert FAILED $TAG failures — artifacts kept, CONTINUING"
                    continue
                fi
                log "convert FAILED $TAG failures — artifacts kept, ABORTING"
                exit 1
            fi
        fi

        if [ "$KEEP_RAW" != "1" ]; then
            rm -rf "$RAW" "${RAW}_failures"   # ${RAW}_metainfo.json is kept on purpose
            log "cleanup OK $TAG (metainfo kept: ${RAW}_metainfo.json)"
        fi
    done
done
log "ALL COMBOS DONE"
