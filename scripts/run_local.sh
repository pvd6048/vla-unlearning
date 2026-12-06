#!/bin/bash
# Runs on a machine without Slurm (see CALIBRATION.md). After scripts/setup_cluster.sh:
#   bash scripts/run_local.sh           the calibration (run cal, scripts/calibrate.py)
#   bash scripts/run_local.sh --main    the main run (run goal_s0, scripts/main_run.py: stream S8, ten tasks)
#   ... --pack                          only pack what exists now (e.g. while a stuck run is still going;
#                                       calibration drift metrics are included only if computed before)
#   ... --drift-only                    only the drift metrics of the models trained so far: extract their
#                                       missing probe features and Fisher, compute the metrics, pack. No
#                                       training or eval (so no simulator checks); the rest of the plan and
#                                       its recorded failures stay for a normal rerun
# Safe to rerun: finished work is skipped and interrupted work resumes. Everything to send back ends up
# in $VLU_STORE/<calibration|main>[_drift]_<host>/ and its .tar.gz (no model weights).
set -uo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/../slurm/env.sh"
source "$VLU_PROJECT_DIR/slurm/lib.sh"  # select_mode, package, finish_run
cd "$VLU_PROJECT_DIR"
MODE=calibration PACK=0 DRIFT_ONLY=0
for arg in "$@"; do
    case "$arg" in
        --main) MODE=main ;;
        --pack) PACK=1 ;;
        --drift-only) DRIFT_ONLY=1 ;;
        *) echo "unknown option $arg (expected --main, --pack, --drift-only)"; exit 2 ;;
    esac
done
select_mode "$MODE"  # RUN PLAN REPORT DRIFT REQUIRED_TASKS
# --drift-only packs into its own directory: the tarball and worker logs of the run itself stay as they are
OUT="$VLU_STORE/${MODE}$([ "$DRIFT_ONLY" = 1 ] && echo _drift)_$(hostname)"
mkdir -p "$OUT"
exec > >(tee -a "$OUT/run_local.log") 2>&1
echo "=== $(date)  $MODE$([ "$DRIFT_ONLY" = 1 ] && echo ", drift only"): run $RUN  output $OUT"

if [ "$PACK" = 1 ]; then
    [ -f "$OUT/environment.txt" ] || nvidia-smi > "$OUT/environment.txt" 2>&1
    package
    echo "Please send back: $OUT.tar.gz"
    exit 0
fi

# 1. Environment ---------------------------------------------------------------------------------
{
    echo "host $(hostname)  date $(date)  commit $(git rev-parse HEAD 2>/dev/null)$(git diff --quiet 2>/dev/null || echo -dirty)"
    nvidia-smi
    echo "cpus $VLU_CPUS"; free -g; df -h "$VLU_STORE"
    "$MAIN_PY" -c "import torch, flash_attn, transformers; print('torch', torch.__version__, 'cuda', torch.version.cuda,
'flash_attn', flash_attn.__version__, 'transformers', transformers.__version__,
[torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())])"
    "$SIM_PY" -c "import mujoco, robosuite, torch; print('sim: mujoco', mujoco.__version__, 'robosuite', robosuite.__version__, 'torch', torch.__version__)"
} > "$OUT/environment.txt" 2>&1
cat "$OUT/environment.txt"

# 2. Simulator, for the evals (not with --drift-only, which evaluates nothing). Rendering: the GPUs' EGL
#    driver if a test render works on every GPU (each GPU's worker renders its evals there, see
#    slurm/eval.sbatch), else Mesa (software, one device: 0) ------------------------------------------
render_test() {  # render_test <gpu|mesa> <EGL device>
    VLU_RENDER="$1" RENDER_DEVICE="$2" bash -c 'source slurm/env.sh; CUDA_VISIBLE_DEVICES="" MUJOCO_EGL_DEVICE_ID=$RENDER_DEVICE "$SIM_PY" - <<"PY"
import os
import sys
sys.path.insert(0, ".")
print("render test: VLU_RENDER", os.environ["VLU_RENDER"], "EGL device", os.environ["MUJOCO_EGL_DEVICE_ID"],
      "EGL vendor file", os.environ.get("__EGL_VENDOR_LIBRARY_FILENAMES", "(system default)"))
from vlu.eval.libero_client import LIBERO_NOOP, make_env
env, init_states = make_env("A")
env.reset()
env._env.set_init_state(init_states[0])
raw_obs, _, _, _ = env._env.step(LIBERO_NOOP)  # as in vlu/eval/libero_client.py
image = raw_obs["agentview_image"]
assert image.shape == (256, 256, 3) and image.std() > 1, "blank render"
print("render OK", image.shape, float(image.mean()))
PY'
}
gpu_render_ok() {
    local index
    for index in $(nvidia-smi --query-gpu=index --format=csv,noheader); do
        render_test gpu "$index" >> "$OUT/environment.txt" 2>&1 || return 1
    done
}
# Every task A-J exists in LIBERO-Goal with its training instruction and enough initial states
# (scripts/check_tasks.py): found now, not at the first eval of a task, hours into the run. The tasks the
# run evaluates (REQUIRED_TASKS; the calibration: A and B) must be usable; for the others it is a warning
# (an early one for the main run). Returns 1 = stop.
task_preflight() {
    if VLU_RENDER_DEVICE=$([ "$VLU_RENDER" = gpu ] && nvidia-smi --query-gpu=index --format=csv,noheader | head -1 || echo 0) \
       REQUIRED_TASKS="$REQUIRED_TASKS" bash -c 'source slurm/env.sh
CUDA_VISIBLE_DEVICES="" MUJOCO_EGL_DEVICE_ID=$VLU_RENDER_DEVICE "$SIM_PY" scripts/check_tasks.py ${REQUIRED_TASKS:+--required "$REQUIRED_TASKS"}' \
       >> "$OUT/environment.txt" 2>&1; then
        grep "^WARNING" "$OUT/environment.txt" | tail -5
        return 0
    fi
    echo "ERROR: a task this run evaluates is not usable in LIBERO (see environment.txt)"
    return 1
}
if [ "$DRIFT_ONLY" = 0 ]; then
    if gpu_render_ok; then export VLU_RENDER=gpu
    elif render_test mesa 0 >> "$OUT/environment.txt" 2>&1; then export VLU_RENDER=mesa
    else echo "ERROR: LIBERO cannot render with the GPU or with Mesa (see environment.txt)"; package; exit 1; fi
    echo "rendering: $VLU_RENDER" | tee -a "$OUT/environment.txt"
    task_preflight || { package; exit 1; }
fi

# 3. Base tests (tests/README.md); --drift-only: those of the drift code and of the worker machinery ----
ALL_TESTS=(tests/test_stream_metrics.py tests/test_calibration.py tests/test_drift_params.py tests/test_drift_extract.py tests/test_ops.py tests/test_npo.py tests/test_gu.py tests/test_gu_npo_rt.py tests/test_sharp_minmax.py tests/test_saliency.py
           tests/test_task_arithmetic_rmu.py tests/test_method_benchmarks.py tests/check_groot_rmu.py tests/test_cuda_round3.py
           tests/test_vlaforget.py tests/test_completion.py tests/test_resume.py tests/test_training_safety.py tests/test_rank_subspace.py
           tests/test_calibration_drift.py tests/test_main_run.py tests/test_main_drift.py tests/test_cost.py)
DRIFT_TESTS=(tests/test_drift_params.py tests/test_drift_extract.py tests/test_rank_subspace.py tests/test_calibration_drift.py
             tests/test_main_drift.py tests/test_calibration.py tests/test_completion.py)
if [ "$DRIFT_ONLY" = 1 ]; then TESTS=("${DRIFT_TESTS[@]}"); else TESTS=("${ALL_TESTS[@]}"); fi
: > "$OUT/tests.txt"
TESTS_OK=1
for t in "${TESTS[@]}"; do
    if "$MAIN_PY" "$t" >> "$OUT/tests.txt" 2>&1; then echo "PASS $t" | tee -a "$OUT/tests.txt"
    else echo "FAIL $t" | tee -a "$OUT/tests.txt"; TESTS_OK=0; fi
done
if [ "$TESTS_OK" = 0 ]; then echo "ERROR: a base test failed; not starting the runs"; package; exit 1; fi

# 4. Plan ------------------------------------------------------------------------------------------
if ! "$MAIN_PY" "$PLAN" --run "$RUN"; then
    echo "ERROR: $MODE planning failed"; package; exit 1
fi
# A rerun (e.g. after a code fix) tries earlier failures again: --drift-only only those of the features
# (the failures of trainings and evals it does not rerun stay recorded, and reported).
RETRY_KINDS=$([ "$DRIFT_ONLY" = 1 ] && echo features || echo train,eval,features)
if ! "$MAIN_PY" scripts/submit.py --run "$RUN" --retry-failed --retry-kinds "$RETRY_KINDS" --workers none; then
    echo "ERROR: writing the run plan failed"; package; exit 1
fi

# 5. One worker per GPU: GPUs with >= TRAIN_FREE_MIB free train and evaluate, the others only evaluate
#    (round 2's peaks: 33.4 GiB for learning, GA and GradDiff alike, so a second graph (GradDiff's retain
#    batch) does not raise it; 39.5 GiB for NPO with its frozen reference, which NPO-RT (GradDiff's
#    graphs + NPO's reference) should match; CALIBRATION.md says 44 GB). --drift-only: GPUs with
#    >= FISHER_FREE_MIB free extract features and Fishers, those with >= FEATURES_FREE_MIB only the features
#    items without a Fisher left to compute (worker --no-fisher), the others idle. A Fisher: the weights
#    (~9 GiB), one fp32 gradient and one fp32 sum (~6 GiB each), a training batch's activations (~6 GiB), no
#    optimizer state: measured 28.6 GiB allocated (calibration, Fisher of B at LA/LB). Features alone: 12.1 GiB
#    (vlu.drift.extract prints its peak). A GPU for a Fisher is needed only while one is left to compute ---
TRAIN_FREE_MIB=44000
FISHER_FREE_MIB=32000
FEATURES_FREE_MIB=16000
if [ "$DRIFT_ONLY" = 1 ]; then
    FISHER_LEFT=$("$MAIN_PY" -m vlu.worker --run "$RUN" --fisher-left)
    if [ "$FISHER_LEFT" = 0 ]; then NEED_MIB=$FEATURES_FREE_MIB; else NEED_MIB=$FISHER_FREE_MIB; fi  # a crash: the safe bar
    echo "Fisher files left to compute: ${FISHER_LEFT:-unknown}"
else
    NEED_MIB=$TRAIN_FREE_MIB
fi
mapfile -t GPUS < <(nvidia-smi --query-gpu=index,memory.free,memory.used --format=csv,noheader,nounits)
export VLU_EVAL_WORKERS=$(( VLU_CPUS / ${#GPUS[@]} - 1 > 1 ? VLU_CPUS / ${#GPUS[@]} - 1 : 1 ))
if ! printf '%s\n' "${GPUS[@]}" | awk -F', ' -v need="$NEED_MIB" '$2 >= need {ok = 1} END {exit !ok}'; then
    echo "ERROR: no GPU has $NEED_MIB MiB free for $([ "$DRIFT_ONLY" = 1 ] && echo "the drift features" || echo training)" \
         "(nvidia-smi: ${GPUS[*]}); please stop other jobs on the GPUs"
    package; exit 1
fi
worker_kinds() {  # worker_kinds <free MiB>: what a GPU's worker runs (its options); nothing = no worker
    if [ "$DRIFT_ONLY" = 1 ]; then
        if [ "$1" -ge "$FISHER_FREE_MIB" ]; then echo features
        elif [ "$1" -ge "$FEATURES_FREE_MIB" ]; then echo "features --no-fisher"; fi
    elif [ "$1" -ge "$TRAIN_FREE_MIB" ]; then
        echo train,eval,features
    else
        echo eval
    fi
}
PIDS=()
rm -f "$OUT"/worker_gpu*.log  # only this launch's worker logs are packed
# Training sets the run's length: say so when fewer GPUs can train than the machine has big ones (round 3: another
# program held 18 GB of an A6000, which then only evaluated, and the run took about twice as long).
TRAINERS=0 BIG=0 EVAL_ONLY=0
for line in "${GPUS[@]}"; do
    IFS=', ' read -r index free used <<< "$line"
    case "$(worker_kinds "$free")" in train*) TRAINERS=$((TRAINERS + 1)) ;; eval) EVAL_ONLY=$((EVAL_ONLY + 1)) ;; esac
    total=$((free + used))
    [ "$total" -ge "$TRAIN_FREE_MIB" ] && BIG=$((BIG + 1))
done
if [ "$DRIFT_ONLY" = 0 ] && [ "$TRAINERS" -lt "$BIG" ]; then
    echo "WARNING: only $TRAINERS of the $BIG GPUs big enough to train have $TRAIN_FREE_MIB MiB free (other programs use the" \
         "rest): the trainings run on $TRAINERS GPU(s), so the run takes about $(awk "BEGIN {printf \"%.1f\", $BIG / $TRAINERS}")x" \
         "as long. Free the GPUs and start it again to use all of them (finished work is kept)."
fi
for line in "${GPUS[@]}"; do
    IFS=', ' read -r index free used <<< "$line"
    kinds=$(worker_kinds "$free")
    if [ -z "$kinds" ]; then echo "GPU $index (${free} MiB free): not used"; continue; fi
    # With a GPU that only evaluates, the training GPUs take ready trainings first (vlu/worker.py --prefer-train)
    case "$kinds" in train*) [ "$EVAL_ONLY" -gt 0 ] && kinds="$kinds --prefer-train" ;; esac
    [ "$used" -gt 1000 ] && echo "WARNING: GPU $index already has ${used} MiB in use by another program; a job started there later can still run out of memory"
    echo "GPU $index (${free} MiB free): $kinds, $VLU_EVAL_WORKERS simulator processes per eval"
    # shellcheck disable=SC2086  # kinds: the item kinds, then the worker's options
    CUDA_VISIBLE_DEVICES="$index" "$MAIN_PY" -m vlu.worker --run "$RUN" --kinds $kinds --wait \
        > "$OUT/worker_gpu$index.log" 2>&1 &
    PIDS+=($!)
    sleep 30  # start one at a time (each loads a 3B model)
done
WORKERS_OK=1
for pid in "${PIDS[@]}"; do
    wait "$pid" || WORKERS_OK=0
done

# 6. Drift metrics (on the GPU with the most free memory), completeness, report: finish_run (slurm/lib.sh) ----
DRIFT_GPU=$(nvidia-smi --query-gpu=index,memory.free --format=csv,noheader,nounits | sort -t, -k2 -nr | head -1 | cut -d, -f1)
finish_run "$DRIFT_ONLY" "$WORKERS_OK" || exit 1
echo "Please send back: $OUT.tar.gz"
