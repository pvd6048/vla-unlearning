# vla-unlearning

Forgetting vs. unlearning in VLAs: GR00T N1.6 on LIBERO-Goal. The research plan is [PLAN.md](PLAN.md).
This file explains how to run things. Everything runs on the Slurm cluster.
How each unlearning method compares with its paper and the authors' code, difference by difference:
[METHODS.md](METHODS.md).

## Layout

```
vlu/                 the experiment code (python package)
  config.py          paths + the frozen recipe (steps, lr, batch, eval protocol). Change defaults here.
  tasks.py           A–J -> LIBERO-Goal tasks, the probe set A–E, and the op streams (S1, S8, ...)
  nodes.py           op syntax, the run tree on disk, oracle construction
  model.py           load GR00T / build its processor (mirrors NVIDIA's fine-tune), save/load weights
  data.py            demos per task in RAM, batch composition, deterministic per-step batches
  ops.py             what each op trains on + its loss: L ops (ER) and unlearning methods
  vlaforget.py       VLA-Forget ported to GR00T (staged LoRA unlearning); lora.py: minimal LoRA
  train.py           the training loop (AdamW + cosine, bf16, resumable)
  run_op.py          CLI: train one node
  worker.py          runs a run's plan item by item inside one Slurm job (see "Jobs" below)
  eval/serve.py      CLI: serve a node's policy (GPU, main env)
  eval/libero_client.py  CLI: LIBERO rollouts against the server (CPU, simulator env)
  drift/             drift metrics (PLAN §4): params.py (weights), extract.py (GPU: probe features,
                     Fisher), compare.py (representation + policy drift); see drift/__init__.py
slurm/               env.sh (paths, environments), lib.sh (shell functions of the launchers), run.sbatch (a whole
                     calibration / main run), worker.sbatch, eval.sbatch, smoke.sbatch, check.sbatch, train_op.sbatch
tests/               base-level checks without GR00T (fake models with GR00T's layout); see tests/README.md
scripts/             setup_cluster.sh, prepare_data.py, submit.py (plan + workers), check_tasks.py (tasks A-E in LIBERO), results.py (tables),
                     metrics.py (stream metrics per method: NBT, collateral, relapse, oracle gap, ...)
```

## Concepts

- **Op**: `LB` = learn task B; `UB-ga` = unlearn task B with gradient ascent (`UB-purge`, `UB-graddiff`, ...).
- **Node**: the model after a sequence of ops, stored at `runs/<run>/<op>/<op>/...`. Shared prefixes are
  trained once and branches sit next to each other:
  ```
  runs/goal_s0/LA/LB/LC/                        prefix shared by all methods
  runs/goal_s0/LA/LB/LC/UB-ga/LD/LE/UE-ga/      the GA tail of S1
  runs/goal_s0/LA/LC/LD/                        retrain oracle of S1 (never saw B or E)
  ```
  A node is done when its `weights.safetensors` exists. Weights hold only the trainable
  parameters (fp32); the frozen rest is always the base checkpoint.
- **Run**: one seed of everything (`goal_s0`, `goal_s1`, ...). The seed is fixed in `runs/<run>/run.json`.
- **Replay / retain set** of a node = tasks learned and not unlearned since. L ops replay them with
  ER as in Liu et al.'s continual-GR00T: each batch is 16 frames of the new task plus 16 frames from a
  fixed buffer of 1000 random frames per retained task. U ops use the retained tasks (all their demos)
  as the retain set. Unlearned tasks are never replayed.
- **Frozen overrides**: an op may change weights that are frozen during learning (VLA-Forget edits the
  vision tower and the vision-language projector). The node's weights file then also stores those
  weights (listed in the file's metadata), every descendant node carries them forward, and loading
  still checks the trainable parameters strictly.
- **Normalization statistics** are pinned to the full LIBERO-Goal dataset for every op, so they
  never change between ops or branches.

Every job is safe to rerun: done nodes and finished evals are skipped, interrupted training resumes
from `resume.pt` (saved every 2500 steps), interrupted evals redo only unfinished tasks.

## NPO and NPO-RT

Both methods are implemented: `UB-npo` uses the forget objective only; `UB-npo_rt` adds the retained
tasks' ordinary flow-matching loss with weight 1. See [METHODS.md](METHODS.md#3-npo) for the likelihood
proxy and its limits. NPO-RT requires at least one task other than B still retained by the parent.
Neither method currently has a calibrated default learning rate in `vlu/config.py`, so specify one
for a calibration experiment, for example after training `LA/LB`:

```bash
python -m vlu.run_op --run goal_s0 --node 'LA/LB/UB-npo@unlearn_lr=1e-6'
python -m vlu.run_op --run goal_s0 --node 'LA/LB/UB-npo_rt@unlearn_lr=1e-6'
```

The rate here is illustrative, not a validated setting. `npo_beta` defaults to 0.1 and must be finite
and positive; it can be overridden in the node token, e.g. `@unlearn_lr=1e-6+npo_beta=1`.
Run `python tests/test_npo.py` for CPU formula, gradient, reference, RNG and resume regression checks.

## GU and Sharp MinMax

The primary methods are `npo_rt_gu` and `sharp_minmax`. Their update equations now follow the papers
and pinned author code; [PAPER_ALIGNMENT.md](PAPER_ALIGNMENT.md) records equations, source ambiguities,
necessary VLA adaptations and executed comparisons.

- `npo_rt_gu`: GU Algorithm 1 on NPO-RT, using the anchor gradient for recovery and projection on the
  last three DiT blocks/output layers. Author defaults gamma=1.5, alpha=1, basis rank 8 and cap .5.
  The flow-policy anchor is a reference-velocity proxy for KL.
- `sharp_minmax`: literal Algorithm 2, full-weight SAM perturbation and second-gradient-only masking,
  with two independent native optimizers. Default constant-rate SGD; `sharp_optimizer=adamw` selects the
  released code's optimizer override. Default `sharp_select=smallest` follows Algorithm 1/code;
  `largest` is the Appendix E.2 alternative. Saliency uses a full forget pass and exact ranks.
- `gu`: legacy GU-inspired strict proposal projection. It remains available for historical experiments
  but is excluded from calibration and should not be reported as the primary published-GU baseline.

After training `LA/LB`, fresh illustrative operations (rates require VLA calibration):

```bash
python -m vlu.run_op --run goal_s0 --node 'LA/LB/UB-npo_rt_gu@unlearn_lr=1e-5+gu_forget_weight=1.5'
python -m vlu.run_op --run goal_s0 --node 'LA/LB/UB-sharp_minmax@unlearn_lr=2e-3+sharp_optimizer=sgd+sharp_select=smallest'
```

GU checkpoints its basis; Sharp checkpoints its mask and independent optimizer states. Old algorithm
states/masks are rejected. All retain probes, snapshots, resume and cost logging. Sharp performs four
forward/gradient evaluations and two optimizer updates per request step; GU evaluates the retain
reference every step, with anchor differentiation every step and basis refresh every second step.
These corrected variants have no calibrated robot-policy rates or measured GPU-memory results yet.
The [historical audit](GU_SHARP_AUDIT.md) records earlier variants; its old toy memory estimates do
not establish hardware fit for this implementation.

## Task arithmetic and RMU

`task_arithmetic` fits the forget task and negates the resulting vector from the pre-unlearning
checkpoint. `rmu` steers valid action-token activations in one trainable DiT block toward a fixed
random target while preserving retain activations. Both use the shared training/resume and
evaluation/cost pipelines; explicit learning rates are required until calibration.

See [TASK_ARITHMETIC_RMU.md](TASK_ARITHMETIC_RMU.md) for the author mappings, adaptations, tests,
benchmark status and a full S1 benchmark command using `scripts/main_run.py --methods`.

## One-time setup (login node)

```bash
git clone https://github.com/pvd6048/vla-unlearning.git && cd vla-unlearning
echo 'export VLU_STORE=/path/to/big/disk/vla-unlearning' > slurm/env.local.sh   # ~30 GB + runs
bash scripts/setup_cluster.sh
```

Things already on the cluster can be reused by adding to `slurm/env.local.sh` (see `slurm/env.sh`):
`VLU_HF_HOME` for an HF cache that already holds GR00T-N1.6-3B (7 GB), and `VLU_GOAL_SOURCE` for an
existing copy of `IPEC-COMMUNITY/libero_goal_no_noops_1.0.0_lerobot` (only 0.4 GB, so downloading is
also fine; the copy is completed and patched, the source is not modified). Other LIBERO formats
(raw HDF5, openpi's `physical-intelligence/libero`) are not usable.

The script pins Isaac-GR00T, builds two Python environments, downloads the model and data, and writes
`$VLU_STORE/data/goal_report.json` (demos per task, dims, action stats) plus PNGs of task A's first
frames. Check the report before going further.

### The two environments

GR00T and LIBERO need incompatible packages, so (as in NVIDIA's own LIBERO evaluation) training and
the policy server run in one environment and the simulator in another; they talk over ZMQ on localhost.

| | main env (`$MAIN_PY`) | simulator env (`$SIM_PY`) |
|---|---|---|
| used by | `vlu.run_op`, `vlu.eval.serve`, `scripts/prepare_data.py` | `vlu/eval/libero_client.py` only |
| source | GR00T's `uv.lock` at the pinned commit (exact) | NVIDIA's `setup_libero.sh` steps, resolved as of the commit date |
| Python | 3.10 | 3.10 |
| key packages | torch 2.7.1+cu128, flash-attn 2.7.4.post1, transformers 4.51.3, numpy 1.26.4, av 16.1.0, pyzmq 27.0.1 | LIBERO, robosuite 1.4.0, MuJoCo, torch 2.5.1 (CPU use only), numpy 1.26.4, msgpack 1.1.0 |
| GPU | yes | no (software rendering, Mesa EGL) |

Both get GR00T installed as an editable package; our code is found via `PYTHONPATH` (set in
`slurm/env.sh`). Exact installed versions are written to `$VLU_STORE/envs/`. Left out of the main env
on purpose: deepspeed and TensorRT (unused), and NVIDIA's `sudo apt` step. Videos are decoded with
PyAV, whose wheel bundles FFmpeg and the AV1 decoder the dataset needs, so no system FFmpeg is required.
Do not `pip install` into either env by hand; change `scripts/setup_cluster.sh` instead.

Known risks (the smoke test shows which ones bite):
- flash-attn on Blackwell: the pinned wheel contains sm_120 kernels, but this has not been run on the cluster.
- MuJoCo rendering through Mesa EGL on the MIG nodes (worked for an earlier project on gpu01).
- The simulator env builds a few packages from source (e.g. `evdev` via robosuite → pynput), which
  needs a C compiler and kernel headers on the login node.

Slurm resources for training and eval jobs are in `RESOURCES` at the top of `scripts/submit.py`.

## Calibration on another machine (no Slurm)

`CALIBRATION.md` is the one-page instruction for someone running our hyperparameter calibration on
their own GPU machine: `scripts/setup_cluster.sh`, then `scripts/run_local.sh`, which runs the base
tests, the calibration plan (`scripts/calibrate.py`: LA with 2k/5k/10k snapshots, LA/LB, 45 unlearning
variants of B, and drift features of every model; a variant trained before the cost meter is archived to
`$VLU_RUNS_DIR/_archive/` and trained again, so every variant is measured; `--prune-weights` frees the
weights of nodes no longer planned) with one local worker per GPU, computes drift
metrics between the models (`scripts/calibration_drift.py`: weights, Fisher-weighted, representations,
policy, distance to the retrain oracle LA), and packs `summary.md` plus all logs and drift CSVs into one
`.tar.gz` (`scripts/calibration_report.py`). Hyperparameter variants are ordinary nodes with recipe overrides in
their op token, e.g. `LA/LB/UB-ga@unlearn_lr=3e-5` (`vlu/nodes.py`, `vlu.ops.recipe_for`).

`scripts/run_local.sh --drift-only` computes the drift metrics of the models trained so far without training or
evaluating anything (features-only workers, then the drift step; no simulator checks; its own tarball
`<calibration|main>_drift_<host>.tar.gz`; an error if a trained model's features or a drift tool fail). E.g. for
round 2's models, which predate the drift code.

`scripts/run_local.sh --main` runs the main run on the same machine: run `goal_s0`, planned by
`scripts/main_run.py` (the Week 1 command below for the methods whose hyperparameters are set, plus
PLAN §5.1's control branch `LA/LB/LC/LD(/LE)` and drift features), with PLAN §5's drifts computed by
`scripts/main_drift.py` (unlearning U vs. incidental forgetting F_B vs. tauB, distances to the retrain
oracle) and everything reported by `scripts/main_report.py` into `main_<host>.tar.gz` (success rates,
stream metrics, each op's cost from its `cost.json`: GPU time, step latency, peak memory and energy,
measured by `vlu/cost.py`). Adding a method to
`main_run.METHODS` and rerunning adds its tail.

## Calibration or main run on the cluster (one gpu_large job)

`slurm/run.sbatch` is `scripts/run_local.sh` for the cluster: one job on a 4g.96gb slice that runs the whole
calibration (run `cal`) or, with `--main`, the main run (`goal_s0`). On the login node, in the repo root:

```bash
git pull
bash scripts/setup_cluster.sh        # rerun once now: it adds Zeus (energy, vlu/cost.py); finished steps are skipped
sbatch slurm/run.sbatch              # the calibration;  sbatch slurm/run.sbatch --main  for the main run
```

Its first launch tests that flash-attn's kernels run on the GPU, runs the base tests and the LIBERO task
check (`slurm/check.sbatch`; the calibration needs only A and B usable, a problem with C-E is a warning),
writes the plan and retries earlier failures; then one worker runs the plan (train, eval, features;
rendering with Mesa, as MIG slices have no graphics API). When the plan is done: drift metrics, the
completeness check, and the report packed into `$VLU_STORE/<calibration|main>_cluster.tar.gz` (copy it
off with scp; no weights; also packed after a failure). 15 minutes before the 48 h limit, whatever step
it is in, it queues its own successor (`squeue -u $USER` shows it pending), which resumes the interrupted
training from its checkpoint, skips what is done, and computes the drift metrics and the report again; if
the job finishes before the limit after all, it cancels that successor. Progress meanwhile: `tail -f vlu-run-<job>.out`, or
`source slurm/env.sh && $MAIN_PY scripts/submit.py --run cal --workers none`. A report of what exists
now, without a GPU: `$MAIN_PY scripts/calibration_report.py --run cal --out <dir>`. Do not also start a
`submit.py --workers large` worker on the same run: one GPU's worth is the cluster cap.

## Day 1: smoke test

```bash
export VLU_PROJECT_DIR=$PWD
sbatch --partition=gpu_large --qos=gpu_large --gres=gpu:4g.96gb:1 --cpus-per-gpu=24 --mem-per-gpu=96G \
    --time=2:00:00 --output=smoke-%j.out slurm/smoke.sbatch
```

200 training steps of L_A in the throw-away run `smoke`, then 5 rollouts with 2 videos. Before a long
run, also the base tests and a check that every task A–E exists in LIBERO (on a small slice, ~10 min):
`sbatch --partition=gpu_small --qos=gpu_small --gres=gpu:1g.24gb:1 --cpus-per-gpu=6 --mem-per-gpu=24G
--time=1:00:00 --output=check-%j.out slurm/check.sbatch` (exit code 0 = all passed; with `--required A,B` at the
end it checks every task but needs only A and B usable). From the
output take: `steps_per_s` and `peak_mem_gb` (train_log.jsonl), seconds per rollout (eval json),
and look at the videos in `runs/smoke/LA/eval/final_seed0/videos/`.

## Jobs: the plan and the workers

Cluster limits per user: gpu_large 1 running / 2 submitted jobs (48 h max), gpu_medium 1 / 4,
gpu_small 4 / 20 (24 h max), and at most one GPU's worth of slices at a time (4 small, or 1
medium, or 1 large). So work runs one item at a time, and one Slurm job per item is not possible.

`scripts/submit.py` therefore only (1) adds items to the run's plan, `runs/<run>/plan.json`, and
(2) starts a worker job if none is queued or running. The worker (`vlu/worker.py`, on gpu_large by
default) runs the plan in order: a node's training as soon as its parent is trained, then the node's
evals (on the same slice, 23 simulator processes). 15 minutes before its time limit it queues its own
successor, which carries on; a training cut off by the time limit resumes from its last checkpoint.
Rerunning `submit.py` is always safe, and `python scripts/submit.py --run <run>` alone prints progress.

Files a run directory gets besides the node tree: `plan.json`, `_logs/<item>.<job>.log` (output of
each training/eval), `_slurm/worker-*.out` (the workers' own logs), `_failed/<item>.json` (failed items
are skipped, and so are the items depending on them, until `--retry-failed`) and `_claims/` (items
being worked on; a claim of a dead job is taken over automatically).

`--workers small:4` adds eval-only workers on gpu_small (e.g. to catch up on evals while no large job
is running); `--workers none` only updates the plan.

## Day 2: pipeline sanity check on task A

```bash
python scripts/submit.py --run goal_s0 --seed 0 --zero-shot A --nodes LA --save-at 2000,5000 \
    --eval-weights step_002000,step_005000,final --eval-seeds 0,1 --videos 5
python scripts/submit.py --run goal_s0                      # progress
python scripts/results.py --run goal_s0 --weights final --seed 0
```

Pass bar (PLAN.md): ≥ 80% SR on A after 10k steps. The `--eval-seeds 0,1` pair gives the eval noise.
`train_log.jsonl` also has a fixed-noise flow-matching "probe" loss every 500 steps for the probe set A–E and
every task the node has seen.

## The main run: stream S8 (S1 extended to all ten tasks)

`scripts/run_local.sh --main` (CALIBRATION.md) plans it with `scripts/main_run.py`; by hand, on the cluster:

```bash
python scripts/submit.py --run goal_s0 --stream S8 --methods purge,ssd,ssd@ssd_adaptive=1,salun,npo_rt,vlaforget --dry-run   # look first
python scripts/submit.py --run goal_s0 --stream S8 --methods purge,ssd,ssd@ssd_adaptive=1,salun,npo_rt,vlaforget
python scripts/results.py --run goal_s0
python scripts/metrics.py --stream S8 --methods purge,ssd,ssd@ssd_adaptive=1,salun,npo_rt,vlaforget --runs goal_s0
python scripts/metrics.py --stream S1 --methods purge,ssd,ssd@ssd_adaptive=1,salun,npo_rt,vlaforget --runs goal_s0   # S8's first seven ops
```

S8 is `LA LB LC UB LD LE UE LF LG LH UA LI LJ`: S1 (`LA LB LC UB LD LE UE`, week 1), five more tasks, and a
third request that unlearns the oldest task A after eight learned ones, with two learning ops after it.
This plans the shared prefix once, every method's tail, the oracles (`LA/LC`, `LA/LC/LD`, and
`LC/LD/LF/LG/LH`, trained from the base model because A is unlearned), and an eval after every op on every
task seen so far. The methods are those with calibrated settings (purge, SSD, SalUn, NPO-RT), ASSD (SSD's fixed
alpha did not transfer across the main run's requests), and VLA-Forget at its best calibrated trade-off. Tasks F–J are ordered by similarity to the unlearned B and E (vlu/tasks.py): wine bottle
on the rack, turn on the stove, push the plate to the stove, cream cheese in the bowl, bowl on the plate. A method without a calibrated learning rate (see "Open
decisions") is refused when planning. `results.py` prints the raw success rates.
`metrics.py` turns them into the PLAN's metrics per method, averaged over runs (`--runs goal_s0,goal_s1`).
NaN means an eval it needs is missing, or the metric is undefined for the stream (e.g. relapse when
no op follows an unlearning). `results.py --ci` adds 95% Wilson intervals to the raw success rates.

## Drift metrics

PLAN §5's branches are nodes of the tree (target task B, θ₀ = `LA/LB/LC`):

| branch | node | drift |
|---|---|---|
| C, control (B still replayed) | `LA/LB/LC/LD/LE` | |
| F, forgetting (B dropped from replay) | `LA/LB/LC/UB-purge/LD/LE` | Δ_F\|B = `LA/LB/LC/LD/LE..LA/LB/LC/UB-purge/LD/LE` |
| U, unlearning | `LA/LB/LC/UB-ga` | Δ_U = `LA/LB/LC..LA/LB/LC/UB-ga` |
| UF | `LA/LB/LC/UB-ga/LD/LE` | |
| task vector τ_B | | `LA..LA/LB` |

1. Train what is missing and extract probe features (and a Fisher where needed) inside the workers:
   ```bash
   python scripts/submit.py --run goal_s0 --nodes LA/LB/LC/LD/LE --stream S1 --methods purge,ga --features --fisher LA/LB/LC:B
   ```
2. Compare (main env; `params.py` streams the weight files tensor by tensor, `compare.py` reads small files):
   ```bash
   source slurm/env.sh
   $MAIN_PY -m vlu.drift.params --run goal_s0 --random --subspace-k 8 --fisher "FB=LA/LB/LC:B" \
       --drift "U=LA/LB/LC..LA/LB/LC/UB-ga" --drift "FB=LA/LB/LC/LD/LE..LA/LB/LC/UB-purge/LD/LE" \
       --drift "tauB=LA..LA/LB" --drift "U_s1=goal_s1:LA/LB/LC..goal_s1:LA/LB/LC/UB-ga" \
       --out $VLU_RUNS_DIR/goal_s0/_analysis/params_B.csv
   $MAIN_PY -m vlu.drift.compare --run goal_s0 \
       --drift "U=LA/LB/LC..LA/LB/LC/UB-ga" --drift "FB=LA/LB/LC/LD/LE..LA/LB/LC/UB-purge/LD/LE" \
       --out $VLU_RUNS_DIR/goal_s0/_analysis/rep_B.csv
   ```
   Outputs are tidy CSVs (one value per row: level/group or feature/task, metric, drift pair).
   Pairwise metrics cover every pair of drifts; `--pairs-with NAME` (repeatable) keeps only the pairs
   with the named drifts, for many drifts.
   A cosine only means something next to its controls: `random` (unrelated direction) and the
   seed twin (`U` vs `U_s1`: the best agreement two runs of the same op reach).

## Adding an unlearning method

Write `_plan_<name>(node, recipe) -> OpPlan` in `vlu/ops.py` (batch parts + loss) and add it to
`UNLEARN_METHODS`, and its recipe fields to `_KEYS_USED` in `vlu/nodes.py`; a method trained with
`unlearn_lr` gets its rate in `unlearn_lrs` (`vlu/config.py`) once calibrated. The op token is then `U<task>-<name>`. A method that needs a one-off computation on
the parent model (a reference copy, importances, a weight mask) gives its plan a `prepare(ctx)`;
`OpPlan.grad_mask` restricts which weights may change. See NPO, SSD and SalUn there.

How the methods map onto GR00T's flow-matching loss (PROVISIONAL values in `vlu/config.py`):
- **NPO**: log-likelihood of a chunk := −(sum of squared flow-matching errors); θ and the frozen
  reference see the same noise and timesteps; β = 0.1. **NPO-RT** (`npo_rt`, the NPO authors' default
  configuration) adds GradDiff's retain term: NPO(forget) + 1.0 · L_FM(retain).
- **SSD**: diagonal Fisher of L_FM gradients on the forget task vs. on the retained tasks (the paper uses all data, which at its forget shares of 1–5% is about the same; see METHODS.md §4); α = 5 (the official ViT setting), λ = 1; `ssd_adaptive=1` gives ASSD's tuning-free α; no training steps.
- **VLA-Forget**: three stages of LoRA unlearning (vision tower → vision-language projector → LLM/DiT
  layers), each on the top-scored layers, with retain, forget, mismatch and feature losses combined by
  PCGrad; KL terms become velocity differences between the model and its pre-op copy. The mapping
  and every choice the paper leaves open are in the docstring of `vlu/vlaforget.py`.
- **SalUn**: saliency = |∇L_FM| on the forget task, top 50% of trainable weights updated; "random
  label" = the action chunk of a random retained-task frame; loss = relabeled forget + retain.

## Open decisions (provisional values in the code)

- A–E task mapping (`vlu/tasks.py`): currently LIBERO-Goal tasks 0–4.
- Unlearning budget and lr (`vlu/config.py`): 1000 steps for every method. Learning rate per method
  (`unlearn_lrs`): SalUn 3e-5 (calibration rounds 2-3), NPO-RT 1e-5 (round 3); GU on NPO-RT, Sharp MinMax,
  task arithmetic and RMU after round 4, and until then an op of theirs is refused unless it sets one
  (`@unlearn_lr=...`). GA and GradDiff are dropped (no rate forgot B and kept A; PLAN.md); their code stays.
  VLA-Forget's `vlaforget.lr` is 5e-5, its best calibrated trade-off (A 0.64, B 0.00; no rate kept A and
  forgot B on LIBERO-Goal, METHODS.md). SSD keeps its defaults (round 2); the main run also runs ASSD.
- NPO's β (depends on the scale of L_FM, see the probe losses); SSD's α, λ.
- U ops draw retain data from all demos of the retained tasks, not from the 1000-frame replay buffer.
