"""Write the plan of the main run: stream S8 (vlu/tasks.py; S1 of PLAN.md week 1 extended to all ten LIBERO-Goal
tasks) with the branches of PLAN.md section 5, on a machine without Slurm. Normally called by
scripts/run_local.sh --main (see CALIBRATION.md).

    python scripts/main_run.py [--run goal_s0]
    python scripts/main_run.py --run goal_s0 --methods 'rmu@unlearn_lr=5e-5+rmu_layer=7'

--methods replaces METHODS for this call (purge is always added). The plan only grows (submit.merge): the
methods already planned stay. Add methods to goal_s0, not to a new run name: every run trains its own nodes
(runs/<run>/), so a new run would retrain the whole stream (LA..LJ, 10k steps each, and the oracles).

Run `goal_s0` (seed 0), LIBERO-Goal tasks A-J (vlu/tasks.py), every op with the recipe of vlu/config.py
(10k steps per learned task with ER, 1000 steps per unlearning op). Stream S8:
    LA LB LC UB LD LE UE LF LG LH UA LI LJ
S1 (LA LB LC UB LD LE UE) is its first seven ops, so S1's nodes, metrics and drift analysis are part of it.
    LA/LB/LC              the shared prefix; then, per method m of METHODS, the tail
                          UB-m/LD/LE/UE-m/LF/LG/LH/UA-m/LI/LJ
    LA/LC, LA/LC/LD       the retrain oracles of UB and UE (never saw B; never saw B or E)
    LC/LD/LF/LG/LH        the retrain oracle of UA (never saw A, B or E: trained from the base model)
    LA/LB/LC/LD(/LE)      branch C of PLAN.md section 5.1 (B still replayed): next to purge's tail (branch
                          F, B dropped from replay), B's success rate and the incidental-forgetting drift of B
    evals                 every node on every task it has seen (an oracle: on the tasks of the nodes it
                          stands in for), eval seed 0, VIDEOS videos per task
    drift features        of the nodes scripts/main_drift.py measures drifts between (around theta0 = LA/LB/LC,
                          as for S1), and the Fisher of A and of B at LA/LB/LC (vlu.drift.extract); optional
scripts/metrics.py turns the evals into PLAN.md's metrics (--stream S8, and --stream S1 for its first part).

METHODS holds only the methods whose hyperparameters are set (the planner refuses an unlearning op whose
method has no learning rate in vlu/config.py). The others are added after calibration round 4; rerunning
run_local.sh --main then adds their tails and keeps everything already done.
Cost, from the main run of 4 Dec on the guide's A6000s (S1, the first seven ops, with four methods: 130 min for
the first learned task, 193 min per learning op with replay, 15-27 min per unlearning op, VLA-Forget ~40; ~5 min
per task evaluated; it took ~51 h, about twice the ideal 25 h: the first three ops are one chain, and the
training GPUs also evaluated, which --prefer-train now avoids). From scratch, the S8 plan with the six methods
below (154 items): 54 learning ops and 15 trained unlearning ops, ~176 GPU-hours of training, ~88 h on two
training GPUs, realistically 4.5-5.5 days (the longest chain of dependent ops is ~32 h, so the work, not the
chain, sets the length), and 405 task evaluations (~34 GPU-hours, mostly on the eval-only GPU). Continuing the
run of 4 Dec instead (its 57 items kept): 39 learning and 9 unlearning ops, ~128 GPU-hours, 3-4 days. Each
further method adds its tail: 7 learning and 3 unlearning ops, ~23 GPU-hours. Disk: ~6.5 GB per trained node
(purge's are hard links to its parent's): ~450 GB from scratch, ~45 GB per further method.
"""

import argparse
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from submit import build_items, make_parser, merge, refuse_stale, warn_recipe_changes  # noqa: E402
from vlu.nodes import run_seed  # noqa: E402
from vlu.worker import load_plan, plan_path, write_plan  # noqa: E402

SEED = 0
STREAM = "S8"  # vlu/tasks.py: S1 extended to all ten LIBERO-Goal tasks
# Calibration rounds 2-3 set these (vlu/config.py: SSD's alpha and reference, SalUn's and NPO-RT's rates,
# VLA-Forget's rate). VLA-Forget had no setting that kept A and forgot B; it is in at its best trade-off (5e-5:
# A 0.64, B 0.00) as the published VLA method. npo_rt_gu, sharp_minmax, task_arithmetic and rmu join after
# calibration round 4 sets their settings; npo (no trade-off either, and NPO-RT is its retain-term version),
# ga and graddiff are left out.
# SSD at a fixed alpha (5) did not transfer across requests in the main run of 4 Dec (S1): at U_B (retain A, C)
# it dampened 19% of the trainable weights and every task fell to 0.00; at U_E (retain A, C, D) 0.2% and E stayed
# at 1.00. ASSD (the authors' tuning-free version) sets alpha per request from the forget share, so it dampens a
# similar ~3-4% at every request; it runs next to SSD (whose results are kept as they are).
METHODS = ["purge", "ssd", "ssd@ssd_adaptive=1", "salun", "npo_rt", "vlaforget"]
CONTROL = ["LA/LB/LC/LD", "LA/LB/LC/LD/LE"]  # PLAN.md section 5.1, branch C (both evaluated, as the tails)
FISHER = "LA/LB/LC:A,B"  # at theta0 of every U_B: the curvature of B and of a retained task (main_drift.py)
VIDEOS = 2  # per task per eval, to see how the models fail (PLAN.md section 5.3, question 4)


def with_controls(methods: list[str]) -> list[str]:
    """The drift comparison always needs the vanilla purge branch, even for a custom method list."""
    return list(dict.fromkeys(["purge", *methods]))


def items(run: str, methods: list[str] | None = None) -> list[dict]:
    """The plan items, in run order (scripts/submit.py's, from its own options), with probe features only of
    the nodes the drift metrics use (each extraction loads the model on a training GPU)."""
    from main_drift import endpoints  # here: main_drift imports this module

    methods = with_controls(METHODS if methods is None else methods)
    args = make_parser().parse_args(["--run", run, "--stream", STREAM, "--methods", ",".join(methods), "--nodes", ",".join(CONTROL),
                                     "--videos", str(VIDEOS), "--features", "--fisher", FISHER])
    used = set(endpoints(methods))
    out = [i for i in build_items(args) if i["kind"] != "features" or i["node"] in used]
    for item in out:
        if item["kind"] == "features":  # drift metrics are extra data: a failure is reported, not fatal
            item["optional"] = True
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--run", default="goal_s0")
    parser.add_argument("--seed", type=int, default=SEED)
    parser.add_argument("--methods", help="comma-separated methods, optionally with @recipe overrides; defaults to calibrated methods")
    args = parser.parse_args()
    methods = METHODS if args.methods is None else [m for m in args.methods.split(",") if m]
    if not methods:
        parser.error("--methods must not be empty")
    methods = with_controls(methods)
    run_seed(args.run, args.seed)  # creates the run, or checks its seed
    try:
        plan = merge(load_plan(args.run), items(args.run, methods))
    except ValueError as error:
        sys.exit(f"cannot plan: {error}")
    refuse_stale(args.run, plan)  # before writing: a stale run is left exactly as it was
    write_plan(args.run, plan)
    warn_recipe_changes(args.run, plan)
    print(f"main run plan {plan_path(args.run)}: stream {STREAM}, {len(plan)} items; methods {', '.join(methods)}")


if __name__ == "__main__":
    main()
