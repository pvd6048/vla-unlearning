"""CPU checks for worker and launcher completion/failure propagation."""
import argparse
import ast
import os
from pathlib import Path
import shutil
import signal
import socket
import subprocess
import sys
import tempfile
import time
from types import SimpleNamespace
import unittest
from unittest.mock import patch

# Load the orchestration functions without importing Linux-only fcntl on Windows.
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from vlu.tasks import TASKS  # noqa: E402  (pure Python, no GPU imports)
tree = ast.parse((ROOT / "vlu" / "worker.py").read_text())
names = {"item_key", "require_complete", "main", "fits", "_job_alive", "ENDED_STATES"}
worker = {"argparse": argparse, "os": os, "socket": socket, "subprocess": subprocess}
exec(compile(ast.Module(body=[n for n in tree.body if (isinstance(n, ast.FunctionDef) and n.name in names)
                              or (isinstance(n, ast.Assign) and n.targets[0].id in names)],
                        type_ignores=[]), str(ROOT / "vlu" / "worker.py"), "exec"), worker)


class CompletionTests(unittest.TestCase):
    def setUp(self):
        self.items = [{"kind": "train", "node": "LA"},
                      {"kind": "eval", "node": "LA", "weights": "final", "seed": 0}]
        worker.update(load_plan=lambda run: self.items, is_done=lambda run, item: item.get("done", False))

    def test_failed_waiting_and_claimed_items_are_not_complete(self):
        for state in ("failed", "waiting", "claimed"):
            self.items[0]["done"] = True
            self.items[1]["status"] = state
            with self.subTest(state=state), self.assertRaisesRegex(SystemExit, "incomplete"):
                worker["require_complete"]("test")

    def test_success_and_restricted_worker_scope(self):
        self.items[0]["done"] = True
        worker["require_complete"]("test", {"train"})
        with self.assertRaises(SystemExit):
            worker["require_complete"]("test")
        self.items[1]["done"] = True
        worker["require_complete"]("test")

    def test_empty_plan_is_not_a_completed_experiment(self):
        self.items.clear()
        with self.assertRaises(SystemExit):
            worker["require_complete"]("test")

    def test_optional_items_are_reported_not_required(self):
        # The calibration's drift features: a failed one does not make the run incomplete.
        self.items[0]["done"] = True
        self.items.append({"kind": "features", "node": "LA", "weights": "final", "fisher": [], "optional": True})
        with self.assertRaisesRegex(SystemExit, "incomplete: eval"):
            worker["require_complete"]("test")
        self.items[1]["done"] = True
        with patch("builtins.print") as printed:
            worker["require_complete"]("test")
        self.assertIn("1 optional item(s) not done: features:LA:final", printed.call_args[0][0])

    def test_ready_only_check_requires_every_item_whose_node_exists(self):
        # run_local.sh --drift-only: the features of the trained models must all be done (optional or not);
        # those of models not trained yet are not asked for.
        self.items[:] = [{"kind": "features", "node": n, "weights": "final", "fisher": [], "optional": True}
                         for n in ("LA", "LA/LB", "LA/LB/UB-ga")]
        trained = {"LA", "LA/LB"}
        with patch.dict(worker, is_ready=lambda run, item: item["node"] in trained):
            with self.assertRaisesRegex(SystemExit, "incomplete: features:LA/LB:final"):
                self.items[0]["done"] = True
                worker["require_complete"]("test", {"features"}, ready_only=True)
            self.items[1]["done"] = True
            worker["require_complete"]("test", {"features"}, ready_only=True)  # UB-ga is not trained: not needed
            worker["require_complete"]("test", {"features"})  # optional anyway without ready_only
            trained.clear()
            with self.assertRaisesRegex(SystemExit, "the plan is empty"):
                self.items.clear()
                worker["require_complete"]("test", {"features"}, ready_only=True)

    def test_worker_does_not_report_success_when_only_failures_remain(self):
        with patch.dict(worker, status=lambda run, item: "failed"), patch("sys.argv", ["worker", "--run", "test"]), \
                self.assertRaises(SystemExit):
            worker["main"]()

    def test_eval_process_keeps_one_render_context_and_retries_framebuffer_errors(self):
        # vlu/eval/libero_client.py: one env (one EGL render context) per simulator process; a task switch closes
        # the previous one; "Offscreen framebuffer is not complete" (main run, 4 Dec) is retried, other errors not.
        import importlib.util
        spec = importlib.util.spec_from_file_location("libero_client_under_test", ROOT / "vlu" / "eval" / "libero_client.py")
        client = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(client)
        opened, closed, failures = [], [], {"C": 2}

        class Env:
            def __init__(self, letter):
                self.letter, self._env = letter, SimpleNamespace(close=lambda: closed.append(letter))

        def make_env(letter):
            if failures.get(letter):
                failures[letter] -= 1
                raise RuntimeError("Offscreen framebuffer is not complete, error 0x8cdd")
            if letter == "X":
                raise ValueError("LIBERO instruction differs")
            opened.append(letter)
            return Env(letter), [letter]

        with patch.object(client, "make_env", make_env), patch.object(client.time, "sleep"), patch("builtins.print"):
            for letter in "AABBC":
                env, init = client.env_for(letter)
                self.assertEqual((env.letter, init), (letter, [letter]))
                self.assertLessEqual(len(opened) - len(closed), 1)  # never two contexts open in one process
            self.assertEqual((opened, closed), (["A", "B", "C"], ["A", "B"]))  # C needed two retries
            with self.assertRaisesRegex(ValueError, "instruction"):
                client.env_for("X")  # not a render error: no retry
            failures["D"] = client.RENDER_RETRIES
            with self.assertRaisesRegex(RuntimeError, "framebuffer"):
                client.env_for("D")  # still failing after every retry: the eval fails

    @unittest.skipIf(os.name == "nt", "vlu.worker imports fcntl (Linux)")
    def test_failed_eval_is_tried_again_before_it_counts_as_failed(self):
        # Evals fail when another program fills the GPU (main run of 7-11 Dec): the worker tries again after
        # EVAL_RETRY_PAUSES; a training is not retried (it resumes on the next launch instead).
        import vlu.worker as w
        for kind, outcomes, failed, runs in (("eval", [1, 1, 0], False, 3), ("eval", [1, 1, 1], True, 3),
                                             ("train", [1], True, 1)):
            with self.subTest(kind=kind, outcomes=outcomes), tempfile.TemporaryDirectory() as tmp:
                results, slept, item = list(outcomes), [], {"kind": kind, "node": "LA", "weights": "final", "seed": 0,
                                                            "tasks": ["A"], "save_at": []}
                done = {"yes": False}
                def run(cmd, **kwargs):
                    code = results.pop(0)
                    done["yes"] = code == 0
                    return SimpleNamespace(returncode=code)
                with patch.object(w, "RUNS_DIR", Path(tmp)), patch.object(w.subprocess, "run", run), \
                     patch.object(w, "is_done", lambda r, i: done["yes"]), patch.object(w, "command", lambda r, i: ["x"]), \
                     patch.object(w.time, "sleep", slept.append), patch("builtins.print"):
                    w.run_item("test", item)
                    self.assertEqual(w.failed_file("test", item).exists(), failed)
                self.assertEqual(len(outcomes) - len(results), runs)
                self.assertEqual(slept, list(w.EVAL_RETRY_PAUSES)[:runs - 1])

    def test_training_worker_takes_ready_trainings_before_evals(self):
        # Plan order puts a node's eval right after its training. With --prefer-train (run_local.sh, when another
        # GPU only evaluates) a GPU that may train takes the next ready training first, and evaluates only when no
        # training is ready; without it (no eval-only worker) plan order is kept, so evals are not all left to the
        # end. A worker that only evaluates is unaffected.
        plan = [{"kind": "train", "node": "LA"}, {"kind": "eval", "node": "LA", "weights": "final", "seed": 0},
                {"kind": "train", "node": "LA/LB"}, {"kind": "eval", "node": "LA/LB", "weights": "final", "seed": 0}]
        for kinds, expected in (("train,eval,features --prefer-train", ["train:LA/LB", "eval:LA", "eval:LA/LB"]),
                                ("train,eval,features", ["eval:LA", "train:LA/LB", "eval:LA/LB"]),
                                ("eval --prefer-train", ["eval:LA", "eval:LA/LB"])):
            done, order = {"train:LA"}, []
            key = lambda i: f"{i['kind']}:{i['node']}"  # noqa: E731
            def status(run, item):
                return "done" if key(item) in done else "ready"
            def run_item(run, item):
                order.append(key(item))
                done.add(key(item))
            with self.subTest(kinds=kinds), patch("sys.argv", ["worker", "--run", "test", "--kinds", *kinds.split()]), \
                    patch.dict(worker, load_plan=lambda run: plan, status=status, is_ready=lambda run, item: True,
                               take=lambda run, item: True, run_item=run_item, someone_working=lambda *a, **k: False,
                               is_done=lambda run, item: key(item) in done):
                worker["main"]()
            self.assertEqual(order, expected)

    def test_worker_leaves_work_to_busy_workers_without_failing(self):
        # Without --wait (Slurm), a worker with nothing ready exits; that is a failure only if nobody is
        # still working on the plan (the rest is then stuck), not while another worker is training. A
        # worker whose job cannot be checked (squeue failing, another machine) may be dead: not trusted.
        for others in ("running", "cannot be checked", "none"):
            def someone_working(run, verified=False, others=others):
                return others == "running" or (others == "cannot be checked" and not verified)
            with self.subTest(others=others), patch("sys.argv", ["worker", "--run", "test"]), \
                    patch.dict(worker, status=lambda run, item: "waiting", is_ready=lambda run, item: False,
                               someone_working=someone_working):
                if others == "running":
                    worker["main"]()
                else:
                    with self.assertRaisesRegex(SystemExit, "incomplete"):
                        worker["main"]()

    def test_job_liveness_unknown_when_it_cannot_be_checked(self):
        alive, host = worker["_job_alive"], socket.gethostname()
        self.assertIsNone(alive(f"local1@not-{host}"), "another machine's process")
        if os.name != "nt":  # os.kill(pid, 0) checks a process on POSIX only
            dead = subprocess.Popen([sys.executable, "-c", "pass"])
            dead.wait()
            self.assertIs(alive(f"local{os.getpid()}@{host}"), True)
            self.assertIs(alive(f"local{dead.pid}@{host}"), False)

        def squeue(code, out="", err=""):
            return SimpleNamespace(run=lambda *a, **k: SimpleNamespace(returncode=code, stdout=out, stderr=err))
        for result, expected in [((0, "RUNNING\n"), True), ((0, "PENDING\n"), True), ((0, "COMPLETING\n"), False), ((0, ""), False),
                                 ((1, "", "slurm_load_jobs error: Invalid job id specified"), False),
                                 ((1, "", "slurm_load_jobs error: Socket timed out on send/recv operation"), None)]:
            with self.subTest(squeue=result), patch.dict(worker, subprocess=squeue(*result)):
                self.assertIs(alive("12345"), expected)

        def no_squeue(*a, **k):
            raise FileNotFoundError("squeue")
        with patch.dict(worker, subprocess=SimpleNamespace(run=no_squeue)):
            self.assertIsNone(alive("12345"))

    def test_check_complete_never_starts_work(self):
        self.items[0]["done"] = self.items[1]["done"] = True
        with patch("sys.argv", ["worker", "--run", "test", "--check-complete"]):
            worker["main"]()

    def test_launcher_propagates_planning_worker_and_completion_failures(self):
        bash = os.environ.get("VLU_TEST_BASH") or shutil.which("bash")
        if not bash:
            self.skipTest("bash is not available")
        source = (ROOT / "scripts" / "run_local.sh").read_text()
        planning = source[source.index('if ! "$MAIN_PY" "$PLAN" --run "$RUN"'):source.index("# 5. One worker")]
        completion = source[source.index("WORKERS_OK=1"):]
        runs = (("calibration", "scripts/calibrate.py", "scripts/calibration_drift.py"),
                ("main", "scripts/main_run.py", "scripts/main_drift.py"))
        for (mode, plan, drift), drift_only in ((r, d) for r in runs for d in (0, 1)):
            for failure in ("none", "planning", "submission", "worker", "incomplete", "drift", "left_out"):
                # Execute the real launcher blocks with fake processes; no training or Slurm calls.
                prefix = f'''set -uo pipefail
source {ROOT}/slurm/lib.sh
MAIN_PY=main; RUN=test; VLU_CPUS=4; OUT=/nonexistent; VLU_RUNS_DIR=/nonexistent; MODE={mode}; PLAN={plan}; DRIFT={drift}; DRIFT_ONLY={drift_only}
''' + '''package() { :; }
nvidia-smi() { echo "0, 40000"; echo "1, 45000"; echo "2, 9000"; }
main() {
    [[ "$1" = scripts/submit.py ]] && echo "submit $*"
    [[ "$1" = "$DRIFT" ]] && echo "$1 on GPU $CUDA_VISIBLE_DEVICES with $OMP_NUM_THREADS threads"
    [[ "$1" = "$DRIFT" && "$FAILURE" = drift ]] && return 6
    [[ "$1" = "$DRIFT" && "$FAILURE" = left_out ]] && return 3
    [[ "$1" = "$PLAN" && "$FAILURE" = planning ]] && return 2
    [[ "$1" = scripts/submit.py && "$FAILURE" = submission ]] && return 3
    [[ "$1" = -m && "$FAILURE" = incomplete ]] && return 4
    return 0
}
PIDS=()
(exit 0) & PIDS+=($!)
(if [[ "$FAILURE" = worker ]]; then exit 5; fi) & PIDS+=($!)
'''
                result = subprocess.run([bash], input=prefix + planning + completion, text=True,
                                        capture_output=True, env={**os.environ, "FAILURE": failure})
                out = result.stdout
                with self.subTest(mode=mode, drift_only=drift_only, failure=failure):
                    # Drift metrics are extra data: their failure is reported, not fatal, except with --drift-only,
                    # whose only result they are. Drifts left out (exit 3: nodes not trained yet) never are.
                    # --drift-only needs the features of the trained models done, not the rest of the plan.
                    ok = ("none", "left_out") if drift_only else ("none", "drift", "left_out")
                    self.assertEqual(result.returncode, 0 if failure in ok else 1, out + result.stderr)
                    if failure == "planning":
                        self.assertIn(f"ERROR: {mode} planning failed", out)
                    else:  # --drift-only forgets only the failures of features items: the others stay reported
                        retry = "features" if drift_only else "train,eval,features"
                        self.assertIn(f"submit scripts/submit.py --run test --retry-failed --retry-kinds {retry} --workers none", out)
                    if failure in ("drift", "left_out") and not drift_only:
                        self.assertIn("WARNING: some drift metrics are missing", out)
                    if drift_only and failure == "drift":
                        self.assertIn("ERROR: the drift metrics failed", out)
                    if drift_only and failure == "incomplete":
                        self.assertIn("ERROR: the drift features of some trained models are missing", out)
                    if failure not in ("planning", "submission"):  # the drift step runs once the workers are done
                        self.assertIn(f"{drift} on GPU 1 with 4 threads", out)  # the GPU with the most free memory

    def test_launcher_checks_every_task_in_libero(self):
        # The real task_preflight and scripts/check_tasks.py, with a fake simulator interpreter whose make_env
        # knows only some tasks. The tasks a run evaluates must be usable (select_mode: the calibration A and B,
        # the main run all); a problem with another task is a warning.
        bash = os.environ.get("VLU_TEST_BASH") or shutil.which("bash")
        if not bash:
            self.skipTest("bash is not available")
        source = (ROOT / "scripts" / "run_local.sh").read_text()
        start = source.index("task_preflight() {")
        block = source[start:source.index("\n}\n", start) + 3].replace("source slurm/env.sh\n", "source slurm/env.sh; SIM_PY=$FAKE_SIM\n")
        self.assertIn("SIM_PY=$FAKE_SIM", block)
        tmp = Path(tempfile.mkdtemp())
        fake = tmp / "sim_py"
        fake.write_text(f"""#!/bin/sh
exec {sys.executable} -c '
import os, runpy, sys, types
module = types.ModuleType("vlu.eval.libero_client")
class Env:
    def __init__(self):
        self._env = self
    def close(self):
        print("closed", flush=True)
def make_env(letter):
    if letter in os.environ["BAD_TASKS"]:
        raise ValueError("LIBERO instruction differs for " + letter)
    return Env(), list(range(50))
module.make_env = make_env
sys.modules["vlu.eval.libero_client"] = module
sys.argv = sys.argv[1:]
runpy.run_path(sys.argv[0], run_name="__main__")
' "$@"
""")
        fake.chmod(0o755)
        for mode, bad, stops in (("main", "", False), ("main", "D", True), ("calibration", "D", False),
                                 ("calibration", "A", True), ("calibration", "", False)):
            out = tmp / f"{mode}{bad}"
            out.mkdir(exist_ok=True)
            result = subprocess.run([bash, "-c", f"set -uo pipefail; source slurm/lib.sh; select_mode {mode}; OUT={out}; VLU_RENDER=mesa\n"
                                     f"{block}task_preflight; echo \"status $?\""], cwd=ROOT, text=True, capture_output=True,
                                    env={**os.environ, "FAKE_SIM": str(fake), "BAD_TASKS": bad or "-"})
            log = (out / "environment.txt").read_text()
            with self.subTest(mode=mode, bad=bad):
                self.assertIn(f"status {int(stops)}", result.stdout, result.stdout + result.stderr + log)
                if stops:
                    self.assertIn("ERROR: a task this run evaluates is not usable in LIBERO", result.stdout)
                    self.assertIn(f"LIBERO instruction differs for {bad}", log)
                    self.assertIn(f"task {bad} NOT USABLE", log)
                elif bad:  # not evaluated by the calibration: warned, not stopped
                    self.assertIn(f"WARNING: task {bad} not usable", result.stdout)
                for letter in TASKS:  # every task is checked, also after a failure
                    self.assertIn(f"task {letter} OK:" if letter != bad else f"differs for {letter}", log)
                self.assertEqual(log.count("closed"), len(TASKS) - bool(bad))  # every env's render context is closed

    def test_launcher_skips_simulator_checks_for_drift_only(self):
        # Step 2 as written: --drift-only evaluates nothing, so neither rendering nor the tasks are checked.
        bash = os.environ.get("VLU_TEST_BASH") or shutil.which("bash")
        if not bash:
            self.skipTest("bash is not available")
        source = (ROOT / "scripts" / "run_local.sh").read_text()
        start = source.index('if [ "$DRIFT_ONLY" = 0 ]; then\n    if gpu_render_ok')
        block = source[start:source.index("\nfi\n", start) + 4]
        fakes = ('OUT=$(mktemp -d); package() { :; }; gpu_render_ok() { echo "render checked"; }; '
                 'render_test() { :; }; task_preflight() { echo "tasks checked"; }\n')
        for drift_only, checked in ((0, True), (1, False)):
            result = subprocess.run([bash, "-c", f"DRIFT_ONLY={drift_only}; {fakes}{block}"], text=True, capture_output=True)
            with self.subTest(drift_only=drift_only):
                self.assertEqual("render checked" in result.stdout and "tasks checked" in result.stdout, checked, result.stdout)

    def test_launcher_worker_kinds(self):
        # The real worker_kinds of step 5: what each GPU's worker may run, by its free memory.
        bash = os.environ.get("VLU_TEST_BASH") or shutil.which("bash")
        if not bash:
            self.skipTest("bash is not available")
        source = (ROOT / "scripts" / "run_local.sh").read_text()
        start = source.index("worker_kinds() {")
        function = source[start:source.index("\n}\n", start) + 3]
        # 43329 MiB: an A6000 with another program's 4.5 GB on it (the guide's machine, 2026-11-11): too little to
        # train, enough for a Fisher (28.6 GiB). 26299 and 24095 MiB: the guide's other GPUs (shared): features
        # without a Fisher (12.1 GiB peak). 12000: too little for features.
        for drift_only, expected in ((0, "train,eval,features|eval|eval|eval|eval"),
                                     (1, "features|features|features --no-fisher|features --no-fisher|")):
            result = subprocess.run([bash, "-c", f"TRAIN_FREE_MIB=44000; FISHER_FREE_MIB=32000; FEATURES_FREE_MIB=16000; "
                                     f"DRIFT_ONLY={drift_only}\n{function}"
                                     'echo "$(worker_kinds 45000)|$(worker_kinds 43329)|$(worker_kinds 26299)|$(worker_kinds 24095)|'
                                     '$(worker_kinds 12000)"'], text=True, capture_output=True)
            with self.subTest(drift_only=drift_only):
                self.assertEqual(result.stdout.strip(), expected, result.stderr)

    def test_launcher_needs_a_fisher_gpu_only_while_a_fisher_is_left(self):
        # The real block of step 5 that sets the memory at least one GPU must have, with a stand-in for
        # "python -m vlu.worker --fisher-left".
        bash = os.environ.get("VLU_TEST_BASH") or shutil.which("bash")
        if not bash:
            self.skipTest("bash is not available")
        source = (ROOT / "scripts" / "run_local.sh").read_text()
        start = source.index("TRAIN_FREE_MIB=44000\n")
        block = source[start:source.index("\nfi\n", start) + 4]
        for drift_only, left, expected in ((1, "0", "16000"), (1, "2", "32000"), (0, "0", "44000"), (1, "Traceback", "32000")):
            fake = f"echo {left}"  # MAIN_PY: prints what --fisher-left would; a crash keeps the safe bar
            result = subprocess.run([bash, "-c", f"MAIN_PY=fake; RUN=cal; DRIFT_ONLY={drift_only}\nfake() {{ {fake}; }}\n{block}"
                                     'echo "need $NEED_MIB"'], text=True, capture_output=True)
            with self.subTest(drift_only=drift_only, left=left):
                self.assertEqual(result.stdout.strip().splitlines()[-1], f"need {expected}", result.stdout + result.stderr)

    def test_cluster_job_matches_the_large_pool(self):
        # slurm/run.sbatch requests what scripts/submit.py's gpu_large workers request (the facility's template),
        # runs the same item kinds, and re-queues itself as they do (--signal=B:USR1@900).
        source = (ROOT / "slurm" / "run.sbatch").read_text()
        directives = {line.split(None, 1)[1] for line in source.splitlines() if line.startswith("#SBATCH ")}
        submit_tree = ast.parse((ROOT / "scripts" / "submit.py").read_text())
        pools = next(ast.literal_eval(n.value) for n in submit_tree.body
                     if isinstance(n, ast.Assign) and getattr(n.targets[0], "id", "") == "POOLS")
        self.assertLessEqual(set(pools["large"]["sbatch"]) | {"--signal=B:USR1@900"}, directives)
        self.assertIn(f'-m vlu.worker --run "$RUN" --kinds {pools["large"]["kinds"]}', source)
        bash = os.environ.get("VLU_TEST_BASH") or shutil.which("bash")
        if not bash:
            self.skipTest("bash is not available")
        block = source[source.index("MODE=calibration\n"):source.index('OUT="$VLU_STORE')]
        for args, expected in (("", "calibration cal scripts/calibrate.py scripts/calibration_report.py scripts/calibration_drift.py A,B"),
                               ("--main", "main goal_s0 scripts/main_run.py scripts/main_report.py scripts/main_drift.py -")):
            result = subprocess.run([bash, "-c", f"source {ROOT}/slurm/lib.sh; set -- {args}\n{block}"
                                     'echo "$MODE $RUN $PLAN $REPORT $DRIFT ${REQUIRED_TASKS:--}"'],
                                    text=True, capture_output=True, env={**os.environ, "RUN": "other"})  # an exported RUN is ignored
            with self.subTest(args=args):
                self.assertEqual(result.stdout.strip(), expected, result.stderr)
        result = subprocess.run([bash, "-c", f"source {ROOT}/slurm/lib.sh; set -- --pack\n{block}"], text=True, capture_output=True)
        self.assertEqual(result.returncode, 2, "unknown options are refused")
        self.assertEqual(subprocess.run([bash, "-n", str(ROOT / "slurm" / "run.sbatch")]).returncode, 0)

    def test_cluster_job_flow(self):
        # The real slurm/run.sbatch and slurm/lib.sh with fake programs (Python, check.sbatch, sbatch, scancel,
        # nvidia-smi) in a fake repo: what runs on a first launch and on a successor, failures, and the time-limit
        # signal while the worker runs and while the drift metrics run (handled at once, not after them).
        bash = os.environ.get("VLU_TEST_BASH") or shutil.which("bash")
        if not bash:
            self.skipTest("bash is not available")
        root = Path(tempfile.mkdtemp())
        (root / "slurm").mkdir()
        for name in ("run.sbatch", "lib.sh"):
            shutil.copy(ROOT / "slurm" / name, root / "slurm" / name)
        bin_dir = root / "bin"
        bin_dir.mkdir()
        fake_python = "\n".join([
            "#!/bin/bash",
            'echo "python $*" >> "$CALLS"',
            'case "$*" in',
            '    -) cat > /dev/null; [ "$FAILURE" != flash ] ;;',
            '    *"--kinds train,eval,features")',
            '        if [ "$FAILURE" = signal ]; then touch "$CALLS.busy"; sleep 2; fi',
            '        [ "$FAILURE" != worker ] ;;',
            '    *_drift.py*)',
            '        if [ "$FAILURE" = signal_drift ]; then touch "$CALLS.busy"; sleep 2; echo "drift ends" >> "$CALLS"; fi ;;',
            '    *--check-complete*) [ "$FAILURE" != incomplete ] ;;',
            "    *) exit 0 ;;",
            "esac", ""])
        fakes = {
            "slurm/env.sh": 'MAIN_PY="$VLU_PROJECT_DIR/bin/python"; VLU_STORE="$VLU_PROJECT_DIR/store"; VLU_RUNS_DIR="$VLU_STORE/runs"\n'
                            "VLU_CPUS=4; VLU_RENDER=mesa\n",
            "slurm/check.sbatch": 'echo "check.sbatch $*" >> "$CALLS"; [ "$FAILURE" != check ]\n',
            "bin/python": fake_python,
            "bin/sbatch": '#!/bin/bash\necho "sbatch $*" >> "$CALLS"; echo "4567;cluster"\n',
            "bin/scancel": '#!/bin/bash\necho "scancel $*" >> "$CALLS"\n',
            "bin/nvidia-smi": '#!/bin/bash\necho "GPU 0: fake (MIG 4g.96gb)"\n',
        }
        for name, text in fakes.items():
            (root / name).write_text(text)
            (root / name).chmod(0o755)
        for args, successor, failure in (("", "", "none"), ("--main", "", "none"), ("", "1", "none"), ("--main", "", "signal"),
                                         ("", "", "signal_drift"), ("", "", "flash"), ("", "", "check"), ("", "", "worker"),
                                         ("", "", "incomplete")):
            calls = root / "calls.txt"
            calls.write_text("")
            shutil.rmtree(root / "store", ignore_errors=True)
            env = {**os.environ, "PATH": f"{bin_dir}:{os.environ['PATH']}", "VLU_PROJECT_DIR": str(root), "CALLS": str(calls),
                   "FAILURE": failure, "SLURM_JOB_ID": "123", "VLU_SUCCESSOR": successor}
            busy = Path(f"{calls}.busy")
            busy.unlink(missing_ok=True)
            proc = subprocess.Popen([bash, str(root / "slurm" / "run.sbatch"), *args.split()], env=env, cwd=root,
                                    stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
            if failure.startswith("signal"):
                deadline = time.time() + 30
                while not busy.exists() and time.time() < deadline:  # the worker (or the drift step) has started
                    time.sleep(0.05)
                proc.send_signal(signal.SIGUSR1)  # Slurm's --signal=B:USR1@900, 15 minutes before the time limit
            out = proc.communicate(timeout=60)[0]
            log = calls.read_text()
            mode, run = ("main", "goal_s0") if args else ("calibration", "cal")
            with self.subTest(args=args, successor=successor, failure=failure):
                self.assertEqual(proc.returncode, 0 if failure in ("none", "signal", "signal_drift") else 1, out)
                # The checks run on the first launch only; a failed flash-attn check stops before the others. The
                # calibration needs only its tasks A and B usable.
                self.assertEqual("python -\n" in log, not successor, log)
                self.assertEqual("check.sbatch" in log, not successor and failure != "flash", log)
                if "check.sbatch" in log:
                    self.assertIn("check.sbatch --required A,B\n" if mode == "calibration" else "check.sbatch \n", log)
                self.assertTrue((root / "store" / f"{mode}_cluster.tar.gz").exists(), "packed, also after a failure")
                if failure in ("flash", "check"):
                    self.assertNotIn("vlu.worker", log, "no run after a failed check")
                    continue
                retry = "" if successor else " --retry-failed"
                first_submit = next(line for line in log.splitlines() if line.startswith("python scripts/submit.py"))
                self.assertEqual(first_submit, f"python scripts/submit.py --run {run}{retry} --workers none", log)
                order = [f"python -m vlu.worker --run {run} --kinds train,eval,features", f"_drift.py --run {run}",
                         f"python -m vlu.worker --run {run} --check-complete", f"_report.py --run {run} --out"]
                positions = [log.find(x) for x in order]
                self.assertTrue(all(p >= 0 for p in positions) and positions == sorted(positions), log)
                if failure.startswith("signal"):
                    queued = f"sbatch --parsable --dependency=afterany:123 --export=ALL,VLU_SUCCESSOR=1 {root}/slurm/run.sbatch{' ' + args if args else ''}\n"
                    self.assertIn(queued, log)
                    if failure == "signal_drift":  # queued while the drift step runs, not after it
                        self.assertLess(log.index(queued), log.index("drift ends"), log)
                    # the job finished before the time limit after all: the successor would only repeat the end
                    self.assertTrue(log.endswith("scancel 4567\n"), log)
                else:
                    self.assertFalse([line for line in log.splitlines() if line.startswith(("sbatch ", "scancel "))], log)

    def test_wait_for_returns_the_childs_exit_code_through_a_signal(self):
        # slurm/lib.sh's wait_for: the time-limit signal interrupts `wait` (status 138), and the child may exit
        # while the trap runs (here: the trap sleeps past the child's end). The child's own status must come back.
        bash = os.environ.get("VLU_TEST_BASH") or shutil.which("bash")
        if not bash:
            self.skipTest("bash is not available")
        for code in (0, 5):
            script = (f"source {ROOT}/slurm/lib.sh; trap 'sleep 0.6' USR1\n"
                      f"(sleep 0.3; exit {code}) & child=$!\n(sleep 0.1; kill -USR1 $$) &\n"
                      'wait_for "$child"; echo "status $?"\n'
                      "(sleep 0.2; exit 3) & child=$!\n"  # no signal
                      'wait_for "$child"; echo "status $?"')
            result = subprocess.run([bash, "-c", script], text=True, capture_output=True, timeout=30)
            with self.subTest(code=code):
                self.assertEqual(result.stdout.split(), ["status", str(code), "status", "3"], result.stderr)

    def test_launcher_options_select_the_run(self):
        bash = os.environ.get("VLU_TEST_BASH") or shutil.which("bash")
        if not bash:
            self.skipTest("bash is not available")
        source = (ROOT / "scripts" / "run_local.sh").read_text()
        block = source[source.index("MODE=calibration PACK=0"):source.index('mkdir -p "$OUT"')]
        show = 'echo "$MODE $PACK $RUN $PLAN $REPORT $DRIFT $(basename "$OUT")$([ "$DRIFT_ONLY" = 1 ] && echo " 1")"'
        host = socket.gethostname()
        cal = "cal scripts/calibrate.py scripts/calibration_report.py scripts/calibration_drift.py"
        main = "goal_s0 scripts/main_run.py scripts/main_report.py scripts/main_drift.py"
        cases = {(): f"calibration 0 {cal} calibration_{host}", ("--pack",): f"calibration 1 {cal} calibration_{host}",
                 ("--main",): f"main 0 {main} main_{host}", ("--main", "--pack"): f"main 1 {main} main_{host}",
                 # its own output directory: the run's tarball and worker logs stay as they are
                 ("--drift-only",): f"calibration 0 {cal} calibration_drift_{host} 1",
                 ("--main", "--drift-only"): f"main 0 {main} main_drift_{host} 1"}
        env = {k: v for k, v in os.environ.items() if k != "RUN"}
        for args, expected in cases.items():
            result = subprocess.run([bash, "-c", f"set -uo pipefail; VLU_STORE=/store; source {ROOT}/slurm/lib.sh\n" + block + show,
                                     "run_local", *args],
                                    text=True, capture_output=True, env=env)
            with self.subTest(args=args):
                self.assertEqual(result.returncode, 0, result.stderr)
                self.assertEqual(result.stdout.strip(), expected)
        result = subprocess.run([bash, "-c", f"source {ROOT}/slurm/lib.sh\n" + block, "run_local", "--mian"], text=True,
                                capture_output=True, env=env)
        self.assertEqual(result.returncode, 2)
        self.assertIn("unknown option --mian", result.stdout)

if __name__ == "__main__":
    unittest.main()
