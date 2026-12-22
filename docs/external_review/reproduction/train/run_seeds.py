"""Train D1 and D4 for several seeds and score each run zero-shot on the rebuilt Turkiye tiles. One job runs on one GPU.

    python run_seeds.py --xbd ./xbd --pkg ~/quake_work/pkg --out ./seed_study --seeds 47 48 49 50 --gpus 0 1
    python run_seeds.py ... --dry-run          # only print the commands

For every pair (arm, seed) it runs two steps:
  1. train_d1.py       trains the model (xBD only). Arm d4 counts xBD minor damage as intact (--minor-to intact).
  2. run_experiments.py zeroshot   scores the model on all tiles of the package.
Every step is resumable. A job whose summary file exists is skipped. The results are in OUT/exp/ and OUT/runs/.
At the end it calls summarize_seeds.py.
"""
from __future__ import annotations

import argparse
import os
import queue
import shlex
import signal
import subprocess
import sys
import threading
from pathlib import Path

HERE = Path(__file__).resolve().parent
STOP = threading.Event()          # set by Ctrl-C or SIGTERM. No new job starts, and running jobs are ended.
RUNNING: list = []                # the child processes that run now


def check_inputs(a):
    """Problems that would waste an hour of training. Returns a list of messages. An empty list means that the inputs look right."""
    from expdesign import repo_results
    problems = []
    res = repo_results()
    if not (res / "split" / "tiles.csv").exists():
        problems.append(f"{res / 'split' / 'tiles.csv'} not found. Set QD_REPO_RESULTS to the results folder of the project clone.")
    if not (Path(a.xbd) / "train").exists():
        problems.append(f"{Path(a.xbd) / 'train'} not found. Run xbd_prep.py first, or fix --xbd.")
    if not (Path(a.pkg) / "pre").exists():
        problems.append(f"{Path(a.pkg) / 'pre'} not found. Fix --pkg. It must have pre/, post/, target/ and tiles.csv.")
    return problems


def jobs_for(arms, seeds):
    """Seeds first, so that a stopped study still has paired runs of both arms."""
    return [(arm, seed) for seed in seeds for arm in arms]


def commands_for(job, a):
    arm, seed = job
    tag = f"{arm}_s{seed}"
    run = Path(a.out) / "runs" / tag
    exp = Path(a.out) / "exp"
    train = [sys.executable, str(HERE / "train_d1.py"), "--xbd", str(a.xbd), "--out", str(run), "--seed", str(seed),
             "--epochs", str(a.epochs), "--workers", str(a.workers)]
    if arm == "d4":
        train += ["--minor-to", "intact"]
    score = [sys.executable, str(HERE / "run_experiments.py"), "zeroshot", "--pkg", str(a.pkg), "--ckpt", str(run / "best.pt"),
             "--tag", tag, "--out", str(exp)]
    return tag, run, exp / f"zeroshot_{tag}_summary.csv", train, score


def run_job(job, gpu, a, log):
    tag, run, summary, train, score = commands_for(job, a)
    if summary.exists():
        log(f"[{tag}] skipped, finished before")
        return True
    env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(gpu))
    run.mkdir(parents=True, exist_ok=True); summary.parent.mkdir(parents=True, exist_ok=True)
    for name, cmd in (("train", train), ("score", score)):
        log(f"[{tag}] gpu {gpu}: {name}")
        with open(run / f"{name}.log", "a") as f:
            proc = subprocess.Popen(cmd, env=env, stdout=f, stderr=subprocess.STDOUT)
            RUNNING.append(proc)
            code = proc.wait()
            RUNNING.remove(proc)
        if STOP.is_set():
            log(f"[{tag}] stopped. Run the same command again to resume.")
            return False
        if code != 0:
            log(f"[{tag}] {name} failed with exit code {code}. See {run / (name + '.log')}")
            return False
    log(f"[{tag}] done")
    return True


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--xbd", required=True, help="xBD folder prepared by xbd_prep.py"); ap.add_argument("--pkg", required=True, help="tile package folder")
    ap.add_argument("--out", required=True); ap.add_argument("--seeds", type=int, nargs="+", required=True)
    ap.add_argument("--arms", nargs="+", default=["d1", "d4"], choices=["d1", "d4"]); ap.add_argument("--gpus", nargs="+", default=["0"])
    ap.add_argument("--epochs", type=int, default=20); ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args()
    jobs = jobs_for(a.arms, a.seeds)
    if not a.dry_run:
        problems = check_inputs(a)
        if problems:
            print("\n".join(problems)); sys.exit(2)
    if a.dry_run:
        for job in jobs:
            tag, _, summary, train, score = commands_for(job, a)
            print(f"# {tag}  (skipped if {summary} exists)\n{shlex.join(train)}\n{shlex.join(score)}")
        return
    q: queue.Queue = queue.Queue()
    for j in jobs:
        q.put(j)
    lock = threading.Lock()
    failed = []

    def log(msg):
        with lock:
            print(msg, flush=True)

    def worker(gpu):
        while not STOP.is_set():
            try:
                job = q.get_nowait()
            except queue.Empty:
                return
            if not run_job(job, gpu, a, log):
                failed.append(job)

    def stop(signum, frame):
        STOP.set()
        for p in list(RUNNING):
            p.terminate()

    signal.signal(signal.SIGINT, stop); signal.signal(signal.SIGTERM, stop)
    threads = [threading.Thread(target=worker, args=(g,)) for g in a.gpus]
    [t.start() for t in threads]
    while any(t.is_alive() for t in threads):          # the main thread waits in short steps, so that it can see a signal
        [t.join(timeout=1) for t in threads]
    if STOP.is_set():
        print("stopped by a signal. Run the same command again to resume."); sys.exit(130)
    if failed:
        print("failed jobs:", failed)
    subprocess.call([sys.executable, str(HERE / "summarize_seeds.py"), "--dir", str(Path(a.out) / "exp"), "--arms", *a.arms,
                     "--csv", str(Path(a.out) / "seed_summary.csv")])
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
