"""All runs of the paper.  usage: python run_all.py [--jobs N] [--list]
Restartable: finished runs are skipped.  First the learning rates are chosen, then everything else is run."""
import argparse
import json
import os
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

HERE = Path(__file__).resolve().parent
RESULTS = HERE.parent / "results_v2"
CONFIGS = ("plane_line", "three_lines", "two_planes")              # Experiments 1, 2, 3
KAPPAS = (1, 2, 3, 5, 10, 20)
METHODS = ("vanilla", "grassmannian", "group_lasso", "sae", "sasa")
LRS = {m: (0.003, 0.01, 0.03) for m in METHODS}
LRS["sasa"] = (0.001, 0.003, 0.01)
SEEDS = {"exp123": range(6), "exp4": range(3), "exp5": range(3), "truth": range(3), "blocks": range(5)}


def path(job):
    if job["exp"] == "zoo":
        return RESULTS / "zoo" / f"{'hard' if job['hard'] else 'easy'}_{job['method']}_s{job['seed']}_lr{job['lr']:g}.json"
    extra = (f"_blocks{job['blocks']}" if "blocks" in job else "") + (f"_init-{job['init']}" if "init" in job else "")
    return RESULTS / "synth" / f"{job['config']}_k{job['kappa']}_{job['method']}_s{job['seed']}_lr{job['lr']:g}{extra}.json"


def synth(config, kappa, method, seed, lr, **extra):
    return dict(exp="synth", config=config, kappa=kappa, method=method, seed=seed, lr=lr, **extra)


def zoo(hard, method, seed, lr):
    return dict(exp="zoo", hard=hard, method=method, seed=seed, lr=lr)


def tuning():
    """(data, method) -> one run for each of the three learning rates."""
    jobs = {("synth", m): [synth("plane_line", 1, m, 0, lr) for lr in LRS[m]] for m in METHODS}
    jobs.update({("zoo", m): [zoo(0, m, 0, lr) for lr in LRS[m]] for m in METHODS})
    return jobs


def learning_rates():
    """Smallest reconstruction error on held-out data (no ground truth)."""
    return {k: min((json.loads(path(j).read_text())["val"], j["lr"]) for j in jobs)[1] for k, jobs in tuning().items()}


def experiments(lr):
    s = {m: lr[("synth", m)] for m in METHODS}
    jobs = [synth(c, k, m, seed, s[m]) for seed in SEEDS["exp123"] for c in CONFIGS for k in KAPPAS for m in METHODS]
    jobs += [zoo(h, m, seed, lr[("zoo", m)]) for seed in SEEDS["exp4"] for h in (0, 1) for m in METHODS]
    jobs += [synth(c, k, "sae", seed, s["sae"], blocks=b) for seed in SEEDS["exp5"]                    # Experiment 5
             for c in ("three_lines", "two_planes") for k in KAPPAS for b in (64, 256, 512)]
    # further checks of Experiment 1
    jobs += [synth("plane_line", 20, "vanilla", seed, s["vanilla"], init="truth") for seed in SEEDS["truth"]]
    jobs += [synth("plane_line", k, "vanilla", seed, s["vanilla"], blocks=b) for seed in SEEDS["blocks"]
             for k in (10, 20) for b in (96, 256)]
    return jobs


def one(job):
    out = path(job)
    if out.exists():
        return True
    env = dict(os.environ, OMP_NUM_THREADS="2")
    p = subprocess.run([sys.executable, "-B", str(HERE / "run.py"), json.dumps(job), str(out)],
                       capture_output=True, text=True, env=env)
    if p.returncode:
        with (RESULTS / "errors.log").open("a") as log:
            log.write(f"{out.name}\n{p.stderr[-2000:]}\n")
    return p.returncode == 0


def phase(title, jobs, parallel):
    print(f"{title}: {len(jobs)} runs", flush=True)
    failed = 0
    with ThreadPoolExecutor(parallel) as pool:
        for done, ok in enumerate(pool.map(one, jobs), 1):
            failed += not ok
            if done % 25 == 0 or done == len(jobs):
                print(f"  {done}/{len(jobs)} ({failed} failed)", flush=True)
    if failed:
        sys.exit(f"{failed} runs failed, see {RESULTS / 'errors.log'}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--jobs", type=int, default=6, help="runs in parallel (2 threads each)")
    ap.add_argument("--list", action="store_true", help="only print the number of runs")
    args = ap.parse_args()
    tune = [j for v in tuning().values() for j in v]
    if args.list:
        guess = {k: LRS[k[1]][0] for k in tuning()}
        print(len(tune), "runs to choose the learning rates, then", len(experiments(guess)), "runs (a few are shared)")
        sys.exit()
    RESULTS.mkdir(exist_ok=True)
    phase("learning rates", tune, args.jobs)
    lr = learning_rates()
    print("chosen:", {f"{d} {m}": v for (d, m), v in lr.items()}, flush=True)
    phase("experiments", experiments(lr), args.jobs)
    print("all done; now run: python make_tables.py")
