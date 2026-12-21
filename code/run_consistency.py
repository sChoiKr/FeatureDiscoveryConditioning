"""Runs of the consistency experiment (1) and the gate comparison (2), decoder frozen at the truth.

usage: python run_consistency.py [--list]      then: python make_consistency.py
  1  plane and line, kappa in {1, 2, 3, 5, 10, 20}, q = 0 and the paper's data, three seeds:
       A  true active blocks, consistent encoder (exact optimum)
       B  true active blocks, free encoder (exact optimum)
       C  TopK gate, free encoder (Adam, 60 epochs)
  2  plane and line, kappa = 20, q = 0, three seeds: threshold gate of the Group Lasso BSF, free encoder;
     compared with C (TopK) and B (true active blocks) of experiment 1
Restartable: finished runs are skipped.  One run at a time (each uses 2 threads)."""
import argparse
import json
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
RESULTS = HERE.parent / "results_cons_v2"     # v1 (results_cons) predates the split of the revised Theorem 2
KAPPAS = (1, 2, 3, 5, 10, 20)
QS = (0.0, None)
SEEDS = range(3)
MODELS = {"A": ("oracle", "consistent"), "B": ("oracle", "free"), "C": ("topk", "free"),
          "GL": ("threshold", "free")}


def path(j):
    q = "paper" if j.get("q") is None else f"{j['q']:g}"
    return RESULTS / f"{j['model']}_k{j['kappa']}_q{q}_s{j['seed']}.json"


def job(model, kappa, q, seed):
    gate, enc = MODELS[model]
    return dict(model=model, config="plane_line", kappa=kappa, q=q, seed=seed, gate=gate, encoder=enc)


def jobs():
    js = [job("GL", 20, 0.0, s) for s in SEEDS]
    js += [job(m, k, q, s) for q in QS for k in KAPPAS for s in SEEDS for m in ("A", "B", "C")]
    return js


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--list", action="store_true")
    args = ap.parse_args()
    js = jobs()
    if args.list:
        sys.exit(print(len(js), "runs"))
    RESULTS.mkdir(exist_ok=True)
    for i, j in enumerate(js, 1):
        out = path(j)
        if out.exists():
            continue
        p = subprocess.run([sys.executable, "-B", str(HERE / "consistency.py"), json.dumps(j), str(out)],
                           capture_output=True, text=True)
        if p.returncode:
            with (RESULTS / "errors.log").open("a") as log:
                log.write(f"{out.name}\n{p.stderr[-2000:]}\n")
        print(f"{i}/{len(js)} {out.name} {'failed' if p.returncode else 'ok'}", flush=True)
    print("done; now run: python make_consistency.py")
