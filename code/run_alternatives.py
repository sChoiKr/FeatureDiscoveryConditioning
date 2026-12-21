"""Runs of alternatives.py: kappa in {1, 2, 3, 5, 10, 20}, q = 0 and the paper's data, three seeds (about 30 minutes).
usage: python run_alternatives.py      then: python make_alternatives.py"""
import json
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
RESULTS = HERE.parent / "results_alt"
KAPPAS, QS, SEEDS = (1, 2, 3, 5, 10, 20), (0.0, None), range(3)


def path(k, q, s):
    return RESULTS / f"alt_k{k}_q{'paper' if q is None else f'{q:g}'}_s{s}.json"


if __name__ == "__main__":
    RESULTS.mkdir(exist_ok=True)
    jobs = [(k, q, s) for q in QS for k in KAPPAS for s in SEEDS]
    for i, (k, q, s) in enumerate(jobs, 1):
        out = path(k, q, s)
        if out.exists():
            continue
        p = subprocess.run([sys.executable, "-B", str(HERE / "alternatives.py"), json.dumps(dict(kappa=k, q=q, seed=s)),
                            str(out)], capture_output=True, text=True)
        if p.returncode:
            (RESULTS / "errors.log").open("a").write(f"{out.name}\n{p.stderr[-2000:]}\n")
        print(f"{i}/{len(jobs)} {out.name} {'failed' if p.returncode else 'ok'}", flush=True)
    print("done")
