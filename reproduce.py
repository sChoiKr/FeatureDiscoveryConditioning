"""Run supplied experiments in an isolated workspace; see README.md."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import shutil
import subprocess
import sys

ROOT = Path(__file__).resolve().parent
SPECS = {
    "main": ("run_all.py", "make_tables.py", "results_v2", None),
    "consistency": ("run_consistency.py", "make_consistency.py", "results_cons_v2", 111),
    "alternatives": ("run_alternatives.py", "make_alternatives.py", "results_alt", 36),
}


def call(code_dir: Path, script: str, *args: str) -> None:
    print("Running", script, *args, flush=True)
    subprocess.run([sys.executable, "-B", str(code_dir / script), *args],
                   cwd=code_dir, check=True)


def check_results(folder: Path, expected: int | None) -> None:
    files = sorted(folder.rglob("*.json"))
    if expected is not None and len(files) != expected:
        raise RuntimeError(f"{folder}: expected {expected} result JSONs, found {len(files)}")
    if not files:
        raise RuntimeError(f"{folder}: no results")
    for p in files:
        json.loads(p.read_text(encoding="utf-8"))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--mode", required=True, choices=["saved", "fresh"],
                    help="saved regenerates appendix reports; fresh trains from scratch")
    ap.add_argument("--suite", default="appendix", choices=["main", "consistency", "alternatives", "appendix", "all"])
    ap.add_argument("--workdir", required=True, type=Path, help="new, nonexistent output directory")
    ap.add_argument("--jobs", default=1, type=int, help="parallel main-suite runs (two CPU threads per run)")
    a = ap.parse_args()
    suites = (["main", "consistency", "alternatives"] if a.suite == "all" else
              ["consistency", "alternatives"] if a.suite == "appendix" else [a.suite])
    if a.mode == "saved" and "main" in suites:
        ap.error("Main experiment raw JSON files were not supplied; use --mode fresh for main.")
    if a.jobs < 1:
        ap.error("--jobs must be positive")
    work = a.workdir.resolve()
    if work == ROOT or ROOT in work.parents:
        ap.error("Choose a workdir outside the supplied package to keep it immutable.")
    if work.exists():
        ap.error("Workdir already exists. Choose a new directory so results cannot be reused accidentally.")
    work.mkdir(parents=True)
    code = work / "code"
    shutil.copytree(ROOT / "code", code)
    shutil.copytree(ROOT / "third_party", work / "third_party")
    shutil.copy2(ROOT / "requirements.txt", work / "requirements.txt")
    for suite in suites:
        run, report, results, expected = SPECS[suite]
        if a.mode == "saved":
            shutil.copytree(ROOT / results, work / results)
        else:
            call(code, run, *(["--jobs", str(a.jobs)] if suite == "main" else []))
        check_results(work / results, expected)
        call(code, report)
    print("Reports:", work / "output")
    print("Mode:", a.mode, "| suites:", ", ".join(suites))


if __name__ == "__main__":
    main()
