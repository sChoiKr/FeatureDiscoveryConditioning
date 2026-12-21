# Are Feature Discovery Algorithms Geometrically Biased?

Paul Breiding and Se Eun Choi  
University of Osnabrück

Experimental code and results for our paper on the
geometric conditioning of feature discovery.

## Installation

The experiments use Python 3.12 and run on CPUs.
All data are generated synthetically.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Each training process uses two CPU threads.
Experiment 4 requires approximately 3 GB of memory
per process.

## Regenerate figures and tables

To regenerate the appendix figures and tables from
the saved experimental results:

```bash
pip install -r requirements-reporting.txt

python reproduce.py \
    --mode saved \
    --suite appendix \
    --workdir ../appendix_regenerated
```

This does not require PyTorch or retraining.

## Run experiments

To run all experiments from scratch:

```bash
python reproduce.py \
    --mode fresh \
    --suite all \
    --jobs 1 \
    --workdir ../fresh_dataset_run
```

Use `--jobs` to specify the number of parallel processes.
The working directory must not already exist.

To run individual experiment suites, use one of the
following options:

- `--suite main`: Experiments 1–5
- `--suite alternatives`: Alternative feature arrangements
- `--suite consistency`: Consistency and active block selection

## Experiments

| Experiment | Training | Figures and tables |
|---|---|---|
| 1: Plane and line | `run_all.py` | `make_tables.py` |
| 2: Three lines | `run_all.py` | `make_tables.py` |
| 3: Two planes | `run_all.py` | `make_tables.py` |
| 4: Groups sharing lines | `run_all.py` | `make_tables.py` |
| 5: Dictionary size | `run_all.py` | `make_tables.py` |
| 6: Alternative arrangements | `run_alternatives.py` | `make_alternatives.py` |
| 6: Consistency and active block selection | `run_consistency.py` | `make_consistency.py` |

All scripts are located in `code/`.

## Repository structure

```text
code/                 Experimental code
results_alt/          Alternative arrangement results
results_cons_v2/      Consistency and support selection results
output/               Figures, tables and additional results
paper_reference/      Reference tables and figures
third_party/          BSF and SASA implementations
reproduce.py          Script for reproducing experiments
```

## Reproducibility

The repository includes 36 alternative-arrangement
and 111 consistency experiment records.
The original results of Experiments 1–5 are currently
available as reference tables rather than raw JSON files.

The original before/after-training ablations and some
auxiliary support-selection experiments are not yet
fully reproducible from the included scripts.

## License

This repository is distributed under the MIT license.
Third-party licenses are included in `third_party/`.
