# Boundary Analysis

This repository section focuses on the boundary-occupancy experiments used to study how different kernels and acquisition functions behave near the edges of the search space.

The two main entry points are:

* [scripts/boundary_all_ei.py](scripts/boundary_all_ei.py) for Expected Improvement runs
* [scripts/boundary_all_ucb.py](scripts/boundary_all_ucb.py) for Upper Confidence Bound runs

Each script runs the same benchmark set across the same kernel set, caches results as pickle files under `results/boundary_analysis/`, and can be rerun safely because completed jobs are skipped.

## Setup

The project is designed to work with `uv`:

```bash
git clone https://github.com/colmont/linear-bo.git
cd linear-bo
uv sync
source .venv/bin/activate
```

If you prefer another environment manager, `requirements.txt` contains the package list.

## Boundary Experiment Scripts

Both scripts sweep the same benchmark trio and kernel trio:

* Datasets: `lasso_dna`, `mopta08`, `rover`
* Kernels: `rbf`, `spherical`, `spherical_rbf`
* Seeds: cached per run under `results/boundary_analysis/`

The difference is only the acquisition function:

* `boundary_all_ei.py` uses `ei`
* `boundary_all_ucb.py` uses `ucb`

Run either script directly:

```bash
python scripts/boundary_all_ei.py
python scripts/boundary_all_ucb.py
```

The scripts store one pickle per `(dataset, kernel, acquisition, seed)` combination. File names follow the pattern:

```text
baseline__<dataset>__<kernel>__<acq>__seed<seed>.pkl
```

Each saved run contains the boundary fraction over time, best value so far, and posterior diagnostics at the acquired point.

## `boundary_analysis/` Folder

The `boundary_analysis/` folder contains the analysis notebooks and exported figures for the boundary study:

* `analysis_ei.ipynb` for EI results
* `analysis_ucb.ipynb` for UCB results
* `pdf/` for exported plots

These notebooks read the cached pickles from `results/boundary_analysis/` and generate the running-mean boundary plots, value plots, and publication-style PDFs.

## Output Layout

The main artifacts are stored in:

* `results/boundary_analysis/` for cached experiment runs
* `results/boundary_analysis/plots/` for generated plots from the shared plotting helpers
* `boundary_analysis/pdf/` for notebook-exported PDFs

## Reproducibility

Because each run is cached independently, you can resume interrupted sweeps without recomputing completed `(dataset, kernel, acquisition, seed)` combinations. Re-running a script is safe and only fills in missing results.