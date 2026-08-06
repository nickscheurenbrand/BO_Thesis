#!/usr/bin/env python
# coding: utf-8
"""
Boundary analysis for the Lasso-DNA benchmark.

Sweeps kernel in {rbf, matern} x acquisition in {ei, ucb}, caches each run's result to
results/boundary_analysis/, and writes all diagnostic plots to
results/boundary_analysis/plots/lasso_dna/.

Run:  python scripts/boundary_lasso_dna.py
"""

import boundary_lib as bl  # inserts project root on sys.path so `src` is importable
from src.benchmarks import LassoDna


def main():
    bl.run_dataset(
        "lasso_dna",
        make_fn=lambda: LassoDna(noise_std=0.0).to(dtype=bl.DTYPE, device=bl.DEVICE),
    )


if __name__ == "__main__":
    main()
