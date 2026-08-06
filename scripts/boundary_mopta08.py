#!/usr/bin/env python
# coding: utf-8
"""
Boundary analysis for the MOPTA08 benchmark.

Sweeps kernel in {rbf, matern} x acquisition in {ei, ucb}, caches each run's result to
results/boundary_analysis/, and writes all diagnostic plots to
results/boundary_analysis/plots/mopta08/.

Run:  python scripts/boundary_mopta08.py
"""

import boundary_lib as bl  # inserts project root on sys.path so `src` is importable
from src.benchmarks import Mopta08


def main():
    bl.run_dataset(
        "mopta08",
        make_fn=lambda: Mopta08(noise_std=0.0).to(dtype=bl.DTYPE, device=bl.DEVICE),
    )


if __name__ == "__main__":
    main()
