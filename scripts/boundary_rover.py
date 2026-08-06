#!/usr/bin/env python
# coding: utf-8
"""
Boundary analysis for the Rover benchmark.

Sweeps kernel in {rbf, matern} x acquisition in {ei, ucb}, caches each run's result to
results/boundary_analysis/, and writes all diagnostic plots to
results/boundary_analysis/plots/rover/.

Run:  python scripts/boundary_rover.py
"""

import boundary_lib as bl  # inserts project root on sys.path so `src` is importable
from src.benchmarks import Rover


def main():
    bl.run_dataset(
        "rover",
        make_fn=lambda: Rover(noise_std=0.0).to(dtype=bl.DTYPE, device=bl.DEVICE),
    )


if __name__ == "__main__":
    main()
