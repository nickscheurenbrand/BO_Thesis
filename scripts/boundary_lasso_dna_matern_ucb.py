#!/usr/bin/env python
# coding: utf-8
"""
Boundary analysis for Lasso-DNA, restricted to the matern x ucb combo.

The full sweep (scripts/boundary_lasso_dna.py) already cached rbf-ei, rbf-ucb and
matern-ei; only matern-ucb was left unfinished when the job hit walltime. This runs
just that one combo, reusing the cache for the others so plots stay complete.

Run:  python scripts/boundary_lasso_dna_matern_ucb.py
"""

import boundary_lib as bl  # inserts project root on sys.path so `src` is importable
from src.benchmarks import LassoDna


def main():
    bl.run_dataset(
        "lasso_dna",
        make_fn=lambda: LassoDna(noise_std=0.0).to(dtype=bl.DTYPE, device=bl.DEVICE),
        kernels=["matern"],
        acqs=["ucb"],
    )


if __name__ == "__main__":
    main()
