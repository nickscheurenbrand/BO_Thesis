#!/usr/bin/env python
# coding: utf-8
"""
Boundary analysis for Lasso-DNA using the SphericalLinearKernel (ei and ucb).

Same as scripts/boundary_lasso_dna.py but swaps the rbf/matern base kernels for the
spherical linear kernel from src.kernels.spherical_linear (as used by src.optimize).
Any cached rbf/matern combos are reloaded so the plots show all kernels side by side.

Run:  python scripts/boundary_lasso_dna_spherical.py
"""

import boundary_lib as bl  # inserts project root on sys.path so `src` is importable
from src.benchmarks import LassoDna


def main():
    bl.run_dataset(
        "lasso_dna",
        make_fn=lambda: LassoDna(noise_std=0.0).to(dtype=bl.DTYPE, device=bl.DEVICE),
        kernels=["spherical"],
    )


if __name__ == "__main__":
    main()
