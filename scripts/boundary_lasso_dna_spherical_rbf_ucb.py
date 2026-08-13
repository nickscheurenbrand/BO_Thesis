#!/usr/bin/env python
# coding: utf-8
"""
Boundary analysis for Lasso-DNA using the SphericalRBFKernel, UCB acquisition only.

Same stereographic spherical projection as the linear spherical kernel, but an RBF is
evaluated on the projected sphere points instead of the linear (dot-product) form
(src.kernels.spherical_rbf.SphericalRBFKernel). Any cached combos for the other kernels
are reloaded so the plots show them side by side.

Run:  python scripts/boundary_lasso_dna_spherical_rbf_ucb.py
"""

import boundary_lib as bl  # inserts project root on sys.path so `src` is importable
from src.benchmarks import LassoDna


def main():
    bl.run_dataset(
        "lasso_dna",
        make_fn=lambda: LassoDna(noise_std=0.0).to(dtype=bl.DTYPE, device=bl.DEVICE),
        kernels=["spherical_rbf"],
        acqs=["ucb"],
    )


if __name__ == "__main__":
    main()
