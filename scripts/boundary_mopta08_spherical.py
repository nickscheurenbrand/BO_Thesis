#!/usr/bin/env python
# coding: utf-8
"""
Boundary analysis for MOPTA08 using the SphericalLinearKernel (ei and ucb).

Same as scripts/boundary_mopta08.py but swaps the rbf/matern base kernels for the
spherical linear kernel from src.kernels.spherical_linear (as used by src.optimize).
Any cached rbf/matern combos are reloaded so the plots show all kernels side by side.

Run:  python scripts/boundary_mopta08_spherical.py
"""

import boundary_lib as bl  # inserts project root on sys.path so `src` is importable
from src.benchmarks import Mopta08


def main():
    bl.run_dataset(
        "mopta08",
        make_fn=lambda: Mopta08(noise_std=0.0).to(dtype=bl.DTYPE, device=bl.DEVICE),
        kernels=["spherical"],
    )


if __name__ == "__main__":
    main()
