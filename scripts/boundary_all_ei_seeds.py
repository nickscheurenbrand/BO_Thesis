#!/usr/bin/env python
# coding: utf-8
"""
Multi-seed boundary experiment: three datasets x three kernels x EI, 5 seeds each.

Datasets : lasso_dna, mopta08, rover
Kernels  : rbf, spherical (linear spherical), spherical_rbf
Acq      : ei
Seeds    : 0..4

Each (dataset, kernel, seed) run is cached to its own seed-tagged pickle under
results/boundary_analysis/ (baseline__<bench>__<kernel>__ei__seed<seed>.pkl), so the
job is resumable: already-completed runs are skipped and a resubmit continues where a
previous run left off.

Run:  python scripts/boundary_all_ei_seeds.py
"""

import boundary_lib as bl  # inserts project root on sys.path so `src` is importable
from src.benchmarks import LassoDna, Mopta08, Rover

# Benchmarks are built lazily (only when a run for them is actually needed).
BENCHMARKS = {
    "lasso_dna": lambda: LassoDna(noise_std=0.0).to(dtype=bl.DTYPE, device=bl.DEVICE),
    "mopta08": lambda: Mopta08(noise_std=0.0).to(dtype=bl.DTYPE, device=bl.DEVICE),
    "rover": lambda: Rover(noise_std=0.0).to(dtype=bl.DTYPE, device=bl.DEVICE),
}
KERNELS = ["rbf", "spherical", "spherical_rbf"]
ACQ = "ei"
SEEDS = [0, 1, 2, 3, 4]

RUN_TAG = "baseline"
N_INIT = 30
N_ACQ = 970
TOL = 1e-3


def main():
    print(f"device={bl.DEVICE}, dtype={bl.DTYPE}")
    print(f"datasets={list(BENCHMARKS)}  kernels={KERNELS}  acq={ACQ}  seeds={SEEDS}")

    for bench_name, make_fn in BENCHMARKS.items():
        test_function = None  # built once per dataset, only if something needs computing
        for kernel in KERNELS:
            for seed in SEEDS:
                label = f"{bench_name}/{kernel}-{ACQ} seed={seed}"
                if bl.has_run(RUN_TAG, bench_name, kernel, ACQ, seed=seed):
                    print(f"[skip] {label} (cached)")
                    continue
                if test_function is None:
                    test_function = make_fn()
                res = bl.run_bo(
                    test_function, kernel=kernel, acq=ACQ,
                    n_init=N_INIT, n_acq=N_ACQ, seed=seed, tol=TOL,
                )
                config = {
                    "n_init": N_INIT, "n_acq": N_ACQ, "seed": seed, "tol": TOL,
                    "kernels": KERNELS, "acqs": [ACQ],
                }
                path = bl.save_run(
                    res, RUN_TAG, bench_name, kernel, ACQ, config=config, seed=seed
                )
                print(f"[done] {label} -> {path.name}")


if __name__ == "__main__":
    main()
