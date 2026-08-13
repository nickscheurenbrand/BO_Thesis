#!/usr/bin/env python
# coding: utf-8
"""
Boundary occupancy of BO acquisitions — shared library.

This is the script version of `notebooks/boundary_analysis_Rover_GP.ipynb`, generalised
along two axes so a single run sweeps every combination of:

    kernel      : "rbf" | "matern"   (SingleTaskGP with ARD, ScaleKernel)
    acquisition : "ei"  | "ucb"      (LogExpectedImprovement | UpperConfidenceBound)

For each acquisition we record the **boundary %** of the newly acquired point (fraction of
the d input dims lying on the boundary of the normalised cube X = [0,1]^d), plus posterior
diagnostics that attribute boundary occupancy to the posterior mean (exploitation) vs the
posterior variance (exploration).

Per-dataset driver: `run_dataset(...)`. Each dataset gets its own script + PBS job so the
three benchmarks (Rover, MOPTA08, Lasso-DNA) run as independent jobs rather than one.
"""

import os
import sys
import pickle
from pathlib import Path
from contextlib import ExitStack

import numpy as np
import torch
import matplotlib

matplotlib.use("Agg")  # headless: HPC nodes have no display
import matplotlib.pyplot as plt
from tqdm.auto import tqdm

import botorch
import gpytorch
from botorch.acquisition import LogExpectedImprovement as LogEI
from botorch.acquisition import UpperConfidenceBound as UCB
from botorch.generation import gen_candidates_scipy
from botorch.optim import optimize_acqf
from botorch.utils import standardize
from gpytorch.constraints import GreaterThan
from gpytorch.kernels import MaternKernel, RBFKernel, ScaleKernel
from gpytorch.priors import LogNormalPrior

# Make `src` importable (the repo uses `from src.benchmarks ...`). This file lives in
# <project_root>/scripts/, so the project root is its parent's parent.
_PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), os.pardir))
if _PROJECT_ROOT not in sys.path:
    sys.path.insert(0, _PROJECT_ROOT)

from src.kernels.spherical_linear import SphericalLinearKernel  # noqa: E402
from src.kernels.spherical_rbf import SphericalRBFKernel  # noqa: E402

DTYPE = torch.float64
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# The two sweep axes. A "combo" is one (kernel, acq) pair; the default dataset sweep runs
# all KERNELS x ACQS. `spherical` is not in the default sweep (it has its own jobs) but is
# recognised for caching/plotting via PLOT_KERNELS below.
KERNELS = ["rbf", "matern"]
ACQS = ["ei", "ucb"]

# All kernels that may appear in cached results / plots, in stable plot order.
PLOT_KERNELS = ["rbf", "matern", "spherical", "spherical_rbf"]

# UCB exploration weight: acquisition = mu + sqrt(beta) * sigma (standardized space).
BETA_UCB = 1.0

RESULTS_DIR = Path(_PROJECT_ROOT) / "results" / "boundary_analysis"
PLOTS_DIR = RESULTS_DIR / "plots"

# Consistent colour per (kernel, acq) combo across every plot.
COMBO_COLORS = {
    ("rbf", "ei"): "tab:blue",
    ("rbf", "ucb"): "tab:cyan",
    ("matern", "ei"): "tab:orange",
    ("matern", "ucb"): "tab:red",
    ("spherical", "ei"): "tab:green",
    ("spherical", "ucb"): "tab:olive",
    ("spherical_rbf", "ei"): "tab:purple",
    ("spherical_rbf", "ucb"): "tab:brown",
}


def combo_label(kernel: str, acq: str) -> str:
    return f"{kernel}-{acq}"


# --------------------------------------------------------------------------------------
# Model / loop helpers (mirror src/optimize.py; initialize_model takes a kernel argument)
# --------------------------------------------------------------------------------------
def make_covar_module(kernel: str, d: int):
    """Return the covariance module for the requested kernel.

    "rbf"/"matern" -> ScaleKernel wrapping an ARD base kernel.
    "spherical"    -> SphericalLinearKernel, used directly (not Scale-wrapped) to mirror
                      src.optimize.initialize_model; its own coeffs/glob_ls set the scale.
    """
    if kernel == "rbf":
        return ScaleKernel(RBFKernel(ard_num_dims=d))
    elif kernel == "matern":
        return ScaleKernel(MaternKernel(nu=2.5, ard_num_dims=d))
    elif kernel == "spherical":
        return SphericalLinearKernel(ard_num_dims=d)
    elif kernel == "spherical_rbf":
        return ScaleKernel(SphericalRBFKernel(ard_num_dims=d))
    else:
        raise ValueError(f"Unknown kernel {kernel!r}")


def initialize_model(X_train, Y_train, kernel: str) -> botorch.models.SingleTaskGP:
    """SingleTaskGP with a configurable (RBF / Matern) ARD kernel."""
    d = X_train.size(-1)
    tkwargs = {"dtype": X_train.dtype, "device": X_train.device}
    mean = gpytorch.means.ConstantMean()
    covar_module = make_covar_module(kernel, d)
    # Build the noise prior with on-device loc/scale tensors. LogNormalPrior wraps a
    # torch TransformedDistribution whose `base_dist` is NOT relocated by Module.to():
    # SingleTaskGP's internal self.to(train_X) moves registered buffers to cuda but
    # leaves base_dist on cpu, so botorch's sample_all_priors() (called on fit retries)
    # would sample on cpu and crash with a cuda/cpu device mismatch. Constructing the
    # tensors on-device avoids this.
    noise_prior = LogNormalPrior(
        loc=torch.tensor(-4.0, **tkwargs), scale=torch.tensor(1.0, **tkwargs)
    )
    likelihood = gpytorch.likelihoods.GaussianLikelihood(
        noise_prior,
        noise_constraint=GreaterThan(1e-4, initial_value=noise_prior.mode),
    )
    return botorch.models.SingleTaskGP(
        train_X=X_train,
        train_Y=Y_train,
        mean_module=mean,
        covar_module=covar_module,
        likelihood=likelihood,
    )


def make_acqf(acq: str, model, f_best, beta: float = BETA_UCB):
    """Build the analytic acquisition function for one BO step.

    "ei"  -> LogExpectedImprovement(model, best_f)   (exploitation vs f_best)
    "ucb" -> UpperConfidenceBound(model, beta)       (mu + sqrt(beta)*sigma)
    """
    if acq == "ei":
        return LogEI(model, f_best)
    elif acq == "ucb":
        return UCB(model, beta=beta)
    else:
        raise ValueError(f"Unknown acquisition {acq!r}")


def evaluate_y(test_function, X):
    """Evaluate test function on points in the normalised [0,1]^d cube."""
    unnormalized_X = botorch.utils.transforms.unnormalize(X, test_function.bounds)
    return test_function(unnormalized_X)


def fit_model(model) -> None:
    model.train()
    with ExitStack() as es:
        es.enter_context(gpytorch.settings.cholesky_max_tries(10))
        es.enter_context(gpytorch.settings.max_cholesky_size(float("inf")))
        es.enter_context(
            gpytorch.settings.fast_computations(
                log_prob=True, covar_root_decomposition=False, solves=False
            )
        )
        mll = gpytorch.mlls.ExactMarginalLogLikelihood(
            likelihood=model.likelihood, model=model
        )
        botorch.fit.fit_gpytorch_mll(mll, optimizer=botorch.fit.fit_gpytorch_mll_scipy)


def boundary_fraction(X, bounds, tol: float = 1e-3) -> float:
    """Fraction of dimensions of point(s) X lying on the boundary of the [0,1]^d box.

    `bounds` is (2, d); a dim counts as on the boundary if it is within `tol` of the
    lower or upper bound. Returns the mean fraction across the q points in X.
    """
    lb, ub = bounds[0], bounds[1]
    on_lower = (X - lb).abs() <= tol
    on_upper = (ub - X).abs() <= tol
    on_boundary = (on_lower | on_upper).to(DTYPE)
    return on_boundary.mean().item()


def run_bo(
    test_function,
    kernel: str,
    acq: str,
    n_init: int,
    n_acq: int,
    seed: int = 0,
    tol: float = 1e-3,
    beta: float = BETA_UCB,
    n_probe: int = 256,
):
    """Run a BO loop and return per-iteration boundary fraction + posterior diagnostics.

    `kernel` selects the SingleTaskGP kernel ("rbf"/"matern"); `acq` selects the
    acquisition function ("ei"/"ucb"). Structure mirrors `src.optimize.run_optimization`:
    Sobol init, then a loop that refits the GP and maximises the acquisition for q=1.

    Alongside `boundary_frac`/`y_max` we record, in the *standardized* output space the
    model/acquisition actually see, quantities that attribute boundary occupancy to the
    posterior mean (exploitation) vs variance (exploration):

      mu_star, sigma_star : posterior mean / std at the acquired point x*
      f_best              : standardized incumbent
      z_star              : (mu_star - f_best) / sigma_star  (z<0 exploration, z>0 exploit)
      sigma_/mu_interior  : mean posterior std/mean over `n_probe` random interior points
      sigma_/mu_boundary  : mean posterior std/mean over `n_probe` random box corners
    """
    torch.manual_seed(seed)
    np.random.seed(seed)

    d = test_function.dim
    lb = torch.zeros(d, dtype=DTYPE, device=DEVICE)
    ub = torch.ones(d, dtype=DTYPE, device=DEVICE)
    bounds = torch.stack([lb, ub], dim=-2)

    n_tot = n_init + n_acq
    Xs = torch.empty((n_tot, d), dtype=DTYPE, device=DEVICE)
    Ys = torch.empty((n_tot, 1), dtype=DTYPE, device=DEVICE)

    # Sobol initial design
    sobol = torch.quasirandom.SobolEngine(dimension=d, scramble=True, seed=seed)
    Xs[:n_init] = sobol.draw(n=n_init).to(dtype=DTYPE, device=DEVICE)
    Ys[:n_init] = evaluate_y(test_function, Xs[:n_init]).unsqueeze(-1)
    y_max = Ys[:n_init, 0].max().item()

    iterations, boundary_fracs, y_maxs = [], [], []
    mu_stars, sigma_stars, z_stars, f_bests = [], [], [], []
    sigma_interiors, sigma_boundaries, mu_interiors, mu_boundaries = [], [], [], []

    options = {
        "raw_samples": 512,
        "num_restarts": 4,
        "retry_on_optimization_warning": False,
        "options": {
            "nonnegative": False,
            "sample_around_best": True,
            "sample_around_best_sigma": 0.1,
            "maxiter": 300,
            "batch_limit": 64,
        },
    }

    n_prev = n_init
    pbar = tqdm(
        range(n_acq),
        desc=f"{test_function.__class__.__name__}/{combo_label(kernel, acq)}",
    )
    for it in pbar:
        n = n_prev + 1
        X = Xs[:n_prev]
        Y = Ys[:n_prev]

        Y_std = standardize(Y)
        model = initialize_model(X_train=X, Y_train=Y_std, kernel=kernel)
        fit_model(model)
        model.eval()

        f_best = Y_std.max()
        acqf = make_acqf(acq, model, f_best, beta=beta)
        candidate, _ = optimize_acqf(
            acqf, bounds=bounds, q=1, gen_candidates=gen_candidates_scipy, **options
        )
        Xs[n_prev:n] = candidate
        Ys[n_prev:n] = evaluate_y(test_function, candidate).unsqueeze(-1)

        bf = boundary_fraction(candidate, bounds, tol=tol)
        y_max = max(y_max, Ys[n_prev:n, 0].max().item())

        # Posterior diagnostics (standardized space, consistent with the acquisition view).
        with torch.no_grad():
            post = model.posterior(candidate)
            mu_star = post.mean.item()
            sigma_star = post.variance.clamp_min(0).sqrt().item()
            f_best_val = f_best.item()
            z_star = (mu_star - f_best_val) / sigma_star

            # Boundary-vs-interior probe with the same fitted model.
            interior = torch.rand(n_probe, d, dtype=DTYPE, device=DEVICE)
            corners = torch.randint(0, 2, (n_probe, d), dtype=DTYPE, device=DEVICE)
            p_int = model.posterior(interior)
            p_bnd = model.posterior(corners)
            sigma_interior = p_int.variance.clamp_min(0).sqrt().mean().item()
            sigma_boundary = p_bnd.variance.clamp_min(0).sqrt().mean().item()
            mu_interior = p_int.mean.mean().item()
            mu_boundary = p_bnd.mean.mean().item()

        iterations.append(it + 1)
        boundary_fracs.append(bf)
        y_maxs.append(y_max)
        mu_stars.append(mu_star)
        sigma_stars.append(sigma_star)
        z_stars.append(z_star)
        f_bests.append(f_best_val)
        sigma_interiors.append(sigma_interior)
        sigma_boundaries.append(sigma_boundary)
        mu_interiors.append(mu_interior)
        mu_boundaries.append(mu_boundary)
        pbar.set_postfix(
            boundary=f"{100 * bf:.1f}%",
            y_max=f"{y_max:.3f}",
            sig_star=f"{sigma_star:.2f}",
            z=f"{z_star:.2f}",
        )

        n_prev = n

    return {
        "iteration": np.array(iterations),
        "boundary_frac": np.array(boundary_fracs),
        "y_max": np.array(y_maxs),
        "mu_star": np.array(mu_stars),
        "sigma_star": np.array(sigma_stars),
        "z_star": np.array(z_stars),
        "f_best": np.array(f_bests),
        "sigma_interior": np.array(sigma_interiors),
        "sigma_boundary": np.array(sigma_boundaries),
        "mu_interior": np.array(mu_interiors),
        "mu_boundary": np.array(mu_boundaries),
        "d": d,
    }


# --------------------------------------------------------------------------------------
# Run persistence — each (tag, benchmark, kernel, acq) result cached to its own pickle,
# so several runs can be built up across sessions and plots redrawn without recomputing.
# --------------------------------------------------------------------------------------
def _run_path(tag, benchmark, kernel, acq, seed=None):
    """Cache path for one run. `seed=None` keeps the original seed-less filename
    (single-seed runs); passing a seed appends `__seed{seed}` so multiple seeds of the
    same (tag, benchmark, kernel, acq) coexist without clobbering each other."""
    stem = f"{tag}__{benchmark}__{kernel}__{acq}"
    if seed is not None:
        stem += f"__seed{seed}"
    return RESULTS_DIR / f"{stem}.pkl"


def save_run(res, tag, benchmark, kernel, acq, config=None, seed=None):
    """Persist one run_bo result dict, tagged with its config for provenance."""
    payload = {
        "tag": tag,
        "benchmark": benchmark,
        "kernel": kernel,
        "acq": acq,
        "seed": seed,
        "config": dict(config or {}),
        "data": res,
    }
    path = _run_path(tag, benchmark, kernel, acq, seed=seed)
    with open(path, "wb") as f:
        pickle.dump(payload, f)
    return path


def has_run(tag, benchmark, kernel, acq, seed=None):
    return _run_path(tag, benchmark, kernel, acq, seed=seed).exists()


def load_run(tag, benchmark, kernel, acq, seed=None):
    with open(_run_path(tag, benchmark, kernel, acq, seed=seed), "rb") as f:
        return pickle.load(f)


def running_mean(x):
    return np.cumsum(x) / (np.arange(len(x)) + 1)


# --------------------------------------------------------------------------------------
# Plots. Each takes `results` keyed by (kernel, acq) for a single benchmark and writes a
# PNG under results/boundary_analysis/plots/<benchmark>/.
# --------------------------------------------------------------------------------------
def _combos(results):
    """(kernel, acq) pairs present in results, in a stable PLOT_KERNELS x ACQS order."""
    return [(k, a) for k in PLOT_KERNELS for a in ACQS if (k, a) in results]


def _save(fig, out_dir, name):
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / name
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  wrote {path}")
    return path


def plot_boundary(results, bench_name, out_dir):
    """Iteration vs boundary % (raw), one line per (kernel, acq)."""
    fig, ax = plt.subplots(figsize=(7, 4.5))
    for k, a in _combos(results):
        res = results[(k, a)]
        ax.plot(
            res["iteration"], 100 * res["boundary_frac"], marker="o", ms=2,
            color=COMBO_COLORS[(k, a)], alpha=0.8,
            label=f"{combo_label(k, a)} (d={res['d']})",
        )
    ax.set_title(f"{bench_name}: fraction of acquired dims on boundary of X")
    ax.set_xlabel("BO iteration")
    ax.set_ylabel("boundary %")
    ax.set_ylim(-2, 102)
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8)
    fig.tight_layout()
    return _save(fig, out_dir, "boundary_pct.png")


def plot_boundary_smoothed(results, bench_name, out_dir):
    """Iteration vs boundary % (running mean) — clearer trend."""
    fig, ax = plt.subplots(figsize=(7, 4.5))
    for k, a in _combos(results):
        res = results[(k, a)]
        ax.plot(
            res["iteration"], 100 * running_mean(res["boundary_frac"]),
            color=COMBO_COLORS[(k, a)], label=f"{combo_label(k, a)} (d={res['d']})",
        )
    ax.set_title(f"{bench_name}: boundary % (running mean)")
    ax.set_xlabel("BO iteration")
    ax.set_ylabel("boundary % (running mean)")
    ax.set_ylim(-2, 102)
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8)
    fig.tight_layout()
    return _save(fig, out_dir, "boundary_pct_running_mean.png")


def plot_view1_mean_std(results, bench_name, out_dir):
    """View 1 — posterior std / mean at acquired point vs boundary % (faint=raw, solid=running mean)."""
    fig, axes = plt.subplots(3, 1, figsize=(7, 10), sharex=True)
    for k, a in _combos(results):
        res = results[(k, a)]
        it, c = res["iteration"], COMBO_COLORS[(k, a)]
        lbl = f"{combo_label(k, a)} (d={res['d']})"
        for row, key, scale in [(0, "sigma_star", 1.0), (1, "mu_star", 1.0), (2, "boundary_frac", 100.0)]:
            axes[row].plot(it, scale * res[key], color=c, alpha=0.3)
            axes[row].plot(it, scale * running_mean(res[key]), color=c, label=lbl)
    axes[0].set_ylabel("posterior std σ(x*)")
    axes[1].set_ylabel("posterior mean μ(x*)")
    axes[2].set_ylabel("boundary %")
    axes[2].set_xlabel("BO iteration")
    for ax in axes:
        ax.grid(alpha=0.3)
    axes[0].legend(fontsize=8)
    fig.suptitle(f"{bench_name}: posterior std / mean at acquired point vs boundary %")
    fig.tight_layout()
    return _save(fig, out_dir, "view1_mean_std_at_acquired.png")


def plot_view2_corners_vs_interior(results, bench_name, out_dir):
    """View 2 — posterior variance at box corners (solid) vs interior (dashed); boundary % dotted (right axis)."""
    fig, ax = plt.subplots(figsize=(7, 4.5))
    ax2 = ax.twinx()
    for k, a in _combos(results):
        res = results[(k, a)]
        it, c = res["iteration"], COMBO_COLORS[(k, a)]
        ax.plot(it, res["sigma_boundary"], color=c, ls="-", label=f"{combo_label(k, a)} corners")
        ax.plot(it, res["sigma_interior"], color=c, ls="--", label=f"{combo_label(k, a)} interior")
        ax2.plot(it, 100 * running_mean(res["boundary_frac"]), color=c, ls=":", alpha=0.6)
    ax.set_title(f"{bench_name}: posterior variance, box corners vs interior")
    ax.set_xlabel("BO iteration")
    ax.set_ylabel("mean posterior std σ  (— corners, -- interior)")
    ax2.set_ylabel("boundary % (running mean, dotted)")
    ax2.set_ylim(-2, 102)
    ax.grid(alpha=0.3)
    ax.legend(loc="upper left", fontsize=7)
    fig.tight_layout()
    return _save(fig, out_dir, "view2_corners_vs_interior.png")


def plot_view3_z_star(results, bench_name, out_dir):
    """View 3 — LogEI/UCB exploration vs exploitation via z*."""
    fig, (ax_top, ax_bot) = plt.subplots(2, 1, figsize=(7, 9))
    ax_top2 = ax_top.twinx()
    for k, a in _combos(results):
        res = results[(k, a)]
        it, c = res["iteration"], COMBO_COLORS[(k, a)]
        ax_top.plot(it, res["z_star"], color=c, label=f"{combo_label(k, a)} z*")
        ax_top2.plot(it, 100 * running_mean(res["boundary_frac"]), color=c, ls=":", alpha=0.6)
        ax_bot.scatter(
            res["z_star"], 100 * res["boundary_frac"], color=c, s=18, alpha=0.7,
            label=f"{combo_label(k, a)} (d={res['d']})",
        )
    ax_top.axhline(0, color="k", lw=0.8, ls="--")
    ax_top.set_title(f"{bench_name}: exploration/exploitation split (z*)")
    ax_top.set_xlabel("BO iteration")
    ax_top.set_ylabel("z* = (μ* − f*)/σ*")
    ax_top2.set_ylabel("boundary % (running mean, dotted)")
    ax_top2.set_ylim(-2, 102)
    ax_bot.axvline(0, color="k", lw=0.8, ls="--")
    ax_bot.set_xlabel("z*   (<0 exploration, >0 exploitation)")
    ax_bot.set_ylabel("boundary %")
    ax_bot.set_ylim(-2, 102)
    for ax in (ax_top, ax_bot):
        ax.grid(alpha=0.3)
    ax_top.legend(loc="upper left", fontsize=7)
    ax_bot.legend(fontsize=7)
    fig.tight_layout()
    return _save(fig, out_dir, "view3_z_star.png")


def plot_view4_mean_std_space(results, bench_name, out_dir):
    """View 4 — acquired points in (mean, std) space, coloured by boundary %."""
    combos = _combos(results)
    fig, axes = plt.subplots(1, len(combos), figsize=(4.2 * len(combos), 4.2), squeeze=False)
    sc = None
    for ax, (k, a) in zip(axes[0], combos):
        res = results[(k, a)]
        sc = ax.scatter(
            res["mu_star"], res["sigma_star"], c=100 * res["boundary_frac"],
            cmap="viridis", vmin=0, vmax=100, s=30, edgecolor="k", linewidth=0.3,
        )
        ax.set_title(f"{combo_label(k, a)} (d={res['d']})")
        ax.set_xlabel("posterior mean μ(x*)")
        ax.set_ylabel("posterior std σ(x*)")
        ax.grid(alpha=0.3)
    fig.colorbar(sc, ax=axes[0].tolist(), label="boundary %")
    fig.suptitle(f"{bench_name}: acquired points in (mean, std) space, coloured by boundary %")
    return _save(fig, out_dir, "view4_mean_std_space.png")


def plot_objective(results, bench_name, out_dir):
    """Best-so-far objective vs iteration, in the maximization space the BO loop optimises.

    `y_max` is the running best of the value the loop maximises (higher = better). For
    benchmarks built with negate=True (MOPTA08, Lasso-DNA) this is minus the true cost, so
    the true objective is −y_max; for Rover (negate=False) it is y_max directly. Plotting
    y_max is therefore correct and comparable across all combos without a per-benchmark sign.
    """
    fig, ax = plt.subplots(figsize=(7, 4.5))
    for k, a in _combos(results):
        res = results[(k, a)]
        f_value = res["y_max"]
        ax.plot(
            res["iteration"], f_value, color=COMBO_COLORS[(k, a)],
            label=f"{combo_label(k, a)} (best={f_value.max():.3f})",
        )
    ax.set_title(f"{bench_name}: best objective so far (maximization space)")
    ax.set_xlabel("BO iteration")
    ax.set_ylabel("best y_max so far  (higher = better)")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8)
    fig.tight_layout()
    return _save(fig, out_dir, "objective_vs_iteration.png")


def make_all_plots(results, bench_name):
    out_dir = PLOTS_DIR / bench_name
    print(f"[{bench_name}] writing plots to {out_dir}")
    plot_boundary(results, bench_name, out_dir)
    plot_boundary_smoothed(results, bench_name, out_dir)
    plot_view1_mean_std(results, bench_name, out_dir)
    plot_view2_corners_vs_interior(results, bench_name, out_dir)
    plot_view3_z_star(results, bench_name, out_dir)
    plot_view4_mean_std_space(results, bench_name, out_dir)
    plot_objective(results, bench_name, out_dir)


# --------------------------------------------------------------------------------------
# Per-dataset driver
# --------------------------------------------------------------------------------------
def run_dataset(
    bench_name: str,
    make_fn,
    n_init: int = 30,
    n_acq: int = 970,
    seed: int = 0,
    tol: float = 1e-3,
    beta: float = BETA_UCB,
    run_tag: str = "baseline",
    force_rerun: bool = False,
    kernels=None,
    acqs=None,
):
    """Sweep (kernel, acq) combos for one benchmark, cache results, and write plots.

    Each combo already saved under `run_tag` is loaded from disk; anything missing is
    computed and saved. Set `force_rerun=True` to recompute and overwrite the tag.

    `kernels`/`acqs` restrict which combos are *computed* (default: all of KERNELS/ACQS).
    Other combos already cached on disk are still loaded so the plots stay complete.
    """
    kernels = list(kernels) if kernels is not None else KERNELS
    acqs = list(acqs) if acqs is not None else ACQS

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    print(f"device={DEVICE}, dtype={DTYPE}")
    print(f"[{run_tag}] benchmark={bench_name}  n_init={n_init}  n_acq={n_acq}  seed={seed}")
    print(f"[{run_tag}] kernels={kernels}  acqs={acqs}")

    run_config = {
        "n_init": n_init, "n_acq": n_acq, "seed": seed, "tol": tol,
        "beta_ucb": beta, "kernels": kernels, "acqs": acqs,
    }

    test_function = None  # built lazily, only if something actually needs computing
    results = {}
    for kernel in kernels:
        for acq in acqs:
            if has_run(run_tag, bench_name, kernel, acq) and not force_rerun:
                results[(kernel, acq)] = load_run(run_tag, bench_name, kernel, acq)["data"]
                print(f"[{run_tag}] loaded cached {bench_name}/{combo_label(kernel, acq)}")
                continue
            if test_function is None:
                test_function = make_fn()
            res = run_bo(
                test_function, kernel=kernel, acq=acq,
                n_init=n_init, n_acq=n_acq, seed=seed, tol=tol, beta=beta,
            )
            path = save_run(res, run_tag, bench_name, kernel, acq, config=run_config)
            results[(kernel, acq)] = res
            print(f"[{run_tag}] saved {bench_name}/{combo_label(kernel, acq)} -> {path.name}")

    # Pull in any other cached combos (outside the requested set) so plots stay complete.
    for kernel in PLOT_KERNELS:
        for acq in ACQS:
            if (kernel, acq) not in results and has_run(run_tag, bench_name, kernel, acq):
                results[(kernel, acq)] = load_run(run_tag, bench_name, kernel, acq)["data"]

    make_all_plots(results, bench_name)
    return results
