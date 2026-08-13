import math
from typing import Sequence

import gpytorch
import torch
from gpytorch.constraints.constraints import GreaterThan
from gpytorch.priors.torch_priors import GammaPrior, LogNormalPrior
from jaxtyping import Float
from torch import Tensor

from src.kernels.spherical_linear import project_onto_unit_sphere


class SphericalRBFKernel(gpytorch.kernels.RBFKernel):
    r"""
    RBF kernel applied after the same spherical projection as :class:`SphericalLinearKernel`.

    Inputs are centered, scaled by an ARD lengthscale and a global lengthscale, then mapped
    onto the unit sphere by inverse stereographic projection -- identical to
    :class:`SphericalLinearKernel`. Where that kernel takes the linear (dot-product) form on
    the projected points, this one evaluates a squared-exponential (RBF) kernel instead.

    Because the ARD/global lengthscales are already applied *before* the projection, the RBF
    on the sphere uses a unit lengthscale; the effective smoothness is controlled by the
    projection scaling exactly as in the linear variant.

    :param ard_num_dims: The number of dimensions in the input space.
    :param prior: The hyperprior used for the lengthscales.
    :param bounds: The bounds of the input space. If a single (min, max) bound is given, it is used for all dimensions.
    """

    has_lengthscale = True

    def __init__(
        self,
        *,
        ard_num_dims: int,
        prior: str = "dsp_unscaled",
        bounds: tuple[float, float] | Sequence[tuple[float, float]] = (0.0, 1.0),
        batch_shape: torch.Size = torch.Size([]),
    ):
        if ard_num_dims == 1:
            raise ValueError(f"ard_num_dims must be equal to the dimensionality of the input data. Got {ard_num_dims}.")
        if isinstance(bounds[0], float):
            bounds = [(bounds[0], bounds[1])] * ard_num_dims

        match prior:
            case "dsp_unscaled":
                lengthscale_prior = LogNormalPrior(
                    loc=math.sqrt(2.0) + math.log(1) * 0.5, scale=math.sqrt(3.0)
                )  # DSP-like but no scaling by D
                lengthscale_constraint = GreaterThan(2.5e-2, transform=None, initial_value=lengthscale_prior.mode)
            case "gamma_3_6":
                lengthscale_prior = GammaPrior(3.0, 6.0)
                lengthscale_constraint = GreaterThan(1e-2, transform=None, initial_value=lengthscale_prior.mode)

        super().__init__(
            ard_num_dims=ard_num_dims,
            batch_shape=batch_shape,
            lengthscale_prior=lengthscale_prior,
            lengthscale_constraint=lengthscale_constraint,
        )

        # Create buffer for the center and length of each dimension in the space
        _dtype = self.raw_lengthscale.dtype
        _bounds = torch.tensor(bounds, dtype=_dtype)
        self.register_buffer("_mins", _bounds[..., 0])
        self.register_buffer("_maxs", _bounds[..., 1])
        self.register_buffer("_centers", (self._mins + self._maxs).div(2.0))
        assert torch.all(self._maxs > self._mins), f"Invalid bounds {bounds}."

        # Global lengthscale "a"
        glob_ls = torch.zeros(1, dtype=_dtype)
        self.register_parameter("raw_glob_ls", torch.nn.Parameter(glob_ls))

    @property
    def glob_ls(self) -> torch.Tensor:
        """The global lengthscale"""
        return torch.sigmoid(self.raw_glob_ls)

    def forward(self, x1: torch.Tensor, x2: torch.Tensor, diag: bool = False, **params):  # noqa: D102
        x1_equal_x2 = torch.equal(x1, x2)

        # Make sure that we're within bounds
        assert torch.all(x1 <= self._maxs)
        assert torch.all(x1 >= self._mins)
        assert torch.all(x2 <= self._maxs)
        assert torch.all(x2 >= self._mins)

        # Get constants
        lengthscale: Float[Tensor, "... 1 D"] = self.lengthscale
        max_sq_norm: Float[Tensor, "... 1 1"] = (
            (self._maxs - self._mins)[..., None, :]  # Shape: (..., 1, D)
            .div(2.0 * lengthscale)
            .square()
            .sum(dim=-1, keepdim=True)  # Shape: (..., 1, 1)
        )
        glob_ls: Float[Tensor, "... 1 1"] = torch.sqrt(self.glob_ls * max_sq_norm)  # O(\sqrt{D}) init

        # Center and scale inputs
        x1 = x1.sub(self._centers).div(lengthscale)
        x2 = x1 if x1_equal_x2 else x2.sub(self._centers).div(lengthscale)

        # Apply global lengthscale
        x1 = x1.div(glob_ls)
        x2 = x2.div(glob_ls)

        # Project the inputs onto the sphere
        x1_ = project_onto_unit_sphere(x1)
        x2_ = project_onto_unit_sphere(x2)

        # Squared-exponential kernel on the projected (unit-sphere) points. The lengthscale
        # is already baked into the projection, so use unit lengthscale here.
        dist_sq = self.covar_dist(x1_, x2_, square_dist=True, diag=diag, **params)
        return dist_sq.div(-2.0).exp()
