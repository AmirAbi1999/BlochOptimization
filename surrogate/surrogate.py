"""Trained network behind the designs: factor matrices and their derivatives.

A design holds the field coefficients and, last, the share of the stiff
phase. The network turns the image of its smooth mask into the factor
matrices G0, Gx and Gy, whose derivatives in the design variables are taken
through both steps by forward-mode differentiation.

This module contains:
    - Surrogate
"""

from __future__ import annotations

import warnings

import numpy as np
import torch
from torch import Tensor, nn

from config import DesignConfig, GeneratorConfig
from geometry.random_field import cell_image, smooth_mask


class Surrogate:
    """Factor matrices of a design and their derivatives, from a trained network.

    Parameters
    ----------
    network : torch.nn.Module
        Trained model in eval mode whose operators(images) returns G0, Gx and
        Gy, each with shape (B, r, r), as BlochOperator does.
    config : GeneratorConfig
        Generator the designs belong to.
    design_config : DesignConfig
        Limits on the share of the stiff phase.
    width : float
        Width of the ramp between the two phases, in units of the field.
    """

    def __init__(
        self,
        network: nn.Module,
        config: GeneratorConfig,
        design_config: DesignConfig,
        width: float,
    ) -> None:
        self.network = network
        self.config = config
        self.design_config = design_config
        self.width = width

    def operators(self, design: np.ndarray) -> dict[str, np.ndarray]:
        """Predict the factor matrices of one design.

        Parameters
        ----------
        design : numpy.ndarray
            Design variables, shape (P,).

        Returns
        -------
        dict[str, numpy.ndarray]
            G0, Gx and Gy, each with shape (r, r).
        """
        with torch.no_grad():
            factors = self.factors(torch.as_tensor(design, dtype=torch.float64))

        return {name: factor.cpu().numpy() for name, factor in factors.items()}

    def jacobian(self, design: np.ndarray) -> dict[str, np.ndarray]:
        """Differentiate the factor matrices in the design variables.

        Parameters
        ----------
        design : numpy.ndarray
            Design variables, shape (P,).

        Returns
        -------
        dict[str, numpy.ndarray]
            Derivatives of G0, Gx and Gy, each with shape (P, r, r).
        """
        variables = torch.as_tensor(design, dtype=torch.float64)

        # Forward mode costs one pass per design variable, and reverse mode
        # one per entry of the three matrices. no_grad stops the reverse-mode
        # record alone, which forward mode does not use
        with torch.no_grad(), warnings.catch_warnings():
            # PyTorch scripts its own forward-mode rules on first use, and
            # warns from Python 3.14 on that scripting may break
            warnings.filterwarnings(
                "ignore",
                message="`torch.jit.script` is not supported",
                category=FutureWarning,
            )
            slopes = torch.func.jacfwd(self.factors)(variables)

        # puts the design variables last, and the local model reads
        # them first
        return {
            name: slope.movedim(-1, 0).cpu().numpy()
            for name, slope in slopes.items()
        }

    def limits(self) -> tuple[np.ndarray, np.ndarray]:
        """Return the smallest and the largest value of each design variable.

        Returns
        -------
        numpy.ndarray
            Smallest values, shape (P,): minus infinity for the field
            coefficients, then the smallest share of the stiff phase.
        numpy.ndarray
            Largest values, shape (P,): infinity for the field coefficients,
            then the largest share of the stiff phase.
        """
        free = np.full(self.config.n_coefficients, np.inf)

        return (
            np.append(-free, self.design_config.min_stiff_fraction),
            np.append(free, self.design_config.max_stiff_fraction),
        )

    def factors(self, design: Tensor) -> dict[str, Tensor]:
        """Predict the factor matrices as a differentiable map of the design.

        Parameters
        ----------
        design : Tensor
            Design variables in double precision, shape (P,).

        Returns
        -------
        dict[str, Tensor]
            G0, Gx and Gy, each with shape (r, r).
        """
        mask = smooth_mask(design[:-1], self.config, design[-1], self.width)
        image = cell_image(mask, self.config)

        # The mask is rendered in double precision; the network keeps its own
        # precision and device
        images = image.to(next(self.network.parameters()))[None, None]

        # PyTorch types every attribute of a module as a tensor or a module,
        # so the inspection cannot see that operators is a method
        # noinspection PyCallingNonCallable
        predicted = self.network.operators(images)

        return {name: predicted[name][0] for name in ("G0", "Gx", "Gy")}
