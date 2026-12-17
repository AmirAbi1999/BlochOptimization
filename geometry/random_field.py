"""Generation of p4mm unit cells from a periodic Gaussian random field.

The field is the cosine expansion of a periodic Gaussian process. One
coefficient serves the orders (m, n) and (n, m) of its even terms, so every
cell has p4mm symmetry. The stiff houses are those where the field exceeds
the level that leaves the target share of them. Grid rows run along y.

This module contains:
    - spectral_weights
    - random_field
    - threshold_for_fraction
    - hard_mask
    - smooth_mask
    - cell_image
"""

from __future__ import annotations

import numpy as np
import torch
from scipy import special
from torch import Tensor

from config import GeneratorConfig


def spectral_weights(config: GeneratorConfig) -> Tensor:
    """Return the amplitude of each cosine term, zero for the constant term.

    Parameters
    ----------
    config : GeneratorConfig
        Generator whose kernel sets the amplitudes.

    Returns
    -------
    Tensor
        Amplitudes w_mn, shape (n_modes + 1, n_modes + 1), indexed by the x
        order and the y order.
    """
    orders = np.arange(config.n_modes + 1)

    # Jacobi-Anger expansion of the kernel, with k = 1 / l^2:
    # c_0 = exp(-k) I_0(k) and c_m = 2 exp(-k) I_m(k)
    variances = (
        np.where(orders == 0, 1.0, 2.0)
        * special.ive(orders, config.length_scale ** -2)
    )
    weights = np.sqrt(np.outer(variances, variances))
    weights[0, 0] = 0.0  # the threshold absorbs the constant term

    return torch.from_numpy(weights)


def random_field(coefficients: Tensor, config: GeneratorConfig) -> Tensor:
    """Evaluate the field of one cell at the house centres.

    Parameters
    ----------
    coefficients : Tensor
        Coefficients xi_mn of the terms with m <= n, without the constant
        one, shape (n_coefficients,), in row-major (m, n) order.
    config : GeneratorConfig
        Generator the cell belongs to.

    Returns
    -------
    Tensor
        Field phi, shape (n_houses, n_houses).

    Raises
    ------
    ValueError
        If coefficients does not hold one value per pair of orders.
    """
    if coefficients.shape != (config.n_coefficients,):
        raise ValueError(
            f"coefficients must hold {config.n_coefficients} values; received "
            f"shape {tuple(coefficients.shape)}."
        )

    dtype = coefficients.dtype
    n_orders = config.n_modes + 1
    centres = (
        (torch.arange(config.n_houses // 2, dtype=dtype) + 0.5)
        / config.n_houses
    )
    cosines = torch.cos(
        2 * torch.pi * torch.outer(torch.arange(n_orders, dtype=dtype), centres)
    )

    # Place of each pair of orders in the coefficients, after a leading zero
    # for the constant term: (m, n) and (n, m) read the same one
    rows, columns = torch.triu_indices(n_orders, n_orders)
    places = torch.zeros(n_orders, n_orders, dtype=torch.long)
    places[rows, columns] = torch.arange(len(rows))
    places = places + places.triu(1).T

    amplitudes = torch.cat([coefficients.new_zeros(1), coefficients])[places]
    weighted = amplitudes * spectral_weights(config).to(dtype)
    quadrant = cosines.mT @ weighted @ cosines

    # Averaged and mirrored rather than evaluated: rounding differs between
    # the images of a house, and the threshold would turn that into
    # asymmetric cells
    quadrant = 0.5 * (quadrant + quadrant.mT)
    half = torch.cat([quadrant, quadrant.flip(1)], dim=1)

    return torch.cat([half, half.flip(0)], dim=0)


def threshold_for_fraction(field: Tensor, stiff_fraction: float | Tensor) -> Tensor:
    """Return the level above which the given share of the houses lies.

    Parameters
    ----------
    field : Tensor
        Field of one cell, shape (n_houses, n_houses).
    stiff_fraction : float or Tensor
        Share of the cell that is the stiff phase.

    Returns
    -------
    Tensor
        Threshold level tau, a scalar.

    Raises
    ------
    ValueError
        If stiff_fraction is outside (0, 1).
    """
    if not 0.0 < stiff_fraction < 1.0:
        raise ValueError(
            f"stiff_fraction must lie in (0, 1); received {stiff_fraction}."
        )

    return torch.quantile(field.flatten(), 1.0 - stiff_fraction)


def hard_mask(
    coefficients: Tensor,
    config: GeneratorConfig,
    stiff_fraction: float,
) -> Tensor:
    """Render one cell of two phases.

    Parameters
    ----------
    coefficients : Tensor
        Field coefficients, shape (n_coefficients,).
    config : GeneratorConfig
        Generator the cell belongs to.
    stiff_fraction : float
        Share of the cell that is the stiff phase.

    Returns
    -------
    Tensor
        True where a house is the stiff phase, shape (n_houses, n_houses).
    """
    field = random_field(coefficients, config)

    return field > threshold_for_fraction(field, stiff_fraction)


def smooth_mask(
    coefficients: Tensor,
    config: GeneratorConfig,
    stiff_fraction: float | Tensor,
    width: float,
) -> Tensor:
    """Render one cell whose phase boundary is a smooth ramp.

    The level of the ramp is the one at which the stiff shares of the houses
    average to stiff_fraction, so the mask is smooth in the coefficients and
    in the fraction.

    Parameters
    ----------
    coefficients : Tensor
        Field coefficients, shape (n_coefficients,).
    config : GeneratorConfig
        Generator the cell belongs to.
    stiff_fraction : float or Tensor
        Share of the cell that is the stiff phase.
    width : float
        Width of the ramp from the soft to the stiff phase, in units of the
        field.

    Returns
    -------
    Tensor
        Share of the stiff phase in every house, between 0 and 1, shape
        (n_houses, n_houses).

    Raises
    ------
    ValueError
        If width is not positive.
    """
    if width <= 0.0:
        raise ValueError(f"width must be positive; received {width}.")

    field = random_field(coefficients, config)

    # The level of the hard mask only starts the search: it is read from
    # single houses, so its own slope in the design jumps from house to house
    threshold = threshold_for_fraction(field, stiff_fraction).detach()

    # Newton steps on the level. Four leave the mean share within rounding
    # of the target for widths from 0.001 to 0.2
    for _ in range(4):
        mask = torch.sigmoid((field - threshold) / width)
        excess = mask.mean() - stiff_fraction
        threshold = threshold + width * excess / (mask * (1.0 - mask)).mean()

    return torch.sigmoid((field - threshold) / width)


def cell_image(mask: Tensor, config: GeneratorConfig) -> Tensor:
    """Spread every house of a mask over the pixels it covers in the image.

    Parameters
    ----------
    mask : Tensor
        Mask of one cell, hard or smooth, shape (n_houses, n_houses).
    config : GeneratorConfig
        Generator the cell belongs to.

    Returns
    -------
    Tensor
        Image of the cell that the network reads, shape (n_pixels, n_pixels).
    """
    pixels_per_house = config.n_pixels // config.n_houses

    return (
        mask
        .repeat_interleave(pixels_per_house, dim=0)
        .repeat_interleave(pixels_per_house, dim=1)
    )
