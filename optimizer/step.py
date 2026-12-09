"""Trust-region step of the optimizer, as cone programs with growing clusters.

Each window of the objective bounds one band at one wave vector, through
the eigenvectors of a cluster of bands. Every window starts with the one
band next to its bound, and the program is solved again with larger
clusters for the windows that the model's eigenvalues break.

This module contains:
    - solve_step
"""

from __future__ import annotations

import numpy as np

from surrogate.spectrum import OperatorModel, bloch_matrices

from .cones import Cone, Window, ball_cone, ceiling_cone, floor_cone, solve_ratio
from .objectives import GapRatio


def solve_step(
    model: OperatorModel,
    operators: dict[str, np.ndarray],
    jacobian: dict[str, np.ndarray],
    objective: GapRatio,
    step: np.ndarray,
    radius: float,
    *,
    generation_rounds: int = 8,
    tolerance: float = 1e-6,
) -> np.ndarray | None:
    """Solve for the best change of one step inside the trust region.

    Every window starts with the one band next to its bound. A window that
    the model's eigenvalues break at the proposed step has its cluster
    doubled, up to every band on its side, and the program is solved again.

    Parameters
    ----------
    model : OperatorModel
        Local model of H and D at the wave vectors of the run.
    operators : dict[str, numpy.ndarray]
        G0, Gx and Gy at the design, each with shape (r, r).
    jacobian : dict[str, numpy.ndarray]
        Their derivatives in the design variables, each with shape
        (P, r, r).
    objective : GapRatio
        Objective that sets the windows, the ratio to minimize and its own
        cones.
    step : numpy.ndarray
        Step already taken on the model, shape (P,).
    radius : float
        Radius of the trust region, for the step and its change together.
    generation_rounds : int, default=8
        Most programs solved while the clusters grow.
    tolerance : float, default=1e-6
        Relative excess over a bound that makes a cluster grow.

    Returns
    -------
    numpy.ndarray or None
        Change of the step with shape (P,), or None if the program has no
        solution.

    Raises
    ------
    ValueError
        If generation_rounds is below 1.
    """
    if generation_rounds < 1:
        raise ValueError(
            "generation_rounds must be at least 1; "
            f"received {generation_rounds}."
        )

    h_operator = model.h_at(operators, jacobian, step)
    h_slope = bloch_matrices(jacobian, model.wave_vectors)
    eigenvalues, eigenvectors = model.forward(operators, jacobian, step)

    n_design = len(step)
    windows = objective.windows(eigenvalues)

    # Neither part of the ratio weighs the change of the step
    cost = np.concatenate([np.zeros(n_design), objective.cost()])
    normalizer = np.concatenate([np.zeros(n_design), objective.normalizer()])

    # The objective writes its own cones on the auxiliary variables alone
    fixed = [ball_cone(step, radius, len(cost) - n_design)] + [
        Cone(
            cone.kind,
            np.pad(cone.coefficients, ((0, 0), (n_design, 0))),
            cone.constants,
        )
        for cone in objective.cones(eigenvalues)
    ]
    sizes = np.ones(len(windows), dtype=int)

    for _ in range(generation_rounds):
        cones = fixed + [
            _window_cone(window, size, h_operator, h_slope, eigenvectors)
            for window, size in zip(windows, sizes)
        ]
        solution = solve_ratio(cones, cost, normalizer)
        if solution is None:
            return None

        change, auxiliary = solution[:n_design], solution[n_design:]
        reached, _ = model.forward(operators, jacobian, step + change)

        grown = _grow(windows, sizes, reached, auxiliary, tolerance)
        if np.array_equal(grown, sizes):
            break
        sizes = grown

    # Windows still broken after the last round are left to the trust
    # region, which tests the step on the network
    return change


def _window_cone(
    window: Window,
    size: int,
    h_operator: np.ndarray,
    h_slope: np.ndarray,
    eigenvectors: np.ndarray,
) -> Cone:
    """Construct the cone of one window for a cluster of a given size.

    Parameters
    ----------
    window : Window
        Ceiling or floor on one band at one wave vector.
    size : int
        Number of bands in the cluster.
    h_operator : numpy.ndarray
        H at the step, shape (K, r, r).
    h_slope : numpy.ndarray
        Derivatives of H in the design variables, shape (K, P, r, r).
    eigenvectors : numpy.ndarray
        Eigenvectors of D at the step, shape (K, r, r).

    Returns
    -------
    Cone
        Cone of the cluster: the bands just below a ceiling, or just above a
        floor.
    """
    position = window.wave_vector

    if window.side == "ceiling":
        bands = slice(window.band - size + 1, window.band + 1)

        return ceiling_cone(
            h_operator[position], h_slope[position],
            eigenvectors[position][:, bands], window,
        )

    bands = slice(window.band, window.band + size)

    return floor_cone(
        h_operator[position], h_slope[position],
        eigenvectors[position][:, bands], window,
    )


def _grow(
    windows: list[Window],
    sizes: np.ndarray,
    eigenvalues: np.ndarray,
    auxiliary: np.ndarray,
    tolerance: float,
) -> np.ndarray:
    """Double the cluster of every window that a proposed step breaks.

    Parameters
    ----------
    windows : list of Window
        Windows of the program.
    sizes : numpy.ndarray
        Cluster size of each window, shape (n_windows,).
    eigenvalues : numpy.ndarray
        Eigenvalues of the model at the proposed step, shape (K, r).
    auxiliary : numpy.ndarray
        Auxiliary variables of the solution, shape (n_auxiliary,).
    tolerance : float
        Relative excess over a bound that makes a cluster grow.

    Returns
    -------
    numpy.ndarray
        New cluster sizes, shape (n_windows,). A cluster with every band on
        its side is certified and stays as it is.
    """
    grown = sizes.copy()

    for position, window in enumerate(windows):
        bound = window.constant + window.coefficients @ auxiliary
        excess = eigenvalues[window.wave_vector, window.band] - bound
        largest = eigenvalues.shape[1] - window.band

        if window.side == "ceiling":
            largest = window.band + 1
        else:
            excess = -excess

        if excess > tolerance * max(1.0, abs(bound)):
            grown[position] = min(largest, 2 * sizes[position])

    return grown
