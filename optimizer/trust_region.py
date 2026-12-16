"""Trust-region loop of the optimizer, one run from one starting design.

The network is asked for the factors of a design and for their derivatives
in the design variables. Steps are then solved on the local model alone,
and one more pass tests the step they add up to: the design moves only if
its true score rises by a fair share of what the model predicted.

This module contains:
    - optimize
"""

from __future__ import annotations

import logging
import time
from typing import Any

import numpy as np

from surrogate.spectrum import OperatorModel

from .objectives import GapRatio
from .step import solve_step

log = logging.getLogger(__name__)


def optimize(
    surrogate: Any,
    model: OperatorModel,
    objective: GapRatio,
    start: np.ndarray,
    budget: int,
    radius: float,
    *,
    limits: tuple[np.ndarray, np.ndarray] | None = None,
    min_radius: float = 1e-6,
    inner_steps: int = 5,
) -> tuple[np.ndarray, list[dict[str, float]]]:
    """Raise the score of a design by trust-region steps on the local model.

    Between two refreshes of the derivatives, up to inner_steps steps are
    solved on the model alone. The network then tests their sum: the design
    moves if its score gains more than 5% of what the model predicted, and
    the radius follows that ratio.

    Parameters
    ----------
    surrogate : Any
        Network behind the designs: operators(design) returns G0, Gx and
        Gy, each with shape (r, r), and jacobian(design) their derivatives
        in the design variables, each with shape (P, r, r).
    model : OperatorModel
        Local model of H and D at the wave vectors of the run.
    objective : GapRatio
        Objective whose score is raised.
    start : numpy.ndarray
        Design variables the run starts from, shape (P,).
    budget : int
        Most network passes of the run: one for the factors of a design
        and P for their derivatives.
    radius : float
        First radius of the trust region, and the largest it grows back to.
    limits : tuple of numpy.ndarray, optional
        Smallest and largest value of each design variable, each shape (P,),
        infinite where a variable has no limit.
    min_radius : float, default=1e-6
        Radius below which the run stops.
    inner_steps : int, default=5
        Most steps solved on the model between two refreshes.

    Returns
    -------
    numpy.ndarray
        Design with the highest score, shape (P,).
    list[dict[str, float]]
        One row for the start and one per step tested on the network:
        Passes      network passes spent when the score was known
        Time (s)    seconds since the run began
        Score       true score of the design kept
        Radius      radius the step was solved in
        Step        length of the step
        Predicted   score of the model at the step
        Actual      true score at the step

    Raises
    ------
    ValueError
        If inner_steps is below 1, or if start lies outside the limits.
    """
    if inner_steps < 1:
        raise ValueError(
            f"inner_steps must be at least 1; received {inner_steps}."
        )

    if limits is not None:
        outside = np.flatnonzero((start < limits[0]) | (start > limits[1]))
        if outside.size:
            raise ValueError(
                "start must lie inside the limits; design variables "
                f"{outside.tolist()} lie outside."
            )

    began = time.perf_counter()
    n_design = len(start)
    no_step = np.zeros(n_design)
    largest = radius

    design = np.asarray(start, dtype=np.float64)
    operators = surrogate.operators(design)
    jacobian = surrogate.jacobian(design)

    eigenvalues, _ = model.forward(operators, jacobian, no_step)
    score = objective.score(eigenvalues)

    # A score costs the one pass for its factors: the passes for the
    # derivatives follow its row, as they do after an accepted step
    passes = 1
    history: list[dict[str, float]] = [{
        "Passes": passes,
        "Time (s)": time.perf_counter() - began,
        "Score": score,
        "Radius": radius,
        "Step": 0.0,
        "Predicted": score,
        "Actual": score,
    }]
    passes += n_design

    while passes < budget and radius >= min_radius:
        # The limits hold for the design, and the step is taken from it
        margins = (
            None
            if limits is None
            else (limits[0] - design, limits[1] - design)
        )
        step, predicted = _model_step(
            model, operators, jacobian, objective, score, radius, inner_steps,
            margins,
        )

        # No increment raised the score of the model, or the program failed:
        # a smaller region is tried without asking the network
        if not step.any():
            radius *= 0.25
            continue

        trial = surrogate.operators(design + step)
        passes += 1

        # No step is taken from the trial, so the derivatives of the design
        # before it weigh nothing in its eigenvalues
        eigenvalues, _ = model.forward(trial, jacobian, no_step)
        actual = objective.score(eigenvalues)

        ratio = (actual - score) / (predicted - score)
        length = float(np.linalg.norm(step))
        accepted = ratio > 0.05

        if accepted:
            design, operators, score = design + step, trial, actual

        history.append({
            "Passes": passes,
            "Time (s)": time.perf_counter() - began,
            "Score": score,
            "Radius": radius,
            "Step": length,
            "Predicted": predicted,
            "Actual": actual,
        })
        log.info(
            "Passes %5d | Score %.4f | Predicted %.4f | Actual %.4f | "
            "Radius %.2e | Step %.2e",
            passes, score, predicted, actual, radius, length,
        )

        if not accepted:
            radius = 0.25 * min(radius, length)
            continue

        # A refresh is worth its passes only if one more step can be tested
        if passes + n_design >= budget:
            break

        jacobian = surrogate.jacobian(design)
        passes += n_design

        # The region grows only when the step reached its boundary
        if ratio > 0.75 and length > 0.99 * radius:
            radius = min(2.0 * radius, largest)
        elif ratio < 0.25:
            radius *= 0.5

    return design, history


def _model_step(
    model: OperatorModel,
    operators: dict[str, np.ndarray],
    jacobian: dict[str, np.ndarray],
    objective: GapRatio,
    score: float,
    radius: float,
    inner_steps: int,
    limits: tuple[np.ndarray, np.ndarray] | None,
) -> tuple[np.ndarray, float]:
    """Add up increments of the step for as long as the model's score rises.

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
        Objective whose score is raised.
    score : float
        Score of the design, which the model has at no step.
    radius : float
        Radius of the trust region, for the whole step.
    inner_steps : int
        Most increments solved for.
    limits : tuple of numpy.ndarray or None
        Smallest and largest step of each design variable, each shape (P,),
        or None if no variable has a limit.

    Returns
    -------
    numpy.ndarray
        Step with shape (P,), zero if no increment raised the score.
    float
        Score of the model at the step.
    """
    step = np.zeros(len(jacobian["G0"]))

    for _ in range(inner_steps):
        increment = solve_step(
            model, operators, jacobian, objective, step, radius, limits=limits,
        )
        if increment is None:
            break

        eigenvalues, _ = model.forward(operators, jacobian, step + increment)
        reached = objective.score(eigenvalues)

        # Below this gain the tolerance of the solver decides the sign
        if reached <= score + 1e-9 * max(1.0, abs(score)):
            break

        step, score = step + increment, reached

    return step, score
