"""Cone programs of the optimizer: the blocks, their builders and the solvers.

A block states that constants - coefficients @ x lies in a cone. The
variables are the increment of the step, then the objective's auxiliary ones.
A window is one bound on one band, and a builder writes it as a block. For
the model D = H^H * H a ceiling is exact, a second-order cone for one band
and a Schur block for a cluster of bands, and a floor uses the tangent of
D. A ratio of two linear functions is made linear by the homogenization of
Men et al. (2010), and Clarabel solves the program.

This module contains:
    - Cone
    - Window
    - ball_cone
    - box_cone
    - ceiling_cone
    - floor_cone
    - solve_cones
    - solve_ratio
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import clarabel
import numpy as np
from scipy import sparse


@dataclass(frozen=True)
class Cone:
    """One block of a cone program: constants - coefficients @ x lies in a cone.

    Attributes
    ----------
    kind : {"zero", "nonnegative", "second_order", "psd"}
        Cone the block lies in. A "zero" block holds equalities, and a "psd"
        block is the triangle of a real symmetric matrix, in Clarabel's
        order.
    coefficients : numpy.ndarray
        Weights of the variables, shape (n_rows, n_variables).
    constants : numpy.ndarray
        Constant terms, shape (n_rows,).
    """

    kind: str
    coefficients: np.ndarray
    constants: np.ndarray

    def __post_init__(self) -> None:
        """Reject a kind that Clarabel is given no cone for."""
        kinds = ("zero", "nonnegative", "second_order", "psd")

        if self.kind not in kinds:
            raise ValueError(
                f'kind must be one of {", ".join(kinds)}; '
                f'received "{self.kind}".'
            )


@dataclass(frozen=True)
class Window:
    """One bound on one band at one wave vector.

    The bound is constant + coefficients @ auxiliary, affine in the auxiliary
    variables of the objective.

    Attributes
    ----------
    wave_vector : int
        Position of the wave vector among those of the model.
    band : int
        Band the bound acts on, counted from zero.
    side : {"ceiling", "floor"}
        Whether the band stays below the bound or above it.
    constant : float
        Part of the bound that no auxiliary variable moves.
    coefficients : numpy.ndarray
        Weights of the auxiliary variables in the bound, shape
        (n_auxiliary,).
    """

    wave_vector: int
    band: int
    side: str
    constant: float
    coefficients: np.ndarray


def ball_cone(step: np.ndarray, radius: float, n_auxiliary: int) -> Cone:
    """Keep the step and its increment inside the trust region.

    Parameters
    ----------
    step : numpy.ndarray
        Step the increment is added to, shape (P,).
    radius : float
        Radius of the trust region.
    n_auxiliary : int
        Number of auxiliary variables of the objective.

    Returns
    -------
    Cone
        Second-order cone |step + increment| <= radius.
    """
    n_design = len(step)
    coefficients = np.zeros((n_design + 1, n_design + n_auxiliary))
    coefficients[1:, :n_design] = -np.eye(n_design)

    return Cone("second_order", coefficients, np.concatenate([[radius], step]))


def box_cone(
    step: np.ndarray,
    lower: np.ndarray,
    upper: np.ndarray,
    n_auxiliary: int,
) -> Cone:
    """Keep the step and its increment between limits on single design variables.

    Parameters
    ----------
    step : numpy.ndarray
        Step the increment is added to, shape (P,).
    lower, upper : numpy.ndarray
        Smallest and largest step of each design variable, shape (P,),
        infinite where a variable has no limit.
    n_auxiliary : int
        Number of auxiliary variables of the objective.

    Returns
    -------
    Cone
        Rows upper - step - increment >= 0 and step + increment - lower >= 0,
        one for each finite limit.
    """
    identity = np.eye(len(step), len(step) + n_auxiliary)
    coefficients = np.concatenate([identity, -identity])
    constants = np.concatenate([upper - step, step - lower])
    finite = np.isfinite(constants)

    return Cone("nonnegative", coefficients[finite], constants[finite])


def ceiling_cone(
    h_operator: np.ndarray,
    h_slope: np.ndarray,
    subspace: np.ndarray,
    window: Window,
) -> Cone:
    """Hold a cluster of bands below the bound of a window.

    With K = H * U, linear in the increment, the cluster is below the bound when
    K^H * K <= bound * I. This is exact for the model D = H^H * H.

    Parameters
    ----------
    h_operator : numpy.ndarray
        H at the step, for the wave vector of the window, shape (r, r).
    h_slope : numpy.ndarray
        Derivatives of H in the design variables there, shape (P, r, r).
    subspace : numpy.ndarray
        Eigenvectors U of the cluster, one per column, shape (r, m).
    window : Window
        Ceiling that sets the bound.

    Returns
    -------
    Cone
        Second-order cone for one band, Schur block for a cluster.
    """
    n_design, n_auxiliary = len(h_slope), len(window.coefficients)
    operator_dim, size = subspace.shape
    projected = h_operator @ subspace
    projected_slope = h_slope @ subspace

    if size == 1:
        # |K|^2 <= bound as the cone (bound + 1, 2 Re K, 2 Im K, bound - 1)
        coefficients = np.zeros((2 * operator_dim + 2, n_design + n_auxiliary))
        coefficients[[0, -1], n_design:] = -window.coefficients
        coefficients[1:-1, :n_design] = -2.0 * np.concatenate(
            [projected_slope.real, projected_slope.imag],
            axis=1,
        )[:, :, 0].T
        constants = np.concatenate([
            [window.constant + 1.0],
            2.0 * projected.real[:, 0],
            2.0 * projected.imag[:, 0],
            [window.constant - 1.0],
        ])

        return Cone("second_order", coefficients, constants)

    # Schur complement: K^H K <= bound I exactly when the block matrix
    # [[bound I, K^H], [K, I]] is positive semidefinite
    order = size + operator_dim
    corner = np.zeros((order, order))
    corner[:size, :size] = np.eye(size)

    constant = (window.constant * corner).astype(complex)
    constant[size:, size:] = np.eye(operator_dim)
    constant[size:, :size] = projected
    constant[:size, size:] = projected.conj().T

    step_matrices = np.zeros((n_design, order, order), dtype=complex)
    step_matrices[:, size:, :size] = projected_slope
    step_matrices[:, :size, size:] = projected_slope.conj().mT

    return _psd_cone(constant, step_matrices, corner, window.coefficients)


def floor_cone(
    h_operator: np.ndarray,
    h_slope: np.ndarray,
    subspace: np.ndarray,
    window: Window,
) -> Cone:
    """Hold a cluster of bands above the bound of a window.

    With J = H * U, the product J^H * J lies above its tangent in the increment,
    so the tangent above the bound keeps the cluster above it. The bound is
    conservative for the model D = H^H * H.

    Parameters
    ----------
    h_operator : numpy.ndarray
        H at the step, for the wave vector of the window, shape (r, r).
    h_slope : numpy.ndarray
        Derivatives of H in the design variables there, shape (P, r, r).
    subspace : numpy.ndarray
        Eigenvectors U of the cluster, one per column, shape (r, m).
    window : Window
        Floor that sets the bound.

    Returns
    -------
    Cone
        One inequality for one band, PSD block for a cluster.
    """
    size = subspace.shape[1]
    projected = h_operator @ subspace
    cross = projected.conj().T @ (h_slope @ subspace)
    tangent = projected.conj().T @ projected
    tangent_slope = cross + cross.conj().mT

    if size == 1:
        coefficients = np.concatenate([
            -tangent_slope[:, 0, 0].real,
            window.coefficients,
        ])
        constant = tangent[0, 0].real - window.constant

        return Cone("nonnegative", coefficients[None], np.array([constant]))

    return _psd_cone(
        tangent - window.constant * np.eye(size),
        tangent_slope,
        -np.eye(size),
        window.coefficients,
    )


def solve_cones(cones: list[Cone], cost: np.ndarray) -> np.ndarray | None:
    """Minimize a linear cost over the blocks of a cone program.

    Parameters
    ----------
    cones : list of Cone
        Blocks of the program, all over the same variables.
    cost : numpy.ndarray
        Weights of the variables in the cost, shape (n_variables,).

    Returns
    -------
    numpy.ndarray or None
        Solution with shape (n_variables,), or None if Clarabel reaches
        none.
    """
    settings = clarabel.DefaultSettings()
    settings.verbose = False

    # Clarabel's default factorization runs one thread per core, which costs
    # far more than it saves on a program this small
    settings.direct_solve_method = "qdldl"

    solver = clarabel.DefaultSolver(
        sparse.csc_matrix((len(cost), len(cost))),
        cost,
        sparse.csc_matrix(np.concatenate([cone.coefficients for cone in cones])),
        np.concatenate([cone.constants for cone in cones]),
        [_clarabel_cone(cone) for cone in cones],
        settings,
    )
    solution = solver.solve()

    # A solution at reduced accuracy is kept: the trust region tests every
    # step on the network before it accepts one
    solved = (clarabel.SolverStatus.Solved, clarabel.SolverStatus.AlmostSolved)
    if solution.status not in solved:
        return None

    return np.array(solution.x)


def solve_ratio(
    cones: list[Cone],
    numerator: np.ndarray,
    denominator: np.ndarray,
) -> np.ndarray | None:
    """Minimize a ratio of two linear functions over the blocks of a cone program.

    With scale = 1 / (denominator of x) and y = scale * x, the ratio is the
    numerator of y, and the program is linear in y and the scale::

        minimize    numerator @ y
        subject to  constants * scale - coefficients @ y in each cone
                    denominator of (y, scale) = 1,  scale >= 0

    Parameters
    ----------
    cones : list of Cone
        Blocks of the program, all over the same variables x.
    numerator : numpy.ndarray
        Weights of the variables in the numerator, shape (n_variables,).
    denominator : numpy.ndarray
        Weights of the variables in the denominator, then its constant
        term, shape (n_variables + 1,).

    Returns
    -------
    numpy.ndarray or None
        Solution x with shape (n_variables,), or None if Clarabel reaches
        none or the scale is zero.
    """
    # A cone is unchanged by a positive factor, so a block holds for x
    # exactly when it holds for y with its constants times the scale
    scaled = [
        Cone(
            cone.kind,
            np.column_stack([cone.coefficients, -cone.constants]),
            np.zeros(len(cone.constants)),
        )
        for cone in cones
    ]
    unit_denominator = Cone("zero", denominator[None], np.ones(1))

    scale_row = np.zeros((1, len(denominator)))
    scale_row[0, -1] = -1.0
    positive_scale = Cone("nonnegative", scale_row, np.zeros(1))

    solution = solve_cones(
        scaled + [unit_denominator, positive_scale],
        np.append(numerator, 0.0),
    )
    if solution is None:
        return None

    # At a scale of zero the solution is a direction, and no point x
    scale = solution[-1]
    if scale <= 1e-9:
        return None

    return solution[:-1] / scale


def _psd_cone(
    constant: np.ndarray,
    step_matrices: np.ndarray,
    bound_matrix: np.ndarray,
    bound_coefficients: np.ndarray,
) -> Cone:
    """Write a Hermitian matrix inequality as one real PSD block.

    The matrix kept positive semidefinite is constant
    + sum_p increment_p * step_matrices_p + bound * bound_matrix, where bound
    is bound_coefficients @ auxiliary.

    Parameters
    ----------
    constant : numpy.ndarray
        Hermitian matrix at no increment and no bound, shape (n, n).
    step_matrices : numpy.ndarray
        Hermitian matrix of each design variable, shape (P, n, n).
    bound_matrix : numpy.ndarray
        Hermitian matrix the bound multiplies, shape (n, n).
    bound_coefficients : numpy.ndarray
        Weights of the auxiliary variables in the bound, shape
        (n_auxiliary,).

    Returns
    -------
    Cone
        PSD block of order 2 * n.
    """
    coefficients = -np.concatenate(
        [
            _triangle(step_matrices).T,
            np.outer(_triangle(bound_matrix), bound_coefficients),
        ],
        axis=1,
    )

    return Cone("psd", coefficients, _triangle(constant))


def _triangle(matrices: np.ndarray) -> np.ndarray:
    """Vectorize Hermitian matrices as Clarabel reads a real PSD block.

    Parameters
    ----------
    matrices : numpy.ndarray
        Hermitian matrices, shape (..., n, n).

    Returns
    -------
    numpy.ndarray
        Scaled triangles of their real forms, shape (..., n * (2 * n + 1)).
    """
    # A Hermitian matrix and its real form [[Re, -Im], [Im, Re]] share their
    # eigenvalues, so one is positive semidefinite when the other is
    real_form = np.concatenate(
        [
            np.concatenate([matrices.real, -matrices.imag], axis=-1),
            np.concatenate([matrices.imag, matrices.real], axis=-1),
        ],
        axis=-2,
    )

    # Clarabel reads the upper triangle column by column, which for a
    # symmetric matrix is the lower triangle row by row
    rows, columns = np.tril_indices(real_form.shape[-1])
    scale = np.where(rows == columns, 1.0, np.sqrt(2.0))

    return real_form[..., rows, columns] * scale


def _clarabel_cone(cone: Cone) -> object:
    """Construct the Clarabel cone of one block.

    Parameters
    ----------
    cone : Cone
        Block of a cone program.

    Returns
    -------
    object
        Clarabel cone of the block's kind and size.
    """
    n_rows = len(cone.constants)

    if cone.kind == "zero":
        return clarabel.ZeroConeT(n_rows)

    if cone.kind == "nonnegative":
        return clarabel.NonnegativeConeT(n_rows)

    if cone.kind == "second_order":
        return clarabel.SecondOrderConeT(n_rows)

    # A PSD block of order n holds the n * (n + 1) / 2 entries of a triangle
    return clarabel.PSDTriangleConeT((math.isqrt(8 * n_rows + 1) - 1) // 2)
