"""Objectives of the optimizer: the true score and the windows that raise it.

An objective scores the eigenvalues of a design and states its step problem:
windows on single bands, a ratio of two linear functions to minimize and
cones on its auxiliary variables. The band-gap forms follow Men et al.; t_l
and t_u are the eigenvalues at the lower and the upper edge of the gap.

This module contains:
    - Window
    - GapRatio
    - GapAround
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .sdp_step import Cone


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


class GapRatio:
    """Band gap between two neighbouring bands, relative to its mid-gap.

    The auxiliary variables are t_l and t_u. The step minimizes the ratio
    (t_l - t_u) / (t_l + t_u), which falls exactly when the gap-to-midgap
    ratio of the frequencies grows.

    Parameters
    ----------
    n_lower : int
        Number of bands below the gap.

    Raises
    ------
    ValueError
        If n_lower is below 1.
    """

    def __init__(self, n_lower: int) -> None:
        if n_lower < 1:
            raise ValueError(
                f"n_lower must be at least 1; received {n_lower}."
            )

        self.n_lower = n_lower

    def score(self, eigenvalues: np.ndarray) -> float:
        """Compute the gap-to-midgap ratio over every wave vector.

        Parameters
        ----------
        eigenvalues : numpy.ndarray
            Eigenvalues as OperatorModel.forward returns them, shape (K, r).

        Returns
        -------
        float
            Width of the gap in percent of its mid-gap frequency, negative
            if the bands overlap.
        """
        frequencies = np.sqrt(eigenvalues)
        top = frequencies[:, :self.n_lower].max()
        bottom = frequencies[:, self.n_lower:].min()

        return 100.0 * (bottom - top) / (0.5 * (bottom + top))

    def windows(self, eigenvalues: np.ndarray) -> list[Window]:
        """Bound the two bands at the gap, at every wave vector.

        Parameters
        ----------
        eigenvalues : numpy.ndarray
            Eigenvalues of the model at the step, shape (K, r).

        Returns
        -------
        list of Window
            A ceiling t_l on the band below the gap and a floor t_u on the
            band above it, for each wave vector.
        """
        # t_l and t_u lead the auxiliary variables, whatever follows them
        lower_edge, upper_edge = np.eye(len(self.cost()))[:2]

        return [
            window
            for position in range(len(eigenvalues))
            for window in (
                Window(position, self.n_lower - 1, "ceiling", 0.0, lower_edge),
                Window(position, self.n_lower, "floor", 0.0, upper_edge),
            )
        ]

    def cones(self, eigenvalues: np.ndarray) -> list[Cone]:
        """State the cones on the auxiliary variables.

        Parameters
        ----------
        eigenvalues : numpy.ndarray
            Eigenvalues of the model at the step, shape (K, r).

        Returns
        -------
        list of Cone
            No cone: the windows alone bound t_l and t_u.
        """
        return []

    def cost(self) -> np.ndarray:
        """State the numerator of the ratio the step minimizes.

        Returns
        -------
        numpy.ndarray
            Weights of t_l and t_u, shape (2,).
        """
        return np.array([1.0, -1.0])

    def denominator(self) -> np.ndarray:
        """State the denominator of the ratio the step minimizes.

        Returns
        -------
        numpy.ndarray
            Weights of t_l and t_u, then the constant term, shape (3,).
        """
        return np.array([1.0, 1.0, 0.0])


class GapAround(GapRatio):
    """Band gap around a fixed frequency, relative to that frequency.

    The auxiliary variables are t_l, t_u and the half-width s, a fraction of
    the frequency. The step maximizes s, a ratio with the denominator 1.

    Parameters
    ----------
    n_lower : int
        Number of bands below the gap.
    target_frequency : float
        Frequency the gap is centred on, in the units of the square roots of
        the eigenvalues.

    Raises
    ------
    ValueError
        If n_lower is below 1, or if target_frequency is not positive.
    """

    def __init__(self, n_lower: int, target_frequency: float) -> None:
        super().__init__(n_lower)

        if target_frequency <= 0:
            raise ValueError(
                "target_frequency must be positive; "
                f"received {target_frequency}."
            )

        self.target_frequency = target_frequency

    def score(self, eigenvalues: np.ndarray) -> float:
        """Compute the half-width of the gap around the target frequency.

        Parameters
        ----------
        eigenvalues : numpy.ndarray
            Eigenvalues as OperatorModel.forward returns them, shape (K, r).

        Returns
        -------
        float
            Smaller of the two distances from the target frequency to the
            gap edges, in percent of that frequency.
        """
        frequencies = np.sqrt(eigenvalues)
        top = frequencies[:, :self.n_lower].max()
        bottom = frequencies[:, self.n_lower:].min()
        target = self.target_frequency

        return 100.0 * min(bottom - target, target - top) / target

    def cones(self, eigenvalues: np.ndarray) -> list[Cone]:
        """State the cones on the auxiliary variables.

        Parameters
        ----------
        eigenvalues : numpy.ndarray
            Eigenvalues of the model at the step, shape (K, r).

        Returns
        -------
        list of Cone
            Second-order cone for the upper edge and one inequality for the
            lower edge.
        """
        target = self.target_frequency
        root = np.sqrt(self._lower_edge(eigenvalues))

        # sqrt(t_u) >= f (1 + s), exact as t_u >= f^2 (1 + s)^2, which is
        # the cone (t_u + 1, 2 f (1 + s), t_u - 1)
        upper = Cone(
            "second_order",
            np.array([
                [0.0, -1.0, 0.0],
                [0.0, 0.0, -2.0 * target],
                [0.0, -1.0, 0.0],
            ]),
            np.array([1.0, 2.0 * target, -1.0]),
        )

        # sqrt(t_l) <= f (1 - s) through the tangent of the root at the
        # current edge, which lies above the root
        lower = Cone(
            "nonnegative",
            np.array([[0.5 / root, 0.0, target]]),
            np.array([target - 0.5 * root]),
        )

        return [upper, lower]

    def cost(self) -> np.ndarray:
        """State the numerator of the ratio the step minimizes.

        Returns
        -------
        numpy.ndarray
            Weights of t_l, t_u and s, shape (3,).
        """
        return np.array([0.0, 0.0, -1.0])

    def denominator(self) -> np.ndarray:
        """State the denominator of the ratio the step minimizes.

        Returns
        -------
        numpy.ndarray
            Weights of t_l, t_u and s, then the constant term, shape (4,).
        """
        return np.array([0.0, 0.0, 0.0, 1.0])

    def _lower_edge(self, eigenvalues: np.ndarray) -> float:
        """Read the eigenvalue at the lower edge of the gap.

        Parameters
        ----------
        eigenvalues : numpy.ndarray
            Eigenvalues of the model at the step, shape (K, r).

        Returns
        -------
        float
            Largest eigenvalue below the gap, kept above zero.
        """
        # The tangent of the root is taken at this edge and divides by it
        return max(eigenvalues[:, :self.n_lower].max(), 1e-12)
