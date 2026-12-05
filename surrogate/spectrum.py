"""OperatorModel: local model of the latent Bloch operator in a design step.

BlochOperator predicts three real factor matrices G0, Gx and Gy from a
geometry. Here they are linear in the step of the P design variables, and
for each nondimensional wave vector (qx, qy)::

    H = G0 + i*qx*Gx + i*qy*Gy
    D = H^H * H

This module contains:
    - bloch_matrices
    - OperatorModel
"""

from __future__ import annotations

import numpy as np


def bloch_matrices(
    operators: dict[str, np.ndarray],
    wave_vectors: np.ndarray,
) -> np.ndarray:
    """Construct H = G0 + i*qx*Gx + i*qy*Gy for each wave vector.

    Parameters
    ----------
    operators : dict[str, numpy.ndarray]
        G0, Gx and Gy, each with shape (r, r), or their derivatives in the
        design variables, each with shape (P, r, r).
    wave_vectors : numpy.ndarray
        Nondimensional wave vectors, shape (K, 2).

    Returns
    -------
    numpy.ndarray
        H with shape (K, r, r), or its derivatives with shape
        (K, P, r, r), complex.
    """
    # Double precision whatever the network ran in, as BlochOperator
    # converts the matrices before its eigensolver
    g0 = np.asarray(operators["G0"], dtype=np.float64)
    gx = np.asarray(operators["Gx"], dtype=np.float64)
    gy = np.asarray(operators["Gy"], dtype=np.float64)

    # One trailing dimension per factor dimension, so that a stack of
    # derivatives broadcasts against the wave vectors as one factor does
    shape = (-1,) + (1,) * g0.ndim
    qx = wave_vectors[:, 0].reshape(shape)
    qy = wave_vectors[:, 1].reshape(shape)

    return (
        g0
        + 1j * qx * gx
        + 1j * qy * gy
    )


class OperatorModel:
    """Local model of H and D in a step away from one design.

    The factors are linear in the step, so H is linear and D is quadratic
    in it, and D is Hermitian positive semidefinite at every step::

        G(step) = G + sum_p step_p * dG_p,   for G0, Gx and Gy
        D(step) = H(step)^H * H(step)

    The model holds the wave vectors alone, so one serves a whole run: the
    factors and their derivatives are passed with every call.

    Parameters
    ----------
    wave_vectors : numpy.ndarray
        Nondimensional wave vectors, shape (K, 2).

    Raises
    ------
    ValueError
        If wave_vectors is not (K, 2).
    """

    def __init__(self, wave_vectors: np.ndarray) -> None:
        if wave_vectors.ndim != 2 or wave_vectors.shape[-1] != 2:
            raise ValueError(
                "wave_vectors must have shape (K, 2); "
                f"received {tuple(wave_vectors.shape)}."
            )

        self.wave_vectors = np.asarray(wave_vectors, dtype=np.float64)

    def h_at(
        self,
        operators: dict[str, np.ndarray],
        jacobian: dict[str, np.ndarray],
        step: np.ndarray,
    ) -> np.ndarray:
        """Construct the Bloch operator H at one step.

        Parameters
        ----------
        operators : dict[str, numpy.ndarray]
            G0, Gx and Gy at the design, each with shape (r, r).
        jacobian : dict[str, numpy.ndarray]
            Their derivatives in the design variables, each with shape
            (P, r, r).
        step : numpy.ndarray
            Change of the design variables, shape (P,).

        Returns
        -------
        numpy.ndarray
            H with shape (K, r, r), complex.

        Raises
        ------
        ValueError
            If a factor is not (r, r), or if its derivatives are not
            (P, r, r).
        """
        self._validate(operators, jacobian)

        # The step moves the real factors before the wave vectors enter:
        # three contractions over (P, r, r), and none over (K, P, r, r)
        stepped = {
            name: operators[name] + np.tensordot(step, jacobian[name], axes=1)
            for name in ("G0", "Gx", "Gy")
        }

        return bloch_matrices(stepped, self.wave_vectors)

    def h_slope_at(self, jacobian: dict[str, np.ndarray]) -> np.ndarray:
        """Differentiate H in the design variables.

        H is linear in the step, so its derivatives are the same at every
        step and none is passed.

        Parameters
        ----------
        jacobian : dict[str, numpy.ndarray]
            Derivatives of G0, Gx and Gy in the design variables, each with
            shape (P, r, r).

        Returns
        -------
        numpy.ndarray
            Derivatives of H with shape (K, P, r, r), complex.

        Raises
        ------
        ValueError
            If the derivatives of a factor are not (P, r, r).
        """
        for name in ("G0", "Gx", "Gy"):
            derivatives = tuple(jacobian[name].shape)

            # The design variables lead: forward-mode differentiation returns
            # (r, r, P), which would broadcast as r derivatives instead
            if len(derivatives) != 3 or derivatives[1] != derivatives[2]:
                raise ValueError(
                    f"The derivatives of {name} must have shape (P, r, r); "
                    f"received {derivatives}."
                )

        return bloch_matrices(jacobian, self.wave_vectors)

    def d_at(
        self,
        operators: dict[str, np.ndarray],
        jacobian: dict[str, np.ndarray],
        step: np.ndarray,
    ) -> np.ndarray:
        """Construct the Hermitian PSD operator D at one step.

        Parameters
        ----------
        operators : dict[str, numpy.ndarray]
            G0, Gx and Gy at the design, each with shape (r, r).
        jacobian : dict[str, numpy.ndarray]
            Their derivatives in the design variables, each with shape
            (P, r, r).
        step : numpy.ndarray
            Change of the design variables, shape (P,).

        Returns
        -------
        numpy.ndarray
            D with shape (K, r, r), complex Hermitian PSD.
        """
        h_operator = self.h_at(operators, jacobian, step)

        return h_operator.conj().mT @ h_operator

    def d_slope_at(
        self,
        operators: dict[str, np.ndarray],
        jacobian: dict[str, np.ndarray],
        step: np.ndarray,
    ) -> np.ndarray:
        """Differentiate D in the design variables at one step.

        Parameters
        ----------
        operators : dict[str, numpy.ndarray]
            G0, Gx and Gy at the design, each with shape (r, r).
        jacobian : dict[str, numpy.ndarray]
            Their derivatives in the design variables, each with shape
            (P, r, r).
        step : numpy.ndarray
            Change of the design variables, shape (P,).

        Returns
        -------
        numpy.ndarray
            Derivatives of D with shape (K, P, r, r), complex Hermitian.
        """
        h_operator = self.h_at(operators, jacobian, step)
        h_slope = self.h_slope_at(jacobian)

        # The two terms of the product rule are adjoints of each other
        product = h_operator.conj().mT[:, None] @ h_slope

        return product + product.conj().mT

    def forward(
        self,
        operators: dict[str, np.ndarray],
        jacobian: dict[str, np.ndarray],
        step: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Solve the eigenvalue problem of D at one step.

        Parameters
        ----------
        operators : dict[str, numpy.ndarray]
            G0, Gx and Gy at the design, each with shape (r, r).
        jacobian : dict[str, numpy.ndarray]
            Their derivatives in the design variables, each with shape
            (P, r, r).
        step : numpy.ndarray
            Change of the design variables, shape (P,).

        Returns
        -------
        numpy.ndarray
            Eigenvalues with shape (K, r), every band and not the lowest
            alone.
        numpy.ndarray
            Eigenvectors with shape (K, r, r), complex, one per column.
        """
        d_operator = self.d_at(operators, jacobian, step)
        eigenvalues, eigenvectors = np.linalg.eigh(d_operator)

        # D is positive semidefinite at every step, so the clamp removes
        # rounding alone, as it does in BlochOperator
        return np.clip(eigenvalues, 0.0, None), eigenvectors

    @staticmethod
    def _validate(
        operators: dict[str, np.ndarray],
        jacobian: dict[str, np.ndarray],
    ) -> None:
        """Reject factors that are not square, or derivatives of another shape.

        Parameters
        ----------
        operators : dict[str, numpy.ndarray]
            G0, Gx and Gy, each expected with shape (r, r).
        jacobian : dict[str, numpy.ndarray]
            Their derivatives, each expected with shape (P, r, r).

        Raises
        ------
        ValueError
            If a factor is not (r, r), or if its derivatives are not
            (P, r, r).
        """
        for name in ("G0", "Gx", "Gy"):
            factor = tuple(operators[name].shape)
            derivatives = tuple(jacobian[name].shape)

            if len(factor) != 2 or factor[0] != factor[1]:
                raise ValueError(
                    f"{name} must have shape (r, r); received {factor}."
                )

            # The design variables lead: forward-mode differentiation returns
            # (r, r, P), which would be contracted over r instead
            if len(derivatives) != 3 or derivatives[1:] != factor:
                raise ValueError(
                    f"The derivatives of {name} must have shape (P, r, r) "
                    f"with r = {factor[0]}; received {derivatives}."
                )
