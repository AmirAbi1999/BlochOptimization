"""Surrogate side of the optimizer: the trained network and its local model."""

from .spectrum import OperatorModel, bloch_matrices
from .surrogate import Surrogate

__all__ = [
    "OperatorModel",
    "bloch_matrices",
    "Surrogate",
]
