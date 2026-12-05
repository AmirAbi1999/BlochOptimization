"""Surrogate side of the optimizer: the local model of the Bloch operator."""

from .spectrum import OperatorModel, bloch_matrices

__all__ = [
    "OperatorModel",
    "bloch_matrices",
]
