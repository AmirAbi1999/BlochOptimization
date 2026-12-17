"""Finite-element model of the Bloch waves in a two-phase unit cell.

A cell is a square grid of houses in plane stress. Each house holds one phase
and is meshed with square four-node elements. For a wave vector q, the nodes
on the right and top edges move as their images on the left and bottom edges,
turned by the phase of q, which T(q) states. The band frequencies are the
lowest solutions of::

    T(q)^H K T(q) u = omega^2 T(q)^H M T(q) u

This module contains:
    - BlochFE
    - element_stiffness
    - element_mass
"""

from __future__ import annotations

import gc

import numpy as np
from scipy import sparse
from scipy.sparse.linalg import LinearOperator, eigsh, splu

from config import FEConfig, Material, MaterialConfig


class BlochFE:
    """Finite-element model of the Bloch waves of a two-phase cell.

    Parameters
    ----------
    materials : MaterialConfig
        The two phases of a cell.
    config : FEConfig
        Mesh, cell size and number of bands.
    """

    def __init__(self, materials: MaterialConfig, config: FEConfig) -> None:
        self.config = config
        self.stiffness = {
            "stiff": element_stiffness(materials.stiff),
            "soft": element_stiffness(materials.soft),
        }
        self.mass = {
            "stiff": element_mass(materials.stiff),
            "soft": element_mass(materials.soft),
        }

        # K alone is singular at the zone centre, where the two rigid motions
        # cost no energy. A shift of the size of the lowest eigenvalues, the
        # soft wave speed over the cell size squared, keeps it invertible
        self.shift = -materials.soft.young_modulus / (
            materials.soft.density * config.lattice_constant ** 2
        )

    def bands(self, mask: np.ndarray, wave_vectors: np.ndarray) -> np.ndarray:
        """Return the lowest bands of one cell at each wave vector.

        Parameters
        ----------
        mask : numpy.ndarray
            Boolean mask of the houses, true where the stiff phase is, shape
            (n_houses, n_houses), with the rows along y.
        wave_vectors : numpy.ndarray
            Nondimensional wave vectors, the phase advance across one
            cell, shape (K, 2).

        Returns
        -------
        numpy.ndarray
            Frequencies in Hz, ascending, shape (K, n_bands).

        Raises
        ------
        ValueError
            If mask is not a square boolean grid.
        """
        if mask.ndim != 2 or mask.shape[0] != mask.shape[1] or mask.dtype != bool:
            raise ValueError(
                "mask must be a square boolean grid; received shape "
                f"{mask.shape} and dtype {mask.dtype}."
            )

        n_elements = mask.shape[0] * self.config.elements_per_house
        stiffness, mass = self._assemble(mask)

        frequencies = []
        for wave_vector in wave_vectors:
            reduction = _bloch_reduction(n_elements, wave_vector)
            reduced_stiffness = (reduction.conj().T @ stiffness @ reduction).tocsc()
            reduced_mass = (reduction.conj().T @ mass @ reduction).tocsc()

            # The shifted matrix is Hermitian: ordered by its own pattern, its
            # factors hold half the entries the default ordering leaves
            factors = splu(
                reduced_stiffness - self.shift * reduced_mass,
                permc_spec="MMD_AT_PLUS_A",
            )
            eigenvalues = eigsh(
                reduced_stiffness,
                k=self.config.n_bands,
                M=reduced_mass,
                sigma=self.shift,
                OPinv=LinearOperator(
                    reduced_stiffness.shape,
                    matvec=factors.solve,
                    dtype=complex,
                ),
                return_eigenvectors=False,
            )

            # The factors must be gone before the next wave vector builds its
            # own: the name still holds them, and the solver keeps them in a
            # reference cycle that only a collection frees
            del factors
            gc.collect()

            # Rounding can leave the two rigid motions slightly below zero
            squared = np.sort(eigenvalues.real).clip(min=0.0)
            frequencies.append(np.sqrt(squared) / (2.0 * np.pi))

        return np.array(frequencies)

    def _assemble(
        self,
        mask: np.ndarray,
    ) -> tuple[sparse.csr_matrix, sparse.csr_matrix]:
        """Assemble K and M of one cell on the whole grid of nodes.

        Parameters
        ----------
        mask : numpy.ndarray
            Boolean mask of the houses, shape (n_houses, n_houses).

        Returns
        -------
        tuple of scipy.sparse.csr_matrix
            Stiffness and mass for unit thickness, each of shape (2 N, 2 N)
            for the N = (n_elements + 1)^2 nodes, x before y at every node.
        """
        per_house = self.config.elements_per_house
        phases = np.repeat(np.repeat(mask, per_house, axis=0), per_house, axis=1)
        n_elements = phases.shape[0]

        # Nodes of every element, counterclockwise from the lower left
        row, column = np.divmod(np.arange(n_elements ** 2), n_elements)
        lower_left = row * (n_elements + 1) + column
        nodes = np.stack(
            [
                lower_left,
                lower_left + 1,
                lower_left + n_elements + 2,
                lower_left + n_elements + 1,
            ],
            axis=1,
        )
        unknowns = np.stack([2 * nodes, 2 * nodes + 1], axis=2).reshape(-1, 8)
        rows = np.repeat(unknowns, 8, axis=1).ravel()
        columns = np.tile(unknowns, (1, 8)).ravel()

        is_stiff = phases.reshape(-1, 1, 1)
        area = (self.config.lattice_constant / n_elements) ** 2
        stiffness = np.where(is_stiff, self.stiffness["stiff"], self.stiffness["soft"])
        mass = area * np.where(is_stiff, self.mass["stiff"], self.mass["soft"])

        # Entries that share a row and a column are summed by the constructor
        shape = (2 * (n_elements + 1) ** 2, 2 * (n_elements + 1) ** 2)

        return (
            sparse.csr_matrix((stiffness.ravel(), (rows, columns)), shape=shape),
            sparse.csr_matrix((mass.ravel(), (rows, columns)), shape=shape),
        )


def element_stiffness(material: Material) -> np.ndarray:
    """Return the plane-stress stiffness of one square four-node element.

    Parameters
    ----------
    material : Material
        Phase of the element.

    Returns
    -------
    numpy.ndarray
        Stiffness for unit thickness, shape (8, 8), with the nodes
        counterclockwise from the lower left and x before y at every node.
        It is the same for every element size.
    """
    poisson = material.poisson_ratio
    elasticity = material.young_modulus / (1.0 - poisson ** 2) * np.array([
        [1.0, poisson, 0.0],
        [poisson, 1.0, 0.0],
        [0.0, 0.0, (1.0 - poisson) / 2.0],
    ])

    stiffness = np.zeros((8, 8))
    for x, y in _gauss_points():
        _, slopes = _shape_functions(x, y)

        # Strains (xx, yy, shear) from the eight nodal displacements
        strain = np.zeros((3, 8))
        strain[0, 0::2] = slopes[0]
        strain[1, 1::2] = slopes[1]
        strain[2, 0::2] = slopes[1]
        strain[2, 1::2] = slopes[0]

        stiffness += strain.T @ elasticity @ strain / 4.0

    return stiffness


def element_mass(material: Material) -> np.ndarray:
    """Return the consistent mass of one square four-node element.

    Parameters
    ----------
    material : Material
        Phase of the element.

    Returns
    -------
    numpy.ndarray
        Mass for unit thickness and unit area, shape (8, 8), ordered as the
        stiffness.
    """
    mass = np.zeros((8, 8))
    for x, y in _gauss_points():
        values, _ = _shape_functions(x, y)

        # Displacement (x, y) at the point from the eight nodal displacements
        displacement = np.zeros((2, 8))
        displacement[0, 0::2] = values
        displacement[1, 1::2] = values

        mass += material.density * displacement.T @ displacement / 4.0

    return mass


def _gauss_points() -> list[tuple[float, float]]:
    """Return the four points of the 2 by 2 Gauss rule on the unit square."""
    low, high = 0.5 - 0.5 / np.sqrt(3.0), 0.5 + 0.5 / np.sqrt(3.0)

    return [(low, low), (high, low), (high, high), (low, high)]


def _shape_functions(x: float, y: float) -> tuple[np.ndarray, np.ndarray]:
    """Evaluate the four bilinear shape functions on the unit square.

    Parameters
    ----------
    x, y : float
        Point in the element, each between 0 and 1.

    Returns
    -------
    tuple of numpy.ndarray
        Values, shape (4,), and slopes in x and in y, shape (2, 4), with the
        nodes counterclockwise from the lower left.
    """
    values = np.array([(1.0 - x) * (1.0 - y), x * (1.0 - y), x * y, (1.0 - x) * y])
    slopes = np.array([
        [y - 1.0, 1.0 - y, y, -y],
        [x - 1.0, -x, x, 1.0 - x],
    ])

    return values, slopes


def _bloch_reduction(n_elements: int, wave_vector: np.ndarray) -> sparse.csr_matrix:
    """Build T(q), which writes every node in terms of the nodes kept.

    A node on the right or the top edge moves as its image on the left or
    the bottom edge, turned by the phase advance across the cell.

    Parameters
    ----------
    n_elements : int
        Elements along each side of the cell.
    wave_vector : numpy.ndarray
        Nondimensional wave vector, shape (2,).

    Returns
    -------
    scipy.sparse.csr_matrix
        Complex matrix of shape (2 (n_elements + 1)^2, 2 n_elements^2).
    """
    every = np.arange((n_elements + 1) ** 2)
    row, column = np.divmod(every, n_elements + 1)

    kept = (row % n_elements) * n_elements + column % n_elements
    phase = np.exp(1j * (
        wave_vector[0] * (column == n_elements)
        + wave_vector[1] * (row == n_elements)
    ))

    nodes = sparse.csr_matrix(
        (phase, (every, kept)),
        shape=((n_elements + 1) ** 2, n_elements ** 2),
    )

    return sparse.kron(nodes, sparse.identity(2), format="csr")
