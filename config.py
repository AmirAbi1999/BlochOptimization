"""Settings of the materials and of the finite-element model.

Each group of settings is a frozen dataclass, so a run is described as data
and the module that builds something takes the group it needs. The default
phases are the structural steel and the stiff elastomer of Zhang et al.
(arXiv 2609.08102, Table 1).

This module contains:
    - Material
    - MaterialConfig
    - FEConfig
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class Material:
    """One isotropic, linear elastic phase.

    Attributes
    ----------
    young_modulus : float
        Young's modulus E, in Pa.
    density : float
        Mass density rho, in kg/m^3.
    poisson_ratio : float
        Poisson's ratio nu.
    """

    young_modulus: float
    density: float
    poisson_ratio: float

    def __post_init__(self) -> None:
        """Reject a phase that no elastic solid in plane stress can be."""
        if self.young_modulus <= 0.0 or self.density <= 0.0:
            raise ValueError(
                "young_modulus and density must be positive; received "
                f"{self.young_modulus} and {self.density}."
            )

        if not -1.0 < self.poisson_ratio <= 0.5:
            raise ValueError(
                "poisson_ratio must lie in (-1, 0.5]; received "
                f"{self.poisson_ratio}."
            )


@dataclass(frozen=True)
class MaterialConfig:
    """The two phases of a cell.

    Attributes
    ----------
    stiff : Material
        Phase of the houses where a mask is true.
    soft : Material
        Phase of the other houses.
    """

    stiff: Material = Material(
        young_modulus=2.0e11,
        density=8000.0,
        poisson_ratio=0.3,
    )
    soft: Material = Material(
        young_modulus=1.0e8,
        density=1200.0,
        poisson_ratio=0.45,
    )


@dataclass(frozen=True)
class FEConfig:
    """Mesh and size of the finite-element model of one cell.

    Attributes
    ----------
    elements_per_house : int
        Elements along each side of a house. Eight is the choice made from
        the mesh convergence study.
    lattice_constant : float
        Side a of the square cell, in m.
    n_bands : int
        Number of the lowest bands computed at each wave vector.
    """

    elements_per_house: int = 8
    lattice_constant: float = 0.08
    n_bands: int = 6

    def __post_init__(self) -> None:
        """Reject a mesh or a cell that cannot be built."""
        if self.elements_per_house < 1 or self.n_bands < 1:
            raise ValueError(
                "elements_per_house and n_bands must be at least 1; received "
                f"{self.elements_per_house} and {self.n_bands}."
            )

        if self.lattice_constant <= 0.0:
            raise ValueError(
                "lattice_constant must be positive; received "
                f"{self.lattice_constant}."
            )
