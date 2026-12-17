"""Settings of the generator, the designs, the materials, the FE model, the dataset.

Each group of settings is a frozen dataclass, so a run is described as data
and the module that builds something takes the group it needs. The default
phases are the steel of Zhang et al. (arXiv 2609.08102, Table 1) and the
epoxy of Wu et al. (IJMS 302, 2025, 110553); a cast resin has its own values.

This module contains:
    - GeneratorConfig
    - DesignConfig
    - Material
    - MaterialConfig
    - FEConfig
    - DatasetConfig
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class GeneratorConfig:
    """Shape of the p4mm random-field generator.

    Attributes
    ----------
    n_modes : int
        Highest cosine order kept in each direction.
    length_scale : float
        Length scale l of the periodic kernel, in lattice constants.
    n_houses : int
        Houses along each side of a cell. A house is a square of one phase.
    n_pixels : int
        Side of the image of a cell that the network reads.
    """

    n_modes: int = 8
    length_scale: float = 0.5
    n_houses: int = 32
    n_pixels: int = 128

    def __post_init__(self) -> None:
        """Reject a generator whose grids cannot hold its cells."""
        if self.n_modes < 1 or self.length_scale <= 0.0:
            raise ValueError(
                "n_modes must be at least 1 and length_scale positive; "
                f"received {self.n_modes} and {self.length_scale}."
            )

        if self.n_houses < 2 * self.n_modes + 2 or self.n_houses % 2:
            raise ValueError(
                f"n_houses must be even and at least {2 * self.n_modes + 2} to "
                f"resolve order {self.n_modes}; received {self.n_houses}."
            )

        if self.n_pixels % self.n_houses:
            raise ValueError(
                "n_pixels must be a multiple of n_houses; received "
                f"{self.n_pixels} and {self.n_houses}."
            )

    @property
    def n_coefficients(self) -> int:
        """Number of field coefficients, one per pair of cosine orders."""
        return (self.n_modes + 1) * (self.n_modes + 2) // 2 - 1


@dataclass(frozen=True)
class DesignConfig:
    """Limits on the share of the cell that is the stiff phase.

    A design holds the field coefficients and, last, this share. The dataset
    draws the share between the two limits, and the optimizer keeps it there.

    Attributes
    ----------
    min_stiff_fraction, max_stiff_fraction : float
        Smallest and largest share of the stiff phase.
    """

    min_stiff_fraction: float = 0.30
    max_stiff_fraction: float = 0.45

    def __post_init__(self) -> None:
        """Reject limits that leave no share of the stiff phase to choose."""
        if not 0.0 < self.min_stiff_fraction < self.max_stiff_fraction < 1.0:
            raise ValueError(
                "min_stiff_fraction and max_stiff_fraction must satisfy "
                "0 < min < max < 1; received "
                f"{self.min_stiff_fraction} and {self.max_stiff_fraction}."
            )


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
        young_modulus=4.35e9,
        density=1180.0,
        poisson_ratio=0.37,
    )


@dataclass(frozen=True)
class FEConfig:
    """Mesh and size of the finite-element model of one cell.

    Attributes
    ----------
    elements_per_house : int
        Elements along each side of a house. Six is the choice made from
        the mesh convergence study.
    lattice_constant : float
        Side a of the square cell, in m.
    n_bands : int
        Number of the lowest bands computed at each wave vector.
    """

    elements_per_house: int = 6
    lattice_constant: float = 0.08
    n_bands: int = 12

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


@dataclass(frozen=True)
class DatasetConfig:
    """Size and place of one dataset of solved cells.

    Attributes
    ----------
    output_dir : pathlib.Path
        Directory the dataset is written to.
    n_cases : int
        Number of cells.
    n_grid : int
        Wave vectors along the edge from Gamma to X. The grid on the triangle
        of a p4mm cell then holds n_grid (n_grid + 1) / 2 of them.
    seed : int
        Seed the cells are drawn under.
    workers : int
        Worker processes, each solving one cell at a time on one thread.
    """

    output_dir: Path = Path(__file__).resolve().parent / "dataset" / "samples"
    n_cases: int = 11000
    n_grid: int = 11
    seed: int = 0
    workers: int = 20

    def __post_init__(self) -> None:
        """Reject a dataset with no cell, no worker or a grid of one point."""
        if self.n_cases < 1 or self.workers < 1:
            raise ValueError(
                "n_cases and workers must be at least 1; received "
                f"{self.n_cases} and {self.workers}."
            )

        if self.n_grid < 2:
            raise ValueError(f"n_grid must be at least 2; received {self.n_grid}.")
