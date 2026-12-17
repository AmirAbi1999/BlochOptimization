"""Dataset build: draw p4mm cells and solve their bands by finite elements.

Every file of a dataset shares one directory, in the layout BlochOperator
trains on. Wave vectors are in units of pi / a, on the triangle
0 <= ky <= kx <= 1 that a p4mm cell needs::

    dataset/samples/
    |-- geometry.csv          one row per case: coefficients, stiff fraction
    |-- sweep.csv             that case's wave vectors, as JSON arrays
    |-- simulation_log.csv    one row per case: status, timing
    |-- data/case{i}.csv      band frequencies per case
    `-- images/case{i}.npy    unit-cell image per case

Pass other values to DatasetConfig in main to build a different dataset.

This module contains:
    - sample_designs
    - triangle_grid
    - write_tables
    - render_cells
    - summarize
    - main
"""

from __future__ import annotations

import csv
import json
import logging
from typing import Any

import numpy as np

from config import (
    DatasetConfig,
    DesignConfig,
    FEConfig,
    GeneratorConfig,
    MaterialConfig,
)
from fe import DatasetBuilder

log = logging.getLogger(__name__)


def sample_designs(
    dataset: DatasetConfig,
    generator: GeneratorConfig,
    design: DesignConfig,
) -> np.ndarray:
    """Draw the designs of a dataset.

    Parameters
    ----------
    dataset : DatasetConfig
        Number of cells and the seed they are drawn under.
    generator : GeneratorConfig
        Generator the cells belong to.
    design : DesignConfig
        Limits on the share of the stiff phase.

    Returns
    -------
    numpy.ndarray
        Standard normal field coefficients and, last, a stiff fraction drawn
        evenly between its limits, shape (n_cases, n_coefficients + 1).
    """
    draw = np.random.default_rng(dataset.seed)
    coefficients = draw.standard_normal(
        (dataset.n_cases, generator.n_coefficients)
    )
    fractions = draw.uniform(
        design.min_stiff_fraction, design.max_stiff_fraction, dataset.n_cases,
    )

    return np.column_stack([coefficients, fractions])


def triangle_grid(n_grid: int) -> np.ndarray:
    """Return a regular grid of wave vectors on the triangle of a p4mm cell.

    Parameters
    ----------
    n_grid : int
        Wave vectors along the edge from Gamma to X.

    Returns
    -------
    numpy.ndarray
        Wave vectors in units of pi / a with 0 <= ky <= kx <= 1, shape
        (n_grid (n_grid + 1) / 2, 2).
    """
    steps = np.arange(n_grid) / (n_grid - 1)

    return np.array([(kx, ky) for kx in steps for ky in steps if ky <= kx])


def write_tables(
    dataset: DatasetConfig,
    generator: GeneratorConfig,
    designs: np.ndarray,
    wave_vectors: np.ndarray,
) -> None:
    """Write geometry.csv and sweep.csv, the two tables that name the cases.

    Parameters
    ----------
    dataset : DatasetConfig
        Dataset whose directory takes the tables.
    generator : GeneratorConfig
        Generator the cells belong to.
    designs : numpy.ndarray
        Design of each case, shape (n_cases, n_coefficients + 1).
    wave_vectors : numpy.ndarray
        Wave vectors every case is solved on, shape (K, 2).
    """
    orders = range(generator.n_modes + 1)
    names = [
        f"xi_{low}_{high}"
        for low in orders
        for high in orders
        if low <= high
    ][1:]  # the constant term has no coefficient

    # Case ids start at 1, as in the datasets BlochOperator trains on
    with open(dataset.output_dir / "geometry.csv", "w", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(["case", *names, "stiff_fraction"])
        writer.writerows(
            [case, *design]
            for case, design in enumerate(designs.tolist(), start=1)
        )

    kx, ky = (json.dumps(component) for component in wave_vectors.T.tolist())
    with open(dataset.output_dir / "sweep.csv", "w", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(["case", "kx", "ky"])
        writer.writerows([case, kx, ky] for case in range(1, len(designs) + 1))


def render_cells(
    dataset: DatasetConfig,
    generator: GeneratorConfig,
    designs: np.ndarray,
) -> dict[int, np.ndarray]:
    """Render every case as a cell of two phases and store its image.

    Parameters
    ----------
    dataset : DatasetConfig
        Dataset whose directory takes the images.
    generator : GeneratorConfig
        Generator the cells belong to.
    designs : numpy.ndarray
        Design of each case, shape (n_cases, n_coefficients + 1).

    Returns
    -------
    dict[int, numpy.ndarray]
        Boolean mask of the houses of each case, shape (n_houses, n_houses),
        keyed by its case id.
    """
    # Imported here and not at the top: every worker imports this module
    # again, and PyTorch would cost each of them about 1 GB of memory
    import torch

    from geometry import cell_image, hard_mask

    images_dir = dataset.output_dir / "images"
    images_dir.mkdir(exist_ok=True)

    masks = {}
    for case, design in enumerate(designs, start=1):
        mask = hard_mask(
            torch.from_numpy(design[:-1]), generator, float(design[-1]),
        )
        image = cell_image(mask, generator).numpy().astype(np.uint8)
        np.save(images_dir / f"case{case}.npy", image)
        masks[case] = mask.numpy()

    return masks


def summarize(
    simulation_log: list[dict[str, Any]],
    dataset: DatasetConfig,
) -> None:
    """Report status counts, timings and file counts.

    Parameters
    ----------
    simulation_log : list[dict[str, Any]]
        Simulation log returned by DatasetBuilder.run.
    dataset : DatasetConfig
        Dataset the log belongs to, read for its directory.
    """
    elapsed = np.array([row["elapsed_s"] for row in simulation_log])
    n_ok = sum(row["status"] == "ok" for row in simulation_log)

    log.info("Status: %d ok, %d failed", n_ok, len(simulation_log) - n_ok)
    log.info(
        "Case time: mean %.1fs, max %.1fs, %.1f solver-hours total",
        elapsed.mean(), elapsed.max(), elapsed.sum() / 3600.0,
    )
    log.info(
        "Files: %d of %d response tables, %d of %d images",
        len(list((dataset.output_dir / "data").glob("case*.csv"))), n_ok,
        len(list((dataset.output_dir / "images").glob("case*.npy"))),
        len(simulation_log),
    )


def main() -> None:
    """Draw the cells, write their tables and images, solve them, and report."""
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)-7s %(name)s: %(message)s",
        datefmt="%H:%M:%S",
    )

    dataset = DatasetConfig()
    generator = GeneratorConfig()
    designs = sample_designs(dataset, generator, DesignConfig())
    wave_vectors = triangle_grid(dataset.n_grid)
    log.info(
        "Building %s: %d cases x %d wave vectors",
        dataset.output_dir, len(designs), len(wave_vectors),
    )

    dataset.output_dir.mkdir(parents=True, exist_ok=True)
    write_tables(dataset, generator, designs, wave_vectors)

    # Rendered before any worker starts, so the images exist whether the
    # solves later succeed
    masks = render_cells(dataset, generator, designs)

    builder = DatasetBuilder(
        MaterialConfig(),
        FEConfig(),
        masks,
        wave_vectors,
        dataset.output_dir,
        workers=dataset.workers,
    )

    summarize(builder.run(), dataset)


if __name__ == "__main__":
    main()
