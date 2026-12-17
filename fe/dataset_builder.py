"""Parallel finite-element solves of the bands of many unit cells.

Each worker process solves one cell at a time on one thread, and only arrays
and settings cross a process boundary. The parent process performs every
file write, so partial results are consistent on disk even if a worker dies
mid-sweep. A build that is started again skips the cases its log reports as
solved::

    output_dir/
    |-- simulation_log.csv    one row per case: status, timing
    `-- data/case{i}.csv      band frequencies of one case

This module contains:
    - DatasetBuilder
"""

from __future__ import annotations

import csv
import logging
import multiprocessing
import os
import pathlib
import time
from collections.abc import Mapping
from concurrent.futures import ProcessPoolExecutor, as_completed
from typing import Any

import numpy as np

from config import FEConfig, MaterialConfig

from .bloch_fe import BlochFE

log = logging.getLogger(__name__)


def _solve_case(
    case: int,
    mask: np.ndarray,
    wave_vectors: np.ndarray,
    materials: MaterialConfig,
    fe_config: FEConfig,
) -> dict[str, Any]:
    """Solve the bands of one cell inside a worker process.

    Solver failures are captured rather than raised, so one bad case never
    tears down the pool.

    Parameters
    ----------
    case : int
        Case id of the cell.
    mask : numpy.ndarray
        Boolean mask of the houses, shape (n_houses, n_houses).
    wave_vectors : numpy.ndarray
        Wave vectors in units of pi / a, shape (K, 2).
    materials : MaterialConfig
        The two phases of the cell.
    fe_config : FEConfig
        Mesh, cell size and number of bands.

    Returns
    -------
    dict[str, Any]
        case, frequencies (None when the case failed), status, elapsed_s,
        worker_pid and error.
    """
    started = time.perf_counter()

    try:
        # BlochFE takes the phase advance across one cell, q = k a
        model = BlochFE(materials, fe_config)
        frequencies = model.bands(mask, np.pi * wave_vectors)
        status, error = "ok", ""

    except Exception as failure:
        frequencies = None
        status, error = "failed", f"{type(failure).__name__}: {failure}"

    return {
        "case": case,
        "frequencies": frequencies,
        "status": status,
        "elapsed_s": time.perf_counter() - started,
        "worker_pid": os.getpid(),
        "error": error,
    }


class DatasetBuilder:
    """Solve the bands of a set of cells with independent worker processes.

    A worker holds the factors of one wave vector at a time, so keep workers
    within both the cores and the memory of the machine.

    Parameters
    ----------
    materials : MaterialConfig
        The two phases of every cell.
    fe_config : FEConfig
        Mesh, cell size and number of bands.
    masks : mapping of int to numpy.ndarray
        Boolean mask of the houses of each case, keyed by its case id.
    wave_vectors : numpy.ndarray
        Wave vectors every case is solved on, in units of pi / a, shape
        (K, 2).
    output_dir : str or pathlib.Path
        Root of the output layout of this module.
    workers : int
        Worker processes.

    Raises
    ------
    ValueError
        If masks is empty, wave_vectors does not have the shape (K, 2), or
        workers is not positive.
    """

    def __init__(
        self,
        materials: MaterialConfig,
        fe_config: FEConfig,
        masks: Mapping[int, np.ndarray],
        wave_vectors: np.ndarray,
        output_dir: str | pathlib.Path,
        *,
        workers: int = 1,
    ) -> None:
        if not masks:
            raise ValueError("masks must hold at least one case.")
        if wave_vectors.ndim != 2 or wave_vectors.shape[1] != 2:
            raise ValueError(
                "wave_vectors must have the shape (K, 2); received "
                f"{wave_vectors.shape}."
            )
        if workers < 1:
            raise ValueError(f"workers must be positive; received {workers}.")

        self.materials = materials
        self.fe_config = fe_config
        self.masks = dict(masks)
        self.wave_vectors = wave_vectors
        self.workers = workers

        root = pathlib.Path(output_dir)
        self.data_dir = root / "data"
        self.log_path = root / "simulation_log.csv"
        self.log_columns = ["case", "status", "elapsed_s", "worker_pid", "error"]

    def run(self) -> list[dict[str, Any]]:
        """Solve every case, persist the results, and return the simulation log.

        Cases an earlier run of this build solved are kept and not solved
        again. Failed cases are logged and leave no response table; a broken
        worker pool marks its unfinished cases as failed instead of raising.

        Returns
        -------
        list[dict[str, Any]]
            One row per case, sorted by case: case, status, elapsed_s,
            worker_pid and error.
        """
        self.data_dir.mkdir(parents=True, exist_ok=True)

        # The log starts again with the solved cases alone, so a case that
        # failed or was cut short is solved once more
        rows = self._solved_rows()
        solved = {row["case"] for row in rows}
        self._write_log(rows, "w")
        log.info(
            "Simulation log -> %s (%d cases solved earlier)",
            self.log_path, len(rows),
        )

        # A worker reads these when it first imports NumPy: with threaded
        # linear algebra the factorization is about ten times slower
        for name in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
            os.environ[name] = "1"

        with ProcessPoolExecutor(
            max_workers=self.workers,
            mp_context=multiprocessing.get_context("spawn"),
        ) as executor:
            futures = {
                executor.submit(
                    _solve_case,
                    case, mask, self.wave_vectors,
                    self.materials, self.fe_config,
                ): case
                for case, mask in self.masks.items()
                if case not in solved
            }

            for future in as_completed(futures):
                try:
                    result = future.result()
                except Exception as failure:
                    result = {
                        "case": futures[future],
                        "frequencies": None,
                        "status": "failed",
                        "elapsed_s": 0.0,
                        "worker_pid": None,
                        "error": f"{type(failure).__name__}: {failure}",
                    }

                log.info(
                    "Case %d %s in %.1fs (%d/%d)",
                    result["case"], result["status"], result["elapsed_s"],
                    len(rows) + 1, len(self.masks),
                )
                rows.append(self._save_result(result))

        # Rows were appended in completion order, which is not case order
        # once more than one worker is running
        rows.sort(key=lambda row: row["case"])
        self._write_log(rows, "w")

        return rows

    def _solved_rows(self) -> list[dict[str, Any]]:
        """Read the log rows of the cases an earlier run of this build solved.

        Returns
        -------
        list[dict[str, Any]]
            Rows of the simulation log with the status "ok", none when the
            log does not exist yet.
        """
        if not self.log_path.is_file():
            return []

        # A row is written after its response table, so a solved case has
        # its table whole; a row a stop cut short has no error field yet
        with open(self.log_path, newline="") as file:
            return [
                {
                    **row,
                    "case": int(row["case"]),
                    "elapsed_s": float(row["elapsed_s"]),
                }
                for row in csv.DictReader(file)
                if row["status"] == "ok" and row["error"] is not None
            ]

    def _save_result(self, result: dict[str, Any]) -> dict[str, Any]:
        """Write the response table of one case and append its log row.

        Parameters
        ----------
        result : dict[str, Any]
            Result dictionary produced by _solve_case.

        Returns
        -------
        dict[str, Any]
            Row of the simulation log for this case.
        """
        frequencies = result["frequencies"]

        # One row per band, ordered by wave vector, as BlochOperator reads it
        if frequencies is not None:
            path = self.data_dir / f"case{result['case']}.csv"
            with open(path, "w", newline="") as file:
                writer = csv.writer(file)
                writer.writerow(["kx", "ky", "band", "Frequency (Hz)"])
                for (kx, ky), bands in zip(
                    self.wave_vectors.tolist(), frequencies.tolist(),
                ):
                    writer.writerows(
                        [kx, ky, band, frequency]
                        for band, frequency in enumerate(bands, start=1)
                    )

        row = {column: result[column] for column in self.log_columns}
        row["elapsed_s"] = round(row["elapsed_s"], 3)
        self._write_log([row], "a")

        return row

    def _write_log(self, rows: list[dict[str, Any]], mode: str) -> None:
        """Write rows of the simulation log, under a header in a new file.

        Parameters
        ----------
        rows : list[dict[str, Any]]
            Rows to write, each keyed by the log columns.
        mode : {"w", "a"}
            Start the file again, or append to it.
        """
        with open(self.log_path, mode, newline="") as file:
            writer = csv.DictWriter(file, fieldnames=self.log_columns)
            if mode == "w":
                writer.writeheader()
            writer.writerows(rows)
