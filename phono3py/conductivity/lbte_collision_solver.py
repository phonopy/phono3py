# SPDX-License-Identifier: BSD-3-Clause
"""LBTECollisionSolver: per-grid-point LBTE collision matrix row."""

from __future__ import annotations

import os
from collections.abc import Sequence
from dataclasses import dataclass, replace

import numpy as np
from numpy.typing import NDArray

from phono3py.file_IO import read_pp_from_hdf5
from phono3py.phonon3.collision_matrix import CollisionMatrix
from phono3py.phonon3.interaction import Interaction
from phono3py.phonon3.triplets import IntegrationWeights, compute_integration_weights


@dataclass
class LBTECollisionResult:
    """Per-grid-point LBTE collision data.

    gamma : NDArray[np.double]
        Imaginary self-energy (diagonal of collision matrix).
        Shape: (num_sigma, num_temp, num_band0).
    collision_row : NDArray[np.double]
        Off-diagonal part of the collision matrix row at this grid point.
        Shape (IR mode): (num_sigma, num_temp, num_band0, 3, num_ir_gp, num_band, 3).
        Shape (reducible mode): (num_sigma, num_temp, num_band0, num_mesh, num_band).
    averaged_pp : NDArray[np.double] or None
        Averaged ph-ph interaction, shape (num_band0,). Set when is_full_pp=True.
    """

    gamma: NDArray[np.double]
    collision_row: NDArray[np.double]
    averaged_pp: NDArray[np.double] | None = None


class LBTECollisionSolver:
    """Computes collision matrix row and gamma at one irreducible grid point.

    Wraps CollisionMatrix (which must be pre-initialized with the global grid
    structure: rotations_cartesian, num_ir_grid_points, rot_grid_points for
    IR mode, or is_reducible_collision_matrix=True for reducible mode).

    Parameters
    ----------
    pp : Interaction
        Ph-ph interaction object.
    collision : CollisionMatrix
        Pre-initialized CollisionMatrix instance.
    sigmas : list
        Smearing widths. Empty list selects the tetrahedron method.
    sigma_cutoff : float or None
        Smearing cutoff in units of sigma.
    temperatures : NDArray[np.double]
        Temperatures in Kelvin.
    is_full_pp : bool, optional
        Store averaged ph-ph interaction. Default False.
    read_pp : bool, optional
        Read ph-ph interaction from file. Default False.
    pp_filename : path or None, optional
        Filename for ph-ph interaction file. Default None.
    log_level : int, optional
        Verbosity. Default 0.
    """

    def __init__(
        self,
        pp: Interaction,
        collision: CollisionMatrix,
        sigmas: Sequence[float | None],
        sigma_cutoff: float | None,
        temperatures: NDArray[np.double],
        is_full_pp: bool = False,
        read_pp: bool = False,
        pp_filename: str | os.PathLike | None = None,
        log_level: int = 0,
    ) -> None:
        """Init method."""
        self._pp = pp
        self._collision = collision
        self._sigmas = sigmas
        self._sigma_cutoff = sigma_cutoff
        self._temperatures = temperatures
        self._is_full_pp = is_full_pp
        self._read_pp = read_pp
        self._pp_filename = pp_filename
        self._log_level = log_level

    def compute(self, grid_point: int) -> LBTECollisionResult:
        """Compute gamma and collision matrix row at one grid point.

        Parameters
        ----------
        grid_point : int
            BZ grid point index.

        Returns
        -------
        LBTECollisionResult
            gamma shape: (num_sigma, num_temp, num_band0)
            collision_row shape: (num_sigma, num_temp, <row_shape>)
        """
        self._collision.set_grid_point(grid_point)

        if self._log_level:
            assert self._pp.triplets_at_q is not None
            num_triplets = len(self._pp.triplets_at_q.triplets)
            print("Number of triplets: %d" % num_triplets)

        num_sigma = len(self._sigmas)
        num_temp = len(self._temperatures)
        num_band0 = len(self._pp.band_indices)

        gamma_all = np.zeros((num_sigma, num_temp, num_band0), dtype="double")
        collision_rows: list[list[NDArray[np.double]]] = []
        averaged_pp: NDArray[np.double] | None = None

        # A part of the elements depends on sigma. With several sigmas, all
        # elements are computed once and used for all of them.
        is_strength_common = not self._read_pp and (
            self._is_full_pp or len(self._sigmas) > 1
        )
        if is_strength_common:
            self._pp.run()

        assert self._pp.triplets_at_q is not None
        assert self._pp.phonons is not None
        frequencies = self._pp.phonons.frequencies[grid_point][self._pp.band_indices]
        for i_sigma, sigma in enumerate(self._sigmas):
            weights = compute_integration_weights(
                self._pp.triplets_at_q,
                self._pp.phonons,
                self._pp.bz_grid,
                frequencies,
                sigma,
                sigma_cutoff=self._sigma_cutoff,
                is_collision_matrix=True,
                symmetrize_tetrahedra=self._pp.symmetrize_tetrahedra,
                average_degenerate_weights=self._pp.average_degenerate_weights,
            )
            if self._read_pp:
                weights = self._read_interaction_strength(grid_point, sigma, weights)
            elif not is_strength_common:
                self._pp.run(g_zero=weights.g_zero)
            self._collision.integration_weights = weights
            self._collision.interaction_strength = self._pp.interaction_strength

            if self._is_full_pp and i_sigma == 0:
                averaged_pp = np.array(self._pp.averaged_interaction, dtype="double")

            row_per_temp: list[NDArray[np.double]] = []
            for k, t in enumerate(self._temperatures):
                self._collision.temperature = t
                self._collision.run()
                ise = self._collision.imag_self_energy
                assert ise is not None
                gamma_all[i_sigma, k] = ise
                row = self._collision.get_collision_matrix()
                assert row is not None
                row_per_temp.append(row.copy())
            collision_rows.append(row_per_temp)

        collision_row = np.array(collision_rows, dtype="double")

        return LBTECollisionResult(
            gamma=gamma_all,
            collision_row=collision_row,
            averaged_pp=averaged_pp,
        )

    def _read_interaction_strength(
        self, grid_point: int, sigma: float | None, weights: IntegrationWeights
    ) -> IntegrationWeights:
        """Read the interaction strengths from a file to Interaction.

        g_zero in the file tells the elements that are not in the file. When
        it exists, the weights are returned with this g_zero.

        """
        strength, g_zero = read_pp_from_hdf5(
            self._pp.mesh_numbers,
            grid_point=grid_point,
            sigma=sigma,
            sigma_cutoff=self._sigma_cutoff,
            filename=self._pp_filename,  # type: ignore[arg-type]
            verbose=(self._log_level > 0),
        )
        self._pp.set_interaction_strength(strength, g_zero=g_zero)
        return weights if g_zero is None else replace(weights, g_zero=g_zero)
