"""Shared kappa solvers for inter-band methods (NJC23, IBDB19, etc.)."""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray

from phono3py.conductivity.build_components import KappaSettings
from phono3py.conductivity.collision_matrix_kernel import CollisionMatrixKernel
from phono3py.conductivity.grid_point_data import (
    GridPointAggregates,
    compute_effective_gamma,
)
from phono3py.conductivity.interband_kappa_formula import (
    compute_interband_intra_mode_kappa,
    compute_interband_mode_kappa_matrix,
)
from phono3py.conductivity.lbte_collision_solver import LBTECollisionResult
from phono3py.conductivity.utils import (
    log_kappa_header,
    log_kappa_row,
    log_sigma_header,
)
from phono3py.phonon.degeneracy import average_over_degenerate_sets


def _fill_mode_kappa_matrix(
    kappa_settings: KappaSettings,
    frequencies: NDArray[np.double],
    gamma_eff: NDArray[np.double],
    aggregates: GridPointAggregates,
) -> NDArray[np.double]:
    """Compute mode-kappa matrix for all grid points.

    Returns
    -------
    mode_kappa_matrix : ndarray of double,
        shape (num_sigma, num_temp, num_gp, num_band, num_band, 6)

    """
    assert aggregates.vm_by_vm is not None
    assert aggregates.heat_capacity_matrix is not None
    num_sigma, num_temp, num_gp, num_band = gamma_eff.shape
    mode_kappa_matrix = np.zeros(
        (num_sigma, num_temp, num_gp, num_band, num_band, 6),
        dtype="double",
        order="C",
    )
    for i_gp, gp in enumerate(kappa_settings.grid_points):
        mode_kappa_matrix[:, :, i_gp, :, :, :] = compute_interband_mode_kappa_matrix(
            frequencies=frequencies[gp],
            gamma=gamma_eff[:, :, i_gp, :],
            heat_capacity_matrix=aggregates.heat_capacity_matrix[:, i_gp],
            vm_by_vm=aggregates.vm_by_vm[i_gp],
            conversion_factor=kappa_settings.conversion_factor,
        )
    return mode_kappa_matrix


def _average_mode_kappa_matrix_over_sets(
    mode_kappa_matrix: NDArray[np.double],
    degenerate_ids: NDArray[np.int64],
    grid_points: NDArray[np.int64],
) -> NDArray[np.double]:
    """Average mode-kappa matrix over the blocks of pairs of degenerate sets.

    At each grid point, the element (s, s') is replaced by the mean of the
    elements over the block (I, J), where I and J are the degenerate sets
    that contain s and s'. The sum of the elements over each block, and
    therefore the sum over all elements, is unchanged.

    When the frequencies and the linewidths of the bands of each set are
    equal, the sum over a block is, up to the unit conversion factor and the
    sum over the star of the grid point,

        F(I, J) * Re sum_{s in I} sum_{s' in J} V^a[s, s'] V^b*[s, s'],

    where F(I, J) is the common value of the kernel over the block. This sum
    does not change under unitary rotations of the eigenvectors within
    the sets. The averaged matrix therefore does not depend on the choice of
    eigenvectors of degenerate bands, unlike the elements of the mode-kappa
    matrix.

    Parameters
    ----------
    mode_kappa_matrix : ndarray of double
        shape (num_sigma, num_temp, num_gp, num_band, num_band, 6)
    degenerate_ids : ndarray of int64
        Smallest band index in the degenerate set of each band at the BZ grid
        points, see phonopy's get_degenerate_ids.
        shape (num_bzgp, num_band)
    grid_points : ndarray of int64
        BZ grid points of the third axis of ``mode_kappa_matrix``.
        shape (num_gp,)

    Returns
    -------
    ndarray of double
        Averaged matrix in the shape of ``mode_kappa_matrix``.

    """
    averaged = np.empty_like(mode_kappa_matrix)
    for i_gp, gp in enumerate(grid_points):
        ids = degenerate_ids[gp]
        averaged[:, :, i_gp] = average_over_degenerate_sets(
            average_over_degenerate_sets(mode_kappa_matrix[:, :, i_gp], ids, 2),
            ids,
            3,
        )
    return averaged


def _sum_mode_kappa_matrix_over_set_blocks(
    mode_kappa_matrix: NDArray[np.double],
    degenerate_ids: NDArray[np.int64],
    grid_points: NDArray[np.int64],
) -> NDArray[np.double]:
    """Return the sum of mode-kappa matrix over all pairs of bands of the same set.

    The elements (s, s') with s and s' in the same degenerate set are summed
    over all sets at all grid points into one value for each sigma,
    temperature and tensor component; the sums of the single blocks are not
    kept.  This is the sum over the diagonal blocks (I, I) of
    ``_average_mode_kappa_matrix_over_sets``, so it does not depend on the
    choice of eigenvectors of degenerate bands when the frequencies and the
    linewidths of the bands of each set are equal.

    Parameters
    ----------
    mode_kappa_matrix : ndarray of double
        shape (num_sigma, num_temp, num_gp, num_band, num_band, 6)
    degenerate_ids : ndarray of int64
        Smallest band index in the degenerate set of each band at the BZ grid
        points, see phonopy's get_degenerate_ids.
        shape (num_bzgp, num_band)
    grid_points : ndarray of int64
        BZ grid points of the third axis of ``mode_kappa_matrix``.
        shape (num_gp,)

    Returns
    -------
    ndarray of double
        Sum over the grid points and the pairs of bands of the same set.
        shape (num_sigma, num_temp, 6)

    """
    num_sigma, num_temp = mode_kappa_matrix.shape[:2]
    block_sum = np.zeros((num_sigma, num_temp, 6), dtype="double")
    for i_gp, gp in enumerate(grid_points):
        ids = degenerate_ids[gp]
        same_set = ids[:, None] == ids[None, :]
        block_sum += mode_kappa_matrix[:, :, i_gp][:, :, same_set].sum(axis=2)
    return block_sum


class InterBandRTAKappaSolver:
    """RTA kappa solver for inter-band methods (NJC23, IBDB19, etc.).

    The mode-kappa matrix at each grid point is computed by
    ``compute_interband_mode_kappa_matrix``.

    Parameters
    ----------
    kappa_settings : KappaSettings
        Shared computation metadata (grid, phonon, symmetry, configuration).
    frequencies : ndarray of double
        Phonon frequencies, shape (num_full_gp, num_band).
    degenerate_ids : ndarray of int64
        Smallest band index in the degenerate set of each band, see phonopy's
        get_degenerate_ids. shape (num_full_gp, num_band).
    log_level : int
        Verbosity level.

    """

    def __init__(
        self,
        kappa_settings: KappaSettings,
        frequencies: NDArray[np.double],
        degenerate_ids: NDArray[np.int64],
        log_level: int = 0,
    ) -> None:
        """Init method."""
        self._kappa_settings = kappa_settings
        self._frequencies = frequencies
        self._degenerate_ids = degenerate_ids
        self._log_level = log_level

        self._kappa: NDArray[np.double] | None = None
        self._kappa_intra: NDArray[np.double] | None = None
        self._mode_kappa_matrix: NDArray[np.double] | None = None
        self._mode_kappa_set_matrix: NDArray[np.double] | None = None

    def finalize(self, aggregates: GridPointAggregates) -> None:
        """Compute kappa and kappa_intra from aggregated data.

        kappa is the sum of all elements of the mode-kappa matrix.
        kappa_intra depends on ``degenerate_intraband`` of the kappa settings.
        With "intra-set", it is the sum of the elements over the pairs of
        bands of the same degenerate set, see
        ``_sum_mode_kappa_matrix_over_set_blocks``.  With "direction-mean",
        it is computed from ``vm_by_vm_intra`` of the aggregates by
        ``compute_interband_intra_mode_kappa``.  In these two cases, the
        diagonal elements of ``mode_kappa_matrix`` do not sum to kappa_intra
        at sets of degenerate bands.  With "n0", kappa_intra is the sum of the
        diagonal elements.  kappa_inter is kappa minus kappa_intra in all
        cases.

        """
        gamma_eff = compute_effective_gamma(aggregates)

        self._mode_kappa_matrix = _fill_mode_kappa_matrix(
            self._kappa_settings,
            self._frequencies,
            gamma_eff,
            aggregates,
        )

        self._mode_kappa_set_matrix = None

        num_mesh_points = int(np.prod(self._kappa_settings.mesh_numbers))
        self._kappa = self._mode_kappa_matrix.sum(axis=(2, 3, 4)) / num_mesh_points
        if self._kappa_settings.degenerate_intraband == "intra-set":
            self._kappa_intra = (
                _sum_mode_kappa_matrix_over_set_blocks(
                    self._mode_kappa_matrix,
                    self._degenerate_ids,
                    self._kappa_settings.grid_points,
                )
                / num_mesh_points
            )
        elif aggregates.vm_by_vm_intra is None:
            self._kappa_intra = (
                np.einsum("abijjc->abc", self._mode_kappa_matrix) / num_mesh_points
            )
        else:
            self._kappa_intra = (
                self._sum_intra_mode_kappa(gamma_eff, aggregates) / num_mesh_points
            )

    def _sum_intra_mode_kappa(
        self, gamma_eff: NDArray[np.double], aggregates: GridPointAggregates
    ) -> NDArray[np.double]:
        """Return the sum over grid points and bands of intra-band mode kappa."""
        assert aggregates.vm_by_vm_intra is not None
        assert aggregates.heat_capacity_matrix is not None
        num_sigma, num_temp, num_gp, num_band = gamma_eff.shape
        bands = np.arange(num_band)
        kappa_intra = np.zeros((num_sigma, num_temp, 6), dtype="double")
        for i_gp in range(num_gp):
            kappa_intra += compute_interband_intra_mode_kappa(
                gamma=gamma_eff[:, :, i_gp, :],
                heat_capacity=aggregates.heat_capacity_matrix[:, i_gp, bands, bands],
                vm_by_vm_intra=aggregates.vm_by_vm_intra[i_gp],
                conversion_factor=self._kappa_settings.conversion_factor,
            ).sum(axis=2)
        return kappa_intra

    @property
    def kappa(self) -> NDArray[np.double] | None:
        """Return total kappa (kappa_intra + kappa_inter).

        Shape: (num_sigma, num_temp, 6).

        """
        return self._kappa

    @property
    def kappa_intra(self) -> NDArray[np.double] | None:
        """Return intra-band (diagonal) kappa.

        Shape: (num_sigma, num_temp, 6).

        """
        return self._kappa_intra

    @property
    def kappa_inter(self) -> NDArray[np.double] | None:
        """Return inter-band (off-diagonal) kappa.

        Shape: (num_sigma, num_temp, 6).

        """
        if self._kappa is None or self._kappa_intra is None:
            return None

        return self._kappa - self._kappa_intra

    @property
    def mode_kappa_matrix(self) -> NDArray[np.double] | None:
        """Return full band-pair kappa matrix.

        Shape: (num_sigma, num_temp, num_gp, num_band0, num_band, 6).

        """
        return self._mode_kappa_matrix

    @property
    def mode_kappa_set_matrix(self) -> NDArray[np.double] | None:
        """Return mode-kappa matrix averaged over pairs of degenerate sets.

        See ``_average_mode_kappa_matrix_over_sets``. It is computed at the
        first access after ``finalize``.

        Shape: (num_sigma, num_temp, num_gp, num_band0, num_band, 6).

        """
        if self._mode_kappa_matrix is None:
            return None
        if self._mode_kappa_set_matrix is None:
            self._mode_kappa_set_matrix = _average_mode_kappa_matrix_over_sets(
                self._mode_kappa_matrix,
                self._degenerate_ids,
                self._kappa_settings.grid_points,
            )
        return self._mode_kappa_set_matrix

    def get_extra_kappa_output(self) -> dict[str, NDArray[np.double] | None]:
        """Return extra kappa arrays keyed by HDF5 dataset name."""
        return {
            "kappa_intra": self._kappa_intra,
            "kappa_inter": self.kappa_inter,
        }

    def log_kappa(
        self,
        num_ignored_phonon_modes: NDArray[np.int64] | None = None,
        num_phonon_modes: int | None = None,
    ) -> None:
        """Print K_intra, K_inter, K_TOT rows for the RTA conductivity."""
        if not self._log_level:
            return

        assert self._kappa is not None
        assert self._kappa_intra is not None
        kappa_inter = self._kappa - self._kappa_intra
        show_ipm = (
            self._log_level > 1
            and num_ignored_phonon_modes is not None
            and num_phonon_modes is not None
        )

        rows = [
            ("K_intra ", self._kappa_intra),
            ("K_inter ", kappa_inter),
            ("K_TOT   ", self._kappa),
        ]
        for i, sigma in enumerate(self._kappa_settings.sigmas):
            log_kappa_header(sigma, show_ipm=show_ipm, num_spaces=10)
            for label, values in rows:
                for j, t in enumerate(self._kappa_settings.temperatures):
                    ipm = (
                        int(num_ignored_phonon_modes[i, j])
                        if show_ipm and num_ignored_phonon_modes is not None
                        else None
                    )
                    log_kappa_row(label, t, values[i, j], ipm, num_phonon_modes)
                print(" " if label != "K_TOT" else "", flush=label == "K_TOT")


class InterBandLBTEKappaSolver:
    """LBTE kappa solver for inter-band methods (NJC23, IBDB19, etc.).

    Composes a CollisionMatrixKernel for the standard LBTE solve (intra-band)
    and adds the inter-band kappa from the mode-kappa matrix computed by
    ``compute_interband_mode_kappa_matrix``.

    Parameters
    ----------
    solver : CollisionMatrixKernel
        Shared solver for the standard LBTE solve.
    kappa_settings : KappaSettings
        Shared computation metadata (grid, phonon, symmetry, configuration).
    frequencies : ndarray of double
        Phonon frequencies, shape (num_full_gp, num_band).
    degenerate_ids : ndarray of int64
        Smallest band index in the degenerate set of each band, see phonopy's
        get_degenerate_ids. shape (num_full_gp, num_band).
    log_level : int, optional
        Verbosity level. Default 0.

    """

    def __init__(
        self,
        solver: CollisionMatrixKernel,
        kappa_settings: KappaSettings,
        frequencies: NDArray[np.double],
        degenerate_ids: NDArray[np.int64],
        log_level: int = 0,
    ) -> None:
        """Init method."""
        self._solver = solver
        self._kappa_settings = kappa_settings
        self._frequencies = frequencies
        self._degenerate_ids = degenerate_ids
        self._log_level = log_level

        num_sigma = len(kappa_settings.sigmas)
        num_temp = len(kappa_settings.temperatures)
        self._kappa_inter = np.zeros((num_sigma, num_temp, 6), dtype="double")
        self._mode_kappa_matrix: NDArray[np.double] | None = None
        self._mode_kappa_set_matrix: NDArray[np.double] | None = None

    # ------------------------------------------------------------------
    # Public interface
    # ------------------------------------------------------------------

    def store(
        self,
        i_gp: int,
        collision_result: LBTECollisionResult,
    ) -> None:
        """Store collision matrix row for this grid point.

        Parameters
        ----------
        i_gp : int
            Loop index over ir_grid_points (0-based).
        collision_result : LBTECollisionResult
            Result from LBTECollisionSolver.compute().

        """
        self._solver.store(i_gp, collision_result)

    def finalize(
        self,
        aggregates: GridPointAggregates,
    ) -> None:
        """Finalize LBTE solve, then compute inter-band kappa."""
        gamma_eff = compute_effective_gamma(aggregates)

        # Pre-compute mode_kappa_matrix for all (sigma, temp, gp) at once.
        # This depends only on RTA gamma, not on the LBTE solution.
        self._mode_kappa_matrix = _fill_mode_kappa_matrix(
            self._kappa_settings,
            self._frequencies,
            gamma_eff,
            aggregates,
        )
        self._mode_kappa_set_matrix = None

        num_mesh_points = int(np.prod(self._kappa_settings.mesh_numbers))
        prev_sigma = -1
        for i_sigma, i_temp in self._solver.solve_iter(aggregates):
            mkm = self._mode_kappa_matrix[i_sigma, i_temp]
            kappa_total = mkm.sum(axis=(0, 1, 2)) / num_mesh_points
            kappa_intra = np.einsum("ijjc->c", mkm) / num_mesh_points
            self._kappa_inter[i_sigma, i_temp] = kappa_total - kappa_intra
            if self._log_level:
                if i_sigma != prev_sigma:
                    log_sigma_header(self._kappa_settings.sigmas[i_sigma])
                    prev_sigma = i_sigma
                self._log_lbte_kappa_at(i_sigma, i_temp)

    # ------------------------------------------------------------------
    # Properties -- delegated to solver (LBTE intra-band results)
    # ------------------------------------------------------------------

    @property
    def solver(self) -> CollisionMatrixKernel:
        """Return the underlying CollisionMatrixKernel."""
        return self._solver

    # ------------------------------------------------------------------
    # Properties
    # ------------------------------------------------------------------

    @property
    def kappa(self) -> NDArray[np.double]:
        """Return total kappa (kappa_intra_exact + kappa_inter).

        Shape: (num_sigma, num_temp, 6).

        """
        return self._solver.kappa + self._kappa_inter

    @property
    def kappa_intra_exact(self) -> NDArray[np.double]:
        """Return intra-band kappa from LBTE exact solve.

        Shape: (num_sigma, num_temp, 6).

        """
        return self._solver.kappa

    @property
    def kappa_intra_RTA(self) -> NDArray[np.double]:
        """Return intra-band kappa from LBTE RTA.

        Shape: (num_sigma, num_temp, 6).

        """
        return self._solver.kappa_RTA

    @property
    def kappa_inter(self) -> NDArray[np.double] | None:
        """Return inter-band (off-diagonal) kappa.

        Shape: (num_sigma, num_temp, 6).

        """
        return self._kappa_inter

    @property
    def mode_kappa_matrix(self) -> NDArray[np.double] | None:
        """Return full band-pair kappa matrix.

        Shape: (num_sigma, num_temp, num_gp, num_band0, num_band, 6).

        """
        return self._mode_kappa_matrix

    @property
    def mode_kappa_set_matrix(self) -> NDArray[np.double] | None:
        """Return mode-kappa matrix averaged over pairs of degenerate sets.

        See ``_average_mode_kappa_matrix_over_sets``. It is computed at the
        first access after ``finalize``. The linewidths are those of RTA, as
        in ``mode_kappa_matrix``.

        Shape: (num_sigma, num_temp, num_gp, num_band0, num_band, 6).

        """
        if self._mode_kappa_matrix is None:
            return None
        if self._mode_kappa_set_matrix is None:
            self._mode_kappa_set_matrix = _average_mode_kappa_matrix_over_sets(
                self._mode_kappa_matrix,
                self._degenerate_ids,
                self._kappa_settings.grid_points,
            )
        return self._mode_kappa_set_matrix

    def get_extra_kappa_output(self) -> dict[str, NDArray[np.double] | None]:
        """Return extra LBTE kappa arrays keyed by HDF5 dataset name."""
        return {
            "kappa_inter": self._kappa_inter,
            "kappa_intra_exact": self._solver.kappa,
            "kappa_intra_RTA": self._solver.kappa_RTA,
        }

    # ------------------------------------------------------------------
    # Private
    # ------------------------------------------------------------------

    def _log_lbte_kappa_at(self, i_sigma: int, i_temp: int) -> None:
        """Print LBTE kappa for one (sigma, temperature) pair."""
        t = self._kappa_settings.temperatures[i_temp]
        if t <= 0:
            return

        kappa_intra = self._solver.kappa[i_sigma, i_temp]
        kappa_intra_RTA = self._solver.kappa_RTA[i_sigma, i_temp]
        kappa_inter = self._kappa_inter[i_sigma, i_temp]

        sigma = self._kappa_settings.sigmas[i_sigma]
        log_kappa_header(sigma, num_spaces=14, with_sigma_header=False)
        for label, values in [
            ("K_intra     ", kappa_intra),
            ("K_intra_RTA ", kappa_intra_RTA),
            ("K_inter     ", kappa_inter),
            ("K_TOT       ", kappa_intra + kappa_inter),
        ]:
            print(label + ("%7.1f " + " %10.3f" * 6) % ((t,) + tuple(values)))
        print("-" * 76, flush=True)
