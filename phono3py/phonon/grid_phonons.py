"""Phonons on the BZ grid."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Literal

import numpy as np
from numpy.typing import NDArray
from phonopy.harmonic.dynamical_matrix import DynamicalMatrix
from phonopy.phonon.degeneracy import get_degenerate_ids
from phonopy.phonon.grid import BZGrid

from phono3py.phonon.solver import (
    PhononData,
    run_phonon_solver_c,
    run_phonon_solver_rust,
    zero_gamma_acoustic_frequencies,
)


@dataclass(frozen=True)
class Phonons:
    """Frequencies, eigenvectors and degenerate sets of bands.

    The first axis of each array is the grid point when phonons at many grid
    points are stored. It does not exist for phonons at a single grid point.

    Attributes
    ----------
    frequencies : ndarray
        shape=(grid_points, num_band), dtype='double'
    eigenvectors : ndarray
        The columns are the eigenvectors.
        shape=(grid_points, num_band, num_band), dtype='cdouble'
    degenerate_ids : ndarray
        Smallest band index in the degenerate set of each band, see phonopy's
        get_degenerate_ids. shape=(grid_points, num_band), dtype='int64'

    """

    frequencies: NDArray[np.double]
    eigenvectors: NDArray[np.cdouble]
    degenerate_ids: NDArray[np.int64]


class GridPhonons:
    """Phonons on all BZ-grid points.

    The phonons on all grid points are solved at once when they are first
    needed. The phonons at Gamma have two kinds of values: those without NAC
    and those with NAC along a q-direction. The arrays hold the values without
    NAC at Gamma, unless those with NAC are selected by
    ``select_gamma_phonons``.

    Parameters
    ----------
    dynamical_matrix : DynamicalMatrix
        Dynamical matrix of the primitive cell.
    bz_grid : BZGrid
        BZ grid on which the phonons are solved.
    frequency_factor_to_THz : float
        Factor to convert frequencies to THz.
    lapack_zheev_uplo : str, optional
        'L' or 'U' passed to the eigenvalue solver. Default is 'L'.
    exclude_gamma_acoustic : bool, optional
        When True, the frequencies of the three acoustic modes at Gamma are
        set to zero. Default is False.
    lang : str, optional
        Backend, 'C', 'Python' or 'Rust'. Any value other than 'Rust' uses
        the C solver. Default is 'Rust'.

    """

    def __init__(
        self,
        dynamical_matrix: DynamicalMatrix,
        bz_grid: BZGrid,
        *,
        frequency_factor_to_THz: float,
        lapack_zheev_uplo: Literal["L", "U"] = "L",
        exclude_gamma_acoustic: bool = False,
        lang: Literal["C", "Python", "Rust"] = "Rust",
    ):
        """Init method."""
        self._dm = dynamical_matrix
        self._bz_grid = bz_grid
        self._frequency_factor_to_THz = frequency_factor_to_THz
        self._lapack_zheev_uplo: Literal["L", "U"] = lapack_zheev_uplo
        self._exclude_gamma_acoustic = exclude_gamma_acoustic
        self._lang = lang
        num_band = len(dynamical_matrix.primitive) * 3
        self._phonon_data = PhononData.allocate(len(bz_grid.addresses), num_band)
        self._solved = False
        self._gamma_phonons_without_nac: Phonons | None = None

    @property
    def bz_grid(self) -> BZGrid:
        """Return BZ grid."""
        return self._bz_grid

    @property
    def solved(self) -> bool:
        """Return whether the phonons on all grid points have been solved."""
        return self._solved

    @property
    def phonon_data(self) -> PhononData:
        """Return the arrays of phonons without solving them.

        The arrays are those used in this instance, not copies. They are zero
        before ``solve`` is called.

        """
        return self._phonon_data

    @property
    def phonons(self) -> Phonons:
        """Return the phonons on all grid points, solving them first if needed.

        The arrays are those used in this instance, not copies.

        """
        return Phonons(
            frequencies=self.frequencies,
            eigenvectors=self.eigenvectors,
            degenerate_ids=self.degenerate_ids,
        )

    @property
    def frequencies(self) -> NDArray[np.double]:
        """Return frequencies, solving the phonons first if needed.

        shape=(bz_grid_points, num_band), dtype='double'

        """
        self.solve()
        return self._phonon_data.frequencies

    @property
    def eigenvectors(self) -> NDArray[np.cdouble]:
        """Return eigenvectors, solving the phonons first if needed.

        The columns are the eigenvectors.
        shape=(bz_grid_points, num_band, num_band), dtype='cdouble'

        """
        self.solve()
        return self._phonon_data.eigenvectors

    @property
    def degenerate_ids(self) -> NDArray[np.int64]:
        """Return degenerate sets of bands, solving the phonons first if needed.

        See phonopy's get_degenerate_ids.
        shape=(bz_grid_points, num_band), dtype='int64'

        """
        self.solve()
        return self._phonon_data.degenerate_ids

    @property
    def frequencies_at_gamma_without_nac(self) -> NDArray[np.double]:
        """Return frequencies at Gamma without NAC, solving Gamma first if needed.

        The other grid points are not solved.
        shape=(num_band,), dtype='double'

        """
        if self._gamma_phonons_without_nac is None:
            self._solve_at(
                np.array([self._bz_grid.gp_Gamma], dtype="int64"), nac_q_direction=None
            )
            self._gamma_phonons_without_nac = self._copy_gamma_phonons()
        return self._gamma_phonons_without_nac.frequencies

    def set_phonons(
        self, frequencies: NDArray[np.double], eigenvectors: NDArray[np.cdouble]
    ) -> None:
        """Set the phonons on all grid points instead of solving them.

        The given phonons at Gamma are taken as those without NAC. The
        frequencies of the acoustic modes at Gamma are set to zero when
        ``exclude_gamma_acoustic`` is True.

        Parameters
        ----------
        frequencies : ndarray
            shape=(bz_grid_points, num_band), dtype='double'
        eigenvectors : ndarray
            shape=(bz_grid_points, num_band, num_band), dtype='cdouble'

        """
        self._phonon_data.frequencies[:] = frequencies
        self._phonon_data.eigenvectors[:] = eigenvectors
        self._phonon_data.phonon_done[:] = 1
        if self._exclude_gamma_acoustic:
            zero_gamma_acoustic_frequencies(
                self._phonon_data.frequencies,
                self._phonon_data.phonon_done,
                self._bz_grid.gp_Gamma,
            )
        self._phonon_data.degenerate_ids[:] = get_degenerate_ids(
            self._phonon_data.frequencies
        )
        self._gamma_phonons_without_nac = self._copy_gamma_phonons()
        self._solved = True

    def solve(self) -> None:
        """Solve the phonons on all grid points.

        Gamma is solved without NAC. Nothing is done when the phonons have
        already been solved.

        """
        if not self._solved:
            self._solve_at(
                np.arange(len(self._bz_grid.addresses), dtype="int64"),
                nac_q_direction=None,
            )
            self._gamma_phonons_without_nac = self._copy_gamma_phonons()
            self._solved = True

    def select_gamma_phonons(
        self, nac_q_direction: Sequence[float] | NDArray[np.double] | None
    ) -> None:
        """Select the phonons at Gamma with or without NAC.

        When nac_q_direction is None, the phonons at Gamma without NAC are
        written back to the arrays. Otherwise, the phonons at Gamma are solved
        again with NAC along nac_q_direction. The phonons on all grid points
        are solved first if needed.

        Parameters
        ----------
        nac_q_direction : array_like or None
            q-direction in reduced coordinates for NAC at Gamma, or None for
            no NAC.

        """
        self.solve()
        gp_Gamma = self._bz_grid.gp_Gamma
        if nac_q_direction is None:
            gamma_phonons = self._gamma_phonons_without_nac
            assert gamma_phonons is not None
            self._phonon_data.frequencies[gp_Gamma] = gamma_phonons.frequencies
            self._phonon_data.eigenvectors[gp_Gamma] = gamma_phonons.eigenvectors
            self._phonon_data.degenerate_ids[gp_Gamma] = gamma_phonons.degenerate_ids
        else:
            self._phonon_data.phonon_done[gp_Gamma] = 0
            self._solve_at(
                np.array([gp_Gamma], dtype="int64"),
                nac_q_direction=np.array(nac_q_direction, dtype="double"),
            )

    def _copy_gamma_phonons(self) -> Phonons:
        """Return a copy of the phonons at Gamma in the arrays."""
        gp_Gamma = self._bz_grid.gp_Gamma
        return Phonons(
            frequencies=self._phonon_data.frequencies[gp_Gamma].copy(),
            eigenvectors=self._phonon_data.eigenvectors[gp_Gamma].copy(),
            degenerate_ids=self._phonon_data.degenerate_ids[gp_Gamma].copy(),
        )

    def _solve_at(
        self,
        grid_points: NDArray[np.int64],
        nac_q_direction: NDArray[np.double] | None,
    ) -> None:
        """Solve the phonons at the grid points not solved yet."""
        solver = run_phonon_solver_rust if self._lang == "Rust" else run_phonon_solver_c
        solver(
            self._dm,
            self._phonon_data.frequencies,
            self._phonon_data.eigenvectors,
            self._phonon_data.phonon_done,
            grid_points,
            self._bz_grid.addresses,
            self._bz_grid.QDinv,
            self._frequency_factor_to_THz,
            nac_q_direction,
            self._lapack_zheev_uplo,
            exclude_gamma_acoustic=self._exclude_gamma_acoustic,
            degenerate_ids=self._phonon_data.degenerate_ids,
        )
