"""Phonons on the BZ grid."""

from __future__ import annotations

import copy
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
    needed. Those at Gamma are without NAC, except in the instance made by
    ``copy_with_nac``.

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
        Backend, 'C', 'Python' or 'Rust'. 'Python' uses the Rust solver.
        Default is 'Rust'.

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

    def set_phonons(
        self, frequencies: NDArray[np.double], eigenvectors: NDArray[np.cdouble]
    ) -> None:
        """Set the phonons on all grid points and recalculate those at Gamma.

        The phonons at Gamma are recalculated here without NAC, because the
        given ones may have been calculated with NAC along a q-direction.

        Parameters
        ----------
        frequencies : ndarray
            shape=(bz_grid_points, num_band), dtype='double'
        eigenvectors : ndarray
            shape=(bz_grid_points, num_band, num_band), dtype='cdouble'

        """
        self._phonon_data.frequencies[:] = frequencies
        self._phonon_data.eigenvectors[:] = eigenvectors
        gp_Gamma = self._bz_grid.gp_Gamma
        assert gp_Gamma is not None
        gamma_phonons = self.solve_gamma()
        self._phonon_data.frequencies[gp_Gamma] = gamma_phonons.frequencies
        self._phonon_data.eigenvectors[gp_Gamma] = gamma_phonons.eigenvectors
        self._phonon_data.degenerate_ids[:] = get_degenerate_ids(
            self._phonon_data.frequencies
        )
        self._phonon_data.phonon_done[:] = 1
        self._solved = True

    def solve(self) -> None:
        """Solve the phonons on all grid points.

        Gamma is solved without NAC. Nothing is done when the phonons have
        already been solved.

        """
        if not self._solved:
            self._run_solver(self._phonon_data, self._bz_grid.addresses, None)
            self._solved = True

    def solve_gamma(
        self, nac_q_direction: Sequence[float] | NDArray[np.double] | None = None
    ) -> Phonons:
        """Solve and return the phonons at Gamma.

        The phonons stored in this instance are neither used nor changed.

        Parameters
        ----------
        nac_q_direction : array_like or None, optional
            q-direction in reduced coordinates for NAC at Gamma. Default is
            None, which means no NAC.

        Returns
        -------
        Phonons
            Phonons at a single grid point. The arrays do not have the axis of
            grid points.

        """
        num_band = self._phonon_data.frequencies.shape[1]
        gamma_data = PhononData.allocate(1, num_band)
        self._run_solver(
            gamma_data, np.zeros((1, 3), dtype="int64", order="C"), nac_q_direction
        )
        return Phonons(
            frequencies=gamma_data.frequencies[0],
            eigenvectors=gamma_data.eigenvectors[0],
            degenerate_ids=gamma_data.degenerate_ids[0],
        )

    def copy_with_nac(
        self, nac_q_direction: Sequence[float] | NDArray[np.double]
    ) -> GridPhonons:
        """Return a copy whose phonons at Gamma are with NAC along a q-direction.

        The phonons on all grid points are solved first if needed. The phonons
        in this instance are not changed.

        Parameters
        ----------
        nac_q_direction : array_like
            q-direction in reduced coordinates for NAC at Gamma. shape=(3,)

        """
        gp_Gamma = self._bz_grid.gp_Gamma
        assert gp_Gamma is not None
        self.solve()
        phonon_data = self._phonon_data.copy()
        gamma_phonons = self.solve_gamma(nac_q_direction)
        phonon_data.frequencies[gp_Gamma] = gamma_phonons.frequencies
        phonon_data.eigenvectors[gp_Gamma] = gamma_phonons.eigenvectors
        phonon_data.degenerate_ids[gp_Gamma] = gamma_phonons.degenerate_ids
        grid_phonons = copy.copy(self)
        grid_phonons._phonon_data = phonon_data
        return grid_phonons

    def _run_solver(
        self,
        phonon_data: PhononData,
        addresses: NDArray[np.int64],
        nac_q_direction: Sequence[float] | NDArray[np.double] | None,
    ) -> None:
        """Solve the phonons at the grid addresses and store them in phonon_data."""
        solver = run_phonon_solver_c if self._lang == "C" else run_phonon_solver_rust
        solver(
            self._dm,
            phonon_data.frequencies,
            phonon_data.eigenvectors,
            phonon_data.phonon_done,
            np.arange(len(addresses), dtype="int64"),
            addresses,
            self._bz_grid.QDinv,
            self._frequency_factor_to_THz,
            nac_q_direction,
            self._lapack_zheev_uplo,
            exclude_gamma_acoustic=self._exclude_gamma_acoustic,
            degenerate_ids=phonon_data.degenerate_ids,
        )
