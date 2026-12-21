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

from phono3py.phonon.solver import run_phonon_solver_c, run_phonon_solver_rust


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
        exclude_gamma_acoustic: bool = False,
        lang: Literal["C", "Python", "Rust"] = "Rust",
    ):
        """Init method."""
        self._dm = dynamical_matrix
        self._bz_grid = bz_grid
        self._frequency_factor_to_THz = frequency_factor_to_THz
        self._exclude_gamma_acoustic = exclude_gamma_acoustic
        self._lang = lang
        self._phonons: Phonons | None = None

    @property
    def bz_grid(self) -> BZGrid:
        """Return BZ grid."""
        return self._bz_grid

    @property
    def solved(self) -> bool:
        """Return whether the phonons on all grid points have been solved."""
        return self._phonons is not None

    @property
    def phonons(self) -> Phonons:
        """Return the phonons on all grid points, solving them first if needed.

        The arrays are those used in this instance, not copies.

        """
        self.solve()
        assert self._phonons is not None
        return self._phonons

    @property
    def frequencies(self) -> NDArray[np.double]:
        """Return frequencies, solving the phonons first if needed.

        shape=(bz_grid_points, num_band), dtype='double'

        """
        return self.phonons.frequencies

    @property
    def eigenvectors(self) -> NDArray[np.cdouble]:
        """Return eigenvectors, solving the phonons first if needed.

        The columns are the eigenvectors.
        shape=(bz_grid_points, num_band, num_band), dtype='cdouble'

        """
        return self.phonons.eigenvectors

    @property
    def degenerate_ids(self) -> NDArray[np.int64]:
        """Return degenerate sets of bands, solving the phonons first if needed.

        See phonopy's get_degenerate_ids.
        shape=(bz_grid_points, num_band), dtype='int64'

        """
        return self.phonons.degenerate_ids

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
        num_grid = len(self._bz_grid.addresses)
        num_band = len(self._dm.primitive) * 3
        if np.shape(frequencies) != (num_grid, num_band) or np.shape(eigenvectors) != (
            num_grid,
            num_band,
            num_band,
        ):
            raise ValueError(
                "Shapes of frequencies and eigenvectors have to be "
                f"{(num_grid, num_band)} and {(num_grid, num_band, num_band)}."
            )
        self._phonons = self._replace_gamma(
            Phonons(
                frequencies=np.asarray(frequencies, dtype="double"),
                eigenvectors=np.asarray(eigenvectors, dtype="cdouble"),
                degenerate_ids=get_degenerate_ids(frequencies),
            ),
            self.solve_gamma(),
        )

    def solve(self) -> None:
        """Solve the phonons on all grid points.

        Gamma is solved without NAC. Nothing is done when the phonons have
        already been solved.

        """
        if self._phonons is None:
            self._phonons = self._run_solver(self._bz_grid.addresses, None)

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
        phonons = self._run_solver(np.zeros((1, 3), dtype="int64"), nac_q_direction)
        return Phonons(
            frequencies=phonons.frequencies[0],
            eigenvectors=phonons.eigenvectors[0],
            degenerate_ids=phonons.degenerate_ids[0],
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
        grid_phonons = copy.copy(self)
        grid_phonons._phonons = self._replace_gamma(
            self.phonons, self.solve_gamma(nac_q_direction)
        )
        return grid_phonons

    def _replace_gamma(self, phonons: Phonons, gamma_phonons: Phonons) -> Phonons:
        """Return a copy of phonons in which those at Gamma are replaced."""
        gp_Gamma = self._bz_grid.gp_Gamma
        assert gp_Gamma is not None
        frequencies = phonons.frequencies.copy()
        eigenvectors = phonons.eigenvectors.copy()
        degenerate_ids = phonons.degenerate_ids.copy()
        frequencies[gp_Gamma] = gamma_phonons.frequencies
        eigenvectors[gp_Gamma] = gamma_phonons.eigenvectors
        degenerate_ids[gp_Gamma] = gamma_phonons.degenerate_ids
        return Phonons(
            frequencies=frequencies,
            eigenvectors=eigenvectors,
            degenerate_ids=degenerate_ids,
        )

    def _run_solver(
        self,
        addresses: NDArray[np.int64],
        nac_q_direction: Sequence[float] | NDArray[np.double] | None,
    ) -> Phonons:
        """Solve and return the phonons at the grid addresses."""
        solver = run_phonon_solver_c if self._lang == "C" else run_phonon_solver_rust
        frequencies, eigenvectors = solver(
            self._dm,
            addresses,
            self._bz_grid.QDinv,
            frequency_conversion_factor=self._frequency_factor_to_THz,
            nac_q_direction=nac_q_direction,
            exclude_gamma_acoustic=self._exclude_gamma_acoustic,
        )
        return Phonons(
            frequencies=frequencies,
            eigenvectors=eigenvectors,
            degenerate_ids=get_degenerate_ids(frequencies),
        )
