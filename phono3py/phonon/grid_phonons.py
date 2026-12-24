"""Phonons on the BZ grid."""

from __future__ import annotations

import copy
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Literal

import numpy as np
from numpy.typing import NDArray
from phonopy.harmonic.dynamical_matrix import (
    DynamicalMatrix,
    NacParams,
    get_dynamical_matrix,
)
from phonopy.phonon.degeneracy import get_degenerate_ids
from phonopy.phonon.grid import BZGrid
from phonopy.phonon.symmetry_adapted_modes import is_symmetry_adapted_available
from phonopy.physical_units import get_physical_units
from phonopy.structure.atoms import PhonopyAtoms
from phonopy.structure.cells import Primitive
from phonopy.structure.symmetry import Symmetry

from phono3py._lang import resolve_lang
from phono3py.phonon.solver import (
    run_phonon_solver_by_symmetry,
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
    fc2 : ndarray
        Second-order force constants.
        shape=(atoms in supercell, atoms in supercell, 3, 3) or
        (atoms in primitive, atoms in supercell, 3, 3), dtype='double'
    supercell : PhonopyAtoms
        Supercell of fc2.
    primitive : Primitive
        Primitive cell of the supercell of fc2.
    bz_grid : BZGrid
        BZ grid on which the phonons are solved.
    nac_params : dict, optional
        Parameters of the non-analytical term correction. If None, it is not
        applied.
    frequency_factor_to_THz : float, optional
        Factor to convert frequencies to THz. If None,
        ``get_physical_units().DefaultToTHz``.
    frequency_scale_factor : float, optional
        Factor multiplied to all phonon frequencies. If None, not scaled.
    decimals : int, optional
        Number of decimals to which the dynamical matrices are rounded. If
        None, not rounded.
    exclude_gamma_acoustic : bool, optional
        When True, the frequencies of the three modes at Gamma with the
        smallest absolute values are set to zero after the phonons are solved.
        The acoustic modes at Gamma are then zero on every platform, instead of
        small nonzero values from rounding. Default is False.
    primitive_symmetry : Symmetry, optional
        Symmetry of the primitive cell. It is needed when is_symmetry_adapted is
        True, and is not used otherwise.
    is_symmetry_adapted : bool, optional
        When True, the degenerate bands at each q-point are found from the
        symmetry of the q-point, not from how close the frequencies are, and
        they have the same frequency. It is not used, with a warning, when
        phonopy's ``is_symmetry_adapted_available`` returns False. Default is
        False.
    lang : str, optional
        Backend, 'C', 'Python' or 'Rust'. 'Python' uses the Rust solver.
        Default is 'Rust'.

    """

    def __init__(
        self,
        fc2: NDArray[np.double],
        supercell: PhonopyAtoms,
        primitive: Primitive,
        bz_grid: BZGrid,
        *,
        nac_params: NacParams | None = None,
        frequency_factor_to_THz: float | None = None,
        frequency_scale_factor: float | None = None,
        decimals: int | None = None,
        exclude_gamma_acoustic: bool = False,
        primitive_symmetry: Symmetry | None = None,
        is_symmetry_adapted: bool = False,
        lang: Literal["C", "Python", "Rust"] = "Rust",
    ):
        """Init method."""
        if lang in ("C", "Rust"):
            lang = resolve_lang(lang)
        self._lang: Literal["C", "Python", "Rust"] = lang
        self._dm = get_dynamical_matrix(
            fc2,
            supercell,
            primitive,
            nac_params=nac_params,
            frequency_scale_factor=frequency_scale_factor,
            decimals=decimals,
            lang="Rust" if lang == "Rust" else "C",
        )
        self._bz_grid = bz_grid
        if frequency_factor_to_THz is None:
            self._frequency_factor_to_THz = get_physical_units().DefaultToTHz
        else:
            self._frequency_factor_to_THz = frequency_factor_to_THz
        self._frequency_scale_factor = frequency_scale_factor
        self._exclude_gamma_acoustic = exclude_gamma_acoustic
        if is_symmetry_adapted and primitive_symmetry is None:
            raise ValueError("is_symmetry_adapted needs primitive_symmetry.")
        self._primitive_symmetry = primitive_symmetry
        self._is_symmetry_adapted = (
            is_symmetry_adapted
            and primitive_symmetry is not None
            and is_symmetry_adapted_available(self._dm, primitive_symmetry)
        )
        self._phonons: Phonons | None = None

    @property
    def dynamical_matrix(self) -> DynamicalMatrix:
        """Return the DynamicalMatrix instance."""
        return self._dm

    @property
    def bz_grid(self) -> BZGrid:
        """Return BZ grid."""
        return self._bz_grid

    @property
    def frequency_factor_to_THz(self) -> float:
        """Return the factor to convert frequencies to THz."""
        return self._frequency_factor_to_THz

    @property
    def frequency_scale_factor(self) -> float | None:
        """Return the factor multiplied to all phonon frequencies."""
        return self._frequency_scale_factor

    @property
    def exclude_gamma_acoustic(self) -> bool:
        """Return whether acoustic frequencies at Gamma are set to zero."""
        return self._exclude_gamma_acoustic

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

        The degenerate bands of the given phonons are found from how close the
        frequencies are, also when is_symmetry_adapted is True.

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
        if self._is_symmetry_adapted:
            assert self._primitive_symmetry is not None
            frequencies, eigenvectors, degenerate_ids = run_phonon_solver_by_symmetry(
                self._dm,
                addresses,
                self._bz_grid.QDinv,
                self._primitive_symmetry,
                frequency_conversion_factor=self._frequency_factor_to_THz,
                nac_q_direction=nac_q_direction,
                exclude_gamma_acoustic=self._exclude_gamma_acoustic,
            )
        else:
            solver = (
                run_phonon_solver_c if self._lang == "C" else run_phonon_solver_rust
            )
            frequencies, eigenvectors = solver(
                self._dm,
                addresses,
                self._bz_grid.QDinv,
                frequency_conversion_factor=self._frequency_factor_to_THz,
                nac_q_direction=nac_q_direction,
                exclude_gamma_acoustic=self._exclude_gamma_acoustic,
            )
            degenerate_ids = get_degenerate_ids(frequencies)
        return Phonons(
            frequencies=frequencies,
            eigenvectors=eigenvectors,
            degenerate_ids=degenerate_ids,
        )
