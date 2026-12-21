# SPDX-License-Identifier: BSD-3-Clause
"""Isotope scattering calculation."""

from __future__ import annotations

import warnings
from collections.abc import Sequence
from typing import Literal

import numpy as np
from numpy.typing import NDArray
from phonopy.harmonic.dynamical_matrix import DynamicalMatrix, get_dynamical_matrix
from phonopy.phonon.degeneracy import get_degenerate_ids
from phonopy.phonon.grid import BZGrid
from phonopy.phonon.tetrahedron_method import (
    TetrahedronMethod,
    get_integration_weights,
    get_tetrahedra_frequencies,
    get_tetrahedra_relative_gr_grid_address,
)
from phonopy.physical_units import get_physical_units
from phonopy.structure.atomic_data import get_atomic_data
from phonopy.structure.atoms import PhonopyAtoms, split_symbol_and_index
from phonopy.structure.cells import Primitive
from phonopy.structure.symmetry import Symmetry

from phono3py._lang import log_dispatch, resolve_lang
from phono3py.phonon.degeneracy import average_over_degenerate_sets
from phono3py.phonon.func import gaussian
from phono3py.phonon.grid_phonons import GridPhonons, Phonons
from phono3py.phonon.solver import PhononData, zero_gamma_acoustic_frequencies

# Shift of frequency points in THz, see use_two_sided_weights of Isotope.
_FREQUENCY_POINT_SHIFT = 1e-12


# REMOVE-AT-V5
def get_unique_grid_points(
    grid_points: NDArray[np.int64],
    bz_grid: BZGrid,
    symmetrize_tetrahedra: bool = False,
    lang: Literal["C", "Rust"] = "Rust",
) -> NDArray[np.int64]:
    """Collect grid points on tetrahedron vertices around input grid points.

    Find grid points of 24 tetrahedra around each grid point and
    collect those grid points that are unique.

    Parameters
    ----------
    grid_points : array_like
        Grid point indices.
    bz_grid : BZGrid
        Grid information in reciprocal space.
    symmetrize_tetrahedra : bool, optional, default=False
        Use the vertices of the 24 tetrahedra rotated by all the point-group
        operations.

    Returns
    -------
    ndarray
        Unique grid points on tetrahedron vertices around input grid points.
        shape=(unique_grid_points, ), dtype='int64'.

    """
    lang = resolve_lang(lang)
    _grid_points = np.ascontiguousarray(grid_points, dtype="int64")
    relative_grid_address = get_tetrahedra_relative_gr_grid_address(
        bz_grid, symmetrize_tetrahedra=symmetrize_tetrahedra
    )
    unique_vertices = np.array(
        np.unique(relative_grid_address.reshape(-1, 3), axis=0),
        dtype="int64",
        order="C",
    )
    neighboring_grid_points = np.zeros(
        len(unique_vertices) * len(_grid_points), dtype="int64"
    )
    args = (
        neighboring_grid_points,
        _grid_points,
        unique_vertices,
        bz_grid.D_diag,
        bz_grid.addresses,
        bz_grid.gp_map,
        bz_grid.store_dense_gp_map * 1 + 1,
    )
    if lang == "Rust":
        import phonors  # type: ignore[import-untyped]

        phonors.neighboring_grid_points(*args)
    else:
        import phono3py._phono3py as phono3c  # type: ignore

        phono3c.neighboring_grid_points(*args)

    return np.array(np.unique(neighboring_grid_points), dtype="int64")


def get_isotope_symbol(symbol: str) -> str:
    """Return the element symbol used to look up isotope data.

    A labeled symbol such as "B1" gives "B". A symbol that is not a single
    element with an optional index, such as "GeSn" of a merged mixed-species
    site, is returned unchanged.

    """
    try:
        element, _ = split_symbol_and_index(symbol)
    except RuntimeError:
        return symbol
    return element


def get_mass_variances(
    primitive: PhonopyAtoms | None = None,
    symbols: Sequence[str] | None = None,
    isotope_data: dict | None = None,
) -> NDArray[np.double]:
    """Calculate mass variances.

    The isotope data of a symbol is taken from ``isotope_data`` by the symbol
    itself (e.g. "B1"), then from ``isotope_data`` by its element (e.g. "B"),
    and otherwise from the database of phonopy by its element.

    """
    _symbols: Sequence[str]
    if primitive is not None:
        _symbols = primitive.symbols
    elif symbols is not None:
        _symbols = symbols
    else:
        raise RuntimeError("primitive or symbols have to be given.")

    _isotope_data = {}
    phonopy_isotope_data = get_atomic_data().isotope_data
    for s in _symbols:
        element = get_isotope_symbol(s)
        if isotope_data is not None and s in isotope_data:
            _isotope_data[s] = isotope_data[s]
        elif isotope_data is not None and element in isotope_data:
            _isotope_data[s] = isotope_data[element]
        else:
            _isotope_data[s] = phonopy_isotope_data[element]

    mass_variances = []
    for s in _symbols:
        masses = np.array([x[1] for x in _isotope_data[s]])
        fractions = np.array([x[2] for x in _isotope_data[s]])
        m_ave = np.dot(masses, fractions)
        g = np.dot(fractions, (1 - masses / m_ave) ** 2)
        mass_variances.append(g)

    return np.array(mass_variances, dtype="double")


class Isotope:
    """Isotope scattering calculation class."""

    def __init__(
        self,
        mesh: float | NDArray[np.int64] | Sequence[int] | Sequence[Sequence[int]],
        primitive: Primitive,
        mass_variances: Sequence[float]
        | NDArray[np.double]
        | None = None,  # length of list is num_atom.
        isotope_data: dict | None = None,
        band_indices: Sequence[int] | NDArray[np.int64] | None = None,
        sigma: float | None = None,
        bz_grid: BZGrid | None = None,
        frequency_factor_to_THz: float | None = None,
        use_grg: bool = False,
        symprec: float = 1e-5,
        cutoff_frequency: float | None = None,
        lapack_zheev_uplo: Literal["L", "U"] | None = None,  # REMOVE-AT-V5
        symmetrize_tetrahedra: bool = False,
        average_degenerate_weights: bool = False,
        exclude_gamma_acoustic: bool = False,
        use_two_sided_weights: bool = False,
        lang: Literal["C", "Python", "Rust"] = "Rust",
    ):
        """Init method.

        Parameters
        ----------
        mesh : float or array_like
            Sampling mesh, given as a length, three mesh numbers, or a grid
            matrix. shape=(3,) or (3, 3). It is used only when ``bz_grid`` is
            None.
        primitive : Primitive
            Primitive cell.
        mass_variances : array_like, optional
            Mass variance of each atom in the primitive cell,
            sum_i f_i (1 - m_i / m_ave)^2 over the isotopes i with fraction f_i
            and mass m_i. If None, computed by ``get_mass_variances`` from
            ``isotope_data``. shape=(atoms,), dtype='double'
        isotope_data : dict, optional
            Isotopes of each element, overriding phonopy's data, e.g.,
            ``{"Si": [(28, 27.977, 0.922), (29, 28.976, 0.047),
            (30, 29.974, 0.031)]}`` with (mass number, mass, fraction). Used
            only when ``mass_variances`` is None.
        band_indices : array_like, optional
            Bands at which the scattering rate is calculated. If None, all
            bands. shape=(bands,), dtype='int64'
        sigma : float, optional
            Width of the Gaussian smearing in THz. If None, the tetrahedron
            method is used.
        bz_grid : BZGrid, optional
            Grid in reciprocal space. If None, built from ``mesh`` and the
            symmetry of ``primitive``.
        frequency_factor_to_THz : float, optional
            Factor that converts the phonon frequencies to THz. If None,
            ``get_physical_units().DefaultToTHz``.
        use_grg : bool, optional, default=False
            Use a generalized regular grid when ``bz_grid`` is built here.
        symprec : float, optional, default=1e-5
            Tolerance of the symmetry search when ``bz_grid`` is built here.
        cutoff_frequency : float, optional
            Phonon modes with frequency below this value in THz are left out.
            If None, 0.
        lapack_zheev_uplo : str, optional
            Deprecated. It has no effect and will be removed in v5.0.
        symmetrize_tetrahedra : bool, optional, default=False
            When True, the integration weights of the tetrahedron method are
            averaged over the 24 tetrahedra rotated by all the point-group
            operations. The 24 tetrahedra are cut along one main diagonal, so
            the weights can differ between symmetrically equivalent q-points.
            Averaging removes the difference. Not available with
            ``lang='C'``.
        average_degenerate_weights : bool, optional, default=False
            When True, the integration weights of the tetrahedron method are
            averaged over each set of degenerate bands at the given grid point
            and over each set of degenerate bands at every q'. The tetrahedron
            method lifts the degeneracy of the bands on the tetrahedron
            vertices, so the weights differ among degenerate bands and the
            result depends on the choice of eigenvectors in the degenerate
            subspaces. The scattering rates are also averaged over each set of
            degenerate bands at the given grid point. All bands are calculated
            internally, then ``band_indices`` are selected. Used only with
            the tetrahedron method (``sigma=None``). Since the modes at Gamma
            with frequencies below ``cutoff_frequency`` are left out, use it
            with ``exclude_gamma_acoustic=True`` or a positive
            ``cutoff_frequency`` to remove the dependence on the eigenvectors
            of the acoustic modes at Gamma.
        exclude_gamma_acoustic : bool, optional, default=False
            When True, the frequencies of the three modes at Gamma with the
            smallest absolute values are set to zero after the phonons are
            solved or set. The acoustic modes at Gamma are then zero on every
            platform, instead of small nonzero values from rounding.
        use_two_sided_weights : bool, optional, default=False
            When True, the integration weights of the tetrahedron method are
            the mean of those at the frequency points shifted by -1e-12 and
            +1e-12 THz. The frequency points equal vertex frequencies at the
            grid point and at q' equivalent to it by symmetry, but only up to
            rounding errors of about 1e-14 THz, on which the weights then
            depend. The shift is larger than these errors and smaller than
            THM_EPSILON (1e-10) of the tetrahedron method. Used only with the
            tetrahedron method (``sigma=None``).
        lang : str, optional, default='Rust'
            Backend, 'C', 'Python' or 'Rust'.

        """
        # REMOVE-AT-V5
        if lapack_zheev_uplo is not None:
            warnings.warn(
                "lapack_zheev_uplo parameter is deprecated and will be removed in "
                "v5.0. It has no effect.",
                DeprecationWarning,
                stacklevel=2,
            )

        self._mesh = mesh
        if mass_variances is None:
            self._mass_variances = get_mass_variances(
                primitive, isotope_data=isotope_data
            )
        else:
            self._mass_variances = np.array(mass_variances, dtype="double")
        self._primitive = primitive
        self._sigma = sigma
        self._symprec = symprec
        if cutoff_frequency is None:
            self._cutoff_frequency = 0.0
        else:
            self._cutoff_frequency = cutoff_frequency
        if frequency_factor_to_THz is None:
            self._frequency_factor_to_THz = get_physical_units().DefaultToTHz
        else:
            self._frequency_factor_to_THz = frequency_factor_to_THz
        self._symmetrize_tetrahedra = symmetrize_tetrahedra
        self._average_degenerate_weights = average_degenerate_weights
        self._exclude_gamma_acoustic = exclude_gamma_acoustic
        self._use_two_sided_weights = use_two_sided_weights
        if lang in ("C", "Rust"):
            lang = resolve_lang(lang)
        self._lang: Literal["C", "Python", "Rust"] = lang
        log_dispatch(lang, "Isotope.__init__")
        self._nac_q_direction: NDArray[np.double] | None = None

        self._grid_phonons: GridPhonons | None = None
        self._given_phonons: Phonons | None = None
        # Used only in run() at Gamma with the q-direction.
        self._phonons_with_nac: Phonons | None = None
        self._dm: DynamicalMatrix | None = None
        self._gamma: NDArray[np.double] | None = None
        self._integration_weights: NDArray[np.double] | None = None

        num_band = len(self._primitive) * 3
        self._band_indices: NDArray[np.int64]
        if band_indices is None:
            self._band_indices = np.arange(num_band, dtype="int64")
        else:
            self._band_indices = np.array(band_indices, dtype="int64")

        if bz_grid is None:
            primitive_symmetry = Symmetry(self._primitive, self._symprec)
            self._bz_grid = BZGrid(
                self._mesh,
                lattice=self._primitive.cell,
                symmetry_dataset=primitive_symmetry.dataset,
                use_grg=use_grg,
                lang="Rust" if self._lang == "Rust" else "C",
            )
        else:
            self._bz_grid = bz_grid

    def set_grid_point(self, grid_point: int) -> None:
        """Set grid point at which isotope scattering is calculated."""
        self._grid_point = grid_point

    def run(self) -> None:
        """Run isotope scattering calculation.

        The backend is selected by ``self._lang`` set at construction.

        """
        self._set_phonons_with_nac()
        if self._lang == "C":
            self._run_c()
        elif self._lang == "Rust":
            self._run_rust()
        else:
            self._run_py()
        self._phonons_with_nac = None

    @property
    def sigma(self) -> float | None:
        """Setter and getter of smearing width."""
        return self._sigma

    @sigma.setter
    def sigma(self, sigma: float | None) -> None:
        if sigma is None:
            self._sigma = None
        else:
            self._sigma = float(sigma)

    @property
    def dynamical_matrix(self) -> DynamicalMatrix | None:
        """Return DynamicalMatrix* class instance."""
        return self._dm

    @property
    def band_indices(self) -> NDArray[np.int64]:
        """Return specified band indices."""
        return self._band_indices

    @property
    def gamma(self) -> NDArray[np.double] | None:
        """Return scattering strength."""
        return self._gamma

    @property
    def bz_grid(self) -> BZGrid:
        """Return BZgrid class instance."""
        return self._bz_grid

    @property
    def symmetrize_tetrahedra(self) -> bool:
        """Return whether tetrahedron weights are averaged over the point group."""
        return self._symmetrize_tetrahedra

    @property
    def average_degenerate_weights(self) -> bool:
        """Return whether tetrahedron weights are averaged over degenerate bands."""
        return self._average_degenerate_weights

    @property
    def exclude_gamma_acoustic(self) -> bool:
        """Return whether the acoustic frequencies at Gamma are set to zero."""
        return self._exclude_gamma_acoustic

    @property
    def mass_variances(self) -> NDArray[np.double]:
        """Return mass variances."""
        return self._mass_variances

    @property
    def phonons(self) -> Phonons | None:
        """Return phonons on all grid points, solving them first if needed.

        The phonons given by set_phonons() are returned if they exist. None
        before set_phonons() or init_dynamical_matrix() is called. The arrays
        in the returned Phonons are those used in this instance, not copies.
        The phonons solved in this instance are without NAC at Gamma.

        """
        if self._given_phonons is not None:
            return self._given_phonons
        if self._grid_phonons is not None:
            return self._grid_phonons.phonons
        return None

    # REMOVE-AT-V5
    def get_phonons(
        self,
    ) -> tuple[
        NDArray[np.double] | None, NDArray[np.cdouble] | None, NDArray[np.byte] | None
    ]:
        """Return frequencies, eigenvectors and phonon_done on grid.

        This method is deprecated and will be removed in v5.0. Use the
        ``phonons`` property.

        """
        warnings.warn(
            "get_phonons() is deprecated and will be removed in v5.0. "
            "Use the phonons property.",
            DeprecationWarning,
            stacklevel=2,
        )
        phonons = self.phonons
        if phonons is None:
            return None, None, None
        phonon_done = np.ones(len(phonons.frequencies), dtype="byte")
        return phonons.frequencies, phonons.eigenvectors, phonon_done

    def set_phonons(
        self,
        phonons: Phonons | PhononData | NDArray[np.double],
        eigenvectors: NDArray[np.cdouble] | None = None,
        phonon_done: NDArray[np.byte] | None = None,
        dm: DynamicalMatrix | None = None,
    ) -> None:
        """Set phonons on all grid points instead of solving them.

        The arrays in ``phonons`` are used as they are, not copied. When
        ``exclude_gamma_acoustic`` is True, ``frequencies`` and
        ``degenerate_ids`` are copied before the acoustic modes at Gamma are set
        to zero.

        Passing frequencies, eigenvectors and phonon_done as separate arrays
        is deprecated and will be removed in v5.0. Pass a Phonons instance.

        Parameters
        ----------
        phonons : Phonons or PhononData
            Phonons on the BZ grid of this instance. PhononData is deprecated
            and will be removed in v5.0. Frequencies when the deprecated form
            is used.
        eigenvectors : ndarray, optional
            Deprecated. Eigenvectors on the BZ grid.
        phonon_done : ndarray, optional
            Deprecated. It has to be 1 at all grid points.
        dm : DynamicalMatrix, optional
            Deprecated. It has no effect and will be removed in v5.0.

        """
        # REMOVE-AT-V5
        if dm is not None:
            warnings.warn(
                "dm parameter is deprecated and will be removed in v5.0. It has no "
                "effect.",
                DeprecationWarning,
                stacklevel=2,
            )

        # REMOVE-AT-V5
        if isinstance(phonons, PhononData):
            warnings.warn(
                "Passing PhononData to set_phonons() is deprecated, and PhononData "
                "will be removed in v5.0. Pass a Phonons instance.",
                DeprecationWarning,
                stacklevel=2,
            )
            _check_all_phonons_solved(phonons.phonon_done)
            phonons = Phonons(
                frequencies=phonons.frequencies,
                eigenvectors=phonons.eigenvectors,
                degenerate_ids=phonons.degenerate_ids,
            )
        # REMOVE-AT-V5
        elif not isinstance(phonons, Phonons):
            if eigenvectors is None or phonon_done is None:
                raise TypeError(
                    "set_phonons() takes a Phonons instance, or frequencies, "
                    "eigenvectors and phonon_done."
                )
            warnings.warn(
                "set_phonons(frequencies, eigenvectors, phonon_done) is deprecated "
                "and will be removed in v5.0. Pass a Phonons instance.",
                DeprecationWarning,
                stacklevel=2,
            )
            _check_all_phonons_solved(phonon_done)
            phonons = Phonons(
                frequencies=phonons,
                eigenvectors=eigenvectors,
                degenerate_ids=get_degenerate_ids(phonons),
            )

        if self._exclude_gamma_acoustic:
            phonons = self._exclude_gamma_acoustic_modes(phonons)
        self._given_phonons = phonons

    def init_dynamical_matrix(
        self,
        fc2: NDArray[np.double],
        supercell: PhonopyAtoms,
        primitive: Primitive,
        nac_params: dict | None = None,
        frequency_scale_factor: float | None = None,
        decimals: int | None = None,
    ) -> None:
        """Initialize dynamical matrix.

        Phonons solved or set before are discarded. They are solved again when
        they are needed.

        """
        self._primitive = primitive
        self._dm = get_dynamical_matrix(
            fc2,
            supercell,
            primitive,
            nac_params=nac_params,
            frequency_scale_factor=frequency_scale_factor,
            decimals=decimals,
            lang="Rust" if self._lang == "Rust" else "C",
        )
        self._given_phonons = None
        self._grid_phonons = GridPhonons(
            self._dm,
            self._bz_grid,
            frequency_factor_to_THz=self._frequency_factor_to_THz,
            exclude_gamma_acoustic=self._exclude_gamma_acoustic,
            lang="C" if self._lang == "C" else "Rust",
        )

    def set_nac__qdirection(
        self, nac_q_direction: Sequence[float] | NDArray[np.double] | None = None
    ) -> None:
        """Set q-direction at q->0 used for NAC.

        It is used only when Gamma is the grid point. It is not used for the
        phonons given by set_phonons().

        """
        self._nac_q_direction = (
            np.array(nac_q_direction, dtype="double")
            if nac_q_direction is not None
            else None
        )

    def _get_phonons(self) -> Phonons:
        """Return phonons used in run(), or raise if they can not be obtained."""
        phonons = self._phonons_with_nac or self.phonons
        if phonons is None:
            raise RuntimeError(
                "Phonons are not available. Call init_dynamical_matrix() or "
                "set_phonons() first."
            )
        return phonons

    def _set_phonons_with_nac(self) -> None:
        """Make the phonons with NAC at Gamma, or discard them if not needed.

        NAC along the q-direction is used only when Gamma is the grid point,
        and not for the phonons given by set_phonons().

        """
        self._phonons_with_nac = None
        if (
            self._given_phonons is None
            and self._grid_phonons is not None
            and self._nac_q_direction is not None
            and self._grid_point == self._bz_grid.gp_Gamma
        ):
            grid_phonons = self._grid_phonons.copy_with_nac(self._nac_q_direction)
            self._phonons_with_nac = grid_phonons.phonons

    def _exclude_gamma_acoustic_modes(self, phonons: Phonons) -> Phonons:
        """Return phonons whose acoustic frequencies at Gamma are zero.

        The eigenvectors are shared with the given phonons.

        """
        gp_Gamma = self._bz_grid.gp_Gamma
        assert gp_Gamma is not None
        frequencies = phonons.frequencies.copy()
        degenerate_ids = phonons.degenerate_ids.copy()
        zero_gamma_acoustic_frequencies(frequencies, gp_Gamma)
        degenerate_ids[gp_Gamma] = get_degenerate_ids(frequencies[[gp_Gamma]])[0]
        return Phonons(
            frequencies=frequencies,
            eigenvectors=phonons.eigenvectors,
            degenerate_ids=degenerate_ids,
        )

    # REMOVE-AT-V5
    def _run_c(self) -> None:
        phonons = self._get_phonons()
        import phono3py._phono3py as phono3c  # type: ignore

        calc_band_indices = self._get_calc_band_indices()
        gamma = np.zeros(len(calc_band_indices), dtype="double")
        weights_in_bzgp = np.ones(len(self._bz_grid.addresses), dtype="double")
        if self._sigma is None:
            self._set_integration_weights(lang=self._lang)
            phono3c.thm_isotope_strength(
                gamma,
                self._grid_point,
                self._bz_grid.grg2bzg,
                weights_in_bzgp,
                self._mass_variances,
                phonons.frequencies,
                phonons.eigenvectors,
                calc_band_indices,
                self._integration_weights,
                self._cutoff_frequency,
            )
        else:
            phono3c.isotope_strength(
                gamma,
                self._grid_point,
                self._bz_grid.grg2bzg,
                weights_in_bzgp,
                self._mass_variances,
                phonons.frequencies,
                phonons.eigenvectors,
                calc_band_indices,
                self._sigma,
                self._cutoff_frequency,
            )

        self._gamma = self._finalize_gamma(gamma / np.prod(self._bz_grid.D_diag))

    def _run_rust(self) -> None:
        """Run isotope scattering via the Rust backend.

        Mirrors ``_run_c`` but dispatches to ``phonors``.

        """
        phonons = self._get_phonons()
        import phonors  # type: ignore

        calc_band_indices = self._get_calc_band_indices()
        gamma = np.zeros(len(calc_band_indices), dtype="double")
        weights_in_bzgp = np.ones(len(self._bz_grid.addresses), dtype="double")
        if self._sigma is None:
            self._set_integration_weights(lang=self._lang)
            phonors.thm_isotope_strength(
                gamma,
                self._grid_point,
                self._bz_grid.grg2bzg,
                weights_in_bzgp,
                self._mass_variances,
                phonons.frequencies,
                phonons.eigenvectors,
                calc_band_indices,
                self._integration_weights,
                self._cutoff_frequency,
            )
        else:
            phonors.isotope_strength(
                gamma,
                self._grid_point,
                self._bz_grid.grg2bzg,
                weights_in_bzgp,
                self._mass_variances,
                phonons.frequencies,
                phonons.eigenvectors,
                calc_band_indices,
                self._sigma,
                self._cutoff_frequency,
            )

        self._gamma = self._finalize_gamma(gamma / np.prod(self._bz_grid.D_diag))

    def _set_integration_weights(
        self, lang: Literal["C", "Python", "Rust"] = "Rust"
    ) -> None:
        if lang == "Python":
            self._set_integration_weights_py()
        else:
            self._set_integration_weights_native(lang=lang)

    def _set_integration_weights_native(
        self, lang: Literal["C", "Rust"] = "Rust"
    ) -> None:
        """Set tetrahedron method integration weights.

        The weights are calculated at all BZ-grid points.

        With use_two_sided_weights, the weights are the mean of those at the
        shifted frequency points (see ``__init__``).

        """
        phonons = self._get_phonons()
        freq_points = np.array(
            phonons.frequencies[self._grid_point, self._get_calc_band_indices()],
            dtype="double",
            order="C",
        )
        integration_weights = [
            get_integration_weights(
                freq_points + shift,
                phonons.frequencies,
                self._bz_grid,
                grid_points=np.arange(len(self._bz_grid.addresses), dtype="int64"),
                lang=lang,
                symmetrize_tetrahedra=self._symmetrize_tetrahedra,
            )
            for shift in self._frequency_point_shifts
        ]
        self._integration_weights = self._finalize_integration_weights(
            np.mean(integration_weights, axis=0)
        )

    def _set_integration_weights_py(self) -> None:
        """Set tetrahedron method integration weights.

        Python implementation corresponding to _set_integration_weights_native.

        """
        phonons = self._get_phonons()

        relative_grid_address = get_tetrahedra_relative_gr_grid_address(
            self._bz_grid, symmetrize_tetrahedra=self._symmetrize_tetrahedra
        )
        thm = TetrahedronMethod(None, relative_grid_address=relative_grid_address)

        num_grid_points = len(self._bz_grid.addresses)
        num_band = len(self._primitive) * 3
        calc_band_indices = self._get_calc_band_indices()
        integration_weights = np.zeros(
            (num_grid_points, len(calc_band_indices), num_band), dtype="double"
        )

        freq_points = phonons.frequencies[self._grid_point, calc_band_indices]
        shifts = self._frequency_point_shifts
        for gp in range(num_grid_points):
            tfreqs = get_tetrahedra_frequencies(
                gp, self._bz_grid, relative_grid_address, phonons.frequencies
            )

            for bi, frequencies in enumerate(tfreqs):
                thm.set_tetrahedra_omegas(frequencies)
                for shift in shifts:
                    thm.run(freq_points + shift)
                    integration_weights[gp, :, bi] += thm.get_integration_weight()

        integration_weights /= len(shifts)

        self._integration_weights = self._finalize_integration_weights(
            integration_weights
        )

    def _get_calc_band_indices(self) -> NDArray[np.int64]:
        """Return bands at which gamma and integration weights are calculated.

        When band_indices include degenerate bands at the given grid point,
        all bands are needed to average over their degenerate sets. The
        results are then reduced to band_indices in ``_finalize_gamma``.

        """
        if self._average_over_initial_bands():
            return np.arange(len(self._primitive) * 3, dtype="int64")
        return self._band_indices

    def _average_over_initial_bands(self) -> bool:
        """Return whether band_indices include degenerate bands to average.

        np.bincount(degenerate_ids) gives the size of each degenerate set at
        its smallest band index, which is the value of degenerate_ids.

        """
        degenerate_ids = self._get_phonons().degenerate_ids[self._grid_point]
        set_sizes = np.bincount(degenerate_ids)[degenerate_ids[self._band_indices]]
        return bool((set_sizes > 1).any())

    @property
    def _frequency_point_shifts(self) -> tuple[float, ...]:
        """Return shifts of frequency points whose weights are averaged."""
        if self._use_two_sided_weights:
            return (-_FREQUENCY_POINT_SHIFT, _FREQUENCY_POINT_SHIFT)
        return (0.0,)

    @property
    def _averaging(self) -> bool:
        """Return whether integration weights are averaged by degeneracy."""
        return self._average_degenerate_weights and self._sigma is None

    def _finalize_integration_weights(
        self, integration_weights: NDArray[np.double]
    ) -> NDArray[np.double]:
        """Average weights over degenerate bands.

        Parameters
        ----------
        integration_weights : ndarray
            Weights at the bands of ``_get_calc_band_indices``.
            shape=(grid_points, bands0, bands), dtype='double'

        """
        if not self._averaging:
            return integration_weights

        degenerate_ids = self._get_phonons().degenerate_ids

        # Degenerate sets of the given grid point.
        if self._average_over_initial_bands():
            integration_weights = average_over_degenerate_sets(
                integration_weights, degenerate_ids[self._grid_point], 1
            )
        # Degenerate sets at every q'.
        for gp, ids in enumerate(degenerate_ids):
            integration_weights[gp] = average_over_degenerate_sets(
                integration_weights[gp], ids, 1
            )
        return integration_weights

    def _finalize_gamma(self, gamma: NDArray[np.double]) -> NDArray[np.double]:
        """Average gamma over degenerate bands and select band_indices.

        Nothing is done when band_indices have no degenerate bands.

        With the tetrahedron method, the degenerate bands at q' get different
        integration weights unless average_degenerate_weights is set, and
        then gamma differs among the degenerate bands at the given grid
        point.  Gamma is averaged over each degenerate set in any case, as
        the imaginary part of the self-energy is.

        """
        if not self._average_over_initial_bands():
            return gamma

        gamma = average_over_degenerate_sets(
            gamma, self._get_phonons().degenerate_ids[self._grid_point], 0
        )
        return np.array(gamma[self._band_indices])

    def _run_py(self) -> None:
        """Run isotope scattering in Python.

        This is the reference implementation of _run_rust, and it is slow.

        """
        phonons = self._get_phonons()

        if self._sigma is None:
            self._set_integration_weights(lang=self._lang)

        t_inv = []
        for ib, bi in enumerate(self._get_calc_band_indices()):
            vec0 = phonons.eigenvectors[self._grid_point][:, bi].conj()
            f0 = phonons.frequencies[self._grid_point][bi]
            ti_sum = 0.0
            for gp in self._bz_grid.grg2bzg:
                for j, (f, vec) in enumerate(
                    zip(
                        phonons.frequencies[gp],
                        phonons.eigenvectors[gp].T,
                        strict=True,
                    )
                ):
                    if f < self._cutoff_frequency:
                        continue
                    ti_sum_band = np.sum(
                        np.abs((vec * vec0).reshape(-1, 3).sum(axis=1)) ** 2
                        * self._mass_variances
                    )
                    if self._sigma is None:
                        assert self._integration_weights is not None
                        ti_sum += ti_sum_band * self._integration_weights[gp, ib, j]
                    else:
                        ti_sum += ti_sum_band * gaussian(f0 - f, self._sigma)
            t_inv.append(np.pi / 2 / np.prod(self._bz_grid.D_diag) * f0**2 * ti_sum)

        self._gamma = self._finalize_gamma(np.array(t_inv, dtype="double") / 2)


# REMOVE-AT-V5
def _check_all_phonons_solved(phonon_done: NDArray[np.byte]) -> None:
    """Raise ValueError when phonons are not solved at some grid points."""
    if (np.asarray(phonon_done) == 0).any():
        raise ValueError("Phonons have to be solved at all grid points.")
