# SPDX-License-Identifier: BSD-3-Clause
"""API for isotope scattering."""

from __future__ import annotations

import warnings
from collections.abc import Sequence
from typing import Literal

import numpy as np
from numpy.typing import NDArray
from phonopy.harmonic.dynamical_matrix import DynamicalMatrix, NacParams
from phonopy.phonon.grid import BZGrid
from phonopy.physical_units import get_physical_units
from phonopy.structure.atoms import PhonopyAtoms
from phonopy.structure.cells import Primitive
from phonopy.structure.symmetry import Symmetry

from phono3py._lang import resolve_lang, warn_if_lang_c
from phono3py.other.isotope import Isotope, get_mass_variances
from phono3py.phonon.grid_phonons import GridPhonons


class Phono3pyIsotope:
    """Class to calculate isotope scattering.

    This class holds the grid and the phonons. The scattering rates are
    calculated by Isotope, which is created in run().

    """

    def __init__(
        self,
        mesh: float | Sequence[int] | Sequence[Sequence[int]] | NDArray[np.int64],
        primitive: Primitive,
        mass_variances: Sequence[float] | NDArray[np.double] | None = None,
        band_indices: Sequence[int] | NDArray[np.int64] | None = None,
        sigmas: Sequence[float | None] | None = None,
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
        fc2: NDArray[np.double] | None = None,  # CHANGE-AT-V5: required
        supercell: PhonopyAtoms | None = None,  # CHANGE-AT-V5: required
        nac_params: NacParams | None = None,
        frequency_scale_factor: float | None = None,
        is_symmetry_adapted: bool = False,
    ) -> None:
        """Init method.

        Parameters
        ----------
        mesh : float or array_like
            Sampling mesh, given as a length, three mesh numbers, or a grid
            matrix. shape=(3,) or (3, 3).
        primitive : Primitive
            Primitive cell.
        mass_variances : array_like, optional
            Mass variance of each atom in the primitive cell,
            sum_i f_i (1 - m_i / m_ave)^2 over the isotopes i with fraction f_i
            and mass m_i. If None, computed from phonopy's isotope data.
            shape=(atoms,), dtype='double'
        band_indices : array_like, optional
            Bands at which the scattering rate is calculated. If None, all
            bands. shape=(bands,), dtype='int64'
        sigmas : list of float or None, optional
            Widths of the Gaussian smearing in THz, one calculation for each.
            None in the list means the tetrahedron method. If None, [None].
        frequency_factor_to_THz : float, optional
            Deprecated and will be removed in v5.0. Passing a non-None value
            emits a ``DeprecationWarning``. If None,
            ``get_physical_units().DefaultToTHz``.
        use_grg : bool, optional, default=False
            Use a generalized regular grid.
        symprec : float, optional, default=1e-5
            Tolerance of the symmetry search.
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
            averaged over each set of degenerate bands, see ``Isotope``. Used
            only with the tetrahedron method (``sigma=None``).
        exclude_gamma_acoustic : bool, optional, default=False
            When True, the frequencies of the three modes at Gamma with the
            smallest absolute values are set to zero after the phonons are
            solved. The acoustic modes at Gamma are then zero on every
            platform, instead of small nonzero values from rounding.
        use_two_sided_weights : bool, optional, default=False
            When True, the integration weights of the tetrahedron method are
            the mean of those at the frequency points shifted by -1e-12 and
            +1e-12 THz, see ``Isotope``. Used only with the tetrahedron method
            (``sigma=None``).
        lang : str, optional, default='Rust'
            Backend, 'C', 'Python' or 'Rust'. 'C' is deprecated, will be
            removed in v5.0, and emits a ``DeprecationWarning``.
        fc2 : ndarray, optional
            Second-order force constants in full or compact form. It will be
            required in v5.0.
            shape=(atoms in supercell, atoms in supercell, 3, 3) or
            (atoms in primitive, atoms in supercell, 3, 3), dtype='double'
        supercell : PhonopyAtoms, optional
            Supercell of fc2. It has to be given together with ``fc2``.
        nac_params : dict, optional
            Parameters of the non-analytical term correction, as in
            ``Phono3py.nac_params``. If None, no correction.
        frequency_scale_factor : float, optional
            Factor multiplied to all phonon frequencies. If None, 1.
        is_symmetry_adapted : bool, optional, default=False
            When True, the degenerate bands at each q-point are found from the
            symmetry of the q-point, not from how close the frequencies are,
            and they have the same frequency. It is not used, with
            a warning, with the NAC method of Wang or when the primitive cell is
            not primitive.

        """
        warn_if_lang_c(lang)  # REMOVE-AT-V5
        self._sigmas: Sequence[float | None]
        if sigmas is None:
            self._sigmas = [None]
        else:
            self._sigmas = sigmas

        # REMOVE-AT-V5
        if frequency_factor_to_THz is None:
            self._frequency_factor_to_THz = get_physical_units().DefaultToTHz
        else:
            warnings.warn(
                "frequency_factor_to_THz parameter is deprecated and will be "
                "removed in v5.0.",
                DeprecationWarning,
                stacklevel=2,
            )
            self._frequency_factor_to_THz = frequency_factor_to_THz

        # REMOVE-AT-V5
        if lapack_zheev_uplo is not None:
            warnings.warn(
                "lapack_zheev_uplo parameter is deprecated and will be removed in "
                "v5.0. It has no effect.",
                DeprecationWarning,
                stacklevel=2,
            )

        if lang in ("C", "Rust"):
            lang = resolve_lang(lang)
        self._lang: Literal["C", "Python", "Rust"] = lang
        self._mesh = mesh
        self._primitive = primitive
        if mass_variances is None:
            self._mass_variances = get_mass_variances(primitive)
        else:
            self._mass_variances = np.array(mass_variances, dtype="double")
        self._band_indices = band_indices
        self._symprec = symprec
        self._cutoff_frequency = cutoff_frequency
        self._symmetrize_tetrahedra = symmetrize_tetrahedra
        self._average_degenerate_weights = average_degenerate_weights
        self._exclude_gamma_acoustic = exclude_gamma_acoustic
        self._is_symmetry_adapted = is_symmetry_adapted
        self._use_two_sided_weights = use_two_sided_weights
        self._primitive_symmetry = Symmetry(primitive, symprec)
        self._bz_grid = BZGrid(
            mesh,
            lattice=primitive.cell,
            symmetry_dataset=self._primitive_symmetry.dataset,
            use_grg=use_grg,
            lang="Rust" if lang == "Rust" else "C",
        )
        self._grid_phonons: GridPhonons | None = None
        if (fc2 is None) != (supercell is None):
            raise ValueError("fc2 and supercell have to be given together.")
        if fc2 is not None and supercell is not None:
            self._grid_phonons = GridPhonons(
                fc2,
                supercell,
                primitive,
                self._bz_grid,
                nac_params=nac_params,
                frequency_factor_to_THz=self._frequency_factor_to_THz,
                frequency_scale_factor=frequency_scale_factor,
                exclude_gamma_acoustic=exclude_gamma_acoustic,
                primitive_symmetry=self._primitive_symmetry,
                is_symmetry_adapted=is_symmetry_adapted,
                lang=self._lang,
            )

    @property
    def dynamical_matrix(self) -> DynamicalMatrix | None:
        """Return dynamical matrix class instance."""
        if self._grid_phonons is None:
            return None
        return self._grid_phonons.dynamical_matrix

    @property
    def grid(self) -> BZGrid:
        """Return BZGrid class instance."""
        return self._bz_grid

    @property
    def gamma(self) -> NDArray[np.double]:
        """Return calculated isotope scattering."""
        return self._gamma

    @property
    def frequencies(self) -> NDArray[np.double]:
        """Return phonon frequencies at grid points."""
        assert self._grid_phonons is not None
        return self._grid_phonons.frequencies[self._grid_points]

    @property
    def grid_points(self) -> NDArray[np.int64]:
        """Return grid points in BZ-grid."""
        return self._grid_points

    def run(
        self,
        grid_points: Sequence[int] | NDArray[np.int64],
    ) -> None:
        """Calculate isotope scattering."""
        iso = self._create_isotope()
        assert iso.phonons is not None
        frequencies = iso.phonons.frequencies
        bz_grid = self._bz_grid
        gamma = np.zeros(
            (len(self._sigmas), len(grid_points), len(iso.band_indices)),
            dtype="double",
        )
        self._grid_points = np.array(grid_points, dtype="int64")

        for j, gp in enumerate(grid_points):
            iso.set_grid_point(gp)

            print("--------------- Isotope scattering ---------------")
            print("Grid point: %d" % gp)
            adrs = bz_grid.addresses[gp]
            print(bz_grid.D_diag)
            q = np.dot(adrs.astype("double") / bz_grid.D_diag, bz_grid.Q.T)
            print("q-point: %s" % q)

            if self._sigmas:
                for i, sigma in enumerate(self._sigmas):
                    if sigma is None:
                        print("Tetrahedron method")
                    else:
                        print("Sigma: %s" % sigma)
                    iso.sigma = sigma
                    iso.run()
                    gamma[i, j] = iso.gamma
                    print("")
                    print("Phonon-isotope scattering rate in THz (1/4pi-tau)")
                    print(" Frequency     Rate")
                    freqs = frequencies[gp, iso.band_indices]
                    for g, f in zip(iso.gamma, freqs, strict=True):  # type: ignore[arg-type]
                        print("%8.3f     %5.3e" % (f, g))
            else:
                print("sigma or tetrahedron method has to be set.")
        self._gamma = gamma

    # REMOVE-AT-V5
    def init_dynamical_matrix(
        self,
        fc2: NDArray[np.double],
        supercell: PhonopyAtoms,
        primitive: Primitive,
        nac_params: NacParams | None = None,
        frequency_scale_factor: float | None = None,
        decimals: int | None = None,
    ) -> None:
        """Initialize dynamical matrix.

        Deprecated. Give fc2, supercell and nac_params to Phono3pyIsotope when it
        is created.

        """
        warnings.warn(
            "Phono3pyIsotope.init_dynamical_matrix() is deprecated and will be "
            "removed in v5.0. Give fc2, supercell and nac_params to Phono3pyIsotope "
            "when it is created.",
            DeprecationWarning,
            stacklevel=2,
        )
        self._grid_phonons = GridPhonons(
            fc2,
            supercell,
            primitive,
            self._bz_grid,
            nac_params=nac_params,
            frequency_factor_to_THz=self._frequency_factor_to_THz,
            frequency_scale_factor=frequency_scale_factor,
            decimals=decimals,
            exclude_gamma_acoustic=self._exclude_gamma_acoustic,
            primitive_symmetry=self._primitive_symmetry,
            is_symmetry_adapted=self._is_symmetry_adapted,
            lang=self._lang,
        )

    # REMOVE-AT-V5
    def set_sigma(self, sigma: float | None) -> None:
        """Do nothing.

        Deprecated. run() has always used ``sigmas`` given when this instance
        is created.

        """
        warnings.warn(
            "Phono3pyIsotope.set_sigma() is deprecated and will be removed in v5.0. "
            "It has no effect. Give sigmas to Phono3pyIsotope when it is created.",
            DeprecationWarning,
            stacklevel=2,
        )

    def _create_isotope(self) -> Isotope:
        """Return Isotope with the phonons on the grid."""
        if self._grid_phonons is None:
            raise RuntimeError("fc2 was not given to Phono3pyIsotope.")
        return Isotope(
            self._mesh,
            self._primitive,
            mass_variances=self._mass_variances,
            band_indices=self._band_indices,
            bz_grid=self._bz_grid,
            symprec=self._symprec,
            cutoff_frequency=self._cutoff_frequency,
            symmetrize_tetrahedra=self._symmetrize_tetrahedra,
            average_degenerate_weights=self._average_degenerate_weights,
            use_two_sided_weights=self._use_two_sided_weights,
            lang=self._lang,
            phonons=self._grid_phonons.phonons,
        )
