# SPDX-License-Identifier: BSD-3-Clause
"""API for isotope scattering."""

from __future__ import annotations

import warnings
from collections.abc import Sequence
from typing import Literal

import numpy as np
from numpy.typing import NDArray
from phonopy.harmonic.dynamical_matrix import DynamicalMatrix
from phonopy.phonon.grid import BZGrid
from phonopy.physical_units import get_physical_units
from phonopy.structure.atoms import PhonopyAtoms
from phonopy.structure.cells import Primitive

from phono3py._lang import warn_if_lang_c
from phono3py.other.isotope import Isotope


class Phono3pyIsotope:
    """Class to calculate isotope scattering."""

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
        lapack_zheev_uplo: Literal["L", "U"] | None = None,
        symmetrize_tetrahedra: bool = False,
        average_degenerate_weights: bool = False,
        exclude_gamma_acoustic: bool = False,
        use_two_sided_weights: bool = False,
        lang: Literal["C", "Python", "Rust"] = "Rust",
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
            Deprecated and will be removed in v5.0. 'L' or 'U' passed to the
            LAPACK zheev phonon solver. Passing it emits a
            ``DeprecationWarning``. If None, 'L'.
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

        """
        warn_if_lang_c(lang)  # REMOVE-AT-V5
        self._sigmas: Sequence[float | None]
        if sigmas is None:
            self._sigmas = [None]
        else:
            self._sigmas = sigmas

        # REMOVE-AT-V5
        if frequency_factor_to_THz is None:
            _frequency_factor_to_THz = get_physical_units().DefaultToTHz
        else:
            warnings.warn(
                "frequency_factor_to_THz parameter is deprecated and will be "
                "removed in v5.0.",
                DeprecationWarning,
                stacklevel=2,
            )
            _frequency_factor_to_THz = frequency_factor_to_THz

        # REMOVE-AT-V5
        if lapack_zheev_uplo is None:
            _lapack_zheev_uplo: Literal["L", "U"] = "L"
        else:
            warnings.warn(
                "lapack_zheev_uplo parameter is deprecated and will be "
                "removed in v5.0.",
                DeprecationWarning,
                stacklevel=2,
            )
            _lapack_zheev_uplo = lapack_zheev_uplo

        self._iso = Isotope(
            mesh,
            primitive,
            mass_variances=mass_variances,
            band_indices=band_indices,
            frequency_factor_to_THz=_frequency_factor_to_THz,  # REMOVE-AT-V5
            use_grg=use_grg,
            symprec=symprec,
            cutoff_frequency=cutoff_frequency,
            lapack_zheev_uplo=_lapack_zheev_uplo,  # REMOVE-AT-V5
            symmetrize_tetrahedra=symmetrize_tetrahedra,
            average_degenerate_weights=average_degenerate_weights,
            exclude_gamma_acoustic=exclude_gamma_acoustic,
            use_two_sided_weights=use_two_sided_weights,
            lang=lang,
        )

    @property
    def dynamical_matrix(self) -> DynamicalMatrix | None:
        """Return dynamical matrix class instance."""
        return self._iso.dynamical_matrix

    @property
    def grid(self) -> BZGrid:
        """Return BZGrid class instance."""
        return self._iso.bz_grid

    @property
    def gamma(self) -> NDArray[np.double]:
        """Return calculated isotope scattering."""
        return self._gamma

    @property
    def frequencies(self) -> NDArray[np.double]:
        """Return phonon frequencies at grid points."""
        assert self._iso.phonons is not None
        return self._iso.phonons.frequencies[self._grid_points]  # type: ignore[index]

    @property
    def grid_points(self) -> NDArray[np.int64]:
        """Return grid points in BZ-grid."""
        return self._grid_points

    def run(
        self,
        grid_points: Sequence[int] | NDArray[np.int64],
    ) -> None:
        """Calculate isotope scattering.

        The backend is selected by ``self._iso._lang`` set at construction.

        """
        gamma = np.zeros(
            (len(self._sigmas), len(grid_points), len(self._iso.band_indices)),
            dtype="double",
        )
        self._grid_points = np.array(grid_points, dtype="int64")

        for j, gp in enumerate(grid_points):
            self._iso.set_grid_point(gp)

            print("--------------- Isotope scattering ---------------")
            print("Grid point: %d" % gp)
            adrs = self._iso.bz_grid.addresses[gp]
            bz_grid = self._iso.bz_grid
            print(bz_grid.D_diag)
            q = np.dot(adrs.astype("double") / bz_grid.D_diag, bz_grid.Q.T)
            print("q-point: %s" % q)

            if self._sigmas:
                for i, sigma in enumerate(self._sigmas):
                    if sigma is None:
                        print("Tetrahedron method")
                    else:
                        print("Sigma: %s" % sigma)
                    self._iso.sigma = sigma
                    self._iso.run()
                    gamma[i, j] = self._iso.gamma
                    assert self._iso.phonons is not None
                    frequencies = self._iso.phonons.frequencies
                    print("")
                    print("Phonon-isotope scattering rate in THz (1/4pi-tau)")
                    print(" Frequency     Rate")
                    for g, f in zip(self._iso.gamma, frequencies[gp], strict=True):  # type: ignore[index, arg-type]
                        print("%8.3f     %5.3e" % (f, g))
            else:
                print("sigma or tetrahedron method has to be set.")
        self._gamma = gamma

    def init_dynamical_matrix(
        self,
        fc2: NDArray[np.double],
        supercell: PhonopyAtoms,
        primitive: Primitive,
        nac_params: dict | None = None,
        frequency_scale_factor: float | None = None,
        decimals: int | None = None,
    ) -> None:
        """Initialize dynamical matrix."""
        self._primitive = primitive
        self._iso.init_dynamical_matrix(
            fc2,
            supercell,
            primitive,
            nac_params=nac_params,
            frequency_scale_factor=frequency_scale_factor,
            decimals=decimals,
        )

    def set_sigma(self, sigma: float | None) -> None:
        """Set sigma. None means tetrahedron method."""
        self._iso.sigma = sigma
