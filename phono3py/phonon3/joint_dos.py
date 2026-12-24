# SPDX-License-Identifier: BSD-3-Clause
"""Joint-density of states calculation."""

from __future__ import annotations

import copy
import sys
import warnings
from collections.abc import Sequence
from typing import Any, Literal, NoReturn

import numpy as np
from numpy.typing import NDArray
from phonopy.harmonic.dynamical_matrix import DynamicalMatrix
from phonopy.phonon.grid import BZGrid
from phonopy.phonon.thermal_properties import bose_einstein_dist
from phonopy.physical_units import get_physical_units
from phonopy.structure.cells import Primitive, Supercell
from phonopy.structure.symmetry import Symmetry

from phono3py._lang import log_dispatch, resolve_lang
from phono3py.phonon.grid_phonons import GridPhonons, Phonons
from phono3py.phonon3.triplets import (
    IntegrationWeights,
    TripletsAtQ,
    compute_integration_weights,
    get_nosym_triplets_at_q,
    get_triplets_at_q,
)


class JointDos:
    """Calculate joint-density-of-states."""

    def __init__(
        self,
        primitive: Primitive,
        supercell: Supercell,
        bz_grid: BZGrid,
        fc2: NDArray[np.double],
        nac_params: dict | None = None,
        *,
        sigma: float | None = None,
        sigma_cutoff: float | None = None,
        cutoff_frequency: float | None = None,
        frequency_factor_to_THz: float | None = None,
        frequency_scale_factor: float | None = None,
        is_mesh_symmetry: bool = True,
        log_level: int = 0,
        lapack_zheev_uplo: Literal["L", "U"] | None = None,  # REMOVE-AT-V5
        symmetrize_tetrahedra: bool = False,
        exclude_gamma_acoustic: bool = False,
        primitive_symmetry: Symmetry | None = None,
        is_symmetry_adapted: bool = False,
        lang: Literal["C", "Python", "Rust"] = "Rust",
    ) -> None:
        """Init method.

        Parameters
        ----------
        primitive : Primitive
            Primitive cell.
        supercell : Supercell
            Supercell of fc2.
        bz_grid : BZGrid
            Grid in reciprocal space.
        fc2 : ndarray
            Second-order force constants.
            shape=(atoms in supercell, atoms in supercell, 3, 3) or
            (atoms in primitive, atoms in supercell, 3, 3), dtype='double'
        nac_params : dict, optional
            Parameters of the non-analytical term correction.
        sigma : float, optional
            Width of the Gaussian smearing in THz. If None, the tetrahedron
            method is used.
        sigma_cutoff : float, optional
            The Gaussian is cut off at this many sigmas. If None, not cut off.
        cutoff_frequency : float, optional
            Phonon modes with frequency below this value in THz are left out.
            If None, 0.
        frequency_factor_to_THz : float, optional
            Factor that converts the phonon frequencies to THz. If None,
            ``get_physical_units().DefaultToTHz``.
        frequency_scale_factor : float, optional
            Factor multiplied to all phonon frequencies. If None, not scaled.
        is_mesh_symmetry : bool, optional, default=True
            Sum over the triplets irreducible by the symmetry of the grid
            point, weighted by their multiplicities, instead of all triplets.
        log_level : int, optional, default=0
            Verbosity of the standard output.
        lapack_zheev_uplo : str, optional
            Deprecated. It has no effect and will be removed in v5.0.
        symmetrize_tetrahedra : bool, optional, default=False
            When True, the integration weights of the tetrahedron method are
            averaged over the 24 tetrahedra rotated by all the point-group
            operations. The 24 tetrahedra are cut along one main diagonal, so
            the weights can differ between symmetrically equivalent q-points.
            Averaging removes the difference. Not available with
            ``lang='C'``.
        exclude_gamma_acoustic : bool, optional, default=False
            When True, the frequencies of the three modes at Gamma with the
            smallest absolute values are set to zero after the phonons are
            solved. The acoustic modes at Gamma are then zero on every
            platform, instead of small nonzero values from rounding.
        primitive_symmetry : Symmetry, optional
            Symmetry of the primitive cell. It is needed when is_symmetry_adapted
            is True, and is not used otherwise.
        is_symmetry_adapted : bool, optional, default=False
            When True, the degenerate bands at each q-point are found from the
            symmetry of the q-point, not from how close the frequencies are,
            and they have the same frequency. See ``GridPhonons``.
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

        self._grid_point: int | None = None
        self._primitive = primitive
        self._supercell = supercell
        self._bz_grid = bz_grid
        # Set in the instance made by get_joint_dos_at_gamma().
        self._gamma_q_direction: NDArray[np.double] | None = None
        self._sigma: float | None = None
        self.sigma = sigma
        self._sigma_cutoff = sigma_cutoff

        if cutoff_frequency is None:
            self._cutoff_frequency: float = 0.0
        else:
            self._cutoff_frequency = cutoff_frequency
        if frequency_factor_to_THz is None:
            self._frequency_factor_to_THz = get_physical_units().DefaultToTHz
        else:
            self._frequency_factor_to_THz = frequency_factor_to_THz
        self._is_mesh_symmetry = is_mesh_symmetry
        self._log_level = log_level
        self._symmetrize_tetrahedra = symmetrize_tetrahedra
        self._exclude_gamma_acoustic = exclude_gamma_acoustic
        if lang in ("C", "Rust"):
            lang = resolve_lang(lang)
        self._lang: Literal["C", "Python", "Rust"] = lang
        log_dispatch(lang, "JointDos.__init__")

        self._num_band = len(self._primitive) * 3
        self._reciprocal_lattice = np.linalg.inv(self._primitive.cell)

        self._tetrahedron_method = None

        self._joint_dos: NDArray[np.double] | None = None
        self._frequency_points: NDArray[np.double] | None = None
        self._occupations: NDArray[np.double] | None = None
        self._integration_weights: IntegrationWeights | None = None
        self._ones_pp_strength: NDArray[np.double] | None = None
        self._temperature: float | None = None
        self._triplets_at_q: TripletsAtQ | None = None

        self._grid_phonons = GridPhonons(
            fc2,
            supercell,
            primitive,
            bz_grid,
            nac_params=nac_params,
            frequency_factor_to_THz=self._frequency_factor_to_THz,
            frequency_scale_factor=frequency_scale_factor,
            exclude_gamma_acoustic=exclude_gamma_acoustic,
            primitive_symmetry=primitive_symmetry,
            is_symmetry_adapted=is_symmetry_adapted,
            lang=lang,
        )

    @property
    def dynamical_matrix(self) -> DynamicalMatrix:
        """Return dynamical matrix class instance."""
        return self._grid_phonons.dynamical_matrix

    @property
    def joint_dos(self) -> NDArray[np.double] | None:
        """Return joint-density-of-states."""
        return self._joint_dos

    @property
    def frequency_points(self) -> NDArray[np.double] | None:
        """Getter and setter of frequency points."""
        return self._frequency_points

    @frequency_points.setter
    def frequency_points(self, frequency_points: NDArray[np.double]) -> None:
        self._frequency_points = np.array(frequency_points, dtype="double")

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
        phonons = self._grid_phonons.phonons
        phonon_done = np.ones(len(phonons.frequencies), dtype="byte")
        return phonons.frequencies, phonons.eigenvectors, phonon_done

    @property
    def phonons(self) -> Phonons:
        """Return phonons on all grid points, solving them first if needed.

        The arrays in the returned Phonons are those used in this instance, not
        copies. The phonons at Gamma are without NAC, except in the instance
        made by get_joint_dos_at_gamma().

        """
        return self._grid_phonons.phonons

    @property
    def primitive(self) -> Primitive:
        """Return primitive cell."""
        return self._primitive

    @property
    def supercell(self) -> Supercell:
        """Return supercell."""
        return self._supercell

    @property
    def mesh_numbers(self) -> NDArray[np.int64]:
        """Return mesh numbers by three integer values."""
        return self._bz_grid.D_diag

    # REMOVE-AT-V5
    @property
    def nac_q_direction(self) -> NoReturn:
        """Raise an error. Use get_joint_dos_at_gamma() instead."""
        self._raise_removed("nac_q_direction")

    # REMOVE-AT-V5
    @nac_q_direction.setter
    def nac_q_direction(self, nac_q_direction: Any) -> None:
        self._raise_removed("nac_q_direction")

    @property
    def sigma(self) -> float | None:
        """Getter and setter of sigma."""
        return self._sigma

    @sigma.setter
    def sigma(self, sigma: float | None) -> None:
        if sigma is None:
            self._sigma = None
        else:
            self._sigma = float(sigma)

    @property
    def bz_grid(self) -> BZGrid:
        """Setter and getter of BZGrid."""
        return self._bz_grid

    @property
    def symmetrize_tetrahedra(self) -> bool:
        """Return whether tetrahedron weights are averaged over the point group."""
        return self._symmetrize_tetrahedra

    @property
    def exclude_gamma_acoustic(self) -> bool:
        """Return whether the acoustic frequencies at Gamma are set to zero."""
        return self._exclude_gamma_acoustic

    @property
    def temperature(self) -> float | None:
        """Setter and getter of temperature."""
        return self._temperature

    @temperature.setter
    def temperature(self, temperature: float | None) -> None:
        if temperature is None:
            self._temperature = None
        else:
            self._temperature = float(temperature)

    @property
    def triplets_at_q(self) -> TripletsAtQ | None:
        """Return triplets of the grid point. None until set_grid_point() is called."""
        return self._triplets_at_q

    # REMOVE-AT-V5
    def get_triplets_at_q(
        self,
    ) -> tuple[NDArray[np.int64] | None, NDArray[np.int64] | None]:
        """Return the arrays of ``triplets_at_q``.

        This method is deprecated and will be removed in v5.0. Use the
        ``triplets_at_q`` attribute.

        """
        warnings.warn(
            "JointDos.get_triplets_at_q() is deprecated and will be removed in "
            "v5.0. Use the triplets_at_q attribute.",
            DeprecationWarning,
            stacklevel=2,
        )
        if self._triplets_at_q is None:
            return None, None
        return self._triplets_at_q.triplets, self._triplets_at_q.weights

    def get_joint_dos_at_gamma(
        self, nac_q_direction: Sequence[float] | NDArray[np.double]
    ) -> JointDos:
        """Return a new JointDos used to calculate at Gamma with NAC.

        With NAC, the phonons at Gamma depend on the direction in which q
        approaches Gamma. The new JointDos has the phonons at Gamma for
        nac_q_direction. Its set_grid_point() raises an error for a grid point
        other than Gamma.

        The original JointDos is not changed, and its phonons at Gamma are
        without NAC.

        Parameters
        ----------
        nac_q_direction : array_like
            q-direction in reduced coordinates for NAC at Gamma. shape=(3,)

        """
        joint_dos = copy.copy(self)
        # With this attribute, set_grid_point() accepts only Gamma.
        joint_dos._gamma_q_direction = np.array(nac_q_direction, dtype="double")
        joint_dos._grid_phonons = self._grid_phonons.copy_with_nac(
            joint_dos._gamma_q_direction
        )
        joint_dos._grid_point = None
        joint_dos._triplets_at_q = None
        joint_dos._joint_dos = None
        return joint_dos

    def set_grid_point(self, grid_point: int) -> None:
        """Set a grid point at which joint-DOS is calculated.

        The phonons on all grid points are solved first if needed.

        Parameters
        ----------
        grid_point : int
            Grid point index in the BZ grid. It has to be Gamma in the instance
            made by get_joint_dos_at_gamma().

        """
        self._check_grid_point(grid_point)
        self.run_phonon_solver()
        self._grid_point = grid_point
        self._set_triplets()
        self._joint_dos = None

    def run_phonon_solver(
        self,
        grid_points: NDArray[np.int64] | None = None,  # REMOVE-AT-V5
    ) -> None:
        """Solve phonons on all grid points.

        Nothing is done when the phonons have already been solved. Gamma is
        solved without NAC.

        Parameters
        ----------
        grid_points : ndarray or None, optional
            Deprecated. It has no effect and will be removed in v5.0.

        """
        # REMOVE-AT-V5
        if grid_points is not None:
            warnings.warn(
                "grid_points parameter is deprecated and will be removed in v5.0. "
                "Phonons on all grid points are solved.",
                DeprecationWarning,
                stacklevel=2,
            )

        self._grid_phonons.solve()

    # REMOVE-AT-V5
    def run_phonon_solver_at_gamma(self, is_nac: bool = False) -> NoReturn:
        """Raise an error. Use get_joint_dos_at_gamma() instead."""
        self._raise_removed("run_phonon_solver_at_gamma()")

    # REMOVE-AT-V5
    @staticmethod
    def _raise_removed(name: str) -> NoReturn:
        """Raise an error for the removed API.

        Without the error, an assignment to the removed attribute would be
        ignored silently.

        """
        raise AttributeError(
            f"{name} of JointDos was removed. "
            "Use get_joint_dos_at_gamma(nac_q_direction)."
        )

    def run(self) -> None:
        """Calculate joint-density-of-states."""
        self.run_phonon_solver()
        self.run_integration_weights(lang=self._lang)
        self.run_jdos(lang=self._lang)

    def run_integration_weights(
        self, lang: Literal["C", "Python", "Rust"] = "Rust"
    ) -> None:
        """Compute triplets integration weights."""
        assert self._frequency_points is not None
        assert self._triplets_at_q is not None
        assert self.phonons is not None
        self._integration_weights = compute_integration_weights(
            self._triplets_at_q,
            self.phonons,
            self._bz_grid,
            self._frequency_points,
            self._sigma,
            sigma_cutoff=self._sigma_cutoff,
            is_collision_matrix=(self._temperature is None),
            symmetrize_tetrahedra=self._symmetrize_tetrahedra,
            lang=lang,
        )

    def run_jdos(self, lang: Literal["C", "Python", "Rust"] = "Rust") -> None:
        """Run JDOS calculation with having integration weights.

        lang="Python" is the original numpy implementation.
        lang="C" / "Rust" call the imag-self-energy-with-g kernel
        (``phono3c.imag_self_energy_with_g`` or
        ``phonors.imag_self_energy_with_g``) with a unit ph-ph interaction
        strength.  Computational efficiency is roughly determined by the
        tetrahedron method rather than this integration, so the speed-up
        is limited, but using the same kernel as imag-self-energy is
        considered cleaner.

        """
        assert self._frequency_points is not None
        assert self._integration_weights is not None
        assert self._triplets_at_q is not None
        jdos = np.zeros(  # type: ignore[call-overload]
            (len(self._frequency_points), 2), dtype="double", order="C"
        )
        if self._temperature is None:
            for i, _ in enumerate(self._frequency_points):
                g = self._integration_weights.g
                jdos[i, 1] = np.sum(
                    np.tensordot(g[0, :, i], self._triplets_at_q.weights, axes=(0, 0))
                )
                gx = g[2] - g[0]
                jdos[i, 0] = np.sum(
                    np.tensordot(gx[:, i], self._triplets_at_q.weights, axes=(0, 0))
                )
        else:
            if lang in ("C", "Rust"):
                num_band = len(self._primitive) * 3
                self._ones_pp_strength = np.ones(  # type: ignore[call-overload]
                    (len(self._triplets_at_q.triplets), 1, num_band, num_band),
                    dtype="double",
                    order="C",
                )
                for k in range(2):
                    g = self._integration_weights.g.copy()
                    g[k] = 0
                    self._run_kernel_with_g_at_temperature(jdos, g, k, lang)
            else:
                self._run_occupation()
                for i, _ in enumerate(self._frequency_points):
                    self._run_py_with_g_at_temperature(jdos, i)

        self._joint_dos = jdos / np.prod(self._bz_grid.D_diag)

    def _run_kernel_with_g_at_temperature(
        self,
        jdos: NDArray[np.double],
        g: NDArray[np.double],
        k: int,
        lang: Literal["C", "Rust"],
    ) -> None:
        assert self._temperature is not None
        assert self._frequency_points is not None
        assert self._integration_weights is not None
        assert self._triplets_at_q is not None
        temperature_thz = (
            self._temperature * get_physical_units().KB / get_physical_units().THzToEv
        )
        assert self.phonons is not None
        frequencies = self.phonons.frequencies
        jdos_elem = np.zeros(1, dtype="double")
        if lang == "Rust":
            from phono3py.phonon3.imag_self_energy import (
                run_imag_self_energy_with_g_rust,
            )

            for i, _ in enumerate(self._frequency_points):
                run_imag_self_energy_with_g_rust(
                    jdos_elem,
                    self._ones_pp_strength,
                    self._triplets_at_q.triplets,
                    self._triplets_at_q.weights,
                    frequencies,
                    temperature_thz,
                    g,
                    self._integration_weights.g_zero,
                    self._cutoff_frequency,
                    i,
                )
                jdos[i, k] = jdos_elem[0]
        else:
            import phono3py._phono3py as phono3c  # type: ignore

            for i, _ in enumerate(self._frequency_points):
                phono3c.imag_self_energy_with_g(
                    jdos_elem,
                    self._ones_pp_strength,
                    self._triplets_at_q.triplets,
                    self._triplets_at_q.weights,
                    frequencies,
                    temperature_thz,
                    g,
                    self._integration_weights.g_zero,
                    self._cutoff_frequency,
                    i,
                )
                jdos[i, k] = jdos_elem[0]

    def _run_occupation(self) -> None:
        assert self._temperature is not None
        assert self._triplets_at_q is not None
        t = self._temperature
        assert self.phonons is not None
        freqs = self.phonons.frequencies[self._triplets_at_q.triplets[:, 1:]]
        self._occupations = np.where(
            freqs > self._cutoff_frequency, bose_einstein_dist(freqs, t), -1
        )

    def _run_py_with_g_at_temperature(self, jdos: NDArray[np.double], i: int) -> None:
        assert self._integration_weights is not None
        assert self._occupations is not None
        assert self._triplets_at_q is not None
        g = self._integration_weights.g
        n = self._occupations
        for k, ll in list(np.ndindex(g.shape[3:])):
            weights = np.where(
                np.logical_or(n[:, 0, k] < 0, n[:, 1, ll] < 0),
                0,
                self._triplets_at_q.weights,
            )
            jdos[i, 1] += np.dot(
                (n[:, 0, k] + n[:, 1, ll] + 1) * g[0, :, i, k, ll], weights
            )
            jdos[i, 0] += np.dot(
                (n[:, 0, k] - n[:, 1, ll]) * g[1, :, i, k, ll], weights
            )

    def _check_grid_point(self, grid_point: int) -> None:
        """Raise if an instance made only for Gamma is used at another point."""
        if self._gamma_q_direction is not None and grid_point != self._bz_grid.gp_Gamma:
            raise RuntimeError(
                "This instance was made by get_joint_dos_at_gamma(), and only "
                "Gamma can be set as the grid point."
            )

    def _set_triplets(self) -> None:
        assert self._grid_point is not None
        if not self._is_mesh_symmetry:
            if self._log_level:
                print("Triplets at q without considering symmetry")
                sys.stdout.flush()

            found = get_nosym_triplets_at_q(self._grid_point, self._bz_grid)
        else:
            found = get_triplets_at_q(self._grid_point, self._bz_grid)
        triplets, weights, triplets_map, q_map = found
        self._triplets_at_q = TripletsAtQ(
            triplets=triplets,
            weights=weights,
            triplets_map=triplets_map,
            q_map=q_map,
        )
