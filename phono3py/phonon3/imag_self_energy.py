# SPDX-License-Identifier: BSD-3-Clause
"""Calculation of imaginary-part of self-energy of bubble diagram."""

from __future__ import annotations

import sys
import warnings
from collections.abc import Sequence
from dataclasses import replace
from typing import Literal

import numpy as np
from numpy.typing import NDArray
from phonopy.phonon.thermal_properties import bose_einstein_dist
from phonopy.physical_units import get_physical_units

from phono3py._lang import log_dispatch, resolve_lang
from phono3py.file_IO import (
    write_gamma_detail_to_hdf5,
    write_imag_self_energy_at_grid_point,
)
from phono3py.phonon.degeneracy import average_over_degenerate_sets
from phono3py.phonon3.interaction import Interaction
from phono3py.phonon3.triplets import (
    IntegrationWeights,
    TripletsAtQ,
    get_triplets_integration_weights,
)


def run_imag_self_energy_with_g_rust(
    imag_self_energy: NDArray[np.double],
    pp_strength: NDArray[np.double],
    triplets_at_q: NDArray[np.int64],
    weights_at_q: NDArray[np.int64],
    frequencies: NDArray[np.double],
    temperature_thz: float,
    g: NDArray[np.double],
    g_zero: NDArray[np.byte],
    cutoff_frequency: float,
    frequency_point_index: int = -1,
) -> None:
    """Compute the imag. self-energy with integration weights using the Rust backend.

    Drop-in replacement for ``phono3c.imag_self_energy_with_g`` at a
    single temperature.

    - ``imag_self_energy`` (out, ``(num_band0,)``): accumulated in place.
    - ``pp_strength``: ``(num_triplets, num_band0, num_band, num_band)``.
    - ``g``: ``(2, num_triplets, num_band0_or_freqpts, num_band, num_band)``.
    - ``g_zero``: ``(num_triplets, num_band0_or_freqpts, num_band, num_band)``
      ``byte``; non-zero entries mark zero-weight positions to skip.
    - ``frequency_point_index``: ``-1`` for band-index mode, otherwise the
      frequency-point index to sample.

    """
    import phonors

    phonors.imag_self_energy_with_g(
        imag_self_energy,
        np.ascontiguousarray(pp_strength, dtype="double"),
        np.ascontiguousarray(triplets_at_q, dtype="int64"),
        np.ascontiguousarray(weights_at_q, dtype="int64"),
        np.ascontiguousarray(frequencies, dtype="double"),
        float(temperature_thz),
        np.ascontiguousarray(g, dtype="double"),
        np.ascontiguousarray(g_zero, dtype="byte"),
        float(cutoff_frequency),
        int(frequency_point_index),
    )


def run_detailed_imag_self_energy_with_g_rust(
    detailed_imag_self_energy: NDArray[np.double],
    imag_self_energy_N: NDArray[np.double],
    imag_self_energy_U: NDArray[np.double],
    pp_strength: NDArray[np.double],
    triplets_at_q: NDArray[np.int64],
    weights_at_q: NDArray[np.int64],
    bz_grid_addresses: NDArray[np.int64],
    frequencies: NDArray[np.double],
    temperature_thz: float,
    g: NDArray[np.double],
    g_zero: NDArray[np.byte],
    cutoff_frequency: float,
) -> None:
    """Compute the detailed imag. self-energy via the Rust backend.

    Drop-in replacement for ``phono3c.detailed_imag_self_energy_with_g``
    at a single temperature.  Writes into the three output arrays in
    place:

    - ``detailed_imag_self_energy``:
      ``(num_triplets, num_band0, num_band, num_band)``.
    - ``imag_self_energy_N`` / ``imag_self_energy_U``: ``(num_band0,)``
      Normal and Umklapp contributions, respectively.

    """
    import phonors

    phonors.detailed_imag_self_energy_with_g(
        detailed_imag_self_energy,
        imag_self_energy_N,
        imag_self_energy_U,
        np.ascontiguousarray(pp_strength, dtype="double"),
        np.ascontiguousarray(triplets_at_q, dtype="int64"),
        np.ascontiguousarray(weights_at_q, dtype="int64"),
        np.ascontiguousarray(bz_grid_addresses, dtype="int64"),
        np.ascontiguousarray(frequencies, dtype="double"),
        float(temperature_thz),
        np.ascontiguousarray(g, dtype="double"),
        np.ascontiguousarray(g_zero, dtype="byte"),
        float(cutoff_frequency),
    )


def compute_integration_weights(
    interaction: Interaction,
    frequency_points: NDArray[np.double],
    sigma: float | None,
    sigma_cutoff: float | None = None,
    is_collision_matrix: bool = False,
    scattering_event_class: Literal[1, 2] | None = None,
) -> IntegrationWeights:
    """Compute integration weights at the grid point set in interaction.

    Parameters
    ----------
    interaction : Interaction
        Interaction instance with the grid point set.
    frequency_points : ndarray
        Frequencies at which the weights are computed.
        shape=(num_freq_points,), dtype='double'
    sigma : float or None
        Width of the Gaussian. None selects the tetrahedron method.
    sigma_cutoff : float or None, optional
        Cutoff of the Gaussian in units of sigma. Default is None.
    is_collision_matrix : bool, optional
        When True, g[2] is computed, too. Default is False.
    scattering_event_class : int or None, optional
        With 1 or 2, g[0] or g[1] is set to zero, respectively. Default is
        None.

    """
    g, g_zero = get_triplets_integration_weights(
        interaction,
        np.array(frequency_points, dtype="double"),
        sigma,
        sigma_cutoff=sigma_cutoff,
        is_collision_matrix=is_collision_matrix,
        average_degenerate_weights=interaction.average_degenerate_weights,
    )
    if scattering_event_class in (1, 2):
        g[scattering_event_class - 1] = 0
    return IntegrationWeights(g=g, g_zero=g_zero)


def _warn_deprecated_driving_method(name: str, instead: str) -> None:
    """Warn of the methods by which ImagSelfEnergy drives Interaction.

    REMOVE-AT-V5

    """
    warnings.warn(
        f"ImagSelfEnergy.{name}() is deprecated and will be removed in v5.0. {instead}",
        DeprecationWarning,
        stacklevel=3,
    )


class ImagSelfEnergy:
    """Class for imaginary-part of self-energy of bubble diagram.

    The integration weights and the ph-ph interaction strengths are computed
    outside this class, and are given before run() is called.

    ::

        ise = ImagSelfEnergy(pp)
        ise.set_grid_point(grid_point)
        frequency_points = pp.phonons.frequencies[grid_point][pp.band_indices]
        weights = compute_integration_weights(pp, frequency_points, sigma)
        pp.run(g_zero=weights.g_zero)
        ise.integration_weights = weights
        ise.interaction_strength = pp.interaction_strength
        ise.temperature = 300
        ise.run()

    """

    def __init__(
        self,
        interaction: Interaction,
        with_detail: bool = False,
        lang: Literal["C", "Python", "Rust"] = "Rust",
    ) -> None:
        """Init method.

        Band indices to be calculated at are kept in Interaction instance.

        Parameters
        ----------
        interaction : Interaction
            Class instance of ph-ph interaction.
        with_detail : bool, optional
            Contributions to gammas for each triplets are computed. Default is
            False.
        lang : str, optional
            Backend selection.  ``"Rust"`` (default) uses the Rust backend,
            ``"C"`` the C extension, and ``"Python"`` the slow reference
            implementation.

        """
        self._pp = interaction
        self._sigma: float | None = None  # REMOVE-AT-V5
        self._sigma_cutoff: float | None = None  # REMOVE-AT-V5
        self._temperature: float | None = None
        self._frequency_points: NDArray[np.double] | None = None
        self._grid_point: int | None = None

        if lang in ("C", "Rust"):
            lang = resolve_lang(lang)
        self._lang: Literal["C", "Python", "Rust"] = lang
        log_dispatch(lang, "ImagSelfEnergy.__init__")
        self._imag_self_energy: NDArray[np.double] | None = None
        self._detailed_imag_self_energy: NDArray[np.double] | None = None
        self._pp_strength: NDArray[np.double] | None = None
        self._frequencies: NDArray[np.double] | None = None
        self._triplets_at_q: TripletsAtQ | None = None
        self._with_detail: bool = with_detail
        self._cutoff_frequency: float = interaction.cutoff_frequency

        self._integration_weights: IntegrationWeights | None = None
        self._ise_N: NDArray[np.double] | None = None
        self._ise_U: NDArray[np.double] | None = None

        # Unit to THz of Gamma
        self._unit_conversion: float = (
            18
            * np.pi
            / (get_physical_units().Hbar * get_physical_units().EV) ** 2
            / (2 * np.pi * get_physical_units().THz) ** 2
            * get_physical_units().EV ** 2
        )

    def run(self) -> None:
        """Calculate imaginary-part of self-energies."""
        if self._pp_strength is None:  # REMOVE-AT-V5
            self.run_interaction()
        assert self._pp_strength is not None

        num_band0 = self._pp_strength.shape[1]

        if self._frequency_points is None:
            self._imag_self_energy = np.zeros(num_band0, dtype="double")
            if self._with_detail:
                self._detailed_imag_self_energy = np.empty_like(self._pp_strength)
                self._detailed_imag_self_energy[:] = 0
                self._ise_N = np.zeros_like(self._imag_self_energy)
                self._ise_U = np.zeros_like(self._imag_self_energy)
            self._run_with_band_indices()
        else:
            self._imag_self_energy = np.zeros(
                (len(self._frequency_points), num_band0), order="C", dtype="double"
            )
            if self._with_detail:
                self._detailed_imag_self_energy = np.zeros(
                    (len(self._frequency_points),) + self._pp_strength.shape,
                    order="C",
                    dtype="double",
                )
                self._ise_N = np.zeros_like(self._imag_self_energy)
                self._ise_U = np.zeros_like(self._imag_self_energy)
            self._run_with_frequency_points()

    # REMOVE-AT-V5
    def run_interaction(self, is_full_pp: bool = True) -> None:
        """Calculate ph-ph interaction.

        This method is deprecated and will be removed in v5.0. Use
        ``Interaction.run`` and the ``interaction_strength`` attribute.

        """
        _warn_deprecated_driving_method(
            "run_interaction",
            "Use Interaction.run() and the interaction_strength attribute.",
        )
        if (
            is_full_pp
            or self._frequency_points is not None
            or self._integration_weights is None
        ):
            self._pp.run()
        else:
            self._pp.run(g_zero=self._integration_weights.g_zero)
        self._pp_strength = self._pp.interaction_strength

    # REMOVE-AT-V5
    def run_integration_weights(
        self, scattering_event_class: Literal[1, 2] | None = None
    ) -> None:
        """Compute integration weights at grid points.

        This method is deprecated and will be removed in v5.0. Use
        ``compute_integration_weights`` and the ``integration_weights``
        attribute.

        """
        _warn_deprecated_driving_method(
            "run_integration_weights",
            "Use compute_integration_weights() and the integration_weights attribute.",
        )
        if self._frequency_points is None:
            assert self._frequencies is not None
            assert self._grid_point is not None
            bi = self._pp.band_indices
            f_points = self._frequencies[self._grid_point][bi]
        else:
            f_points = self._frequency_points

        from phono3py.phonon3.collision_matrix import CollisionMatrix

        self._integration_weights = compute_integration_weights(
            self._pp,
            f_points,
            self._sigma,
            sigma_cutoff=self._sigma_cutoff,
            is_collision_matrix=isinstance(self, CollisionMatrix),
            scattering_event_class=scattering_event_class,
        )

    @property
    def imag_self_energy(self) -> NDArray[np.double] | None:
        """Return calculated imaginary-part of self-energies."""
        if self._cutoff_frequency is None:
            return self._imag_self_energy
        else:
            assert self._imag_self_energy is not None
            return self._average_by_degeneracy(self._imag_self_energy)

    # REMOVE-AT-V5
    def get_imag_self_energy(self) -> NDArray[np.double] | None:
        """Return calculated imaginary-part of self-energies.

        This method is deprecated and will be removed in v5.0. Use the
        ``imag_self_energy`` attribute.

        """
        warnings.warn(
            "ImagSelfEnergy.get_imag_self_energy() is deprecated and will be "
            "removed in v5.0. Use the imag_self_energy attribute.",
            DeprecationWarning,
            stacklevel=2,
        )
        return self.imag_self_energy

    def get_imag_self_energy_N_and_U(
        self,
    ) -> tuple[NDArray[np.double] | None, NDArray[np.double] | None]:
        """Return normal and Umklapp contributions.

        Three-phonon scatterings are categorized into normal and Umklapp and
        the contributions of the triplets to imaginary-part of self-energies
        are returned.

        """
        if self._cutoff_frequency is None:
            return self._ise_N, self._ise_U
        else:
            assert self._ise_N is not None
            assert self._ise_U is not None
            return (
                self._average_by_degeneracy(self._ise_N),
                self._average_by_degeneracy(self._ise_U),
            )

    @property
    def detailed_imag_self_energy(self) -> NDArray[np.double] | None:
        """Return triplets contributions to imaginary-part of self-energies."""
        return self._detailed_imag_self_energy

    # REMOVE-AT-V5
    def get_detailed_imag_self_energy(self) -> NDArray[np.double] | None:
        """Return triplets contributions to imaginary-part of self-energies.

        This method is deprecated and will be removed in v5.0. Use the
        ``detailed_imag_self_energy`` attribute.

        """
        warnings.warn(
            "ImagSelfEnergy.get_detailed_imag_self_energy() is deprecated and will be "
            "removed in v5.0. Use the detailed_imag_self_energy attribute.",
            DeprecationWarning,
            stacklevel=2,
        )
        return self.detailed_imag_self_energy

    @property
    def integration_weights(self) -> IntegrationWeights | None:
        """Setter and getter of integration weights."""
        return self._integration_weights

    @integration_weights.setter
    def integration_weights(self, integration_weights: IntegrationWeights) -> None:
        self._integration_weights = integration_weights

    @property
    def interaction_strength(self) -> NDArray[np.double] | None:
        """Setter and getter of ph-ph interaction strengths.

        shape=(num_triplets, num_specified_band, num_band, num_band),
        dtype='double', order='C'

        """
        return self._pp_strength

    @interaction_strength.setter
    def interaction_strength(
        self, interaction_strength: NDArray[np.double] | None
    ) -> None:
        self._pp_strength = interaction_strength

    # REMOVE-AT-V5
    def get_integration_weights(
        self,
    ) -> tuple[NDArray[np.double] | None, NDArray[np.byte] | None]:
        """Return the arrays of ``integration_weights``.

        This method is deprecated and will be removed in v5.0. Use the
        ``integration_weights`` attribute.

        """
        warnings.warn(
            "ImagSelfEnergy.get_integration_weights() is deprecated and will be "
            "removed in v5.0. Use the integration_weights attribute.",
            DeprecationWarning,
            stacklevel=2,
        )
        if self._integration_weights is None:
            return None, None
        return self._integration_weights.g, self._integration_weights.g_zero

    @property
    def unit_conversion_factor(self) -> float:
        """Return unit conversion factor of gamma."""
        return self._unit_conversion

    # REMOVE-AT-V5
    def get_unit_conversion_factor(self) -> float:
        """Return unit conversion factor of gamma.

        This method is deprecated and will be removed in v5.0. Use the
        ``unit_conversion_factor`` attribute.

        """
        warnings.warn(
            "ImagSelfEnergy.get_unit_conversion_factor() is deprecated and will be "
            "removed in v5.0. Use the unit_conversion_factor attribute.",
            DeprecationWarning,
            stacklevel=2,
        )
        return self.unit_conversion_factor

    def set_grid_point(self, grid_point: int | None = None) -> None:
        """Set a grid point at which calculation will be performed."""
        if grid_point is None:
            self._grid_point = None
        else:
            self._pp.set_grid_point(grid_point)
            self._integration_weights = None
            self._pp_strength = None
            self._triplets_at_q = self._pp.triplets_at_q
            self._grid_point = grid_point
            assert self._pp.phonons is not None
            self._frequencies = self._pp.phonons.frequencies
            self._eigenvectors = self._pp.phonons.eigenvectors

    # REMOVE-AT-V5
    def set_sigma(self, sigma: float | None, sigma_cutoff: float | None = None) -> None:
        """Set sigma value. None means tetrahedron method.

        This method is deprecated and will be removed in v5.0. Give sigma to
        ``compute_integration_weights``.

        """
        _warn_deprecated_driving_method(
            "set_sigma", "Give sigma to compute_integration_weights()."
        )
        if sigma is None:
            self._sigma = None
        else:
            self._sigma = float(sigma)

        if sigma_cutoff is None:
            self._sigma_cutoff = None
        else:
            self._sigma_cutoff = float(sigma_cutoff)

        self._integration_weights = None
        self._pp_strength = None

    @property
    def frequency_points(self) -> NDArray[np.double] | None:
        """Getter and setter of sampling frequency points."""
        return self._frequency_points

    @frequency_points.setter
    def frequency_points(self, frequency_points: NDArray[np.double] | None) -> None:
        if frequency_points is None:
            self._frequency_points = None
        else:
            self._frequency_points = np.array(frequency_points, dtype="double")

    # REMOVE-AT-V5
    def set_frequency_points(self, frequency_points: NDArray[np.double] | None) -> None:
        """Set frequency points where spectrum calculation will be performed.

        This method is deprecated and will be removed in v5.0. Use the
        ``frequency_points`` attribute.

        """
        warnings.warn(
            "ImagSelfEnergy.set_frequency_points() is deprecated and will be "
            "removed in v5.0. Use the frequency_points attribute.",
            DeprecationWarning,
            stacklevel=2,
        )
        self.frequency_points = frequency_points

    @property
    def temperature(self) -> float | None:
        """Getter and setter of temperature."""
        return self._temperature

    @temperature.setter
    def temperature(self, temperature: float | None) -> None:
        if temperature is None:
            self._temperature = None
        else:
            self._temperature = float(temperature)

    # REMOVE-AT-V5
    def set_temperature(self, temperature: float | None) -> None:
        """Set temperature where calculation will be performed.

        This method is deprecated and will be removed in v5.0. Use the
        ``temperature`` attribute.

        """
        warnings.warn(
            "ImagSelfEnergy.set_temperature() is deprecated and will be "
            "removed in v5.0. Use the temperature attribute.",
            DeprecationWarning,
            stacklevel=2,
        )
        self.temperature = temperature

    # REMOVE-AT-V5
    def set_averaged_pp_interaction(self, ave_pp: NDArray[np.double]) -> None:
        """Set averaged ph-ph interactions.

        This method is deprecated and will be removed in v5.0. Use the
        ``interaction_strength`` attribute.

        """
        _warn_deprecated_driving_method(
            "set_averaged_pp_interaction", "Use the interaction_strength attribute."
        )
        assert self._triplets_at_q is not None
        num_triplets = len(self._triplets_at_q.triplets)
        num_band = len(self._pp.primitive) * 3
        num_grid = np.prod(self._pp.mesh_numbers)
        bi = self._pp.band_indices
        self._pp_strength = np.zeros(
            (num_triplets, len(bi), num_band, num_band), dtype="double"
        )

        for i, v_ave in enumerate(ave_pp):
            self._pp_strength[:, i, :, :] = v_ave / num_grid

    # REMOVE-AT-V5
    def set_interaction_strength(
        self,
        pp_strength: NDArray[np.double],
        g_zero: NDArray[np.byte] | None = None,
    ) -> None:
        """Set ph-ph interaction strengths.

        This method is deprecated and will be removed in v5.0. Use the
        ``interaction_strength`` attribute.

        """
        _warn_deprecated_driving_method(
            "set_interaction_strength", "Use the interaction_strength attribute."
        )
        self._pp_strength = pp_strength
        if g_zero is not None and self._integration_weights is not None:
            self._integration_weights = replace(
                self._integration_weights, g_zero=g_zero
            )
        self._pp.set_interaction_strength(pp_strength, g_zero=g_zero)

    # REMOVE-AT-V5
    def delete_integration_weights(self) -> None:
        """Delete large ndarray's.

        This method is deprecated and will be removed in v5.0.

        """
        _warn_deprecated_driving_method(
            "delete_integration_weights",
            "The arrays are replaced when new ones are given.",
        )
        self._integration_weights = None
        self._pp_strength = None

    def _run_with_band_indices(self) -> None:
        if self._integration_weights is not None:
            if self._lang == "C":
                if self._with_detail:
                    # self._detailed_imag_self_energy.shape =
                    #    (num_triplets, num_band0, num_band, num_band)
                    # self._imag_self_energy is also set.
                    self._run_c_detailed_with_band_indices_with_g()
                else:
                    # self._imag_self_energy.shape = (num_band0,)
                    self._run_c_with_band_indices_with_g()
            elif self._lang == "Rust":
                if self._with_detail:
                    self._run_rust_detailed_with_band_indices_with_g()
                else:
                    self._run_rust_with_band_indices_with_g()
            else:
                print("Running into _run_py_with_band_indices_with_g()")
                print("This routine is super slow and only for the test.")
                self._run_py_with_band_indices_with_g()
        else:
            print(
                "get_triplets_integration_weights must be executed "
                "before calling this method."
            )
            import sys

            sys.exit(1)

    def _run_with_frequency_points(self) -> None:
        if self._integration_weights is not None:
            if self._lang == "C":
                if self._with_detail:
                    self._run_c_detailed_with_frequency_points_with_g()
                else:
                    self._run_c_with_frequency_points_with_g()
            elif self._lang == "Rust":
                if self._with_detail:
                    self._run_rust_detailed_with_frequency_points_with_g()
                else:
                    self._run_rust_with_frequency_points_with_g()
            else:
                print("Running into _run_py_with_frequency_points_with_g()")
                print("This routine is super slow and only for the test.")
                self._run_py_with_frequency_points_with_g()
        else:
            print(
                "get_triplets_integration_weights must be executed "
                "before calling this method."
            )
            import sys

            sys.exit(1)

    def _run_c_with_band_indices_with_g(self) -> None:
        import phono3py._phono3py as phono3c  # type: ignore[import-untyped]

        assert self._pp_strength is not None
        assert self._temperature is not None
        assert self._integration_weights is not None
        assert self._imag_self_energy is not None
        assert self._triplets_at_q is not None
        assert self._frequencies is not None

        phono3c.imag_self_energy_with_g(
            self._imag_self_energy,
            self._pp_strength,
            self._triplets_at_q.triplets,
            self._triplets_at_q.weights,
            self._frequencies,
            self._temperature * get_physical_units().KB / get_physical_units().THzToEv,
            self._integration_weights.g,
            self._integration_weights.g_zero,
            self._cutoff_frequency,
            -1,
        )
        self._imag_self_energy *= self._unit_conversion

    def _run_c_detailed_with_band_indices_with_g(self) -> None:
        import phono3py._phono3py as phono3c  # type: ignore[import-untyped]

        assert self._pp_strength is not None
        assert self._temperature is not None
        assert self._integration_weights is not None
        assert self._detailed_imag_self_energy is not None
        assert self._ise_N is not None
        assert self._ise_U is not None
        assert self._imag_self_energy is not None
        assert self._triplets_at_q is not None
        assert self._frequencies is not None

        phono3c.detailed_imag_self_energy_with_g(
            self._detailed_imag_self_energy,
            self._ise_N,  # Normal
            self._ise_U,  # Umklapp
            self._pp_strength,
            self._triplets_at_q.triplets,
            self._triplets_at_q.weights,
            self._pp.bz_grid.addresses,
            self._frequencies,
            self._temperature * get_physical_units().KB / get_physical_units().THzToEv,
            self._integration_weights.g,
            self._integration_weights.g_zero,
            self._cutoff_frequency,
        )

        self._detailed_imag_self_energy *= self._unit_conversion
        self._ise_N *= self._unit_conversion
        self._ise_U *= self._unit_conversion
        self._imag_self_energy = self._ise_N + self._ise_U

    def _run_c_with_frequency_points_with_g(self) -> None:
        import phono3py._phono3py as phono3c  # type: ignore[import-untyped]

        assert self._pp_strength is not None
        assert self._temperature is not None
        assert self._frequency_points is not None
        assert self._imag_self_energy is not None
        assert self._triplets_at_q is not None
        assert self._frequencies is not None
        assert self._integration_weights is not None
        num_band0 = self._pp_strength.shape[1]
        ise_at_f = np.zeros(num_band0, dtype="double")

        for i in range(len(self._frequency_points)):
            phono3c.imag_self_energy_with_g(
                ise_at_f,
                self._pp_strength,
                self._triplets_at_q.triplets,
                self._triplets_at_q.weights,
                self._frequencies,
                self._temperature
                * get_physical_units().KB
                / get_physical_units().THzToEv,
                self._integration_weights.g,
                self._integration_weights.g_zero,
                self._cutoff_frequency,
                i,
            )
            self._imag_self_energy[i] = ise_at_f
        self._imag_self_energy *= self._unit_conversion

    def _run_c_detailed_with_frequency_points_with_g(self) -> None:
        import phono3py._phono3py as phono3c  # type: ignore[import-untyped]

        assert self._pp_strength is not None
        assert self._temperature is not None
        assert self._frequency_points is not None
        assert self._detailed_imag_self_energy is not None
        assert self._ise_N is not None
        assert self._ise_U is not None
        assert self._imag_self_energy is not None
        assert self._triplets_at_q is not None
        assert self._frequencies is not None
        assert self._integration_weights is not None
        num_band0 = self._pp_strength.shape[1]
        g_shape = list(self._integration_weights.g.shape)
        g_shape[2] = num_band0
        g = np.zeros((2,) + self._pp_strength.shape, order="C", dtype="double")
        detailed_ise_at_f = np.zeros(
            self._detailed_imag_self_energy.shape[1:5], order="C", dtype="double"
        )
        ise_at_f_N = np.zeros(num_band0, dtype="double")
        ise_at_f_U = np.zeros(num_band0, dtype="double")
        _g_zero = np.zeros(g_shape, dtype="byte", order="C")

        for i in range(len(self._frequency_points)):
            for j in range(g.shape[2]):  # type: ignore
                g[:, :, j, :, :] = self._integration_weights.g[:, :, i, :, :]
                phono3c.detailed_imag_self_energy_with_g(
                    detailed_ise_at_f,
                    ise_at_f_N,
                    ise_at_f_U,
                    self._pp_strength,
                    self._triplets_at_q.triplets,
                    self._triplets_at_q.weights,
                    self._pp.bz_grid.addresses,
                    self._frequencies,
                    self._temperature
                    * get_physical_units().KB
                    / get_physical_units().THzToEv,
                    g,
                    _g_zero,
                    self._cutoff_frequency,
                )
            self._detailed_imag_self_energy[i] = (
                detailed_ise_at_f * self._unit_conversion
            )
            self._ise_N[i] = ise_at_f_N * self._unit_conversion
            self._ise_U[i] = ise_at_f_U * self._unit_conversion
            self._imag_self_energy[i] = self._ise_N[i] + self._ise_U[i]

    def _run_rust_with_band_indices_with_g(self) -> None:
        assert self._pp_strength is not None
        assert self._temperature is not None
        assert self._integration_weights is not None
        assert self._imag_self_energy is not None
        assert self._triplets_at_q is not None
        assert self._frequencies is not None

        run_imag_self_energy_with_g_rust(
            self._imag_self_energy,
            self._pp_strength,
            self._triplets_at_q.triplets,
            self._triplets_at_q.weights,
            self._frequencies,
            self._temperature * get_physical_units().KB / get_physical_units().THzToEv,
            self._integration_weights.g,
            self._integration_weights.g_zero,
            self._cutoff_frequency,
            -1,
        )
        self._imag_self_energy *= self._unit_conversion

    def _run_rust_detailed_with_band_indices_with_g(self) -> None:
        assert self._pp_strength is not None
        assert self._temperature is not None
        assert self._integration_weights is not None
        assert self._detailed_imag_self_energy is not None
        assert self._ise_N is not None
        assert self._ise_U is not None
        assert self._imag_self_energy is not None
        assert self._triplets_at_q is not None
        assert self._frequencies is not None

        run_detailed_imag_self_energy_with_g_rust(
            self._detailed_imag_self_energy,
            self._ise_N,  # Normal
            self._ise_U,  # Umklapp
            self._pp_strength,
            self._triplets_at_q.triplets,
            self._triplets_at_q.weights,
            self._pp.bz_grid.addresses,
            self._frequencies,
            self._temperature * get_physical_units().KB / get_physical_units().THzToEv,
            self._integration_weights.g,
            self._integration_weights.g_zero,
            self._cutoff_frequency,
        )

        self._detailed_imag_self_energy *= self._unit_conversion
        self._ise_N *= self._unit_conversion
        self._ise_U *= self._unit_conversion
        self._imag_self_energy = self._ise_N + self._ise_U

    def _run_rust_with_frequency_points_with_g(self) -> None:
        assert self._pp_strength is not None
        assert self._temperature is not None
        assert self._frequency_points is not None
        assert self._imag_self_energy is not None
        assert self._triplets_at_q is not None
        assert self._frequencies is not None
        assert self._integration_weights is not None
        num_band0 = self._pp_strength.shape[1]
        ise_at_f = np.zeros(num_band0, dtype="double")

        for i in range(len(self._frequency_points)):
            run_imag_self_energy_with_g_rust(
                ise_at_f,
                self._pp_strength,
                self._triplets_at_q.triplets,
                self._triplets_at_q.weights,
                self._frequencies,
                self._temperature
                * get_physical_units().KB
                / get_physical_units().THzToEv,
                self._integration_weights.g,
                self._integration_weights.g_zero,
                self._cutoff_frequency,
                i,
            )
            self._imag_self_energy[i] = ise_at_f
        self._imag_self_energy *= self._unit_conversion

    def _run_rust_detailed_with_frequency_points_with_g(self) -> None:
        """Compute the detailed imag. self-energy at each frequency point.

        The Rust function takes weights for each band index. At a frequency
        point, the same weights are given to all the band indices.

        """
        assert self._pp_strength is not None
        assert self._temperature is not None
        assert self._frequency_points is not None
        assert self._integration_weights is not None
        assert self._detailed_imag_self_energy is not None
        assert self._ise_N is not None
        assert self._ise_U is not None
        assert self._triplets_at_q is not None
        assert self._frequencies is not None
        pp_shape = self._pp_strength.shape

        for i in range(len(self._frequency_points)):
            run_detailed_imag_self_energy_with_g_rust(
                self._detailed_imag_self_energy[i],
                self._ise_N[i],
                self._ise_U[i],
                self._pp_strength,
                self._triplets_at_q.triplets,
                self._triplets_at_q.weights,
                self._pp.bz_grid.addresses,
                self._frequencies,
                self._temperature
                * get_physical_units().KB
                / get_physical_units().THzToEv,
                np.broadcast_to(
                    self._integration_weights.g[:, :, [i]], (2,) + pp_shape
                ),
                np.broadcast_to(self._integration_weights.g_zero[:, [i]], pp_shape),
                self._cutoff_frequency,
            )

        self._detailed_imag_self_energy *= self._unit_conversion
        self._ise_N *= self._unit_conversion
        self._ise_U *= self._unit_conversion
        self._imag_self_energy = self._ise_N + self._ise_U

    def _run_py_with_band_indices_with_g(self) -> None:
        assert self._temperature is not None
        if self._temperature > 0:
            self._ise_thm_with_band_indices()
        else:
            self._ise_thm_with_band_indices_0K()

    def _ise_thm_with_band_indices(self) -> None:
        assert self._frequencies is not None
        assert self._triplets_at_q is not None
        assert self._temperature is not None
        assert self._pp_strength is not None
        assert self._integration_weights is not None
        assert self._imag_self_energy is not None
        freqs = self._frequencies[self._triplets_at_q.triplets[:, [1, 2]]]
        freqs = np.where(freqs > self._cutoff_frequency, freqs, 1)
        n = np.asarray(bose_einstein_dist(freqs, self._temperature))
        for i, (tp, w, interaction) in enumerate(
            zip(
                self._triplets_at_q.triplets,
                self._triplets_at_q.weights,
                self._pp_strength,
                strict=True,
            )
        ):
            for j, k in list(np.ndindex(interaction.shape[1:])):
                f1 = self._frequencies[tp[1]][j]
                f2 = self._frequencies[tp[2]][k]
                if f1 > self._cutoff_frequency and f2 > self._cutoff_frequency:
                    n2 = n[i, 0, j]
                    n3 = n[i, 1, k]
                    g1 = self._integration_weights.g[0, i, :, j, k]
                    g2_g3 = self._integration_weights.g[1, i, :, j, k]  # g2 - g3
                    self._imag_self_energy[:] += (
                        ((n2 + n3 + 1) * g1 + (n2 - n3) * (g2_g3))
                        * interaction[:, j, k]
                        * w
                    )

        self._imag_self_energy *= self._unit_conversion

    def _ise_thm_with_band_indices_0K(self) -> None:
        assert self._triplets_at_q is not None
        assert self._pp_strength is not None
        assert self._integration_weights is not None
        assert self._imag_self_energy is not None
        for i, (w, interaction) in enumerate(
            zip(self._triplets_at_q.weights, self._pp_strength, strict=True)
        ):
            for j, k in list(np.ndindex(interaction.shape[1:])):
                g1 = self._integration_weights.g[0, i, :, j, k]
                self._imag_self_energy[:] += g1 * interaction[:, j, k] * w

        self._imag_self_energy *= self._unit_conversion

    def _run_py_with_frequency_points_with_g(self) -> None:
        assert self._temperature is not None
        if self._temperature > 0:
            self._ise_thm_with_frequency_points()
        else:
            self._ise_thm_with_frequency_points_0K()

    def _ise_thm_with_frequency_points(self) -> None:
        assert self._triplets_at_q is not None
        assert self._pp_strength is not None
        assert self._frequencies is not None
        assert self._temperature is not None
        assert self._integration_weights is not None
        assert self._imag_self_energy is not None
        for i, (tp, w, interaction) in enumerate(
            zip(
                self._triplets_at_q.triplets,
                self._triplets_at_q.weights,
                self._pp_strength,
                strict=True,
            )
        ):
            for j, k in list(np.ndindex(interaction.shape[1:])):
                f1 = self._frequencies[tp[1]][j]
                f2 = self._frequencies[tp[2]][k]
                if f1 > self._cutoff_frequency and f2 > self._cutoff_frequency:
                    n2 = bose_einstein_dist(f1, self._temperature)
                    n3 = bose_einstein_dist(f2, self._temperature)
                    g1 = self._integration_weights.g[0, i, :, j, k]
                    g2_g3 = self._integration_weights.g[1, i, :, j, k]  # g2 - g3
                    for ll in range(len(interaction)):
                        self._imag_self_energy[:, ll] += (
                            ((n2 + n3 + 1) * g1 + (n2 - n3) * (g2_g3))
                            * interaction[ll, j, k]
                            * w
                        )

        self._imag_self_energy *= self._unit_conversion

    def _ise_thm_with_frequency_points_0K(self) -> None:
        assert self._triplets_at_q is not None
        assert self._pp_strength is not None
        assert self._integration_weights is not None
        assert self._imag_self_energy is not None
        for i, (w, interaction) in enumerate(
            zip(self._triplets_at_q.weights, self._pp_strength, strict=True)
        ):
            for j, k in list(np.ndindex(interaction.shape[1:])):
                g1 = self._integration_weights.g[0, i, :, j, k]
                for ll in range(len(interaction)):
                    self._imag_self_energy[:, ll] += g1 * interaction[ll, j, k] * w

        self._imag_self_energy *= self._unit_conversion

    def _average_by_degeneracy(
        self, imag_self_energy: NDArray[np.double]
    ) -> NDArray[np.double]:
        assert self._pp.phonons is not None
        assert self._grid_point is not None
        return average_by_degeneracy(
            imag_self_energy,
            self._pp.band_indices,
            self._pp.phonons.degenerate_ids[self._grid_point],
        )


def get_imag_self_energy(
    interaction: Interaction,
    grid_points: NDArray[np.int64] | Sequence[int],
    temperatures: NDArray[np.double] | Sequence[float],
    sigmas: Sequence[float | None] | None = None,
    frequency_points: NDArray[np.double] | Sequence[float] | None = None,
    frequency_step: float | None = None,
    num_frequency_points: int | None = None,
    frequency_points_at_bands: bool = False,
    num_points_in_batch: int | None = None,
    scattering_event_class: Literal[1, 2] | None = None,
    write_gamma_detail: bool = False,
    return_gamma_detail: bool = False,
    output_filename: str | None = None,
    log_level: int = 0,
    lang: Literal["C", "Python", "Rust"] = "Rust",
    nac_q_direction: Sequence[float] | NDArray[np.double] | None = None,
) -> tuple[NDArray[np.double] | None, NDArray[np.double], list[NDArray[np.double]]]:
    """Imaginary-part of self-energy at frequency points.

    Band indices to be calculated at are found in Interaction instance.

    Parameters
    ----------
    interaction : Interaction
        Ph-ph interaction.
    grid_points : array_like
        Grid-point indices where imag-self-energies are calculated.
        dtype=int, shape=(grid_points,)
    temperatures : array_like
        Temperatures where imag-self-energies are calculated.
        dtype=float, shape=(temperatures,)
    sigmas : Sequence, optional
        A set of sigmas. simgas=[None, ] means to use tetrahedron method,
        otherwise smearing method with real positive value of sigma.
        For example, sigmas=[None, 0.01, 0.03] is possible. Default is None,
        which results in [None, ].
        dtype=float, shape=(sigmas,)
    frequency_points : array_like, optional
        Frequency sampling points. Default is None. With
        frequency_points_at_bands=False and frequency_points is None,
        num_frequency_points or frequency_step is used to generate uniform
        frequency sampling points.
        dtype=float, shape=(frequency_points,)
    frequency_step : float, optional
        Uniform pitch of frequency sampling points. Default is None. This
        results in using num_frequency_points.
    num_frequency_points: int, optional
        Number of sampling sampling points to be used instead of
        frequency_step. This number includes end points. Default is None,
        which gives 201.
    frequency_points_at_bands : bool, optional
        Phonon band frequencies are used as frequency points when True.
        Default is False.
    num_points_in_batch: int, optional
        Number of sampling points in one batch. This is for the frequency
        sampling mode and the sampling points are divided into batches.
        Lager number provides efficient use of multi-cores but more
        memory demanding. Default is None, which give the number of 10.
    scattering_event_class : int, optional
        Specific choice of scattering event class, 1 or 2 that is specified
        1 or 2, respectively. The result is stored in gammas. Therefore
        usual gammas are not stored in the variable. Default is None, which
        doesn't specify scattering_event_class.
    write_gamma_detail : bool, optional
        Detailed gammas are written into a file in hdf5. Default is False.
    return_gamma_detail : bool, optional
        With True, detailed gammas are returned. Default is False.
    log_level: int
        Log level. Default is 0.
    nac_q_direction : array_like, optional
        q-direction in reduced coordinates for NAC at Gamma. It is used only
        for Gamma in grid_points. Default is None, which means no NAC at Gamma.
        shape=(3,)

    Returns
    -------
    tuple :
        (frequency_points, gammas) are returned. With return_gamma_detail=True,
        (frequency_points, gammas, detailed_gamma) are returned.
        detailed_gamma is a list of detailed_gamma_at_gp's.

        When frequency_points_at_bands is True,

            gamma.shape = (sigmas, temperatures, grid_points, band_indices)
            detailed_gamma_at_gp.shape = (sigmas, temperatures, triplets,
                                          band_indices, num_band, num_band)
        else:
            detailed_gamma_at_gp = np.zeros(
                (len(_sigmas), len(temperatures), _num_frequency_points,
                 len(weights), num_band0, num_band, num_band),
                dtype='double')

        otherwise

            gamma.shape = (sigmas, temperatures, grid_points,
                           band_indices, frequency_points)
            detailed_gamma_at_gp.shape = (sigmas, temperatures, triplets,
                                          frequency_points,
                                          band_indices, num_band, num_band)

    """
    if sigmas is None:
        _sigmas: Sequence[float | None] = [None]
    else:
        _sigmas = sigmas

    _temperatures = np.asarray(temperatures, dtype="double")

    assert interaction.phonons is not None
    max_phonon_freq = float(np.amax(interaction.phonons.frequencies))  # type: ignore[arg-type]

    num_band0 = len(interaction.band_indices)

    if frequency_points_at_bands:
        _frequency_points = None
        _num_frequency_points = num_band0
        gamma = np.zeros(  # type: ignore[call-overload, assignment]
            (len(_sigmas), len(_temperatures), len(grid_points), _num_frequency_points),
            dtype="double",
            order="C",
        )
    else:
        _frequency_points = get_frequency_points(
            max_phonon_freq=max_phonon_freq,
            sigmas=_sigmas,
            frequency_points=frequency_points,
            frequency_step=frequency_step,
            num_frequency_points=num_frequency_points,
        )
        _num_frequency_points = len(_frequency_points)
        gamma = np.zeros(  # type: ignore[call-overload, assignment]
            (
                len(_sigmas),
                len(_temperatures),
                len(grid_points),
                num_band0,
                _num_frequency_points,
            ),
            dtype="double",
            order="C",
        )

    detailed_gamma: list[NDArray[np.double]] = []

    for i, gp in enumerate(grid_points):
        pp = interaction
        if nac_q_direction is not None and gp == interaction.bz_grid.gp_Gamma:
            pp = interaction.get_interaction_at_gamma(nac_q_direction)
        ise = ImagSelfEnergy(
            pp,
            with_detail=(write_gamma_detail or return_gamma_detail),
            lang=lang,
        )
        ise.set_grid_point(gp)

        if log_level:
            bz_grid = interaction.bz_grid
            assert pp.triplets_at_q is not None
            weights = pp.triplets_at_q.weights
            if len(grid_points) > 1:
                print(
                    "---------------- Imaginary part of self energy -o- (%d/%d) "
                    "----------------" % (i + 1, len(grid_points))
                )
            else:
                print(
                    "-------------------- Imaginary part of self energy -o- "
                    "--------------------"
                )
            print("Grid point: %d" % gp)
            print("Number of ir-triplets: %d / %d" % (len(weights), weights.sum()))

        pp.run()
        ise.interaction_strength = pp.interaction_strength
        assert pp.phonons is not None
        frequencies = pp.phonons.frequencies[gp]

        if log_level:
            qpoint = np.dot(bz_grid.QDinv, bz_grid.addresses[gp])
            print("Phonon frequencies at (%4.2f, %4.2f, %4.2f):" % tuple(qpoint))
            for bi, freq in enumerate(frequencies):
                print("%3d  %f" % (bi + 1, freq))
            sys.stdout.flush()

        _get_imag_self_energy_at_gp(
            gamma,
            detailed_gamma,
            i,
            gp,
            _sigmas,
            _temperatures,
            _frequency_points,
            _num_frequency_points,
            scattering_event_class,
            num_points_in_batch,
            pp,
            ise,
            write_gamma_detail,
            return_gamma_detail,
            output_filename,
            log_level,
        )

    return _frequency_points, gamma, detailed_gamma


def _get_imag_self_energy_at_gp(
    gamma: NDArray[np.double],
    detailed_gamma: list[NDArray[np.double]],
    i: int,
    gp: int,
    sigmas: Sequence[float | None],
    temperatures: NDArray[np.double],
    frequency_points: NDArray[np.double] | None,
    num_frequency_points: int,
    scattering_event_class: Literal[1, 2] | None,
    num_points_in_batch: int | None,
    interaction: Interaction,
    ise: ImagSelfEnergy,
    write_gamma_detail: bool,
    return_gamma_detail: bool,
    output_filename: str | None,
    log_level: int,
) -> None:
    num_band0 = len(interaction.band_indices)
    assert interaction.phonons is not None
    frequencies = interaction.phonons.frequencies
    assert frequencies is not None
    mesh = interaction.mesh_numbers
    bz_grid = interaction.bz_grid

    if write_gamma_detail or return_gamma_detail:
        assert interaction.triplets_at_q is not None
        triplets = interaction.triplets_at_q.triplets
        weights = interaction.triplets_at_q.weights
        num_band = frequencies.shape[1]
        if frequency_points is None:
            detailed_gamma_at_gp = np.zeros(
                (
                    len(sigmas),
                    len(temperatures),
                    len(weights),
                    num_band0,
                    num_band,
                    num_band,
                ),
                dtype="double",
            )
        else:
            detailed_gamma_at_gp = np.zeros(  # type: ignore[call-overload, assignment]
                (
                    len(sigmas),
                    len(temperatures),
                    num_frequency_points,
                    len(weights),
                    num_band0,
                    num_band,
                    num_band,
                ),
                dtype="double",
            )
    else:
        detailed_gamma_at_gp = None

    for j, sigma in enumerate(sigmas):
        if log_level:
            if sigma:
                print("Sigma: %s" % sigma)
            else:
                print("Tetrahedron method is used for BZ integration.")

        _get_imag_self_energy_at_sigma(
            gamma,
            detailed_gamma_at_gp,
            i,
            j,
            temperatures,
            frequency_points,
            scattering_event_class,
            num_points_in_batch,
            gp,
            interaction,
            sigma,
            ise,
            write_gamma_detail,
            return_gamma_detail,
            log_level,
        )

        if write_gamma_detail:
            assert detailed_gamma_at_gp is not None
            full_filename = write_gamma_detail_to_hdf5(
                temperatures,
                mesh,
                bz_grid=bz_grid,
                gamma_detail=detailed_gamma_at_gp[j],
                grid_point=gp,
                triplet=triplets,
                weight=weights,
                sigma=sigma,
                frequency_points=frequency_points,
                filename=output_filename,
                band_indices=interaction.band_indices,
            )

            if log_level:
                print(
                    "Contribution of each triplet to imaginary part of "
                    'self energy is written in\n"%s".' % full_filename
                )

        if return_gamma_detail:
            detailed_gamma.append(detailed_gamma_at_gp)


def _get_imag_self_energy_at_sigma(
    gamma: NDArray[np.double],
    detailed_gamma_at_gp: NDArray[np.double] | None,
    i: int,
    j: int,
    temperatures: NDArray[np.double],
    _frequency_points: NDArray[np.double] | None,
    scattering_event_class: Literal[1, 2] | None,
    num_points_in_batch: int | None,
    grid_point: int,
    interaction: Interaction,
    sigma: float | None,
    ise: ImagSelfEnergy,
    write_gamma_detail: bool,
    return_gamma_detail: bool,
    log_level: int,
) -> None:
    # Run one by one at frequency points
    if detailed_gamma_at_gp is None:
        detailed_gamma_at_gp_at_j = None
    else:
        detailed_gamma_at_gp_at_j = detailed_gamma_at_gp[j]

    if _frequency_points is None:
        assert interaction.phonons is not None
        frequencies = interaction.phonons.frequencies[grid_point]
        ise.integration_weights = compute_integration_weights(
            interaction,
            frequencies[interaction.band_indices],
            sigma,
            scattering_event_class=scattering_event_class,
        )
        for k, t in enumerate(temperatures):
            ise.temperature = t
            ise.run()
            gamma[j, k, i] = ise.imag_self_energy
            if write_gamma_detail or return_gamma_detail:
                assert detailed_gamma_at_gp_at_j is not None
                detailed_gamma_at_gp_at_j[k] = ise.detailed_imag_self_energy
    else:
        run_ise_at_frequency_points_batch(
            i,
            j,
            _frequency_points,
            interaction,
            sigma,
            ise,
            temperatures,
            gamma,
            write_gamma_detail=write_gamma_detail,
            return_gamma_detail=return_gamma_detail,
            detailed_gamma_at_gp=detailed_gamma_at_gp_at_j,
            scattering_event_class=scattering_event_class,
            nelems_in_batch=num_points_in_batch,
            log_level=log_level,
        )


def get_frequency_points(
    max_phonon_freq: float | None = None,
    sigmas: Sequence[float | None] | None = None,
    frequency_points: Sequence[float] | NDArray[np.double] | None = None,
    frequency_step: float | None = None,
    num_frequency_points: int | None = None,
) -> NDArray[np.double]:
    """Generate frequency points.

    This function may be mostly used for the phonon frequency axis of
    spectrum-like calculations.

    """
    if frequency_points is None:
        assert max_phonon_freq is not None
        if sigmas is not None:
            sigma_vals = [sigma for sigma in sigmas if sigma is not None]
        else:
            sigma_vals = []
        if sigma_vals:
            fmax = max_phonon_freq * 2 + np.max(sigma_vals) * 4
        else:
            fmax = max_phonon_freq * 2
        fmax *= 1.005
        fmin = 0
        _frequency_points = _sample_frequency_points(
            fmin,
            fmax,
            frequency_step=frequency_step,
            num_frequency_points=num_frequency_points,
        )
    else:
        _frequency_points = np.array(frequency_points, dtype="double")

    return _frequency_points


def _sample_frequency_points(
    f_min: float,
    f_max: float,
    frequency_step: float | None = None,
    num_frequency_points: int | None = None,
) -> NDArray[np.double]:
    frequency_points: NDArray[np.double]
    if num_frequency_points is None:
        if frequency_step is not None:
            frequency_points = np.arange(f_min, f_max, frequency_step, dtype="double")
        else:
            frequency_points = np.array(np.linspace(f_min, f_max, 201), dtype="double")
    else:
        frequency_points = np.array(
            np.linspace(f_min, f_max, num_frequency_points), dtype="double"
        )

    return frequency_points


def write_imag_self_energy(
    imag_self_energy: NDArray[np.double],
    mesh: NDArray[np.int64],
    grid_points: Sequence[int] | NDArray[np.int64],
    band_indices: Sequence[NDArray[np.int64]],
    frequency_points: NDArray[np.double] | None,
    temperatures: Sequence[float] | NDArray[np.double],
    sigmas: Sequence[float | None],
    scattering_event_class: Literal[1, 2] | None = None,
    output_filename: str | None = None,
    is_mesh_symmetry: bool = True,
    log_level: int = 0,
) -> None:
    """Write imaginary-part of self-energies into text files."""
    for sigma, ise_temps in zip(sigmas, imag_self_energy, strict=True):
        for t, ise_gps in zip(temperatures, ise_temps, strict=True):
            for gp, ise in zip(grid_points, ise_gps, strict=True):
                for i, bi in enumerate(band_indices):
                    pos = 0
                    for j in range(i):
                        pos += len(band_indices[j])
                    filename = write_imag_self_energy_at_grid_point(
                        gp,
                        bi,
                        mesh,
                        frequency_points,
                        ise[pos : (pos + len(bi))].sum(axis=0) / len(bi),
                        sigma=sigma,
                        temperature=t,
                        scattering_event_class=scattering_event_class,
                        filename=output_filename,
                        is_mesh_symmetry=is_mesh_symmetry,
                    )
                    if log_level:
                        print(
                            "Imaginary part of self-energies were "
                            'written to "%s".' % filename
                        )


def average_by_degeneracy(
    imag_self_energy: NDArray[np.double],
    band_indices: NDArray[np.int64],
    degenerate_ids_at_gp: NDArray[np.int64],
) -> NDArray[np.double]:
    """Take averages of values of energetically degenerated bands.

    Values are averaged over a degenerate set of bands only when all the bands
    of the set are in ``band_indices``. Values of a set that is only partially
    included are returned as they are, because the average over the set cannot
    be taken without the values of the missing bands.

    Parameters
    ----------
    imag_self_energy : ndarray
        Values with the band axis at the last axis for 1D arrays and at axis=1
        otherwise. The band axis corresponds to ``band_indices``.
    band_indices : ndarray
        Band indices of the values in any order. A band given more than once
        has to have the same values. shape=(len(band_indices),)
    degenerate_ids_at_gp : ndarray
        Smallest band index in the degenerate set of each band at the grid
        point, see PhononData.degenerate_ids. shape=(num_band,)

    """
    # The values are placed in an array of all bands and averaged over the
    # degenerate sets. Missing bands are NaN, so that the averages over
    # partially included sets are NaN and the values of those sets are kept.
    num_band = len(degenerate_ids_at_gp)
    if imag_self_energy.ndim == 1:
        values_all_bands = np.full(num_band, np.nan)
        values_all_bands[band_indices] = imag_self_energy
        averaged = average_over_degenerate_sets(
            values_all_bands, degenerate_ids_at_gp, 0
        )[band_indices]
    else:
        shape = (len(imag_self_energy), num_band) + imag_self_energy.shape[2:]
        values_all_bands = np.full(shape, np.nan)
        values_all_bands[:, band_indices] = imag_self_energy
        averaged = average_over_degenerate_sets(
            values_all_bands, degenerate_ids_at_gp, 1
        )[:, band_indices]
    return np.where(np.isnan(averaged), imag_self_energy, averaged)


def run_ise_at_frequency_points_batch(
    i: int,
    j: int,
    _frequency_points: NDArray[np.double],
    interaction: Interaction,
    sigma: float | None,
    ise: ImagSelfEnergy,
    temperatures: NDArray[np.double],
    gamma: NDArray[np.double],
    write_gamma_detail: bool = False,
    return_gamma_detail: bool = False,
    detailed_gamma_at_gp: NDArray[np.double] | None = None,
    scattering_event_class: Literal[1, 2] | None = None,
    nelems_in_batch: int | None = 50,
    log_level: int = 0,
) -> None:
    """Run calculations at frequency points batch by batch.

    See the details about batch in docstring of ``get_imag_self_energy``.

    """
    if nelems_in_batch is None:
        _nelems_in_batch = 10
    else:
        _nelems_in_batch = nelems_in_batch

    batches = get_freq_points_batches(len(_frequency_points), _nelems_in_batch)

    if log_level:
        print(
            "Calculations at %d frequency points are divided into "
            "%d batches." % (len(_frequency_points), len(batches))
        )

    for bi, fpts_batch in enumerate(batches):
        if log_level:
            print("%d/%d: %s" % (bi + 1, len(batches), fpts_batch + 1))
            sys.stdout.flush()

        ise.frequency_points = _frequency_points[fpts_batch]
        ise.integration_weights = compute_integration_weights(
            interaction,
            _frequency_points[fpts_batch],
            sigma,
            scattering_event_class=scattering_event_class,
        )
        for ll, t in enumerate(temperatures):
            ise.temperature = t
            ise.run()
            gamma[j, ll, i, :, fpts_batch] = ise.imag_self_energy
            if write_gamma_detail or return_gamma_detail:
                assert detailed_gamma_at_gp is not None
                detailed_gamma_at_gp[ll, fpts_batch] = ise.detailed_imag_self_energy


def get_freq_points_batches(
    tot_nelems: int, nelems: int | None = None
) -> list[NDArray[np.int64]]:
    """Divide frequency points into batches."""
    if nelems is None:
        _nelems = 10
    else:
        _nelems = nelems
    nbatch = tot_nelems // _nelems
    batches = [
        np.arange(i * _nelems, (i + 1) * _nelems, dtype="int64") for i in range(nbatch)
    ]
    if tot_nelems % _nelems > 0:
        batches.append(np.arange(_nelems * nbatch, tot_nelems, dtype="int64"))
    return batches
