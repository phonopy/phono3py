# SPDX-License-Identifier: BSD-3-Clause
"""Utilities to show various logs for main CUI script."""

from __future__ import annotations

import os
import sys
import textwrap
from typing import TYPE_CHECKING, Any

import numpy as np
from numpy.typing import NDArray
from phonopy.structure.cells import print_cell

from phono3py import Phono3py
from phono3py.cui.settings import Phono3pySettings

if TYPE_CHECKING:
    from phono3py.cui.phono3py_script import RunMode


def show_general_settings(
    settings: Phono3pySettings,
    run_mode: RunMode,
    phono3py: Phono3py,
    cell_filename: str | os.PathLike,
    interface_mode: str | None,
) -> None:
    """Show general setting information."""
    is_primitive_axes_auto = (
        isinstance(phono3py.primitive_matrix, str)
        and phono3py.primitive_matrix == "auto"
    )
    primitive_matrix = phono3py.primitive_matrix
    supercell_matrix = phono3py.supercell_matrix
    phonon_supercell_matrix = phono3py.phonon_supercell_matrix

    print("-" * 29 + " General settings " + "-" * 29)
    if settings.use_legacy_backend:
        print("Legacy C-extension backend enabled (lang=C)")
    if settings.use_pypolymlp:
        if settings.create_displacements or settings.random_displacements is not None:
            print(f"Run mode: pypolymlp + {run_mode}")
        else:
            print("Run mode: pypolymlp")
    else:
        print(f"Run mode: {run_mode}")
    if settings.hdf5_compression:
        print(f"HDF5 data compression filter: {settings.hdf5_compression}")
    if interface_mode:
        print(
            f'Crystal structure was read from "{cell_filename}" '
            f"in {interface_mode} unit."
        )
    else:
        print(f'Crystal structure was read from "{cell_filename}".')

    print_supercell_matrix(supercell_matrix, phonon_supercell_matrix)

    if primitive_matrix is not None:
        if is_primitive_axes_auto:
            print("Primitive matrix (Auto):")
        else:
            print("Primitive matrix:")
        for v in primitive_matrix:
            print(f"  {v}")


def show_deprecated_settings(settings: Phono3pySettings, confs: dict) -> None:
    """Show warnings for deprecated settings given by options or tags.

    They are printed, because the command does not show DeprecationWarning by
    default.

    Parameters
    ----------
    settings : Phono3pySettings
        Settings read from the configuration file and the command options.
    confs : dict
        Tags as written in the configuration file, in lower case, and those set
        by the command options. MP and COMPACT_FC are found here, because they
        are set only in the configuration file. SYMMETRIZE_FC3_Q is also found
        here, so that SYMMETRIZE_FC3_Q = .FALSE. shows the warning.

    """
    # REMOVE-AT-V5
    messages = []
    if settings.use_legacy_backend:
        messages.append(
            "WARNING: The legacy C-extension backend (--legacy-backend, "
            "USE_LEGACY_BACKEND) is deprecated, and the C extension will be "
            "removed in phono3py v5.0. Remove the option to use the Rust backend, "
            "the default."
        )
    if (
        settings.is_gruneisen
        or settings.ion_clamped
        or settings.band_paths is not None
        or settings.band_points is not None
        or settings.qpoints is not None
    ):
        messages.append(
            "WARNING: --gruneisen (GRUNEISEN) is deprecated and will be removed in "
            "phono3py v5.0, together with --band, --band-points, --qpoints and "
            "--ion-clamped, which are used only with it. Use the Gruneisen class "
            "in phono3py.phonon3.gruneisen from Python."
        )
    if settings.group_velocity_delta_q is not None:
        messages.append(
            "WARNING: --gv-delta-q (GV_DELTA_Q) is deprecated and will be removed "
            "in phono3py v5.0. Group velocities are calculated with the analytical "
            "derivative of the dynamical matrix by default. To use finite "
            "differences, pass gv_delta_q to Phono3py.run_thermal_conductivity "
            "from Python."
        )
    if settings.lapack_zheev_uplo is not None:
        messages.append(
            "WARNING: --uplo (LAPACK_ZHEEV_UPLO) is deprecated and will be removed "
            "in phono3py v5.0. It has no effect."
        )
    if "symmetrize_fc3_q" in confs:
        messages.append(
            "WARNING: --sym-fc3q (SYMMETRIZE_FC3_Q) is deprecated and will be "
            "removed in phono3py v5.0. Remove the option. It changes the results "
            "only when --v2 (FC3_R0_AVERAGE = .FALSE.) is used or when fc3 is not "
            "symmetric under index exchange."
        )
    if "compact_fc" in confs:
        messages.append(
            "WARNING: COMPACT_FC is deprecated and will be removed in phono3py "
            "v5.0. Use FULL_FORCE_CONSTANTS = .TRUE. instead of "
            "COMPACT_FC = .FALSE."
        )
    if "mp" in confs:
        messages.append(
            "WARNING: MP is deprecated and will be removed in phono3py v5.0. Use "
            "MESH instead. It works the same."
        )
    for message in messages:
        print(textwrap.fill(message, width=76, break_on_hyphens=False))


def print_supercell_matrix(
    supercell_matrix: NDArray[np.int64],
    phonon_supercell_matrix: NDArray[np.int64] | None = None,
) -> None:
    """Print supercell matrix."""
    if (np.diag(np.diag(supercell_matrix)) - supercell_matrix).any():
        print("Supercell matrix (dim):")
        for v in supercell_matrix:
            print("  %s" % v)
    else:
        print("Supercell (dim): %s" % np.diag(supercell_matrix))
    if phonon_supercell_matrix is not None:
        if (np.diag(np.diag(phonon_supercell_matrix)) - phonon_supercell_matrix).any():
            print("Phonon supercell matrix (dim-fc2):")
            for v in phonon_supercell_matrix:
                print("  %s" % v)
        else:
            print("Phonon supercell (dim-fc2): %s" % np.diag(phonon_supercell_matrix))


def show_phono3py_cells(phono3py: Phono3py) -> None:
    """Show crystal structures."""
    primitive = phono3py.primitive
    supercell = phono3py.supercell
    phonon_primitive = phono3py.phonon_primitive
    phonon_supercell = phono3py.phonon_supercell

    print("-" * 30 + " primitive cell " + "-" * 30)
    print_cell(primitive)
    print("-" * 32 + " supercell " + "-" * 33)
    print_cell(supercell, mapping=primitive.s2p_map)
    if phono3py.phonon_supercell_matrix is not None:
        print("-" * 19 + " primitive cell for harmonic phonon " + "-" * 20)
        print_cell(phonon_primitive)
        print("-" * 21 + " supercell for harmonic phonon " + "-" * 22)
        print_cell(phonon_supercell, mapping=phonon_primitive.s2p_map)
    print("-" * 76, flush=True)


def show_phono3py_force_constants_settings(settings: Phono3pySettings) -> None:
    """Show force constants settings."""
    read_fc3 = settings.read_fc3
    read_fc2 = settings.read_fc2
    symmetrize_fc3r = settings.is_symmetrize_fc3_r or settings.fc_symmetry
    symmetrize_fc2 = settings.is_symmetrize_fc2 or settings.fc_symmetry

    print("-" * 29 + " Force constants " + "-" * 30)
    if settings.fc_calculator == "alm" and not read_fc2:
        print("Use ALM for getting fc2 (simultaneous fit to fc2 and fc3)")
    else:
        print(
            "Imposing translational and index exchange symmetry to fc2: %s"
            % symmetrize_fc2
        )

    if settings.is_isotope or settings.is_joint_dos:
        pass
    elif settings.fc_calculator == "alm" and not read_fc3:
        print("Use ALM for getting fc3")
    else:
        print(
            "Imposing translational and index exchange symmetry to fc3: "
            "%s" % symmetrize_fc3r
        )

    if settings.cutoff_fc3_distance is not None:
        print("FC3 cutoff distance: %s" % settings.cutoff_fc3_distance)


def show_phono3py_settings(
    phono3py: Phono3py,
    settings: Phono3pySettings,
    updated_settings: dict[str, Any],
    log_level: int,
) -> None:
    """Show general calculation settings."""
    sigmas = updated_settings["sigmas"]
    temperatures = updated_settings["temperatures"]
    temperature_points = updated_settings["temperature_points"]
    cutoff_frequency = updated_settings["cutoff_frequency"]
    frequency_scale_factor = updated_settings["frequency_scale_factor"]
    frequency_step = updated_settings["frequency_step"]
    num_frequency_points = updated_settings["num_frequency_points"]

    print("-" * 27 + " Calculation settings " + "-" * 27)
    if settings.is_nac:
        print("Non-analytical term correction (NAC): %s" % settings.is_nac)
        if phono3py.nac_params:
            print("NAC unit conversion factor: %9.5f" % phono3py.nac_params["factor"])
        if settings.nac_q_direction is not None:
            print("NAC q-direction: %s" % settings.nac_q_direction)
    if settings.band_indices is not None and not settings.is_bterta:
        print(
            ("Band indices: [" + " %s" * len(settings.band_indices) + " ]")
            % tuple([np.array(bi) + 1 for bi in settings.band_indices])
        )
    if sigmas:
        text = "BZ integration: "
        for i, sigma in enumerate(sigmas):
            if sigma:
                text += "Smearing=%s" % sigma
                if settings.sigma_cutoff_width is not None:
                    text += "(%4.2f SD)" % settings.sigma_cutoff_width
            else:
                text += "Tetrahedron-method"
            if i < len(sigmas) - 1:
                text += ", "
        print(text)

    if settings.is_lbte and settings.read_collision is not None:
        pass
    elif settings.is_joint_dos:
        pass
    elif settings.is_bterta:
        if len(temperatures) > 5:
            text = (" %.1f " * 5 + "...") % tuple(temperatures[:5])
            text += " %.1f" % temperatures[-1]
        else:
            text = (" %.1f " * len(temperatures)) % tuple(temperatures)
        print("Temperature: " + text)
    elif temperature_points is not None:
        print(
            ("Temperatures:" + " %.1f " * len(temperature_points))
            % tuple(temperature_points)
        )
        if settings.scattering_event_class is not None:
            print("Scattering event class: %s" % settings.scattering_event_class)

    print("Cutoff frequency: %s" % cutoff_frequency)
    if cutoff_frequency == 0 and not settings.exclude_gamma_acoustic:
        message = (
            "WARNING: With a cutoff frequency of 0, the acoustic modes at Gamma, "
            "whose frequencies are small nonzero values from rounding, are included "
            "in the calculation, and the results can be meaningless. Use "
            "--exclude-gamma-acoustic (EXCLUDE_GAMMA_ACOUSTIC = .TRUE.) or a "
            "positive cutoff frequency."
        )
        print(textwrap.fill(message, width=76, break_on_hyphens=False))

    if settings.use_ave_pp and (settings.is_bterta or settings.is_lbte):
        print("Use averaged ph-ph interaction")

    const_ave_pp = settings.constant_averaged_pp_interaction
    if const_ave_pp is not None and (settings.is_bterta or settings.is_lbte):
        print("Constant ph-ph interaction: %6.3e" % const_ave_pp)

    if settings.frequency_conversion_factor is not None:
        print(
            "Frequency conversion factor to THz: %9.5f"
            % settings.frequency_conversion_factor
        )
    if frequency_scale_factor is not None:
        print("Frequency scale factor: %8.5f" % frequency_scale_factor)

    if (
        settings.is_joint_dos
        or settings.is_imag_self_energy
        or settings.is_real_self_energy
        or settings.is_spectral_function
    ):
        if frequency_step is not None:
            print("Frequency step for spectrum: %s" % frequency_step)
        if num_frequency_points is not None:
            print("Number of frequency sampling points: %d" % num_frequency_points)

    if settings.mesh_numbers is not None:
        try:
            mesh_length = float(settings.mesh_numbers)  # type: ignore[arg-type]
            print(f"Length for sampling mesh generation: {mesh_length:.2f}")
        except TypeError:
            mesh_numbers = tuple(np.ravel(settings.mesh_numbers))
            nums = (("%d " * len(mesh_numbers)).strip()) % mesh_numbers
            print(f"Mesh sampling: [ {nums} ]")

    sys.stdout.flush()


def show_grid_points(grid_points: NDArray[np.int64]) -> None:
    """Show grid point list."""
    text = "Grid point to be calculated: "
    if len(grid_points) > 8:
        for i, gp in enumerate(grid_points):
            if i % 10 == 0:
                text += "\n"
                text += " "
            text += "%d " % gp
    else:
        for gp in grid_points:
            text += "%d " % gp
    print(text)
