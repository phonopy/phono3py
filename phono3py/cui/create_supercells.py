# SPDX-License-Identifier: BSD-3-Clause
"""Command line user interface to create supercells."""

from __future__ import annotations

import dataclasses
import os
import re
import warnings
from collections.abc import Sequence

from numpy.typing import NDArray
from phonopy.cui.collect_cell_info import CellInfoResult
from phonopy.cui.collect_cell_info import get_cell_info as phonopy_get_cell_info
from phonopy.interface.calculator import write_supercells_with_displacements
from phonopy.physical_units import get_calculator_physical_units
from phonopy.structure.cells import print_cell

from phono3py import Phono3py
from phono3py.cui.settings import Phono3pySettings
from phono3py.cui.show_log import print_supercell_matrix
from phono3py.interface.calculator import (
    CALCULATOR_UNITS_MESSAGE,
    get_additional_info_to_write_fc2_supercells,
    get_additional_info_to_write_supercells,
    get_default_displacement_distance,
    multiply_cell_length,
)
from phono3py.interface.fc_calculator import determine_cutoff_pair_distance
from phono3py.interface.phono3py_yaml import Phono3pyYaml


@dataclasses.dataclass
class Phono3pyCellInfoResult(CellInfoResult):
    """Phono3py cell info result.

    This is a subclass of CellInfoResult to add phonon supercell matrix.

    """

    phono3py_yaml: Phono3pyYaml | None = None
    phonon_supercell_matrix: Sequence[Sequence[int]] | NDArray | None = None


def get_cell_info(
    settings: Phono3pySettings,
    cell_filename: str | os.PathLike | None,
    log_level: int,
    load_phonopy_yaml: bool = True,
) -> Phono3pyCellInfoResult:
    """Return calculator interface and crystal structure information."""
    _raw = phonopy_get_cell_info(
        settings,
        cell_filename,
        log_level=log_level,
        load_phonopy_yaml=load_phonopy_yaml,
        phonopy_yaml_cls=Phono3pyYaml,
    )

    cell_info = Phono3pyCellInfoResult(
        unitcell=_raw.unitcell,
        optional_structure_info=_raw.optional_structure_info,
        supercell_matrix=_raw.supercell_matrix,
        primitive_matrix=_raw.primitive_matrix,
        interface_mode=_raw.interface_mode,
        phono3py_yaml=_raw.phonopy_yaml,  # type: ignore[arg-type]
        phonon_supercell_matrix=settings.phonon_supercell_matrix,
    )

    ph3py_yaml = cell_info.phono3py_yaml
    if cell_info.phonon_supercell_matrix is None and ph3py_yaml:
        cell_info.phonon_supercell_matrix = ph3py_yaml.phonon_supercell_matrix

    return cell_info


def create_phono3py_supercells(
    cell_info: Phono3pyCellInfoResult,
    settings: Phono3pySettings,
    symprec: float,
    interface_mode: str | None = None,
    log_level: int = 1,
) -> Phono3py:
    """Create displacements and supercells.

    The unit cell in cell_info, the displacement distance and the cutoff distance
    in settings, and the supercell files are in the length unit of the calculator
    interface. The values in the returned Phono3py are in Angstrom.

    """
    optional_structure_info = cell_info.optional_structure_info
    distance_to_A = get_calculator_physical_units(interface_mode).distance_to_A

    if settings.displacement_distance is None:
        distance = get_default_displacement_distance(interface_mode)
    else:
        distance = settings.displacement_distance
    # REMOVE-AT-V5: call Phono3py without catch_warnings.
    with warnings.catch_warnings():
        warnings.filterwarnings(
            "ignore",
            message=re.escape(CALCULATOR_UNITS_MESSAGE),
            category=UserWarning,
        )
        ph3 = Phono3py(
            multiply_cell_length(cell_info.unitcell, distance_to_A),
            cell_info.supercell_matrix,
            primitive_matrix=cell_info.primitive_matrix,
            phonon_supercell_matrix=cell_info.phonon_supercell_matrix,
            is_symmetry=settings.is_symmetry,
            symprec=symprec,
            calculator=interface_mode,
        )

    if log_level:
        print("")
        print(
            'Unit cell was read from "%s".' % optional_structure_info.unitcell_filename
        )
        print("-" * 32 + " unit cell " + "-" * 33)  # 32 + 11 + 33 = 76
        print_cell(cell_info.unitcell)
        print("-" * 76)
        print_supercell_matrix(ph3.supercell_matrix, ph3.phonon_supercell_matrix)
        if ph3.primitive_matrix is not None:
            print("Primitive matrix:")
            for v in ph3.primitive_matrix:
                print("  %s" % v)
        print("Displacement distance: %s" % distance)

    cutoff_pair_distance = determine_cutoff_pair_distance(
        fc_calculator=settings.fc_calculator,
        fc_calculator_options=settings.fc_calculator_options,
        cutoff_pair_distance=settings.cutoff_pair_distance,
        symfc_memory_size=settings.symfc_memory_size,
        random_displacements=settings.random_displacements,
        supercell=ph3.supercell,
        primitive=ph3.primitive,
        symmetry=ph3.symmetry,
        distance_to_A=distance_to_A,
        log_level=log_level,
    )
    ph3.generate_displacements(
        distance=distance * distance_to_A,
        cutoff_pair_distance=cutoff_pair_distance,
        is_plusminus=settings.is_plusminus_displacement,
        is_diagonal=settings.is_diagonal_displacement,
        number_of_snapshots=settings.random_displacements,
        random_seed=settings.random_seed,
        number_estimation_factor=settings.rd_number_estimation_factor,
    )

    if (
        settings.random_displacements_fc2
        or settings.phonon_supercell_matrix is not None
    ):
        ph3.generate_fc2_displacements(
            distance=distance * distance_to_A,
            is_plusminus=settings.is_plusminus_displacement_fc2,
            number_of_snapshots=settings.random_displacements_fc2,
            random_seed=settings.random_seed,
        )

    ids = []
    disp_cells = []
    for i, cell in enumerate(ph3.supercells_with_displacements):
        if cell is not None:
            ids.append(i + 1)
            disp_cells.append(multiply_cell_length(cell, 1 / distance_to_A))

    additional_info = get_additional_info_to_write_supercells(
        interface_mode, ph3.supercell_matrix
    )

    additional_info["supercell_matrix"] = ph3.supercell_matrix

    write_supercells_with_displacements(
        interface_mode,
        multiply_cell_length(ph3.supercell, 1 / distance_to_A),
        disp_cells,
        optional_structure_info,
        displacement_ids=ids,
        zfill_width=5,
        additional_info=additional_info,
    )

    if log_level:
        num_disps = len(ph3.supercells_with_displacements)
        num_disp_files = len(disp_cells)
        print(f"Number of displacements: {num_disps}")
        if cutoff_pair_distance is not None:
            print(
                "Cutoff distance for displacements: "
                f"{cutoff_pair_distance / distance_to_A}"
            )
            print(f"Number of displacement supercell files created: {num_disp_files}")

    if (
        ph3.phonon_supercell_matrix is not None
        and ph3.phonon_supercells_with_displacements is not None
    ):
        num_disps = len(ph3.phonon_supercells_with_displacements)
        additional_info = get_additional_info_to_write_fc2_supercells(
            interface_mode, ph3.phonon_supercell_matrix
        )
        write_supercells_with_displacements(
            interface_mode,
            multiply_cell_length(ph3.phonon_supercell, 1 / distance_to_A),
            [
                multiply_cell_length(cell, 1 / distance_to_A)
                for cell in ph3.phonon_supercells_with_displacements
            ],
            optional_structure_info,
            zfill_width=5,
            additional_info=additional_info,
        )

        if log_level:
            print("Number of displacements for special fc2: %d" % num_disps)

    return ph3
