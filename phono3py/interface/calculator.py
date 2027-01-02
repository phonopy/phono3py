# SPDX-License-Identifier: BSD-3-Clause
"""Utilities of calculator interfaces."""

from __future__ import annotations

import copy
import warnings
from typing import Any

import numpy as np
from numpy.typing import NDArray
from phonopy.physical_units import (
    CalculatorPhysicalUnits,
    get_calculator_physical_units,
)
from phonopy.structure.atoms import PhonopyAtoms

calculator_info: dict[str, dict[str, dict[str, str]]] = {
    "abinit": {"option": {"name": "--abinit", "help": "Invoke Abinit mode"}},
    # 'aims': {'option': {'name': "--aims",
    #                     'help': "Invoke FHI-aims mode"}},
    # 'cp2k': {'option': {'name': "--cp2k",
    #                     'help': "Invoke CP2K mode"}},
    "crystal": {"option": {"name": "--crystal", "help": "Invoke CRYSTAL mode"}},
    # 'dftbp': {'option': {'name': "--dftb+",
    #                      'help': "Invoke dftb+ mode"}},
    # 'elk': {'option': {'name': "--elk",
    #                    'help': "Invoke elk mode"}},
    "lammps": {"option": {"name": "--lammps", "help": "Invoke Lammps mode"}},
    "qe": {"option": {"name": "--qe", "help": "Invoke Quantum espresso (QE) mode"}},
    # 'siesta': {'option': {'name': "--siesta",
    #                       'help': "Invoke Siesta mode"}},
    "turbomole": {"option": {"name": "--turbomole", "help": "Invoke TURBOMOLE mode"}},
    "vasp": {"option": {"name": "--vasp", "help": "Invoke Vasp mode"}},
    "wien2k": {"option": {"name": "--wien2k", "help": "Invoke Wien2k mode"}},
}


# REMOVE-AT-V5
CALCULATOR_UNITS_MESSAGE = (
    "Phono3py takes values in angstrom and eV for every calculator."
)


def has_default_units(units: CalculatorPhysicalUnits) -> bool:
    """Return whether length, force and energy are in A, eV/A and eV."""
    return (units.distance_to_A, units.force_to_eVperA, units.energy_to_eV) == (1, 1, 1)


# REMOVE-AT-V5
def warn_if_calculator_units_differ(
    calculator: str | None, stacklevel: int = 3
) -> None:
    """Warn that values have to be in A and eV, not in the calculator units.

    Before, a cell in the units of the calculator was accepted by Phono3py to
    write displacements by Phono3py.save.

    """
    try:
        units = get_calculator_physical_units(calculator)
    except ValueError:  # Unknown name, which is an error only in reading and writing.
        return
    if not has_default_units(units):
        warnings.warn(
            f'{CALCULATOR_UNITS_MESSAGE} calculator="{calculator}" only sets the '
            "units of the files written by Phono3py.save(). Use phono3py.load() to "
            "read a cell in the units of the calculator. This warning will be "
            "removed in v5.0.",
            UserWarning,
            stacklevel=stacklevel,
        )


def multiply_cell_length(cell: PhonopyAtoms, factor: float) -> PhonopyAtoms:
    """Return a copy of cell with the basis vectors multiplied by factor.

    The class of the cell and its atom maps, e.g. of Supercell, are kept.

    """
    new_cell = copy.copy(cell)
    new_cell.cell = new_cell.cell * factor
    return new_cell


def get_default_displacement_distance(interface_mode: str | None) -> float:
    """Return default displacement distances for calculators."""
    if interface_mode in ("qe", "abinit", "turbomole"):
        displacement_distance = 0.06
    elif interface_mode == "crystal":
        displacement_distance = 0.03
    else:
        displacement_distance = 0.03
    return displacement_distance


def get_additional_info_to_write_supercells(
    interface_mode: str | None,
    supercell_matrix: NDArray[np.int64],
) -> dict[str, Any]:
    """Return additional information to write fc3-supercells for calculators.

    The fc3 supercell filename is left to each calculator default (as phonopy
    does), so "pre_filename" is not set here. Only crystal needs extra template
    information. See get_additional_info_to_write_fc2_supercells for why the fc2
    supercells override the filename instead.

    """
    additional_info: dict[str, Any] = {}
    if interface_mode == "crystal":
        additional_info["template_file"] = "TEMPLATE3"
        additional_info["supercell_matrix"] = supercell_matrix
    return additional_info


def get_additional_info_to_write_fc2_supercells(
    interface_mode: str | None,
    phonon_supercell_matrix: NDArray[np.int64],
    suffix: str = "fc2",
) -> dict[str, Any]:
    """Return additional information to write fc2-supercells for calculators.

    The fc2 supercells share the directory with the fc3 supercells, so
    "pre_filename" is overwritten here with a suffix to avoid filename
    collisions. The base name follows the calculator default convention:
    "POSCAR" for VASP and "supercell" for the others.

    """
    additional_info: dict[str, Any] = {}
    if interface_mode is None or interface_mode == "vasp":
        additional_info["pre_filename"] = "POSCAR_%s" % suffix.upper()
    else:
        additional_info["pre_filename"] = "supercell_%s" % suffix
    if interface_mode == "crystal":
        additional_info["template_file"] = "TEMPLATE"
        additional_info["supercell_matrix"] = phonon_supercell_matrix
    return additional_info
