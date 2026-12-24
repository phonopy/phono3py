# SPDX-License-Identifier: BSD-3-Clause
"""Container of supercell, its primitive cell, and their symmetries."""

from __future__ import annotations

import dataclasses
from typing import Literal

import numpy as np
from numpy.typing import NDArray
from phonopy.structure.atoms import PhonopyAtoms
from phonopy.structure.cells import (
    Primitive,
    Supercell,
    get_primitive,
    get_supercell,
)
from phonopy.structure.symmetry import Symmetry


@dataclasses.dataclass(frozen=True)
class SupercellSystem:
    """Supercell, its primitive cell, and their symmetries.

    Force constants are computed for this system. Phono3py has two instances
    when the supercells of fc2 and fc3 are different.

    Attributes
    ----------
    supercell : Supercell
        Supercell.
    primitive : Primitive
        Primitive cell created from the supercell.
    symmetry : Symmetry
        Symmetry of the supercell.
    primitive_symmetry : Symmetry
        Symmetry of the primitive cell.

    """

    supercell: Supercell
    primitive: Primitive
    symmetry: Symmetry
    primitive_symmetry: Symmetry


def build_supercell_system(
    unitcell: PhonopyAtoms,
    supercell_matrix: NDArray[np.int64],
    primitive_matrix: NDArray[np.double],
    symprec: float = 1e-5,
    is_symmetry: bool = True,
    lang: Literal["C", "Rust"] = "Rust",
) -> SupercellSystem:
    """Create supercell and primitive cell, and search their symmetries.

    The primitive cell is created from the supercell with the matrix
    supercell_matrix^-1 * primitive_matrix.

    Parameters
    ----------
    unitcell : PhonopyAtoms
        Unit cell.
    supercell_matrix : ndarray
        Supercell matrix relative to the unit cell. shape=(3, 3), dtype='int64'
    primitive_matrix : ndarray
        Primitive matrix relative to the unit cell. shape=(3, 3), dtype='double'
    symprec : float, optional
        Tolerance used to create the cells and to search symmetry. Default is
        1e-5.
    is_symmetry : bool, optional
        Search symmetry if True, or use only lattice translations if False.
        Default is True.
    lang : str, optional
        Backend. Default is "Rust".

    """
    supercell = get_supercell(unitcell, supercell_matrix, symprec=symprec)
    primitive = get_primitive(
        supercell,
        np.dot(np.linalg.inv(supercell_matrix), primitive_matrix),
        symprec,
        store_dense_svecs=True,
        lang=lang,
    )
    return SupercellSystem(
        supercell=supercell,
        primitive=primitive,
        symmetry=Symmetry(
            supercell, symprec=symprec, is_symmetry=is_symmetry, lang=lang
        ),
        primitive_symmetry=Symmetry(
            primitive, symprec=symprec, is_symmetry=is_symmetry, lang=lang
        ),
    )
