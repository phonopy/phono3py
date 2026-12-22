"""Tests of SupercellSystem."""

from __future__ import annotations

import numpy as np
import pytest

from phono3py import Phono3py
from phono3py.phonon3.supercell_system import build_supercell_system


@pytest.mark.parametrize("is_symmetry", [True, False])
def test_build_supercell_system(si_pbesol_111: Phono3py, is_symmetry: bool):
    """Primitive cell and symmetries are those of the supercell."""
    unitcell = si_pbesol_111.unitcell
    assert si_pbesol_111.primitive_matrix is not None
    system = build_supercell_system(
        unitcell,
        np.diag([2, 1, 1]),
        si_pbesol_111.primitive_matrix,
        is_symmetry=is_symmetry,
    )
    assert len(system.supercell) == 2 * len(unitcell)
    assert len(system.primitive) == len(si_pbesol_111.primitive)
    np.testing.assert_allclose(system.primitive.cell, si_pbesol_111.primitive.cell)
    assert len(system.primitive.s2p_map) == len(system.supercell)
    assert len(system.symmetry.get_map_atoms()) == len(system.supercell)
    # The cubic symmetry is broken by the shape of the supercell.
    n_ops = len(system.symmetry.pointgroup_operations)
    assert n_ops == (16 if is_symmetry else 1)
    n_ops = len(system.primitive_symmetry.pointgroup_operations)
    assert n_ops == (48 if is_symmetry else 1)


def test_supercell_systems_of_phono3py(si_pbesol_111: Phono3py):
    """The same cells are used for fc2 and fc3 unless specified differently."""

    def get_phono3py(phonon_supercell_matrix) -> Phono3py:
        return Phono3py(
            si_pbesol_111.unitcell,
            supercell_matrix=[1, 1, 1],
            primitive_matrix=si_pbesol_111.primitive_matrix,
            phonon_supercell_matrix=phonon_supercell_matrix,
            log_level=0,
        )

    ph3 = get_phono3py(None)
    assert ph3.phonon_supercell is ph3.supercell
    assert ph3.phonon_primitive is ph3.primitive
    assert ph3.phonon_supercell_symmetry is ph3.symmetry

    ph3 = get_phono3py([2, 1, 1])
    assert len(ph3.phonon_supercell) == 2 * len(ph3.supercell)
    assert len(ph3.phonon_primitive) == len(ph3.primitive)
    assert len(ph3.symmetry.pointgroup_operations) == 48
    assert len(ph3.phonon_supercell_symmetry.pointgroup_operations) == 16
