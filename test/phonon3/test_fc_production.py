"""Tests of functions to compute and symmetrize fc2 and fc3."""

from __future__ import annotations

import dataclasses

import numpy as np
import pytest

from phono3py import Phono3py
from phono3py.phonon3.fc_production import (
    produce_fc2,
    produce_fc3,
    symmetrize_fc2,
    symmetrize_fc3,
)
from phono3py.phonon3.force_constants import ForceConstants
from phono3py.phonon3.supercell_system import (
    SupercellSystem,
    build_supercell_system,
)


def _get_system(ph3: Phono3py) -> SupercellSystem:
    return SupercellSystem(
        ph3.supercell, ph3.primitive, ph3.symmetry, ph3.primitive_symmetry
    )


@pytest.mark.parametrize("is_compact_fc", [True, False])
def test_produce_with_symfc_cutoff(si_pbesol_111: Phono3py, is_compact_fc: bool):
    """The cutoff and nonzero indices are set together with fc3."""
    pytest.importorskip("symfc")
    fcs = produce_fc3(
        si_pbesol_111.dataset,
        _get_system(si_pbesol_111),
        is_compact_fc=is_compact_fc,
        fc_calculator="symfc",
        fc_calculator_options="cutoff=3",
    )
    assert fcs.fc2 is not None
    assert fcs.fc3 is not None
    assert fcs.fc3_nonzero_indices is not None
    assert (fcs.fc3.shape[0] != fcs.fc3.shape[1]) == is_compact_fc
    assert fcs.fc3_nonzero_indices.shape == fcs.fc3.shape[:3]
    assert np.abs(fcs.fc3[fcs.fc3_nonzero_indices == 0]).max() < 1e-10
    assert np.abs(fcs.fc3[fcs.fc3_nonzero_indices == 1]).max() > 1
    assert fcs.fc3_cutoff == pytest.approx(3)
    assert fcs.fc2_cutoff is None


def test_produce_fc3_traditional(si_pbesol_111: Phono3py):
    """Neither cutoffs nor nonzero indices are set."""
    fcs = produce_fc3(si_pbesol_111.dataset, _get_system(si_pbesol_111))
    assert fcs.fc2 is not None
    assert fcs.fc3 is not None
    assert fcs.fc2_cutoff is None
    assert fcs.fc3_cutoff is None
    assert fcs.fc3_nonzero_indices is None


def test_produce_fc2(si_pbesol_111_222_symfc: Phono3py):
    """Only fc2 is set. The supercell of fc2 is different from that of fc3."""
    ph3 = si_pbesol_111_222_symfc
    fcs = produce_fc2(
        ph3.phonon_dataset,
        build_supercell_system(
            ph3.unitcell, ph3.phonon_supercell_matrix, ph3.primitive_matrix
        ),
        fc_calculator="symfc",
        fc_calculator_options="cutoff=5",
    )
    assert fcs.fc2 is not None
    assert fcs.fc2.shape[:2] == (len(ph3.phonon_primitive), len(ph3.phonon_supercell))
    assert fcs.fc2_cutoff == pytest.approx(5)
    assert fcs.fc3 is None


@pytest.mark.parametrize("use_symfc_projector", [True, False])
@pytest.mark.parametrize(
    "symmetrize,name", [(symmetrize_fc2, "fc2"), (symmetrize_fc3, "fc3")]
)
def test_symmetrize(
    si_pbesol_111: Phono3py, symmetrize, name: str, use_symfc_projector: bool
):
    """Drift is removed from the given force constants, and the others are kept.

    Only the traditional approach overwrites the given array.

    """
    if use_symfc_projector:
        pytest.importorskip("symfc")
    fcs = produce_fc3(
        si_pbesol_111.dataset, _get_system(si_pbesol_111), is_compact_fc=False
    )
    assert fcs.fc2 is not None
    assert fcs.fc3 is not None
    fcs = ForceConstants(
        fc2=fcs.fc2 + 0.01,
        fc2_cutoff=5.0,
        fc3=fcs.fc3 + 0.01,
        fc3_nonzero_indices=np.ones(fcs.fc3.shape[:3], dtype="byte"),
        fc3_cutoff=3.0,
    )
    original = getattr(fcs, name).copy()
    new_fcs = symmetrize(
        fcs, _get_system(si_pbesol_111), use_symfc_projector=use_symfc_projector
    )

    assert np.abs(original.sum(axis=1)).max() > 0.05
    assert np.abs(getattr(new_fcs, name).sum(axis=1)).max() < 1e-3
    for field in dataclasses.fields(ForceConstants):
        if field.name != name:
            assert getattr(new_fcs, field.name) is getattr(fcs, field.name)
    # CHANGE-AT-V5: The given array is not overwritten.
    is_overwritten = not np.array_equal(getattr(fcs, name), original)
    assert is_overwritten == (not use_symfc_projector)


def test_symmetrize_without_force_constants(si_pbesol_111: Phono3py):
    """Force constants to be symmetrized have to be set."""
    with pytest.raises(RuntimeError, match="fc2 is not set"):
        symmetrize_fc2(ForceConstants(), _get_system(si_pbesol_111))
    with pytest.raises(RuntimeError, match="fc3 is not set"):
        symmetrize_fc3(ForceConstants(), _get_system(si_pbesol_111))
