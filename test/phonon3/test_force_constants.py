"""Tests of ForceConstants."""

from __future__ import annotations

import dataclasses

import numpy as np
import pytest

from phono3py.phonon3.force_constants import ForceConstants


def _get_force_constants() -> ForceConstants:
    """Return ForceConstants in which all attributes are set."""
    return ForceConstants(
        fc2=np.ones((1, 2, 3, 3)),
        fc2_cutoff=5.0,
        fc3=np.ones((1, 2, 2, 3, 3, 3)),
        fc3_nonzero_indices=np.ones((1, 2, 2), dtype="byte"),
        fc3_cutoff=3.0,
    )


def test_with_fc2():
    """The cutoff is replaced with fc2, and those of fc3 are kept."""
    fc = _get_force_constants()
    fc2 = np.zeros((1, 2, 3, 3))
    new_fc = fc.with_fc2(fc2)
    assert new_fc.fc2 is fc2
    assert new_fc.fc2_cutoff is None
    assert new_fc.fc3 is fc.fc3
    assert new_fc.fc3_nonzero_indices is fc.fc3_nonzero_indices
    assert new_fc.fc3_cutoff == 3.0
    assert fc.with_fc2(fc2, cutoff=4.0).fc2_cutoff == 4.0


def test_with_fc3():
    """The nonzero indices and cutoff are replaced with fc3, and fc2 is kept."""
    fc = _get_force_constants()
    fc3 = np.zeros((1, 2, 2, 3, 3, 3))
    new_fc = fc.with_fc3(fc3)
    assert new_fc.fc3 is fc3
    assert new_fc.fc3_nonzero_indices is None
    assert new_fc.fc3_cutoff is None
    assert new_fc.fc2 is fc.fc2
    assert new_fc.fc2_cutoff == 5.0

    nonzero_indices = np.zeros((1, 2, 2), dtype="byte")
    new_fc = fc.with_fc3(fc3, nonzero_indices=nonzero_indices, cutoff=4.0)
    assert new_fc.fc3_nonzero_indices is nonzero_indices
    assert new_fc.fc3_cutoff == 4.0


def test_attributes_cannot_be_set():
    """The original instance is not changed, and setting an attribute fails."""
    fc = _get_force_constants()
    fc2 = fc.fc2
    fc.with_fc2(None)
    assert fc.fc2 is fc2
    with pytest.raises(dataclasses.FrozenInstanceError):
        fc.fc2 = None  # type: ignore[misc]
