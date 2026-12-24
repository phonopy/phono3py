"""Tests of the deprecated lapack_zheev_uplo parameter."""

# REMOVE-AT-V5: delete this file.

from __future__ import annotations

import warnings
from collections.abc import Callable

import numpy as np
import pytest

from phono3py import Phono3py
from phono3py.api_isotope import Phono3pyIsotope
from phono3py.other.isotope import Isotope
from phono3py.phonon3.interaction import Interaction
from phono3py.phonon3.joint_dos import JointDos


def _init_phph_interaction(ph3: Phono3py, **kwargs) -> None:
    ph3.init_phph_interaction(**kwargs)


def _phono3py_isotope(ph3: Phono3py, **kwargs) -> None:
    Phono3pyIsotope([4, 4, 4], ph3.phonon_primitive, **kwargs)


def _interaction(ph3: Phono3py, **kwargs) -> None:
    assert ph3.grid is not None
    Interaction(ph3.primitive, ph3.grid, ph3.primitive_symmetry, **kwargs)


def _joint_dos(ph3: Phono3py, **kwargs) -> None:
    assert ph3.grid is not None
    assert ph3.fc2 is not None
    JointDos(ph3.phonon_primitive, ph3.phonon_supercell, ph3.grid, ph3.fc2, **kwargs)


def _isotope(ph3: Phono3py, **kwargs) -> None:
    Isotope([4, 4, 4], ph3.phonon_primitive, **kwargs)


@pytest.mark.parametrize(
    "create",
    [_init_phph_interaction, _phono3py_isotope, _interaction, _joint_dos, _isotope],
)
def test_lapack_zheev_uplo_parameter(si_pbesol: Phono3py, create: Callable):
    """The parameter emits one warning at the caller, and none by default."""
    si_pbesol.mesh_numbers = [4, 4, 4]
    for kwargs, num_warnings in (({"lapack_zheev_uplo": "U"}, 1), ({}, 0)):
        with warnings.catch_warnings(record=True) as record:
            warnings.simplefilter("always")
            create(si_pbesol, **kwargs)
        messages = [w for w in record if "lapack_zheev_uplo" in str(w.message)]
        assert len(messages) == num_warnings
        assert all(w.category is DeprecationWarning for w in messages)
        assert all(w.filename == __file__ for w in messages)


def test_lapack_zheev_uplo_has_no_effect(si_pbesol: Phono3py):
    """The phonons are the same, and the attribute of Interaction is 'L'."""
    si_pbesol.mesh_numbers = [4, 4, 4]
    si_pbesol.init_phph_interaction()
    assert si_pbesol.phonons is not None
    frequencies = si_pbesol.phonons.frequencies
    with pytest.warns(DeprecationWarning, match="lapack_zheev_uplo"):
        si_pbesol.init_phph_interaction(lapack_zheev_uplo="U")
    assert si_pbesol.phonons.frequencies is not frequencies
    np.testing.assert_allclose(
        si_pbesol.phonons.frequencies, frequencies, rtol=0, atol=1e-5
    )
    assert si_pbesol.phph_interaction is not None
    with pytest.warns(DeprecationWarning, match="lapack_zheev_uplo"):
        assert si_pbesol.phph_interaction.lapack_zheev_uplo == "L"
