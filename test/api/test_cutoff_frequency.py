"""Tests of the default cutoff frequency."""

from __future__ import annotations

import numpy as np
import pytest

from phono3py import Phono3py, Phono3pyJointDos


@pytest.mark.parametrize(
    "cutoff_frequency,exclude_gamma_acoustic,expected",
    [
        (None, False, 1e-4),  # CHANGE-AT-V5: 1e-2
        (None, True, 0.0),
        (0.1, False, 0.1),
        (0.1, True, 0.1),
        (0.0, False, 0.0),
    ],
)
def test_default_cutoff_frequency(
    si_pbesol: Phono3py,
    capsys: pytest.CaptureFixture[str],
    cutoff_frequency: float | None,
    exclude_gamma_acoustic: bool,
    expected: float,
):
    """The default is zero when the acoustic modes at Gamma are excluded.

    Excluded modes must not be reported as having unexpected frequencies.

    """
    ph3 = Phono3py(
        si_pbesol.unitcell,
        supercell_matrix=si_pbesol.supercell_matrix,
        primitive_matrix=si_pbesol.primitive_matrix,
        cutoff_frequency=cutoff_frequency,
    )
    ph3.fc2 = si_pbesol.fc2
    ph3.fc3 = si_pbesol.fc3
    ph3.mesh_numbers = [3, 3, 3]
    ph3.init_phph_interaction(exclude_gamma_acoustic=exclude_gamma_acoustic)
    assert ph3.phph_interaction is not None
    assert ph3.phph_interaction.cutoff_frequency == expected
    if exclude_gamma_acoustic:
        assert "Acoustic modes at Gamma" not in capsys.readouterr().out

    assert si_pbesol.fc2 is not None
    jdos = Phono3pyJointDos(
        si_pbesol.phonon_supercell,
        si_pbesol.phonon_primitive,
        si_pbesol.fc2,
        mesh=[3, 3, 3],
        cutoff_frequency=cutoff_frequency,
        exclude_gamma_acoustic=exclude_gamma_acoustic,
    )
    assert jdos._cutoff_frequency == expected


def test_warn_gamma_acoustic_above_cutoff(
    si_pbesol: Phono3py, capsys: pytest.CaptureFixture[str]
):
    """Acoustic modes at Gamma not below the cutoff frequency are reported.

    A negative cutoff frequency puts all three acoustic modes at Gamma above the
    cutoff frequency. The reported frequencies must be kept, not set to zero.

    """
    ph3 = Phono3py(
        si_pbesol.unitcell,
        supercell_matrix=si_pbesol.supercell_matrix,
        primitive_matrix=si_pbesol.primitive_matrix,
        cutoff_frequency=-1.0,
    )
    ph3.fc2 = si_pbesol.fc2
    ph3.fc3 = si_pbesol.fc3
    ph3.mesh_numbers = [3, 3, 3]
    ph3.init_phph_interaction()
    out = capsys.readouterr().out
    assert "Acoustic modes at Gamma" in out
    for i in range(3):
        assert f"band {i + 1}:" in out
    assert ph3.phph_interaction is not None
    assert ph3.phonons is not None
    freqs = ph3.phonons.frequencies
    gp_Gamma = ph3.phph_interaction.bz_grid.gp_Gamma
    assert np.count_nonzero(freqs[gp_Gamma, :3]) == 3
