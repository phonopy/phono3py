"""Tests of GridPhonons."""

from __future__ import annotations

import numpy as np
from phonopy.harmonic.dynamical_matrix import get_dynamical_matrix
from phonopy.phonon.grid import BZGrid
from phonopy.physical_units import get_physical_units

from phono3py import Phono3py
from phono3py.phonon.grid_phonons import GridPhonons

nacl_gamma_without_nac = [0, 0, 0, 4.59488262, 4.59488262, 4.59488262]
nacl_gamma_with_nac = [0, 0, 0, 4.59488262, 4.59488262, 7.41183870]


def _get_grid_phonons(
    ph3: Phono3py,
    mesh: list[int],
    exclude_gamma_acoustic: bool = False,
) -> GridPhonons:
    assert ph3.fc2 is not None
    dm = get_dynamical_matrix(
        ph3.fc2,
        ph3.phonon_supercell,
        ph3.phonon_primitive,
        nac_params=ph3.nac_params,
    )
    bz_grid = BZGrid(
        mesh,
        lattice=ph3.primitive.cell,
        symmetry_dataset=ph3.primitive_symmetry.dataset,
        store_dense_gp_map=True,
    )
    return GridPhonons(
        dm,
        bz_grid,
        frequency_factor_to_THz=get_physical_units().DefaultToTHz,
        exclude_gamma_acoustic=exclude_gamma_acoustic,
    )


def test_frequencies_are_solved_when_read(si_pbesol: Phono3py):
    """The phonons on all grid points are solved when frequencies are read."""
    gph = _get_grid_phonons(si_pbesol, [4, 4, 4])
    assert not gph.solved
    assert (gph.phonon_data.phonon_done == 0).all()
    freqs = gph.frequencies
    assert gph.solved
    assert (gph.phonon_data.phonon_done == 1).all()
    assert (np.abs(freqs).max(axis=1) > 1).all()


def test_select_gamma_phonons(nacl_pbe: Phono3py):
    """The phonons at Gamma with and without NAC are put in the arrays."""
    gph = _get_grid_phonons(nacl_pbe, [7, 7, 7])
    gp_Gamma = gph.bz_grid.gp_Gamma
    np.testing.assert_allclose(
        gph.frequencies[gp_Gamma], nacl_gamma_without_nac, rtol=0, atol=1e-6
    )
    for nac_q_direction, expected, ids in (
        ([1, 0, 0], nacl_gamma_with_nac, [0, 0, 0, 3, 3, 5]),
        (None, nacl_gamma_without_nac, [0, 0, 0, 3, 3, 3]),
        ([1, 0, 0], nacl_gamma_with_nac, [0, 0, 0, 3, 3, 5]),
    ):
        gph.select_gamma_phonons(nac_q_direction)
        np.testing.assert_allclose(
            gph.frequencies[gp_Gamma], expected, rtol=0, atol=1e-6
        )
        np.testing.assert_array_equal(gph.degenerate_ids[gp_Gamma], ids)


def test_select_gamma_phonons_new_direction(nacl_pbe: Phono3py):
    """The LO mode at Gamma is longitudinal along each selected q-direction.

    The LO frequency of NaCl does not depend on the q-direction, so the
    eigenvector shows whether the phonons at Gamma are solved again for a new
    q-direction.

    """
    gph = _get_grid_phonons(nacl_pbe, [7, 7, 7])
    gp_Gamma = gph.bz_grid.gp_Gamma
    reciprocal_lattice = np.linalg.inv(nacl_pbe.primitive.cell)
    for nac_q_direction in ([1, 0, 0], [0, 0, 1]):
        gph.select_gamma_phonons(nac_q_direction)
        q_cart = reciprocal_lattice @ nac_q_direction
        q_cart /= np.linalg.norm(q_cart)
        lo_mode_first_atom = gph.eigenvectors[gp_Gamma, :3, 5]
        np.testing.assert_allclose(
            abs(lo_mode_first_atom @ q_cart),
            np.linalg.norm(lo_mode_first_atom),
            rtol=1e-6,
        )


def test_select_gamma_phonons_exclude_gamma_acoustic(nacl_pbe: Phono3py):
    """The acoustic modes at Gamma are zero with and without NAC."""
    gph = _get_grid_phonons(nacl_pbe, [7, 7, 7], exclude_gamma_acoustic=True)
    gp_Gamma = gph.bz_grid.gp_Gamma
    for nac_q_direction in ([1, 0, 0], None, [1, 0, 0]):
        gph.select_gamma_phonons(nac_q_direction)
        assert (gph.frequencies[gp_Gamma, :3] == 0).all()


def test_frequencies_at_gamma_without_nac(nacl_pbe: Phono3py):
    """Only Gamma is solved, and the other grid points are solved later."""
    gph = _get_grid_phonons(nacl_pbe, [7, 7, 7])
    gp_Gamma = gph.bz_grid.gp_Gamma
    freqs = gph.frequencies_at_gamma_without_nac
    np.testing.assert_allclose(freqs, nacl_gamma_without_nac, rtol=0, atol=1e-6)
    assert not gph.solved
    assert np.flatnonzero(gph.phonon_data.phonon_done).tolist() == [gp_Gamma]

    gph.select_gamma_phonons([1, 0, 0])
    assert gph.solved
    assert (gph.phonon_data.phonon_done == 1).all()
    np.testing.assert_allclose(
        gph.frequencies[gp_Gamma], nacl_gamma_with_nac, rtol=0, atol=1e-6
    )
    np.testing.assert_allclose(
        gph.frequencies_at_gamma_without_nac, nacl_gamma_without_nac, rtol=0, atol=1e-6
    )


def test_set_phonons(nacl_pbe: Phono3py):
    """The given phonons are used, and those at Gamma are taken as without NAC."""
    gph_ref = _get_grid_phonons(nacl_pbe, [7, 7, 7])
    gph = _get_grid_phonons(nacl_pbe, [7, 7, 7], exclude_gamma_acoustic=True)
    gp_Gamma = gph.bz_grid.gp_Gamma
    given_freqs = gph_ref.frequencies * 2
    gph.set_phonons(given_freqs, gph_ref.eigenvectors)
    assert gph.solved
    expected = given_freqs.copy()
    expected[gp_Gamma, :3] = 0
    np.testing.assert_array_equal(gph.frequencies, expected)
    np.testing.assert_array_equal(gph.eigenvectors, gph_ref.eigenvectors)
    np.testing.assert_array_equal(gph.degenerate_ids, gph_ref.degenerate_ids)

    gph.select_gamma_phonons([1, 0, 0])
    gph.select_gamma_phonons(None)
    np.testing.assert_array_equal(gph.frequencies, expected)
