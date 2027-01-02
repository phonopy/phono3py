"""Tests of GridPhonons."""

from __future__ import annotations

from typing import Literal

import numpy as np
import pytest
from numpy.typing import NDArray
from phonopy.harmonic.dynamical_matrix import get_dynamical_matrix
from phonopy.phonon.grid import BZGrid
from phonopy.physical_units import get_physical_units

from phono3py import Phono3py, Phono3pyIsotope, Phono3pyJointDos
from phono3py._lang import have_c_ext
from phono3py.phonon.grid_phonons import GridPhonons, Phonons
from phono3py.phonon.solver import run_phonon_solver_rust

nacl_gamma_without_nac = [0, 0, 0, 4.59488262, 4.59488262, 4.59488262]
nacl_gamma_with_nac = [0, 0, 0, 4.59488262, 4.59488262, 7.41183870]


def _get_grid_phonons(
    ph3: Phono3py,
    mesh: list[int],
    exclude_gamma_acoustic: bool = False,
    is_symmetry_adapted: bool = False,
    lang: Literal["C", "Rust"] = "Rust",
) -> GridPhonons:
    assert ph3.fc2 is not None
    bz_grid = BZGrid(
        mesh,
        lattice=ph3.primitive.cell,
        symmetry_dataset=ph3.primitive_symmetry.dataset,
        store_dense_gp_map=True,
    )
    return GridPhonons(
        ph3.fc2,
        ph3.phonon_supercell,
        ph3.phonon_primitive,
        bz_grid,
        nac_params=ph3.nac_params,
        exclude_gamma_acoustic=exclude_gamma_acoustic,
        primitive_symmetry=ph3.primitive_symmetry,
        is_symmetry_adapted=is_symmetry_adapted,
        lang=lang,
    )


def test_phonons_of_solver(nacl_pbe: Phono3py):
    """The phonons are those given by the solver function."""
    gph = _get_grid_phonons(nacl_pbe, [4, 4, 4])
    assert nacl_pbe.fc2 is not None
    dm = get_dynamical_matrix(
        nacl_pbe.fc2,
        nacl_pbe.phonon_supercell,
        nacl_pbe.phonon_primitive,
        nac_params=nacl_pbe.nac_params,
    )
    frequencies, eigenvectors = run_phonon_solver_rust(
        dm,
        gph.bz_grid.addresses,
        gph.bz_grid.QDinv,
        frequency_conversion_factor=get_physical_units().DefaultToTHz,
    )
    np.testing.assert_array_equal(gph.frequencies, frequencies)
    np.testing.assert_array_equal(gph.eigenvectors, eigenvectors)


def test_scale_factors(si_pbesol: Phono3py):
    """Frequencies are multiplied by both factors."""
    ref = _get_grid_phonons(si_pbesol, [4, 4, 4])
    assert si_pbesol.fc2 is not None
    gph = GridPhonons(
        si_pbesol.fc2,
        si_pbesol.phonon_supercell,
        si_pbesol.phonon_primitive,
        ref.bz_grid,
        frequency_factor_to_THz=ref.frequency_factor_to_THz * 3,
        frequency_scale_factor=2,
    )
    np.testing.assert_allclose(
        gph.frequencies[1], ref.frequencies[1] * 6, rtol=1e-10, atol=0
    )


def test_frequencies_are_solved_when_read(si_pbesol: Phono3py):
    """The phonons on all grid points are solved when frequencies are read."""
    gph = _get_grid_phonons(si_pbesol, [4, 4, 4])
    assert not gph.solved
    freqs = gph.frequencies
    assert gph.solved
    assert (np.abs(freqs).max(axis=1) > 1).all()


def test_copy_with_nac(nacl_pbe: Phono3py):
    """Only the phonons at Gamma are with NAC, and GridPhonons is not changed."""
    gph = _get_grid_phonons(nacl_pbe, [7, 7, 7])
    gp_Gamma = gph.bz_grid.gp_Gamma
    freqs_ref = gph.frequencies.copy()
    eigvecs_ref = gph.eigenvectors.copy()
    ids_ref = gph.degenerate_ids.copy()
    np.testing.assert_allclose(
        freqs_ref[gp_Gamma], nacl_gamma_without_nac, rtol=0, atol=1e-6
    )

    phonons_with_nac = gph.copy_with_nac([1, 0, 0])
    gamma_phonons = gph.solve_gamma([1, 0, 0])
    freqs_ref_nac = freqs_ref.copy()
    freqs_ref_nac[gp_Gamma] = nacl_gamma_with_nac
    ids_ref_nac = ids_ref.copy()
    ids_ref_nac[gp_Gamma] = [0, 0, 0, 3, 3, 5]
    eigvecs_ref_nac = eigvecs_ref.copy()
    eigvecs_ref_nac[gp_Gamma] = gamma_phonons.eigenvectors
    np.testing.assert_allclose(
        phonons_with_nac.frequencies, freqs_ref_nac, rtol=0, atol=1e-6
    )
    np.testing.assert_array_equal(phonons_with_nac.degenerate_ids, ids_ref_nac)
    np.testing.assert_allclose(
        phonons_with_nac.eigenvectors, eigvecs_ref_nac, atol=1e-10
    )
    assert abs(eigvecs_ref_nac - eigvecs_ref).max() > 0.1

    np.testing.assert_array_equal(gph.frequencies, freqs_ref)
    np.testing.assert_array_equal(gph.eigenvectors, eigvecs_ref)
    np.testing.assert_array_equal(gph.degenerate_ids, ids_ref)


def test_solve_gamma_directions(nacl_pbe: Phono3py):
    """The LO mode at Gamma is longitudinal along each q-direction."""
    gph = _get_grid_phonons(nacl_pbe, [7, 7, 7])
    reciprocal_lattice = np.linalg.inv(nacl_pbe.primitive.cell)
    for nac_q_direction in ([1, 0, 0], [0, 0, 1]):
        gamma_phonons = gph.solve_gamma(nac_q_direction)
        q_cart = reciprocal_lattice @ nac_q_direction
        q_cart /= np.linalg.norm(q_cart)
        lo_mode_first_atom = gamma_phonons.eigenvectors[:3, 5]
        np.testing.assert_allclose(
            abs(lo_mode_first_atom @ q_cart),
            np.linalg.norm(lo_mode_first_atom),
            rtol=1e-6,
        )


@pytest.mark.parametrize(
    "lang",
    [
        pytest.param(  # REMOVE-AT-V5
            "C",
            marks=pytest.mark.skipif(
                not have_c_ext(), reason="C extension is not available"
            ),
        ),
        "Rust",
    ],
)
def test_solve_gamma_lang(nacl_pbe: Phono3py, lang: Literal["C", "Rust"]):
    """The single grid point is solved by each of the solvers."""
    gph = _get_grid_phonons(nacl_pbe, [7, 7, 7], lang=lang)
    for nac_q_direction, freqs_ref, ids_ref in (
        (None, nacl_gamma_without_nac, [0, 0, 0, 3, 3, 3]),
        ([1, 0, 0], nacl_gamma_with_nac, [0, 0, 0, 3, 3, 5]),
    ):
        gamma_phonons = gph.solve_gamma(nac_q_direction)
        np.testing.assert_allclose(
            gamma_phonons.frequencies, freqs_ref, rtol=0, atol=1e-6
        )
        np.testing.assert_array_equal(gamma_phonons.degenerate_ids, ids_ref)
        np.testing.assert_allclose(
            gamma_phonons.eigenvectors.conj().T @ gamma_phonons.eigenvectors,
            np.eye(6),
            atol=1e-10,
        )


def test_solve_gamma_exclude_gamma_acoustic(nacl_pbe: Phono3py):
    """The acoustic modes at Gamma are zero with and without NAC."""
    gph = _get_grid_phonons(nacl_pbe, [7, 7, 7], exclude_gamma_acoustic=True)
    for nac_q_direction in (None, [1, 0, 0]):
        frequencies = gph.solve_gamma(nac_q_direction).frequencies
        assert (frequencies[:3] == 0).all()
        assert (frequencies[3:] > 1).all()


def test_solve_gamma_without_solving_all(nacl_pbe: Phono3py):
    """Only Gamma is solved, and it agrees with that solved on all grid points."""
    gph = _get_grid_phonons(nacl_pbe, [7, 7, 7])
    gamma_phonons = gph.solve_gamma()
    assert not gph.solved
    np.testing.assert_allclose(
        gamma_phonons.frequencies, nacl_gamma_without_nac, rtol=0, atol=1e-6
    )
    np.testing.assert_allclose(
        gamma_phonons.frequencies,
        gph.frequencies[gph.bz_grid.gp_Gamma],
        rtol=0,
        atol=1e-6,
    )


def test_set_phonons(nacl_pbe: Phono3py):
    """The given phonons are used except at Gamma, which is solved without NAC."""
    gph_ref = _get_grid_phonons(nacl_pbe, [7, 7, 7])
    gph = _get_grid_phonons(nacl_pbe, [7, 7, 7], exclude_gamma_acoustic=True)
    gp_Gamma = gph.bz_grid.gp_Gamma
    given_freqs = gph_ref.frequencies * 2
    gph.set_phonons(given_freqs, gph_ref.eigenvectors)
    assert gph.solved
    expected = given_freqs.copy()
    expected[gp_Gamma] = gph_ref.frequencies[gp_Gamma]
    expected[gp_Gamma, :3] = 0
    np.testing.assert_allclose(gph.frequencies, expected, rtol=0, atol=1e-6)
    np.testing.assert_allclose(
        gph.eigenvectors, gph_ref.eigenvectors, rtol=0, atol=1e-6
    )
    np.testing.assert_array_equal(gph.degenerate_ids, gph_ref.degenerate_ids)


def test_set_phonons_wrong_shape(si_pbesol: Phono3py):
    """Phonons on another number of grid points are rejected."""
    gph = _get_grid_phonons(si_pbesol, [4, 4, 4])
    with pytest.raises(ValueError, match="Shapes of frequencies"):
        gph.set_phonons(gph.frequencies[:-1], gph.eigenvectors[:-1])


def _get_dynamical_matrices(phonons: Phonons) -> NDArray[np.cdouble]:
    """Return dynamical matrices, which do not depend on degenerate eigenvectors."""
    eigvals = phonons.frequencies * np.abs(phonons.frequencies)
    return np.einsum(
        "qij,qj,qkj->qik",
        phonons.eigenvectors,
        eigvals,
        phonons.eigenvectors.conj(),
    )


@pytest.mark.parametrize("ph3_name", ["nacl_pbe", "aln_lda"])
def test_is_symmetry_adapted(request: pytest.FixtureRequest, ph3_name: str):
    """The phonons are the same, and degenerate bands have the same frequency."""
    ph3 = request.getfixturevalue(ph3_name)
    ref = _get_grid_phonons(ph3, [4, 4, 4]).phonons
    gph = _get_grid_phonons(ph3, [4, 4, 4], is_symmetry_adapted=True)
    phonons = gph.phonons
    np.testing.assert_allclose(phonons.frequencies, ref.frequencies, atol=1e-5)
    np.testing.assert_allclose(
        _get_dynamical_matrices(phonons), _get_dynamical_matrices(ref), atol=1e-5
    )
    ids = phonons.degenerate_ids
    np.testing.assert_array_equal(
        phonons.frequencies, np.take_along_axis(phonons.frequencies, ids, axis=1)
    )
    not_gamma = np.arange(len(ids)) != gph.bz_grid.gp_Gamma
    np.testing.assert_array_equal(ids[not_gamma], ref.degenerate_ids[not_gamma])


@pytest.mark.parametrize("is_symmetry_adapted", [False, True])
def test_is_symmetry_adapted_of_apis(aln_lda: Phono3py, is_symmetry_adapted: bool):
    """The option reaches the phonons of the three APIs.

    By symmetry, the acoustic modes at Gamma of AlN are one mode along c and two
    degenerate modes, while the closeness of frequencies gives one set of three.

    """
    aln_lda.mesh_numbers = [3, 3, 2]
    aln_lda.init_phph_interaction(is_symmetry_adapted=is_symmetry_adapted)
    jdos = Phono3pyJointDos(
        aln_lda.phonon_supercell,
        aln_lda.phonon_primitive,
        aln_lda.fc2,
        mesh=[3, 3, 2],
        is_symmetry_adapted=is_symmetry_adapted,
    )
    isotope = Phono3pyIsotope(
        [3, 3, 2],
        aln_lda.phonon_primitive,
        fc2=aln_lda.fc2,
        supercell=aln_lda.phonon_supercell,
        is_symmetry_adapted=is_symmetry_adapted,
    )
    for phonons, bz_grid in (
        (aln_lda.phonons, aln_lda.grid),
        (jdos._jdos.phonons, jdos.grid),
        (isotope._grid_phonons.phonons, isotope.grid),
    ):
        acoustic_ids = phonons.degenerate_ids[bz_grid.gp_Gamma, :3]
        assert len(np.unique(acoustic_ids)) == (2 if is_symmetry_adapted else 1)


def test_is_symmetry_adapted_solve_gamma(nacl_pbe: Phono3py):
    """The LO mode at Gamma is split, and the acoustic modes are zero."""
    gph = _get_grid_phonons(
        nacl_pbe, [7, 7, 7], exclude_gamma_acoustic=True, is_symmetry_adapted=True
    )
    for nac_q_direction, freqs_ref, optical_ids in (
        (None, nacl_gamma_without_nac, [3, 3, 3]),
        ([1, 0, 0], nacl_gamma_with_nac, [3, 3, 5]),
    ):
        phonons = gph.solve_gamma(nac_q_direction)
        np.testing.assert_array_equal(phonons.frequencies[:3], 0)
        np.testing.assert_allclose(phonons.frequencies, freqs_ref, rtol=0, atol=1e-6)
        np.testing.assert_array_equal(phonons.degenerate_ids[3:], optical_ids)


def test_is_symmetry_adapted_with_nac_wang(nacl_pbe: Phono3py):
    """With the NAC method of Wang, the option is not used."""
    assert nacl_pbe.fc2 is not None
    phonons = []
    ref = _get_grid_phonons(nacl_pbe, [4, 4, 4])
    for is_symmetry_adapted in (False, True):
        args = (
            nacl_pbe.fc2,
            nacl_pbe.phonon_supercell,
            nacl_pbe.phonon_primitive,
            ref.bz_grid,
        )
        kwargs = {
            "nac_params": {**nacl_pbe.nac_params, "method": "wang"},
            "primitive_symmetry": nacl_pbe.primitive_symmetry,
            "is_symmetry_adapted": is_symmetry_adapted,
        }
        if is_symmetry_adapted:
            with pytest.warns(RuntimeWarning, match="is_symmetry_adapted is not used"):
                gph = GridPhonons(*args, **kwargs)
        else:
            gph = GridPhonons(*args, **kwargs)
        phonons.append(gph.phonons)
    np.testing.assert_array_equal(phonons[0].frequencies, phonons[1].frequencies)
    np.testing.assert_array_equal(phonons[0].eigenvectors, phonons[1].eigenvectors)


def test_is_symmetry_adapted_without_primitive_symmetry(si_pbesol: Phono3py):
    """is_symmetry_adapted needs primitive_symmetry."""
    assert si_pbesol.fc2 is not None
    ref = _get_grid_phonons(si_pbesol, [4, 4, 4])
    with pytest.raises(ValueError, match="needs primitive_symmetry"):
        GridPhonons(
            si_pbesol.fc2,
            si_pbesol.phonon_supercell,
            si_pbesol.phonon_primitive,
            ref.bz_grid,
            is_symmetry_adapted=True,
        )
