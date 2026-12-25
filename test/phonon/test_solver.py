"""Tests of phonon solvers on grid."""

from __future__ import annotations

import numpy as np
import pytest
from phonopy.harmonic.dynamical_matrix import DynamicalMatrixGL, get_dynamical_matrix
from phonopy.phonon.grid import BZGrid
from phonopy.physical_units import get_physical_units

from phono3py.phonon.grid_phonons import GridPhonons
from phono3py.phonon.solver import (
    run_phonon_solver_c,
    run_phonon_solver_py,
    run_phonon_solver_rust,
    run_phonon_solver_with_eigvec_rotation,
)


def _get_dynamical_matrices(
    frequencies: np.ndarray, eigenvectors: np.ndarray
) -> np.ndarray:
    """Return dynamical matrices made from phonons, in THz^2.

    They do not depend on the choice of eigenvectors, unlike eigenvectors.

    """
    eigvals = frequencies * np.abs(frequencies)
    return np.einsum("qij,qj,qkj->qik", eigenvectors, eigvals, eigenvectors.conj())


@pytest.mark.parametrize("ph3_name", ["si_pbesol", "nacl_pbe"])
@pytest.mark.parametrize("exclude_gamma_acoustic", [False, True])
def test_run_phonon_solver_py_matches_rust(request, ph3_name, exclude_gamma_acoustic):
    """The Python reference gives the phonons of the Rust solver."""
    ph3 = request.getfixturevalue(ph3_name)
    dm = get_dynamical_matrix(
        ph3.fc2,
        ph3.phonon_supercell,
        ph3.phonon_primitive,
        nac_params=ph3.nac_params,
    )
    bz_grid = BZGrid(
        [4, 4, 4],
        lattice=ph3.primitive.cell,
        symmetry_dataset=ph3.primitive_symmetry.dataset,
    )
    results = [
        solver(
            dm,
            bz_grid.addresses,
            bz_grid.QDinv,
            exclude_gamma_acoustic=exclude_gamma_acoustic,
        )
        for solver in (run_phonon_solver_py, run_phonon_solver_rust)
    ]
    (freqs_py, eigvecs_py), (freqs_rust, eigvecs_rust) = results

    assert (freqs_rust.max(axis=1) > 1).all()
    # The acoustic frequencies at Gamma are square roots of rounding errors.
    np.testing.assert_allclose(freqs_py, freqs_rust, rtol=0, atol=1e-5)
    np.testing.assert_allclose(
        _get_dynamical_matrices(freqs_py, eigvecs_py),
        _get_dynamical_matrices(freqs_rust, eigvecs_rust),
        rtol=0,
        atol=1e-8,
    )
    if exclude_gamma_acoustic:
        for frequencies in (freqs_py, freqs_rust):
            assert np.count_nonzero(frequencies[bz_grid.gp_Gamma] == 0) == 3


def test_run_phonon_solver_c_gonze_lee(nacl_pbe):
    """The C solver leaves the Gonze-Lee NAC to the Rust solver.

    The C code does not have the real-space sum of the dipole-dipole interaction.

    """
    dm = get_dynamical_matrix(
        nacl_pbe.fc2,
        nacl_pbe.phonon_supercell,
        nacl_pbe.phonon_primitive,
        nac_params=nacl_pbe.nac_params,
    )
    assert isinstance(dm, DynamicalMatrixGL)
    grid_address = np.array([[0, 0, 0], [1, 0, 0], [1, 2, 1]], dtype="int64")
    QDinv = np.eye(3) / 4
    frequencies, _ = run_phonon_solver_c(dm, grid_address, QDinv)
    frequencies_rust, _ = run_phonon_solver_rust(dm, grid_address, QDinv)
    np.testing.assert_array_equal(frequencies, frequencies_rust)


@pytest.mark.parametrize(
    "ph3_name,mesh",
    [("si_pbesol", [4, 4, 4]), ("nacl_pbe", [4, 4, 4]), ("aln_lda", [4, 4, 3])],
)
@pytest.mark.parametrize("exclude_gamma_acoustic", [False, True])
def test_run_phonon_solver_with_eigvec_rotation(
    request, ph3_name, mesh, exclude_gamma_acoustic
):
    """The rotated phonons give the dynamical matrices of the solved ones.

    The space groups of Si and AlN have nonsymmorphic operations, and that of
    AlN has no inversion. The force constants satisfy the symmetry only
    approximately, so the difference is compared with the largest element.

    """
    ph3 = request.getfixturevalue(ph3_name)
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
    factor = get_physical_units().DefaultToTHz
    frequencies, eigenvectors = run_phonon_solver_with_eigvec_rotation(
        dm,
        bz_grid,
        ph3.primitive_symmetry.atomic_permutations,
        frequency_conversion_factor=factor,
        exclude_gamma_acoustic=exclude_gamma_acoustic,
    )
    ref = GridPhonons(
        ph3.fc2,
        ph3.phonon_supercell,
        ph3.phonon_primitive,
        bz_grid,
        nac_params=ph3.nac_params,
        frequency_factor_to_THz=factor,
        exclude_gamma_acoustic=exclude_gamma_acoustic,
    ).phonons

    # Most of the eigenvectors are rotated ones, not those solved directly.
    is_same = np.isclose(eigenvectors, ref.eigenvectors, atol=1e-10).all(axis=(1, 2))
    assert np.count_nonzero(is_same) < len(is_same) / 2
    np.testing.assert_allclose(frequencies, ref.frequencies, rtol=0, atol=1e-5)
    dms_ref = _get_dynamical_matrices(ref.frequencies, ref.eigenvectors)
    np.testing.assert_allclose(
        _get_dynamical_matrices(frequencies, eigenvectors),
        dms_ref,
        rtol=0,
        atol=1e-6 * np.abs(dms_ref).max(),
    )
