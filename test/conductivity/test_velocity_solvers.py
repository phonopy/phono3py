"""Tests for velocity solvers of conductivity calculations."""

from __future__ import annotations

import numpy as np
from phonopy.phonon.grid import get_qpoints_from_bz_grid_points
from phonopy.phonon.velocity_matrix import VelocityMatrix

from phono3py import Phono3py
from phono3py.conductivity.velocity_solvers import (
    _LIFTING_DIRECTION,
    GroupVelocitySolver,
    VelocityMatrixSolver,
    _rotate_to_lifting_basis,
)


def test_GroupVelocitySolver_at_grid_points(aln_lda: Phono3py):
    """Test that grid points given at once and one by one agree."""
    aln_lda.mesh_numbers = [4, 4, 3]
    aln_lda.init_phph_interaction()
    pp = aln_lda.phph_interaction
    grid_points = pp.bz_grid.grg2bzg
    num_band0 = len(pp.band_indices)
    solver = GroupVelocitySolver(pp)

    result = solver.compute(grid_points)

    assert result.group_velocities.shape == (len(grid_points), num_band0, 3)
    assert result.gv_by_gv is not None
    assert result.gv_by_gv.shape == (len(grid_points), num_band0, 6)
    assert result.vm_by_vm is None
    # Group velocities depend on the grid point.
    assert np.abs(result.group_velocities - result.group_velocities[1]).max() > 1

    for i_gp, grid_point in enumerate(grid_points):
        result_at_gp = solver.compute(np.array([grid_point], dtype="int64"))
        np.testing.assert_allclose(
            result.group_velocities[i_gp], result_at_gp.group_velocities[0], atol=1e-8
        )
        assert result_at_gp.gv_by_gv is not None
        np.testing.assert_allclose(
            result.gv_by_gv[i_gp], result_at_gp.gv_by_gv[0], atol=1e-8
        )

    result_reversed = solver.compute(grid_points[::-1])
    assert result_reversed.gv_by_gv is not None
    np.testing.assert_allclose(
        result.group_velocities, result_reversed.group_velocities[::-1], atol=1e-8
    )
    np.testing.assert_allclose(
        result.gv_by_gv, result_reversed.gv_by_gv[::-1], atol=1e-8
    )


def test_VelocityMatrixSolver_at_grid_points(aln_lda: Phono3py):
    """Test that grid points given at once and one by one agree."""
    aln_lda.mesh_numbers = [4, 4, 3]
    aln_lda.init_phph_interaction()
    pp = aln_lda.phph_interaction
    grid_points = pp.bz_grid.grg2bzg
    num_band = len(pp.primitive) * 3
    solver = VelocityMatrixSolver(pp)

    result = solver.compute(grid_points)

    assert result.group_velocities.shape == (len(grid_points), num_band, 3)
    assert result.gv_by_gv is None
    assert result.vm_by_vm is not None
    assert result.vm_by_vm.shape == (len(grid_points), num_band, num_band, 6)
    # Velocity matrices depend on the grid point.
    assert np.abs(result.vm_by_vm - result.vm_by_vm[1]).max() > 1

    for i_gp, grid_point in enumerate(grid_points):
        result_at_gp = solver.compute(np.array([grid_point], dtype="int64"))
        np.testing.assert_allclose(
            result.group_velocities[i_gp], result_at_gp.group_velocities[0], atol=1e-8
        )
        assert result_at_gp.vm_by_vm is not None
        np.testing.assert_allclose(
            result.vm_by_vm[i_gp], result_at_gp.vm_by_vm[0], atol=1e-6
        )

    result_reversed = solver.compute(grid_points[::-1])
    assert result_reversed.vm_by_vm is not None
    np.testing.assert_allclose(
        result.group_velocities, result_reversed.group_velocities[::-1], atol=1e-8
    )
    np.testing.assert_allclose(
        result.vm_by_vm, result_reversed.vm_by_vm[::-1], atol=1e-6
    )


def test_velocity_solvers_without_grid_points(aln_lda: Phono3py):
    """Test that an empty list of grid points gives empty arrays."""
    aln_lda.mesh_numbers = [4, 4, 3]
    aln_lda.init_phph_interaction()
    pp = aln_lda.phph_interaction
    grid_points = np.array([], dtype="int64")
    num_band = len(pp.primitive) * 3

    result = GroupVelocitySolver(pp).compute(grid_points)
    assert result.group_velocities.shape == (0, len(pp.band_indices), 3)
    assert result.gv_by_gv is not None
    assert result.gv_by_gv.shape == (0, len(pp.band_indices), 6)

    result = VelocityMatrixSolver(pp).compute(grid_points)
    assert result.group_velocities.shape == (0, num_band, 3)
    assert result.vm_by_vm is not None
    assert result.vm_by_vm.shape == (0, num_band, num_band, 6)


def _products(vm: np.ndarray) -> np.ndarray:
    """Return V^a_{ss'} conj(V^b_{ss'}) for all a, b, s and s'."""
    return np.einsum("aij,bij->abij", vm, vm.conj())


def _bands_with_determined_basis(vm: np.ndarray, ids: np.ndarray) -> np.ndarray:
    """Return True for the bands whose basis the lifting direction determines.

    A band that is not degenerate is determined.  The bands of a set are
    determined when the eigenvalues of sum_a n_a V^a_II along the default
    lifting direction n are all different.

    """
    tolerance = 1e-8 * np.abs(vm).max()
    determined = np.ones(len(ids), dtype=bool)
    for set_id in np.unique(ids):
        bands = np.flatnonzero(ids == set_id)
        if len(bands) < 2:
            continue
        block = np.einsum("a,aij->ij", _LIFTING_DIRECTION, vm[:, bands][:, :, bands])
        if np.diff(np.linalg.eigvalsh(block)).min() < tolerance:
            determined[bands] = False
    return determined


def _rotate_in_sets(
    vm: np.ndarray, ids: np.ndarray, rng: np.random.Generator
) -> np.ndarray:
    """Return U^dagger V U for a random unitary U within each degenerate set.

    This is the velocity matrix for the eigenvectors e U.

    """
    unitary = np.eye(len(ids), dtype="cdouble")
    for set_id in np.unique(ids):
        bands = np.flatnonzero(ids == set_id)
        size = len(bands)
        q, _ = np.linalg.qr(
            rng.normal(size=(size, size)) + 1j * rng.normal(size=(size, size))
        )
        unitary[np.ix_(bands, bands)] = q
    return np.einsum("ji,ajk,kl->ail", unitary.conj(), vm, unitary)


def test_rotate_to_lifting_basis(si_pbesol: Phono3py):
    """Test that the rotation gives a basis independent of the eigenvectors.

    On the mesh 8x8x8 of Si, the velocity matrices are also transformed to
    the eigenvectors rotated by a random unitary matrix within each set of
    degenerate bands, which changes the products of the velocity matrix
    elements.  Rotated to the lifting basis, the products must not depend on
    the eigenvectors, and the velocity matrix along the lifting direction
    must be diagonal within each set.

    Only the products between bands whose basis the direction determines are
    compared.  In the other sets, the eigenvalues along the direction are
    equal, and the basis is given by rounding errors.

    """
    si_pbesol.mesh_numbers = [8, 8, 8]
    si_pbesol.init_phph_interaction()
    pp = si_pbesol.phph_interaction
    pp.run_phonon_solver()
    assert pp.dynamical_matrix is not None
    assert pp.phonons is not None
    bz_grid = pp.bz_grid
    grid_points = bz_grid.grg2bzg
    velocity = VelocityMatrix(
        pp.dynamical_matrix, frequency_factor_to_THz=pp.frequency_factor_to_THz
    )
    velocity.run(
        get_qpoints_from_bz_grid_points(grid_points, bz_grid),
        frequencies=pp.phonons.frequencies[grid_points],
        eigenvectors=pp.phonons.eigenvectors[grid_points],
    )
    assert velocity.velocity_matrices is not None

    rng = np.random.default_rng(0)
    scale = np.abs(velocity.velocity_matrices).max()
    max_diff_random = 0.0
    num_undetermined = 0
    for vm, ids in zip(
        velocity.velocity_matrices, pp.phonons.degenerate_ids[grid_points], strict=True
    ):
        vm_random = _rotate_in_sets(vm, ids, rng)
        determined = _bands_with_determined_basis(vm, ids)
        num_undetermined += np.count_nonzero(~determined)
        pairs = np.ix_(determined, determined)
        max_diff_random = max(
            max_diff_random,
            np.abs(
                _products(vm_random)[:, :, pairs[0], pairs[1]]
                - _products(vm)[:, :, pairs[0], pairs[1]]
            ).max(),
        )
        lifted = _rotate_to_lifting_basis(vm, ids, _LIFTING_DIRECTION)
        lifted_random = _rotate_to_lifting_basis(vm_random, ids, _LIFTING_DIRECTION)
        np.testing.assert_allclose(
            _products(lifted_random)[:, :, pairs[0], pairs[1]],
            _products(lifted)[:, :, pairs[0], pairs[1]],
            atol=1e-10 * scale**2,
        )
        for vm_lifted in (lifted, lifted_random):
            along = np.einsum("a,aij->ij", _LIFTING_DIRECTION, vm_lifted)
            in_sets = ids[:, None] == ids[None, :]
            off_diagonal = in_sets & ~np.eye(len(ids), dtype=bool)
            np.testing.assert_allclose(along[off_diagonal], 0, atol=1e-10 * scale)
    assert num_undetermined > 0
    assert max_diff_random > 1e-3 * scale**2
