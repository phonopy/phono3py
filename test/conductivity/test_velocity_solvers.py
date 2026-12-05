"""Tests for velocity solvers of conductivity calculations."""

from __future__ import annotations

import numpy as np
from phonopy.phonon.grid import get_qpoints_from_bz_grid_points
from phonopy.phonon.velocity_matrix import VelocityMatrix

from phono3py import Phono3py
from phono3py.conductivity.velocity_solvers import (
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
    direction = np.array([1.0, 2.0, 3.0]) / np.sqrt(14.0)
    tolerance = 1e-8 * np.abs(vm).max()
    determined = np.ones(len(ids), dtype=bool)
    for set_id in np.unique(ids):
        bands = np.flatnonzero(ids == set_id)
        if len(bands) < 2:
            continue
        block = np.einsum("a,aij->ij", direction, vm[:, bands][:, :, bands])
        if np.diff(np.linalg.eigvalsh(block)).min() < tolerance:
            determined[bands] = False
    return determined


def test_rotate_to_lifting_basis(si_pbesol: Phono3py):
    """Test that the rotation reproduces the basis of phonopy's lifting.

    On the mesh 8x8x8 of Si, the sets of two bands on the line from X to W
    get different eigenvectors with another lifting direction, and the
    products of the velocity matrix elements differ.  Rotated to the basis of
    the default lifting direction, they must be those of the default.  The
    rotation must not change the velocity matrices of the default.

    Only the elements between bands whose basis the default direction
    determines are compared.  In the other sets, the eigenvalues along the
    direction are equal, and the basis of phonopy, too, is given by rounding
    errors.

    """
    si_pbesol.mesh_numbers = [8, 8, 8]
    si_pbesol.init_phph_interaction()
    pp = si_pbesol.phph_interaction
    pp.run_phonon_solver()
    assert pp.dynamical_matrix is not None
    assert pp.phonons is not None
    bz_grid = pp.bz_grid
    grid_points = bz_grid.grg2bzg
    qpoints = get_qpoints_from_bz_grid_points(grid_points, bz_grid)
    velocity = VelocityMatrix(
        pp.dynamical_matrix,
        rotations_cartesian=bz_grid.rotations_cartesian,
        reciprocal_operations=bz_grid.reciprocal_operations,
        frequency_factor_to_THz=pp.frequency_factor_to_THz,
    )
    velocity.run(qpoints)
    assert velocity.velocity_matrices is not None
    vms_default = velocity.velocity_matrices.copy()
    velocity.run(qpoints, degeneracy_lifting_direction=[3, -1, 2])
    assert velocity.velocity_matrices is not None
    vms_other = velocity.velocity_matrices.copy()

    scale = max(np.abs(_products(vm)).max() for vm in vms_default)
    max_diff_other = 0.0
    num_undetermined = 0
    for vm_default, vm_other, ids in zip(
        vms_default, vms_other, pp.phonons.degenerate_ids[grid_points], strict=True
    ):
        determined = _bands_with_determined_basis(vm_default, ids)
        num_undetermined += np.count_nonzero(~determined)
        pairs = np.ix_(determined, determined)
        ref = _products(vm_default)[:, :, pairs[0], pairs[1]]
        other = _products(vm_other)[:, :, pairs[0], pairs[1]]
        max_diff_other = max(max_diff_other, np.abs(other - ref).max())
        for vm in (vm_other, vm_default):
            rotated = _products(_rotate_to_lifting_basis(vm, ids))
            np.testing.assert_allclose(
                rotated[:, :, pairs[0], pairs[1]], ref, atol=1e-10 * scale
            )
    assert num_undetermined > 0
    assert max_diff_other > 1e-3 * scale
