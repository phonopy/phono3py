"""Tests of the intra-band part with the mean over the directions."""

from __future__ import annotations

import functools

import numpy as np
import pytest
from phonopy.phonon.velocity_matrix import VelocityMatrix

from phono3py import Phono3py
from phono3py.conductivity import velocity_solvers
from phono3py.conductivity.factory import conductivity_calculator
from phono3py.conductivity.velocity_solvers import (
    _DIRECTIONS,
    _WEIGHTS,
    VelocityMatrixSolver,
    _compute_direction_mean,
    _get_set_direction_mean,
)


def _random_hermitian(rng: np.random.Generator, n: int) -> np.ndarray:
    a = rng.normal(size=(n, n)) + 1j * rng.normal(size=(n, n))
    return (a + a.conj().T) / 2


def test_direction_rule():
    """Test the shared rule of the mean over the directions.

    The directions must be unit vectors, the weights must sum to one, the
    rule must integrate n x n within 1e-5, and the arrays must be read-only
    because every caller shares them.

    """
    np.testing.assert_allclose(np.linalg.norm(_DIRECTIONS, axis=1), 1, atol=1e-12)
    np.testing.assert_allclose(_WEIGHTS.sum(), 1, atol=1e-12)
    second_moment = np.einsum("i,ia,ib->ab", _WEIGHTS, _DIRECTIONS, _DIRECTIONS)
    np.testing.assert_allclose(second_moment, np.eye(3) / 3, atol=1e-5)
    assert not _DIRECTIONS.flags.writeable
    assert not _WEIGHTS.flags.writeable


def test_direction_mean_rank_one():
    """Test the mean for traceless parts that are multiples of one matrix.

    The block is t_a * 1 + c_a * B for three bands.  The quadrature of
    _compute_direction_mean and the block trace that _get_set_direction_mean
    returns for this rank must agree.

    """
    rng = np.random.default_rng(0)
    b = _random_hermitian(rng, 3)
    b -= np.trace(b) / 3 * np.eye(3)
    t = rng.normal(size=3)
    c = rng.normal(size=3)
    vm_block = t[:, None, None] * np.eye(3) + c[:, None, None] * b
    block_trace = np.einsum("aij,bji->ab", vm_block, vm_block).real

    mean = _compute_direction_mean(vm_block, _DIRECTIONS, _WEIGHTS)
    np.testing.assert_allclose(mean, block_trace, atol=1e-10)
    np.testing.assert_allclose(
        _get_set_direction_mean(vm_block, np.eye(3)[None]), block_trace, atol=1e-12
    )


def test_direction_mean_basis_independence():
    """Test that the mean does not depend on the eigenvectors of the set.

    The traceless parts of a random block of three bands have rank three, so
    the quadrature is used.  A unitary rotation of the basis of the set must
    not change the mean.

    """
    rng = np.random.default_rng(1)
    vm_block = np.array([_random_hermitian(rng, 3) for _ in range(3)])
    q, _ = np.linalg.qr(rng.normal(size=(3, 3)) + 1j * rng.normal(size=(3, 3)))
    rotated = np.einsum("ji,ajk,kl->ail", q.conj(), vm_block, q)
    identity = np.eye(3)[None]

    mean = _get_set_direction_mean(vm_block, identity)
    block_trace = np.einsum("aij,bji->ab", vm_block, vm_block).real
    assert np.abs(mean - block_trace).max() > 1e-2 * np.abs(block_trace).max()
    np.testing.assert_allclose(
        _get_set_direction_mean(rotated, identity), mean, atol=1e-10
    )


def test_direction_mean_basis_independence_at_gamma(si_pbesol: Phono3py):
    """Test that the intra-band products at Gamma do not depend on the basis.

    The velocity blocks of the sets of Si at Gamma are zero.  A random block
    whose traceless parts have rank three is put on the optical set, as at
    Gamma of a crystal whose degenerate bands split linearly, and the basis
    of the set is rotated by a unitary matrix.  The products must not change.

    """
    si_pbesol.mesh_numbers = [4, 4, 4]
    si_pbesol.init_phph_interaction()
    pp = si_pbesol.phph_interaction
    pp.run_phonon_solver()
    solver = VelocityMatrixSolver(pp, degenerate_intraband="direction-mean")
    gp = pp.bz_grid.gp_Gamma
    assert pp.phonons is not None
    ids = pp.phonons.degenerate_ids[gp]
    optical = np.flatnonzero(ids == ids[3])
    assert len(optical) == 3

    rng = np.random.default_rng(2)
    num_band = len(ids)
    vm = np.zeros((3, num_band, num_band), dtype="cdouble")
    for vm_a in vm:
        vm_a[np.ix_(optical, optical)] = _random_hermitian(rng, 3)
    q, _ = np.linalg.qr(rng.normal(size=(3, 3)) + 1j * rng.normal(size=(3, 3)))
    unitary = np.eye(num_band, dtype="cdouble")
    unitary[np.ix_(optical, optical)] = q
    rotated = np.einsum("ji,ajk,kl->ail", unitary.conj(), vm, unitary)

    products = solver._sum_vm_by_vm_intra_over_star(gp, vm)
    assert np.abs(products).max() > 0.1
    np.testing.assert_allclose(
        solver._sum_vm_by_vm_intra_over_star(gp, rotated), products, atol=1e-12
    )


def _run_njc23_rta(ph3: Phono3py, degenerate_intraband: str):
    calc = conductivity_calculator(
        ph3.phph_interaction,
        temperatures=np.array([300.0], dtype="double"),
        sigmas=[None],
        method="NJC23-rta",
        degenerate_intraband=degenerate_intraband,
    )
    calc.run()
    return calc.kappa.copy(), calc.kappa_intra.copy()


def test_direction_mean_njc23_si(si_pbesol: Phono3py, monkeypatch):
    """Test NJC23 RTA of Si with the direction mean.

    The mesh 8x8x8 contains sets of two bands on the line from X to W, at which
    the present intra-band part depends on the lifting direction.  The total
    must not change, and the intra-band part with the direction mean must not
    depend on the lifting direction.  The direction of phonopy changes the
    eigenvectors, which must change neither, because phono3py rotates them to
    the basis of "n0".  The direction of phono3py must change "n0" only.

    """
    si_pbesol.mesh_numbers = [8, 8, 8]
    si_pbesol.init_phph_interaction()
    kappa_n0, intra_n0 = _run_njc23_rta(si_pbesol, "n0")
    kappa_dm, intra_dm = _run_njc23_rta(si_pbesol, "direction-mean")
    np.testing.assert_allclose(kappa_dm, kappa_n0, rtol=1e-12, atol=1e-12)
    assert np.abs(intra_dm - intra_n0).max() > 1e-5 * kappa_n0[0, 0, 0]

    monkeypatch.setattr(
        VelocityMatrix,
        "run",
        functools.partialmethod(
            VelocityMatrix.run, degeneracy_lifting_direction=[3, -1, 2]
        ),
    )
    kappa_n0b, intra_n0b = _run_njc23_rta(si_pbesol, "n0")
    _, intra_dmb = _run_njc23_rta(si_pbesol, "direction-mean")
    np.testing.assert_allclose(kappa_n0b, kappa_n0, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(intra_n0b, intra_n0, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(intra_dmb, intra_dm, rtol=1e-12, atol=1e-12)

    monkeypatch.setattr(
        velocity_solvers,
        "_LIFTING_DIRECTION",
        np.array([3.0, -1.0, 2.0]) / np.sqrt(14.0),
    )
    _, intra_n0c = _run_njc23_rta(si_pbesol, "n0")
    assert np.abs(intra_n0c - intra_n0).max() > 1e-5 * kappa_n0[0, 0, 0]


@pytest.mark.parametrize(
    "method,degenerate_intraband",
    [
        ("NJC23-rta", "projection"),
        ("std-rta", "direction-mean"),
        ("NJC23-lbte", "direction-mean"),
        ("std-rta", "intra-set"),
        ("NJC23-lbte", "intra-set"),
    ],
)
def test_degenerate_intraband_not_implemented(
    si_pbesol: Phono3py, method: str, degenerate_intraband: str
):
    """Test that unsupported combinations are refused."""
    si_pbesol.mesh_numbers = [4, 4, 4]
    si_pbesol.init_phph_interaction()
    with pytest.raises(ValueError):
        conductivity_calculator(
            si_pbesol.phph_interaction,
            temperatures=np.array([300.0], dtype="double"),
            sigmas=[None],
            method=method,
            degenerate_intraband=degenerate_intraband,
        )
