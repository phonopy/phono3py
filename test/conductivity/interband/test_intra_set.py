"""Tests of the intra-band part summed over the blocks of degenerate sets."""

from __future__ import annotations

import functools

import numpy as np
from phonopy.phonon.velocity_matrix import VelocityMatrix

from phono3py import Phono3py
from phono3py.conductivity import velocity_solvers
from phono3py.conductivity.factory import conductivity_calculator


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


def test_intra_set_njc23_si(si_pbesol: Phono3py, monkeypatch):
    """Test NJC23 RTA of Si with the intra-band part summed over set blocks.

    The mesh 8x8x8 contains sets of two bands on the line from X to W, at which
    the intra-band part with "n0" depends on the lifting direction.  The total
    must not change, and the intra-band part with "intra-set" must not
    depend on the lifting direction.  The direction of phonopy changes the
    eigenvectors, which must change neither, because phono3py rotates them to
    the basis of "n0".  The direction of phono3py must change "n0" only.

    """
    si_pbesol.mesh_numbers = [8, 8, 8]
    si_pbesol.init_phph_interaction()
    kappa_n0, intra_n0 = _run_njc23_rta(si_pbesol, "n0")
    kappa_set, intra_set = _run_njc23_rta(si_pbesol, "intra-set")
    np.testing.assert_allclose(kappa_set, kappa_n0, rtol=1e-12, atol=1e-12)
    assert np.abs(intra_set - intra_n0).max() > 1e-5 * kappa_n0[0, 0, 0]

    monkeypatch.setattr(
        VelocityMatrix,
        "run",
        functools.partialmethod(
            VelocityMatrix.run, degeneracy_lifting_direction=[3, -1, 2]
        ),
    )
    kappa_n0b, intra_n0b = _run_njc23_rta(si_pbesol, "n0")
    _, intra_setb = _run_njc23_rta(si_pbesol, "intra-set")
    np.testing.assert_allclose(kappa_n0b, kappa_n0, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(intra_n0b, intra_n0, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(intra_setb, intra_set, rtol=1e-12, atol=1e-12)

    monkeypatch.setattr(
        velocity_solvers,
        "_LIFTING_DIRECTION",
        np.array([3.0, -1.0, 2.0]) / np.sqrt(14.0),
    )
    _, intra_n0c = _run_njc23_rta(si_pbesol, "n0")
    assert np.abs(intra_n0c - intra_n0).max() > 1e-5 * kappa_n0[0, 0, 0]
