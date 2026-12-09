"""Fixtures for the tests of the inter-band conductivity."""

from __future__ import annotations

from collections.abc import Callable

import numpy as np
import pytest
from phonopy.phonon.degeneracy import get_degenerate_ids
from phonopy.phonon.velocity_matrix import VelocityMatrix


@pytest.fixture
def use_random_eigenvector_basis(monkeypatch) -> Callable[[], None]:
    """Return a function that randomizes the eigenvectors of degenerate sets.

    After the returned function is called, ``VelocityMatrix.run`` rotates the
    eigenvectors given to it by a random unitary matrix within each set of
    degenerate bands, found from the given frequencies as in ``Interaction``.
    The phonons of ``Interaction`` are not changed.

    """
    run = VelocityMatrix.run
    rng = np.random.default_rng(0)

    def run_in_random_basis(
        self, q_points, *args, frequencies=None, eigenvectors=None, **kwargs
    ):
        assert frequencies is not None and eigenvectors is not None
        eigenvectors = np.array(eigenvectors, dtype="cdouble")
        for eigvecs_at_q, ids in zip(
            eigenvectors, get_degenerate_ids(frequencies), strict=True
        ):
            for set_id in np.unique(ids):
                bands = np.flatnonzero(ids == set_id)
                size = len(bands)
                unitary, _ = np.linalg.qr(
                    rng.normal(size=(size, size)) + 1j * rng.normal(size=(size, size))
                )
                eigvecs_at_q[:, bands] = eigvecs_at_q[:, bands] @ unitary
        return run(
            self,
            q_points,
            *args,
            frequencies=frequencies,
            eigenvectors=eigenvectors,
            **kwargs,
        )

    def apply() -> None:
        monkeypatch.setattr(VelocityMatrix, "run", run_in_random_basis)

    return apply
