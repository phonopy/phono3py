"""Tests for CollisionMatrix class."""

from __future__ import annotations

from typing import Literal

import numpy as np
import pytest

from phono3py import Phono3py
from phono3py._lang import have_c_ext
from phono3py.phonon.grid_phonons import GridPhonons
from phono3py.phonon3.collision_matrix import CollisionMatrix
from phono3py.phonon3.interaction import Interaction
from phono3py.phonon3.triplets import compute_integration_weights

# REMOVE-AT-V5
requires_c_ext = pytest.mark.skipif(
    not have_c_ext(), reason="C extension phono3py._phono3py is not available"
)


def _get_interaction(ph3: Phono3py, mesh: list[int]) -> Interaction:
    ph3.mesh_numbers = mesh
    assert ph3.grid is not None
    itr = Interaction(
        ph3.primitive,
        ph3.grid,
        ph3.primitive_symmetry,
        fc3=ph3.fc3,
        cutoff_frequency=1e-4,
        grid_phonons=GridPhonons(
            ph3.fc2,
            ph3.phonon_supercell,
            ph3.phonon_primitive,
            ph3.grid,
        ),
    )
    itr.run_phonon_solver()
    return itr


@pytest.mark.parametrize(
    "lang",
    [
        pytest.param("C", marks=requires_c_ext),  # REMOVE-AT-V5
        "Rust",
    ],
)
def test_collision_matrix_reducible_equals_python(
    si_pbesol: Phono3py, lang: Literal["C", "Rust"]
):
    """The reducible collision matrix is the same as that of Python."""
    itr = _get_interaction(si_pbesol, [4, 4, 4])
    grid_point = 1
    temperature = 300.0

    results = []
    for _lang in ("Python", lang):
        cm = CollisionMatrix(itr, lang=_lang)
        cm.set_grid_point(grid_point)
        cm.temperature = temperature
        cm.integration_weights = compute_integration_weights(
            itr.triplets_at_q,
            itr.phonons,
            itr.bz_grid,
            itr.phonons.frequencies[grid_point],
            None,
            is_collision_matrix=True,
        )
        itr.run()
        cm.interaction_strength = itr.interaction_strength
        cm.run()
        results.append(cm.get_collision_matrix().copy())

    np.testing.assert_allclose(results[1], results[0], rtol=0, atol=1e-10)


@pytest.mark.parametrize(
    "lang",
    [
        pytest.param("C", marks=requires_c_ext),  # REMOVE-AT-V5
        "Rust",
    ],
)
def test_collision_matrix_irreducible_equals_python(
    si_pbesol: Phono3py, lang: Literal["C", "Rust"]
):
    """The irreducible collision matrix is the same as that of Python."""
    from phonopy.phonon.grid import get_grid_points_by_rotations

    itr = _get_interaction(si_pbesol, [4, 4, 4])
    grid_point = 1
    temperature = 300.0

    bz_grid = itr.bz_grid
    rotations = bz_grid.rotations
    num_ops = len(rotations)
    rot_grid_points = np.zeros((1, num_ops), dtype="int64")
    rot_grid_points[0] = get_grid_points_by_rotations(
        grid_point,
        bz_grid,
        reciprocal_rotations=rotations,
    )

    results = []
    for _lang in ("Python", lang):
        cm = CollisionMatrix(itr, rot_grid_points=rot_grid_points, lang=_lang)
        cm.set_grid_point(grid_point)
        cm.temperature = temperature
        cm.integration_weights = compute_integration_weights(
            itr.triplets_at_q,
            itr.phonons,
            itr.bz_grid,
            itr.phonons.frequencies[grid_point],
            None,
            is_collision_matrix=True,
        )
        itr.run()
        cm.interaction_strength = itr.interaction_strength
        cm.run()
        results.append(cm.get_collision_matrix().copy())

    np.testing.assert_allclose(results[1], results[0], rtol=0, atol=1e-10)


def test_get_gp2tp_map_shapes(si_pbesol: Phono3py):
    """_get_gp2tp_map returns arrays with correct shapes and valid indices."""
    itr = _get_interaction(si_pbesol, [4, 4, 4])
    grid_point = 1

    cm = CollisionMatrix(itr)
    cm.set_grid_point(grid_point)

    gp2tp, tp2s, swapped = cm._get_gp2tp_map()

    num_mesh = int(np.prod(itr.mesh_numbers))
    assert gp2tp.shape == (num_mesh,)
    assert tp2s.shape == (num_mesh,)
    assert swapped.shape == (num_mesh,)
    assert gp2tp.dtype == np.int64
    assert tp2s.dtype == np.int64
    # All entries must point to valid triplet indices
    num_triplets = len(cm._triplets_at_q.triplets)
    assert (gp2tp >= 0).all()
    assert (gp2tp < num_triplets).all()
