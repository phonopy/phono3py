"""Tests for the mode-kappa matrix averaged over pairs of degenerate sets."""

from __future__ import annotations

import numpy as np
import pytest
from phonopy.phonon.degeneracy import get_degenerate_ids

from phono3py import Phono3py
from phono3py.conductivity.interband_kappa_solvers import (
    _average_mode_kappa_matrix_over_sets,
)


def test_average_mode_kappa_matrix_over_sets():
    """Test the block means with the sets {0}, {1, 2}, {3}.

    The sets of grid point 0 are one set of all bands, so taking the sets of
    the wrong grid point changes the result.

    """
    rng = np.random.default_rng(0)
    mode_kappa_matrix = rng.random((2, 3, 1, 4, 4, 6))
    degenerate_ids = np.array([[0, 0, 0, 0], [0, 1, 1, 3]], dtype="int64")
    averaged = _average_mode_kappa_matrix_over_sets(
        mode_kappa_matrix, degenerate_ids, np.array([1], dtype="int64")
    )
    _assert_block_means(
        averaged[:, :, 0], mode_kappa_matrix[:, :, 0], [[0], [1, 2], [3]]
    )


@pytest.mark.parametrize("is_LBTE", [False, True])
def test_mode_kappa_set_matrix_njc23_si(si_pbesol: Phono3py, is_LBTE: bool):
    """Test mode_kappa_set_matrix of NJC23 by Si.

    The sets are formed here from the frequencies, independently of the
    degenerate_ids that the solver received.

    """
    si_pbesol.mesh_numbers = [9, 9, 9]
    si_pbesol.init_phph_interaction()
    si_pbesol.run_thermal_conductivity(
        is_LBTE=is_LBTE, temperatures=[300], transport_type="NJC23"
    )
    tc = si_pbesol.thermal_conductivity
    mode_kappa_matrix = tc.mode_kappa_matrix
    averaged = tc.mode_kappa_set_matrix
    assert averaged.shape == mode_kappa_matrix.shape

    num_degenerate_sets = 0
    for i_gp, ids in enumerate(get_degenerate_ids(tc.frequencies)):
        sets = [np.flatnonzero(ids == i).tolist() for i in np.unique(ids)]
        num_degenerate_sets += sum(len(bands) > 1 for bands in sets)
        _assert_block_means(averaged[:, :, i_gp], mode_kappa_matrix[:, :, i_gp], sets)

    # The input has to contain sets of more than one band, at which the
    # averaging changes the elements.
    assert num_degenerate_sets > 0
    assert (
        np.abs(averaged - mode_kappa_matrix).max()
        > 1e-3 * np.abs(mode_kappa_matrix).max()
    )

    num_mesh_points = np.prod(tc.mesh_numbers)
    np.testing.assert_allclose(
        averaged.sum(axis=(2, 3, 4)) / num_mesh_points,
        mode_kappa_matrix.sum(axis=(2, 3, 4)) / num_mesh_points,
        atol=1e-8,
    )


def _assert_block_means(
    averaged: np.ndarray, mode_kappa_matrix: np.ndarray, sets: list[list[int]]
) -> None:
    """Assert that each block of ``averaged`` is the block mean of the input.

    The band axes are the third and the fourth.

    """
    for bands_i in sets:
        for bands_j in sets:
            block = mode_kappa_matrix[:, :, bands_i][:, :, :, bands_j]
            mean = block.mean(axis=(2, 3), keepdims=True)
            np.testing.assert_allclose(
                averaged[:, :, bands_i][:, :, :, bands_j],
                np.broadcast_to(mean, block.shape),
                rtol=1e-12,
                atol=1e-14,
            )
