"""Test ReciprocalToNormal class."""

from __future__ import annotations

import numpy as np
import pytest

from phono3py import Phono3py
from phono3py.phonon.grid_phonons import GridPhonons
from phono3py.phonon3.interaction import Interaction
from phono3py.phonon3.real_to_reciprocal import RealToReciprocal
from phono3py.phonon3.reciprocal_to_normal import (
    ReciprocalToNormal,
    run_reciprocal_to_normal_squared_rust,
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


def _run_r2n(
    ph3: Phono3py,
    itr: Interaction,
    cutoff_frequency: float,
) -> tuple[ReciprocalToNormal, np.ndarray]:
    """Return (r2n instance, first grid_triplet) after calling r2n.run()."""
    triplets_at_q, *_ = itr.get_triplets_at_q()
    assert triplets_at_q is not None

    frequencies = itr.phonons.frequencies

    eigenvectors = itr.phonons.eigenvectors
    assert frequencies is not None
    assert eigenvectors is not None

    r2r = RealToReciprocal(ph3.fc3, ph3.primitive, itr.mesh_numbers)
    r2n = ReciprocalToNormal(
        ph3.primitive,
        frequencies,
        eigenvectors,
        itr.band_indices,
        cutoff_frequency=cutoff_frequency,
    )

    grid_triplet = triplets_at_q[0]
    r2r.run(itr.bz_grid.addresses[grid_triplet])
    fc3_reciprocal = r2r.get_fc3_reciprocal()
    assert fc3_reciprocal is not None

    r2n.run(fc3_reciprocal, grid_triplet)
    return r2n, grid_triplet


def test_reciprocal_to_normal_shape(si_pbesol: Phono3py):
    """Output shape is (len(band_indices), num_band, num_band)."""
    itr = _get_interaction(si_pbesol, [4, 4, 4])
    itr.set_grid_point(1)

    r2n, _ = _run_r2n(si_pbesol, itr, cutoff_frequency=1e-4)
    result = r2n.get_reciprocal_to_normal()
    assert result is not None

    num_band = len(si_pbesol.primitive) * 3
    assert result.shape == (len(itr.band_indices), num_band, num_band)
    assert result.dtype == np.dtype("cdouble")


def test_reciprocal_to_normal_vs_c(si_pbesol: Phono3py):
    """Python ReciprocalToNormal matches C interaction strength for first triplet."""
    itr = _get_interaction(si_pbesol, [4, 4, 4])
    itr.set_grid_point(1)
    itr.run()

    c_interaction = itr.interaction_strength
    assert c_interaction is not None

    r2n, _ = _run_r2n(si_pbesol, itr, cutoff_frequency=itr.cutoff_frequency)
    fc3_normal = r2n.get_reciprocal_to_normal()
    assert fc3_normal is not None

    py_interaction = np.abs(fc3_normal) ** 2 * itr.unit_conversion_factor
    np.testing.assert_allclose(py_interaction, c_interaction[0], rtol=1e-10, atol=0)


def test_reciprocal_to_normal_regression(si_pbesol: Phono3py):
    """Regression: sum of |fc3_normal|^2 over j,k for each band of Si grid_point=1."""
    # grid_triplet[0] = [1, 0, 4] for mesh [4,4,4] at grid_point 1
    ref_sum_abs2 = [
        8.2805236177e-06,
        8.2805236177e-06,
        4.3999290205e-05,
        2.3867510837e-04,
        2.5396898909e-04,
        2.5396898909e-04,
    ]

    itr = _get_interaction(si_pbesol, [4, 4, 4])
    itr.set_grid_point(1)

    r2n, _ = _run_r2n(si_pbesol, itr, cutoff_frequency=1e-4)
    result = r2n.get_reciprocal_to_normal()
    assert result is not None

    sum_abs2 = (np.abs(result) ** 2).sum(axis=(1, 2))
    np.testing.assert_allclose(sum_abs2, ref_sum_abs2, rtol=1e-8, atol=0)


def test_reciprocal_to_normal_cutoff(si_pbesol: Phono3py):
    """Elements with any frequency below cutoff remain zero."""
    itr = _get_interaction(si_pbesol, [4, 4, 4])
    itr.set_grid_point(1)

    frequencies = itr.phonons.frequencies
    assert frequencies is not None
    max_freq = float(np.max(frequencies)) + 1.0

    r2n, _ = _run_r2n(si_pbesol, itr, cutoff_frequency=max_freq)
    result = r2n.get_reciprocal_to_normal()
    assert result is not None
    np.testing.assert_array_equal(result, 0)


def test_reciprocal_to_normal_rust_vs_python(si_pbesol: Phono3py):
    """Rust |fc3_normal|^2 / (f0*f1*f2) matches the Python reference."""
    pytest.importorskip("phonors")

    itr = _get_interaction(si_pbesol, [4, 4, 4])
    itr.set_grid_point(1)
    cutoff = 1e-4

    r2n, grid_triplet = _run_r2n(si_pbesol, itr, cutoff_frequency=cutoff)
    fc3_normal = r2n.get_reciprocal_to_normal()
    assert fc3_normal is not None
    # ReciprocalToNormal stores fc3_elem / sqrt(f0*f1*f2); the square
    # is |fc3_elem|^2 / (f0*f1*f2), which is what the Rust path
    # returns directly.
    ref_squared = np.abs(fc3_normal) ** 2

    frequencies = itr.phonons.frequencies

    eigenvectors = itr.phonons.eigenvectors
    assert frequencies is not None and eigenvectors is not None

    r2r = RealToReciprocal(si_pbesol.fc3, si_pbesol.primitive, itr.mesh_numbers)
    r2r.run(itr.bz_grid.addresses[grid_triplet])
    fc3_reciprocal = r2r.get_fc3_reciprocal()
    assert fc3_reciprocal is not None

    num_patom = len(si_pbesol.primitive)
    num_band = num_patom * 3
    band_indices = np.asarray(itr.band_indices, dtype="int64")
    num_band0 = len(band_indices)
    g_pos = np.array(
        [
            [i0, j, k, i0 * num_band * num_band + j * num_band + k]
            for i0 in range(num_band0)
            for j in range(num_band)
            for k in range(num_band)
        ],
        dtype="int64",
    )
    out = run_reciprocal_to_normal_squared_rust(
        fc3_reciprocal,
        frequencies[grid_triplet],
        eigenvectors[grid_triplet],
        np.asarray(si_pbesol.primitive.masses, dtype="double"),
        band_indices,
        g_pos,
        cutoff_frequency=cutoff,
        n_out=num_band0 * num_band * num_band,
    )
    rust_squared = out.reshape((num_band0, num_band, num_band))
    np.testing.assert_allclose(rust_squared, ref_squared, rtol=1e-10, atol=1e-18)
