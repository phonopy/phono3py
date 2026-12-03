"""Tests of the kappa file written with the choice of the intra-band part."""

from __future__ import annotations

import pathlib

import h5py
import numpy as np
import pytest

from phono3py import Phono3py


@pytest.mark.parametrize("degenerate_intraband", ["direction-mean", "intra-set"])
def test_kappa_intra_from_kappa_file(
    si_pbesol: Phono3py,
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    degenerate_intraband: str,
):
    """Test that kappa_intra is reproduced from the kappa file.

    The sum over the modes of heat_capacity / (2 gamma) times vm_by_vm_intra,
    multiplied by kappa_unit_conversion and divided by the number of the mesh
    points, must be kappa_intra.  The mesh 8x8x8 of Si contains sets of
    degenerate bands, at which the two choices differ from "n0".

    """
    monkeypatch.chdir(tmp_path)
    si_pbesol.mesh_numbers = [8, 8, 8]
    si_pbesol.init_phph_interaction()
    si_pbesol.run_thermal_conductivity(
        temperatures=[300.0],
        transport_type="NJC23",
        degenerate_intraband=degenerate_intraband,
        write_kappa=True,
    )
    with h5py.File(tmp_path / "kappa-m888.hdf5") as f:
        assert f["degenerate_intraband"][()].decode() == degenerate_intraband
        heat_capacity = f["heat_capacity"][:]
        gamma = f["gamma"][:]
        vm_by_vm_intra = f["vm_by_vm_intra"][:]
        conversion = f["kappa_unit_conversion"][()]
        kappa_intra = f["kappa_intra"][:]
        num_mesh_points = np.prod(f["mesh"][:])

    weights = np.zeros_like(gamma)
    positive = gamma > 0
    weights[positive] = heat_capacity[positive] / (2 * gamma[positive])
    reproduced = (
        np.einsum("tgs,gsc->tc", weights, vm_by_vm_intra) * conversion / num_mesh_points
    )
    np.testing.assert_allclose(reproduced, kappa_intra, rtol=1e-10, atol=1e-10)


def test_kappa_file_without_choice(
    si_pbesol: Phono3py, tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
):
    """Test that the kappa file with "n0" has none of the added datasets."""
    monkeypatch.chdir(tmp_path)
    si_pbesol.mesh_numbers = [4, 4, 4]
    si_pbesol.init_phph_interaction()
    si_pbesol.run_thermal_conductivity(
        temperatures=[300.0], transport_type="NJC23", write_kappa=True
    )
    with h5py.File(tmp_path / "kappa-m444.hdf5") as f:
        assert "kappa_intra" in f
        assert "vm_by_vm_intra" not in f
        assert "degenerate_intraband" not in f


def test_degenerate_intraband_lbte_refused(si_pbesol: Phono3py):
    """Test that LBTE refuses a choice other than "n0"."""
    si_pbesol.mesh_numbers = [4, 4, 4]
    si_pbesol.init_phph_interaction()
    with pytest.raises(ValueError):
        si_pbesol.run_thermal_conductivity(
            is_LBTE=True,
            temperatures=[300.0],
            transport_type="NJC23",
            degenerate_intraband="direction-mean",
        )
