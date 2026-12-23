"""Tests for ph-ph interaction strengths used by RTA and LBTE solvers."""

import h5py
import numpy as np
import pytest

from phono3py.api_phono3py import Phono3py
from phono3py.phonon3.interaction import Interaction


@pytest.mark.parametrize("is_LBTE", [False, True])
@pytest.mark.parametrize("is_full_pp", [False, True])
@pytest.mark.parametrize("sigma", [None, 0.5])
def test_read_pp(
    si_pbesol: Phono3py,
    tmp_path,
    monkeypatch,
    is_LBTE: bool,
    is_full_pp: bool,
    sigma: float | None,
):
    """Gamma is doubled when the strengths in the files are doubled."""
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(si_pbesol, "sigmas", [sigma])
    monkeypatch.setattr(si_pbesol, "sigma_cutoff", None if sigma is None else 3)
    si_pbesol.mesh_numbers = [3, 3, 3]
    si_pbesol.init_phph_interaction()
    kwargs = {"is_LBTE": is_LBTE, "is_full_pp": is_full_pp, "temperatures": [300]}
    si_pbesol.run_thermal_conductivity(write_pp=True, **kwargs)
    gamma = si_pbesol.thermal_conductivity.gamma.copy()
    assert gamma.max() > 1e-3
    for filename in tmp_path.glob("pp-m333-g*.hdf5"):
        with h5py.File(filename, "r+") as f:
            name = "nonzero_pp" if "nonzero_pp" in f else "pp"
            f[name][:] *= 2
    si_pbesol.run_thermal_conductivity(read_pp=True, **kwargs)
    np.testing.assert_allclose(
        si_pbesol.thermal_conductivity.gamma, 2 * gamma, rtol=1e-10
    )


@pytest.mark.parametrize("is_LBTE", [False, True])
def test_interaction_runs_once_for_sigmas(
    si_pbesol: Phono3py, tmp_path, monkeypatch, is_LBTE: bool
):
    """The strengths of all elements are used for all sigmas.

    With a single sigma, only the elements needed for the sigma are computed.
    The gammas have to be the same.

    """
    monkeypatch.chdir(tmp_path)
    num_runs = []
    run = Interaction.run
    monkeypatch.setattr(
        Interaction, "run", lambda self, **kw: num_runs.append(1) or run(self, **kw)
    )
    si_pbesol.mesh_numbers = [4, 4, 4]
    si_pbesol.init_phph_interaction()
    monkeypatch.setattr(si_pbesol, "sigma_cutoff", 3)
    gammas = {}
    for sigmas in ([None, 0.5], [None], [0.5]):
        num_runs.clear()
        with monkeypatch.context() as context:
            context.setattr(si_pbesol, "sigmas", sigmas)
            si_pbesol.run_thermal_conductivity(
                temperatures=[300], is_LBTE=is_LBTE, write_gamma_detail=not is_LBTE
            )
        tc = si_pbesol.thermal_conductivity
        assert len(num_runs) == len(tc.grid_points)
        gammas[tuple(sigmas)] = tc.gamma.copy()
    np.testing.assert_allclose(gammas[None, 0.5][0], gammas[None,][0], rtol=1e-10)
    np.testing.assert_allclose(gammas[None, 0.5][1], gammas[0.5,][0], rtol=1e-10)
