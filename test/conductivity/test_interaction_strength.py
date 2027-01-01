"""Tests for ph-ph interaction strengths used by RTA and LBTE solvers."""

import h5py
import numpy as np
import phonors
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


# REMOVE-AT-V5
@pytest.mark.parametrize("sigmas", [[None], [0.5], [None, 0.5]])
def test_symmetrize_fc3q_stores_strength_in_RTA(
    si_pbesol_no_r0avg: Phono3py, monkeypatch, sigmas: list[float | None]
):
    """The low-memory path of phonors is not used with symmetrize_fc3q.

    The path is used without symmetrize_fc3q, which shows that its calls are
    counted. Gamma is the same as that with is_full_pp, and is different from
    that without symmetrize_fc3q. The difference appears only with
    make_r0_average=False.

    """
    ph3 = si_pbesol_no_r0avg
    num_calls = []
    collision_at_grid_point = phonors.collision_at_grid_point

    def count_calls(*args, **kwargs):
        num_calls.append(1)
        return collision_at_grid_point(*args, **kwargs)

    monkeypatch.setattr(phonors, "collision_at_grid_point", count_calls)
    monkeypatch.setattr(ph3, "sigmas", sigmas)
    ph3.mesh_numbers = [4, 4, 4]

    def run_gamma(symmetrize_fc3q: bool | None, is_full_pp: bool = False):
        num_calls.clear()
        ph3.init_phph_interaction(symmetrize_fc3q=symmetrize_fc3q)
        ph3.run_thermal_conductivity(temperatures=[300], is_full_pp=is_full_pp)
        return ph3.thermal_conductivity.gamma.copy()

    try:
        gamma = run_gamma(True)
        assert len(num_calls) == 0
        gamma_full_pp = run_gamma(True, is_full_pp=True)
        gamma_no_sym = run_gamma(None)
        assert len(num_calls) == len(ph3.thermal_conductivity.grid_points)
    finally:
        ph3.mesh_numbers = [4, 4, 4]
    assert gamma.max() > 1e-3
    np.testing.assert_allclose(gamma, gamma_full_pp, rtol=1e-10)
    assert np.abs(gamma - gamma_no_sym).max() > 1e-4 * gamma.max()
