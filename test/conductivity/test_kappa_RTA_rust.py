"""Compare the Rust RTA backend against the C one.

Drives ``RTACalculator`` through both the low-memory (fused
``pp_collision``) and full-gamma (separate kernels) paths so that the
Rust ports of ``pp_collision`` / ``imag_self_energy_with_g`` /
``isotope`` are exercised end-to-end and compared against the C
implementations.

"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import pytest

from phono3py import Phono3py
from phono3py._lang import have_c_ext
from phono3py.conductivity.calculators import RTACalculator
from phono3py.conductivity.factory import conductivity_calculator
from phono3py.phonon.grid_phonons import GridPhonons
from phono3py.phonon3.interaction import Interaction

pytest.importorskip("phonors")

# REMOVE-AT-V5
requires_c_ext = pytest.mark.skipif(
    not have_c_ext(), reason="C extension phono3py._phono3py is not available"
)


def _build_interaction(
    ph3: Phono3py,
    mesh: Sequence[int],
    *,
    lang: str,
    average_degenerate_weights: bool = False,
) -> Interaction:
    """Build an Interaction with the given phonon-solver lang."""
    ph3.mesh_numbers = mesh
    assert ph3.grid is not None
    itr = Interaction(
        ph3.primitive,
        ph3.grid,
        ph3.primitive_symmetry,
        fc3=ph3.fc3,
        cutoff_frequency=1e-4,
        average_degenerate_weights=average_degenerate_weights,
        lang=lang,
        grid_phonons=GridPhonons(
            ph3.fc2,
            ph3.phonon_supercell,
            ph3.phonon_primitive,
            ph3.grid,
            lang=lang,
        ),
    )
    itr.run_phonon_solver()
    return itr


def _run_rta(
    ph3: Phono3py,
    mesh: Sequence[int],
    *,
    lang: str,
    interaction_lang: str = "C",  # CHANGE-AT-V5: "Rust"
    sigmas: Sequence[float | None] = (None,),
    is_isotope: bool = False,
    is_full_pp: bool = False,
    is_N_U: bool = False,
    is_gamma_detail: bool = False,
    rust_gp_batch_size: int | None = None,
    average_degenerate_weights: bool = False,
) -> np.ndarray:
    """Run one RTA solve and return a copy of the kappa tensor."""
    itr = _build_interaction(
        ph3,
        mesh,
        lang=interaction_lang,
        average_degenerate_weights=average_degenerate_weights,
    )
    rta = conductivity_calculator(
        itr,
        temperatures=np.array([300.0], dtype="double"),
        sigmas=list(sigmas),
        method="std-rta",
        is_isotope=is_isotope,
        is_full_pp=is_full_pp,
        is_N_U=is_N_U,
        is_gamma_detail=is_gamma_detail,
        lang=lang,
        rust_gp_batch_size=rust_gp_batch_size,
    )
    assert isinstance(rta, RTACalculator)
    rta.run()
    return rta.kappa.copy()


# REMOVE-AT-V5
@requires_c_ext
@pytest.mark.parametrize(
    "sigmas",
    [pytest.param([None], id="tetra"), pytest.param([0.1], id="sigma0.1")],
)
def test_kappa_RTA_rust_vs_c_lowmem(
    si_pbesol: Phono3py, sigmas: Sequence[float | None]
):
    """Low-memory (fused pp_collision) path: Rust kappa matches C."""
    kappa_c = _run_rta(si_pbesol, [5, 5, 5], lang="C", sigmas=sigmas)
    kappa_rust = _run_rta(si_pbesol, [5, 5, 5], lang="Rust", sigmas=sigmas)
    np.testing.assert_allclose(kappa_rust, kappa_c, rtol=1e-10, atol=1e-10)


# REMOVE-AT-V5
@requires_c_ext
def test_kappa_RTA_rust_vs_c_isotope(si_pbesol: Phono3py):
    """Low-memory + isotope scattering: Rust kappa matches C."""
    kappa_c = _run_rta(si_pbesol, [5, 5, 5], lang="C", is_isotope=True)
    kappa_rust = _run_rta(si_pbesol, [5, 5, 5], lang="Rust", is_isotope=True)
    np.testing.assert_allclose(kappa_rust, kappa_c, rtol=1e-10, atol=1e-10)


# REMOVE-AT-V5
@requires_c_ext
def test_kappa_RTA_rust_vs_c_N_U(si_pbesol: Phono3py):
    """Low-memory + N/U decomposition: Rust kappa matches C."""
    kappa_c = _run_rta(si_pbesol, [5, 5, 5], lang="C", is_N_U=True)
    kappa_rust = _run_rta(si_pbesol, [5, 5, 5], lang="Rust", is_N_U=True)
    np.testing.assert_allclose(kappa_rust, kappa_c, rtol=1e-10, atol=1e-10)


# REMOVE-AT-V5
@requires_c_ext
def test_kappa_RTA_rust_vs_c_full_pp(si_pbesol: Phono3py):
    """Full-gamma (separate kernels) path: Rust kappa matches C."""
    kappa_c = _run_rta(si_pbesol, [5, 5, 5], lang="C", is_full_pp=True)
    kappa_rust = _run_rta(si_pbesol, [5, 5, 5], lang="Rust", is_full_pp=True)
    np.testing.assert_allclose(kappa_rust, kappa_c, rtol=1e-10, atol=1e-10)


# REMOVE-AT-V5
@requires_c_ext
def test_kappa_RTA_rust_vs_c_compact_fc(si_pbesol_compact_fc: Phono3py):
    """Compact-fc fixture, low-memory path: Rust kappa matches C."""
    kappa_c = _run_rta(si_pbesol_compact_fc, [5, 5, 5], lang="C")
    kappa_rust = _run_rta(si_pbesol_compact_fc, [5, 5, 5], lang="Rust")
    np.testing.assert_allclose(kappa_rust, kappa_c, rtol=1e-10, atol=1e-10)


# REMOVE-AT-V5
@requires_c_ext
def test_kappa_RTA_rust_vs_c_gamma_detail(si_pbesol: Phono3py):
    """Full-gamma + detailed imag self energy: Rust kappa matches C."""
    kappa_c = _run_rta(si_pbesol, [5, 5, 5], lang="C", is_gamma_detail=True)
    kappa_rust = _run_rta(si_pbesol, [5, 5, 5], lang="Rust", is_gamma_detail=True)
    np.testing.assert_allclose(kappa_rust, kappa_c, rtol=1e-10, atol=1e-10)


# REMOVE-AT-V5
@requires_c_ext
def test_kappa_RTA_rust_vs_c_nosym(si_pbesol: Phono3py, si_pbesol_nosym: Phono3py):
    """No-symmetry fixture, low-memory path: Rust kappa matches C."""
    si_pbesol_nosym.fc2 = si_pbesol.fc2
    si_pbesol_nosym.fc3 = si_pbesol.fc3
    kappa_c = _run_rta(si_pbesol_nosym, [4, 4, 4], lang="C")
    kappa_rust = _run_rta(si_pbesol_nosym, [4, 4, 4], lang="Rust")
    np.testing.assert_allclose(kappa_rust, kappa_c, rtol=1e-10, atol=1e-10)


def test_kappa_RTA_rust_average_degenerate_weights(si_pbesol: Phono3py):
    """Averaged weights in the fused Rust path match the full-gamma path.

    The full-gamma path averages the weights in Python. Without the average
    kappa differs, so the comparison shows that the average is applied.

    """
    langs = {"lang": "Rust", "interaction_lang": "Rust"}
    kwargs = {**langs, "average_degenerate_weights": True}
    kappa_full_pp = _run_rta(si_pbesol, [5, 5, 5], is_full_pp=True, **kwargs)
    kappa = _run_rta(si_pbesol, [5, 5, 5], **kwargs)
    np.testing.assert_allclose(kappa, kappa_full_pp, rtol=1e-10, atol=1e-10)
    kappa_off = _run_rta(si_pbesol, [5, 5, 5], **langs)
    assert abs(kappa - kappa_off).max() > 1e-6 * abs(kappa).max()


# REMOVE-AT-V5: delete this test and rust_gp_batch_size of _run_rta.
def test_kappa_RTA_rust_gp_batch_size_deprecated(si_pbesol: Phono3py):
    """rust_gp_batch_size emits a warning at the caller and keeps kappa."""
    langs = {"lang": "Rust", "interaction_lang": "Rust"}
    kappa_ref = _run_rta(si_pbesol, [5, 5, 5], **langs)
    with pytest.warns(DeprecationWarning, match="rust_gp_batch_size") as record:
        kappa = _run_rta(si_pbesol, [5, 5, 5], **langs, rust_gp_batch_size=4)
    assert [w.filename for w in record] == [__file__]
    np.testing.assert_allclose(kappa, kappa_ref, rtol=1e-10, atol=1e-10)


# REMOVE-AT-V5
@requires_c_ext
def test_kappa_RTA_rust_vs_c_full_rust(si_pbesol: Phono3py):
    """All-Rust (phonon solver + conductivity) vs all-C, dense mesh.

    The Rust and C phonon solvers can produce different eigenvectors
    within degenerate subspaces, which propagates into the interaction
    strength and kappa.  A denser mesh averages this down; the residual
    tolerance is looser than in the other tests.

    """
    kappa_c = _run_rta(si_pbesol, [11, 11, 11], lang="C", interaction_lang="C")
    kappa_rust = _run_rta(si_pbesol, [11, 11, 11], lang="Rust", interaction_lang="Rust")
    np.testing.assert_allclose(kappa_rust, kappa_c, rtol=5e-3, atol=1e-10)
