"""Tests for NJC23-RTA thermal conductivity."""

import numpy as np
import pytest

from phono3py import Phono3py


@pytest.mark.parametrize(
    "name,mesh,is_isotope,ref_kappa_intra,ref_kappa_inter",
    [
        ("si_pbesol", [5, 5, 5], False, 64.7079, 0.2238),
        ("si_pbesol", [4, 4, 4], False, 38.4233, 0.6692),
        ("si_pbesol", [5, 5, 5], True, 59.1452, 0.2242),
        ("si_pbesol", [4, 4, 4], True, 31.9495, 0.6618),
        ("nacl_pbe", [5, 5, 5], False, 9.9350, 0.1313),
        ("nacl_pbe", [4, 4, 4], False, 13.3900, 0.0738),
    ],
)
def test_kappa_njc23(
    request: pytest.FixtureRequest,
    name: str,
    mesh: list[int],
    is_isotope: bool,
    ref_kappa_intra: float,
    ref_kappa_inter: float,
):
    """Test NJC23-RTA with the tetrahedron method.

    With these settings, kappa depends neither on the eigenvectors chosen in the
    degenerate subspaces nor on rounding errors of the frequencies.

    """
    ph3 = request.getfixturevalue(name)
    ph3.mesh_numbers = mesh
    ph3.init_phph_interaction(
        exclude_gamma_acoustic=True,
        is_symmetry_adapted=True,
        average_degenerate_weights=True,
    )
    ph3.run_thermal_conductivity(
        temperatures=[300],
        is_isotope=is_isotope,
        use_isotope_two_sided_weights=True,
        transport_type="NJC23",
    )
    _check_kappa(ph3, ref_kappa_intra, ref_kappa_inter)


@pytest.mark.parametrize(
    "name,sigma_cutoff,ref_kappa_intra,ref_kappa_inter",
    [
        ("si_pbesol", None, 110.4280, 0.5922),
        ("nacl_pbe", 3, 7.9064, 0.0937),
    ],
)
def test_kappa_njc23_with_sigma(
    request: pytest.FixtureRequest,
    name: str,
    sigma_cutoff: float | None,
    ref_kappa_intra: float,
    ref_kappa_inter: float,
):
    """Test NJC23-RTA with the smearing method."""
    ph3 = request.getfixturevalue(name)
    ph3.mesh_numbers = [9, 9, 9]
    ph3.sigmas = [0.1]
    ph3.sigma_cutoff = sigma_cutoff
    try:
        ph3.init_phph_interaction()
        ph3.run_thermal_conductivity(temperatures=[300], transport_type="NJC23")
    finally:
        ph3.sigmas = None
        ph3.sigma_cutoff = None
    _check_kappa(ph3, ref_kappa_intra, ref_kappa_inter)


def _check_kappa(ph3: Phono3py, ref_kappa_intra: float, ref_kappa_inter: float):
    """Compare kappa of a cubic crystal with the reference values."""
    tc = ph3.thermal_conductivity
    cubic = np.array([1, 1, 1, 0, 0, 0])
    np.testing.assert_allclose(
        tc.kappa_intra.ravel(), ref_kappa_intra * cubic, rtol=0, atol=0.01
    )
    np.testing.assert_allclose(
        tc.kappa_inter.ravel(), ref_kappa_inter * cubic, rtol=0, atol=0.001
    )
    np.testing.assert_allclose(
        tc.kappa, tc.kappa_intra + tc.kappa_inter, rtol=0, atol=1e-10
    )
