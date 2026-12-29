"""Test for Conductivity_RTA.py."""

import pathlib

import numpy as np
import pytest

from phono3py import Phono3py
from phono3py.phonon3.imag_self_energy import ImagSelfEnergy
from phono3py.phonon3.triplets import compute_integration_weights

# With these settings, kappa depends neither on the eigenvectors chosen in the
# degenerate subspaces nor on rounding errors of the frequencies.
V5_SETTINGS = {
    "exclude_gamma_acoustic": True,
    "is_symmetry_adapted": True,
    "average_degenerate_weights": True,
    "use_isotope_two_sided_weights": True,
}


@pytest.mark.parametrize(
    "name,mesh,is_isotope,ref_kappa",
    [
        ("si_pbesol", [5, 5, 5], False, [64.5419, 64.5419, 64.5419]),
        ("si_pbesol", [4, 4, 4], False, [38.3124, 38.3124, 38.3124]),
        ("si_pbesol", [5, 5, 5], True, [58.9818, 58.9818, 58.9818]),
        ("si_pbesol", [4, 4, 4], True, [31.8406, 31.8406, 31.8406]),
        ("nacl_pbe", [5, 5, 5], False, [9.8952, 9.8952, 9.8952]),
        ("nacl_pbe", [4, 4, 4], False, [13.3410, 13.3410, 13.3410]),
        ("nacl_pbe", [5, 5, 5], True, [8.8615, 8.8615, 8.8615]),
        ("nacl_pbe", [4, 4, 4], True, [11.5602, 11.5602, 11.5602]),
        ("mgo_222rd_444rd_symfc", [5, 5, 5], False, [82.7681, 82.7681, 82.7681]),
        ("mgo_222rd_444rd_symfc", [4, 4, 4], False, [106.6323, 106.6323, 106.6323]),
        ("mgo_222rd_444rd_symfc", [5, 5, 5], True, [57.9770, 57.9770, 57.9770]),
        ("mgo_222rd_444rd_symfc", [4, 4, 4], True, [48.0134, 48.0134, 48.0134]),
        ("aln_lda", [5, 5, 3], False, [174.1054, 174.1054, 185.1183]),
        ("aln_lda", [4, 4, 4], False, [118.3831, 118.3831, 243.1746]),
        ("aln_lda", [5, 5, 3], True, [173.7871, 173.7871, 184.8933]),
        ("aln_lda", [4, 4, 4], True, [118.2110, 118.2110, 242.9516]),
        ("si_pbesol_no_r0avg", [4, 4, 4], False, [38.3426, 38.3426, 38.3426]),
        ("nacl_pbe_no_r0avg", [4, 4, 4], False, [13.5237, 13.5237, 13.5237]),
        ("aln_lda_no_r0avg", [4, 4, 4], False, [118.0558, 118.0558, 227.9790]),
    ],
)
def test_kappa_RTA(
    request: pytest.FixtureRequest,
    name: str,
    mesh: list[int],
    is_isotope: bool,
    ref_kappa: list[float],
):
    """Test RTA with the tetrahedron method."""
    ph3 = request.getfixturevalue(name)
    kappa = _get_kappa(ph3, mesh, is_isotope=is_isotope, **V5_SETTINGS).ravel()
    np.testing.assert_allclose(kappa, ref_kappa + [0, 0, 0], atol=0.01)


@pytest.mark.parametrize(
    "name,mesh,sigma_cutoff,is_isotope,ref_kappa",
    [
        ("si_pbesol", [9, 9, 9], None, False, [109.999, 109.999, 109.999]),
        ("si_pbesol", [9, 9, 9], None, True, [96.368, 96.368, 96.368]),
        ("nacl_pbe", [9, 9, 9], 3, False, [7.895, 7.895, 7.895]),
        ("aln_lda", [7, 7, 5], 3, False, [217.598, 217.598, 230.099]),
    ],
)
def test_kappa_RTA_with_sigma(
    request: pytest.FixtureRequest,
    name: str,
    mesh: list[int],
    sigma_cutoff: float | None,
    is_isotope: bool,
    ref_kappa: list[float],
):
    """Test RTA with the smearing method."""
    ph3 = request.getfixturevalue(name)
    kappa = _get_kappa(
        ph3, mesh, sigma=0.1, sigma_cutoff=sigma_cutoff, is_isotope=is_isotope
    ).ravel()
    np.testing.assert_allclose(kappa, ref_kappa + [0, 0, 0], atol=0.01)


@pytest.mark.parametrize(
    "name,name_compact_fc,mesh,sigma",
    [
        ("si_pbesol", "si_pbesol_compact_fc", [4, 4, 4], None),
        ("si_pbesol", "si_pbesol_compact_fc", [9, 9, 9], 0.1),
        (
            "mgo_222rd_444rd_symfc",
            "mgo_222rd_444rd_symfc_compact_fc",
            [4, 4, 4],
            None,
        ),
    ],
)
def test_kappa_RTA_full_pp_and_compact_fc(
    request: pytest.FixtureRequest,
    name: str,
    name_compact_fc: str,
    mesh: list[int],
    sigma: float | None,
):
    """Kappa depends neither on is_full_pp nor on the shape of force constants."""
    kappas = [
        _get_kappa(
            request.getfixturevalue(fixture_name),
            mesh,
            sigma=sigma,
            is_full_pp=is_full_pp,
            **V5_SETTINGS,
        ).ravel()
        for fixture_name in (name, name_compact_fc)
        for is_full_pp in (False, True)
    ]
    for kappa in kappas[1:]:
        np.testing.assert_allclose(kappa, kappas[0], rtol=1e-8, atol=1e-8)


@pytest.mark.parametrize("is_enabled", [False, True])
def test_kappa_RTA_settings_of_isotope(
    si_pbesol: Phono3py, monkeypatch: pytest.MonkeyPatch, is_enabled: bool
):
    """Isotope scattering follows the settings made for ph-ph interaction."""
    import phono3py.conductivity.calculators as calculators

    isotope_kwargs = {}
    isotope_class = calculators.Isotope

    def _isotope(*args, **kwargs):
        isotope_kwargs.update(kwargs)
        return isotope_class(*args, **kwargs)

    monkeypatch.setattr(calculators, "Isotope", _isotope)
    _get_kappa(
        si_pbesol,
        [4, 4, 4],
        is_isotope=True,
        symmetrize_tetrahedra=is_enabled,
        **dict.fromkeys(V5_SETTINGS, is_enabled),
    )
    assert isotope_kwargs["average_degenerate_weights"] == is_enabled
    assert isotope_kwargs["use_two_sided_weights"] == is_enabled
    assert isotope_kwargs["symmetrize_tetrahedra"] == is_enabled
    phonons = si_pbesol.phph_interaction.phonons
    for attr in ("frequencies", "eigenvectors"):
        np.testing.assert_array_equal(
            getattr(isotope_kwargs["phonons"], attr), getattr(phonons, attr)
        )


def test_kappa_RTA_aln_symmetrize_tetrahedra(aln_lda: Phono3py):
    """Test RTA with symmetrized tetrahedra by AlN.

    The low-memory and the full-pp paths build the tetrahedra separately and
    give the same kappa, which differs from that without symmetrization.

    """
    kappa = {
        (symmetrize, is_full_pp): _get_kappa(
            aln_lda,
            [4, 4, 3],
            is_isotope=True,
            is_full_pp=is_full_pp,
            symmetrize_tetrahedra=symmetrize,
            **V5_SETTINGS,
        ).ravel()
        for symmetrize in (False, True)
        for is_full_pp in (False, True)
    }
    np.testing.assert_allclose(
        kappa[True, False], kappa[True, True], rtol=1e-8, atol=1e-8
    )
    assert abs(kappa[True, False] - kappa[False, False]).max() > 0.5


def test_kappa_RTA_si_nosym(si_pbesol: Phono3py, si_pbesol_nosym: Phono3py):
    """Test RTA without considering symmetry by Si.

    is_symmetry_adapted is not used, because it finds no degenerate modes
    without the symmetry operations.

    """
    si_pbesol_nosym.fc2 = si_pbesol.fc2
    si_pbesol_nosym.fc3 = si_pbesol.fc3
    kappa = _get_kappa(
        si_pbesol_nosym,
        [4, 4, 4],
        exclude_gamma_acoustic=True,
        average_degenerate_weights=True,
    ).ravel()
    ref_kappa = [37.9919, 38.4727, 38.8054, 0.3206, 0.1913, 0.2586]
    np.testing.assert_allclose(kappa, ref_kappa, atol=0.01)


def test_kappa_RTA_si_nomeshsym(si_pbesol: Phono3py, si_pbesol_nomeshsym: Phono3py):
    """Kappa does not change when triplets are not reduced by symmetry."""
    si_pbesol_nomeshsym.fc2 = si_pbesol.fc2
    si_pbesol_nomeshsym.fc3 = si_pbesol.fc3
    kappa_ref = _get_kappa(si_pbesol, [4, 4, 4], **V5_SETTINGS)
    kappa = _get_kappa(si_pbesol_nomeshsym, [4, 4, 4], **V5_SETTINGS)
    np.testing.assert_allclose(kappa, kappa_ref, rtol=1e-8, atol=1e-8)

    pp = si_pbesol_nomeshsym.phph_interaction
    pp.set_grid_point(1)
    assert len(pp.triplets_at_q.triplets) == 4**3


@pytest.mark.parametrize(
    "mesh,n,is_isotope,ref_kappa",
    [
        (20, 4, False, 93.9677),
        (15, 3, False, 74.1433),
        (20, 4, True, 81.7709),
        (15, 3, True, 64.9392),
    ],
)
def test_kappa_RTA_si_grg(
    si_pbesol_grg: Phono3py, mesh: int, n: int, is_isotope: bool, ref_kappa: float
):
    """Test RTA with GR-grid by Si.

    The grid matrix is n times the transformation matrix from the primitive cell
    to the conventional unit cell.

    """
    kappa = _get_kappa(si_pbesol_grg, mesh, is_isotope=is_isotope, **V5_SETTINGS)
    grid = si_pbesol_grg.grid
    np.testing.assert_equal(grid.grid_matrix, [[-n, n, n], [n, -n, n], [n, n, -n]])
    np.testing.assert_equal(grid.P @ grid.grid_matrix @ grid.Q, np.diag(grid.D_diag))
    np.testing.assert_allclose(kappa.ravel(), [ref_kappa] * 3 + [0, 0, 0], atol=0.01)


def test_kappa_RTA_si_grg_sigma_iso(si_pbesol_grg: Phono3py):
    """Test RTA with GR-grid, the smearing method and isotope scattering by Si."""
    kappa = _get_kappa(si_pbesol_grg, 20, sigma=0.1, is_isotope=True).ravel()
    np.testing.assert_allclose(kappa, [86.0762] * 3 + [0, 0, 0], atol=0.01)


def test_kappa_RTA_si_N_U(si_pbesol: Phono3py):
    """Test RTA with N and U scatterings by Si."""
    si_pbesol.mesh_numbers = [4, 4, 4]
    si_pbesol.init_phph_interaction(
        exclude_gamma_acoustic=True,
        is_symmetry_adapted=True,
        average_degenerate_weights=True,
    )
    si_pbesol.run_thermal_conductivity(temperatures=[300], is_N_U=True)
    gN, gU = si_pbesol.thermal_conductivity.get_gamma_N_U()

    gN_ref = [
        [0.00000000, 0.00000000, 0.00000000, 0.07684338, 0.07684338, 0.07684338],
        [0.00078864, 0.00078864, 0.00938351, 0.01956130, 0.04525756, 0.04525756],
        [0.00171338, 0.00171338, 0.01364035, 0.00201552, 0.03274010, 0.03274010],
        [0.00223918, 0.00223918, 0.00945436, 0.02792806, 0.02792806, 0.01843123],
        [0.00280650, 0.00333840, 0.02818436, 0.00354807, 0.02100581, 0.01357167],
        [0.00147000, 0.00365651, 0.01637131, 0.00687969, 0.02529295, 0.01119741],
        [0.00390412, 0.00390412, 0.00168253, 0.00168253, 0.01568382, 0.01568382],
        [0.00659152, 0.00659152, 0.04029370, 0.04029370, 0.02694135, 0.02694135],
    ]
    gU_ref = [
        [0.00000000, 0.00000000, 0.00000000, 0.00000000, 0.00000000, 0.00000000],
        [0.00015184, 0.00015184, 0.00075965, 0.00736940, 0.00114177, 0.00114177],
        [0.00022400, 0.00022400, 0.00072237, 0.00000112, 0.00022016, 0.00022016],
        [0.00079188, 0.00079188, 0.00106579, 0.00418717, 0.00418717, 0.00712761],
        [0.00221095, 0.00262655, 0.01918138, 0.00516012, 0.01266686, 0.00518809],
        [0.00146549, 0.00168407, 0.01585080, 0.00633302, 0.00591191, 0.00859717],
        [0.00310812, 0.00310812, 0.00036554, 0.00036554, 0.01132569, 0.01132569],
        [0.00000000, 0.00000000, 0.00000000, 0.00000000, 0.00000000, 0.00000000],
    ]
    np.testing.assert_allclose(gN[0, 0], gN_ref, rtol=0, atol=1e-6)
    np.testing.assert_allclose(gU[0, 0], gU_ref, rtol=0, atol=1e-6)


def test_kappa_RTA_si_read_gamma_ave_pp(
    si_pbesol: Phono3py, tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
):
    """Test RTA with averaged ph-ph interaction read with gamma by Si.

    Gamma is recomputed with the averaged ph-ph interaction stored in
    kappa-m*.hdf5 by is_full_pp=True.

    """
    monkeypatch.chdir(tmp_path)
    ph3 = si_pbesol
    ph3.mesh_numbers = [4, 4, 4]
    ph3.init_phph_interaction()
    ph3.run_thermal_conductivity(temperatures=[300], is_full_pp=True, write_kappa=True)
    tc = ph3.thermal_conductivity
    gamma_full_pp = tc.gamma[0, 0].copy()
    ave_pp = tc.averaged_pp_interaction.copy()
    grid_points = tc.grid_points.copy()

    ph3.run_thermal_conductivity(temperatures=[300], read_gamma=True, use_ave_pp=True)
    gamma = ph3.thermal_conductivity.gamma[0, 0]

    gamma_ref = _get_gamma_with_ave_pp(ph3, grid_points, ave_pp, 300)
    assert not np.allclose(gamma_ref, gamma_full_pp, atol=1e-5)
    np.testing.assert_allclose(gamma, gamma_ref, atol=1e-8)


def test_kappa_RTA_si_ave_pp_without_ave_pp(si_pbesol: Phono3py):
    """Test that use_ave_pp without averaged ph-ph interaction fails."""
    ph3 = si_pbesol
    ph3.mesh_numbers = [4, 4, 4]
    ph3.init_phph_interaction()
    with pytest.raises(RuntimeError, match="Averaged ph-ph interaction"):
        ph3.run_thermal_conductivity(temperatures=[300], use_ave_pp=True)


def _get_gamma_with_ave_pp(
    ph3: Phono3py,
    grid_points: np.ndarray,
    ave_pp: np.ndarray,
    temperature: float,
) -> np.ndarray:
    """Return gamma at grid points computed with averaged ph-ph interaction."""
    pp = ph3.phph_interaction
    ise = ImagSelfEnergy(pp)
    gamma = np.zeros_like(ave_pp)
    for i, gp in enumerate(grid_points):
        ise.set_grid_point(gp)
        frequencies = pp.phonons.frequencies[gp]
        ise.integration_weights = compute_integration_weights(
            pp.triplets_at_q,
            pp.phonons,
            pp.bz_grid,
            frequencies,
            None,
            average_degenerate_weights=pp.average_degenerate_weights,
        )
        num_band = len(frequencies)
        shape = (len(pp.triplets_at_q.triplets), num_band, num_band, num_band)
        ise.interaction_strength = np.array(
            np.broadcast_to(ave_pp[i][:, None, None], shape)
        ) / np.prod(pp.mesh_numbers)
        ise.temperature = temperature
        ise.run()
        gamma[i] = ise.imag_self_energy
    return gamma


def _get_kappa(
    ph3: Phono3py,
    mesh: int | list[int],
    sigma: float | None = None,
    sigma_cutoff: float | None = None,
    is_isotope: bool = False,
    is_full_pp: bool = False,
    symmetrize_tetrahedra: bool = False,
    exclude_gamma_acoustic: bool = False,
    is_symmetry_adapted: bool = False,
    average_degenerate_weights: bool = False,
    use_isotope_two_sided_weights: bool = False,
) -> np.ndarray:
    """Return kappa at 300 K.

    ph3 is shared by the tests, so that sigma and sigma_cutoff are reset even
    when the calculation fails.

    """
    ph3.sigmas = None if sigma is None else [sigma]
    ph3.sigma_cutoff = sigma_cutoff
    try:
        ph3.mesh_numbers = mesh
        ph3.init_phph_interaction(
            symmetrize_tetrahedra=symmetrize_tetrahedra,
            exclude_gamma_acoustic=exclude_gamma_acoustic,
            is_symmetry_adapted=is_symmetry_adapted,
            average_degenerate_weights=average_degenerate_weights,
        )
        ph3.run_thermal_conductivity(
            temperatures=[300],
            is_isotope=is_isotope,
            use_isotope_two_sided_weights=use_isotope_two_sided_weights,
            is_full_pp=is_full_pp,
        )
        return ph3.thermal_conductivity.kappa
    finally:
        ph3.sigmas = None
        ph3.sigma_cutoff = None
