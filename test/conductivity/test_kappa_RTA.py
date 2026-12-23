"""Test for Conductivity_RTA.py."""

import itertools
import pathlib

import numpy as np
import pytest

from phono3py import Phono3py
from phono3py.phonon3.imag_self_energy import ImagSelfEnergy
from phono3py.phonon3.triplets import compute_integration_weights


@pytest.mark.parametrize(
    "is_full_pp,is_compact_fc",
    list(itertools.product([False, True], [False, True])),
)
def test_kappa_RTA_si(
    si_pbesol: Phono3py,
    si_pbesol_compact_fc: Phono3py,
    is_full_pp: bool,
    is_compact_fc: bool,
):
    """Test RTA by Si."""
    if is_compact_fc:
        ph3 = si_pbesol_compact_fc
    else:
        ph3 = si_pbesol
    if is_compact_fc:
        ref_kappa_RTA = [107.794, 107.794, 107.794, 0, 0, 0]
    else:
        ref_kappa_RTA = [107.694, 107.694, 107.694, 0, 0, 0]

    kappa = _get_kappa(ph3, [9, 9, 9], is_full_pp=is_full_pp).ravel()
    np.testing.assert_allclose(ref_kappa_RTA, kappa, atol=0.5)


def test_kappa_RTA_si_iso(si_pbesol: Phono3py):
    """Test RTA with isotope scattering by Si."""
    ref_kappa_RTA_iso = [97.296, 97.296, 97.296, 0, 0, 0]
    kappa = _get_kappa(si_pbesol, [9, 9, 9], is_isotope=True).ravel()
    np.testing.assert_allclose(ref_kappa_RTA_iso, kappa, atol=0.5)


@pytest.mark.parametrize("is_full_pp", [False, True])
def test_kappa_RTA_si_with_sigma(si_pbesol: Phono3py, is_full_pp: bool):
    """Test RTA with smearing method by Si."""
    ref_kappa_RTA_with_sigmas = [109.999, 109.999, 109.999, 0, 0, 0]
    si_pbesol.sigmas = [
        0.1,
    ]
    kappa = _get_kappa(si_pbesol, [9, 9, 9], is_full_pp=is_full_pp).ravel()
    np.testing.assert_allclose(ref_kappa_RTA_with_sigmas, kappa, atol=0.5)
    si_pbesol.sigmas = None


def test_kappa_RTA_si_with_sigma_iso(si_pbesol: Phono3py):
    """Test RTA with smearing method and isotope scattering by Si."""
    ref_kappa_RTA_with_sigmas_iso = [96.368, 96.368, 96.368, 0, 0, 0]
    si_pbesol.sigmas = [
        0.1,
    ]
    kappa = _get_kappa(si_pbesol, [9, 9, 9], is_isotope=True).ravel()
    np.testing.assert_allclose(ref_kappa_RTA_with_sigmas_iso, kappa, atol=0.5)
    si_pbesol.sigmas = None


def test_kappa_RTA_si_nosym(si_pbesol: Phono3py, si_pbesol_nosym: Phono3py):
    """Test RTA without considering symmetry by Si."""
    ref_kappa_RTA_si_nosym = [38.315, 38.616, 39.093, 0.221, 0.166, 0.284]
    si_pbesol_nosym.fc2 = si_pbesol.fc2
    si_pbesol_nosym.fc3 = si_pbesol.fc3
    kappa = _get_kappa(si_pbesol_nosym, [4, 4, 4]).reshape(-1, 3).sum(axis=1)
    kappa_ref = np.reshape(ref_kappa_RTA_si_nosym, (-1, 3)).sum(axis=1)
    np.testing.assert_allclose(kappa_ref / 3, kappa / 3, atol=0.5)


def test_kappa_RTA_si_nomeshsym(si_pbesol: Phono3py, si_pbesol_nomeshsym: Phono3py):
    """Test RTA without considering mesh symmetry by Si."""
    ref_kappa_RTA_si_nomeshsym = [81.147, 81.147, 81.147, 0.000, 0.000, 0.000]
    si_pbesol_nomeshsym.fc2 = si_pbesol.fc2
    si_pbesol_nomeshsym.fc3 = si_pbesol.fc3
    kappa = _get_kappa(si_pbesol_nomeshsym, [7, 7, 7]).ravel()
    np.testing.assert_allclose(ref_kappa_RTA_si_nomeshsym, kappa, atol=0.5)


def test_kappa_RTA_si_grg(si_pbesol_grg: Phono3py):
    """Test RTA by Si with GR-grid."""
    ref_kappa_RTA_grg = [110.891, 110.891, 110.891, 0, 0, 0]
    mesh = 30
    ph3 = si_pbesol_grg
    ph3.mesh_numbers = mesh
    ph3.init_phph_interaction()
    ph3.run_thermal_conductivity(
        temperatures=[
            300,
        ],
    )
    kappa = ph3.thermal_conductivity.kappa.ravel()
    np.testing.assert_equal(
        ph3.thermal_conductivity.bz_grid.grid_matrix,
        [[-6, 6, 6], [6, -6, 6], [6, 6, -6]],
    )
    np.testing.assert_equal(
        ph3.grid.grid_matrix,
        [[-6, 6, 6], [6, -6, 6], [6, 6, -6]],
    )
    A = ph3.grid.grid_matrix
    D_diag = ph3.grid.D_diag
    P = ph3.grid.P
    Q = ph3.grid.Q
    np.testing.assert_equal(np.dot(P, np.dot(A, Q)), np.diag(D_diag))

    np.testing.assert_allclose(ref_kappa_RTA_grg, kappa, atol=0.5)


def test_kappa_RTA_si_grg_iso(si_pbesol_grg: Phono3py):
    """Test RTA with isotope scattering by Si with GR-grid.."""
    ref_kappa_RTA_grg_iso = [103.609, 103.609, 103.609, 0, 0, 0]
    mesh = 30
    ph3 = si_pbesol_grg
    ph3.mesh_numbers = mesh
    ph3.init_phph_interaction()
    ph3.run_thermal_conductivity(
        temperatures=[
            300,
        ],
        is_isotope=True,
    )
    kappa = ph3.thermal_conductivity.kappa.ravel()
    np.testing.assert_allclose(ref_kappa_RTA_grg_iso, kappa, atol=0.5)
    np.testing.assert_equal(ph3.grid.grid_matrix, [[-6, 6, 6], [6, -6, 6], [6, 6, -6]])


def test_kappa_RTA_si_grg_sigma_iso(si_pbesol_grg: Phono3py):
    """Test RTA with isotope scattering by Si with GR-grid.."""
    ref_kappa_RTA_grg_sigma_iso = [107.264, 107.264, 107.264, 0, 0, 0]
    mesh = 30
    ph3 = si_pbesol_grg
    ph3.sigmas = [
        0.1,
    ]
    ph3.mesh_numbers = mesh
    ph3.init_phph_interaction()
    ph3.run_thermal_conductivity(
        temperatures=[
            300,
        ],
        is_isotope=True,
    )
    kappa = ph3.thermal_conductivity.kappa.ravel()
    np.testing.assert_allclose(ref_kappa_RTA_grg_sigma_iso, kappa, atol=0.5)
    ph3.sigmas = None


def test_kappa_RTA_si_N_U(si_pbesol):
    """Test RTA with N and U scatterings by Si."""
    ph3 = si_pbesol
    mesh = [4, 4, 4]
    is_N_U = True
    ph3.mesh_numbers = mesh
    ph3.init_phph_interaction()
    ph3.run_thermal_conductivity(
        temperatures=[
            300,
        ],
        is_N_U=is_N_U,
    )
    gN, gU = ph3.thermal_conductivity.get_gamma_N_U()
    # for line in gN.reshape(-1, 6):
    #     print("[", ",".join([f"{val:.8f}" for val in line]), "],")
    # for line in gU.reshape(-1, 6):
    #     print("[", ",".join([f"{val:.8f}" for val in line]), "],")

    gN_ref = [
        [0.00000000, 0.00000000, 0.00000000, 0.07898606, 0.07898606, 0.07898606],
        [0.00079647, 0.00079647, 0.00913611, 0.01911102, 0.04553001, 0.04553001],
        [0.00173868, 0.00173868, 0.01404937, 0.00201732, 0.03354033, 0.03354033],
        [0.00223616, 0.00223616, 0.01039331, 0.02860916, 0.02860916, 0.01987485],
        [0.00291788, 0.00356241, 0.02858543, 0.00367742, 0.02065990, 0.01533763],
        [0.00146333, 0.00343175, 0.01596851, 0.00626596, 0.02431620, 0.01091592],
        [0.00396766, 0.00396766, 0.00159161, 0.00159161, 0.01479018, 0.01479018],
        [0.00682740, 0.00682740, 0.03983399, 0.03983399, 0.02728522, 0.02728522],
    ]
    gU_ref = [
        [0.00000000, 0.00000000, 0.00000000, 0.00000000, 0.00000000, 0.00000000],
        [0.00015184, 0.00015184, 0.00075965, 0.00736940, 0.00114177, 0.00114177],
        [0.00022400, 0.00022400, 0.00072237, 0.00000112, 0.00022016, 0.00022016],
        [0.00079188, 0.00079188, 0.00106579, 0.00418717, 0.00418717, 0.00712761],
        [0.00219252, 0.00262840, 0.01927670, 0.00491388, 0.01254730, 0.00519414],
        [0.00146999, 0.00168024, 0.01596274, 0.00641979, 0.00597353, 0.00859841],
        [0.00307881, 0.00307881, 0.00036554, 0.00036554, 0.01176737, 0.01176737],
        [0.00000000, 0.00000000, 0.00000000, 0.00000000, 0.00000000, 0.00000000],
    ]

    np.testing.assert_allclose(np.sum(gN_ref, axis=1), gN[0, 0].sum(axis=1), atol=0.05)
    np.testing.assert_allclose(np.sum(gU_ref, axis=1), gU[0, 0].sum(axis=1), atol=0.05)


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


def test_kappa_RTA_nacl(nacl_pbe: Phono3py):
    """Test RTA by NaCl."""
    ref_kappa_RTA = [7.881, 7.881, 7.881, 0, 0, 0]
    kappa = _get_kappa(nacl_pbe, [9, 9, 9]).ravel()
    np.testing.assert_allclose(ref_kappa_RTA, kappa, atol=0.5)


def test_kappa_RTA_mgo(
    mgo_222rd_444rd_symfc: Phono3py, mgo_222rd_444rd_symfc_compact_fc: Phono3py
):
    """Test RTA by MgO cutoff 4."""
    for ph3 in (mgo_222rd_444rd_symfc, mgo_222rd_444rd_symfc_compact_fc):
        ref_kappa_RTA = [63.75, 63.75, 63.75, 0, 0, 0]
        kappa = _get_kappa(ph3, [11, 11, 11]).ravel()
        np.testing.assert_allclose(ref_kappa_RTA, kappa, atol=0.5)
        kappa = _get_kappa(ph3, [11, 11, 11], is_full_pp=True).ravel()
        np.testing.assert_allclose(ref_kappa_RTA, kappa, atol=0.5)


def test_kappa_RTA_nacl_with_sigma(nacl_pbe: Phono3py):
    """Test RTA with smearing method by NaCl."""
    ref_kappa_RTA_with_sigma = [7.895, 7.895, 7.895, 0, 0, 0]
    nacl_pbe.sigmas = [
        0.1,
    ]
    nacl_pbe.sigma_cutoff = 3
    kappa = _get_kappa(nacl_pbe, [9, 9, 9]).ravel()
    np.testing.assert_allclose(ref_kappa_RTA_with_sigma, kappa, atol=0.5)
    nacl_pbe.sigmas = None
    nacl_pbe.sigma_cutoff = None


def test_kappa_RTA_aln(aln_lda: Phono3py):
    """Test RTA by AlN."""
    ref_kappa_RTA = [206.379, 206.379, 219.786, 0, 0, 0]
    kappa = _get_kappa(aln_lda, [7, 7, 5]).ravel()
    np.testing.assert_allclose(ref_kappa_RTA, kappa, atol=0.5)


def test_kappa_RTA_si_exclude_gamma_acoustic(
    si_pbesol: Phono3py, monkeypatch: pytest.MonkeyPatch
):
    """Test RTA with the acoustic frequencies at Gamma set to zero by Si.

    The acoustic modes at Gamma are left out of the ph-ph scattering either way,
    so kappa without isotope scattering is unchanged. Isotope scattering follows
    the choice made for Interaction. With the default cutoff frequency of zero,
    it keeps the modes whose frequencies are exactly zero, which changes kappa
    slightly.

    """
    import phono3py.conductivity.calculators as calculators

    flags = []
    isotope_class = calculators.Isotope

    def _isotope(*args, **kwargs):
        gp_Gamma = kwargs["bz_grid"].gp_Gamma
        flags.append((kwargs["phonons"].frequencies[gp_Gamma, :3] == 0).all())
        return isotope_class(*args, **kwargs)

    monkeypatch.setattr(calculators, "Isotope", _isotope)
    kappa = _get_kappa(si_pbesol, [9, 9, 9], is_isotope=True).ravel()
    kappa_exclude = _get_kappa(
        si_pbesol, [9, 9, 9], is_isotope=True, exclude_gamma_acoustic=True
    ).ravel()
    assert flags == [False, True]
    frequencies = si_pbesol.thermal_conductivity.frequencies
    np.testing.assert_array_equal(frequencies[0, :3], 0)
    np.testing.assert_allclose(kappa_exclude, kappa, rtol=2e-4, atol=1e-6)

    kappa = _get_kappa(si_pbesol, [9, 9, 9]).ravel()
    kappa_exclude = _get_kappa(
        si_pbesol, [9, 9, 9], exclude_gamma_acoustic=True
    ).ravel()
    np.testing.assert_allclose(kappa_exclude, kappa, atol=1e-6)


def test_kappa_RTA_si_iso_average_degenerate_weights(
    si_pbesol: Phono3py, monkeypatch: pytest.MonkeyPatch
):
    """Test RTA with tetrahedron weights averaged over degenerate bands by Si.

    The helper _get_kappa passes average_degenerate_weights explicitly, so the
    other tests keep checking the choice without averaging. Isotope scattering
    follows the choice made for Interaction. The averaged kappa does not depend
    on the eigenvectors in the degenerate subspaces, so its tolerance is tighter
    than the others.

    """
    import phono3py.conductivity.calculators as calculators

    flags = []
    isotope_class = calculators.Isotope

    def _isotope(*args, **kwargs):
        flags.append(kwargs["average_degenerate_weights"])
        return isotope_class(*args, **kwargs)

    monkeypatch.setattr(calculators, "Isotope", _isotope)
    ref_kappa_RTA_iso = [97.296, 97.296, 97.296, 0, 0, 0]
    kappa = _get_kappa(si_pbesol, [9, 9, 9], is_isotope=True).ravel()
    np.testing.assert_allclose(ref_kappa_RTA_iso, kappa, atol=0.5)
    ref_kappa_RTA_iso_average = [96.895, 96.895, 96.895, 0, 0, 0]
    kappa_average = _get_kappa(
        si_pbesol, [9, 9, 9], is_isotope=True, average_degenerate_weights=True
    ).ravel()
    assert flags == [False, True]
    np.testing.assert_allclose(ref_kappa_RTA_iso_average, kappa_average, atol=0.1)


def test_kappa_RTA_aln_iso_average_degenerate_weights(aln_lda: Phono3py):
    """Test RTA with tetrahedron weights averaged over degenerate bands by AlN.

    The averaging raises kappa by about 0.1 in AlN. The kappa without averaging
    depends on the eigenvectors in the degenerate subspaces, so only the
    averaged kappa is compared with a tighter tolerance.

    """
    ref_kappa_RTA_iso = [206.019, 206.019, 219.522, 0, 0, 0]
    ref_kappa_RTA_iso_average = [206.122, 206.122, 219.594, 0, 0, 0]
    kappa = _get_kappa(aln_lda, [7, 7, 5], is_isotope=True).ravel()
    np.testing.assert_allclose(ref_kappa_RTA_iso, kappa, atol=0.5)
    kappa_average = _get_kappa(
        aln_lda, [7, 7, 5], is_isotope=True, average_degenerate_weights=True
    ).ravel()
    np.testing.assert_allclose(ref_kappa_RTA_iso_average, kappa_average, atol=0.1)


def test_kappa_RTA_si_iso_two_sided_weights(
    si_pbesol: Phono3py, monkeypatch: pytest.MonkeyPatch
):
    """Test RTA with isotope tetrahedron weights from both sides by Si.

    With the weights also averaged over degenerate bands, kappa depends
    neither on rounding errors nor on the eigenvectors in the degenerate
    subspaces. The two-sided weights lower kappa from 96.935 to 96.851.

    """
    import phono3py.conductivity.calculators as calculators

    flags = []
    isotope_class = calculators.Isotope

    def _isotope(*args, **kwargs):
        flags.append(kwargs["use_two_sided_weights"])
        return isotope_class(*args, **kwargs)

    monkeypatch.setattr(calculators, "Isotope", _isotope)
    ref_kappa_RTA_iso = [96.851, 96.851, 96.851, 0, 0, 0]
    kappa = _get_kappa(
        si_pbesol,
        [9, 9, 9],
        is_isotope=True,
        average_degenerate_weights=True,
        use_isotope_two_sided_weights=True,
    ).ravel()
    assert flags == [True]
    np.testing.assert_allclose(ref_kappa_RTA_iso, kappa, atol=0.05)


def test_kappa_RTA_aln_symmetrize_tetrahedra(
    aln_lda: Phono3py, monkeypatch: pytest.MonkeyPatch
):
    """Test RTA with symmetrized tetrahedra by AlN.

    The low-memory and the full-pp paths build the tetrahedra separately and
    give the same kappa, which differs from that without symmetrization.
    Isotope scattering follows the choice made for Interaction.

    """
    import phono3py.conductivity.calculators as calculators

    flags = []
    isotope_class = calculators.Isotope

    def _isotope(*args, **kwargs):
        flags.append(kwargs["symmetrize_tetrahedra"])
        return isotope_class(*args, **kwargs)

    monkeypatch.setattr(calculators, "Isotope", _isotope)
    kappa = {
        (symmetrize, is_full_pp): _get_kappa(
            aln_lda,
            [4, 4, 3],
            is_isotope=True,
            is_full_pp=is_full_pp,
            symmetrize_tetrahedra=symmetrize,
        ).ravel()
        for symmetrize in (False, True)
        for is_full_pp in (False, True)
    }
    assert flags == [False, False, True, True]
    np.testing.assert_allclose(kappa[True, False], kappa[True, True], rtol=1e-8)
    assert abs(kappa[True, False] - kappa[False, False]).max() > 0.5


def test_kappa_RTA_aln_with_sigma(aln_lda: Phono3py):
    """Test RTA with smearing method by AlN."""
    ref_kappa_RTA_with_sigmas = [217.598, 217.598, 230.099, 0, 0, 0]
    aln_lda.sigmas = [
        0.1,
    ]
    aln_lda.sigma_cutoff = 3
    kappa = _get_kappa(aln_lda, [7, 7, 5]).ravel()
    np.testing.assert_allclose(ref_kappa_RTA_with_sigmas, kappa, atol=0.5)
    aln_lda.sigmas = None
    aln_lda.sigma_cutoff = None


def test_kappa_RTA_si_no_r0avg(si_pbesol_no_r0avg: Phono3py):
    """Test RTA by Si with make_r0_average=False."""
    ref_kappa_RTA = [107.844, 107.844, 107.844, 0, 0, 0]
    kappa = _get_kappa(si_pbesol_no_r0avg, [9, 9, 9]).ravel()
    np.testing.assert_allclose(ref_kappa_RTA, kappa, atol=0.5)


def test_kappa_RTA_nacl_no_r0avg(nacl_pbe_no_r0avg: Phono3py):
    """Test RTA by NaCl with make_r0_average=False."""
    ref_kappa_RTA = [7.741, 7.741, 7.741, 0, 0, 0]
    kappa = _get_kappa(nacl_pbe_no_r0avg, [9, 9, 9]).ravel()
    np.testing.assert_allclose(ref_kappa_RTA, kappa, atol=0.5)


def test_kappa_RTA_aln_no_r0avg(aln_lda_no_r0avg: Phono3py):
    """Test RTA by AlN with make_r0_average=False."""
    ref_kappa_RTA = [203.278, 203.278, 212.965, 0, 0, 0]
    kappa = _get_kappa(aln_lda_no_r0avg, [7, 7, 5]).ravel()
    np.testing.assert_allclose(ref_kappa_RTA, kappa, atol=0.5)


def _get_kappa(
    ph3: Phono3py,
    mesh,
    is_isotope=False,
    is_full_pp=False,
    transport_type=None,
    symmetrize_tetrahedra=False,
    exclude_gamma_acoustic=False,
    average_degenerate_weights=False,
    use_isotope_two_sided_weights=False,
):
    ph3.mesh_numbers = mesh
    ph3.init_phph_interaction(
        symmetrize_tetrahedra=symmetrize_tetrahedra,
        exclude_gamma_acoustic=exclude_gamma_acoustic,
        average_degenerate_weights=average_degenerate_weights,
    )
    ph3.run_thermal_conductivity(
        temperatures=[
            300,
        ],
        is_isotope=is_isotope,
        use_isotope_two_sided_weights=use_isotope_two_sided_weights,
        is_full_pp=is_full_pp,
        transport_type=transport_type,
    )
    return ph3.thermal_conductivity.kappa
