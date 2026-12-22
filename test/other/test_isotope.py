"""Tests for isotope scatterings."""

import numpy as np
import pytest
from phonopy.phonon.degeneracy import get_degenerate_ids
from phonopy.phonon.grid import BZGrid
from phonopy.structure.atoms import PhonopyAtoms
from phonopy.structure.symmetry import Symmetry

from phono3py import Phono3pyIsotope
from phono3py.other import isotope as isotope_module
from phono3py.other.isotope import Isotope, get_mass_variances
from phono3py.phonon.grid_phonons import GridPhonons, Phonons
from phono3py.phonon.solver import PhononData

si_pbesol_iso = [
    [
        9.29165496e-07,
        8.91095194e-07,
        1.59076880e-05,
        1.37564273e-03,
        1.22769818e-03,
        6.78849406e-04,
    ],
    [
        3.02404246e-05,
        1.58721060e-04,
        3.99215630e-04,
        1.03909232e-02,
        4.58409106e-03,
        2.89547273e-03,
    ],
]
si_pbesol_iso_sigma = [
    [
        1.57262391e-06,
        1.64031282e-06,
        2.02007165e-05,
        1.41999212e-03,
        1.26361419e-03,
        7.91243161e-04,
    ],
    [
        3.10266472e-05,
        1.53059329e-04,
        3.80963936e-04,
        1.05238031e-02,
        6.72552880e-03,
        3.21592329e-03,
    ],
]
si_pbesol_grg_iso = [
    [0.000140, 0.000162, 0.000524, 0.001383, 0.017868, 0.015051],
    [0.000228, 0.000379, 0.000203, 0.001178, 0.010589, 0.013985],
]
si_pbesol_grg_iso_sigma = [
    [0.000129, 0.000154, 0.000677, 0.001306, 0.011859, 0.010465],
    [0.000227, 0.000395, 0.000181, 0.001216, 0.010474, 0.012425],
]


def test_get_mass_variances_from_primitive(si_pbesol):
    """get_mass_variances returns correct shape and regression value from primitive."""
    mv = get_mass_variances(primitive=si_pbesol.phonon_primitive)
    num_atoms = len(si_pbesol.phonon_primitive)
    assert mv.shape == (num_atoms,)
    # Both Si atoms in primitive have the same variance
    np.testing.assert_allclose(mv[0], mv[-1])
    np.testing.assert_allclose(mv[0], 2.0070046e-04, rtol=1e-5)


def test_get_mass_variances_from_symbols():
    """get_mass_variances from symbols returns correct regression values."""
    mv_sym = get_mass_variances(symbols=["Si", "Si"])
    assert mv_sym.shape == (2,)
    assert mv_sym.dtype == np.double
    np.testing.assert_allclose(mv_sym, [2.0070046e-04, 2.0070046e-04], rtol=1e-5)


def test_get_mass_variances_custom_isotope_data():
    """get_mass_variances with custom isotope_data overrides default."""
    # Pure Si-28 (no isotope spread) should give variance ~0
    custom = {"Si": [(14, 28.0, 1.0)]}  # single isotope, variance = 0
    mv = get_mass_variances(symbols=["Si"], isotope_data=custom)
    np.testing.assert_allclose(mv, [0.0], atol=1e-10)


def test_get_mass_variances_labeled_symbols():
    """Labeled symbols such as B1 use the isotope data of the element."""
    mv_label = get_mass_variances(symbols=["B1", "N1", "B2", "N2"])
    mv_element = get_mass_variances(symbols=["B", "N", "B", "N"])
    np.testing.assert_allclose(mv_label, mv_element)

    cell = PhonopyAtoms(
        symbols=["B1", "N1", "B2", "N2"],
        cell=np.diag([3.0, 3.1, 3.2]),
        scaled_positions=[[0, 0, 0], [0.5, 0, 0], [0.5, 0.5, 0], [0, 0.5, 0]],
    )
    np.testing.assert_allclose(get_mass_variances(primitive=cell), mv_element)


def test_get_mass_variances_custom_isotope_data_labeled():
    """Custom isotope data given by label overrides that given by element."""
    pure = [(14, 28.0, 1.0)]
    mv_natural = get_mass_variances(symbols=["Si"])[0]
    mv = get_mass_variances(symbols=["Si1", "Si2"], isotope_data={"Si1": pure})
    np.testing.assert_allclose(mv, [0.0, mv_natural], atol=1e-10)
    mv = get_mass_variances(
        symbols=["Si1", "Si2"], isotope_data={"Si": pure, "Si2": [(14, 30.0, 1.0)]}
    )
    np.testing.assert_allclose(mv, [0.0, 0.0], atol=1e-10)


def test_get_mass_variances_no_args_raises():
    """get_mass_variances raises RuntimeError with no primitive or symbols."""
    with pytest.raises(RuntimeError):
        get_mass_variances()


@pytest.mark.parametrize("lang", ["C", "Rust"])
def test_Phono3pyIsotope(si_pbesol, lang):
    """Phono3pyIsotope with tetrahedron method."""
    si_pbesol.mesh_numbers = [21, 21, 21]
    iso = Phono3pyIsotope(
        si_pbesol.mesh_numbers,
        si_pbesol.phonon_primitive,
        symprec=si_pbesol.symmetry.tolerance,
        lang=lang,
        fc2=si_pbesol.fc2,
        supercell=si_pbesol.phonon_supercell,
        nac_params=si_pbesol.nac_params,
    )
    iso.run([23, 103])
    # print(iso.gamma[0])
    np.testing.assert_allclose(si_pbesol_iso, iso.gamma[0], atol=3e-4)


@pytest.mark.parametrize("lang", ["C", "Python", "Rust"])
def test_Phono3pyIsotope_with_sigma(si_pbesol, lang):
    """Phono3pyIsotope with smearing method."""
    si_pbesol.mesh_numbers = [21, 21, 21]
    iso = Phono3pyIsotope(
        si_pbesol.mesh_numbers,
        si_pbesol.phonon_primitive,
        sigmas=[
            0.1,
        ],
        symprec=si_pbesol.symmetry.tolerance,
        lang=lang,
        fc2=si_pbesol.fc2,
        supercell=si_pbesol.phonon_supercell,
        nac_params=si_pbesol.nac_params,
    )
    iso.run([23, 103])
    # print(iso.gamma[0])
    np.testing.assert_allclose(si_pbesol_iso_sigma, iso.gamma[0], atol=3e-4)


@pytest.mark.parametrize("lang", ["C", "Rust"])
def test_Phono3pyIsotope_grg(si_pbesol_grg, lang):
    """Phono3pyIsotope with tetrahedron method and GR-grid."""
    ph3 = si_pbesol_grg
    iso = Phono3pyIsotope(
        80,
        ph3.phonon_primitive,
        symprec=ph3.symmetry.tolerance,
        use_grg=True,
        lang=lang,
        fc2=ph3.fc2,
        supercell=ph3.phonon_supercell,
        nac_params=ph3.nac_params,
    )
    np.testing.assert_equal(
        iso.grid.grid_matrix, [[-15, 15, 15], [15, -15, 15], [15, 15, -15]]
    )
    iso.run([23, 103])
    np.testing.assert_allclose(si_pbesol_grg_iso, iso.gamma[0], atol=3e-3)


@pytest.mark.parametrize("lang", ["C", "Python", "Rust"])
def test_Phono3pyIsotope_grg_with_sigma(si_pbesol_grg, lang):
    """Phono3pyIsotope with smearing method and GR-grid."""
    ph3 = si_pbesol_grg
    iso = Phono3pyIsotope(
        80,
        ph3.phonon_primitive,
        sigmas=[
            0.1,
        ],
        symprec=ph3.symmetry.tolerance,
        use_grg=True,
        lang=lang,
        fc2=ph3.fc2,
        supercell=ph3.phonon_supercell,
        nac_params=ph3.nac_params,
    )
    iso.run([23, 103])
    np.testing.assert_equal(
        iso.grid.grid_matrix, [[-15, 15, 15], [15, -15, 15], [15, 15, -15]]
    )
    np.testing.assert_allclose(si_pbesol_grg_iso_sigma, iso.gamma[0], atol=3e-4)


def test_Phono3pyIsotope_exclude_gamma_acoustic(nacl_pbe):
    """Phono3pyIsotope sets the acoustic frequencies at Gamma to zero."""
    iso = Phono3pyIsotope(
        [7, 7, 7],
        nacl_pbe.phonon_primitive,
        symprec=nacl_pbe.symmetry.tolerance,
        exclude_gamma_acoustic=True,
        fc2=nacl_pbe.fc2,
        supercell=nacl_pbe.phonon_supercell,
        nac_params=nacl_pbe.nac_params,
    )
    iso.run([iso.grid.gp_Gamma, 1])
    np.testing.assert_array_equal(iso.frequencies[0, :3], 0)
    assert (iso.frequencies[0, 3:] > 1).all()


def test_Phono3pyIsotope_band_indices(si_pbesol):
    """Phono3pyIsotope runs with selected bands."""
    gammas = []
    for band_indices in (None, [1, 4]):
        iso = Phono3pyIsotope(
            [7, 7, 7],
            si_pbesol.phonon_primitive,
            band_indices=band_indices,
            symprec=si_pbesol.symmetry.tolerance,
            fc2=si_pbesol.fc2,
            supercell=si_pbesol.phonon_supercell,
        )
        iso.run([1, 10])
        gammas.append(iso.gamma)
    np.testing.assert_allclose(gammas[1], gammas[0][:, :, [1, 4]], rtol=1e-10)


def test_Phono3pyIsotope_symmetrize_tetrahedra(aln_lda):
    """Phono3pyIsotope passes symmetrize_tetrahedra to Isotope."""
    gammas = []
    for symmetrize_tetrahedra in (False, True):
        iso = Phono3pyIsotope(
            [6, 6, 4],
            aln_lda.phonon_primitive,
            symprec=aln_lda.symmetry.tolerance,
            symmetrize_tetrahedra=symmetrize_tetrahedra,
            fc2=aln_lda.fc2,
            supercell=aln_lda.phonon_supercell,
            nac_params=aln_lda.nac_params,
        )
        iso.run([1])
        gammas.append(iso.gamma[0])
    assert abs(gammas[0] - gammas[1]).max() > 1e-6


@pytest.mark.parametrize(
    "ph3_name,mesh,use_grg,symmetrize_tetrahedra",
    [
        ("si_pbesol", [7, 7, 7], False, False),
        ("si_pbesol_grg", 20, True, False),
        ("aln_lda", [4, 4, 2], False, True),
    ],
)
@pytest.mark.parametrize("use_two_sided_weights", [False, True])
def test_Isotope_python_matches_rust(
    request, ph3_name, mesh, use_grg, symmetrize_tetrahedra, use_two_sided_weights
):
    """The pure-Python tetrahedron path gives the gamma of the Rust path.

    The Python path is the prototype of the Rust one, and it is slow, so it is
    checked against Rust on a small mesh rather than against the references.

    Both paths get the same phonons. The frequency points are the frequencies
    at the grid point itself, which vertices of symmetrically equivalent points
    share, so phonons solved separately, apart by 1e-7, move the weights.

    """
    ph3 = request.getfixturevalue(ph3_name)
    grid_phonons = _get_grid_phonons(ph3, mesh, use_grg=use_grg)
    gammas = {}
    for lang in ("Rust", "Python"):
        iso = Isotope(
            mesh,
            ph3.phonon_primitive,
            bz_grid=grid_phonons.bz_grid,
            symprec=ph3.symmetry.tolerance,
            symmetrize_tetrahedra=symmetrize_tetrahedra,
            use_two_sided_weights=use_two_sided_weights,
            lang=lang,
            phonons=grid_phonons.phonons,
        )
        for grid_point in (1, 10):
            iso.set_grid_point(grid_point)
            iso.run()
            gammas[lang, grid_point] = iso.gamma
    for grid_point in (1, 10):
        np.testing.assert_allclose(
            gammas["Python", grid_point],
            gammas["Rust", grid_point],
            rtol=1e-10,
            atol=1e-16,
        )


def _get_grid_phonons(ph3, mesh, use_grg=False, exclude_gamma_acoustic=False):
    primitive = ph3.phonon_primitive
    bz_grid = BZGrid(
        mesh,
        lattice=primitive.cell,
        symmetry_dataset=Symmetry(primitive, ph3.symmetry.tolerance).dataset,
        use_grg=use_grg,
    )
    return GridPhonons(
        ph3.fc2,
        ph3.phonon_supercell,
        primitive,
        bz_grid,
        nac_params=ph3.nac_params,
        exclude_gamma_acoustic=exclude_gamma_acoustic,
    )


def _copy_phonons(phonons):
    return Phonons(
        frequencies=phonons.frequencies.copy(),
        eigenvectors=phonons.eigenvectors.copy(),
        degenerate_ids=phonons.degenerate_ids.copy(),
    )


def test_Isotope_given_phonons(si_pbesol):
    """The given phonons are used without copying and without solving."""
    iso_ref = _run_isotope(si_pbesol, "Rust", False, 10)
    ref = iso_ref.phonons
    phonons = Phonons(
        frequencies=ref.frequencies * 2,
        eigenvectors=ref.eigenvectors.copy(),
        degenerate_ids=ref.degenerate_ids.copy(),
    )
    iso = _run_isotope(si_pbesol, "Rust", False, 10, phonons=phonons)
    assert iso.phonons is phonons
    # The scattering rate is omega^2 times the DOS, which is halved.
    np.testing.assert_allclose(iso.gamma, iso_ref.gamma * 2, rtol=1e-8, atol=1e-14)


def test_Isotope_phonons_with_wrong_parameters(si_pbesol):
    """The grid is required, and parameters of GridPhonons are not accepted."""
    grid_phonons = _get_grid_phonons(si_pbesol, [4, 4, 4])
    args = ([4, 4, 4], si_pbesol.phonon_primitive)
    kwargs = {"phonons": grid_phonons.phonons}
    with pytest.raises(ValueError, match="bz_grid"):
        Isotope(*args, **kwargs)
    kwargs["bz_grid"] = grid_phonons.bz_grid
    Isotope(*args, **kwargs)
    # REMOVE-AT-V5
    for wrong in ({"frequency_factor_to_THz": 1.0}, {"exclude_gamma_acoustic": True}):
        with pytest.raises(ValueError, match="GridPhonons"):
            Isotope(*args, **kwargs, **wrong)


def test_Isotope_phonons_with_nac(nacl_pbe):
    """Phonons with NAC along a q-direction change gamma only at Gamma."""
    grid_phonons = _get_grid_phonons(nacl_pbe, [7, 7, 7])
    bz_grid = grid_phonons.bz_grid
    gammas = []
    for phonons in (
        grid_phonons.phonons,
        grid_phonons.copy_with_nac([1, 0, 0]).phonons,
    ):
        iso = Isotope(
            [7, 7, 7], nacl_pbe.phonon_primitive, bz_grid=bz_grid, phonons=phonons
        )
        iso.set_grid_point(bz_grid.gp_Gamma)
        iso.run()
        gammas.append(iso.gamma)
    assert abs(gammas[0][5] - gammas[1][5]) > 1e-5


def test_Phono3pyIsotope_without_phonons(si_pbesol):
    """RuntimeError is raised when fc2 is not given."""
    iso = Phono3pyIsotope([4, 4, 4], si_pbesol.phonon_primitive)
    assert iso.dynamical_matrix is None
    with pytest.raises(RuntimeError, match="fc2 was not given"):
        iso.run([1])
    for kwargs in (
        {"fc2": si_pbesol.fc2},
        {"supercell": si_pbesol.phonon_supercell},
    ):
        with pytest.raises(ValueError, match="given together"):
            Phono3pyIsotope([4, 4, 4], si_pbesol.phonon_primitive, **kwargs)


# REMOVE-AT-V5
def test_Phono3pyIsotope_init_dynamical_matrix_deprecated(nacl_pbe):
    """init_dynamical_matrix gives the same result as the parameters."""
    args = ([5, 5, 5], nacl_pbe.phonon_primitive)
    kwargs = {"nac_params": nacl_pbe.nac_params, "frequency_scale_factor": 1.1}
    fc2, supercell = nacl_pbe.fc2, nacl_pbe.phonon_supercell
    iso = Phono3pyIsotope(*args, fc2=fc2, supercell=supercell, **kwargs)
    iso_old = Phono3pyIsotope(*args)
    with pytest.warns(DeprecationWarning, match="init_dynamical_matrix"):
        iso_old.init_dynamical_matrix(
            fc2, supercell, nacl_pbe.phonon_primitive, **kwargs
        )
    for _iso in (iso, iso_old):
        _iso.run([1, 7])
    np.testing.assert_array_equal(iso.frequencies, iso_old.frequencies)
    np.testing.assert_array_equal(iso.gamma, iso_old.gamma)


# REMOVE-AT-V5
def test_Phono3pyIsotope_set_sigma_deprecated(si_pbesol):
    """set_sigma emits a warning and has no effect."""
    iso = Phono3pyIsotope(
        [4, 4, 4],
        si_pbesol.phonon_primitive,
        fc2=si_pbesol.fc2,
        supercell=si_pbesol.phonon_supercell,
    )
    iso.run([1])
    gamma = iso.gamma
    with pytest.warns(DeprecationWarning, match="set_sigma"):
        iso.set_sigma(0.1)
    iso.run([1])
    np.testing.assert_array_equal(iso.gamma, gamma)


# REMOVE-AT-V5
@pytest.mark.filterwarnings("ignore:Isotope:DeprecationWarning")
def test_Isotope_set_phonons_exclude_gamma_acoustic(si_pbesol):
    """The acoustic modes at Gamma are set to zero, not in the given arrays."""
    phonons = _copy_phonons(_run_isotope(si_pbesol, "Rust", False, 10).phonons)
    iso = Isotope(
        [6, 6, 6],
        si_pbesol.phonon_primitive,
        symprec=si_pbesol.symmetry.tolerance,
        exclude_gamma_acoustic=True,
    )
    gp_Gamma = iso.bz_grid.gp_Gamma
    phonons.frequencies[gp_Gamma, :3] = [0.1, 0.2, 0.3]
    phonons.degenerate_ids[gp_Gamma, :3] = [0, 1, 2]
    iso.set_phonons(phonons)
    np.testing.assert_array_equal(iso.phonons.frequencies[gp_Gamma, :3], 0)
    np.testing.assert_array_equal(iso.phonons.degenerate_ids[gp_Gamma, :3], 0)
    assert iso.phonons.eigenvectors is phonons.eigenvectors
    np.testing.assert_array_equal(phonons.frequencies[gp_Gamma, :3], [0.1, 0.2, 0.3])
    np.testing.assert_array_equal(phonons.degenerate_ids[gp_Gamma, :3], [0, 1, 2])


def test_Isotope_without_phonons(si_pbesol):
    """RuntimeError is raised when phonons can not be obtained."""
    iso = Isotope(
        [6, 6, 6], si_pbesol.phonon_primitive, symprec=si_pbesol.symmetry.tolerance
    )
    assert iso.phonons is None
    iso.set_grid_point(10)
    with pytest.raises(RuntimeError, match="not given"):
        iso.run()


# REMOVE-AT-V5
@pytest.mark.filterwarnings("ignore:Isotope:DeprecationWarning")
def test_Isotope_init_dynamical_matrix_twice(si_pbesol):
    """Phonons are solved again. Scaling fc2 by 4 doubles the frequencies."""
    iso = Isotope(
        [6, 6, 6], si_pbesol.phonon_primitive, symprec=si_pbesol.symmetry.tolerance
    )
    freqs = []
    for scale in (1, 4):
        iso.init_dynamical_matrix(
            si_pbesol.fc2 * scale,
            si_pbesol.phonon_supercell,
            si_pbesol.phonon_primitive,
        )
        freqs.append(iso.phonons.frequencies[10])
    np.testing.assert_allclose(freqs[1], freqs[0] * 2, rtol=1e-10)


# REMOVE-AT-V5
@pytest.mark.filterwarnings("ignore:Isotope:DeprecationWarning")
def test_Isotope_nac_q_direction(nacl_pbe):
    """NAC along the q-direction is used only when Gamma is the grid point.

    The phonons property is always without NAC at Gamma.

    """
    iso = Isotope(
        [7, 7, 7], nacl_pbe.phonon_primitive, symprec=nacl_pbe.symmetry.tolerance
    )
    iso.init_dynamical_matrix(
        nacl_pbe.fc2,
        nacl_pbe.phonon_supercell,
        nacl_pbe.phonon_primitive,
        nac_params=nacl_pbe.nac_params,
    )
    gp_Gamma = iso.bz_grid.gp_Gamma
    frequencies = iso.phonons.frequencies.copy()
    eigenvectors = iso.phonons.eigenvectors.copy()
    np.testing.assert_allclose(frequencies[gp_Gamma, 3:], 4.59488262, atol=1e-6)
    gammas = {}
    for nac_q_direction in (None, [1, 0, 0]):
        iso.set_nac__qdirection(nac_q_direction)
        for grid_point in (gp_Gamma, 1):
            iso.set_grid_point(grid_point)
            iso.run()
            gammas[nac_q_direction is None, grid_point] = iso.gamma.copy()
            np.testing.assert_array_equal(iso.phonons.frequencies, frequencies)
            np.testing.assert_array_equal(iso.phonons.eigenvectors, eigenvectors)
    assert abs(gammas[True, gp_Gamma][5] - gammas[False, gp_Gamma][5]) > 1e-5
    np.testing.assert_array_equal(gammas[True, 1], gammas[False, 1])


# REMOVE-AT-V5
def test_Isotope_get_phonons_and_set_phonons_deprecated(si_pbesol):
    """The methods to get and set phonons are deprecated but still work."""
    iso = _run_isotope(si_pbesol, "Rust", False, 10)
    with pytest.warns(DeprecationWarning, match="get_phonons"):
        frequencies, eigenvectors, phonon_done = iso.get_phonons()
    assert frequencies is iso.phonons.frequencies

    iso_old = Isotope(
        [6, 6, 6],
        si_pbesol.phonon_primitive,
        symprec=si_pbesol.symmetry.tolerance,
        exclude_gamma_acoustic=True,
    )
    with pytest.warns(DeprecationWarning, match="init_dynamical_matrix"):
        iso_old.init_dynamical_matrix(
            si_pbesol.fc2,
            si_pbesol.phonon_supercell,
            si_pbesol.phonon_primitive,
            nac_params=si_pbesol.nac_params,
        )
    with pytest.warns(DeprecationWarning, match="set_nac__qdirection"):
        iso_old.set_nac__qdirection([1, 0, 0])
    iso_old.set_grid_point(10)
    iso_old.run()
    np.testing.assert_allclose(iso_old.gamma, iso.gamma, rtol=1e-10, atol=1e-16)
    with pytest.warns(DeprecationWarning, match="set_phonons"):
        iso_old.set_phonons(frequencies.copy(), eigenvectors.copy(), phonon_done.copy())
    iso_old.set_grid_point(10)
    iso_old.run()
    np.testing.assert_allclose(iso_old.gamma, iso.gamma, rtol=1e-10, atol=1e-16)
    with pytest.warns(DeprecationWarning), pytest.raises(TypeError):
        iso_old.set_phonons(frequencies)
    with pytest.warns(DeprecationWarning, match="set_phonons"):
        iso_old.set_phonons(iso.phonons, dm=iso_old.dynamical_matrix)
    assert iso_old.phonons.eigenvectors is iso.phonons.eigenvectors

    phonon_data = PhononData(
        frequencies=frequencies,
        eigenvectors=eigenvectors,
        phonon_done=phonon_done,
        degenerate_ids=iso.phonons.degenerate_ids,
    )
    with pytest.warns(DeprecationWarning, match="set_phonons"):
        iso_old.set_phonons(phonon_data)
    iso_old.run()
    np.testing.assert_allclose(iso_old.gamma, iso.gamma, rtol=1e-10, atol=1e-16)
    phonon_done[3] = 0
    with (
        pytest.warns(DeprecationWarning),
        pytest.raises(ValueError, match="all grid points"),
    ):
        iso_old.set_phonons(phonon_data)


def _rotate_degenerate_eigenvectors(frequencies, eigenvectors, seed=0):
    """Mix eigenvectors randomly within each degenerate set of bands."""
    rng = np.random.default_rng(seed)
    rotated = eigenvectors.copy()
    for gp, freqs in enumerate(frequencies):
        ids = get_degenerate_ids(freqs[None, :])[0]
        for start in np.unique(ids):
            bands = np.flatnonzero(ids == start)
            n = len(bands)
            if n == 1:
                continue
            q, _ = np.linalg.qr(rng.normal(size=(n, n)) + 1j * rng.normal(size=(n, n)))
            rotated[gp][:, bands] = eigenvectors[gp][:, bands] @ q
    return rotated


def _run_isotope(
    ph3,
    lang,
    average_degenerate_weights,
    grid_point,
    phonons=None,
    use_two_sided_weights=False,
):
    grid_phonons = _get_grid_phonons(ph3, [6, 6, 6], exclude_gamma_acoustic=True)
    if phonons is None:
        phonons = grid_phonons.phonons
    iso = Isotope(
        [6, 6, 6],
        ph3.phonon_primitive,
        bz_grid=grid_phonons.bz_grid,
        symprec=ph3.symmetry.tolerance,
        average_degenerate_weights=average_degenerate_weights,
        use_two_sided_weights=use_two_sided_weights,
        lang=lang,
        phonons=phonons,
    )
    iso.set_grid_point(grid_point)
    iso.run()
    return iso


@pytest.mark.parametrize("lang", ["Rust", "Python"])
def test_Isotope_average_degenerate_weights(si_pbesol, lang):
    """Averaged isotope gamma does not depend on degenerate eigenvectors."""
    for grid_point in (1, 10, 0):
        iso = _run_isotope(si_pbesol, "Rust", True, grid_point)
        phonons = iso.phonons
        rotated = Phonons(
            frequencies=phonons.frequencies,
            eigenvectors=_rotate_degenerate_eigenvectors(
                phonons.frequencies, phonons.eigenvectors
            ),
            degenerate_ids=phonons.degenerate_ids,
        )
        iso_ave = _run_isotope(si_pbesol, lang, True, grid_point, rotated)
        np.testing.assert_allclose(iso_ave.gamma, iso.gamma, rtol=1e-8, atol=1e-14)


@pytest.mark.parametrize("lang", ["Rust", "Python"])
def test_Isotope_gamma_averaged_by_degeneracy(si_pbesol, lang):
    """Gamma is equal among degenerate bands without averaged weights.

    Without average_degenerate_weights, the degenerate bands at q' get
    different integration weights, and gamma is averaged over each degenerate
    set at the given grid point afterwards.

    """
    num_sets = 0
    for grid_point in (1, 10):
        iso = _run_isotope(si_pbesol, lang, False, grid_point)
        ids = iso.phonons.degenerate_ids[grid_point]
        for start in np.unique(ids):
            bands = np.flatnonzero(ids == start)
            if len(bands) == 1:
                continue
            num_sets += 1
            np.testing.assert_allclose(
                iso.gamma[bands], iso.gamma[bands[0]], rtol=1e-10
            )
    assert num_sets > 0


@pytest.mark.parametrize("average_degenerate_weights", [False, True])
@pytest.mark.parametrize("grid_point", [0, 1, 10])
@pytest.mark.parametrize("band_indices", [[1, 4], [3], [0, 1, 2]])
def test_Isotope_average_degenerate_weights_band_indices(
    si_pbesol, grid_point, band_indices, average_degenerate_weights
):
    """Band indices select the averaged gamma of all bands.

    Depending on the grid point, band_indices include degenerate bands or not.

    """
    grid_phonons = _get_grid_phonons(si_pbesol, [6, 6, 6], exclude_gamma_acoustic=True)
    gammas = []
    for bi in (None, band_indices):
        iso = Isotope(
            [6, 6, 6],
            si_pbesol.phonon_primitive,
            symprec=si_pbesol.symmetry.tolerance,
            band_indices=bi,
            bz_grid=grid_phonons.bz_grid,
            average_degenerate_weights=average_degenerate_weights,
            phonons=grid_phonons.phonons,
        )
        iso.set_grid_point(grid_point)
        iso.run()
        gammas.append(iso.gamma)
    np.testing.assert_allclose(gammas[1], gammas[0][band_indices], rtol=1e-10)


def test_Isotope_average_degenerate_weights_changes_gamma(si_pbesol):
    """Averaging changes gamma where degenerate bands have different weights."""
    gamma = [_run_isotope(si_pbesol, "Rust", ave, 10).gamma for ave in (False, True)]
    assert abs(gamma[0] - gamma[1]).max() > 1e-8


@pytest.mark.parametrize("average_degenerate_weights", [False, True])
def test_Isotope_two_sided_weights(si_pbesol, monkeypatch, average_degenerate_weights):
    """With use_two_sided_weights, gamma does not depend on rounding errors.

    The frequency points equal vertex frequencies of the tetrahedra up to
    rounding errors of about 1e-14 THz. Frequency points shifted by -1e-13
    and +1e-13 THz, larger than these errors, fall on either side of these
    vertices. In Si, without use_two_sided_weights, gamma on both sides
    agree, and the unshifted frequency points give gamma different from them
    by more than 1% of the largest gamma.

    """
    get_integration_weights = isotope_module.get_integration_weights
    for use_two_sided_weights in (False, True):
        gammas = []
        for shift in (0.0, -1e-13, 1e-13):
            monkeypatch.setattr(
                isotope_module,
                "get_integration_weights",
                lambda freq_points, *args, shift=shift, **kwargs: (
                    get_integration_weights(freq_points + shift, *args, **kwargs)
                ),
            )
            gammas.append(
                np.array(
                    [
                        _run_isotope(
                            si_pbesol,
                            "Rust",
                            average_degenerate_weights,
                            gp,
                            use_two_sided_weights=use_two_sided_weights,
                        ).gamma
                        for gp in (1, 10)
                    ]
                )
            )
        gamma, gamma_below, gamma_above = gammas
        if use_two_sided_weights:
            for gamma_shifted in (gamma_below, gamma_above):
                np.testing.assert_allclose(gamma_shifted, gamma, rtol=1e-6, atol=1e-12)
        else:
            np.testing.assert_allclose(
                gamma_below, gamma_above, atol=1e-6 * gamma.max()
            )
            assert abs(gamma_above - gamma).max() > 1e-2 * gamma.max()
