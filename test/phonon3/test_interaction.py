"""Test Interaction class."""

from __future__ import annotations

import warnings
from collections.abc import Sequence
from typing import Literal

import numpy as np
import pytest
from phonopy.phonon.degeneracy import degenerate_sets
from phonopy.structure.cells import get_smallest_vectors

from phono3py import Phono3py
from phono3py._lang import have_c_ext
from phono3py.phonon.grid_phonons import GridPhonons
from phono3py.phonon.solver import zero_gamma_acoustic_frequencies
from phono3py.phonon3.interaction import Interaction

# REMOVE-AT-V5
requires_c_ext = pytest.mark.skipif(
    not have_c_ext(), reason="C extension phono3py._phono3py is not available"
)


@pytest.mark.parametrize(
    "lang",
    [
        pytest.param("C", marks=requires_c_ext),  # REMOVE-AT-V5
        "Python",
        "Rust",
    ],
)
def test_interaction_RTA_si(si_pbesol: Phono3py, lang: Literal["C", "Python", "Rust"]):
    """Test interaction_strength of Si."""
    ref_itr_RTA_Si = [
        4.522052e-08,
        4.896362e-08,
        4.614211e-08,
        4.744361e-08,
        4.832248e-08,
        4.698535e-08,
        4.597876e-08,
        4.645423e-08,
        4.659572e-08,
        4.730222e-08,
    ]
    itr = _get_irt(si_pbesol, [4, 4, 4], lang=lang)
    itr.set_grid_point(1)
    itr.run()
    # _show(itr)
    # (10, 6, 6, 6)
    np.testing.assert_allclose(
        itr.interaction_strength.sum(axis=(1, 2, 3)), ref_itr_RTA_Si, rtol=0, atol=1e-10
    )


def test_interaction_RTA_AlN(aln_lda: Phono3py):
    """Test interaction_strength of AlN."""
    ref_itr_RTA_AlN = [
        7.456796e-08,
        7.242121e-08,
        7.068141e-08,
        7.059521e-08,
        7.289497e-08,
        7.127172e-08,
        7.082734e-08,
        7.394367e-08,
        7.084351e-08,
        7.083299e-08,
        7.085792e-08,
        7.124150e-08,
        7.048386e-08,
        7.062840e-08,
        7.036795e-08,
        7.043995e-08,
        7.366440e-08,
        7.136803e-08,
        6.988469e-08,
        6.989518e-08,
        7.179516e-08,
        7.038043e-08,
        7.011416e-08,
        7.278196e-08,
        6.999028e-08,
        7.009615e-08,
        7.018236e-08,
        7.025054e-08,
        6.977425e-08,
        6.993095e-08,
        6.962119e-08,
        6.964423e-08,
        7.121739e-08,
        6.939940e-08,
        6.834705e-08,
        6.847351e-08,
        6.977063e-08,
        6.872065e-08,
        6.863218e-08,
        7.055696e-08,
        6.836064e-08,
        6.854052e-08,
        6.864199e-08,
        6.849059e-08,
        6.826958e-08,
        6.837379e-08,
        6.808307e-08,
        6.804480e-08,
        6.961289e-08,
        6.816170e-08,
        6.730028e-08,
        6.746055e-08,
        6.851460e-08,
        6.764892e-08,
        6.754060e-08,
        6.913662e-08,
        6.729303e-08,
        6.736722e-08,
        6.734663e-08,
        6.743441e-08,
        6.713107e-08,
        6.710084e-08,
        6.698233e-08,
        6.694871e-08,
    ]
    itr = _get_irt(aln_lda, [7, 7, 7])
    itr.set_grid_point(1)
    itr.run()
    _show(itr)
    np.testing.assert_allclose(
        itr.interaction_strength.sum(axis=(1, 2, 3)),
        ref_itr_RTA_AlN,
        rtol=0,
        atol=1e-10,
    )


# REMOVE-AT-V5
def test_interaction_get_phonons_deprecated(si_pbesol: Phono3py):
    """Test that get_phonons is deprecated and returns the phonons property."""
    itr = _get_irt(si_pbesol, [7, 7, 7])
    itr.set_grid_point(1)
    with pytest.warns(DeprecationWarning, match="get_phonons"):
        frequencies, eigenvectors, phonon_done = itr.get_phonons()
    assert itr.phonons is not None
    assert frequencies is itr.phonons.frequencies
    assert eigenvectors is itr.phonons.eigenvectors
    assert (phonon_done == 1).all()


def test_interaction_nac_direction_phonon_NaCl(nacl_pbe: Phono3py):
    """Test interaction_strength of NaCl with nac_q_direction."""
    itr = _get_irt(nacl_pbe, [7, 7, 7], nac_params=nacl_pbe.nac_params)
    itr_gamma = itr.get_interaction_at_gamma([1, 0, 0])
    itr_gamma.set_grid_point(0)
    frequencies = itr_gamma.phonons.frequencies
    np.testing.assert_allclose(
        frequencies[0], [0, 0, 0, 4.59488262, 4.59488262, 7.41183870], rtol=0, atol=1e-6
    )
    np.testing.assert_array_equal(
        itr_gamma.phonons.degenerate_ids[0], [0, 0, 0, 3, 3, 5]
    )
    np.testing.assert_array_equal(itr.phonons.degenerate_ids[0], [0, 0, 0, 3, 3, 3])


@pytest.mark.parametrize("is_mesh_symmetry", [True, False])
def test_interaction_at_gamma_triplets(nacl_pbe: Phono3py, is_mesh_symmetry: bool):
    """nac_q_direction lowers the symmetry used for the triplets at Gamma.

    The number of triplets increases when the mesh symmetry is used.

    """
    itr = _get_irt(
        nacl_pbe,
        [5, 5, 5],
        nac_params=nacl_pbe.nac_params,
        is_mesh_symmetry=is_mesh_symmetry,
    )
    num_triplets = []
    for nac_q_direction in (None, [1, 0, 0]):
        if nac_q_direction is not None:
            itr = itr.get_interaction_at_gamma(nac_q_direction)
        itr.set_grid_point(0)
        assert itr.triplets_at_q.weights.sum() == 125
        num_triplets.append(len(itr.triplets_at_q.triplets))
    if is_mesh_symmetry:
        assert num_triplets[0] < num_triplets[1] < 125
    else:
        assert num_triplets == [125, 125]


def test_interaction_at_gamma_does_not_change_original(nacl_pbe: Phono3py):
    """The calculation at Gamma with NAC does not change the original instance."""
    itr = _get_irt(nacl_pbe, [5, 5, 5], nac_params=nacl_pbe.nac_params)
    itr.set_grid_point(0)
    itr.run()
    freqs_ref = itr.phonons.frequencies.copy()
    eigvecs_ref = itr.phonons.eigenvectors.copy()
    triplets_ref = itr.triplets_at_q.triplets.copy()
    strength_ref = itr.interaction_strength.copy()

    itr_gamma = itr.get_interaction_at_gamma([1, 0, 0])
    assert itr_gamma.interaction_strength is None
    assert itr_gamma.triplets_at_q is None
    assert itr_gamma.fc3 is itr.fc3
    itr_gamma.set_grid_point(0)
    itr_gamma.run()
    assert abs(itr_gamma.phonons.eigenvectors[0] - eigvecs_ref[0]).max() > 0.1
    np.testing.assert_array_equal(itr_gamma.phonons.eigenvectors[1:], eigvecs_ref[1:])
    assert abs(itr_gamma.interaction_strength.sum() / strength_ref.sum() - 1) > 1e-2

    np.testing.assert_array_equal(itr.phonons.frequencies, freqs_ref)
    np.testing.assert_array_equal(itr.phonons.eigenvectors, eigvecs_ref)
    np.testing.assert_array_equal(itr.triplets_at_q.triplets, triplets_ref)
    np.testing.assert_array_equal(itr.interaction_strength, strength_ref)


def test_interaction_at_gamma_rejects_other_grid_points(nacl_pbe: Phono3py):
    """Only Gamma can be set in the instance for Gamma."""
    itr = _get_irt(nacl_pbe, [5, 5, 5], nac_params=nacl_pbe.nac_params)
    with pytest.raises(RuntimeError, match="only Gamma"):
        itr.get_interaction_at_gamma([1, 0, 0]).set_grid_point(1)


# REMOVE-AT-V5
def test_removed_nac_q_direction(si_pbesol: Phono3py):
    """The removed attribute and method raise an error naming the replacement."""
    itr = _get_irt(si_pbesol, [4, 4, 4], solve_dynamical_matrices=False)
    with pytest.raises(AttributeError, match="get_interaction_at_gamma"):
        itr.nac_q_direction = [1, 0, 0]
    with pytest.raises(AttributeError, match="get_interaction_at_gamma"):
        _ = itr.nac_q_direction
    with pytest.raises(AttributeError, match="get_interaction_at_gamma"):
        itr.run_phonon_solver_at_gamma(is_nac=True)


def test_zero_gamma_acoustic_frequencies():
    """The three smallest |nu| at Gamma are set to zero, not the most negative."""
    frequencies = np.array([[2e-7, -3.0, -1e-7, 3e-7, 5.0], [1e-7, 1.0, 2.0, 3.0, 4.0]])
    zero_gamma_acoustic_frequencies(frequencies, 0)
    np.testing.assert_array_equal(
        frequencies, [[0, -3.0, 0, 0, 5.0], [1e-7, 1.0, 2.0, 3.0, 4.0]]
    )


def test_interaction_exclude_gamma_acoustic_NaCl(nacl_pbe: Phono3py):
    """Test that the acoustic frequencies at Gamma are exactly zero.

    They are zero both in the phonons without NAC and in those with NAC.

    """
    itr = _get_irt(
        nacl_pbe, [7, 7, 7], nac_params=nacl_pbe.nac_params, exclude_gamma_acoustic=True
    )
    frequencies = itr.phonons.frequencies
    np.testing.assert_array_equal(frequencies[0, :3], 0)
    frequencies = itr.get_interaction_at_gamma([1, 0, 0]).phonons.frequencies
    np.testing.assert_array_equal(frequencies[0, :3], 0)
    np.testing.assert_allclose(
        frequencies[0, 3:], [4.59488262, 4.59488262, 7.41183870], rtol=0, atol=1e-6
    )


# REMOVE-AT-V5
def test_solve_by_rotation_deprecated(nacl_pbe: Phono3py):
    """The deprecated rotation solver warns and sets the phonons."""
    itr_ref = _get_irt(nacl_pbe, [4, 4, 4], nac_params=nacl_pbe.nac_params)

    for use_parameter in (False, True):
        itr = _get_irt(
            nacl_pbe,
            [4, 4, 4],
            nac_params=nacl_pbe.nac_params,
            solve_dynamical_matrices=False,
        )
        with pytest.warns(DeprecationWarning, match="v5.0") as record:
            if use_parameter:
                itr.run_phonon_solver(solve_by_rotation=True)
            else:
                itr.run_phonon_solver_with_eigvec_rotation()
        assert len(record) == 1
        np.testing.assert_allclose(
            itr.phonons.frequencies, itr_ref.phonons.frequencies, rtol=0, atol=1e-5
        )
        np.testing.assert_array_equal(
            itr.phonons.degenerate_ids, itr_ref.phonons.degenerate_ids
        )


def test_set_grid_point_discards_previous_results(si_pbesol: Phono3py):
    """Nothing calculated at the previous grid point is left."""
    itr = _get_irt(si_pbesol, [4, 4, 4])
    itr.set_grid_point(1)
    itr.run()
    itr.set_grid_point(2)
    assert itr.interaction_strength is None
    with pytest.raises(RuntimeError, match="Run Interaction.run"):
        _ = itr.averaged_interaction


# REMOVE-AT-V5
def test_get_triplets_at_q_deprecated(si_pbesol: Phono3py):
    """get_triplets_at_q and store_triplets_map are deprecated."""
    itr = _get_irt(si_pbesol, [4, 4, 4], lang="Rust")
    with pytest.warns(DeprecationWarning, match="store_triplets_map"):
        itr.set_grid_point(1, store_triplets_map=False)
    with pytest.warns(DeprecationWarning, match="Use the triplets_at_q attribute"):
        triplets, weights, triplets_map, q_map = itr.get_triplets_at_q()
    assert triplets is itr.triplets_at_q.triplets
    assert weights is itr.triplets_at_q.weights
    assert triplets_map is itr.triplets_at_q.triplets_map
    assert q_map is itr.triplets_at_q.q_map


# REMOVE-AT-V5
@pytest.mark.parametrize("value", [None, False, True])
def test_symmetrize_fc3q_deprecated(si_pbesol: Phono3py, value: bool | None):
    """The parameter warns at the caller when it is given, and not by default."""
    si_pbesol.mesh_numbers = [4, 4, 4]
    kwargs = {} if value is None else {"symmetrize_fc3q": value}

    def init_phph_interaction():
        si_pbesol.init_phph_interaction(**kwargs)
        return si_pbesol.phph_interaction

    def interaction():
        return Interaction(
            si_pbesol.primitive, si_pbesol.grid, si_pbesol.primitive_symmetry, **kwargs
        )

    try:
        for create in (init_phph_interaction, interaction):
            with warnings.catch_warnings(record=True) as record:
                warnings.simplefilter("always")
                itr = create()
            assert itr.symmetrize_fc3q is bool(value)
            messages = [w for w in record if "symmetrize_fc3q" in str(w.message)]
            assert all(w.category is DeprecationWarning for w in messages)
            at_caller = [w for w in messages if w.filename == __file__]
            assert len(at_caller) == (0 if value is None else 1)
            if value is None:
                assert not messages
    finally:
        si_pbesol.mesh_numbers = [4, 4, 4]


# REMOVE-AT-V5
def test_symmetrize_fc3q_ignores_g_zero(si_pbesol: Phono3py):
    """All elements are calculated, and zero_value_positions is None."""
    itr = _get_irt(si_pbesol, [4, 4, 4], symmetrize_fc3q=True, lang="Rust")
    itr.set_grid_point(1)
    itr.run()
    strength_ref = itr.interaction_strength.copy()
    itr.run(g_zero=np.ones(strength_ref.shape, dtype="byte", order="C"))
    np.testing.assert_array_equal(itr.interaction_strength, strength_ref)
    assert itr.zero_value_positions is None


# REMOVE-AT-V5
@requires_c_ext
def test_symmetrize_fc3q_not_supported_with_c(si_pbesol: Phono3py):
    """The C backend gives wrong values, and it is not allowed."""
    with pytest.raises(RuntimeError, match="symmetrize_fc3q is not supported"):
        _get_irt(si_pbesol, [4, 4, 4], symmetrize_fc3q=True, lang="C")


# REMOVE-AT-V5
def test_delete_interaction_strength_deprecated(si_pbesol: Phono3py):
    """The deprecated method warns and deletes the interaction strength."""
    itr = _get_irt(si_pbesol, [4, 4, 4])
    itr.set_grid_point(1)
    itr.run()
    assert itr.interaction_strength is not None
    with pytest.warns(DeprecationWarning, match="delete_interaction_strength"):
        itr.delete_interaction_strength()
    assert itr.interaction_strength is None


def test_degenerate_ids_si(si_pbesol: Phono3py):
    """Test that degenerate_ids gives the sets of phonopy's degenerate_sets.

    The sets are checked at every BZ-grid point.

    """
    itr = _get_irt(si_pbesol, [6, 6, 6])
    num_degenerate = 0
    for f, ids in zip(itr.phonons.frequencies, itr.phonons.degenerate_ids, strict=True):
        sets = [np.flatnonzero(ids == i).tolist() for i in np.unique(ids)]
        assert sets == degenerate_sets(f)
        num_degenerate += len(sets) < len(f)
    assert num_degenerate > 0


def test_get_all_shortest(aln_lda: Phono3py):
    """Test Interaction._get_all_shortest."""
    ph3 = aln_lda
    ph3.mesh_numbers = 30
    assert ph3.grid is not None
    itr = Interaction(
        ph3.primitive,
        ph3.grid,
        ph3.primitive_symmetry,
        cutoff_frequency=1e-5,
    )
    s_svecs, s_multi = get_smallest_vectors(
        ph3.supercell.cell,
        ph3.supercell.scaled_positions,
        ph3.supercell.scaled_positions,
        store_dense_svecs=True,
    )
    s_lattice = ph3.supercell.cell
    p_lattice = itr.primitive.cell
    shortests = itr._all_shortest
    svecs, multi = itr.primitive.get_smallest_vectors()

    n_satom, n_patom, _ = multi.shape
    for i, j, k in np.ndindex((n_patom, n_satom, n_satom)):
        is_found = 0
        if multi[j, i, 0] == 1 and multi[k, i, 0] == 1 and s_multi[j, k, 0] == 1:
            d_jk_shortest = np.linalg.norm(s_svecs[s_multi[j, k, 1]] @ s_lattice)
            vec_ij = svecs[multi[j, i, 1]]
            vec_ik = svecs[multi[k, i, 1]]
            vec_jk = vec_ik - vec_ij
            d_jk = np.linalg.norm(vec_jk @ p_lattice)
            if abs(d_jk - d_jk_shortest) < ph3.symmetry.tolerance:
                is_found = 1
        assert shortests[i, j, k] == is_found


def _get_irt(
    ph3: Phono3py,
    mesh: int | float | Sequence | np.ndarray,
    nac_params: dict | None = None,
    solve_dynamical_matrices: bool = True,
    make_r0_average: bool = False,
    lang: Literal["C", "Python", "Rust"] = "Rust",
    exclude_gamma_acoustic: bool = False,
    is_mesh_symmetry: bool = True,
    symmetrize_fc3q: bool | None = None,  # REMOVE-AT-V5
):
    ph3.mesh_numbers = mesh
    assert ph3.grid is not None
    itr = Interaction(
        ph3.primitive,
        ph3.grid,
        ph3.primitive_symmetry,
        fc3=ph3.fc3,
        make_r0_average=make_r0_average,
        cutoff_frequency=1e-4,
        is_mesh_symmetry=is_mesh_symmetry,
        symmetrize_fc3q=symmetrize_fc3q,  # REMOVE-AT-V5
        lang=lang,
        grid_phonons=GridPhonons(
            ph3.fc2,
            ph3.phonon_supercell,
            ph3.phonon_primitive,
            ph3.grid,
            nac_params=nac_params,
            exclude_gamma_acoustic=exclude_gamma_acoustic,
            lang=lang,
        ),
    )
    if solve_dynamical_matrices:
        itr.run_phonon_solver()
    return itr


def _show(itr: Interaction):
    itr_vals = itr.interaction_strength.sum(axis=(1, 2, 3))
    for i, v in enumerate(itr_vals):
        print("%e, " % v, end="")
        if (i + 1) % 5 == 0:
            print("")


def test_grid_phonons_of_another_grid(si_pbesol: Phono3py):
    """grid_phonons made with another BZGrid instance is rejected."""
    grid_phonons = _get_irt(si_pbesol, [4, 4, 4], lang="Rust")._grid_phonons
    si_pbesol.mesh_numbers = [5, 5, 5]
    assert si_pbesol.grid is not None
    with pytest.raises(ValueError, match="same bz_grid"):
        Interaction(
            si_pbesol.primitive,
            si_pbesol.grid,
            si_pbesol.primitive_symmetry,
            grid_phonons=grid_phonons,
        )


# REMOVE-AT-V5
@pytest.mark.parametrize(
    "kwargs",
    [
        {"frequency_factor_to_THz": 1.0},
        {"frequency_scale_factor": 1.1},
        {"exclude_gamma_acoustic": True},
    ],
)
def test_grid_phonons_with_its_parameters(si_pbesol: Phono3py, kwargs: dict):
    """Parameters of GridPhonons are not accepted together with grid_phonons."""
    itr = _get_irt(si_pbesol, [4, 4, 4], lang="Rust")
    with pytest.raises(ValueError, match="to GridPhonons"):
        Interaction(
            si_pbesol.primitive,
            itr.bz_grid,
            si_pbesol.primitive_symmetry,
            grid_phonons=itr._grid_phonons,
            **kwargs,
        )


def test_frequency_scale_factor(si_pbesol: Phono3py):
    """fc3 is scaled by the factor of grid_phonons."""
    si_pbesol.mesh_numbers = [4, 4, 4]
    assert si_pbesol.grid is not None
    assert si_pbesol.fc3 is not None
    itr = Interaction(
        si_pbesol.primitive,
        si_pbesol.grid,
        si_pbesol.primitive_symmetry,
        fc3=si_pbesol.fc3,
        grid_phonons=GridPhonons(
            si_pbesol.fc2,
            si_pbesol.phonon_supercell,
            si_pbesol.phonon_primitive,
            si_pbesol.grid,
            frequency_scale_factor=1.1,
        ),
    )
    np.testing.assert_allclose(itr.fc3, si_pbesol.fc3 * 1.1**2, rtol=1e-12, atol=0)


# REMOVE-AT-V5
def test_deprecated_attributes(nacl_pbe: Phono3py):
    """nac_params and exclude_gamma_acoustic warn and still return the values."""
    itr = _get_irt(
        nacl_pbe,
        [4, 4, 4],
        nac_params=nacl_pbe.nac_params,
        exclude_gamma_acoustic=True,
        lang="Rust",
    )
    with pytest.warns(DeprecationWarning, match="nac_params is deprecated"):
        born = itr.nac_params["born"]
    np.testing.assert_allclose(born, nacl_pbe.nac_params["born"])
    with pytest.warns(DeprecationWarning, match="exclude_gamma_acoustic is dep"):
        assert itr.exclude_gamma_acoustic


# REMOVE-AT-V5
def test_init_dynamical_matrix(nacl_pbe: Phono3py):
    """The deprecated method warns and gives the same phonons as grid_phonons."""
    nac_params = nacl_pbe.nac_params
    itr_ref = _get_irt(nacl_pbe, [4, 4, 4], nac_params=nac_params, lang="Rust")
    itr = Interaction(
        nacl_pbe.primitive,
        itr_ref.bz_grid,
        nacl_pbe.primitive_symmetry,
        fc3=nacl_pbe.fc3,
    )
    assert itr.phonons is None
    with pytest.warns(DeprecationWarning, match="init_dynamical_matrix"):
        itr.init_dynamical_matrix(
            nacl_pbe.fc2,
            nacl_pbe.phonon_supercell,
            nacl_pbe.phonon_primitive,
            nac_params=nac_params,
        )
    assert itr.phonons is not None
    assert itr_ref.phonons is not None
    np.testing.assert_array_equal(itr.phonons.frequencies, itr_ref.phonons.frequencies)


# REMOVE-AT-V5
@pytest.mark.filterwarnings("ignore:Interaction.init_dynamical_matrix")
def test_init_dynamical_matrix_twice(si_pbesol: Phono3py):
    """A second init_dynamical_matrix replaces the phonons.

    Scaling fc2 by 4 doubles the frequencies, also after a grid point is set.

    """
    si_pbesol.mesh_numbers = [4, 4, 4]
    assert si_pbesol.grid is not None
    assert si_pbesol.fc2 is not None
    itr = Interaction(
        si_pbesol.primitive,
        si_pbesol.grid,
        si_pbesol.primitive_symmetry,
        fc3=si_pbesol.fc3,
        cutoff_frequency=1e-4,
    )
    gp_Gamma = itr.bz_grid.gp_Gamma
    itr.init_dynamical_matrix(
        si_pbesol.fc2, si_pbesol.phonon_supercell, si_pbesol.phonon_primitive
    )
    assert itr.phonons is not None
    freqs_first = itr.phonons.frequencies[gp_Gamma].copy()
    itr.set_grid_point(gp_Gamma)
    itr.init_dynamical_matrix(
        si_pbesol.fc2 * 4, si_pbesol.phonon_supercell, si_pbesol.phonon_primitive
    )
    np.testing.assert_allclose(
        itr.phonons.frequencies[gp_Gamma, 3:], 2 * freqs_first[3:], rtol=1e-10
    )


def test_set_phonon_data(si_pbesol: Phono3py):
    """Phonons are set when the grid addresses agree."""
    itr_ref = _get_irt(si_pbesol, [4, 4, 4], lang="Rust")
    itr = _get_irt(si_pbesol, [4, 4, 4], solve_dynamical_matrices=False, lang="Rust")
    assert itr_ref.phonons is not None
    assert itr.phonons is not None
    itr.set_phonon_data(
        itr_ref.phonons.frequencies,
        itr_ref.phonons.eigenvectors,
        itr_ref.bz_grid.addresses.copy(),
    )
    np.testing.assert_array_equal(itr.phonons.frequencies, itr_ref.phonons.frequencies)
    np.testing.assert_array_equal(
        itr.phonons.eigenvectors, itr_ref.phonons.eigenvectors
    )


def test_set_phonon_data_inconsistent_grid_addresses(si_pbesol: Phono3py):
    """A difference at a single grid point raises RuntimeError."""
    itr = _get_irt(si_pbesol, [4, 4, 4], lang="Rust")
    assert itr.phonons is not None
    addresses = itr.bz_grid.addresses.copy()
    addresses[-1, 0] += 1
    with pytest.raises(RuntimeError, match="addresses are inconsistent"):
        itr.set_phonon_data(
            itr.phonons.frequencies, itr.phonons.eigenvectors, addresses
        )


# REMOVE-AT-V5
def test_run_phonon_solver_grid_points_deprecated(si_pbesol: Phono3py):
    """grid_points is deprecated, and all grid points are solved."""
    itr = _get_irt(si_pbesol, [4, 4, 4], solve_dynamical_matrices=False)
    with pytest.warns(DeprecationWarning, match="grid_points"):
        itr.run_phonon_solver(grid_points=[1])
    assert (itr.phonons.frequencies.max(axis=1) > 1).all()


# REMOVE-AT-V5
def test_phonon_all_done_deprecated(si_pbesol: Phono3py):
    """phonon_all_done is deprecated and tells whether phonons are solved."""
    itr = _get_irt(si_pbesol, [4, 4, 4], solve_dynamical_matrices=False)
    for expected in (False, True):
        with pytest.warns(DeprecationWarning, match="phonon_all_done"):
            assert itr.phonon_all_done is expected
        itr.run_phonon_solver()


# REMOVE-AT-V5
def test_get_phonons_solves_phonons(si_pbesol: Phono3py):
    """get_phonons solves the phonons first if needed."""
    itr = _get_irt(si_pbesol, [4, 4, 4], solve_dynamical_matrices=False)
    with pytest.warns(DeprecationWarning, match="get_phonons"):
        frequencies, _, phonon_done = itr.get_phonons()
    assert (frequencies.max(axis=1) > 1).all()
    assert (phonon_done == 1).all()


def test_set_phonon_data_with_nac_at_gamma(nacl_pbe: Phono3py):
    """Phonons at Gamma are without NAC when the given ones are with NAC."""
    itr_ref = _get_irt(nacl_pbe, [5, 5, 5], nac_params=nacl_pbe.nac_params)
    frequencies = itr_ref.phonons.frequencies.copy()
    eigenvectors = itr_ref.phonons.eigenvectors.copy()
    phonons_with_nac = itr_ref.get_interaction_at_gamma([1, 0, 0]).phonons
    frequencies[0] = phonons_with_nac.frequencies[0]
    eigenvectors[0] = phonons_with_nac.eigenvectors[0]
    assert abs(frequencies - itr_ref.phonons.frequencies).max() > 1
    itr = _get_irt(
        nacl_pbe,
        [5, 5, 5],
        nac_params=nacl_pbe.nac_params,
        solve_dynamical_matrices=False,
    )
    itr.set_phonon_data(frequencies, eigenvectors, itr_ref.bz_grid.addresses)
    np.testing.assert_allclose(
        itr.phonons.frequencies, itr_ref.phonons.frequencies, rtol=0, atol=1e-6
    )
    np.testing.assert_allclose(
        itr.phonons.eigenvectors, itr_ref.phonons.eigenvectors, rtol=0, atol=1e-6
    )
