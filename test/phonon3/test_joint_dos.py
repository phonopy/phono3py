"""Tests for joint-density-of-states."""

import numpy as np
import pytest
from phonopy.phonon.grid import BZGrid

from phono3py import Phono3py
from phono3py._lang import have_c_ext
from phono3py.api_jointdos import Phono3pyJointDos
from phono3py.phonon3.joint_dos import JointDos


@pytest.mark.parametrize(
    "ph3_name,grid_point,nac_q_direction,temperatures,ref_joint_dos",
    [
        (
            "si_pbesol",
            7,
            None,
            None,
            [
                [1.841280, 0.216576],
                [0.222654, 0.481217],
                [0.000000, 4.103271],
                [0.000000, 1.641878],
                [0.000000, 0.000000],
            ],
        ),
        (
            "nacl_pbe",
            7,
            None,
            None,
            [
                [3.689617, 0.023734],
                [0.010437, 3.167527],
                [0.000000, 8.313754],
                [0.000000, 1.198620],
                [0.000000, 0.000000],
            ],
        ),
        (
            "nacl_pbe",
            0,
            [1, 0, 0],
            None,
            [
                [2.718135, 0.138489],
                [0.136195, 2.250734],
                [0.000000, 12.131751],
                [0.000000, 0.873037],
                [0.000000, 0.039668],
            ],
        ),
        (
            "nacl_pbe",
            7,
            None,
            [300],
            [
                [4.967435, 0.060514],
                [0.007722, 14.579570],
                [0.000000, 26.313267],
                [0.000000, 2.855965],
                [0.000000, 0.000000],
            ],
        ),
        (
            "nacl_pbe",
            0,
            [1, 0, 0],
            [300],
            [
                [3.937026, 0.845775],
                [0.299785, 10.139761],
                [0.000000, 39.277916],
                [0.000000, 2.106383],
                [0.000000, 0.076892],
            ],
        ),
    ],
)
def test_jdos(
    request: pytest.FixtureRequest,
    ph3_name: str,
    grid_point: int,
    nac_q_direction: list[float] | None,
    temperatures: list[float] | None,
    ref_joint_dos: list,
):
    """Test joint-DOS with and without temperature, including at q->0.

    The first frequency point, 0, is left out, because the difference of two
    equal phonon frequencies is 0 only within the rounding errors.

    """
    ph3 = request.getfixturevalue(ph3_name)
    jdos = Phono3pyJointDos(
        ph3.phonon_supercell,
        ph3.phonon_primitive,
        ph3.fc2,
        mesh=[5, 5, 5],
        nac_params=ph3.nac_params,
        nac_q_direction=nac_q_direction,
        num_frequency_points=6,
        temperatures=temperatures,
    )
    jdos.run([grid_point])
    np.testing.assert_allclose(
        jdos.joint_dos[0, 0, 1:], ref_joint_dos, rtol=0, atol=1e-4
    )


def test_jdos_num_frequency_points(si_pbesol: Phono3py):
    """Frequency points cover twice the maximum phonon frequency plus 0.5%."""
    jdos = Phono3pyJointDos(
        si_pbesol.phonon_supercell,
        si_pbesol.phonon_primitive,
        si_pbesol.fc2,
        mesh=[4, 4, 4],
        num_frequency_points=5,
    )
    jdos.run([1])
    phonons = _get_jdos(si_pbesol, [4, 4, 4]).phonons
    f_max = 2 * phonons.frequencies.max() * 1.005
    np.testing.assert_allclose(jdos.frequency_points, np.linspace(0, f_max, 5))


@pytest.mark.parametrize("symmetrize_tetrahedra", [False, True])
def test_jdos_aln_symmetrize_tetrahedra(aln_lda: Phono3py, symmetrize_tetrahedra: bool):
    """Test that the JDOS summed over irreducible triplets equals the full sum.

    The two sums agree only when the tetrahedron weights are invariant under
    the little group of q0, which symmetrize_tetrahedra makes them in AlN. The
    first frequency point, 0, is left out, because the difference of two equal
    phonon frequencies is 0 only within the rounding errors.

    """
    joint_dos = {}
    for is_mesh_symmetry in (True, False):
        jdos = Phono3pyJointDos(
            aln_lda.phonon_supercell,
            aln_lda.phonon_primitive,
            aln_lda.fc2,
            mesh=[6, 6, 4],
            nac_params=aln_lda.nac_params,
            num_frequency_points=10,
            is_mesh_symmetry=is_mesh_symmetry,
            symmetrize_tetrahedra=symmetrize_tetrahedra,
        )
        jdos.run([1])
        joint_dos[is_mesh_symmetry] = jdos.joint_dos[..., 1:, :]
    diff = abs(joint_dos[True] - joint_dos[False]).max()
    if symmetrize_tetrahedra:
        assert diff < 1e-5
    else:
        assert diff > 0.01


def test_jdos_exclude_gamma_acoustic(
    nacl_pbe: Phono3py, monkeypatch: pytest.MonkeyPatch
):
    """Test that JointDos sets the acoustic frequencies at Gamma to zero.

    Phono3pyJointDos passes exclude_gamma_acoustic to JointDos.

    """
    jdos = _get_jdos(
        nacl_pbe, [7, 7, 7], nac_params=nacl_pbe.nac_params, exclude_gamma_acoustic=True
    )
    jdos.run_phonon_solver()
    frequencies = jdos.phonons.frequencies
    assert frequencies is not None
    gp_Gamma = jdos.bz_grid.gp_Gamma
    np.testing.assert_array_equal(frequencies[gp_Gamma, :3], 0)
    assert (frequencies[gp_Gamma, 3:] > 1).all()

    import phono3py.api_jointdos as api_jointdos

    flags = []
    joint_dos_class = api_jointdos.JointDos

    def _joint_dos(*args, **kwargs):
        flags.append(kwargs["exclude_gamma_acoustic"])
        return joint_dos_class(*args, **kwargs)

    monkeypatch.setattr(api_jointdos, "JointDos", _joint_dos)
    Phono3pyJointDos(
        nacl_pbe.phonon_supercell,
        nacl_pbe.phonon_primitive,
        nacl_pbe.fc2,
        mesh=[7, 7, 7],
        exclude_gamma_acoustic=True,
    )
    assert flags == [True]


# REMOVE-AT-V5
def test_jdos_get_phonons_deprecated(si_pbesol: Phono3py):
    """Test that get_phonons is deprecated and returns the phonons property."""
    jdos = _get_jdos(si_pbesol, [7, 7, 7])
    jdos.set_grid_point(1)
    with pytest.warns(DeprecationWarning, match="get_phonons"):
        frequencies, eigenvectors, phonon_done = jdos.get_phonons()
    assert jdos.phonons is not None
    assert frequencies is jdos.phonons.frequencies
    assert eigenvectors is jdos.phonons.eigenvectors
    assert (phonon_done == 1).all()


def test_jdos_nac_direction_phonon_NaCl(nacl_pbe: Phono3py):
    """Test JDOS of NaCl with nac_q_direction."""
    jdos = _get_jdos(
        nacl_pbe,
        [7, 7, 7],
        nac_params=nacl_pbe.nac_params,
    )
    jdos_gamma = jdos.get_joint_dos_at_gamma([1, 0, 0])
    jdos_gamma.set_grid_point(0)
    np.testing.assert_allclose(jdos.phonons.frequencies[0, 5], 4.59488262, atol=1e-6)
    frequencies = jdos_gamma.phonons.frequencies
    np.testing.assert_allclose(
        frequencies[0], [0, 0, 0, 4.59488262, 4.59488262, 7.41183870], rtol=0, atol=1e-6
    )


def test_joint_dos_at_gamma_rejects_other_grid_points(nacl_pbe: Phono3py):
    """Only Gamma can be set in the instance for Gamma."""
    jdos = _get_jdos(nacl_pbe, [5, 5, 5], nac_params=nacl_pbe.nac_params)
    with pytest.raises(RuntimeError, match="only Gamma"):
        jdos.get_joint_dos_at_gamma([1, 0, 0]).set_grid_point(1)


# REMOVE-AT-V5
def test_jdos_removed_nac_q_direction(nacl_pbe: Phono3py):
    """The removed attribute and method raise an error naming the replacement."""
    jdos = _get_jdos(nacl_pbe, [4, 4, 4], nac_params=nacl_pbe.nac_params)
    with pytest.raises(AttributeError, match="get_joint_dos_at_gamma"):
        jdos.nac_q_direction = [1, 0, 0]
    with pytest.raises(AttributeError, match="get_joint_dos_at_gamma"):
        _ = jdos.nac_q_direction
    with pytest.raises(AttributeError, match="get_joint_dos_at_gamma"):
        jdos.run_phonon_solver_at_gamma(is_nac=True)


@pytest.mark.parametrize(
    "lang_weights,lang_jdos",
    [
        pytest.param(  # REMOVE-AT-V5
            "C",
            "C",
            marks=pytest.mark.skipif(
                not have_c_ext(), reason="C extension is not available"
            ),
        ),
        ("Rust", "Python"),
        ("Python", "Python"),
    ],
)
def test_jdos_lang(nacl_pbe: Phono3py, lang_weights: str, lang_jdos: str):
    """The C and Python implementations give the joint-DOS of the Rust one."""
    jdos = _get_jdos(nacl_pbe, [5, 5, 5], nac_params=nacl_pbe.nac_params)
    jdos.set_grid_point(7)
    jdos.frequency_points = [3, 6, 9, 12]
    jdos.temperature = 300
    jdos.run_phonon_solver()
    joint_dos = []
    for langs in (("Rust", "Rust"), (lang_weights, lang_jdos)):
        jdos.run_integration_weights(lang=langs[0])
        jdos.run_jdos(lang=langs[1])
        joint_dos.append(jdos.joint_dos.copy())
    assert joint_dos[0].max() > 1
    np.testing.assert_allclose(joint_dos[1], joint_dos[0], rtol=1e-10, atol=1e-10)


def _get_jdos(ph3: Phono3py, mesh, nac_params=None, exclude_gamma_acoustic=False):
    bz_grid = BZGrid(
        mesh,
        lattice=ph3.primitive.cell,
        symmetry_dataset=ph3.primitive_symmetry.dataset,
        store_dense_gp_map=True,
    )
    jdos = JointDos(
        ph3.primitive,
        ph3.supercell,
        bz_grid,
        ph3.fc2,
        nac_params=nac_params,
        cutoff_frequency=1e-4,
        exclude_gamma_acoustic=exclude_gamma_acoustic,
    )
    return jdos


# REMOVE-AT-V5
def test_jdos_run_phonon_solver_grid_points_deprecated(si_pbesol: Phono3py):
    """grid_points is deprecated, and all grid points are solved."""
    jdos = _get_jdos(si_pbesol, [4, 4, 4])
    with pytest.warns(DeprecationWarning, match="grid_points"):
        jdos.run_phonon_solver(grid_points=np.array([1], dtype="int64"))
    with pytest.warns(DeprecationWarning, match="get_phonons"):
        _, _, phonon_done = jdos.get_phonons()
    assert (phonon_done == 1).all()
