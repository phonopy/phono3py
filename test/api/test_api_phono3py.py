"""Tests of Phono3py API."""

from __future__ import annotations

import inspect
import tempfile
import warnings
from collections.abc import Callable
from pathlib import Path

import h5py
import numpy as np
import pytest
from phonopy.harmonic.force_constants import get_drift_force_constants
from phonopy.interface.pypolymlp import PypolymlpParams
from phonopy.structure.atoms import PhonopyAtoms
from phonopy.structure.cells import isclose

import phono3py
from phono3py import Phono3py, Phono3pyJointDos
from phono3py.conductivity.calculators import RTACalculator
from phono3py.interface.phono3py_yaml import Phono3pyYaml
from phono3py.phonon.grid_phonons import Phonons
from phono3py.phonon3.fc3 import get_drift_fc3

cwd = Path(__file__).parent


def test_displacements_setter_NaCl(nacl_pbe: Phono3py):
    """Test Phono3py.displacements setter.

    Just check no error.

    """
    ph3_in = nacl_pbe
    displacements = ph3_in.displacements
    ph3 = Phono3py(
        ph3_in.unitcell,
        supercell_matrix=ph3_in.supercell_matrix,
        primitive_matrix=ph3_in.primitive_matrix,
    )
    ph3.displacements = displacements


def test_supercell_displacements_AlN(aln_cell: PhonopyAtoms):
    """Test Phono3py.(phonon_)supercells_with_displacements.

    Just check no error.

    """
    ph3 = Phono3py(
        aln_cell, supercell_matrix=[2, 2, 2], phonon_supercell_matrix=[4, 4, 4]
    )
    ph3.generate_displacements()
    assert len(ph3.supercells_with_displacements) == 582
    assert len(ph3.phonon_supercells_with_displacements) == 6


@pytest.mark.parametrize("is_random", [False, True])
def test_supercell_displacements_keep_species(is_random: bool):
    """Test that displaced supercells keep the species of the perfect supercell.

    Species labels such as B1 and B2 share an atomic number, so they are lost
    if the displaced supercells are rebuilt from atomic numbers.

    """
    cell = PhonopyAtoms(
        symbols=["B1", "N1", "B2", "N2"],
        masses=[10.811, 14.007, 11.0, 14.007],
        cell=np.diag([3.0, 3.1, 3.2]),
        scaled_positions=[[0, 0, 0], [0.5, 0, 0], [0.5, 0.5, 0], [0, 0.5, 0]],
    )
    ph3 = Phono3py(
        cell,
        supercell_matrix=[2, 1, 1],
        phonon_supercell_matrix=[2, 2, 1],
        primitive_matrix="P",
    )
    if is_random:
        ph3.generate_displacements(number_of_snapshots=2, random_seed=1)
        ph3.generate_fc2_displacements(number_of_snapshots=2, random_seed=1)
    else:
        ph3.generate_displacements()
        ph3.generate_fc2_displacements()

    for perfect, displaced in (
        (ph3.supercell, ph3.supercells_with_displacements),
        (ph3.phonon_supercell, ph3.phonon_supercells_with_displacements),
    ):
        cells = [c for c in displaced if c is not None]
        assert cells
        for c in cells:
            assert c.symbols == perfect.symbols
            np.testing.assert_array_equal(c.species_ids, perfect.species_ids)
            np.testing.assert_allclose(c.masses, perfect.masses)


def test_displacements_setter_Si(si_pbesol_111_222_fd: Phono3py):
    """Test Phono3py.displacements setter and Phono3py.phonon_displacements setter.

    Just check no error.

    """
    ph3_in = si_pbesol_111_222_fd
    displacements = ph3_in.displacements
    phonon_displacements = ph3_in.phonon_displacements
    ph3 = Phono3py(
        ph3_in.unitcell,
        supercell_matrix=ph3_in.supercell_matrix,
        phonon_supercell_matrix=ph3_in.phonon_supercell_matrix,
        primitive_matrix=ph3_in.primitive_matrix,
    )
    ph3.displacements = displacements
    ph3.phonon_displacements = phonon_displacements


def test_type1_forces_energies_setter_Si(si_111_222_fd: Phono3py):
    """Test type1 supercell_energies, phonon_supercell_energies attributes."""
    ph3_in = si_111_222_fd
    ref_ph_supercell_energies = [-346.85204143]
    ref_supercell_energies = [
        -43.3509760,
        -43.33608775,
        -43.35352904,
        -43.34370672,
        -43.34590849,
        -43.34540162,
        -43.34421408,
        -43.34481089,
        -43.34703607,
        -43.34241924,
        -43.34786243,
        -43.34168203,
        -43.34274245,
        -43.34703607,
        -43.34786243,
        -43.34184454,
    ]
    assert ph3_in.supercell_energies is not None
    np.testing.assert_allclose(ph3_in.supercell_energies, ref_supercell_energies)
    assert ph3_in.phonon_supercell_energies is not None
    np.testing.assert_allclose(
        ph3_in.phonon_supercell_energies, ref_ph_supercell_energies
    )

    ref_force00 = [-0.4109520800000000, 0.0000000100000000, 0.0000000300000000]
    ref_force_last = [0.1521426300000000, 0.0715600600000000, -0.0715600700000000]
    ref_ph_force00 = [-0.4027479600000000, 0.0000000200000000, 0.0000001000000000]
    assert ph3_in.forces is not None
    np.testing.assert_allclose(ph3_in.forces[0, 0], ref_force00)
    np.testing.assert_allclose(ph3_in.forces[-1, -1], ref_force_last)
    assert ph3_in.phonon_forces is not None
    np.testing.assert_allclose(ph3_in.phonon_forces[0, 0], ref_ph_force00)

    ph3 = Phono3py(
        ph3_in.unitcell,
        supercell_matrix=ph3_in.supercell_matrix,
        phonon_supercell_matrix=ph3_in.phonon_supercell_matrix,
        primitive_matrix=ph3_in.primitive_matrix,
    )
    ph3.dataset = ph3_in.dataset
    ph3.phonon_dataset = ph3_in.phonon_dataset

    ph3.supercell_energies = ph3_in.supercell_energies + 1
    ph3.phonon_supercell_energies = ph3_in.phonon_supercell_energies + 1
    np.testing.assert_allclose(ph3_in.supercell_energies + 1, ph3.supercell_energies)
    np.testing.assert_allclose(
        ph3_in.phonon_supercell_energies + 1, ph3.phonon_supercell_energies
    )

    ph3.forces = ph3_in.forces + 1
    ph3.phonon_forces = ph3_in.phonon_forces + 1
    np.testing.assert_allclose(ph3_in.forces + 1, ph3.forces)
    np.testing.assert_allclose(ph3_in.phonon_forces + 1, ph3.phonon_forces)


def test_type2_forces_energies_setter_Si(si_111_222_rd: Phono3py):
    """Test type2 supercell_energies, phonon_supercell_energies attributes."""
    ph3_in = si_111_222_rd
    ref_ph_supercell_energies = [
        -346.81061270,  # 1
        -346.81263617,  # 2
    ]
    ref_supercell_energies = [
        -43.35270268,  # 1
        -43.35211687,  # 2
        -43.35122776,  # 3
        -43.35226673,  # 4
        -43.35146358,  # 5
        -43.35133209,  # 6
        -43.35042212,  # 7
        -43.35008442,  # 8
        -43.34968796,  # 9
        -43.35348999,  # 10
        -43.35134937,  # 11
        -43.35335251,  # 12
        -43.35160892,  # 13
        -43.35009115,  # 14
        -43.35202797,  # 15
        -43.35076370,  # 16
        -43.35174477,  # 17
        -43.35107001,  # 18
        -43.35037949,  # 19
        -43.35126123,  # 20
    ]
    assert ph3_in.supercell_energies is not None
    np.testing.assert_allclose(ph3_in.supercell_energies, ref_supercell_energies)
    assert ph3_in.phonon_supercell_energies is not None
    np.testing.assert_allclose(
        ph3_in.phonon_supercell_energies, ref_ph_supercell_energies
    )

    ref_force00 = [0.0445647800000000, 0.1702929900000000, 0.0913398200000000]
    ref_force_last = [-0.1749668700000000, 0.0146997300000000, -0.1336066300000000]
    ref_ph_force00 = [-0.0161598900000000, -0.1161657500000000, 0.1399128100000000]
    ref_ph_force_last = [0.1049486700000000, 0.0795870900000000, 0.1062164600000000]

    assert ph3_in.forces is not None
    np.testing.assert_allclose(ph3_in.forces[0, 0], ref_force00)
    np.testing.assert_allclose(ph3_in.forces[-1, -1], ref_force_last)
    assert ph3_in.phonon_forces is not None
    np.testing.assert_allclose(ph3_in.phonon_forces[0, 0], ref_ph_force00)
    np.testing.assert_allclose(ph3_in.phonon_forces[-1, -1], ref_ph_force_last)

    ph3 = Phono3py(
        ph3_in.unitcell,
        supercell_matrix=ph3_in.supercell_matrix,
        phonon_supercell_matrix=ph3_in.phonon_supercell_matrix,
        primitive_matrix=ph3_in.primitive_matrix,
    )
    ph3.dataset = ph3_in.dataset
    ph3.phonon_dataset = ph3_in.phonon_dataset
    ph3.supercell_energies = ph3_in.supercell_energies + 1
    ph3.phonon_supercell_energies = ph3_in.phonon_supercell_energies + 1

    np.testing.assert_allclose(ph3_in.supercell_energies + 1, ph3.supercell_energies)
    np.testing.assert_allclose(
        ph3_in.phonon_supercell_energies + 1, ph3.phonon_supercell_energies
    )

    ph3.forces = ph3_in.forces + 1
    ph3.phonon_forces = ph3_in.phonon_forces + 1
    np.testing.assert_allclose(ph3_in.forces + 1, ph3.forces)
    np.testing.assert_allclose(ph3_in.phonon_forces + 1, ph3.phonon_forces)


def test_use_pypolymlp_mgo(mgo_222rd_444rd: Phono3py):
    """Test use_pypolymlp in produce_fc3."""
    pytest.importorskip("pypolymlp")
    pytest.importorskip("symfc")

    ph3_in = mgo_222rd_444rd
    ph3 = Phono3py(
        ph3_in.unitcell,
        supercell_matrix=ph3_in.supercell_matrix,
        phonon_supercell_matrix=ph3_in.phonon_supercell_matrix,
        primitive_matrix=ph3_in.primitive_matrix,
        log_level=2,
    )
    assert ph3_in.forces is not None
    assert ph3_in.supercell_energies is not None
    ph3.mlp_dataset = {
        "displacements": ph3_in.displacements[:10],
        "forces": ph3_in.forces[:10],
        "supercell_energies": ph3_in.supercell_energies[:10],
    }
    ph3.phonon_dataset = ph3_in.phonon_dataset
    ph3.nac_params = ph3_in.nac_params
    ph3.displacements = ph3_in.displacements[:100]

    atom_energies = {"Mg": -0.00896717, "O": -0.95743902}
    params = PypolymlpParams(gtinv_maxl=(4, 4), atom_energies=atom_energies)

    ph3.generate_displacements(distance=0.001, is_plusminus=True)
    ph3.develop_mlp(params=params)
    ph3.evaluate_mlp()
    ph3.produce_fc3(fc_calculator="symfc")
    ph3.produce_fc2(fc_calculator="symfc")

    ph3.mesh_numbers = 30
    ph3.init_phph_interaction()
    ph3.run_thermal_conductivity(temperatures=[300])
    assert ph3.thermal_conductivity is not None
    assert isinstance(ph3.thermal_conductivity, RTACalculator)
    assert ph3.thermal_conductivity.kappa is not None
    assert pytest.approx(63.547, abs=2e-1) == ph3.thermal_conductivity.kappa[0, 0, 0]


def _produce_fc3_si_111_symfc(fc_calculator_options: str | None) -> Phono3py:
    """Return Phono3py of Si 1x1x1 after produce_fc3 by symfc."""
    ph3 = phono3py.load(
        cwd.parent / "phono3py_params_Si-111-222.yaml", produce_fc=False, log_level=0
    )
    ph3.produce_fc3(fc_calculator="symfc", fc_calculator_options=fc_calculator_options)
    return ph3


@pytest.mark.parametrize("fc_calculator_options", ["cutoff=4|cutoff=3", "|cutoff=3"])
def test_produce_fc3_symfc_options_with_pipe(fc_calculator_options: str):
    """Test that produce_fc3 forwards the fc3 part of options separated by "|"."""
    ph3_ref = _produce_fc3_si_111_symfc("cutoff=3")
    ph3 = _produce_fc3_si_111_symfc(fc_calculator_options)
    assert ph3.fc3_cutoff == pytest.approx(3)
    assert ph3.fc3 is not None
    assert ph3_ref.fc3 is not None
    np.testing.assert_allclose(ph3.fc3, ph3_ref.fc3, atol=1e-8)


# REMOVE-AT-V5
def test_deprecated_force_constants(si_pbesol_111: Phono3py):
    """Phono3py.force_constants returns fc2 with a warning."""
    with pytest.warns(DeprecationWarning, match="Phono3py.force_constants"):
        fc2 = si_pbesol_111.force_constants
    assert fc2 is si_pbesol_111.fc2


# REMOVE-AT-V5
def test_no_deprecation_warning_from_yaml(si_pbesol_111: Phono3py):
    """Phono3py.force_constants is not used to write fc2 in yaml."""
    with warnings.catch_warnings():
        warnings.filterwarnings("error", message="Phono3py.force_constants")
        ph3py_yaml = si_pbesol_111.to_phono3py_yaml()
    np.testing.assert_array_equal(ph3py_yaml.force_constants, si_pbesol_111.fc2)


def test_set_fc3_resets_nonzero_indices_and_cutoff():
    """The mask and cutoff of the previous fc3 are not used for the new fc3."""
    pytest.importorskip("symfc")
    ph3 = _produce_fc3_si_111_symfc("cutoff=3")
    nonzero_indices = ph3.fc3_nonzero_indices
    assert nonzero_indices is not None
    assert not nonzero_indices.all()
    assert ph3.fc3_cutoff == pytest.approx(3)

    ph3.fc3 = _produce_fc3_si_111_symfc(None).fc3
    assert ph3.fc3_nonzero_indices is None
    assert ph3.fc3_cutoff is None
    ph3.produce_fc2()
    ph3.mesh_numbers = [4, 4, 4]
    ph3.init_phph_interaction()
    assert ph3.phph_interaction is not None
    assert ph3.phph_interaction.fc3_nonzero_indices.all()


@pytest.mark.parametrize("fc_calculator", [None, "symfc"])
def test_produce_fc3_resets_nonzero_indices_and_cutoff(fc_calculator: str | None):
    """The mask and cutoff do not remain when fc3 is produced without cutoff."""
    pytest.importorskip("symfc")
    ph3 = _produce_fc3_si_111_symfc("cutoff=3")
    assert ph3.fc3_nonzero_indices is not None
    assert ph3.fc3_cutoff == pytest.approx(3)
    ph3.produce_fc3(fc_calculator=fc_calculator)  # type: ignore[arg-type]
    assert ph3.fc3_nonzero_indices is None
    assert ph3.fc3_cutoff is None


def test_fc2_cutoff_follows_fc2():
    """fc2_cutoff is kept as long as fc2 is, and reset when fc2 is changed.

    The phonon supercell is different from the supercell, so that produce_fc3
    does not change fc2.

    """
    pytest.importorskip("symfc")
    ph3 = _produce_fc3_si_111_symfc(None)

    def produce_fc2_with_cutoff():
        ph3.produce_fc2(fc_calculator="symfc", fc_calculator_options="cutoff=5")
        assert ph3.fc2_cutoff == pytest.approx(5)

    produce_fc2_with_cutoff()
    fc2 = ph3.fc2
    ph3.produce_fc3(fc_calculator="symfc", fc_calculator_options="cutoff=3")
    assert ph3.fc2 is fc2
    assert ph3.fc2_cutoff == pytest.approx(5)

    ph3.produce_fc2()
    assert ph3.fc2_cutoff is None

    produce_fc2_with_cutoff()
    ph3.fc2 = fc2
    assert ph3.fc2_cutoff is None


def test_produce_fc3_symfc_penalty():
    """Test that penalty in fc_calculator_options reaches symfc.

    For this dataset, penalty=1e-6 shrinks the largest element of fc3 from
    about 32 to about 1, so the factor 0.1 below fails when the penalty is
    not passed to symfc.

    """
    ph3_ref = _produce_fc3_si_111_symfc(None)
    ph3 = _produce_fc3_si_111_symfc("penalty=1e-6")
    assert ph3.fc3 is not None
    assert ph3_ref.fc3 is not None
    assert np.abs(ph3.fc3).max() < 0.1 * np.abs(ph3_ref.fc3).max()


@pytest.mark.parametrize("is_compact_fc", [True, False])
def test_symmetrize_fc_traditional(si_pbesol: Phono3py, is_compact_fc: bool):
    """Test symmetrize_fc3 and symmetrize_fc2 with traditional approach."""
    ph3 = Phono3py(
        si_pbesol.unitcell,
        supercell_matrix=si_pbesol.supercell_matrix,
        primitive_matrix=si_pbesol.primitive_matrix,
        log_level=2,
    )
    ph3.dataset = si_pbesol.dataset
    ph3.produce_fc3(is_compact_fc=is_compact_fc)
    assert ph3.fc3 is not None
    assert ph3.fc2 is not None

    v1, v2, v3, _, _, _ = get_drift_fc3(ph3.fc3, primitive=ph3.primitive)
    np.testing.assert_allclose(
        np.abs([v1, v2, v3]), [1.755065e-01, 1.749287e-01, 3.333333e-05], atol=1e-6
    )
    ph3.symmetrize_fc3(options="level=3")
    v1_sym, v2_sym, v3_sym, _, _, _ = get_drift_fc3(ph3.fc3, primitive=ph3.primitive)
    if is_compact_fc:
        np.testing.assert_allclose(
            np.abs([v1_sym, v2_sym, v3_sym]), 1.217081e-05, atol=1e-6
        )
    else:
        np.testing.assert_allclose(
            np.abs([v1_sym, v2_sym, v3_sym]), 1.421085e-14, atol=1e-6
        )

    v1_sym, v2_sym, _, _ = get_drift_force_constants(ph3.fc2, primitive=ph3.primitive)
    if is_compact_fc:
        np.testing.assert_allclose(np.abs([v1_sym, v2_sym]), 1.0e-06, atol=1e-6)
    else:
        np.testing.assert_allclose(np.abs([v1_sym, v2_sym]), 1.0e-06, atol=1e-6)


def test_save_creates_file(si_pbesol_without_forcesets: Phono3py):
    """Test Phono3py.save creates a file."""
    ph3 = si_pbesol_without_forcesets
    with tempfile.TemporaryDirectory() as tmp_dir:
        filepath = Path(tmp_dir) / "phono3py_params.yaml"
        ph3.save(filepath)
        assert filepath.exists()


def test_save_roundtrip_structure(si_pbesol_without_forcesets: Phono3py):
    """Test Phono3py.save preserves supercell/primitive structure and displacements.

    Uses a fixture without force sets to verify displacements-only round-trip.

    """
    ph3 = si_pbesol_without_forcesets
    with tempfile.TemporaryDirectory() as tmp_dir:
        filepath = Path(tmp_dir) / "phono3py_params.yaml"
        ph3.save(filepath)
        ph3_loaded = phono3py.load(filepath, produce_fc=False, log_level=0)
    np.testing.assert_allclose(
        ph3_loaded.supercell_matrix, ph3.supercell_matrix, atol=1e-8
    )
    np.testing.assert_allclose(
        ph3_loaded.primitive_matrix, ph3.primitive_matrix, atol=1e-8
    )
    assert isclose(ph3_loaded.unitcell, ph3.unitcell)
    assert ph3_loaded.forces is None
    np.testing.assert_allclose(ph3_loaded.displacements, ph3.displacements, atol=1e-8)


def test_save_roundtrip_forces(si_pbesol: Phono3py):
    """Test Phono3py.save round-trip of forces with default settings.

    force_sets=True

    """
    ph3 = si_pbesol
    with tempfile.TemporaryDirectory() as tmp_dir:
        filepath = Path(tmp_dir) / "phono3py_params.yaml"
        ph3.save(filepath)
        ph3_loaded = phono3py.load(filepath, produce_fc=False, log_level=0)
    assert ph3_loaded.forces is not None
    np.testing.assert_allclose(ph3_loaded.forces, ph3.forces, atol=1e-8)


def test_save_force_sets_false(si_pbesol: Phono3py):
    """Test Phono3py.save with force_sets=False does not save forces."""
    ph3 = si_pbesol
    with tempfile.TemporaryDirectory() as tmp_dir:
        filepath = Path(tmp_dir) / "phono3py_params.yaml"
        ph3.save(filepath, settings={"force_sets": False})
        ph3_loaded = phono3py.load(filepath, produce_fc=False, log_level=0)
    assert ph3_loaded.forces is None


def test_save_roundtrip_force_constants(si_pbesol: Phono3py):
    """Test Phono3py.save round-trip of fc2 with force_constants=True.

    Note: force_constants=True saves fc2 (not fc3) into the YAML file.
    fc3 is not stored in YAML format. Reading back is done via Phono3pyYaml
    directly, since phono3py.load does not read force constants from YAML.

    """
    ph3 = si_pbesol
    with tempfile.TemporaryDirectory() as tmp_dir:
        filepath = Path(tmp_dir) / "phono3py_params.yaml"
        ph3.save(filepath, settings={"force_constants": True})
        ph3py_yaml = Phono3pyYaml().read(filepath)
    assert ph3.fc2 is not None
    assert ph3py_yaml.force_constants is not None
    np.testing.assert_allclose(ph3py_yaml.force_constants, ph3.fc2, atol=1e-8)


def test_save_force_constants_not_saved_by_default(si_pbesol: Phono3py):
    """Test Phono3py.save does not save force_constants by default."""
    ph3 = si_pbesol
    with tempfile.TemporaryDirectory() as tmp_dir:
        filepath = Path(tmp_dir) / "phono3py_params.yaml"
        ph3.save(filepath)
        ph3_loaded = phono3py.load(filepath, produce_fc=False, log_level=0)
    assert ph3_loaded.fc3 is None
    assert ph3_loaded.fc2 is None


def test_save_roundtrip_born_effective_charge(nacl_pbe: Phono3py):
    """Test Phono3py.save round-trip of Born eff. charg. and dielectric tensors."""
    ph3 = nacl_pbe
    with tempfile.TemporaryDirectory() as tmp_dir:
        filepath = Path(tmp_dir) / "phono3py_params.yaml"
        ph3.save(filepath)
        ph3_loaded = phono3py.load(filepath, produce_fc=False, log_level=0)
    assert ph3.nac_params is not None
    assert ph3_loaded.nac_params is not None
    np.testing.assert_allclose(
        ph3_loaded.nac_params["born"], ph3.nac_params["born"], atol=1e-8
    )
    np.testing.assert_allclose(
        ph3_loaded.nac_params["dielectric"], ph3.nac_params["dielectric"], atol=1e-8
    )


def test_save_born_effective_charge_false(nacl_pbe: Phono3py):
    """Test Phono3py.save with born_effective_charge=False does not save NAC params."""
    ph3 = nacl_pbe
    with tempfile.TemporaryDirectory() as tmp_dir:
        filepath = Path(tmp_dir) / "phono3py_params.yaml"
        ph3.save(
            filepath,
            settings={"born_effective_charge": False, "dielectric_constant": False},
        )
        ph3_loaded = phono3py.load(filepath, produce_fc=False, log_level=0)
    assert ph3_loaded.nac_params is None


def test_save_displacements_false(si_pbesol: Phono3py):
    """Test Phono3py.save with displacements=False does not save displacement data."""
    ph3 = si_pbesol
    with tempfile.TemporaryDirectory() as tmp_dir:
        filepath = Path(tmp_dir) / "phono3py_params.yaml"
        ph3.save(filepath, settings={"displacements": False, "force_sets": False})
        ph3_loaded = phono3py.load(filepath, produce_fc=False, log_level=0)
    assert ph3_loaded.dataset is None


@pytest.mark.parametrize("is_compact_fc", [True, False])
def test_symmetrize_fc_symfc(si_pbesol: Phono3py, is_compact_fc: bool):
    """Test symmetrize_fc3 and symmetrize_fc2 with symfc."""
    pytest.importorskip("symfc")

    ph3 = Phono3py(
        si_pbesol.unitcell,
        supercell_matrix=si_pbesol.supercell_matrix,
        primitive_matrix=si_pbesol.primitive_matrix,
        log_level=2,
    )
    ph3.dataset = si_pbesol.dataset
    ph3.produce_fc3(is_compact_fc=is_compact_fc)
    assert ph3.fc3 is not None
    assert ph3.fc2 is not None

    ph3.symmetrize_fc3(use_symfc_projector=True)
    v1_sym, v2_sym, v3_sym, _, _, _ = get_drift_fc3(ph3.fc3, primitive=ph3.primitive)
    np.testing.assert_allclose([v1_sym, v2_sym, v3_sym], 0, atol=1e-6)
    ph3.symmetrize_fc2(use_symfc_projector=True)
    v1_sym, v2_sym, _, _ = get_drift_force_constants(ph3.fc2, primitive=ph3.primitive)
    np.testing.assert_allclose([v1_sym, v2_sym], 0, atol=1e-6)


def test_symmetrize_fc_symfc_without_symmetry(si_pbesol_111: Phono3py):
    """Test that the symfc projector follows is_symmetry of Phono3py."""
    pytest.importorskip("symfc")

    rng = np.random.default_rng(0)
    num_atom = len(si_pbesol_111.supercell)
    fc2 = rng.standard_normal((num_atom, num_atom, 3, 3))
    fc3 = rng.standard_normal((num_atom, num_atom, num_atom, 3, 3, 3))

    symmetrized = []
    for is_symmetry in (True, False):
        ph3 = Phono3py(
            si_pbesol_111.unitcell,
            supercell_matrix=si_pbesol_111.supercell_matrix,
            primitive_matrix=si_pbesol_111.primitive_matrix,
            is_symmetry=is_symmetry,
            log_level=0,
        )
        ph3.fc2 = fc2.copy()
        ph3.fc3 = fc3.copy()
        ph3.symmetrize_fc2(use_symfc_projector=True)
        ph3.symmetrize_fc3(use_symfc_projector=True)
        symmetrized.append((ph3.fc2, ph3.fc3))

    assert not np.allclose(symmetrized[0][0], symmetrized[1][0])
    assert not np.allclose(symmetrized[0][1], symmetrized[1][1])


def test_symmetrize_fc_symfc_symmetry_of_each_supercell(
    si_pbesol_111_222_fd: Phono3py, monkeypatch: pytest.MonkeyPatch
):
    """Test that fc3 and fc2 are projected with the symmetry of their supercells."""
    ph3 = si_pbesol_111_222_fd
    assert ph3.phonon_supercell_symmetry is not ph3.symmetry

    symmetries = {}

    def _record_symmetry(supercell, fc, order, **kwargs):
        symmetries[order] = kwargs["symmetry"]
        return fc

    monkeypatch.setattr(
        "phono3py.phonon3.fc_production.symmetrize_by_projector", _record_symmetry
    )
    ph3.symmetrize_fc3(use_symfc_projector=True)
    ph3.symmetrize_fc2(use_symfc_projector=True)

    assert symmetries[3] is ph3.symmetry
    assert symmetries[2] is ph3.phonon_supercell_symmetry


# REMOVE-AT-V5
def test_phonon_methods_deprecated(nacl_pbe: Phono3py, aln_cell: PhonopyAtoms):
    """The deprecated methods warn and still work."""
    nacl_pbe.mesh_numbers = [5, 5, 5]
    nacl_pbe.init_phph_interaction()
    assert nacl_pbe.phph_interaction is not None
    with pytest.warns(DeprecationWarning, match="run_phonon_solver"):
        nacl_pbe.run_phonon_solver()
    with pytest.warns(DeprecationWarning, match="get_phonon_data"):
        frequencies, eigenvectors, addresses = nacl_pbe.get_phonon_data()
    assert nacl_pbe.phonons is not None
    assert nacl_pbe.grid is not None
    assert frequencies is nacl_pbe.phonons.frequencies
    assert eigenvectors is nacl_pbe.phonons.eigenvectors
    np.testing.assert_array_equal(addresses, nacl_pbe.grid.addresses)

    ph3 = Phono3py(aln_cell, supercell_matrix=[1, 1, 1])
    for method in (ph3.run_phonon_solver, ph3.get_phonon_data):
        with pytest.warns(DeprecationWarning), pytest.raises(RuntimeError):
            method()


def _get_gammas_nacl(ph3: Phono3py, grid_point: int) -> np.ndarray:
    ph3.sigmas = [0.1]
    gammas = ph3.run_imag_self_energy(
        [grid_point], [300], frequency_points=[1, 3, 5, 7]
    ).gammas.copy()
    ph3.sigmas = None
    return gammas


def test_nac_q_direction_after_thermal_conductivity(nacl_pbe: Phono3py):
    """nac_q_direction is used at Gamma also after a kappa calculation.

    The kappa calculation itself does not use nac_q_direction. The frequencies
    and heat capacities are compared, because the modes at Gamma do not
    contribute to kappa.

    """
    nacl_pbe.mesh_numbers = [4, 4, 4]
    gammas = []
    results = []
    for nac_q_direction in (None, [1, 0, 0]):
        nacl_pbe.init_phph_interaction(nac_q_direction=nac_q_direction)
        gammas.append(_get_gammas_nacl(nacl_pbe, 0))
        nacl_pbe.run_thermal_conductivity(temperatures=[300])
        tc = nacl_pbe.thermal_conductivity
        results.append(
            [tc.kappa.copy(), tc.frequencies.copy(), tc.mode_heat_capacities.copy()]
        )
        np.testing.assert_allclose(
            _get_gammas_nacl(nacl_pbe, 0), gammas[-1], rtol=1e-6, atol=1e-8
        )
    assert abs(gammas[0] - gammas[1]).max() > 1e-2
    for value_ref, value in zip(*results, strict=True):
        np.testing.assert_allclose(value, value_ref, rtol=1e-6, atol=1e-6)


@pytest.mark.parametrize("nac_q_direction", [None, [1, 0, 0]])
def test_set_phonon_data_with_nac_at_gamma(
    nacl_pbe: Phono3py, nac_q_direction: list[int] | None
):
    """Given phonons with NAC at Gamma do not change the self-energies.

    Files written by --write-phonon with --q-direction before v4.15 have the
    phonons with NAC at Gamma.

    """
    nacl_pbe.mesh_numbers = [4, 4, 4]
    nacl_pbe.init_phph_interaction(nac_q_direction=nac_q_direction)
    gammas_ref = [_get_gammas_nacl(nacl_pbe, gp) for gp in (0, 1)]

    assert nacl_pbe.phonons is not None
    assert nacl_pbe.grid is not None
    assert nacl_pbe.phph_interaction is not None
    phonons_with_nac = nacl_pbe.phph_interaction.get_interaction_at_gamma(
        [1, 0, 0]
    ).phonons
    assert phonons_with_nac is not None
    np.testing.assert_allclose(
        phonons_with_nac.frequencies[0, 5], 7.41183870, atol=1e-6
    )
    frequencies = nacl_pbe.phonons.frequencies.copy()
    eigenvectors = nacl_pbe.phonons.eigenvectors.copy()
    frequencies[0] = phonons_with_nac.frequencies[0]
    eigenvectors[0] = phonons_with_nac.eigenvectors[0]
    phonon_data = (frequencies, eigenvectors, nacl_pbe.grid.addresses)

    nacl_pbe.init_phph_interaction(nac_q_direction=nac_q_direction)
    nacl_pbe.set_phonon_data(*phonon_data)
    for gp, gammas in zip((0, 1), gammas_ref, strict=True):
        np.testing.assert_allclose(
            _get_gammas_nacl(nacl_pbe, gp), gammas, rtol=1e-6, atol=1e-8
        )


@pytest.mark.parametrize(
    "method", ["run_imag_self_energy", "run_real_self_energy", "run_spectral_function"]
)
def test_calculation_at_gamma_with_nac_q_direction(
    nacl_pbe: Phono3py, method: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    """nac_q_direction changes the result, but not Phono3py.phonons."""
    monkeypatch.chdir(tmp_path)
    nacl_pbe.mesh_numbers = [4, 4, 4]
    args = ([0], [300])
    results = []
    for nac_q_direction in (None, [1, 0, 0]):
        nacl_pbe.init_phph_interaction(nac_q_direction=nac_q_direction)
        assert nacl_pbe.phonons is not None
        freqs_ref = nacl_pbe.phonons.frequencies.copy()
        np.testing.assert_allclose(freqs_ref[0, 3:], 4.59488262, atol=1e-6)
        if method == "run_imag_self_energy":
            result = nacl_pbe.run_imag_self_energy(*args, num_frequency_points=5).gammas
        elif method == "run_real_self_energy":
            result = nacl_pbe.run_real_self_energy(*args, num_frequency_points=5)[1]
        else:
            nacl_pbe.run_spectral_function(
                *args, num_frequency_points=5, write_txt=True, write_hdf5=True
            )
            (filename,) = tmp_path.glob("*.hdf5")
            with h5py.File(filename) as f:
                result = f["spectral_function"][:]
        results.append(result.copy())
        np.testing.assert_array_equal(nacl_pbe.phonons.frequencies, freqs_ref)
    assert abs(results[1] - results[0]).max() > 1e-2 * abs(results[0]).max()


def test_joint_dos_nac_q_direction(nacl_pbe: Phono3py):
    """nac_q_direction changes the JDOS at Gamma only."""
    joint_dos = {}
    for nac_q_direction in (None, [1, 0, 0]):
        jdos = Phono3pyJointDos(
            nacl_pbe.phonon_supercell,
            nacl_pbe.phonon_primitive,
            nacl_pbe.fc2,
            mesh=[5, 5, 5],
            nac_params=nacl_pbe.nac_params,
            nac_q_direction=nac_q_direction,
            sigmas=[0.1],
            num_frequency_points=21,
        )
        for gp in (0, 1):
            jdos.run([gp])
            assert jdos.joint_dos is not None
            joint_dos[nac_q_direction is None, gp] = jdos.joint_dos.copy()
    assert abs(joint_dos[True, 0] - joint_dos[False, 0]).max() > 1e-2
    np.testing.assert_allclose(joint_dos[True, 1], joint_dos[False, 1], atol=1e-8)


def test_phonons(nacl_pbe: Phono3py, aln_cell: PhonopyAtoms):
    """Phono3py.phonons solves the phonons first, also after NAC params change."""
    assert Phono3py(aln_cell, supercell_matrix=[1, 1, 1]).phonons is None

    nac_params = nacl_pbe.nac_params
    nacl_pbe.mesh_numbers = [5, 5, 5]
    nacl_pbe.init_phph_interaction()
    assert nacl_pbe.phph_interaction is not None
    phonons = nacl_pbe.phonons
    assert isinstance(phonons, Phonons)
    assert (np.abs(phonons.frequencies).max(axis=1) > 1).all()

    ref = nacl_pbe.phph_interaction.phonons
    assert ref is not None
    assert phonons.frequencies is ref.frequencies
    assert phonons.eigenvectors is ref.eigenvectors
    assert phonons.degenerate_ids is ref.degenerate_ids

    try:
        nacl_pbe.nac_params = None
        phonons_without_nac = nacl_pbe.phonons
        assert phonons_without_nac is not None
        diff = phonons_without_nac.frequencies - phonons.frequencies
        assert np.abs(diff).max() > 0.1
    finally:
        nacl_pbe.nac_params = nac_params


@pytest.mark.parametrize(
    "change_fc,changed",
    [
        (lambda ph3: setattr(ph3, "fc2", ph3.fc2 * 4), {"fc2"}),
        (lambda ph3: setattr(ph3, "fc3", ph3.fc3 * 2), {"fc3"}),
        (lambda ph3: ph3.produce_fc2(), {"fc2"}),
        (lambda ph3: ph3.produce_fc3(), {"fc2", "fc3"}),
        (lambda ph3: ph3.symmetrize_fc2(), {"fc2"}),
        (lambda ph3: ph3.symmetrize_fc3(), {"fc3"}),
        (lambda ph3: ph3.cutoff_fc3_by_zero(3.0), {"fc3"}),
        # REMOVE-AT-V5
        (lambda ph3: ph3.set_permutation_symmetry(), {"fc2", "fc3"}),
        # REMOVE-AT-V5
        (lambda ph3: ph3.set_translational_invariance(), {"fc2", "fc3"}),
    ],
    ids=[
        "fc2",
        "fc3",
        "produce_fc2",
        "produce_fc3",
        "symmetrize_fc2",
        "symmetrize_fc3",
        "cutoff",
        "permutation",
        "translation",
    ],
)
def test_change_fc_after_init_phph_interaction(
    si_pbesol_111: Phono3py, change_fc: Callable[[Phono3py], None], changed: set[str]
):
    """Changing fc2 or fc3 warns only when an Interaction instance exists."""
    ph3 = Phono3py(
        si_pbesol_111.unitcell,
        supercell_matrix=si_pbesol_111.supercell_matrix,
        primitive_matrix=si_pbesol_111.primitive_matrix,
        log_level=0,
    )
    ph3.dataset = si_pbesol_111.dataset
    ph3.produce_fc3(is_compact_fc=False)
    match = "was changed after init_phph_interaction"
    with warnings.catch_warnings():
        warnings.filterwarnings("error", message=f".*{match}")
        change_fc(ph3)
    ph3.mesh_numbers = [4, 4, 4]
    ph3.init_phph_interaction()
    with pytest.warns(UserWarning, match=match) as record:
        change_fc(ph3)
    messages = [str(w.message) for w in record if match in str(w.message)]
    assert {message.split()[0] for message in messages} == changed


@pytest.mark.parametrize("is_run", [False, True])
def test_change_masses_after_init_phph_interaction(
    si_pbesol_111: Phono3py, is_run: bool
):
    """New masses are used both in phonons and in interaction strength.

    is_run=True means that phonons and interaction strength have been computed
    with the original masses.

    """

    def get_phono3py() -> Phono3py:
        ph3 = Phono3py(
            si_pbesol_111.unitcell.copy(),
            supercell_matrix=si_pbesol_111.supercell_matrix,
            primitive_matrix=si_pbesol_111.primitive_matrix,
            log_level=0,
        )
        ph3.fc2 = si_pbesol_111.fc2
        ph3.fc3 = si_pbesol_111.fc3
        ph3.mesh_numbers = [4, 4, 4]
        return ph3

    def run(ph3: Phono3py) -> tuple:
        itr = ph3.phph_interaction
        assert itr is not None
        itr.set_grid_point(itr.bz_grid.grg2bzg[1])
        itr.run()
        assert ph3.phonons is not None
        return ph3.phonons.frequencies[1], itr.interaction_strength

    masses = [20.0, 25.0]
    ph3_ref = get_phono3py()
    ph3_ref.masses = masses
    ph3_ref.init_phph_interaction()
    freqs_ref, strength_ref = run(ph3_ref)

    ph3 = get_phono3py()
    ph3.init_phph_interaction()
    if is_run:
        run(ph3)
    ph3.masses = masses
    freqs, strength = run(ph3)
    np.testing.assert_allclose(freqs, freqs_ref, atol=1e-10)
    np.testing.assert_allclose(strength, strength_ref, rtol=1e-7, atol=1e-18)


@pytest.mark.parametrize("phonon_supercell_matrix", [None, [2, 1, 1]])
def test_change_masses_replaces_cells(
    si_pbesol_111: Phono3py, phonon_supercell_matrix: list[int] | None
):
    """All cells have the new masses, and the previous cells are not changed."""
    unitcell = si_pbesol_111.unitcell.copy()
    ph3 = Phono3py(
        unitcell,
        supercell_matrix=[1, 1, 1],
        primitive_matrix=si_pbesol_111.primitive_matrix,
        phonon_supercell_matrix=phonon_supercell_matrix,
        log_level=0,
    )
    ph3.generate_displacements()

    def get_cells() -> list[PhonopyAtoms]:
        cells = [ph3.unitcell, ph3.supercell, ph3.primitive]
        cells += [ph3.phonon_supercell, ph3.phonon_primitive]
        cells.append(ph3.supercells_with_displacements[0])
        if phonon_supercell_matrix is not None:
            cells.append(ph3.phonon_supercells_with_displacements[0])
        return cells

    old_cells = get_cells()
    old_masses = [cell.masses for cell in old_cells]
    assert old_cells[0] is unitcell

    ph3.masses = [20.0, 25.0]
    np.testing.assert_array_equal(ph3.masses, [20.0, 25.0])
    for cell, old_cell, masses in zip(get_cells(), old_cells, old_masses, strict=True):
        np.testing.assert_array_equal(old_cell.masses, masses)
        np.testing.assert_array_equal(cell.scaled_positions, old_cell.scaled_positions)
        assert (np.sort(cell.masses) == np.repeat([20.0, 25.0], len(cell) // 2)).all()
    for cell in (ph3.primitive, ph3.phonon_primitive):
        np.testing.assert_array_equal(cell.masses, [20.0, 25.0])
    assert (ph3.phonon_supercell is ph3.supercell) == (phonon_supercell_matrix is None)


@pytest.mark.parametrize("masses", [[20.0], [20.0, 20.0, 20.0]])
def test_wrong_number_of_masses(si_pbesol_111: Phono3py, masses: list[float]):
    """The original masses are kept when the number of masses is wrong."""
    old_masses = si_pbesol_111.masses
    with pytest.raises(RuntimeError, match="Number of masses"):
        si_pbesol_111.masses = masses
    np.testing.assert_array_equal(si_pbesol_111.masses, old_masses)


def test_new_fc2_after_second_init_phph_interaction(si_pbesol: Phono3py):
    """The new fc2 is used after init_phph_interaction is called again."""
    fc2 = si_pbesol.fc2
    si_pbesol.mesh_numbers = [4, 4, 4]
    si_pbesol.init_phph_interaction()
    freqs = si_pbesol.phonons.frequencies[1]
    try:
        with pytest.warns(UserWarning, match="fc2 was changed"):
            si_pbesol.fc2 = fc2 * 4
        np.testing.assert_array_equal(si_pbesol.phonons.frequencies[1], freqs)
        si_pbesol.init_phph_interaction()
        np.testing.assert_allclose(
            si_pbesol.phonons.frequencies[1], freqs * 2, rtol=1e-10
        )
    finally:
        si_pbesol.mesh_numbers = [4, 4, 4]
        si_pbesol.fc2 = fc2


# REMOVE-AT-V5
def test_nac_params_after_init_phph_interaction(nacl_pbe: Phono3py):
    """Interaction is recreated with the same arguments when nac_params is changed."""
    nac_params = nacl_pbe.nac_params
    nacl_pbe.mesh_numbers = [4, 4, 4]
    kwargs = {
        "nac_q_direction": [1, 0, 0],
        "constant_averaged_interaction": 1e-8,
        "frequency_scale_factor": 1.1,
        "symmetrize_fc3q": True,
        "openmp_per_triplets": True,
        "symmetrize_tetrahedra": True,
        "exclude_gamma_acoustic": True,
        "average_degenerate_weights": True,
        "is_symmetry_adapted": True,
    }
    params = set(inspect.signature(Phono3py.init_phph_interaction).parameters)
    assert set(kwargs) == params - {"self", "lapack_zheev_uplo"}

    def scalars(itr):
        return {
            key: value
            for key, value in vars(itr).items()
            if isinstance(value, (bool, int, float, str))
        }

    with pytest.warns(DeprecationWarning, match="openmp_per_triplets"):
        nacl_pbe.init_phph_interaction(**kwargs)
    itr = nacl_pbe.phph_interaction
    freqs = itr.phonons.frequencies.copy()
    try:
        nacl_pbe.nac_params = None
        new_itr = nacl_pbe.phph_interaction
        assert new_itr is not itr
        assert scalars(new_itr) == scalars(itr)
        assert np.abs(new_itr.phonons.frequencies - freqs).max() > 0.1
        np.testing.assert_array_equal(nacl_pbe._nac_q_direction, [1, 0, 0])
        # The instance obtained before the change keeps its phonons.
        np.testing.assert_array_equal(itr.phonons.frequencies, freqs)
    finally:
        nacl_pbe.mesh_numbers = [4, 4, 4]
        nacl_pbe.nac_params = nac_params


# REMOVE-AT-V5
@pytest.mark.parametrize(
    "method_name", ["set_permutation_symmetry", "set_translational_invariance"]
)
@pytest.mark.parametrize("compact", [(), ("fc2",), ("fc3",), ("fc2", "fc3")])
def test_deprecated_fc_symmetry_methods(
    si_pbesol_111: Phono3py, method_name: str, compact: tuple[str, ...]
):
    """Compact force constants are rejected before fc2 and fc3 are changed."""
    ph3 = Phono3py(
        si_pbesol_111.unitcell,
        supercell_matrix=si_pbesol_111.supercell_matrix,
        primitive_matrix=si_pbesol_111.primitive_matrix,
        log_level=0,
    )
    num_satom = len(ph3.supercell)
    num_patom = len(ph3.primitive)
    rng = np.random.default_rng(0)
    n_fc2 = num_patom if "fc2" in compact else num_satom
    n_fc3 = num_patom if "fc3" in compact else num_satom
    fc2 = rng.standard_normal((n_fc2, num_satom, 3, 3))
    fc3 = rng.standard_normal((n_fc3, num_satom, num_satom, 3, 3, 3))
    ph3.fc2 = fc2.copy()
    ph3.fc3 = fc3.copy()

    with pytest.warns(DeprecationWarning, match=method_name):
        if compact:
            with pytest.raises(RuntimeError, match="compact"):
                getattr(ph3, method_name)()
        else:
            getattr(ph3, method_name)()

    if compact:
        np.testing.assert_array_equal(ph3.fc2, fc2)
        np.testing.assert_array_equal(ph3.fc3, fc3)
    elif method_name == "set_permutation_symmetry":
        assert ph3.fc2 is not None and ph3.fc3 is not None
        np.testing.assert_allclose(ph3.fc2, ph3.fc2.transpose(1, 0, 3, 2), atol=1e-12)
        np.testing.assert_allclose(
            ph3.fc3, ph3.fc3.transpose(1, 0, 2, 4, 3, 5), atol=1e-12
        )
    else:
        assert ph3.fc2 is not None and ph3.fc3 is not None
        for axis in (0, 1):
            np.testing.assert_allclose(ph3.fc2.sum(axis=axis), 0, atol=1e-12)
        for axis in (0, 1, 2):
            np.testing.assert_allclose(ph3.fc3.sum(axis=axis), 0, atol=1e-12)
