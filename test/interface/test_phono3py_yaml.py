"""Tests of PhonopyYaml."""

import copy
from io import StringIO
from pathlib import Path

import numpy as np
import pytest
import yaml
from phonopy.structure.atoms import PhonopyAtoms
from phonopy.structure.cells import isclose
from phonopy.structure.dataset import get_displacements_and_forces

import phono3py
from phono3py import Phono3py
from phono3py.interface.phono3py_yaml import Phono3pyYaml, load_phono3py_yaml

cwd = Path(__file__).parent


def test_read_phono3py_yaml():
    """Test to parse phono3py.yaml like file."""
    filename = cwd / ".." / "phono3py_params_NaCl111.yaml"
    cell = _get_unitcell(filename)
    cell_ref = PhonopyAtoms(
        cell=[[5.64056, 0.0, 0.0], [0.0, 5.64056, 0.0], [0.0, 0.0, 5.64056]],
        scaled_positions=[
            [0.0, 0.0, 0.0],
            [0.0, 0.5, 0.5],
            [0.5, 0.0, 0.5],
            [0.5, 0.5, 0.0],
            [0.5, 0.5, 0.5],
            [0.5, 0.0, 0.0],
            [0.0, 0.5, 0.0],
            [0.0, 0.0, 0.5],
        ],
        symbols=["Na", "Na", "Na", "Na", "Cl", "Cl", "Cl", "Cl"],
    )
    assert isclose(cell, cell_ref)


def test_write_phono3py_yaml(nacl_pbe: Phono3py):
    """Test Phono3py.get_yaml, __str__, yaml_data, parse."""
    phonon3 = nacl_pbe
    ph3py_yaml = phonon3.to_phono3py_yaml()
    ph3py_yaml_test = Phono3pyYaml()
    ph3py_yaml_test._data = load_phono3py_yaml(
        yaml.safe_load(StringIO(str(ph3py_yaml))), calculator=ph3py_yaml.calculator
    )
    assert isclose(ph3py_yaml.primitive, ph3py_yaml_test.primitive)
    assert isclose(ph3py_yaml.unitcell, ph3py_yaml_test.unitcell)
    assert isclose(ph3py_yaml.supercell, ph3py_yaml_test.supercell)
    assert ph3py_yaml.version == ph3py_yaml_test.version
    np.testing.assert_allclose(
        ph3py_yaml.supercell_matrix, ph3py_yaml_test.supercell_matrix, atol=1e-8
    )
    np.testing.assert_allclose(
        ph3py_yaml.primitive_matrix, ph3py_yaml_test.primitive_matrix, atol=1e-8
    )


def test_write_phono3py_yaml_extra_NaCl222(nacl_pbe: Phono3py):
    """Test Phono3pyYaml.set_phonon_info, __str__, yaml_data, parse.

    settings parameter controls amount of yaml output. In this test,
    more data than the default are dumped and those are tested.

    """
    _test_write_phono3py_yaml_extra(nacl_pbe)


def test_write_phono3py_yaml_extra_Si111_222(si_pbesol_111_222_fd: Phono3py):
    """Test Phono3pyYaml.set_phonon_info, __str__, yaml_data, parse.

    settings parameter controls amount of yaml output. In this test,
    more data than the default are dumped and those are tested.

    """
    _test_write_phono3py_yaml_extra(si_pbesol_111_222_fd)


@pytest.fixture(scope="module")
def si_cutoff_pair() -> Phono3py:
    """Return Phono3py instance of Si 2x2x2 with the cutoff pair distance of 5.

    As when forces are read from FORCES_FC3, the excluded pairs have zero forces.

    """
    ph3 = phono3py.load(
        cwd / ".." / "phono3py_si_pbesol.yaml",
        forces_fc3_filename=cwd / ".." / "FORCES_FC3_si_pbesol",
        produce_fc=False,
    )
    forces = ph3.forces
    ph3.generate_displacements(cutoff_pair_distance=5)
    ph3.forces = forces
    included = [d2["included"] for d2 in _get_second_atoms(ph3.dataset)]
    assert (len(included), sum(included)) == (110, 50)
    for d2 in _get_second_atoms(ph3.dataset):
        assert np.any(d2["forces"]) == d2["included"]
    return ph3


@pytest.mark.parametrize("file_type", ["save", "save_v4.16", "phono3py-init"])
def test_cutoff_pair_with_forces(si_cutoff_pair: Phono3py, file_type: str):
    """Test that the excluded pairs are kept in files with forces.

    save : Written by Phono3py.save.
    save_v4.16 : Written by Phono3py.save of v4.16, without "included".
    phono3py-init : Written by phono3py-init with --sp. The excluded pairs have
        no forces.

    """
    yaml_str = _get_yaml_str(si_cutoff_pair, without_forces=file_type[:3] == "pho")
    assert yaml_str.count("included: false") > 0
    if file_type == "save_v4.16":
        yaml_str = yaml_str.replace("    included: false\n", "")
        assert "included" not in yaml_str

    ph3 = phono3py.load(StringIO(yaml_str), produce_fc=False)
    for d2, d2_ref in zip(
        _get_second_atoms(ph3.dataset),
        _get_second_atoms(si_cutoff_pair.dataset),
        strict=True,
    ):
        assert d2.get("included", True) == d2_ref["included"]
        np.testing.assert_allclose(d2["forces"], d2_ref["forces"], atol=1e-12)

    for fc_calculator, options in ((None, None), ("symfc", "cutoff=5")):
        for ph in (ph3, si_cutoff_pair):
            ph.produce_fc3(fc_calculator=fc_calculator, fc_calculator_options=options)
        np.testing.assert_allclose(ph3.fc3, si_cutoff_pair.fc3, atol=1e-6)
        np.testing.assert_allclose(ph3.fc2, si_cutoff_pair.fc2, atol=1e-6)


def test_cutoff_pair_with_all_forces(si_cutoff_pair: Phono3py):
    """Test that a pair beyond the cutoff with nonzero forces is not excluded."""
    yaml_dict = yaml.safe_load(_get_yaml_str(si_cutoff_pair))
    pairs = yaml_dict["displacement_pairs"][0]["paired_with"]
    pairs_beyond = [d2 for d2 in pairs if d2["pair_distance"] > 5]
    for d2 in pairs_beyond:
        del d2["included"]
    pairs_beyond[0]["forces"][0][0] = 1e-5

    dataset = load_phono3py_yaml(yaml_dict).dataset
    excluded = [not d2.get("included", True) for d2 in _get_second_atoms(dataset)]
    assert sum(excluded) == len(pairs_beyond) - 1
    assert not excluded[pairs.index(pairs_beyond[0])]


def _get_second_atoms(dataset: dict) -> list[dict]:
    return [d2 for d1 in dataset["first_atoms"] for d2 in d1["second_atoms"]]


def _get_yaml_str(ph3: Phono3py, without_forces: bool = False) -> str:
    """Return phono3py.yaml with forces.

    If without_forces is True, the excluded pairs have no forces.

    """
    ph3py_yaml = ph3.to_phono3py_yaml(settings={"force_sets": True})
    ph3py_yaml.dataset = copy.deepcopy(ph3.dataset)
    if without_forces:
        for d2 in _get_second_atoms(ph3py_yaml.dataset):
            if not d2["included"]:
                del d2["forces"]
    return str(ph3py_yaml)


def _test_write_phono3py_yaml_extra(phonon3: Phono3py):
    settings = {
        "force_sets": True,
        "displacements": True,
        "force_constants": True,
        "born_effective_charge": True,
        "dielectric_constant": True,
    }
    ph3py_yaml = phonon3.to_phono3py_yaml(settings=settings)
    ph3py_yaml_test = Phono3pyYaml()
    ph3py_yaml_test._data = load_phono3py_yaml(
        yaml.safe_load(StringIO(str(ph3py_yaml))), calculator=ph3py_yaml.calculator
    )
    np.testing.assert_allclose(
        ph3py_yaml.force_constants, ph3py_yaml_test.force_constants, atol=1e-8
    )

    if ph3py_yaml.nac_params is not None:
        np.testing.assert_allclose(
            ph3py_yaml.nac_params["born"], ph3py_yaml_test.nac_params["born"], atol=1e-8
        )
        np.testing.assert_allclose(
            ph3py_yaml.nac_params["dielectric"],
            ph3py_yaml_test.nac_params["dielectric"],
            atol=1e-8,
        )
        np.testing.assert_allclose(
            ph3py_yaml.nac_params["factor"],
            ph3py_yaml_test.nac_params["factor"],
            atol=1e-8,
        )

    disps, forces = get_displacements_and_forces(ph3py_yaml.dataset)
    disps_test, forces_test = get_displacements_and_forces(ph3py_yaml_test.dataset)
    np.testing.assert_allclose(forces, forces_test, atol=1e-8)
    np.testing.assert_allclose(disps, disps_test, atol=1e-8)

    if ph3py_yaml.phonon_dataset is not None:
        disps, forces = get_displacements_and_forces(ph3py_yaml.phonon_dataset)
        disps_test, forces_test = get_displacements_and_forces(
            ph3py_yaml_test.phonon_dataset
        )
        np.testing.assert_allclose(forces, forces_test, atol=1e-8)
        np.testing.assert_allclose(disps, disps_test, atol=1e-8)


def _get_unitcell(filename):
    phpy_yaml = Phono3pyYaml().read(filename)
    return phpy_yaml.unitcell
