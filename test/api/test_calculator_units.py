"""Tests of physical units of calculators.

The values in Phono3py are in angstrom and eV for every calculator. The name of
the calculator selects the units of the files that are read and written.

"""

from __future__ import annotations

import copy
import os
import pathlib
import warnings

import numpy as np
import pytest
from phonopy.physical_units import (
    CalculatorPhysicalUnits,
    get_calculator_physical_units,
    get_physical_units,
)
from phonopy.structure.atoms import PhonopyAtoms

import phono3py
from phono3py import Phono3py
from phono3py.cui.create_supercells import (
    Phono3pyCellInfoResult,
    create_phono3py_supercells,
)
from phono3py.cui.settings import Phono3pySettings
from phono3py.interface.phono3py_yaml import Phono3pyYaml

cwd = pathlib.Path(__file__).parent

# Different combinations of the units of length, force and energy.
CALCULATORS = ["qe", "wien2k", "abinit", "cp2k"]
CUTOFF_DISTANCE = 4.0


@pytest.fixture(scope="module")
def si_type1() -> Phono3py:
    """Return Phono3py of Si with type-1 datasets of fc3 and fc2 in A and eV."""
    ph3 = phono3py.load(
        cwd / ".." / "phono3py_params_Si-111-222-fd.yaml.xz",
        produce_fc=False,
        log_level=0,
    )
    assert ph3.dataset is not None
    ph3.dataset["cutoff_distance"] = CUTOFF_DISTANCE  # type: ignore[typeddict-unknown-key]
    return ph3


@pytest.fixture(scope="module")
def si_type2() -> Phono3py:
    """Return Phono3py of Si with type-2 datasets of fc3 and fc2 in A and eV."""
    return phono3py.load(
        cwd / ".." / "phono3py_params_Si-111-222-rd.yaml.xz",
        produce_fc=False,
        log_level=0,
    )


@pytest.mark.parametrize("calculator", CALCULATORS)
@pytest.mark.parametrize("dataset_type", ["si_type1", "si_type2"])
def test_load(
    request: pytest.FixtureRequest,
    tmp_path: pathlib.Path,
    dataset_type: str,
    calculator: str,
):
    """Values in the units of the calculator are converted to A and eV."""
    ref = request.getfixturevalue(dataset_type)
    filename = tmp_path / "params.yaml"
    _write_yaml(ref, calculator, filename)
    ph3 = phono3py.load(filename, produce_fc=False, log_level=0)
    assert ph3.calculator == calculator
    _assert_same_values(ph3, ref)


@pytest.mark.parametrize("calculator", CALCULATORS)
@pytest.mark.parametrize("dataset_type", ["si_type1", "si_type2"])
def test_save(
    request: pytest.FixtureRequest,
    tmp_path: pathlib.Path,
    dataset_type: str,
    calculator: str,
):
    """Values are written in the units of the calculator.

    The values in Phono3py are not changed by save, and the saved file gives
    them again.

    """
    ref = request.getfixturevalue(dataset_type)
    original, saved = tmp_path / "original.yaml", tmp_path / "saved.yaml"
    _write_yaml(ref, calculator, original)
    ph3 = phono3py.load(original, produce_fc=False, log_level=0)
    ph3.save(saved)
    _assert_same_values(ph3, ref)

    yaml_original, yaml_saved = Phono3pyYaml(), Phono3pyYaml()
    yaml_original.read(original)
    yaml_saved.read(saved)
    assert yaml_saved.calculator == calculator
    for name in ("unitcell", "primitive", "supercell", "phonon_supercell"):
        _assert_same_cell(getattr(yaml_saved, name), getattr(yaml_original, name))
    _assert_same_dataset(yaml_saved.dataset, yaml_original.dataset)
    _assert_same_dataset(yaml_saved.phonon_dataset, yaml_original.phonon_dataset)
    # Atoms of the unit cell, supercell and phonon supercell have this key.
    n_atoms = len(ref.unitcell) + len(ref.supercell) + len(ref.phonon_supercell)
    assert saved.read_text().count("reduced_to:") == n_atoms

    _assert_same_values(phono3py.load(saved, produce_fc=False, log_level=0), ref)


@pytest.mark.parametrize("calculator", CALCULATORS)
def test_save_force_constants(
    si_type1: Phono3py, tmp_path: pathlib.Path, calculator: str
):
    """fc2 is written in the unit of the calculator, and ph3.fc2 is unchanged."""
    filename = tmp_path / "params.yaml"
    _write_yaml(si_type1, calculator, filename)
    ph3 = phono3py.load(filename, produce_fc=False, log_level=0)
    fc2 = np.random.default_rng(0).random((2, len(ph3.phonon_supercell), 3, 3))
    ph3.fc2 = fc2.copy()
    ph3.save(filename, settings={"force_constants": True})
    np.testing.assert_array_equal(ph3.fc2, fc2)

    ph3_yaml = Phono3pyYaml()
    ph3_yaml.read(filename)
    units = get_calculator_physical_units(calculator)
    np.testing.assert_allclose(
        ph3_yaml.force_constants * units.force_to_eVperA / units.distance_to_A,
        fc2,
        atol=1e-9,
    )


@pytest.mark.parametrize("calculator", [None, *CALCULATORS])
def test_load_nac_params_without_factor(
    si_type1: Phono3py, tmp_path: pathlib.Path, calculator: str | None
):
    """The NAC factor is for A and eV, and it is kept by save."""
    filename = tmp_path / "params.yaml"
    _write_yaml(si_type1, calculator, filename)
    nac_params = {"born": np.zeros((2, 3, 3)), "dielectric": np.eye(3) * 12}
    ph3 = phono3py.load(
        filename,
        nac_params=nac_params,  # type: ignore[arg-type]
        produce_fc=False,
        log_level=0,
    )
    units = get_physical_units()
    factor = pytest.approx(units.Hartree * units.Bohr)
    assert ph3.nac_params is not None
    assert ph3.nac_params["factor"] == factor

    ph3.save(filename)
    ph3 = phono3py.load(filename, produce_fc=False, log_level=0)
    assert ph3.nac_params is not None
    assert ph3.nac_params["factor"] == factor


@pytest.mark.parametrize("calculator", ["qe", "abinit", "turbomole"])
@pytest.mark.parametrize("cutoff_by", [None, "cutoff_pair_distance", "symfc"])
def test_create_phono3py_supercells(
    si_type1: Phono3py,
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    recwarn: pytest.WarningsRecorder,
    calculator: str,
    cutoff_by: str | None,
):
    """Distances given to phono3py-init are in the length unit of the calculator.

    The displacements and the cutoff distance are written in the same unit, and
    they are in A in Phono3py.

    """
    monkeypatch.chdir(tmp_path)
    to_A = get_calculator_physical_units(calculator).distance_to_A
    unitcell = _scale_cell(si_type1.unitcell, 1 / to_A)
    settings = Phono3pySettings()
    settings.displacement_distance = 0.05
    settings.create_displacements = True
    # Pair distances of Si 1x1x1: 2.37, 3.87, 4.53 A, ...
    cutoff = 3.0 / to_A
    if cutoff_by == "cutoff_pair_distance":
        settings.cutoff_pair_distance = cutoff
    elif cutoff_by == "symfc":
        settings.fc_calculator = "symfc"
        settings.fc_calculator_options = f"cutoff = {cutoff}"
    ph3 = create_phono3py_supercells(
        Phono3pyCellInfoResult(
            unitcell=unitcell,
            supercell_matrix=np.eye(3, dtype="int64"),
            primitive_matrix="F",
            phonon_supercell_matrix=np.eye(3, dtype="int64") * 2,
            optional_structure_info=_get_structure_info(calculator),
            interface_mode=calculator,
        ),
        settings,
        1e-5,
        interface_mode=calculator,
        log_level=0,
    )
    _assert_same_cell(unitcell, _scale_cell(si_type1.unitcell, 1 / to_A))
    _assert_same_cell(ph3.unitcell, si_type1.unitcell)
    assert ph3.calculator == calculator
    assert not [w for w in recwarn if "in angstrom and eV" in str(w.message)]

    ph3.save("phono3py_disp.yaml")
    ph3_yaml = Phono3pyYaml()
    ph3_yaml.read("phono3py_disp.yaml")
    _assert_same_cell(ph3_yaml.unitcell, unitcell)
    for dataset, length, cutoff_ref in (
        (ph3_yaml.dataset, 0.05, cutoff),
        (ph3.dataset, 0.05 * to_A, 3.0),
    ):
        d1 = dataset["first_atoms"][0]
        np.testing.assert_allclose(np.linalg.norm(d1["displacement"]), length)
        included = [d2.get("included", True) for d2 in d1["second_atoms"]]
        if cutoff_by is None:
            assert "cutoff_distance" not in dataset
            assert all(included)
        else:
            assert dataset["cutoff_distance"] == pytest.approx(cutoff_ref)
            assert 0 < sum(included) < len(included)
            for d2, is_included in zip(d1["second_atoms"], included, strict=True):
                assert is_included == (d2["pair_distance"] < cutoff_ref)

    for dataset, length in (
        (ph3_yaml.phonon_dataset, 0.05),
        (ph3.phonon_dataset, 0.05 * to_A),
    ):
        d1 = dataset["first_atoms"][0]
        np.testing.assert_allclose(np.linalg.norm(d1["displacement"]), length)

    if calculator == "qe":
        for name, dim in (
            ("supercell.in", 1),
            ("supercell-00001.in", 1),
            ("supercell_fc2.in", 2),
            ("supercell_fc2-00001.in", 2),
        ):
            lines = pathlib.Path(name).read_text().splitlines()
            i = next(i for i, line in enumerate(lines) if "CELL_PARAMETERS" in line)
            lattice = [
                [float(x) for x in line.split()] for line in lines[i + 1 : i + 4]
            ]
            assert "bohr" in lines[i]
            np.testing.assert_allclose(lattice, unitcell.cell * dim, atol=1e-10)


@pytest.mark.parametrize("calculator", [None, "vasp", "crystal", "lammps", "unknown"])
def test_no_warning_without_unit_conversion(si_type1: Phono3py, calculator: str | None):
    """No warning is given when the units of the calculator are A and eV."""
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        Phono3py(si_type1.unitcell, primitive_matrix="F", calculator=calculator)


@pytest.mark.parametrize("calculator", CALCULATORS)
def test_warning_of_units(si_type1: Phono3py, tmp_path: pathlib.Path, calculator: str):
    """Only Phono3py called directly warns that its values are in A and eV."""
    with pytest.warns(UserWarning, match="in angstrom and eV") as record:
        Phono3py(si_type1.unitcell, primitive_matrix="F", calculator=calculator)
    assert record[0].filename == __file__

    filename = tmp_path / "params.yaml"
    _write_yaml(si_type1, calculator, filename)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        phono3py.load(filename, produce_fc=False, log_level=0)


def _get_structure_info(calculator: str) -> tuple:
    """Return the information of the unit cell file used to write supercells."""
    if calculator == "qe":
        return ("unitcell.in", {"Si": "Si.UPF"})
    return ("unitcell",)


def _write_yaml(
    ph3: Phono3py, calculator: str | None, filename: str | os.PathLike
) -> None:
    """Write the data of ph3, in A and eV, in the units of the calculator."""
    units = get_calculator_physical_units(calculator)
    ph3_yaml = Phono3pyYaml(
        physical_units=units, settings={"force_sets": True, "displacements": True}
    )
    ph3_yaml.calculator = calculator
    for name in (
        "unitcell",
        "primitive",
        "supercell",
        "phonon_primitive",
        "phonon_supercell",
    ):
        cell = _scale_cell(getattr(ph3, name), 1 / units.distance_to_A)
        setattr(ph3_yaml, name, cell)
    for name in ("supercell_matrix", "primitive_matrix", "phonon_supercell_matrix"):
        setattr(ph3_yaml, name, getattr(ph3, name))
    ph3_yaml.dataset = _scale_dataset(ph3.dataset, units)
    ph3_yaml.phonon_dataset = _scale_dataset(ph3.phonon_dataset, units)
    pathlib.Path(filename).write_text(str(ph3_yaml))


def _scale_cell(cell: PhonopyAtoms, factor: float) -> PhonopyAtoms:
    scaled_cell = cell.copy()
    scaled_cell.cell = scaled_cell.cell * factor
    return scaled_cell


def _scale_dataset(dataset, units: CalculatorPhysicalUnits):
    """Return dataset in the units of the calculator."""
    to_length = 1 / units.distance_to_A
    factors = {
        "displacement": to_length,
        "displacements": to_length,
        "pair_distance": to_length,
        "cutoff_distance": to_length,
        "forces": 1 / units.force_to_eVperA,
        "supercell_energy": 1 / units.energy_to_eV,
        "supercell_energies": 1 / units.energy_to_eV,
    }
    dataset = copy.deepcopy(dataset)
    first_atoms = dataset.get("first_atoms", [])
    second_atoms = [d2 for d1 in first_atoms for d2 in d1.get("second_atoms", [])]
    for data in [dataset, *first_atoms, *second_atoms]:
        for key in factors.keys() & data.keys():
            data[key] = np.array(data[key]) * factors[key]
    return dataset


def _assert_same_values(ph3: Phono3py, ref: Phono3py) -> None:
    for name in ("unitcell", "primitive", "supercell", "phonon_supercell"):
        _assert_same_cell(getattr(ph3, name), getattr(ref, name))
    _assert_same_dataset(ph3.dataset, ref.dataset)
    _assert_same_dataset(ph3.phonon_dataset, ref.phonon_dataset)


def _assert_same_cell(cell: PhonopyAtoms, ref: PhonopyAtoms) -> None:
    np.testing.assert_allclose(cell.cell, ref.cell, atol=1e-10)
    np.testing.assert_allclose(cell.scaled_positions, ref.scaled_positions, atol=1e-10)
    assert cell.symbols == ref.symbols


def _assert_same_dataset(dataset, ref) -> None:
    """Compare datasets within the digits written in the files."""
    assert dataset.keys() == ref.keys()
    for key, value in ref.items():
        if key in ("first_atoms", "second_atoms"):
            assert len(dataset[key]) == len(value)
            for d, d_ref in zip(dataset[key], value, strict=True):
                _assert_same_dataset(d, d_ref)
        else:
            np.testing.assert_allclose(
                dataset[key], value, rtol=0, atol=3e-7, err_msg=key
            )
