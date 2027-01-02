# SPDX-License-Identifier: BSD-3-Clause
"""phono3py_yaml reader and writer."""

from __future__ import annotations

import dataclasses
import os
import typing
import warnings
from typing import Any, cast

import numpy as np
from numpy.typing import NDArray
from phonopy.harmonic.displacement import DisplacementDataset, Type2DisplacementDataset
from phonopy.interface.phonopy_yaml import (
    PhonopyYaml,
    PhonopyYamlData,
    PhonopyYamlDumperBase,
    PhonopyYamlLoaderBase,
    load_yaml,
)
from phonopy.physical_units import CalculatorPhysicalUnits
from phonopy.structure.atoms import PhonopyAtoms
from phonopy.structure.cells import Primitive, Supercell

from phono3py.phonon3.displacement_fc3 import (
    Fc3DisplacementDataset,
    Fc3FirstAtomDisplacementWithForces,
    Fc3Type1DisplacementDataset,
    SecondAtomDisplacementWithForces,
)


@dataclasses.dataclass
class Phono3pyYamlData(PhonopyYamlData):
    """Phono3pyYaml data structure."""

    command_name: str = "phono3py"
    dataset: Fc3DisplacementDataset | None = None
    phonon_supercell_matrix: NDArray[np.int64] | None = None
    phonon_dataset: DisplacementDataset | None = None
    phonon_supercell: Supercell | PhonopyAtoms | None = None
    phonon_primitive: Primitive | PhonopyAtoms | None = None


class Phono3pyYamlLoader(PhonopyYamlLoaderBase):
    """Phono3pyYaml loader."""

    def __init__(
        self,
        yaml_data: dict,
        configuration: dict | None = None,
        calculator: str | None = None,
        physical_units: CalculatorPhysicalUnits | None = None,
    ) -> None:
        """Init method.

        Parameters
        ----------
        yaml_data : dict

        """
        self._yaml = yaml_data
        self._data: Phono3pyYamlData = Phono3pyYamlData(
            configuration=configuration,
            calculator=calculator,
            physical_units=physical_units,
        )

    @property
    def data(self) -> Phono3pyYamlData:
        """Return Phono3pyYamlData instance."""
        return self._data

    def parse(self) -> Phono3pyYamlLoader:
        """Yaml dict is parsed. See docstring of this class."""
        super().parse()
        self._parse_fc3_dataset()
        return self

    def _parse_all_cells(self) -> None:
        """Parse all cells.

        This method override PhonopyYaml._parse_all_cells.

        """
        super()._parse_all_cells()
        if "phonon_supercell_matrix" in self._yaml:
            self._data.phonon_supercell_matrix = np.array(
                self._yaml["phonon_supercell_matrix"], dtype="int64", order="C"
            )
            if "phonon_primitive_cell" in self._yaml:
                self._data.phonon_primitive = self._parse_cell(
                    self._yaml["phonon_primitive_cell"]
                )
            if "phonon_supercell" in self._yaml:
                self._data.phonon_supercell = self._parse_cell(
                    self._yaml["phonon_supercell"]
                )

    def _parse_dataset(self) -> None:
        """Parse phonon_dataset.

        This method override PhonopyYaml._parse_dataset.

        Phonon_displacements in type1 in old format is represented in yaml by

        displacements:

        But displacements (for fc3) in type2 in old format is also represented
        by

        displacements:

        Therefore, these have to be distinguished by phonon_supercell_matrix.

        In new format of type1

        displacements: -> phonon_displacements:

        and displacements: of type2 is put under phonon_dataset: block.

        """
        if (
            self._data.phonon_supercell_matrix is not None
            and "phonon_displacements" not in self._yaml
            and "displacements" in self._yaml
        ):  # old type1
            self._data.phonon_dataset = self._get_dataset(
                cast(PhonopyAtoms, self._data.phonon_supercell)
            )
            warnings.warn(
                "This phono3py.yaml format will be deprecated. "
                "Please update to the new format.",
                DeprecationWarning,
                stacklevel=2,
            )
        else:
            self._data.phonon_dataset = self._get_dataset(
                cast(PhonopyAtoms, self._data.phonon_supercell), key_prefix="phonon_"
            )

    def _parse_fc3_dataset(self) -> None:
        """Parse force dataset for fc3.

        'duplicates' can be either dict (<v1.21) or list in phono3py.yaml.
        From v1.21, it was changed to list of list because
        dict with a key of int type is not allowed in JSON.

        "displacements" gives type-II fc3 dataset at v2.2 or later, although
        it gave phonon-dataset at versions older than v2.2.

        """
        dataset: Fc3DisplacementDataset | None = None
        if "displacement_pairs" in self._yaml:
            disp = self._yaml["displacement_pairs"][0]
            if isinstance(disp, dict):  # type1
                assert self._data.supercell is not None
                dataset = self._parse_fc3_dataset_type1(len(self._data.supercell))

                if "displacement_pair_info" in self._yaml and dataset is not None:
                    info_yaml = self._yaml["displacement_pair_info"]
                    if "cutoff_pair_distance" in info_yaml:
                        dataset["cutoff_distance"] = info_yaml["cutoff_pair_distance"]
                    if "duplicated_supercell_ids" in info_yaml:
                        dataset["duplicates"] = info_yaml["duplicated_supercell_ids"]

                if dataset is not None:
                    _complete_excluded_pairs(dataset)

            elif isinstance(disp, list):  # very old type2
                warnings.warn(
                    "This phono3py.yaml format will be deprecated. "
                    "Please update to the new format.",
                    DeprecationWarning,
                    stacklevel=2,
                )
                if "displacement" in disp[0]:
                    dataset = cast(
                        Type2DisplacementDataset, self._parse_force_sets_type2()
                    )

        if dataset is None:  # type2 and old type2
            if "displacements" in self._yaml:
                warnings.warn(
                    "This phono3py.yaml format will be deprecated. "
                    "Please update to the new format.",
                    DeprecationWarning,
                    stacklevel=2,
                )
            self._data.dataset = cast(
                Type2DisplacementDataset, self._get_dataset(self._data.supercell)
            )
        else:  # type1
            self._data.dataset = dataset

    def _parse_fc3_dataset_type1(self, natom: int) -> Fc3Type1DisplacementDataset:
        """Parse fc3 type1-dataset."""
        dataset: Fc3Type1DisplacementDataset = {"natom": natom, "first_atoms": []}
        disp2_id = len(self._yaml["displacement_pairs"])
        for disp1_id, d1 in enumerate(self._yaml["displacement_pairs"]):
            data1 = {
                "number": d1["atom"] - 1,
                "displacement": np.array(d1["displacement"], dtype="double"),
                "second_atoms": [],
            }
            if "displacement_id" in d1:
                d1_id = d1["displacement_id"]
                if disp1_id + 1 != d1_id:
                    msg = f"{d1_id} != {disp1_id + 1}. Dataset may be broken."
                    raise RuntimeError(msg)
                data1["id"] = d1_id
            if "forces" in d1:
                data1["forces"] = np.array(d1["forces"], dtype="double", order="C")
            if "supercell_energy" in d1:
                data1["supercell_energy"] = d1["supercell_energy"]
            d2_list = d1.get("paired_with")
            if d2_list is None:  # backward compatibility
                d2_list = d1.get("second_atoms")
            assert d2_list is not None
            for d2 in d2_list:
                data1_typed = cast(Fc3FirstAtomDisplacementWithForces, data1)
                if "displacements" in d2:
                    disp2_id = self._parse_fc3_dataset_type1_without_forces(
                        data1_typed, d2, disp2_id
                    )
                else:
                    disp2_id = self._parse_fc3_dataset_type1_with_disp_pairs(
                        data1_typed, d2, disp2_id
                    )

            dataset["first_atoms"].append(
                cast(Fc3FirstAtomDisplacementWithForces, data1)
            )
        return dataset

    def _parse_fc3_dataset_type1_with_disp_pairs(
        self,
        data1: Fc3FirstAtomDisplacementWithForces,
        d2: dict[str, Any],
        disp2_id: int,
    ) -> int:
        """Parse fc3 type1-dataset with lists of displacement pairs.

        One displacement can couple with one force-set.

        """
        second_atom_dict: SecondAtomDisplacementWithForces = {
            "number": d2["atom"] - 1,
            "displacement": np.array(d2["displacement"], dtype="double"),
        }
        if "forces" in d2:
            second_atom_dict.update(
                {"forces": np.array(d2["forces"], dtype="double", order="C")}
            )
        if "displacement_id" in d2:
            d2_id = d2["displacement_id"]
            if disp2_id + 1 != d2_id:
                msg = f"{d2_id} != {disp2_id + 1}. Dataset may be broken."
                raise RuntimeError(msg)
            second_atom_dict["id"] = d2_id
        if "pair_distance" in d2:
            second_atom_dict["pair_distance"] = d2["pair_distance"]
        if "included" in d2:
            second_atom_dict["included"] = d2["included"]
        if "supercell_energy" in d2:
            second_atom_dict["supercell_energy"] = d2["supercell_energy"]
        disp2_id += 1
        data1["second_atoms"].append(second_atom_dict)
        return disp2_id

    def _parse_fc3_dataset_type1_without_forces(
        self,
        data1: Fc3FirstAtomDisplacementWithForces,
        d2: dict[str, Any],
        disp2_id: int,
    ) -> int:
        """Parse fc3 type1-dataset that doesn't have forces in it.

        Displacements are stored in `displacements` as a list.

        """
        disps: list[SecondAtomDisplacementWithForces] = [
            {
                "number": d2["atom"] - 1,
                "displacement": np.array(disp, dtype="double"),
            }
            for disp in d2["displacements"]
        ]
        if "pair_distance" in d2:
            for d2_dict in disps:
                d2_dict["pair_distance"] = d2["pair_distance"]
        if "included" in d2:
            for d2_dict in disps:
                d2_dict["included"] = d2["included"]
        if "displacement_ids" in d2:
            for d2_id, d2_dict in zip(d2["displacement_ids"], disps, strict=True):
                if disp2_id + 1 != d2_id:
                    msg = f"{d2_id} != {disp2_id + 1}. Dataset may be broken."
                    raise RuntimeError(msg)
                d2_dict["id"] = d2_id
                disp2_id += 1
        else:
            disp2_id += len(disps)
        data1["second_atoms"] += disps
        return disp2_id


class Phono3pyYamlDumper(PhonopyYamlDumperBase):
    """Phono3pyYaml dumper."""

    _default_dumper_settings = {
        "force_sets": True,
        "displacements": True,
        "force_constants": False,
        "born_effective_charge": True,
        "dielectric_constant": True,
    }

    def __init__(
        self, data: Phono3pyYamlData, dumper_settings: dict | None = None
    ) -> None:
        """Init method."""
        self._data: Phono3pyYamlData = data
        self._init_dumper_settings(dumper_settings)

    def _cell_info_yaml_lines(self) -> list[str]:
        """Get YAML lines for information of cells.

        This method override PhonopyYaml._cell_info_yaml_lines.

        """
        lines = super()._cell_info_yaml_lines()
        if self._data.phonon_supercell_matrix is not None:
            lines += self._supercell_matrix_yaml_lines(
                self._data.phonon_supercell_matrix, "phonon_supercell_matrix"
            )
            lines += self._primitive_yaml_lines(
                self._data.phonon_primitive, "phonon_primitive_cell"
            )
            lines += self._phonon_supercell_yaml_lines()
        return lines

    def _phonon_supercell_yaml_lines(self) -> list[str]:
        lines = []
        if self._data.phonon_supercell is not None:
            s2p_map = getattr(self._data.phonon_primitive, "s2p_map", None)
            lines += self._cell_yaml_lines(
                self._data.phonon_supercell, "phonon_supercell", s2p_map
            )
            lines.append("")
        return lines

    def _nac_yaml_lines(self) -> list[str]:
        """Get YAML lines for parameters of non-analytical term correction.

        This method override PhonopyYaml._nac_yaml_lines.

        """
        if self._data.phonon_primitive is not None:
            return self._nac_yaml_lines_given_symbols(
                self._data.phonon_primitive.symbols
            )
        else:
            assert self._data.primitive is not None
            return self._nac_yaml_lines_given_symbols(self._data.primitive.symbols)

    def _displacements_yaml_lines(self, with_forces: bool = False) -> list[str]:
        """Get YAML lines for phonon_dataset and dataset.

        This method override PhonopyYaml._displacements_yaml_lines.
        PhonopyYaml._displacements_yaml_lines_2types is written
        to be also used by Phono3pyYaml.

        """
        lines = []
        if self._data.phonon_dataset is not None:
            lines += self._displacements_yaml_lines_2types(
                self._data.phonon_dataset,
                with_forces=with_forces,
                key_prefix="phonon_",
            )
            lines.append("")
        if self._data.dataset is not None:
            lines += self._fc3_displacements_yaml_lines_2types(
                self._data.dataset, with_forces=with_forces
            )
        return lines

    def _fc3_displacements_yaml_lines_2types(
        self,
        dataset: Fc3DisplacementDataset,
        with_forces: bool = False,
        key_prefix: str = "",
    ) -> list[str]:
        """Choose yaml writer depending on the dataset type."""
        if "first_atoms" in dataset:
            return displacements_yaml_lines_type1(
                dataset, with_forces=with_forces, key_prefix=key_prefix
            )
        elif "displacements" in dataset:
            return self._displacements_yaml_lines_type2(
                dataset, with_forces=with_forces, key_prefix=key_prefix
            )
        return []


class Phono3pyYaml(PhonopyYaml):
    """phono3py.yaml reader and writer.

    Details are found in the docstring of PhonopyYaml.
    The common usages are as follows:

    1. Read phono3py.yaml file.
        p3yml = Phono3pyYaml()
        p3yml.read(filename)
    2. Parse yaml dict of phono3py.yaml.
        with open("phono3py.yaml", 'r') as f:
            p3yml.yaml_data = yaml.load(f, Loader=yaml.CLoader)
            p3yml.parse()
    3. Save stored data in Phono3pyYaml instance into a text file in yaml.
        with open(filename, 'w') as w:
            w.write(str(ph3py_yaml))

    """

    default_filenames = ("phono3py_disp.yaml", "phono3py.yaml")
    command_name = "phono3py"

    def __init__(
        self,
        configuration: dict | None = None,
        calculator: str | None = None,
        physical_units: CalculatorPhysicalUnits | None = None,
        settings: dict | None = None,
    ) -> None:
        """Init method."""
        self._data: Phono3pyYamlData = Phono3pyYamlData(
            configuration=configuration,
            calculator=calculator,
            physical_units=physical_units,
        )
        self._dumper_settings = settings

    @property
    def dataset(self) -> Fc3DisplacementDataset | None:
        """Return dataset of fc3 calculation."""
        return self._data.dataset

    @dataset.setter
    def dataset(self, value: Fc3DisplacementDataset | None):
        """Set dataset of fc3 calculation."""
        self._data.dataset = value

    @property
    def phonon_primitive(self) -> PhonopyAtoms | None:
        """Return phonon primitive cell of phonopy calculation."""
        return self._data.phonon_primitive

    @phonon_primitive.setter
    def phonon_primitive(self, value: PhonopyAtoms):
        """Set phonon primitive cell of phonopy calculation."""
        self._data.phonon_primitive = value

    @property
    def phonon_supercell(self) -> PhonopyAtoms | None:
        """Return phonon supercell of phonopy calculation."""
        return self._data.phonon_supercell

    @phonon_supercell.setter
    def phonon_supercell(self, value: PhonopyAtoms):
        """Set phonon supercell of phonopy calculation."""
        self._data.phonon_supercell = value

    @property
    def phonon_dataset(self) -> DisplacementDataset | None:
        """Return phonon dataset of fc2 calculation."""
        return self._data.phonon_dataset

    @phonon_dataset.setter
    def phonon_dataset(self, value: DisplacementDataset | None):
        """Set phonon dataset of fc2 calculation."""
        self._data.phonon_dataset = value

    @property
    def phonon_supercell_matrix(self) -> NDArray[np.int64] | None:
        """Return phonon supercell matrix of phonopy calculation."""
        return self._data.phonon_supercell_matrix

    @phonon_supercell_matrix.setter
    def phonon_supercell_matrix(self, value: NDArray[np.int64]):
        """Set supercell matrix of phonopy calculation."""
        self._data.phonon_supercell_matrix = np.array(value, dtype="int64", order="C")

    def __str__(self) -> str:
        """Return string text of yaml output."""
        ph3yml_dumper = Phono3pyYamlDumper(
            self._data, dumper_settings=self._dumper_settings
        )
        return "\n".join(ph3yml_dumper.get_yaml_lines())

    def read(self, filename: str | os.PathLike | typing.IO) -> Phono3pyYaml:
        """Read Phono3pyYaml file."""
        self._data = read_phono3py_yaml(
            filename,
            configuration=self._data.configuration,
            calculator=self._data.calculator,
            physical_units=self._data.physical_units,
        )
        return self


def displacements_yaml_lines_type1(
    dataset: Fc3Type1DisplacementDataset,
    with_forces: bool = False,
    key_prefix: str = "",
) -> list[str]:
    """Get YAML lines for type1 phonon_dataset and dataset.

    This is a function but not class method because used by other function.

    """
    id_offset = len(dataset["first_atoms"])

    if "second_atoms" in dataset["first_atoms"][0]:
        lines = ["displacement_pairs:"]
    else:
        lines = [f"{key_prefix}displacements:"]
    for disp1_id, d1 in enumerate(dataset["first_atoms"]):
        lines.append("- atom: %4d" % (d1["number"] + 1))
        lines.append("  displacement:")
        lines.append("    [ %19.16f, %19.16f, %19.16f ]" % tuple(d1["displacement"]))
        if "id" in d1:
            assert disp1_id + 1 == d1["id"]
        lines.append(f"  displacement_id: {disp1_id + 1}")
        if with_forces and "forces" in d1:
            lines.append("  forces:")
            for v in d1["forces"]:
                lines.append("  - [ %19.16f, %19.16f, %19.16f ]" % tuple(v))
            if "supercell_energy" in d1:
                lines.append(
                    "  supercell_energy: {energy:.8f}".format(
                        energy=d1["supercell_energy"]
                    )
                )
        if "second_atoms" in d1:
            ret_lines, id_offset = _second_displacements_yaml_lines(
                d1["second_atoms"], id_offset, with_forces=with_forces
            )
            lines += ret_lines
    lines.append("")

    if "second_atoms" in dataset["first_atoms"][0]:
        lines += _displacements_yaml_lines_type1_info(dataset)

    return lines


def _displacements_yaml_lines_type1_info(
    dataset: Fc3Type1DisplacementDataset,
) -> list[str]:
    """Return lines of displacement-pair summary."""
    n_single = len(dataset["first_atoms"])
    n_pair = 0
    n_included = 0
    for d1 in dataset["first_atoms"]:
        n_pair += len(d1["second_atoms"])
        for d2 in d1["second_atoms"]:
            if "included" not in d2:
                n_included += 1
            elif d2["included"]:
                n_included += 1

    lines = []
    lines.append("displacement_pair_info:")
    if "cutoff_distance" in dataset:
        lines.append("  cutoff_pair_distance: %11.8f" % dataset["cutoff_distance"])
    lines.append("  number_of_singles: %d" % n_single)
    lines.append("  number_of_pairs: %d" % n_pair)
    if "cutoff_distance" in dataset:
        lines.append("  number_of_pairs_in_cutoff: %d" % n_included)

    # 'duplicates' is dict, but written as a list of list in yaml.
    # See the docstring of _parse_fc3_dataset for the reason.
    if "duplicates" in dataset and dataset["duplicates"]:
        lines.append("  duplicated_supercell_ids: # 0 means perfect supercell")
        # Backward compatibility for dict type
        if isinstance(dataset["duplicates"], dict):
            for disp1_id, j in dataset["duplicates"].items():
                lines.append("  - [ %d, %d ]" % (int(disp1_id), j))
        else:
            for disp1_id, j in dataset["duplicates"]:
                lines.append("  - [ %d, %d ]" % (disp1_id, j))
        lines.append("")

    return lines


def _complete_excluded_pairs(dataset: Fc3Type1DisplacementDataset) -> None:
    """Complete information of the pairs excluded by the cutoff pair distance.

    The forces of the excluded pairs are not calculated. In memory, these pairs
    have ``included=False`` and zero forces, as they have when the forces are
    read from FORCES_FC3. Files with forces can lack one of the two:

    - Files written by phono3py-init with --sp have no forces.
    - Files written by Phono3py.save of v4.16 or before have zero forces but not
      ``included``. A pair is taken as excluded only when all its forces are
      zero, because a cutoff can be given also to a dataset in which the forces
      of all pairs were calculated.

    """
    cutoff_distance = dataset.get("cutoff_distance")
    for d1 in dataset["first_atoms"]:
        if "forces" not in d1:
            continue
        for d2 in d1["second_atoms"]:
            if "forces" not in d2:
                if not d2.get("included", True):
                    d2["forces"] = np.zeros(
                        (dataset["natom"], 3), dtype="double", order="C"
                    )
            elif (
                cutoff_distance is not None
                and "included" not in d2
                and "pair_distance" in d2
                and d2["pair_distance"] >= cutoff_distance
                and not np.any(d2["forces"])
            ):
                d2["included"] = False


def _second_displacements_yaml_lines(
    dataset2: list[SecondAtomDisplacementWithForces],
    id_offset: int,
    with_forces: bool = False,
) -> tuple[list[str], int]:
    lines = []
    disp2_id = id_offset
    # lines.append("  second_atoms:")
    lines.append("  paired_with:")
    numbers = np.array([d["number"] for d in dataset2])
    unique_numbers = np.unique(numbers)
    for i in unique_numbers:
        indices_eq_i = np.sort(np.where(numbers == i)[0])
        if with_forces and "forces" in dataset2[indices_eq_i[0]]:
            for j in indices_eq_i:
                disp2_id += 1
                lines.append("  - atom: %4d" % (i + 1))
                lines.append("    pair_distance: %.8f" % dataset2[j]["pair_distance"])
                if not dataset2[j].get("included", True):
                    lines.append("    included: false")
                lines.append("    displacement:")
                lines.append(
                    "      [ %19.16f, %19.16f, %19.16f ]"
                    % tuple(dataset2[j]["displacement"])
                )

                if "id" in dataset2[j]:
                    assert dataset2[j]["id"] == disp2_id
                lines.append("    displacement_id: %d" % disp2_id)

                lines.append("    forces:")
                for v in dataset2[j]["forces"]:
                    lines.append("    - [ %19.16f, %19.16f, %19.16f ]" % tuple(v))
                if "supercell_energy" in dataset2[j]:
                    lines.append(
                        "    supercell_energy: {energy:.8f}".format(
                            energy=dataset2[j]["supercell_energy"]
                        )
                    )
        else:
            lines.append("  - atom: %4d" % (i + 1))
            lines.append(
                "    pair_distance: %.8f" % dataset2[indices_eq_i[0]]["pair_distance"]
            )
            if "included" in dataset2[indices_eq_i[0]]:
                included = dataset2[indices_eq_i[0]]["included"]
                lines.append("    included: %s" % ("true" if included else "false"))
            disp_ids = []
            lines.append("    displacements:")
            for j in indices_eq_i:
                disp2_id += 1
                d = tuple(dataset2[j]["displacement"])
                lines.append("    - [ %19.16f, %19.16f, %19.16f ]" % d)
                if "id" in dataset2[j]:
                    assert dataset2[j]["id"] == disp2_id
                disp_ids.append(disp2_id)
            lines.append(
                "    displacement_ids: [ %s ]" % ", ".join(["%d" % j for j in disp_ids])
            )

    return lines, disp2_id


def read_phono3py_yaml(
    filename: str | os.PathLike | typing.IO,
    configuration: dict | None = None,
    calculator: str | None = None,
    physical_units: CalculatorPhysicalUnits | None = None,
) -> Phono3pyYamlData:
    """Read phono3py.yaml like file."""
    yaml_data = load_yaml(filename)
    if isinstance(yaml_data, str):
        msg = f'Could not load "{filename}" properly.'
        raise TypeError(msg)
    return load_phono3py_yaml(
        yaml_data,
        configuration=configuration,
        calculator=calculator,
        physical_units=physical_units,
    )


def load_phono3py_yaml(
    yaml_data: dict,
    configuration: dict | None = None,
    calculator: str | None = None,
    physical_units: CalculatorPhysicalUnits | None = None,
) -> Phono3pyYamlData:
    """Return Phono3pyYamlData instance loading yaml data.

    Parameters
    ----------
    yaml_data : dict

    """
    ph3yml_loader = Phono3pyYamlLoader(
        yaml_data,
        configuration=configuration,
        calculator=calculator,
        physical_units=physical_units,
    )
    ph3yml_loader.parse()
    return ph3yml_loader.data
