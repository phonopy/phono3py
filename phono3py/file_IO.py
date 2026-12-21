# SPDX-License-Identifier: BSD-3-Clause
"""File I/O methods."""

from __future__ import annotations

import os
import pathlib
import warnings
from collections.abc import Sequence
from typing import Any, Literal, TextIO

import h5py  # type: ignore[import-untyped]
import numpy as np
from numpy.typing import NDArray
from phonopy.cui.load_helper import read_force_constants_from_hdf5

# This import is deactivated for a while.
# from phonopy.file_IO import write_force_constants_to_hdf5
from phonopy.file_IO import (
    check_force_constants_indices,
    get_cell_from_disp_yaml,
    get_io_module_to_decompress,
    write_FORCE_SETS,
)
from phonopy.harmonic.displacement import DisplacementDataset, Type1DisplacementDataset
from phonopy.phonon.grid import BZGrid
from phonopy.structure.atoms import PhonopyAtoms

from phono3py import __version__
from phono3py.phonon3.displacement_fc3 import (
    Fc3DisplacementDataset,
    Fc3Type1DisplacementDataset,
)


def write_disp_fc3_yaml(
    dataset: dict,
    supercell: PhonopyAtoms,
    filename: str | os.PathLike = "disp_fc3.yaml",
) -> tuple[int, int]:
    """Write disp_fc3.yaml.

    This function should not be called from phono3py script from version 3.

    """
    warnings.warn(
        "write_disp_fc3_yaml() is deprecated.", DeprecationWarning, stacklevel=2
    )

    w = open(filename, "w")
    w.write("natom: %d\n" % dataset["natom"])

    num_first = len(dataset["first_atoms"])
    w.write("num_first_displacements: %d\n" % num_first)
    if "cutoff_distance" in dataset:
        w.write("cutoff_distance: %f\n" % dataset["cutoff_distance"])

    num_second = 0
    num_disp_files = 0
    for d1 in dataset["first_atoms"]:
        num_disp_files += 1
        num_second += len(d1["second_atoms"])
        for d2 in d1["second_atoms"]:
            if "included" in d2:
                if d2["included"]:
                    num_disp_files += 1
            else:
                num_disp_files += 1

    w.write("num_second_displacements: %d\n" % num_second)
    w.write("num_displacements_created: %d\n" % num_disp_files)

    if "duplicates" in dataset:
        w.write("duplicates:\n")
        for i, j in dataset["duplicates"]:
            w.write("- [ %d, %d ]\n" % (i, j))

    w.write("first_atoms:\n")
    count1 = 0
    count2 = len(dataset["first_atoms"])
    for disp1 in dataset["first_atoms"]:
        count1 += 1
        disp_cart1 = disp1["displacement"]
        w.write("- number: %5d\n" % (disp1["number"] + 1))
        w.write("  displacement:\n")
        w.write(
            "    [%20.16f,%20.16f,%20.16f ] # %05d\n"
            % (disp_cart1[0], disp_cart1[1], disp_cart1[2], count1)
        )
        w.write("  displacement_id: %d\n" % count1)
        w.write("  second_atoms:\n")

        included = None
        atom2_list = np.array(
            [disp2["number"] for disp2 in disp1["second_atoms"]], dtype=int
        )
        _, indices = np.unique(atom2_list, return_index=True)
        for atom2 in atom2_list[indices]:
            disp2_list = []
            for disp2 in disp1["second_atoms"]:
                if disp2["number"] == atom2:
                    disp2_list.append(disp2)

            disp2 = disp2_list[0]
            atom2 = disp2["number"]
            if "included" in disp2:
                included = disp2["included"]
            pair_distance = disp2["pair_distance"]
            w.write("  - number: %5d\n" % (atom2 + 1))
            w.write("    distance: %f\n" % pair_distance)
            if included is not None:
                if included:
                    w.write("    included: %s\n" % "true")
                else:
                    w.write("    included: %s\n" % "false")
            w.write("    displacements:\n")

            for disp2 in disp2_list:
                count2 += 1

                # Assert all disp2s belonging to same atom2 appear straight.
                assert disp2["id"] == count2

                disp_cart2 = disp2["displacement"]
                w.write(
                    "    - [%20.16f,%20.16f,%20.16f ] # %05d\n"
                    % (disp_cart2[0], disp_cart2[1], disp_cart2[2], count2)
                )

            ids = ["%d" % disp2["id"] for disp2 in disp2_list]
            w.write("    displacement_ids: [ %s ]\n" % ", ".join(ids))

    _write_cell_yaml(w, supercell)

    w.close()

    return num_first + num_second, num_disp_files


def write_disp_fc2_yaml(
    dataset: dict,
    supercell: PhonopyAtoms | None,
    filename: str | os.PathLike = "disp_fc2.yaml",
) -> int:
    """Write disp_fc2.yaml.

    This function should not be called from phono3py script from version 3.

    """
    warnings.warn(
        "write_disp_fc2_yaml() is deprecated.", DeprecationWarning, stacklevel=2
    )

    w = open(filename, "w")
    w.write("natom: %d\n" % dataset["natom"])

    num_first = len(dataset["first_atoms"])
    w.write("num_first_displacements: %d\n" % num_first)
    w.write("first_atoms:\n")
    for i, disp1 in enumerate(dataset["first_atoms"]):
        disp_cart1 = disp1["displacement"]
        w.write("- number: %5d\n" % (disp1["number"] + 1))
        w.write("  displacement:\n")
        w.write(
            "    [%20.16f,%20.16f,%20.16f ] # %05d\n"
            % (disp_cart1[0], disp_cart1[1], disp_cart1[2], i + 1)
        )

    if supercell is not None:
        _write_cell_yaml(w, supercell)

    w.close()

    return num_first


def write_FORCES_FC2(
    disp_dataset: DisplacementDataset,
    forces_fc2: Sequence[Sequence[Sequence[float]]]
    | Sequence[NDArray[np.double]]
    | NDArray[np.double]
    | None = None,
    fp: TextIO | None = None,
    filename: str | os.PathLike = "FORCES_FC2",
) -> None:
    """Write FORCES_FC2.

    fp : IO object, optional, default=None
        When this is given, FORCES_FC2 content is written into this IO object.

    """
    if fp is None:
        w: TextIO = open(filename, "w")
    else:
        w = fp

    if "first_atoms" in disp_dataset:
        for i, disp1 in enumerate(disp_dataset["first_atoms"]):
            w.write("# File: %-5d\n" % (i + 1))
            w.write("# %-5d " % (disp1["number"] + 1))
            w.write("%20.16f %20.16f %20.16f\n" % tuple(disp1["displacement"]))
            if "forces" in disp1 and forces_fc2 is None:
                force_set = disp1["forces"]
            else:
                force_set = forces_fc2[i]  # type: ignore[index]
            for forces in force_set:
                w.write("%15.10f %15.10f %15.10f\n" % tuple(forces))
    else:
        if "forces" in disp_dataset:
            write_FORCE_SETS(disp_dataset, filename="FORCES_FC2")
        else:
            if forces_fc2 is None:
                raise RuntimeError("No forces are found.")
            dataset = {}
            dataset["forces"] = forces_fc2
            dataset["displacements"] = disp_dataset["displacements"][: len(forces_fc2)]
            write_FORCE_SETS(dataset, filename="FORCES_FC2")

    if fp is None:
        w.close()


def write_FORCES_FC3(
    disp_dataset: Fc3DisplacementDataset,
    forces_fc3: Sequence[Sequence[Sequence[float]]]
    | Sequence[NDArray[np.double]]
    | NDArray[np.double]
    | None = None,
    fp: TextIO | None = None,
    filename: str | os.PathLike = "FORCES_FC3",
) -> None:
    """Write FORCES_FC3.

    fp : IO object, optional, default=None
        When this is given, FORCES_FC3 content is written into this IO object.

    """
    if "first_atoms" in disp_dataset:
        if fp is None:
            with open(filename, "w") as w:
                _write_FORCES_FC3_typeI(disp_dataset, w, forces_fc3=forces_fc3)
        else:
            _write_FORCES_FC3_typeI(disp_dataset, fp, forces_fc3=forces_fc3)
    else:
        if "forces" in disp_dataset:
            write_FORCE_SETS(disp_dataset, filename="FORCES_FC3")
        else:
            if forces_fc3 is None:
                raise RuntimeError("No forces are found.")
            dataset = {}
            dataset["forces"] = forces_fc3
            dataset["displacements"] = disp_dataset["displacements"][: len(forces_fc3)]
            write_FORCE_SETS(dataset, filename="FORCES_FC3")


def _write_FORCES_FC3_typeI(
    disp_dataset: dict,
    w: TextIO,
    forces_fc3: Sequence | NDArray[np.double] | None = None,
) -> None:
    """Write FORCES_FC3.

    w : TextIO object, optional, default=None
        When this is given, FORCES_FC3 content is written into this IO object.

    """
    natom = disp_dataset["natom"]
    num_disp1 = len(disp_dataset["first_atoms"])
    count = num_disp1
    file_count = num_disp1

    write_FORCES_FC2(disp_dataset, forces_fc2=forces_fc3, fp=w)

    for disp1 in disp_dataset["first_atoms"]:
        atom1 = disp1["number"]
        for disp2 in disp1["second_atoms"]:
            atom2 = disp2["number"]
            w.write("# File: %-5d\n" % (count + 1))
            w.write("# %-5d " % (atom1 + 1))
            w.write("%20.16f %20.16f %20.16f\n" % tuple(disp1["displacement"]))
            w.write("# %-5d " % (atom2 + 1))
            w.write("%20.16f %20.16f %20.16f\n" % tuple(disp2["displacement"]))

            # For supercell calculation reduction
            included = True
            if "included" in disp2:
                included = disp2["included"]
            if included:
                if "forces" in disp2 and forces_fc3 is None:
                    force_set = disp2["forces"]
                else:
                    force_set = forces_fc3[file_count]  # type: ignore[index]
                for force in force_set:
                    w.write("%15.10f %15.10f %15.10f\n" % tuple(force))
                file_count += 1
            else:
                for _ in range(natom):
                    w.write("%15.10f %15.10f %15.10f\n" % (0, 0, 0))
            count += 1


def write_fc3_to_hdf5(
    fc3: NDArray[np.double],
    fc3_nonzero_indices: NDArray[np.byte] | None = None,
    filename: str = "fc3.hdf5",
    p2s_map: NDArray[np.int64] | None = None,
    fc3_cutoff: float | None = None,
    compression: Literal["gzip", "lzf"] | int | None = "gzip",
) -> None:
    """Write fc3 in fc3.hdf5.

    Parameters
    ----------
    fc3 : ndarray
        Force constants shape=(n_satom, n_satom, n_satom, 3, 3, 3) or (n_patom,
        n_satom, n_satom,3,3,3), dtype=double
    fc3_nonzero_indices : ndarray, optional
        Non-zero indices of fc3. shape=(n_satom, n_satom, n_satom) or (n_patom,
        n_satom, n_satom), dtype="byte". If this is given, fc3 is in compact
        format. Otherwise, it is in full format.
    filename : str
        Filename to be used.
    p2s_map : ndarray, optional
        Primitive atom indices in supercell index system shape=(n_patom,),
        dtype=int64
    fc3_cutoff : float, optional
        Cutoff distance for fc3.
    compression : str or int, optional
        h5py's lossless compression filters (e.g., "gzip", "lzf"). None gives no
        compression. See the detail at docstring of h5py.Group.create_dataset.
        Default is "gzip".

    """
    with h5py.File(filename, "w") as w:
        w.create_dataset("version", data=np.bytes_(__version__))
        w.create_dataset("fc3", data=fc3, compression=compression)
        if fc3_nonzero_indices is not None:
            w.create_dataset(
                "fc3_nonzero_indices", data=fc3_nonzero_indices, compression=compression
            )
            if fc3_cutoff is not None:
                w.create_dataset("fc3_cutoff", data=fc3_cutoff)
        if p2s_map is not None:
            w.create_dataset("p2s_map", data=p2s_map)


def read_fc3_from_hdf5(
    filename: str | os.PathLike = "fc3.hdf5", p2s_map: NDArray[np.int64] | None = None
) -> NDArray[np.double] | dict:
    """Read fc3 from fc3.hdf5.

    fc3 can be in full or compact format. They are distinguished by
    the array shape.

    p2s_map is optionally stored in fc3.hdf5, which gives the mapping
    table from primitive cell atoms to corresponding supercell atoms by
    respective indices.

    """
    with h5py.File(filename, "r") as f:
        if "fc3" not in f:
            raise KeyError(
                f"{filename} does not have 'fc3' dataset. "
                "This file is not a valid fc3.hdf5."
            )
        fc3: NDArray[np.double] = f["fc3"][:]  # type: ignore
        if fc3.dtype == np.dtype("double") and fc3.flags.c_contiguous:
            pass
        else:
            raise TypeError(
                f"{filename} has to be read by h5py as numpy ndarray of "
                "dtype='double' and c_contiguous."
            )

        if "p2s_map" in f:
            p2s_map_in_file: NDArray[np.int64] = f["p2s_map"][:]  # type: ignore
            check_force_constants_indices(
                fc3.shape[:2], p2s_map_in_file, p2s_map, filename
            )

        fc3_nonzero_indices: NDArray[np.byte] | None = None
        if "fc3_nonzero_indices" in f:
            fc3_nonzero_indices = f["fc3_nonzero_indices"][:]  # type: ignore[assignment]
            assert fc3_nonzero_indices is not None
            if (
                fc3_nonzero_indices.dtype == np.dtype("byte")
                and fc3_nonzero_indices.flags.c_contiguous
            ):
                pass
            else:
                raise TypeError(
                    f"{filename} has to be read by h5py as numpy ndarray of "
                    "dtype='byte' and c_contiguous."
                )

        if fc3_nonzero_indices is None:
            return fc3
        else:
            return {"fc3": fc3, "fc3_nonzero_indices": fc3_nonzero_indices}


def write_fc2_to_hdf5(
    force_constants: NDArray[np.double],
    filename: str = "fc2.hdf5",
    p2s_map: NDArray[np.int64] | None = None,
    physical_unit: str | None = None,
    compression: Literal["gzip", "lzf"] | int | None = "gzip",
    cutoff: float | None = None,
) -> None:
    """Write fc2 in fc2.hdf5.

    write_force_constants_to_hdf5 was copied from phonopy because
    it in phonopy doesn't support 'version' dataset.

    """

    def write_force_constants_to_hdf5(
        force_constants: NDArray[np.double],
        filename: str = "force_constants.hdf5",
        p2s_map: NDArray[np.int64] | None = None,
        physical_unit: str | None = None,
        compression: Literal["gzip", "lzf"] | int | None = "gzip",
        cutoff: float | None = None,
        version: str | None = None,
    ) -> None:
        with h5py.File(filename, "w") as w:
            w.create_dataset(
                "force_constants", data=force_constants, compression=compression
            )
            if cutoff is not None:
                w.create_dataset("cutoff", data=cutoff)
            if p2s_map is not None:
                w.create_dataset("p2s_map", data=p2s_map)
            if physical_unit is not None:
                dset = w.create_dataset(
                    "physical_unit", (1,), dtype="S%d" % len(physical_unit)
                )
                dset[0] = np.bytes_(physical_unit)
            if version is not None:
                w.create_dataset("version", data=np.bytes_(version))

    write_force_constants_to_hdf5(
        force_constants,
        filename=filename,
        p2s_map=p2s_map,
        physical_unit=physical_unit,
        compression=compression,
        cutoff=cutoff,
        version=__version__,
    )


def read_fc2_from_hdf5(
    filename: str | os.PathLike = "fc2.hdf5", p2s_map: NDArray[np.int64] | None = None
) -> NDArray[np.double]:
    """Read fc2 from fc2.hdf5."""
    return read_force_constants_from_hdf5(
        filename=filename, p2s_map=p2s_map, calculator="vasp"
    )


def write_datasets_to_hdf5(
    dataset: dict,
    phonon_dataset: dict | None = None,
    filename: str = "datasets.hdf5",
    compression: Literal["gzip", "lzf"] | int | None = "gzip",
) -> None:
    """Write dataset and phonon_dataset in datasets.hdf5."""

    def _write_dataset(w: Any, dataset: dict, group_name: str) -> None:
        dataset_w = w.create_group(group_name)
        for key in dataset:
            dataset_w.create_dataset(key, data=dataset[key], compression=compression)

    with h5py.File(filename, "w") as w:
        w.create_dataset("version", data=np.bytes_(__version__))
        _write_dataset(w, dataset, "dataset")
        if phonon_dataset:
            _write_dataset(w, phonon_dataset, "phonon_dataset")


def write_grid_address_to_hdf5(
    grid_address: NDArray[np.int64],
    mesh: Sequence[int] | NDArray[np.int64],
    grid_mapping_table: NDArray[np.int64],
    bz_grid: BZGrid | None = None,
    compression: Literal["gzip", "lzf"] | int | None = "gzip",
    filename: str | os.PathLike | None = None,
) -> str | None:
    """Write grid addresses to grid_address.hdf5."""
    suffix = _get_filename_suffix(mesh, middle_filename=filename)  # type: ignore[arg-type]
    full_filename = "grid_address" + suffix + ".hdf5"
    with h5py.File(full_filename, "w") as w:
        w.create_dataset("version", data=np.bytes_(__version__))
        w.create_dataset("mesh", data=mesh)
        if bz_grid is not None and bz_grid.grid_matrix is not None:
            w.create_dataset("grid_matrix", data=bz_grid.grid_matrix)
            w.create_dataset("P_matrix", data=bz_grid.P)
            w.create_dataset("Q_matrix", data=bz_grid.Q)
        w.create_dataset("grid_address", data=grid_address, compression=compression)
        w.create_dataset(
            "grid_mapping_table", data=grid_mapping_table, compression=compression
        )
        return full_filename
    return None


def write_imag_self_energy_at_grid_point(
    gp: int,
    band_indices: Sequence[int] | NDArray[np.int64],
    mesh: Sequence[int] | NDArray[np.int64],
    frequencies: NDArray[np.double],
    gammas: NDArray[np.double],
    sigma: float | None = None,
    temperature: float | None = None,
    scattering_event_class: int | None = None,
    filename: str | None = None,
    is_mesh_symmetry: bool = True,
) -> str:
    """Write imaginary part of self-energy spectrum in gamma-*.dat."""
    gammas_filename = "gammas"
    gammas_filename += "-m%d%d%d-g%d-" % (mesh[0], mesh[1], mesh[2], gp)
    if sigma is not None:
        gammas_filename += "s" + _del_zeros(sigma) + "-"

    if temperature is not None:
        gammas_filename += "t" + _del_zeros(temperature) + "-"

    for i in band_indices:
        gammas_filename += "b%d" % (i + 1)

    if scattering_event_class is not None:
        gammas_filename += "-c%d" % scattering_event_class

    if filename is not None:
        gammas_filename += ".%s" % filename
    elif not is_mesh_symmetry:
        gammas_filename += ".nosym"
    gammas_filename += ".dat"

    w = open(gammas_filename, "w")
    for freq, g in zip(frequencies, gammas, strict=True):
        w.write("%15.7f %20.15e\n" % (freq, g))
    w.close()

    return gammas_filename


def write_joint_dos_at_t(
    grid_point: int,
    mesh: Sequence[int] | NDArray[np.int64],
    frequencies: NDArray[np.double],
    jdos: NDArray[np.double],
    sigma: float | None = None,
    temperature: float | None = None,
    filename: str | None = None,
    is_mesh_symmetry: bool = True,
) -> str:
    """Write joint density of states at temperature in jdos-*.dat."""
    suffix = _get_filename_suffix(
        mesh, grid_point=grid_point, sigma=sigma, middle_filename=filename
    )
    jdos_filename = "jdos%s" % suffix
    if temperature is not None:
        jdos_filename += "-t" + _del_zeros(temperature)
    if not is_mesh_symmetry:
        jdos_filename += ".nosym"
    if filename is not None:
        jdos_filename += ".%s" % filename
    jdos_filename += ".dat"

    with open(jdos_filename, "w") as w:
        for omega, vals in zip(frequencies, jdos, strict=True):
            w.write("%15.7f" % omega)
            w.write((" %20.15e" * len(vals)) % tuple(vals))
            w.write("\n")
        return jdos_filename


def write_real_self_energy_at_grid_point(
    gp: int,
    band_indices: Sequence[int] | NDArray[np.int64],
    frequency_points: NDArray[np.double],
    deltas: NDArray[np.double],
    mesh: Sequence[int] | NDArray[np.int64],
    epsilon: float,
    temperature: float | None,
    filename: str | None = None,
    is_mesh_symmetry: bool = True,
) -> str:
    """Write real part of self-energy spectrum in deltas-*.dat."""
    deltas_filename = "deltas"
    deltas_filename += _get_filename_suffix(mesh, grid_point=gp)
    if epsilon > 1e-5:
        deltas_filename += "-e" + _del_zeros(epsilon)
    else:
        deltas_filename += "-e%.3e" % epsilon
    if temperature is not None:
        deltas_filename += "-t" + _del_zeros(temperature) + "-"
    for i in band_indices:
        deltas_filename += "b%d" % (i + 1)
    if filename is not None:
        deltas_filename += ".%s" % filename
    elif not is_mesh_symmetry:
        deltas_filename += ".nosym"
    deltas_filename += ".dat"

    with open(deltas_filename, "w") as w:
        for freq, v in zip(frequency_points, deltas, strict=True):
            w.write("%15.7f %20.15e\n" % (freq, v))

    return deltas_filename


def write_real_self_energy_to_hdf5(
    grid_point: int,
    band_indices: Sequence[int] | NDArray[np.int64],
    temperatures: NDArray[np.double],
    deltas: NDArray[np.double],
    mesh: Sequence[int] | NDArray[np.int64],
    epsilon: float,
    bz_grid: BZGrid | None = None,
    frequency_points: NDArray[np.double] | None = None,
    frequencies: NDArray[np.double] | None = None,
    filename: str | None = None,
) -> str:
    """Write real part of self energy (currently only bubble) in hdf5.

    deltas : ndarray
        Real part of self energy.

        With frequency_points:
            shape=(temperatures, band_indices, frequency_points),
            dtype='double', order='C'
        otherwise:
            shape=(temperatures, band_indices), dtype='double', order='C'

    """
    full_filename = "deltas"
    suffix = _get_filename_suffix(mesh, grid_point=grid_point)
    _band_indices = np.array(band_indices, dtype="int64")

    full_filename += suffix
    if epsilon > 1e-5:
        full_filename += "-e" + _del_zeros(epsilon)
    else:
        full_filename += "-e%.3e" % epsilon
    full_filename += ".hdf5"

    with h5py.File(full_filename, "w") as w:
        w.create_dataset("version", data=np.bytes_(__version__))
        w.create_dataset("grid_point", data=grid_point)
        w.create_dataset("mesh", data=mesh)
        if bz_grid is not None and bz_grid.grid_matrix is not None:
            w.create_dataset("grid_matrix", data=bz_grid.grid_matrix)
            w.create_dataset("P_matrix", data=bz_grid.P)
            w.create_dataset("Q_matrix", data=bz_grid.Q)
        w.create_dataset("band_index", data=_band_indices)
        w.create_dataset("delta", data=deltas)
        w.create_dataset("temperature", data=temperatures)
        w.create_dataset("epsilon", data=epsilon)
        if frequency_points is not None:
            w.create_dataset("frequency_points", data=frequency_points)
        if frequencies is not None:
            w.create_dataset("frequency", data=frequencies)

    return full_filename


def write_spectral_function_at_grid_point(
    gp: int,
    band_indices: Sequence[int] | NDArray[np.int64],
    frequency_points: NDArray[np.double],
    spectral_functions: NDArray[np.double],
    mesh: Sequence[int] | NDArray[np.int64],
    temperature: float | None,
    sigma: float | None = None,
    filename: str | None = None,
    is_mesh_symmetry: bool = True,
) -> str:
    """Write spectral function spectrum in spectral-*.dat."""
    spectral_filename = "spectral"
    spectral_filename += _get_filename_suffix(mesh, grid_point=gp, sigma=sigma)
    if temperature is not None:
        spectral_filename += "-t" + _del_zeros(temperature) + "-"
    for i in band_indices:
        spectral_filename += "b%d" % (i + 1)
    if filename is not None:
        spectral_filename += ".%s" % filename
    elif not is_mesh_symmetry:
        spectral_filename += ".nosym"
    spectral_filename += ".dat"

    with open(spectral_filename, "w") as w:
        for freq, v in zip(frequency_points, spectral_functions, strict=True):
            w.write("%15.7f %20.15e\n" % (freq, v))

    return spectral_filename


def write_spectral_function_to_hdf5(
    grid_point: int,
    band_indices: Sequence[Sequence[int] | NDArray[np.int64]],
    temperatures: NDArray[np.double],
    spectral_functions: NDArray[np.double],
    shifts: NDArray[np.double],
    half_linewidths: NDArray[np.double],
    mesh: Sequence[int] | NDArray[np.int64],
    bz_grid: BZGrid | None = None,
    sigma: float | None = None,
    frequency_points: NDArray[np.double] | None = None,
    frequencies: NDArray[np.double] | None = None,
    all_band_exist: bool = False,
    filename: str | None = None,
) -> str:
    """Write spectral functions (currently only bubble) in hdf5.

    band_indices : sequence of array_like
        Sets of band indices. They are written in one dimension in the same
        order as the band axis of spectral_functions.
    spectral_functions : ndarray
        Spectral functions.
        shape=(temperature, band_index, frequency_points),
        dtype='double', order='C'

    """
    full_filename = "spectral"
    band_indices_flatten = np.hstack(band_indices, dtype="int64")
    suffix = _get_filename_suffix(
        mesh,
        grid_point=grid_point,
        band_indices=None if all_band_exist else band_indices_flatten,
        sigma=sigma,
    )

    full_filename += suffix
    if filename is not None:
        full_filename += f".{filename}"
    full_filename += ".hdf5"

    with h5py.File(full_filename, "w") as w:
        w.create_dataset("version", data=np.bytes_(__version__))
        w.create_dataset("grid_point", data=grid_point)
        w.create_dataset("mesh", data=mesh)
        if bz_grid is not None and bz_grid.grid_matrix is not None:
            w.create_dataset("grid_matrix", data=bz_grid.grid_matrix)
            w.create_dataset("P_matrix", data=bz_grid.P)
            w.create_dataset("Q_matrix", data=bz_grid.Q)
        w.create_dataset("band_index", data=band_indices_flatten)
        w.create_dataset("spectral_function", data=spectral_functions)
        w.create_dataset("shift", data=shifts)
        w.create_dataset("half_linewidth", data=half_linewidths)
        w.create_dataset("temperature", data=temperatures)
        if frequency_points is not None:
            w.create_dataset("frequency_point", data=frequency_points)
        if frequencies is not None:
            w.create_dataset("frequency", data=frequencies)

    return full_filename


def write_collision_to_hdf5(
    temperature: NDArray[np.double],
    mesh: Sequence[int] | NDArray[np.int64],
    gamma: NDArray[np.double] | None = None,
    gamma_isotope: NDArray[np.double] | None = None,
    collision_matrix: NDArray[np.double] | None = None,
    grid_point: int | None = None,
    band_index: int | None = None,
    sigma: float | None = None,
    sigma_cutoff: float | None = None,
    filename: str | None = None,
) -> str:
    """Write collision matrix to collision-*.hdf5."""
    if band_index is None:
        band_indices = None
    else:
        band_indices = [band_index]
    suffix = _get_filename_suffix(
        mesh,
        grid_point=grid_point,
        band_indices=band_indices,
        sigma=sigma,
        sigma_cutoff=sigma_cutoff,
        middle_filename=filename,
    )
    full_filename = "collision" + suffix + ".hdf5"
    with h5py.File(full_filename, "w") as w:
        w.create_dataset("version", data=np.bytes_(__version__))
        w.create_dataset("temperature", data=temperature)
        if gamma is not None:
            w.create_dataset("gamma", data=gamma)
        if gamma_isotope is not None:
            w.create_dataset("gamma_isotope", data=gamma_isotope)
        if collision_matrix is not None:
            w.create_dataset("collision_matrix", data=collision_matrix)
        if grid_point is not None:
            w.create_dataset("grid_point", data=grid_point)
        if band_index is not None:
            w.create_dataset("band_index", data=(band_index + 1))
        if sigma is not None:
            w.create_dataset("sigma", data=sigma)
        if sigma_cutoff is not None:
            w.create_dataset("sigma_cutoff_width", data=sigma_cutoff)

        text = "Collisions "
        if grid_point is not None:
            text += "at grid address %d " % grid_point
        if sigma is not None:
            if grid_point is not None:
                text += "and "
            else:
                text += "at "
            text += "sigma %s " % _del_zeros(sigma)
        text += "were written into "
        if sigma is not None:
            text += "\n"
        text += '"%s".' % ("collision" + suffix + ".hdf5")
        print(text)

    return full_filename


def write_full_collision_matrix(
    collision_matrix: NDArray[np.double],
    filename: str | os.PathLike = "fcm.hdf5",
) -> None:
    """Write full (non-symmetrized) collision matrix to collision-*.hdf5."""
    with h5py.File(filename, "w") as w:
        w.create_dataset("version", data=np.bytes_(__version__))
        w.create_dataset("collision_matrix", data=collision_matrix)


def write_unitary_matrix_to_hdf5(
    temperature: NDArray[np.double],
    mesh: Sequence[int] | NDArray[np.int64],
    unitary_matrix: NDArray[np.cdouble] | None = None,
    sigma: float | None = None,
    sigma_cutoff: float | None = None,
    solver: int | None = None,
    filename: str | None = None,
    verbose: bool = False,
) -> None:
    """Write eigenvectors of collision matrices at temperatures.

    Depending on the choice of the solver, eigenvectors are stored in
    either column-wise or row-wise.

    """
    suffix = _get_filename_suffix(
        mesh, sigma=sigma, sigma_cutoff=sigma_cutoff, middle_filename=filename
    )
    hdf5_filename = "unitary" + suffix + ".hdf5"
    with h5py.File(hdf5_filename, "w") as w:
        w.create_dataset("version", data=np.bytes_(__version__))
        w.create_dataset("temperature", data=temperature)
        if unitary_matrix is not None:
            w.create_dataset("unitary_matrix", data=unitary_matrix)
        if solver is not None:
            w.create_dataset("solver", data=solver)

        if verbose:
            if len(temperature) > 1:
                text = "Unitary matrices "
            else:
                text = "Unitary matrix "
            if sigma is not None:
                text += "at sigma %s " % _del_zeros(sigma)
                if sigma_cutoff is not None:
                    text += "(%4.2f SD) " % sigma_cutoff
            if len(temperature) > 1:
                text += "were written into "
            else:
                text += "was written into "
            if sigma is not None:
                text += "\n"
            text += '"%s".' % hdf5_filename
            print(text)


def write_collision_eigenvalues_to_hdf5(
    temperatures: NDArray[np.double],
    mesh: Sequence[int] | NDArray[np.int64],
    collision_eigenvalues: NDArray[np.double],
    sigma: float | None = None,
    sigma_cutoff: float | None = None,
    filename: str | None = None,
    verbose: bool = True,
) -> None:
    """Write eigenvalues of collision matrix to coleigs-*.hdf5."""
    suffix = _get_filename_suffix(
        mesh, sigma=sigma, sigma_cutoff=sigma_cutoff, middle_filename=filename
    )
    with h5py.File("coleigs" + suffix + ".hdf5", "w") as w:
        w.create_dataset("version", data=np.bytes_(__version__))
        w.create_dataset("temperature", data=temperatures)
        w.create_dataset("collision_eigenvalues", data=collision_eigenvalues)
        w.close()

        if verbose:
            text = "Eigenvalues of collision matrix "
            if sigma is not None:
                text += "with sigma %s\n" % sigma
            text += "were written into "
            text += '"%s"' % ("coleigs" + suffix + ".hdf5")
            print(text)


def write_kappa_to_hdf5(
    temperature: NDArray[np.double],
    mesh: Sequence[int] | NDArray[np.int64],
    boundary_mfp: float | None = None,
    bz_grid: BZGrid | None = None,
    frequency: NDArray[np.double] | None = None,
    group_velocity: NDArray[np.double] | None = None,
    gv_by_gv: NDArray[np.double] | None = None,
    vm_by_vm_intra: NDArray[np.double] | None = None,
    degenerate_intraband: str | None = None,
    mean_free_path: NDArray[np.double] | None = None,  # REMOVE-AT-V5
    heat_capacity: NDArray[np.double] | None = None,
    kappa: NDArray[np.double] | None = None,
    mode_kappa: NDArray[np.double] | None = None,
    kappa_RTA: NDArray[np.double] | None = None,  # RTA calculated in LBTE
    mode_kappa_RTA: NDArray[np.double] | None = None,  # RTA calculated in LBTE
    f_vector: NDArray[np.double] | None = None,
    extra_datasets: dict[str, NDArray] | None = None,
    gamma: NDArray[np.double] | None = None,
    gamma_isotope: NDArray[np.double] | None = None,
    gamma_N: NDArray[np.double] | None = None,
    gamma_U: NDArray[np.double] | None = None,
    gamma_elph: NDArray[np.double] | None = None,
    averaged_pp_interaction: NDArray[np.double] | None = None,
    qpoint: NDArray[np.double] | None = None,
    weight: NDArray[np.int64] | None = None,
    grid_point: int | None = None,
    band_index: int | None = None,
    sigma: float | None = None,
    sigma_cutoff: float | None = None,
    kappa_unit_conversion: float | None = None,
    compression: Literal["gzip", "lzf"] | int | None = "gzip",
    filename: str | os.PathLike | None = None,
    verbose: bool = True,
) -> str:
    """Write thermal conductivity related properties in kappa-*.hdf5.

    ``extra_datasets`` is a plugin extension point: each key becomes an HDF5
    dataset name and the corresponding array is written with compression.

    ``vm_by_vm_intra`` is the intra-band velocity products of the inter-band
    RTA methods, and ``degenerate_intraband`` is the choice of the intra-band
    part at sets of degenerate bands with which they were computed.

    ``mean_free_path`` is deprecated and will be removed in v5.0.  It is not
    written to the file.

    """
    # REMOVE-AT-V5
    if mean_free_path is not None:
        warnings.warn(
            "mean_free_path parameter of write_kappa_to_hdf5 is deprecated and "
            "will be removed in v5.0. It is not written to the file.",
            DeprecationWarning,
            stacklevel=2,
        )

    if band_index is None:
        band_indices = None
    else:
        band_indices = [band_index]
    suffix = _get_filename_suffix(
        mesh,
        grid_point=grid_point,
        band_indices=band_indices,
        sigma=sigma,
        sigma_cutoff=sigma_cutoff,
        middle_filename=str(filename) if filename is not None else None,
    )
    full_filename = "kappa" + suffix + ".hdf5"
    with h5py.File(full_filename, "w") as w:
        w.create_dataset("version", data=np.bytes_(__version__))
        w.create_dataset("temperature", data=temperature)
        w.create_dataset("mesh", data=mesh)
        if bz_grid is not None and bz_grid.grid_matrix is not None:
            w.create_dataset("grid_matrix", data=bz_grid.grid_matrix)
            w.create_dataset("P_matrix", data=bz_grid.P)
            w.create_dataset("Q_matrix", data=bz_grid.Q)
        if frequency is not None:
            if isinstance(frequency, np.floating):
                w.create_dataset("frequency", data=frequency)
            else:
                w.create_dataset("frequency", data=frequency, compression=compression)
        if group_velocity is not None:
            w.create_dataset(
                "group_velocity", data=group_velocity, compression=compression
            )
        if gv_by_gv is not None:
            w.create_dataset("gv_by_gv", data=gv_by_gv)
        if vm_by_vm_intra is not None:
            w.create_dataset(
                "vm_by_vm_intra", data=vm_by_vm_intra, compression=compression
            )
        if degenerate_intraband is not None:
            w.create_dataset(
                "degenerate_intraband", data=np.bytes_(degenerate_intraband)
            )
        if heat_capacity is not None:
            w.create_dataset(
                "heat_capacity", data=heat_capacity, compression=compression
            )
        if kappa is not None:
            w.create_dataset("kappa", data=kappa)
        if mode_kappa is not None:
            w.create_dataset("mode_kappa", data=mode_kappa, compression=compression)
        if kappa_RTA is not None:
            w.create_dataset("kappa_RTA", data=kappa_RTA)
        if mode_kappa_RTA is not None:
            w.create_dataset(
                "mode_kappa_RTA", data=mode_kappa_RTA, compression=compression
            )
        if extra_datasets is not None:
            for key, value in extra_datasets.items():
                if value is not None:
                    w.create_dataset(key, data=value, compression=compression)
        if f_vector is not None:
            w.create_dataset("f_vector", data=f_vector, compression=compression)
        if gamma is not None:
            w.create_dataset("gamma", data=gamma, compression=compression)
        if gamma_isotope is not None:
            w.create_dataset(
                "gamma_isotope", data=gamma_isotope, compression=compression
            )
        if gamma_N is not None:
            w.create_dataset("gamma_N", data=gamma_N, compression=compression)
        if gamma_U is not None:
            w.create_dataset("gamma_U", data=gamma_U, compression=compression)
        if gamma_elph is not None:
            w.create_dataset("gamma_elph", data=gamma_elph, compression=compression)
        if averaged_pp_interaction is not None:
            w.create_dataset(
                "ave_pp", data=averaged_pp_interaction, compression=compression
            )
        if qpoint is not None:
            w.create_dataset("qpoint", data=qpoint, compression=compression)
        if weight is not None:
            w.create_dataset("weight", data=weight, compression=compression)
        if grid_point is not None:
            w.create_dataset("grid_point", data=grid_point)
        if band_index is not None:
            w.create_dataset("band_index", data=(band_index + 1))
        if sigma is not None:
            w.create_dataset("sigma", data=sigma)
        if sigma_cutoff is not None:
            w.create_dataset("sigma_cutoff_width", data=sigma_cutoff)
        if kappa_unit_conversion is not None:
            w.create_dataset("kappa_unit_conversion", data=kappa_unit_conversion)
        if boundary_mfp is not None:
            w.create_dataset("boundary_mfp", data=boundary_mfp)

        if verbose:
            text = "Thermal conductivity related properties "
            if grid_point is not None:
                try:
                    gp_text = "at gp-%d " % grid_point
                    text += gp_text
                except TypeError:
                    pass
                if band_index is not None:
                    text += "and band_index-%d\n" % (band_index + 1)
            if sigma is not None:
                if grid_point is not None:
                    text += "and "
                else:
                    text += "at "
                text += "sigma %s" % sigma
                if sigma_cutoff is None:
                    text += "\n"
                else:
                    text += "(%4.2f SD)\n" % sigma_cutoff
                text += "were written into "
            else:
                text += "were written into "
                if band_index is None:
                    text += "\n"
            text += '"%s".' % full_filename
            print(text)

        return full_filename


def read_gamma_from_hdf5(
    mesh: Sequence[int] | NDArray[np.int64],
    grid_point: int | None = None,
    band_index: int | None = None,
    sigma: float | None = None,
    sigma_cutoff: float | None = None,
    filename: str | None = None,
) -> tuple[dict | None, str]:
    """Read gamma from kappa-*.hdf5 file."""
    if band_index is None:
        band_indices = None
    else:
        band_indices = [band_index]
    suffix = _get_filename_suffix(
        mesh,
        grid_point=grid_point,
        band_indices=band_indices,
        sigma=sigma,
        sigma_cutoff=sigma_cutoff,
        middle_filename=filename,
    )
    full_filename = "kappa" + suffix + ".hdf5"
    if not pathlib.Path(full_filename).exists():
        return None, full_filename

    read_data = {}

    with h5py.File(full_filename, "r") as f:
        read_data["gamma"] = f["gamma"][:]
        for key in ("gamma_isotope", "ave_pp", "gamma_N", "gamma_U"):
            if key in f.keys():
                if len(f[key].shape) > 0:
                    read_data[key] = f[key][:]
                else:
                    read_data[key] = f[key][()]

    return read_data, full_filename


def read_collision_from_hdf5(
    mesh: Sequence[int] | NDArray[np.int64],
    indices: str | Sequence[int] = "all",
    grid_point: int | None = None,
    band_index: int | None = None,
    sigma: float | None = None,
    sigma_cutoff: float | None = None,
    filename: str | None = None,
    only_temperatures: bool = False,
    verbose: bool = True,
) -> tuple:
    """Read collision matrix.

    Deprecated and will be removed in v5.0. Use
    ``read_collision_from_hdf5_into`` or
    ``read_temperatures_from_collision_hdf5`` instead.

    The returned collision matrix has a leading axis of length one in front of
    the temperature axis, whereas gamma does not.

    indices : array_like of int
        Indices of temperatures.

    """
    # REMOVE-AT-V5
    warnings.warn(
        "read_collision_from_hdf5 is deprecated and will be removed in v5.0. "
        "Use read_collision_from_hdf5_into or "
        "read_temperatures_from_collision_hdf5 instead.",
        DeprecationWarning,
        stacklevel=2,
    )
    kwargs: dict[str, Any] = {
        "grid_point": grid_point,
        "band_index": band_index,
        "sigma": sigma,
        "sigma_cutoff": sigma_cutoff,
        "filename": filename,
    }
    if only_temperatures:
        return None, None, read_temperatures_from_collision_hdf5(mesh, **kwargs)

    full_filename = _get_collision_filename(mesh, **kwargs)
    with h5py.File(full_filename, "r") as f:
        num_temp = len(_get_temperature_indices(len(f["temperature"]), indices))
        colmat_shape = f["collision_matrix"].shape[1:]
        gamma_shape = f["gamma"].shape[1:]
    collision_matrix = np.zeros((1, num_temp) + colmat_shape, dtype="double")
    gamma = np.zeros((num_temp,) + gamma_shape, dtype="double")
    temperatures = read_collision_from_hdf5_into(
        collision_matrix[0], gamma, mesh, indices=indices, verbose=verbose, **kwargs
    )
    return collision_matrix, gamma, temperatures


def read_collision_from_hdf5_into(
    collision_matrix: NDArray[np.double],
    gamma: NDArray[np.double],
    mesh: Sequence[int] | NDArray[np.int64],
    indices: str | Sequence[int] = "all",
    grid_point: int | None = None,
    band_index: int | None = None,
    sigma: float | None = None,
    sigma_cutoff: float | None = None,
    filename: str | None = None,
    verbose: bool = True,
) -> NDArray[np.double]:
    """Read collision matrix and gamma into given arrays.

    The collision matrix is read from the file directly into
    ``collision_matrix`` without a temporary copy, which matters for the full
    collision matrix. It is read temperature by temperature with
    ``read_direct`` of h5py, so ``collision_matrix`` can be a non-contiguous
    view whose slices at each temperature are C-contiguous.

    Parameters
    ----------
    collision_matrix : ndarray of double
        Destination of the collision matrix, modified in-place. The first axis
        is temperature, and the rest has the shape of the collision matrix at
        one temperature in the file. It can be a non-contiguous view, such as
        a slice at a grid point, but ``collision_matrix[k]`` has to be
        C-contiguous.
    gamma : ndarray of double
        Destination of gamma, modified in-place. The first axis is
        temperature.
    mesh : array_like of int, shape (3,)
        Mesh numbers that select the file.
    indices : str or array_like of int, optional
        "all" or indices of temperatures to read. Default is "all".
    grid_point : int, optional
        Grid point that selects the file of the grid point.
    band_index : int, optional
        Band index that selects the file of the band at ``grid_point``.
    sigma : float, optional
        Smearing width that selects the file. None for the tetrahedron method.
    sigma_cutoff : float, optional
        Cutoff of smearing function in units of sigma that selects the file.
    filename : str, optional
        String inserted in the file name.
    verbose : bool, optional
        Show the file read. Default is True.

    Returns
    -------
    temperatures : ndarray of double, shape (num_temp,)
        Temperatures of the data read.

    """
    full_filename = _get_collision_filename(
        mesh,
        grid_point=grid_point,
        band_index=band_index,
        sigma=sigma,
        sigma_cutoff=sigma_cutoff,
        filename=filename,
    )
    with h5py.File(full_filename, "r") as f:
        temperatures = np.array(f["temperature"][:], dtype="double")
        temp_indices = _get_temperature_indices(len(temperatures), indices)
        if len(collision_matrix) != len(temp_indices) or len(gamma) != len(
            temp_indices
        ):
            raise ValueError(
                "Number of temperatures of destination arrays "
                f"({len(collision_matrix)}, {len(gamma)}) does not match that "
                f"to read ({len(temp_indices)})."
            )
        dataset = f["collision_matrix"]
        for k, i_temp in enumerate(temp_indices):
            dataset.read_direct(collision_matrix[k], source_sel=np.s_[int(i_temp)])
        gamma[...] = np.array(f["gamma"][:], dtype="double")[temp_indices]

    if verbose:
        _show_collision_read(full_filename, grid_point, band_index, sigma, sigma_cutoff)

    return temperatures[temp_indices]


def read_temperatures_from_collision_hdf5(
    mesh: Sequence[int] | NDArray[np.int64],
    indices: str | Sequence[int] = "all",
    grid_point: int | None = None,
    band_index: int | None = None,
    sigma: float | None = None,
    sigma_cutoff: float | None = None,
    filename: str | None = None,
) -> NDArray[np.double]:
    """Read temperatures selected by indices from collision file.

    The parameters are those of ``read_collision_from_hdf5_into``, and the
    temperatures are those of the data that it reads.

    """
    full_filename = _get_collision_filename(
        mesh,
        grid_point=grid_point,
        band_index=band_index,
        sigma=sigma,
        sigma_cutoff=sigma_cutoff,
        filename=filename,
    )
    with h5py.File(full_filename, "r") as f:
        temperatures = np.array(f["temperature"][:], dtype="double")
    return temperatures[_get_temperature_indices(len(temperatures), indices)]


def _get_collision_filename(
    mesh: Sequence[int] | NDArray[np.int64],
    grid_point: int | None = None,
    band_index: int | None = None,
    sigma: float | None = None,
    sigma_cutoff: float | None = None,
    filename: str | None = None,
) -> str:
    """Return the name of an existing collision file.

    Raises FileNotFoundError when the file does not exist.

    """
    if band_index is None:
        band_indices = None
    else:
        band_indices = [band_index]
    suffix = _get_filename_suffix(
        mesh,
        grid_point=grid_point,
        band_indices=band_indices,
        sigma=sigma,
        sigma_cutoff=sigma_cutoff,
        middle_filename=filename,
    )
    full_filename = "collision" + suffix + ".hdf5"
    if not pathlib.Path(full_filename).exists():
        raise FileNotFoundError(f"{full_filename} not found.")
    return full_filename


def _get_temperature_indices(
    num_temp: int, indices: str | Sequence[int]
) -> NDArray[np.int64]:
    """Return indices of temperatures to read.

    ``indices`` is "all" or a sequence of indices of temperatures.

    """
    if isinstance(indices, str):
        if indices != "all":
            raise ValueError(f'indices has to be "all" or integers: {indices}')
        return np.arange(num_temp, dtype="int64")
    return np.array(indices, dtype="int64")


def _show_collision_read(
    full_filename: str,
    grid_point: int | None,
    band_index: int | None,
    sigma: float | None,
    sigma_cutoff: float | None,
) -> None:
    text = "Collisions "
    if band_index is None:
        if grid_point is not None:
            text += "at grid point %d " % grid_point
    else:
        if grid_point is not None:
            text += "at (grid point %d, band index %d) " % (
                grid_point,
                band_index,
            )
    if sigma is not None:
        if grid_point is not None:
            text += "and "
        else:
            text += "at "
        text += "sigma %s" % _del_zeros(sigma)
        if sigma_cutoff is not None:
            text += "(%4.2f SD)" % sigma_cutoff
    if band_index is None and grid_point is not None:
        text += " were read from "
        text += "\n"
    else:
        text += "\n"
        text += "were read from "
    text += '"%s".' % full_filename
    print(text)


def write_pp_to_hdf5(
    mesh: Sequence[int] | NDArray[np.int64],
    pp: NDArray[np.double] | None = None,
    g_zero: NDArray[np.byte] | None = None,
    grid_point: int | None = None,
    triplet: NDArray[np.int64] | None = None,
    weight: NDArray[np.int64] | None = None,
    triplet_map: NDArray[np.int64] | None = None,
    triplet_all: NDArray[np.int64] | None = None,
    sigma: float | None = None,
    sigma_cutoff: float | None = None,
    filename: str | os.PathLike | None = None,
    verbose: bool = True,
    check_consistency: bool = False,
    compression: Literal["gzip", "lzf"] | int | None = "gzip",
) -> str:
    """Write ph-ph interaction strength in its hdf5 file."""
    suffix = _get_filename_suffix(
        mesh,
        grid_point=grid_point,
        sigma=sigma,
        sigma_cutoff=sigma_cutoff,
        middle_filename=str(filename) if filename is not None else None,
    )
    full_filename = "pp" + suffix + ".hdf5"

    with h5py.File(full_filename, "w") as w:
        w.create_dataset("version", data=np.bytes_(__version__))
        if pp is not None:
            if g_zero is None:
                w.create_dataset("pp", data=pp, compression=compression)
                if triplet is not None:
                    w.create_dataset("triplet", data=triplet, compression=compression)
                if weight is not None:
                    w.create_dataset("weight", data=weight, compression=compression)
                if triplet_map is not None:
                    w.create_dataset(
                        "triplet_map", data=triplet_map, compression=compression
                    )
                if triplet_all is not None:
                    w.create_dataset(
                        "triplet_all", data=triplet_all, compression=compression
                    )
            else:
                x = g_zero.ravel()
                nonzero_pp = np.array(pp.ravel()[x == 0], dtype="double")
                bytelen = len(x) // 8
                remlen = len(x) % 8
                y = x[: bytelen * 8].reshape(-1, 8)
                z = np.packbits(y)
                if remlen != 0:
                    z_rem = np.packbits(x[bytelen * 8 :])

                # No compression for pp because already almost random.
                w.create_dataset("nonzero_pp", data=nonzero_pp, compression=None)
                w.create_dataset("pp_shape", data=pp.shape, compression=compression)
                w.create_dataset("g_zero_bits", data=z, compression=compression)
                if remlen != 0:
                    w.create_dataset("g_zero_bits_reminder", data=z_rem)

                # This is only for the test and coupled with read_pp_from_hdf5.
                if check_consistency:
                    w.create_dataset("pp", data=pp, compression=compression)
                    w.create_dataset("g_zero", data=g_zero, compression=compression)

        if verbose:
            text = ""
            text += "Ph-ph interaction strength "
            if grid_point is not None:
                text += "at gp-%d " % grid_point
            if sigma is not None:
                if grid_point is not None:
                    text += "and "
                else:
                    text += "at "
                text += "sigma %s" % sigma
                if sigma_cutoff is None:
                    text += "\n"
                else:
                    text += "(%4.2f SD)\n" % sigma_cutoff
                text += "were written into "
            else:
                text += "were written into "
                text += "\n"
            text += '"%s".' % full_filename
            print(text)

        return full_filename


def read_pp_from_hdf5(
    mesh: Sequence[int] | NDArray[np.int64],
    grid_point: int | None = None,
    sigma: float | None = None,
    sigma_cutoff: float | None = None,
    filename: str | None = None,
    verbose: bool = True,
    check_consistency: bool = False,
) -> tuple:
    """Read ph-ph interaction strength from its hdf5 file."""
    suffix = _get_filename_suffix(
        mesh,
        grid_point=grid_point,
        sigma=sigma,
        sigma_cutoff=sigma_cutoff,
        middle_filename=filename,
    )
    full_filename = "pp" + suffix + ".hdf5"
    if not pathlib.Path(full_filename).exists():
        raise FileNotFoundError(f"{full_filename} not found.")

    with h5py.File(full_filename, "r") as f:
        if "nonzero_pp" in f:
            nonzero_pp = f["nonzero_pp"][:]
            pp_shape = f["pp_shape"][:]
            z = f["g_zero_bits"][:]
            bytelen = np.prod(pp_shape) // 8
            remlen = 0
            if "g_zero_bits_reminder" in f:
                z_rem = f["g_zero_bits_reminder"][:]
                remlen = np.prod(pp_shape) - bytelen * 8

            bits = np.unpackbits(z)
            if not bits.flags["C_CONTIGUOUS"]:
                bits = np.array(bits, dtype="uint8")

            g_zero = np.zeros(pp_shape, dtype="byte", order="C")
            b = g_zero.ravel()
            b[: (bytelen * 8)] = bits
            if remlen != 0:
                b[-remlen:] = np.unpackbits(z_rem)[:remlen]

            pp = np.zeros(pp_shape, dtype="double", order="C")
            pp_ravel = pp.ravel()
            pp_ravel[g_zero.ravel() == 0] = nonzero_pp

            # check_consistency==True in write_pp_to_hdf5 required.
            if check_consistency and g_zero is not None:
                if verbose:
                    print("Checking consistency of ph-ph interanction strength.")
                assert (g_zero == f["g_zero"][:]).all()
                assert np.allclose(pp, f["pp"][:])
        else:
            pp = np.zeros(f["pp"].shape, dtype="double", order="C")
            pp[:] = f["pp"][:]
            g_zero = None

        if verbose:
            print('Ph-ph interaction strength was read from "%s".' % full_filename)

        return pp, g_zero

    raise RuntimeError(f"pp data not found in {full_filename}.")


def write_gamma_detail_to_hdf5(
    temperature: float,
    mesh: Sequence[int] | NDArray[np.int64],
    bz_grid: BZGrid | None = None,
    gamma_detail: NDArray[np.double] | None = None,
    grid_point: int | None = None,
    triplet: NDArray[np.int64] | None = None,
    weight: NDArray[np.int64] | None = None,
    triplet_map: NDArray[np.int64] | None = None,
    triplet_all: NDArray[np.int64] | None = None,
    frequency_points: NDArray[np.double] | None = None,
    band_index: int | None = None,
    sigma: float | None = None,
    sigma_cutoff: float | None = None,
    compression: Literal["gzip", "lzf"] | int | None = "gzip",
    filename: str | None = None,
    verbose: bool = True,
    band_indices: NDArray[np.int64] | None = None,
) -> str | None:
    """Write detailed gamma in its hdf5 file.

    The dataset "band_index" is written from either of band_index and
    band_indices.

    band_index : int, optional
        Band index of gamma_detail that has only this band. It is written as
        one number counted from 1, and is included in the file name.
    band_indices : ndarray, optional
        Band indices in the order of the band axis of gamma_detail. They are
        written in one dimension and counted from 0, as in the hdf5 files of
        the real part of self-energy and the spectral function.

    """
    suffix = _get_filename_suffix(
        mesh,
        grid_point=grid_point,
        band_indices=None if band_index is None else [band_index],
        sigma=sigma,
        sigma_cutoff=sigma_cutoff,
        middle_filename=filename,
    )
    full_filename = "gamma_detail" + suffix + ".hdf5"

    with h5py.File(full_filename, "w") as w:
        w.create_dataset("version", data=np.bytes_(__version__))
        w.create_dataset("temperature", data=temperature)
        w.create_dataset("mesh", data=mesh)
        if bz_grid is not None and bz_grid.grid_matrix is not None:
            w.create_dataset("grid_matrix", data=bz_grid.grid_matrix)
            w.create_dataset("P_matrix", data=bz_grid.P)
            w.create_dataset("Q_matrix", data=bz_grid.Q)
        if gamma_detail is not None:
            w.create_dataset("gamma_detail", data=gamma_detail, compression=compression)
        if triplet is not None:
            w.create_dataset("triplet", data=triplet, compression=compression)
        if weight is not None:
            w.create_dataset("weight", data=weight, compression=compression)
        if triplet_map is not None:
            w.create_dataset("triplet_map", data=triplet_map, compression=compression)
        if triplet_all is not None:
            w.create_dataset("triplet_all", data=triplet_all, compression=compression)
        if grid_point is not None:
            w.create_dataset("grid_point", data=grid_point)
        if band_index is not None:
            w.create_dataset("band_index", data=(band_index + 1))
        elif band_indices is not None:
            w.create_dataset("band_index", data=band_indices)
        if sigma is not None:
            w.create_dataset("sigma", data=sigma)
        if sigma_cutoff is not None:
            w.create_dataset("sigma_cutoff_width", data=sigma_cutoff)
        if frequency_points is not None:
            w.create_dataset("frequency_point", data=frequency_points)

        if verbose:
            text = ""
            text += "Phonon triplets contributions to Gamma "
            if grid_point is not None:
                text += "at gp-%d " % grid_point
                if band_index is not None:
                    text += "and band_index-%d\n" % (band_index + 1)
            if sigma is not None:
                if grid_point is not None:
                    text += "and "
                else:
                    text += "at "
                text += "sigma %s" % sigma
                if sigma_cutoff is None:
                    text += "\n"
                else:
                    text += "(%4.2f SD)\n" % sigma_cutoff
                text += "were written into "
            else:
                text += "were written into "
                if band_index is None:
                    text += "\n"
            text += '"%s".' % full_filename
            print(text)

        return full_filename

    return None


def write_phonon_to_hdf5(
    frequency: NDArray[np.double],
    eigenvector: NDArray[np.cdouble],
    grid_address: NDArray[np.int64],
    mesh: Sequence[int] | NDArray[np.int64],
    bz_grid: BZGrid | None = None,
    ir_grid_points: NDArray[np.int64] | None = None,
    ir_grid_weights: NDArray[np.int64] | None = None,
    compression: Literal["gzip", "lzf"] | int | None = "gzip",
    filename: str | None = None,
) -> str | None:
    """Write phonon on grid in its hdf5 file."""
    suffix = _get_filename_suffix(mesh, middle_filename=filename)
    full_filename = "phonon" + suffix + ".hdf5"

    with h5py.File(full_filename, "w") as w:
        w.create_dataset("version", data=np.bytes_(__version__))
        w.create_dataset("mesh", data=mesh)
        if bz_grid is not None and bz_grid.grid_matrix is not None:
            w.create_dataset("grid_matrix", data=bz_grid.grid_matrix)
            w.create_dataset("P_matrix", data=bz_grid.P)
            w.create_dataset("Q_matrix", data=bz_grid.Q)
        w.create_dataset("grid_address", data=grid_address, compression=compression)
        w.create_dataset("frequency", data=frequency, compression=compression)
        w.create_dataset("eigenvector", data=eigenvector, compression=compression)
        if ir_grid_points is not None:
            w.create_dataset(
                "ir_grid_points", data=ir_grid_points, compression=compression
            )
        if ir_grid_weights is not None:
            w.create_dataset(
                "ir_grid_weights", data=ir_grid_weights, compression=compression
            )
        return full_filename

    return None


def read_phonon_from_hdf5(
    mesh: Sequence[int] | NDArray[np.int64],
    middle_filename: str | None = None,
    verbose: bool = True,
) -> tuple:
    """Read phonon from its hdf5 file."""
    suffix = _get_filename_suffix(mesh, middle_filename=middle_filename)
    full_filename = "phonon" + suffix + ".hdf5"
    if not pathlib.Path(full_filename).exists():
        raise FileNotFoundError(f"{full_filename} not found.")

    with h5py.File(full_filename, "r") as f:
        frequencies = np.array(f["frequency"][:], dtype="double", order="C")  # type: ignore
        itemsize = frequencies.itemsize
        eigenvectors = np.array(
            f["eigenvector"][:],  # type: ignore
            dtype=("c%d" % (itemsize * 2)),
            order="C",
        )
        mesh_in_file = np.array(f["mesh"][:], dtype="int64")  # type: ignore
        grid_address = np.array(f["grid_address"][:], dtype="int64", order="C")  # type: ignore

        assert (mesh_in_file == mesh).all(), "Mesh numbers are inconsistent."

        if verbose:
            print(f'Phonons were read from "{full_filename}".', flush=True)

        return frequencies, eigenvectors, grid_address


def write_ir_grid_points(
    bz_grid: BZGrid,
    grid_points: NDArray[np.int64],
    grid_weights: NDArray[np.int64],
    primitive_lattice: NDArray[np.double],
) -> None:
    """Write ir-grid-points in yaml."""
    lines = []
    lines.append("mesh: [ %d, %d, %d ]" % tuple(bz_grid.D_diag))
    lines.append("reciprocal_lattice:")
    for vec, axis in zip(primitive_lattice.T, ("a*", "b*", "c*"), strict=True):
        lines.append("- [ %12.8f, %12.8f, %12.8f ] # %2s" % (tuple(vec) + (axis,)))
    lines.append("microzone_lattice:")
    for vec, axis in zip(bz_grid.microzone_lattice.T, ("a*", "b*", "c*"), strict=True):
        lines.append("- [ %12.8f, %12.8f, %12.8f ] # %2s" % (tuple(vec) + (axis,)))
    lines.append("num_reduced_ir_grid_points: %d" % len(grid_points))
    lines.append("ir_grid_points:  # [address, weight]")

    for g, weight in zip(grid_points, grid_weights, strict=True):
        lines.append("- grid_point: %d" % g)
        lines.append("  weight: %d" % weight)
        lines.append(
            "  grid_address: [ %12d, %12d, %12d ]" % tuple(bz_grid.addresses[g])
        )
        q = np.dot(bz_grid.addresses[g], bz_grid.QDinv.T)
        lines.append("  q-point:      [ %12.7f, %12.7f, %12.7f ]" % tuple(q))
    lines.append("")

    with open("ir_grid_points.yaml", "w") as w:
        w.write("\n".join(lines))


def parse_disp_fc2_yaml(
    filename: str | os.PathLike = "disp_fc2.yaml", return_cell: bool = False
) -> dict | tuple[dict, PhonopyAtoms]:
    """Parse disp_fc2.yaml file.

    This function should not be called from phono3py script from version 3.

    """
    warnings.warn(
        "parse_disp_fc2_yaml() is deprecated.", DeprecationWarning, stacklevel=2
    )

    dataset = _parse_yaml(filename)
    natom = dataset["natom"]
    new_dataset = {}
    new_dataset["natom"] = natom
    new_first_atoms = []
    for first_atoms in dataset["first_atoms"]:
        first_atoms["number"] -= 1
        atom1 = first_atoms["number"]
        disp1 = first_atoms["displacement"]
        new_first_atoms.append({"number": atom1, "displacement": disp1})
    new_dataset["first_atoms"] = new_first_atoms

    if return_cell:
        cell = get_cell_from_disp_yaml(dataset)
        return new_dataset, cell
    else:
        return new_dataset


def parse_disp_fc3_yaml(
    filename: str | os.PathLike = "disp_fc3.yaml", return_cell: bool = False
) -> dict | tuple[dict, PhonopyAtoms]:
    """Parse disp_fc3.yaml file.

    This function should not be called from phono3py script from version 3.

    """
    warnings.warn(
        "parse_disp_fc3_yaml() is deprecated.", DeprecationWarning, stacklevel=2
    )

    dataset = _parse_yaml(filename)
    natom = dataset["natom"]
    new_dataset = {}
    new_dataset["natom"] = natom
    if "cutoff_distance" in dataset:
        new_dataset["cutoff_distance"] = dataset["cutoff_distance"]
    new_first_atoms = []
    for first_atoms in dataset["first_atoms"]:
        atom1 = first_atoms["number"] - 1
        disp1 = first_atoms["displacement"]
        new_second_atoms = []
        for second_atom in first_atoms["second_atoms"]:
            disp2_dataset = {"number": second_atom["number"] - 1}
            if "included" in second_atom:
                disp2_dataset.update({"included": second_atom["included"]})
            if "distance" in second_atom:
                disp2_dataset.update({"pair_distance": second_atom["distance"]})
            for disp2 in second_atom["displacements"]:
                disp2_dataset.update({"displacement": disp2})
                new_second_atoms.append(disp2_dataset.copy())
        new_first_atoms.append(
            {"number": atom1, "displacement": disp1, "second_atoms": new_second_atoms}
        )
    new_dataset["first_atoms"] = new_first_atoms

    if return_cell:
        cell = get_cell_from_disp_yaml(dataset)
        return new_dataset, cell
    else:
        return new_dataset


def parse_FORCES_FC2(
    disp_dataset: Type1DisplacementDataset,
    filename: str | os.PathLike = "FORCES_FC2",
    unit_conversion_factor: float | None = None,
) -> list | None:
    """Parse type1 FORCES_FC2 file and store forces in disp_dataset."""
    num_atom = disp_dataset["natom"]
    num_disp = len(disp_dataset["first_atoms"])
    forces_fc2 = []
    myio = get_io_module_to_decompress(filename)
    with myio.open(filename, "rt") as f2:
        for _ in range(num_disp):
            forces = _parse_force_lines(f2, num_atom)
            if forces is None:
                return []
            else:
                forces_fc2.append(forces)

    for i, disp1 in enumerate(disp_dataset["first_atoms"]):
        if unit_conversion_factor is not None:
            disp1["forces"] = forces_fc2[i] * unit_conversion_factor
        else:
            disp1["forces"] = forces_fc2[i]
    return None


def parse_FORCES_FC3(
    disp_dataset: Fc3Type1DisplacementDataset,
    filename: str | os.PathLike = "FORCES_FC3",
    use_loadtxt: bool = True,
    unit_conversion_factor: float | None = None,
) -> None:
    """Parse type1 FORCES_FC3 and store forces in disp_dataset."""
    num_atom = disp_dataset["natom"]
    num_disp = len(disp_dataset["first_atoms"])
    for disp1 in disp_dataset["first_atoms"]:
        num_disp += len(disp1["second_atoms"])

    myio = get_io_module_to_decompress(filename)
    with myio.open(filename, "rt") as f3:
        if use_loadtxt:
            forces_fc3 = np.loadtxt(f3, dtype="double").reshape((num_disp, -1, 3))
            if not forces_fc3.flags["C_CONTIGUOUS"]:
                forces_fc3 = np.array(forces_fc3, dtype="double", order="C")
        else:
            forces_fc3 = np.zeros((num_disp, num_atom, 3), dtype="double", order="C")
            for i in range(num_disp):
                forces = _parse_force_lines(f3, num_atom)
                if forces is None:
                    raise RuntimeError("Failed to parse %s." % filename)
                else:
                    forces_fc3[i] = forces

    if unit_conversion_factor is not None:
        forces_fc3 *= unit_conversion_factor

    i = 0
    for disp1 in disp_dataset["first_atoms"]:
        disp1["forces"] = forces_fc3[i]
        i += 1

    for disp1 in disp_dataset["first_atoms"]:
        for disp2 in disp1["second_atoms"]:
            disp2["forces"] = forces_fc3[i]
            i += 1


def get_filename_suffix(
    mesh: Sequence[int] | NDArray[np.int64],
    grid_point: int | None = None,
    band_indices: Sequence[int] | NDArray[np.int64] | None = None,
    sigma: float | None = None,
    sigma_cutoff: float | None = None,
    temperature: float | None = None,
    filename: str | None = None,
) -> str:
    """Return filename suffix corresponding to parameters."""
    return _get_filename_suffix(
        mesh,
        grid_point=grid_point,
        band_indices=band_indices,
        sigma=sigma,
        sigma_cutoff=sigma_cutoff,
        temperature=temperature,
        middle_filename=filename,
    )


def get_length_of_first_line(f: TextIO) -> int:
    """Return length of first line of text file.

    This is used to distinguish the data format of the text file.
    Empty lines and lines starting with # are ignored.

    """
    for line in f:
        if line.strip() == "":
            continue
        elif line.strip()[0] == "#":
            continue
        else:
            f.seek(0)
            return len(line.split())

    raise RuntimeError("File doesn't contain relevant information.")


def _get_filename_suffix(
    mesh: Sequence[int] | NDArray[np.int64],
    grid_point: int | None = None,
    band_indices: Sequence[int] | NDArray[np.int64] | None = None,
    sigma: float | None = None,
    sigma_cutoff: float | None = None,
    temperature: float | None = None,
    middle_filename: str | None = None,
) -> str:
    """Return filename suffix corresponding to parameters."""
    suffix = "-m%d%d%d" % tuple(mesh)
    try:
        gp_suffix = "-g%d" % grid_point  # type: ignore[str-format]
        suffix += gp_suffix
    except TypeError:
        pass
    if band_indices is not None:
        suffix += "-"
        for bi in band_indices:
            suffix += "b%d" % (bi + 1)
    if sigma is not None:
        suffix += "-s" + _del_zeros(sigma)
        if sigma_cutoff is not None:
            sigma_cutoff_str = _del_zeros(sigma_cutoff)
            suffix += "-sd" + sigma_cutoff_str
    if temperature is not None:
        suffix += "-t" + _del_zeros(temperature)
    if middle_filename is not None:
        suffix += "." + middle_filename

    return suffix


def _del_zeros(val: float) -> str:
    """Remove trailing zeros after decimal point."""
    return ("%f" % val).rstrip("0").rstrip(r"\.")


def _parse_yaml(file_yaml: str | os.PathLike) -> dict:
    """Open yaml file and return the dictionary.

    Used only from parse_disp_fc3_yaml and parse_disp_fc2_yaml.
    So this is obsolete at v2 and later versions.

    """
    warnings.warn("_parse_yaml() is deprecated.", DeprecationWarning, stacklevel=2)

    import yaml  # type: ignore[import-untyped]

    try:
        from yaml import CLoader as Loader
    except ImportError:
        from yaml import Loader

    with open(file_yaml) as f:
        string = f.read()
    data = yaml.load(string, Loader=Loader)
    return data


def _parse_force_lines(forcefile: TextIO, num_atom: int) -> NDArray[np.double] | None:
    forces = []
    for line in forcefile:
        if line.strip() == "":
            continue
        if line.strip()[0] == "#":
            continue
        forces.append([float(x) for x in line.strip().split()])
        if len(forces) == num_atom:
            break

    if not len(forces) == num_atom:
        return None
    else:
        return np.array(forces)


def _write_cell_yaml(w: TextIO, supercell: PhonopyAtoms) -> None:
    """Write cell info.

    This is only used from write_disp_fc3_yaml and write_disp_fc2_yaml.
    These methods are also deprecated.

    """
    warnings.warn("write_cell_yaml() is deprecated.", DeprecationWarning, stacklevel=2)

    w.write("lattice:\n")
    for axis in supercell.get_cell():  # type: ignore[attr-defined]
        w.write("- [ %20.15f,%20.15f,%20.15f ]\n" % tuple(axis))
    symbols = supercell.get_chemical_symbols()  # type: ignore[attr-defined]
    positions = supercell.get_scaled_positions()  # type: ignore[attr-defined]
    w.write("atoms:\n")
    for i, (s, v) in enumerate(zip(symbols, positions, strict=True)):
        w.write("- symbol: %-2s # %d\n" % (s, i + 1))
        w.write("  position: [ %18.14f,%18.14f,%18.14f ]\n" % tuple(v))
