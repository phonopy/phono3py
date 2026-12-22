# SPDX-License-Identifier: BSD-3-Clause
"""Functions to compute and symmetrize fc2 and fc3.

These functions return ForceConstants. The supercell, primitive cell and
symmetry have to be those of the force constants. For fc2, they can be different
from those for fc3.

"""

from __future__ import annotations

from typing import Literal

import numpy as np
from numpy.typing import NDArray
from phonopy.harmonic.displacement import DisplacementDataset
from phonopy.harmonic.force_constants import (
    symmetrize_compact_force_constants,
    symmetrize_force_constants,
)
from phonopy.interface.fc_calculator import get_fc_solver
from phonopy.interface.symfc import (
    SymfcFCSolver,
    parse_symfc_options,
    symmetrize_by_projector,
)
from phonopy.structure.atoms import PhonopyAtoms
from phonopy.structure.cells import Primitive
from phonopy.structure.symmetry import Symmetry

from phono3py.interface.fc_calculator import FC3Solver
from phono3py.phonon3.displacement_fc3 import Fc3DisplacementDataset
from phono3py.phonon3.fc3 import (
    set_permutation_symmetry_compact_fc3,
    set_permutation_symmetry_fc3,
    set_translational_invariance_compact_fc3,
    set_translational_invariance_fc3,
)
from phono3py.phonon3.force_constants import ForceConstants


def produce_fc3(
    dataset: Fc3DisplacementDataset,
    supercell: PhonopyAtoms,
    primitive: Primitive,
    symmetry: Symmetry,
    is_compact_fc: bool = True,
    fc_calculator: Literal["traditional", "symfc", "alm"] | None = None,
    fc_calculator_options: str | None = None,
    log_level: int = 0,
    lang: Literal["C", "Rust"] = "Rust",
) -> ForceConstants:
    """Compute fc2 and fc3 from displacements and forces.

    Parameters
    ----------
    dataset : Fc3DisplacementDataset
        Displacements and forces of supercells.
    supercell : PhonopyAtoms
        Supercell.
    primitive : Primitive
        Primitive cell.
    symmetry : Symmetry
        Symmetry of supercell.
    is_compact_fc : bool, optional
        Compute force constants in the compact form if True, or in the full form
        if False. Default is True.
    fc_calculator : str, optional
        Force constants calculator. Default is None, which means "traditional".
    fc_calculator_options : str, optional
        Options passed to the calculator. Options for fc2 and fc3 separated by
        "|" are not supported.
    log_level : int, optional
        Log level. Default is 0.
    lang : str, optional
        Backend. Default is "Rust".

    Returns
    -------
    ForceConstants
        Both fc2 and fc3 are set. The cutoffs and nonzero indices are set when
        they are available from symfc.

    """
    fc_solver = FC3Solver(
        "traditional" if fc_calculator is None else fc_calculator,
        supercell,
        symmetry=symmetry,
        dataset=dataset,  # type: ignore[arg-type]
        is_compact_fc=is_compact_fc,
        primitive=primitive,
        orders=[2, 3],
        options=fc_calculator_options,
        log_level=log_level,
        lang=lang,
    )
    cutoffs: dict[int, float | None] = {}
    fc3_nonzero_indices: NDArray[np.byte] | None = None
    if isinstance(fc_solver.fc_solver, SymfcFCSolver):
        cutoffs = _get_symfc_cutoffs(fc_solver.fc_solver)
        nonzero_indices = fc_solver.fc_solver.get_nonzero_atomic_indices_fc3()
        if nonzero_indices is not None:
            if is_compact_fc:
                nonzero_indices = nonzero_indices[primitive.p2s_map]
            fc3_nonzero_indices = np.array(nonzero_indices, dtype="byte", order="C")

    return ForceConstants(
        fc2=fc_solver.force_constants[2],
        fc2_cutoff=cutoffs.get(2),
        fc3=fc_solver.force_constants[3],
        fc3_nonzero_indices=fc3_nonzero_indices,
        fc3_cutoff=cutoffs.get(3),
    )


def produce_fc2(
    dataset: DisplacementDataset,
    supercell: PhonopyAtoms,
    primitive: Primitive,
    symmetry: Symmetry,
    is_compact_fc: bool = True,
    fc_calculator: Literal["traditional", "symfc", "alm"] | None = None,
    fc_calculator_options: str | None = None,
    log_level: int = 0,
    lang: Literal["C", "Rust"] = "Rust",
) -> ForceConstants:
    """Compute fc2 from displacements and forces.

    See produce_fc3 for the parameters.

    Returns
    -------
    ForceConstants
        Only fc2 is set. The cutoff is set when it is available from symfc.

    """
    fc_solver = get_fc_solver(
        supercell,
        dataset,
        primitive=primitive,
        fc_calculator=fc_calculator,
        fc_calculator_options=fc_calculator_options,
        orders=[2],
        is_compact_fc=is_compact_fc,
        symmetry=symmetry,
        log_level=log_level,
        lang=lang,
    )
    cutoffs: dict[int, float | None] = {}
    if isinstance(fc_solver.fc_solver, SymfcFCSolver):
        cutoffs = _get_symfc_cutoffs(fc_solver.fc_solver)

    return ForceConstants(fc2=fc_solver.force_constants[2], fc2_cutoff=cutoffs.get(2))


def symmetrize_fc3(
    fcs: ForceConstants,
    supercell: PhonopyAtoms,
    primitive: Primitive,
    symmetry: Symmetry,
    use_symfc_projector: bool = False,
    options: str | None = None,
    log_level: int = 0,
    lang: Literal["C", "Rust"] = "Rust",
) -> ForceConstants:
    """Symmetrize fc3 by symfc projector or the traditional approach.

    The nonzero indices and cutoff of fc3 are kept.

    The traditional approach overwrites the array ``fcs.fc3``, and the returned
    instance shares it. The symfc projector does not change it.

    Parameters
    ----------
    fcs : ForceConstants
        Force constants in which fc3 is set.
    supercell : PhonopyAtoms
        Supercell.
    primitive : Primitive
        Primitive cell.
    symmetry : Symmetry
        Symmetry of supercell. This is used only by the symfc projector.
    use_symfc_projector : bool, optional
        Use the symfc projector if True, or the traditional approach if False.
        Default is False.
    options : str, optional
        Options of symfc for the symfc projector. For the traditional approach,
        "level=N" applies translational and permutation symmetries alternately N
        times. The default level is 3.
    log_level : int, optional
        Log level. Default is 0.
    lang : str, optional
        Backend. Default is "Rust".

    """
    fc3 = fcs.fc3
    if fc3 is None:
        raise RuntimeError("fc3 is not set. Call produce_fc3 first.")

    if use_symfc_projector:
        if log_level:
            print("Symmetrizing fc3 by symfc projector.", flush=True)
        fc3 = symmetrize_by_projector(
            supercell,
            fc3,
            3,
            primitive=primitive,
            options=None if options is None else parse_symfc_options(options, 3),
            log_level=log_level,
            show_credit=True,
            symmetry=symmetry,
        )
    else:  # CHANGE-AT-V5: Do not overwrite the given array.
        level = _parse_level(options)
        if log_level:
            print(f"Symmetrizing fc3 by traditional approach (N={level}).", flush=True)
        for _ in range(level):
            if fc3.shape[0] == fc3.shape[1]:
                set_translational_invariance_fc3(fc3)
                set_permutation_symmetry_fc3(fc3, lang=lang)
            else:
                set_translational_invariance_compact_fc3(fc3, primitive, lang=lang)
                set_permutation_symmetry_compact_fc3(fc3, primitive, lang=lang)

    return fcs.with_fc3(
        fc3, nonzero_indices=fcs.fc3_nonzero_indices, cutoff=fcs.fc3_cutoff
    )


def symmetrize_fc2(
    fcs: ForceConstants,
    supercell: PhonopyAtoms,
    primitive: Primitive,
    symmetry: Symmetry,
    use_symfc_projector: bool = False,
    options: str | None = None,
    log_level: int = 0,
    lang: Literal["C", "Rust"] = "Rust",
) -> ForceConstants:
    """Symmetrize fc2 by symfc projector or the traditional approach.

    The cutoff of fc2 is kept.

    The traditional approach overwrites the array ``fcs.fc2``, and the returned
    instance shares it. The symfc projector does not change it.

    See symmetrize_fc3 for the parameters.

    """
    fc2 = fcs.fc2
    if fc2 is None:
        raise RuntimeError(
            "fc2 is not set. Call produce_fc3 or produce_fc2 (phonon_fc2) first."
        )
    assert fc2.shape[1] == len(supercell)

    if use_symfc_projector:
        if log_level:
            print("Symmetrizing fc2 by symfc projector.", flush=True)
        fc2 = symmetrize_by_projector(
            supercell,
            fc2,
            2,
            primitive=primitive,
            options=None if options is None else parse_symfc_options(options, 2),
            log_level=log_level,
            show_credit=True,
            symmetry=symmetry,
        )
    else:  # CHANGE-AT-V5: Do not overwrite the given array.
        level = _parse_level(options)
        if log_level:
            print(f"Symmetrizing fc2 by traditional approach (N={level}).", flush=True)
        for _ in range(level):
            if fc2.shape[0] == fc2.shape[1]:
                symmetrize_force_constants(fc2, lang=lang)
            else:
                symmetrize_compact_force_constants(fc2, primitive, lang=lang)

    return fcs.with_fc2(fc2, cutoff=fcs.fc2_cutoff)


def _get_symfc_cutoffs(symfc_solver: SymfcFCSolver) -> dict[int, float | None]:
    """Return cutoff distances with orders of force constants as keys."""
    options = symfc_solver.options
    if options is None or "cutoff" not in options:
        return {}
    return options["cutoff"]


def _parse_level(options: str | None) -> int:
    """Return N of "level=N" in options of the traditional symmetrization."""
    level = 3
    if options is not None:
        for option in options.split(","):
            if "level" in option.lower():
                try:
                    level = int(option.split("=")[1].split()[0])
                except ValueError:
                    pass
                break
    return level
