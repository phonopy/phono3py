"""Create dynamical matrix and solve harmonic phonons on grid."""

from __future__ import annotations

import dataclasses
from collections.abc import Sequence

import numpy as np
from numpy.typing import NDArray
from phonopy.harmonic.dynamical_matrix import (
    DynamicalMatrix,
    DynamicalMatrixGL,
    DynamicalMatrixNAC,
    diagonalize_dynamical_matrices,
)
from phonopy.phonon.grid import (
    BZGrid,
    get_grid_points_by_rotations,
    get_ir_grid_points,
)
from phonopy.phonon.symmetry_adapted_modes import get_phonons_at_qpoints_by_symmetry
from phonopy.physical_units import get_physical_units
from phonopy.structure.symmetry import Symmetry


# REMOVE-AT-V5
@dataclasses.dataclass
class PhononData:
    """Phonons on the BZ grid, including those not solved yet.

    This class will be removed in v5.0. Use
    ``phono3py.phonon.grid_phonons.Phonons``.

    The arrays are shared by reference when a PhononData instance is passed
    between objects, e.g., from Interaction to Isotope.

    Attributes
    ----------
    frequencies : ndarray
        Phonon frequencies in THz (or the unit given by the frequency
        conversion factor). shape=(bz_grid_points, num_band), dtype='double'
    eigenvectors : ndarray
        Phonon eigenvectors. The columns are the eigenvectors.
        shape=(bz_grid_points, num_band, num_band), dtype='cdouble'
    phonon_done : ndarray
        1 at the grid points where the phonons have been calculated, otherwise
        0. shape=(bz_grid_points,), dtype='byte'
    degenerate_ids : ndarray
        Smallest band index in the degenerate set of each band, see phonopy's
        get_degenerate_ids. Bands i and j at a grid point are degenerate when
        their elements are equal. It is updated by the phonon solvers at the
        solved grid points. shape=(bz_grid_points, num_band), dtype='int64'

    """

    frequencies: NDArray[np.double]
    eigenvectors: NDArray[np.cdouble]
    phonon_done: NDArray[np.byte]
    degenerate_ids: NDArray[np.int64]

    def copy(self) -> PhononData:
        """Return PhononData with copies of the arrays."""
        return PhononData(
            frequencies=self.frequencies.copy(),
            eigenvectors=self.eigenvectors.copy(),
            phonon_done=self.phonon_done.copy(),
            degenerate_ids=self.degenerate_ids.copy(),
        )

    @classmethod
    def allocate(cls, num_grid: int, num_band: int) -> PhononData:
        """Return PhononData with zero-filled arrays."""
        return cls(
            frequencies=np.zeros((num_grid, num_band), dtype="double", order="C"),
            eigenvectors=np.zeros(
                (num_grid, num_band, num_band), dtype="cdouble", order="C"
            ),
            phonon_done=np.zeros(num_grid, dtype="byte"),
            degenerate_ids=np.zeros((num_grid, num_band), dtype="int64"),
        )


def run_phonon_solver_c(
    dm: DynamicalMatrix,
    grid_address: NDArray[np.int64],
    QDinv: NDArray[np.double],
    *,
    frequency_conversion_factor: float | None = None,
    nac_q_direction: Sequence[float] | NDArray[np.double] | None = None,
    exclude_gamma_acoustic: bool = False,
) -> tuple[NDArray[np.double], NDArray[np.cdouble]]:
    """Build and solve dynamical matrices at grid addresses in C-API.

    With the Gonze-Lee NAC, the phonons are solved by ``run_phonon_solver_rust``,
    because the C code does not have the real-space sum of the dipole-dipole
    interaction, which is subtracted from the short-range force constants.

    Note
    ----
    When LAPACKE is linked in C, `phononcalc.phonons_at_gridpoints` constructs
    and solves dynamical matrices on grid points. Otherwise, it only constructs
    dynamical matrices and solves them in python.

    Parameters
    ----------
    dm : DynamicalMatrix
        DynamicalMatrix instance.
    grid_address : ndarray
        Grid addresses at which the phonons are solved. All of them are solved.
        shape=(grid_points, 3), dtype='int64'
    QDinv : ndarray
        See BZGrid.QDinv.
    frequency_conversion_factor : float, optional
        Frequency conversion factor that is multiplied with sqrt or eigenvalue
        of dynamical matrix. Default is VaspToTHz.
    nac_q_direction : array_like, optional
        q-direction in reduced coordinates for NAC at Gamma. Default is None,
        which means no NAC at Gamma.
    exclude_gamma_acoustic : bool, optional
        Set the acoustic frequencies at Gamma to zero. Default is False.

    Returns
    -------
    frequencies : ndarray
        shape=(grid_points, num_band), dtype='double'
    eigenvectors : ndarray
        The columns are the eigenvectors.
        shape=(grid_points, num_band, num_band), dtype='cdouble'

    """
    if isinstance(dm, DynamicalMatrixGL):
        solver = run_phonon_solver_rust
    else:
        solver = _run_phonon_solver_c_ext
    return solver(
        dm,
        grid_address,
        QDinv,
        frequency_conversion_factor=frequency_conversion_factor,
        nac_q_direction=nac_q_direction,
        exclude_gamma_acoustic=exclude_gamma_acoustic,
    )


def _run_phonon_solver_c_ext(
    dm: DynamicalMatrix,
    grid_address: NDArray[np.int64],
    QDinv: NDArray[np.double],
    *,
    frequency_conversion_factor: float | None = None,
    nac_q_direction: Sequence[float] | NDArray[np.double] | None = None,
    exclude_gamma_acoustic: bool = False,
) -> tuple[NDArray[np.double], NDArray[np.cdouble]]:
    """Build and solve dynamical matrices without NAC or with Wang NAC in C.

    See ``run_phonon_solver_c`` for the parameters and the returned values.

    """
    import phono3py._phono3py as phono3c  # type: ignore[import-untyped]
    import phono3py._phononcalc as phononcalc  # type: ignore[import-untyped]

    if frequency_conversion_factor is None:
        _frequency_conversion_factor = get_physical_units().DefaultToTHz
    else:
        _frequency_conversion_factor = frequency_conversion_factor

    (
        svecs,
        multi,
        masses,
        rec_lattice,  # column vectors
        positions,
        born,
        nac_factor,
        dielectric,
    ) = _extract_params(dm)

    if not isinstance(dm, DynamicalMatrixNAC):
        born = np.zeros((3, 3))  # dummy variable
        dielectric = np.zeros(3)  # dummy variable
    fc = dm.force_constants

    if nac_q_direction is None:
        is_nac_q_zero = False
        _nac_q_direction = np.zeros(3)  # dummy variable
    else:
        is_nac_q_zero = True
        _nac_q_direction = np.array(nac_q_direction, dtype="double")

    num_grid_points = len(grid_address)
    num_band = len(dm.primitive) * 3
    frequencies = np.zeros((num_grid_points, num_band), dtype="double")
    eigenvectors = np.zeros((num_grid_points, num_band, num_band), dtype="cdouble")
    fc_p2s, fc_s2p = _get_fc_elements_mapping(dm, fc)
    phononcalc.phonons_at_gridpoints(
        frequencies,
        eigenvectors,
        np.zeros(num_grid_points, dtype="byte"),  # 0 for grid points to be solved
        np.arange(num_grid_points, dtype="int64"),
        np.asarray(grid_address, dtype="int64", order="C"),
        np.asarray(QDinv, dtype="double", order="C"),
        fc,
        svecs,
        multi,
        positions,  # used only for Gonze-Lee NAC
        masses,
        fc_p2s,
        fc_s2p,
        _frequency_conversion_factor,
        born,
        dielectric,
        rec_lattice,
        _nac_q_direction,
        float(nac_factor),
        np.zeros(2),  # dd_q0, used only for Gonze-Lee NAC
        np.zeros(3),  # G_list, used only for Gonze-Lee NAC
        0.0,  # Lambda, used only for Gonze-Lee NAC
        isinstance(dm, DynamicalMatrixNAC) * 1,
        is_nac_q_zero * 1,
        0,  # 1 for Gonze-Lee NAC
        "L",
    )

    if not phono3c.include_lapacke():
        # The variable `eigenvectors` contains dynamical matrices.
        eigvals, eigenvectors = np.linalg.eigh(eigenvectors)
        frequencies = _eigenvalues_to_frequencies(eigvals, _frequency_conversion_factor)

    if exclude_gamma_acoustic:
        _zero_gamma_acoustic_at(frequencies, grid_address)

    return frequencies, eigenvectors


def run_phonon_solver_rust(
    dm: DynamicalMatrix,
    grid_address: NDArray[np.int64],
    QDinv: NDArray[np.double],
    *,
    frequency_conversion_factor: float | None = None,
    nac_q_direction: Sequence[float] | NDArray[np.double] | None = None,
    exclude_gamma_acoustic: bool = False,
) -> tuple[NDArray[np.double], NDArray[np.cdouble]]:
    """Build and solve dynamical matrices at grid addresses in Rust + python.

    Dynamical matrices are constructed in Rust via
    ``phonors.dynamical_matrices_at_gridpoints`` (and its Gonze NAC
    variant).  Eigen-decomposition is then performed for the whole batch of
    grid points at once through
    ``phonopy.harmonic.dynamical_matrix.diagonalize_dynamical_matrices``,
    which uses the phonors batched Hermitian eigensolver.

    See ``run_phonon_solver_c`` for the parameters and the returned values.

    """
    import phonors  # type: ignore[import-untyped]

    from phono3py._lang import log_dispatch

    log_dispatch("Rust", "run_phonon_solver_rust")

    if frequency_conversion_factor is None:
        _frequency_conversion_factor = get_physical_units().DefaultToTHz
    else:
        _frequency_conversion_factor = frequency_conversion_factor

    (
        svecs,
        multi,
        masses,
        rec_lattice,
        positions,
        born,
        nac_factor,
        dielectric,
    ) = _extract_params(dm)

    if isinstance(dm, DynamicalMatrixGL):
        if dm.short_range_force_constants is None:
            dm.make_Gonze_nac_dataset()
        (
            gonze_fc,
            dd_q0,
            _G_cutoff,
            _G_list,
            Lambda,
        ) = dm.Gonze_nac_dataset
        assert Lambda is not None
        fc = gonze_fc
        use_GL_NAC = True
    else:
        use_GL_NAC = False
        fc = dm.force_constants

    _nac_q_direction = (
        np.ascontiguousarray(nac_q_direction, dtype="double")
        if nac_q_direction is not None
        else None
    )

    fc_p2s, fc_s2p = _get_fc_elements_mapping(dm, fc)
    grid_address_c = np.ascontiguousarray(grid_address, dtype="int64")
    QDinv_c = np.ascontiguousarray(QDinv, dtype="double")
    fc_c = np.ascontiguousarray(fc, dtype="double")
    svecs_c = np.ascontiguousarray(svecs, dtype="double")
    multi_c = np.ascontiguousarray(multi, dtype="int64")
    masses_c = np.ascontiguousarray(masses, dtype="double")
    fc_p2s_c = np.ascontiguousarray(fc_p2s, dtype="int64")
    fc_s2p_c = np.ascontiguousarray(fc_s2p, dtype="int64")
    rec_lattice_c = np.ascontiguousarray(rec_lattice, dtype="double")
    positions_c = np.ascontiguousarray(positions, dtype="double")

    num_grid_points = len(grid_address)
    num_band = len(dm.primitive) * 3
    grid_points = np.arange(num_grid_points, dtype="int64")
    dynamical_matrices = np.zeros(
        (num_grid_points, num_band, num_band), dtype="cdouble", order="C"
    )
    if use_GL_NAC:
        phonors.dynamical_matrices_at_gridpoints_gonze(
            dynamical_matrices,
            grid_points,
            grid_address_c,
            QDinv_c,
            fc_c,
            svecs_c,
            multi_c,
            masses_c,
            fc_p2s_c,
            fc_s2p_c,
            np.ascontiguousarray(born, dtype="double"),
            np.ascontiguousarray(dielectric, dtype="double"),
            rec_lattice_c,
            positions_c,
            np.ascontiguousarray(dd_q0, dtype="cdouble"),
            float(nac_factor),
            float(Lambda),
            _nac_q_direction,
        )
    else:
        phonors.dynamical_matrices_at_gridpoints(
            dynamical_matrices,
            grid_points,
            grid_address_c,
            QDinv_c,
            fc_c,
            svecs_c,
            multi_c,
            masses_c,
            fc_p2s_c,
            fc_s2p_c,
            np.ascontiguousarray(born, dtype="double") if born is not None else None,
            np.ascontiguousarray(dielectric, dtype="double")
            if born is not None
            else None,
            rec_lattice_c if born is not None else None,
            _nac_q_direction if born is not None else None,
            float(nac_factor),
        )

    eigvals, eigenvectors = diagonalize_dynamical_matrices(dynamical_matrices)
    assert eigenvectors is not None
    frequencies = _eigenvalues_to_frequencies(eigvals, _frequency_conversion_factor)

    if exclude_gamma_acoustic:
        _zero_gamma_acoustic_at(frequencies, grid_address)

    return frequencies, eigenvectors


def run_phonon_solver_py(
    dm: DynamicalMatrix,
    grid_address: NDArray[np.int64],
    QDinv: NDArray[np.double],
    *,
    frequency_conversion_factor: float | None = None,
    exclude_gamma_acoustic: bool = False,
) -> tuple[NDArray[np.double], NDArray[np.cdouble]]:
    """Build and solve dynamical matrices at grid addresses in Python.

    This is the reference implementation of run_phonon_solver_rust, and it is
    not used in the calculations. NAC along a q-direction at Gamma is not
    supported.

    See ``run_phonon_solver_c`` for the parameters and the returned values.

    """
    if frequency_conversion_factor is None:
        _frequency_conversion_factor = get_physical_units().DefaultToTHz
    else:
        _frequency_conversion_factor = frequency_conversion_factor

    num_band = len(dm.primitive) * 3
    frequencies = np.zeros((len(grid_address), num_band), dtype="double")
    eigenvectors = np.zeros((len(grid_address), num_band, num_band), dtype="cdouble")
    for i, address in enumerate(grid_address):
        dm.run(np.dot(address, QDinv.T))
        assert dm.dynamical_matrix is not None
        eigvals, eigenvectors[i] = np.linalg.eigh(dm.dynamical_matrix)
        frequencies[i] = _eigenvalues_to_frequencies(
            eigvals, _frequency_conversion_factor
        )

    if exclude_gamma_acoustic:
        _zero_gamma_acoustic_at(frequencies, grid_address)

    return frequencies, eigenvectors


def run_phonon_solver_by_symmetry(
    dm: DynamicalMatrix,
    grid_address: NDArray[np.int64],
    QDinv: NDArray[np.double],
    primitive_symmetry: Symmetry,
    *,
    frequency_conversion_factor: float | None = None,
    nac_q_direction: Sequence[float] | NDArray[np.double] | None = None,
    exclude_gamma_acoustic: bool = False,
) -> tuple[NDArray[np.double], NDArray[np.cdouble], NDArray[np.int64]]:
    """Solve phonons at grid addresses with degenerate bands found by symmetry.

    Phonopy's get_phonons_at_qpoints_by_symmetry is used. It cannot be used
    when phonopy's is_symmetry_adapted_available returns False.

    See ``run_phonon_solver_c`` for the other parameters and the first two
    returned values.

    Parameters
    ----------
    primitive_symmetry : Symmetry
        Symmetry of the primitive cell of dm.

    Returns
    -------
    frequencies : ndarray
    eigenvectors : ndarray
    degenerate_ids : ndarray
        Smallest band index in the degenerate set of each band.
        shape=(grid_points, num_band), dtype='int64'

    """
    if frequency_conversion_factor is None:
        _frequency_conversion_factor = get_physical_units().DefaultToTHz
    else:
        _frequency_conversion_factor = frequency_conversion_factor

    frequencies, eigenvectors, degenerate_ids = get_phonons_at_qpoints_by_symmetry(
        dm,
        np.dot(grid_address, QDinv.T),
        _frequency_conversion_factor,
        primitive_symmetry,
        nac_q_direction=(
            np.array(nac_q_direction, dtype="double")
            if nac_q_direction is not None
            else None
        ),
    )

    if exclude_gamma_acoustic:
        _zero_gamma_acoustic_at(frequencies, grid_address)

    return frequencies, eigenvectors, degenerate_ids


def run_phonon_solver_with_eigvec_rotation(
    dynamical_matrix: DynamicalMatrix,
    bz_grid: BZGrid,
    atomic_permutations: NDArray[np.int64],
    frequency_conversion_factor: float | None = None,
    exclude_gamma_acoustic: bool = False,
) -> tuple[NDArray[np.double], NDArray[np.cdouble]]:
    """Solve phonons at ir-grid points and rotate them to all BZ-grid points.

    This is a reference implementation, and it is not used in the calculations.
    The phonons at the grid points that no space group operation reaches are
    the complex conjugates of those at -q, which are solved if needed. NAC along
    a q-direction at Gamma is not supported.

    The frequencies agree with those of run_phonon_solver_rust. The
    eigenvectors can differ by phase factors and by the choice in the degenerate
    subspaces.

    Parameters
    ----------
    dynamical_matrix : DynamicalMatrix
        Dynamical matrix.
    bz_grid : BZGrid
        Grid information in reciprocal space.
    atomic_permutations : ndarray
        Atomic permutations of the primitive cell by the space group operations,
        i.e., Symmetry.atomic_permutations of the primitive cell.
        shape=(space_group_operations, atoms), dtype='int64'
    frequency_conversion_factor : float, optional
        Phonon frequency conversion factor to THz. Default is that of VASP.
    exclude_gamma_acoustic : bool, optional
        When True, the frequencies of the three modes at Gamma with the smallest
        absolute values are set to zero. Default is False.

    Returns
    -------
    frequencies : ndarray
        shape=(bz_grid_points, num_band), dtype='double'
    eigenvectors : ndarray
        shape=(bz_grid_points, num_band, num_band), dtype='cdouble'

    """
    num_grid_points = len(bz_grid.addresses)
    num_band = len(dynamical_matrix.primitive) * 3
    frequencies = np.zeros((num_grid_points, num_band), dtype="double")
    eigenvectors = np.zeros((num_grid_points, num_band, num_band), dtype="cdouble")
    solved = np.zeros(num_grid_points, dtype=bool)

    def solve_at(grid_points: NDArray[np.int64]) -> None:
        frequencies[grid_points], eigenvectors[grid_points] = run_phonon_solver_rust(
            dynamical_matrix,
            bz_grid.addresses[grid_points],
            bz_grid.QDinv,
            frequency_conversion_factor=frequency_conversion_factor,
            exclude_gamma_acoustic=exclude_gamma_acoustic,
        )
        solved[grid_points] = True

    ir_grid_points, _, _ = get_ir_grid_points(bz_grid)
    ir_bz_grid_points = bz_grid.grg2bzg[ir_grid_points]
    solve_at(ir_bz_grid_points)

    translations = bz_grid.grid_symmetry_dataset.translations  # type: ignore
    for op_i, rec_i in enumerate(_get_reciprocal_rotation_indices(bz_grid)):
        for ir_gp in ir_bz_grid_points:
            gp = get_grid_points_by_rotations(
                ir_gp,
                bz_grid,
                reciprocal_rotations=bz_grid.rotations[rec_i].reshape(1, 3, 3),
                with_surface=True,
            )[0]
            if solved[gp]:
                continue
            solved[gp] = True
            frequencies[gp] = frequencies[ir_gp]
            eigenvectors[gp] = _rotate_eigenvectors(
                eigenvectors[ir_gp],
                np.dot(bz_grid.QDinv, bz_grid.addresses[gp]),
                bz_grid.rotations_cartesian[rec_i],
                translations[op_i],
                atomic_permutations[op_i],
            )

    inversion = -np.eye(3, dtype="int64").reshape(1, 3, 3)
    for gp in range(num_grid_points):
        if solved[gp]:
            continue
        gp_minus_q = get_grid_points_by_rotations(
            gp, bz_grid, reciprocal_rotations=inversion, with_surface=True
        )[0]
        if not solved[gp_minus_q]:
            solve_at(np.array([gp_minus_q], dtype="int64"))
        solved[gp] = True
        frequencies[gp] = frequencies[gp_minus_q]
        eigenvectors[gp] = eigenvectors[gp_minus_q].conj()

    return frequencies, eigenvectors


def _get_reciprocal_rotation_indices(bz_grid: BZGrid) -> list[int]:
    """Return indices of reciprocal rotations of the space group operations.

    The reciprocal rotations that are made by time reversal symmetry are not
    included.

    """
    rotations = bz_grid.grid_symmetry_dataset.rotations  # type: ignore
    indices = []
    for rot in rotations:
        for i, rec_rot in enumerate(bz_grid.reciprocal_operations):
            if (rec_rot.T == rot).all():
                indices.append(i)
                break
    assert len(indices) == len(rotations)
    return indices


def _rotate_eigenvectors(
    eigenvectors: NDArray[np.cdouble],
    rotated_qpoint: NDArray[np.double],
    rotation_cartesian: NDArray[np.double],
    translation: NDArray[np.double],
    atomic_permutation: NDArray[np.int64],
) -> NDArray[np.cdouble]:
    """Return eigenvectors at Rq made from those at q.

    e_j'(Rq) = R e_j(q) exp(-i Rq.tau), where j and j' are the atoms before and
    after the operation (R, tau).

    """
    num_band = len(eigenvectors)
    phase_factor = np.exp(-2j * np.pi * np.dot(rotated_qpoint, translation))
    vectors = eigenvectors.reshape(-1, 3, num_band)[atomic_permutation]
    rotated = np.einsum("ab,jbn->jan", rotation_cartesian, vectors)
    return rotated.reshape(num_band, num_band) * phase_factor


def zero_gamma_acoustic_frequencies(
    frequencies: NDArray[np.double], gp_Gamma: int
) -> None:
    """Set the frequencies of the acoustic modes at Gamma to zero in place.

    The acoustic modes are the three modes at Gamma with the smallest absolute
    frequencies, as in phonopy's ``gamma_acoustic_bands``.

    Parameters
    ----------
    frequencies : ndarray
        Phonon frequencies at grid points.
        shape=(grid_points, num_band), dtype='double'
    gp_Gamma : int
        Index of Gamma in the first axis of frequencies.

    """
    acoustic_bands = np.argsort(np.abs(frequencies[gp_Gamma]))[:3]
    frequencies[gp_Gamma, acoustic_bands] = 0


def _zero_gamma_acoustic_at(
    frequencies: NDArray[np.double], grid_address: NDArray[np.int64]
) -> None:
    """Apply zero_gamma_acoustic_frequencies to Gamma among grid_address.

    Parameters
    ----------
    frequencies : ndarray
        shape=(grid_points, num_band), dtype='double'
    grid_address : ndarray
        shape=(grid_points, 3), dtype='int64'

    """
    for i in np.where((np.asarray(grid_address) == 0).all(axis=1))[0]:
        zero_gamma_acoustic_frequencies(frequencies, int(i))


def _eigenvalues_to_frequencies(
    eigvals: NDArray[np.double], frequency_conversion_factor: float
) -> NDArray[np.double]:
    """Return frequencies, negative for the negative eigenvalues."""
    return np.sign(eigvals) * np.sqrt(np.abs(eigvals)) * frequency_conversion_factor


def _extract_params(
    dm: DynamicalMatrix | DynamicalMatrixNAC,
) -> tuple[
    NDArray[np.double],
    NDArray[np.int64],
    NDArray[np.double],
    NDArray[np.double],
    NDArray[np.double],
    NDArray[np.double] | None,
    float,
    NDArray[np.double] | None,
]:
    svecs, multi = dm.primitive.get_smallest_vectors()
    assert dm.primitive.store_dense_svecs

    masses = np.asarray(dm.primitive.masses, dtype="double")
    rec_lattice = np.asarray(
        np.linalg.inv(dm.primitive.cell), dtype="double", order="C"
    )
    positions = np.asarray(dm.primitive.positions, dtype="double", order="C")
    if isinstance(dm, DynamicalMatrixNAC):
        born = dm.born
        nac_factor = dm.nac_factor
        dielectric = dm.dielectric_constant
    else:
        born = None
        nac_factor = 0
        dielectric = None

    return (
        svecs,
        multi,
        masses,
        rec_lattice,
        positions,
        born,
        nac_factor,
        dielectric,
    )


def _get_fc_elements_mapping(
    dm: DynamicalMatrix, fc: NDArray[np.double]
) -> tuple[NDArray[np.int64], NDArray[np.int64]]:
    p2s_map = dm.primitive.p2s_map
    s2p_map = dm.primitive.s2p_map
    if fc.shape[0] == fc.shape[1]:  # full fc
        fc_p2s = p2s_map
        fc_s2p = s2p_map
    else:  # compact fc
        primitive = dm.primitive
        p2p_map = primitive.p2p_map
        s2pp_map = np.array(
            [p2p_map[s2p_map[i]] for i in range(len(s2p_map))], dtype="int64"
        )
        fc_p2s = np.arange(len(p2s_map), dtype="int64")
        fc_s2p = s2pp_map

    return fc_p2s, fc_s2p
