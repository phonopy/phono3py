"""Create dynamical matrix and solve harmonic phonons on grid."""

from __future__ import annotations

import dataclasses
from collections.abc import Sequence
from typing import Literal

import numpy as np
from numpy.typing import NDArray
from phonopy.harmonic.dynamical_matrix import (
    DynamicalMatrix,
    DynamicalMatrixGL,
    DynamicalMatrixNAC,
    diagonalize_dynamical_matrices,
)
from phonopy.phonon.degeneracy import get_degenerate_ids
from phonopy.phonon.grid import (
    BZGrid,
    get_grid_points_by_rotations,
    get_ir_grid_points,
)
from phonopy.physical_units import get_physical_units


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
    frequencies: NDArray[np.double],
    eigenvectors: NDArray[np.cdouble],
    phonon_done: NDArray[np.byte],
    grid_points: Sequence[int] | NDArray[np.int64],
    grid_address: NDArray[np.int64],
    QDinv: NDArray[np.double],
    frequency_conversion_factor: float | None = None,
    nac_q_direction: Sequence[float]
    | NDArray[np.double]
    | None = None,  # in reduced coordinates
    lapack_zheev_uplo: Literal["L", "U"] = "L",
    exclude_gamma_acoustic: bool = False,
    degenerate_ids: NDArray[np.int64] | None = None,
) -> None:
    """Build and solve dynamical matrices on grid in C-API.

    Note
    ----
    When LAPACKE is linked in C, `phononcalc.phonons_at_gridpoints` constructs
    and solves dynamical matrices on grid points. Otherwise, it only constructs
    dynamical matrices and solves them in python.

    Parameters
    ----------
    dm : DynamicalMatrix
        DynamicalMatrix instance.
    frequencies, eigenvectors, phonon_done :
        See PhononData.
    grid_points : ndarray
        Grid point indices.
        shape=(grid_points, ), dtype='int64'
    grid_address : ndarray
        See BZGrid.addresses.
    QDinv : ndarray
        See BZGrid.QDinv.
    frequency_conversion_factor : float, optional
        Frequency conversion factor that is multiplied with sqrt or eigenvalue
        of dynamical matrix. Default is VaspToTHz.
    nac_q_direction : array_like, optional
        See Interaction.nac_q_direction. Default is None.
    lapack_zheev_uplo : str, optional
        'U' or 'L' for lapack zheev solver. Default is 'L'.
    exclude_gamma_acoustic : bool, optional
        Set the acoustic frequencies at Gamma to zero. Default is False.
    degenerate_ids : ndarray, optional
        When given, the degenerate sets at the solved grid points are written
        after the frequencies, see phonopy's get_degenerate_ids.
        shape=(bz_grid_points, num_band), dtype='int64'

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

    if isinstance(dm, DynamicalMatrixGL):
        if dm.short_range_force_constants is None:
            dm.make_Gonze_nac_dataset()

        (
            gonze_fc,  # fc where the dipole-diple contribution is removed.
            dd_q0,  # second term of dipole-dipole expression.
            G_cutoff,  # Cutoff radius in reciprocal space. This will not be used.
            G_list,  # List of G points where d-d interactions are integrated.
            Lambda,
        ) = dm.Gonze_nac_dataset  # Convergence parameter
        assert Lambda is not None
        fc = gonze_fc
        use_GL_NAC = True
    else:
        use_GL_NAC = False
        positions = np.zeros(3)  # dummy variable
        dd_q0 = np.zeros(2)  # type: ignore[assignment]  # dummy variable
        G_list = np.zeros(3)  # dummy variable
        Lambda = 0  # dummy variable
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

    assert lapack_zheev_uplo in ("L", "U")

    if not phono3c.include_lapacke():
        # phonon_done is set even with phono3c.include_lapacke() == 0 for which
        # dynamical matrices are not diagonalized in
        # phononcalc.phonons_at_gridpoints.
        phonon_undone = np.where(phonon_done == 0)[0]

    fc_p2s, fc_s2p = _get_fc_elements_mapping(dm, fc)
    phononcalc.phonons_at_gridpoints(
        frequencies,
        eigenvectors,
        phonon_done,
        np.asarray(grid_points, dtype="int64"),
        np.asarray(grid_address, dtype="int64", order="C"),
        np.asarray(QDinv, dtype="double", order="C"),
        fc,
        svecs,
        multi,
        positions,
        masses,
        fc_p2s,
        fc_s2p,
        _frequency_conversion_factor,
        born,
        dielectric,
        rec_lattice,
        _nac_q_direction,
        float(nac_factor),
        dd_q0,
        G_list,
        float(Lambda),
        isinstance(dm, DynamicalMatrixNAC) * 1,
        is_nac_q_zero * 1,
        use_GL_NAC * 1,
        lapack_zheev_uplo,
    )

    if not phono3c.include_lapacke():
        # The variable `eigenvectors` contains dynamical matrices.
        # They are diagonalized in python as follows.
        for gp in phonon_undone:
            frequencies[gp], eigenvectors[gp] = np.linalg.eigh(
                eigenvectors[gp], UPLO=lapack_zheev_uplo
            )
        frequencies[phonon_undone] = (
            np.sign(frequencies[phonon_undone])
            * np.sqrt(np.abs(frequencies[phonon_undone]))
            * _frequency_conversion_factor
        )

    if exclude_gamma_acoustic:
        _zero_gamma_acoustic_at(frequencies, phonon_done, grid_points, grid_address)
    if degenerate_ids is not None:
        gps = np.asarray(grid_points, dtype="int64")
        degenerate_ids[gps] = get_degenerate_ids(frequencies[gps])


def run_phonon_solver_rust(
    dm: DynamicalMatrix,
    frequencies: NDArray[np.double],
    eigenvectors: NDArray[np.cdouble],
    phonon_done: NDArray[np.byte],
    grid_points: Sequence[int] | NDArray[np.int64],
    grid_address: NDArray[np.int64],
    QDinv: NDArray[np.double],
    frequency_conversion_factor: float | None = None,
    nac_q_direction: Sequence[float]
    | NDArray[np.double]
    | None = None,  # in reduced coordinates
    lapack_zheev_uplo: Literal["L", "U"] = "L",
    exclude_gamma_acoustic: bool = False,
    degenerate_ids: NDArray[np.int64] | None = None,
) -> None:
    """Build and solve dynamical matrices on grid in Rust + python.

    Dynamical matrices are constructed in Rust via
    ``phonors.dynamical_matrices_at_gridpoints`` (and its Gonze NAC
    variant).  Eigen-decomposition is then performed for the whole batch of
    grid points at once through
    ``phonopy.harmonic.dynamical_matrix.diagonalize_dynamical_matrices``,
    which dispatches to the phonors batched Hermitian eigensolver when
    available and falls back to ``numpy.linalg.eigh`` otherwise.  The batched
    path requires the lower triangle (UPLO='L'); UPLO='U' keeps the per-q
    ``numpy.linalg.eigh`` loop.

    See ``run_phonon_solver_c`` for parameter documentation.

    """
    import phonors  # type: ignore[import-untyped]

    from phono3py._lang import log_dispatch

    log_dispatch("Rust", "run_phonon_solver_rust")

    if frequency_conversion_factor is None:
        _frequency_conversion_factor = get_physical_units().DefaultToTHz
    else:
        _frequency_conversion_factor = frequency_conversion_factor

    assert lapack_zheev_uplo in ("L", "U")

    requested = np.asarray(grid_points, dtype="int64")
    undone = np.unique(requested[phonon_done[requested] == 0])
    if len(undone) == 0:
        return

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
            G_list,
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

    if use_GL_NAC:
        phonors.dynamical_matrices_at_gridpoints_gonze(
            eigenvectors,
            undone,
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
            np.ascontiguousarray(G_list, dtype="double"),
            float(nac_factor),
            float(Lambda),
            _nac_q_direction,
        )
    else:
        phonors.dynamical_matrices_at_gridpoints(
            eigenvectors,
            undone,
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

    if lapack_zheev_uplo == "L":
        # faer (used by phonors) reads the lower triangle only, matching
        # UPLO='L'. Gather a contiguous batch of dynamical matrices,
        # diagonalize them at once, and scatter the results back. The grid
        # phonons always need eigenvectors for the ph-ph interaction, so the
        # values+vectors kernel is used. eigenvectors[undone] fancy-indexing
        # returns a copy, so the helper's non-destructive (separate
        # input/output buffers) contract is satisfied. The helper falls back to
        # numpy when phonors is not importable.
        dms = np.ascontiguousarray(eigenvectors[undone])
        eigvals, vecs = diagonalize_dynamical_matrices(dms, with_eigenvectors=True)
        assert vecs is not None
        frequencies[undone] = (
            np.sign(eigvals) * np.sqrt(np.abs(eigvals)) * _frequency_conversion_factor
        )
        eigenvectors[undone] = vecs
    else:  # faer reads the lower triangle only; keep numpy for UPLO='U'.
        for gp in undone:
            eigvals, vecs = np.linalg.eigh(eigenvectors[gp], UPLO=lapack_zheev_uplo)
            frequencies[gp] = (
                np.sign(eigvals)
                * np.sqrt(np.abs(eigvals))
                * _frequency_conversion_factor
            )
            eigenvectors[gp] = vecs
    phonon_done[undone] = 1

    if exclude_gamma_acoustic:
        _zero_gamma_acoustic_at(frequencies, phonon_done, undone, grid_address)
    if degenerate_ids is not None:
        degenerate_ids[undone] = get_degenerate_ids(frequencies[undone])


def run_phonon_solver_py(
    grid_point: int,
    phonon_done: NDArray[np.byte],
    frequencies: NDArray[np.double],
    eigenvectors: NDArray[np.cdouble],
    grid_address: NDArray[np.int64],
    QDinv: NDArray[np.double],
    dynamical_matrix: DynamicalMatrix,
    frequency_conversion_factor: float | None = None,
    lapack_zheev_uplo: Literal["L", "U"] = "L",
    exclude_gamma_acoustic: bool = False,
    degenerate_ids: NDArray[np.int64] | None = None,
) -> None:
    """Build and solve the dynamical matrix at a grid point in Python.

    This is the reference implementation of run_phonon_solver_rust, and it is
    not used in the calculations. NAC along a q-direction at Gamma is not
    supported.

    """
    if frequency_conversion_factor is None:
        _frequency_conversion_factor = get_physical_units().DefaultToTHz
    else:
        _frequency_conversion_factor = frequency_conversion_factor

    gp = grid_point
    if phonon_done[gp] == 0:
        phonon_done[gp] = 1
        q = np.dot(grid_address[gp], QDinv.T)
        dynamical_matrix.run(q)
        dm = dynamical_matrix.dynamical_matrix
        assert dm is not None
        eigvals, eigvecs = np.linalg.eigh(dm, UPLO=lapack_zheev_uplo)
        eigvals = eigvals.real  # type: ignore[no-untyped-call]
        frequencies[gp] = (
            np.sqrt(np.abs(eigvals)) * np.sign(eigvals) * _frequency_conversion_factor
        )
        eigenvectors[gp] = eigvecs
        if exclude_gamma_acoustic:
            _zero_gamma_acoustic_at(frequencies, phonon_done, [gp], grid_address)
        if degenerate_ids is not None:
            degenerate_ids[gp] = get_degenerate_ids(frequencies[gp : gp + 1])[0]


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
    phonon_done = np.zeros(num_grid_points, dtype="byte")

    def solve_at(grid_points: NDArray[np.int64]) -> None:
        run_phonon_solver_rust(
            dynamical_matrix,
            frequencies,
            eigenvectors,
            phonon_done,
            grid_points,
            bz_grid.addresses,
            bz_grid.QDinv,
            frequency_conversion_factor=frequency_conversion_factor,
            exclude_gamma_acoustic=exclude_gamma_acoustic,
        )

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
            if phonon_done[gp]:
                continue
            phonon_done[gp] = 1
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
        if phonon_done[gp]:
            continue
        gp_minus_q = get_grid_points_by_rotations(
            gp, bz_grid, reciprocal_rotations=inversion, with_surface=True
        )[0]
        solve_at(np.array([gp_minus_q], dtype="int64"))
        phonon_done[gp] = 1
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
    frequencies: NDArray[np.double],
    phonon_done: NDArray[np.byte],
    gp_Gamma: int | None,
) -> None:
    """Set the frequencies of the acoustic modes at Gamma to zero in place.

    The acoustic modes are the three modes at Gamma with the smallest absolute
    frequencies, as in phonopy's ``gamma_acoustic_bands``. Nothing is done
    when the grid does not contain Gamma or its phonons are not solved.

    Parameters
    ----------
    frequencies : ndarray
        Phonon frequencies on BZ-grid points.
        shape=(bz_grid_points, num_band), dtype='double'
    phonon_done : ndarray
        1 for the BZ-grid points whose phonons are solved.
        shape=(bz_grid_points,), dtype='byte'
    gp_Gamma : int or None
        BZ-grid point of Gamma, None when the grid does not contain Gamma.

    """
    if gp_Gamma is not None and phonon_done[gp_Gamma]:
        acoustic_bands = np.argsort(np.abs(frequencies[gp_Gamma]))[:3]
        frequencies[gp_Gamma, acoustic_bands] = 0


def _zero_gamma_acoustic_at(
    frequencies: NDArray[np.double],
    phonon_done: NDArray[np.byte],
    grid_points: Sequence[int] | NDArray[np.int64],
    grid_address: NDArray[np.int64],
) -> None:
    """Apply zero_gamma_acoustic_frequencies to Gamma among grid_points.

    Parameters
    ----------
    frequencies : ndarray
        shape=(bz_grid_points, num_band), dtype='double'
    phonon_done : ndarray
        shape=(bz_grid_points,), dtype='byte'
    grid_points : array_like
        BZ-grid points just solved. shape=(grid_points,), dtype='int64'
    grid_address : ndarray
        BZ-grid addresses. shape=(bz_grid_points, 3), dtype='int64'

    """
    for gp in grid_points:
        if (grid_address[gp] == 0).all():
            zero_gamma_acoustic_frequencies(frequencies, phonon_done, int(gp))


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
