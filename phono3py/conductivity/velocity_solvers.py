"""Velocity solver building blocks for conductivity calculations."""

from __future__ import annotations

from typing import get_args

import numpy as np
from numpy.typing import NDArray
from phonopy.phonon.grid import (
    get_grid_points_by_rotations,
    get_qpoints_from_bz_grid_points,
)
from phonopy.phonon.group_velocity import GroupVelocity
from phonopy.phonon.velocity_matrix import VelocityMatrix

from phono3py.conductivity.build_components import DegenerateIntraband
from phono3py.conductivity.grid_point_data import VelocityResult
from phono3py.conductivity.utils import (
    VOIGT_INDEX_PAIRS,
    get_kappa_star_operations,
    get_little_cogroup_order,
)
from phono3py.phonon3.interaction import Interaction


def _make_direction_rule() -> tuple[NDArray[np.double], NDArray[np.double]]:
    """Make the directions and weights for the mean over the directions.

    The rule has 4000 nearly uniform directions on a Fibonacci spiral with
    equal weights, rotated by a fixed rotation that is not related to any
    crystal, so that no direction lies on a plane of the crystal except by
    accident.  The rotation is the matrix given by
    ``scipy.spatial.transform.Rotation.random(random_state=12345)``.

    The integrand of the mean is not smooth at the directions along which two
    bands of a set have the same slope, and symmetric rules such as Lebedev
    rules converge slowly for it.

    The rule is made once and kept in ``_DIRECTIONS`` and ``_WEIGHTS``.  The
    arrays are read-only because every caller shares them.

    Returns
    -------
    directions : ndarray of double, shape (4000, 3)
        Unit vectors in Cartesian coordinates.
    weights : ndarray of double, shape (4000,)
        Equal weights that sum to one.

    """
    num_directions = 4000
    i = np.arange(num_directions) + 0.5
    z = 1 - 2 * i / num_directions
    phi = np.pi * (1 + np.sqrt(5)) * i
    r = np.sqrt(1 - z**2)
    directions = np.stack([r * np.cos(phi), r * np.sin(phi), z], axis=1)
    rotation = np.array(
        [
            [-0.1746724266979947, -0.9099679224490347, -0.3760956307446574],
            [0.4485573383031208, 0.26648920634886375, -0.8531001214124709],
            [0.8765191712711442, -0.317713523497727, 0.3616244728731809],
        ]
    )
    directions = directions @ rotation.T
    weights = np.full(num_directions, 1 / num_directions)
    directions.flags.writeable = False
    weights.flags.writeable = False
    return directions, weights


_DIRECTIONS, _WEIGHTS = _make_direction_rule()


def _compute_direction_mean(
    vm_block: NDArray[np.cdouble],
    directions: NDArray[np.double],
    weights: NDArray[np.double],
) -> NDArray[np.double]:
    """Return the mean over directions of the intra-band products of a set.

    For a set I of degenerate bands with the block V^a of the velocity matrix,
    the group velocity of band s along the unit vector n in the limit to the
    degenerate q-point is the diagonal element

        v^a_s(n) = [U(n)^dagger V^a U(n)]_ss,

    where U(n) diagonalizes sum_a n_a V^a.  This function returns

        M^{ab} = sum_i w_i sum_{s in I} v^a_s(n_i) v^b_s(n_i) / sum_i w_i,

    which does not depend on the eigenvectors chosen for the set.

    Parameters
    ----------
    vm_block : ndarray of cdouble, shape (3, n, n)
        Block of the velocity matrix over the bands of the set.  The first
        index is the Cartesian component of the velocity.
    directions : ndarray of double, shape (num_dir, 3)
        Unit vectors of the quadrature rule.
    weights : ndarray of double, shape (num_dir,)
        Weights of the quadrature rule.

    Returns
    -------
    ndarray of double, shape (3, 3)

    """
    matrices = np.einsum("ia,abc->ibc", directions, vm_block)
    _, eigvecs = np.linalg.eigh(matrices)
    velocities = np.einsum("ibs,abc,ics->ias", eigvecs.conj(), vm_block, eigvecs).real
    mean = np.einsum("i,ias,ibs->ab", weights, velocities, velocities)
    return mean / weights.sum()


_RANK_TOLERANCE = 1e-10


def _get_set_direction_mean(
    vm_block: NDArray[np.cdouble], little_group: NDArray[np.double]
) -> NDArray[np.double]:
    """Return the mean over the directions of the products of one set.

    M^{ab} is the mean over the directions of sum_s v^a_s v^b_s, where v_s are
    the group velocities of the bands of the set in the limit to the q-point.
    It does not depend on the basis of the set.  When the traceless parts
    U^a = V^a - Tr(V^a) / |I| of the block have rank zero or one, M is the
    block trace Re Tr(V^a V^b).  Otherwise M is computed with the quadrature
    rule and averaged as R M R^T over the little group, which removes the part
    of the quadrature error that is not symmetric.  The rank is that of
    Tr(U^a U^b).  Its largest eigenvalue is taken as zero when it is below
    ``_RANK_TOLERANCE`` times the trace of the block trace, and the second
    largest when it is below ``_RANK_TOLERANCE`` times the largest.

    Parameters
    ----------
    vm_block : ndarray of cdouble, shape (3, n, n)
        Block of the velocity matrix over the bands of the set.  The first
        index is the Cartesian component of the velocity.
    little_group : ndarray of double, shape (num_ops, 3, 3)
        Cartesian matrices of the operations that map the q-point to itself.

    Returns
    -------
    ndarray of double, shape (3, 3)

    """
    num_band = vm_block.shape[1]
    block_trace = np.einsum("aij,bji->ab", vm_block, vm_block).real
    traceless = vm_block - (
        np.einsum("aii->a", vm_block)[:, None, None] * np.eye(num_band) / num_band
    )
    traceless_gram = np.einsum("aij,bji->ab", traceless, traceless).real
    eigvals = np.sort(np.linalg.eigvalsh(traceless_gram))[::-1]
    if (
        eigvals[0] <= _RANK_TOLERANCE * np.trace(block_trace)
        or eigvals[1] <= _RANK_TOLERANCE * eigvals[0]
    ):
        return block_trace
    mean = _compute_direction_mean(vm_block, _DIRECTIONS, _WEIGHTS)
    mean = np.einsum("rac,cd,rbd->ab", little_group, mean, little_group)
    return mean / len(little_group)


_LIFTING_DIRECTION = np.array([1.0, 2.0, 3.0]) / np.sqrt(14.0)


def _rotate_to_lifting_basis(
    vm: NDArray[np.cdouble],
    degenerate_ids: NDArray[np.int64],
    direction: NDArray[np.double],
) -> NDArray[np.cdouble]:
    """Return the velocity matrix in the basis that lifts the degeneracy.

    For each set I of degenerate bands, the unitary matrix U_I that
    diagonalizes sum_a n_a V^a_II, with the eigenvalues in ascending order,
    transforms the rows and the columns of the bands of I as
    V^a -> W^dagger V^a W, where W is block diagonal with the blocks U_I.
    When the frequencies of the bands of each set are equal, this is the
    basis that phonopy's ``lift_degeneracy`` chooses with the derivative of
    the dynamical matrix along n, up to the phases of the eigenvectors, which
    do not change the products V^a conj(V^b).  ``_LIFTING_DIRECTION`` is the
    default n of phonopy, (1, 2, 3) / sqrt(14) in Cartesian coordinates.
    When sum_a n_a
    V^a_II has equal eigenvalues, the basis within their eigenspace is not
    determined, as in phonopy, and depends on rounding errors.

    Parameters
    ----------
    vm : ndarray of cdouble, shape (3, num_band, num_band)
        Velocity matrix at a q-point.  The first index is the Cartesian
        component of the velocity.
    degenerate_ids : ndarray of int64, shape (num_band,)
        Smallest band index in the degenerate set of each band.
    direction : ndarray of double, shape (3,)
        Unit vector n in Cartesian coordinates.

    Returns
    -------
    ndarray of cdouble, shape (3, num_band, num_band)

    """
    rotated = vm.copy()
    for set_id in np.unique(degenerate_ids):
        bands = np.flatnonzero(degenerate_ids == set_id)
        if len(bands) < 2:
            continue
        block = np.einsum("a,aij->ij", direction, rotated[:, bands][:, :, bands])
        _, unitary = np.linalg.eigh(block)
        rotated[:, bands, :] = np.einsum(
            "ji,ajk->aik", unitary.conj(), rotated[:, bands, :]
        )
        rotated[:, :, bands] = np.einsum("aij,jk->aik", rotated[:, :, bands], unitary)
    return rotated


_LITTLE_GROUP_TOLERANCE = 1e-5


def _get_group_velocities(
    vm: NDArray[np.cdouble],
    qpoint: NDArray[np.double],
    reciprocal_operations: NDArray[np.int64],
    rotations_cartesian: NDArray[np.double],
) -> NDArray[np.double]:
    """Return the group velocities projected by the little group.

    The group velocities are the real parts of the diagonal elements of the
    velocity matrix, multiplied by the mean of the Cartesian matrices of the
    operations that map q to itself.  As in ``VelocityMatrix`` of phonopy, an
    operation is taken when R q = q for q reduced to [-1/2, 1/2] by
    ``np.rint``, within ``_LITTLE_GROUP_TOLERANCE``, so that the operations
    that map q to q + G with G != 0 on the boundary of the Brillouin zone are
    not taken.

    Parameters
    ----------
    vm : ndarray of cdouble, shape (3, num_band, num_band)
        Velocity matrix at the q-point.  The first index is the Cartesian
        component of the velocity.
    qpoint : ndarray of double, shape (3,)
        q-point in reduced coordinates.
    reciprocal_operations : ndarray of int64, shape (num_ops, 3, 3)
        Operations on q-points in reduced coordinates.
    rotations_cartesian : ndarray of double, shape (num_ops, 3, 3)
        Cartesian matrices of the same operations.

    Returns
    -------
    ndarray of double, shape (num_band, 3)

    """
    q_reduced = qpoint - np.rint(qpoint)
    diff = q_reduced - np.einsum("rij,j->ri", reciprocal_operations, q_reduced)
    little_group = (np.abs(diff) < _LITTLE_GROUP_TOLERANCE).all(axis=1)
    projector = rotations_cartesian[little_group].mean(axis=0)
    diagonal = np.einsum("aii->ia", vm).real
    return np.einsum("ab,sb->sa", projector, diagonal)


class GroupVelocitySolver:
    """Compute group velocities and their products summed over the star.

    This solver implements the ``VelocitySolver`` protocol and corresponds
    to the velocity computation previously embedded in
    ``ConductivityComponents``.

    The returned ``VelocityResult`` contains ``group_velocities``
    (num_gp, num_band0, 3) and ``gv_by_gv`` (num_gp, num_band0, 6) for the
    standard-BTE velocity quantities.  ``gv_by_gv`` stores the products
    v^a v^b summed over the star in Voigt order (xx, yy, zz, yz, xz, xy).

    Parameters
    ----------
    pp : Interaction
        Interaction instance.  ``init_dynamical_matrix()`` must have been
        called beforehand.
    is_kappa_star : bool, optional
        When True, sum the products over the star. Default True.
    gv_delta_q : float or None, optional
        Finite-difference step in 1/Angstrom for group velocity with NAC.
        Default None.
    log_level : int, optional
        Verbosity level. Default 0.
    """

    produces_gv_by_gv: bool = True
    produces_vm_by_vm: bool = False

    def __init__(
        self,
        pp: Interaction,
        is_kappa_star: bool = True,
        gv_delta_q: float | None = None,
        log_level: int = 0,
    ):
        """Init method."""
        if pp.dynamical_matrix is None:
            raise RuntimeError("Interaction.init_dynamical_matrix() must be called.")
        self._pp = pp
        self._is_kappa_star = is_kappa_star
        self._gv_delta_q = gv_delta_q
        self._log_level = log_level
        _, self._rotations_cartesian = get_kappa_star_operations(
            pp.bz_grid, is_kappa_star
        )
        self._velocity_obj = GroupVelocity(
            pp.dynamical_matrix,
            q_length=gv_delta_q,
            symmetry=pp.primitive_symmetry,
            frequency_factor_to_THz=pp.frequency_factor_to_THz,
        )

    @property
    def gv_delta_q(self) -> float | None:
        """Return delta-q used for finite-difference group velocity."""
        return self._gv_delta_q

    def compute(self, grid_points: NDArray[np.int64]) -> VelocityResult:
        """Compute group velocities and v x v products at grid points.

        Group velocities at all grid points are computed by one call of
        ``GroupVelocity.run`` of phonopy.

        Parameters
        ----------
        grid_points : ndarray of int64, shape (num_gp,)
            BZ grid point indices.

        Returns
        -------
        VelocityResult
            ``group_velocities`` (num_gp, num_band0, 3) and ``gv_by_gv``
            (num_gp, num_band0, 6) are set.

        """
        grid_points = np.asarray(grid_points, dtype="int64")
        num_band0 = len(self._pp.band_indices)
        gv = np.zeros((len(grid_points), num_band0, 3), dtype="double", order="C")
        gv_by_gv = np.zeros((len(grid_points), num_band0, 6), dtype="double", order="C")
        if len(grid_points) > 0:
            gv[:] = self._get_gv_at_bz_grid_points(grid_points)
            for i_gp, grid_point in enumerate(grid_points):
                gv_by_gv[i_gp] = self._sum_gv_by_gv_over_star(int(grid_point), gv[i_gp])
        return VelocityResult(group_velocities=gv, gv_by_gv=gv_by_gv)

    # ------------------------------------------------------------------
    # Private helpers
    # ------------------------------------------------------------------

    def _get_gv_at_bz_grid_points(
        self, bz_gps: NDArray[np.int64]
    ) -> NDArray[np.double]:
        self._velocity_obj.run(
            get_qpoints_from_bz_grid_points(bz_gps, self._pp.bz_grid)
        )
        assert self._velocity_obj.group_velocities is not None
        return self._velocity_obj.group_velocities[:, self._pp.band_indices, :]

    def _sum_gv_by_gv_over_star(
        self, grid_point: int, gv: NDArray[np.double]
    ) -> NDArray[np.double]:
        multi = get_little_cogroup_order(
            grid_point, self._pp.bz_grid, self._is_kappa_star
        )

        gv_by_gv_3x3 = np.zeros((len(gv), 3, 3), dtype="double")
        for r in self._rotations_cartesian:
            gvs_rot = np.dot(gv, r.T)
            gv_by_gv_3x3 += [np.outer(r_gv, r_gv) for r_gv in gvs_rot]
        gv_by_gv_3x3 /= multi

        # Convert (num_band0, 3, 3) to (num_band0, 6) Voigt notation
        gv_by_gv = np.zeros((len(gv), 6), dtype="double")
        for j, (a, b) in enumerate(VOIGT_INDEX_PAIRS):
            gv_by_gv[:, j] = gv_by_gv_3x3[:, a, b]
        return gv_by_gv


class VelocityMatrixSolver:
    """Compute velocity matrices and products of their elements over the star.

    This solver implements the ``VelocitySolver`` protocol for the
    Green-Kubo formula.  It wraps phonopy's ``VelocityMatrix`` and sums the
    products of velocity matrix elements over the star of each grid point.

    The returned ``VelocityResult`` contains:
    - ``group_velocities`` (num_gp, num_band, 3): group velocities given by
      ``VelocityMatrix``, the real parts of the diagonal elements of the
      velocity matrix projected by the little group.
    - ``vm_by_vm`` (num_gp, num_band, num_band, 6): complex products
      V^a_{ss'} conj(V^b_{ss'}) summed over the star, in Voigt order (xx,
      yy, zz, yz, xz, xy), see ``_sum_vm_by_vm_over_star``.
    - ``vm_by_vm_intra`` (num_gp, num_band, 6): real intra-band products
      summed over the star, only when ``degenerate_intraband`` is
      ``"direction-mean"`` or ``"intra-set"``.

    Notes
    -----
    The velocity matrix is computed only at the grid point.  The sum over
    the star rotates it by the operations of the point group instead of
    computing it at the rotated q-points.

    Parameters
    ----------
    pp : Interaction
        Interaction instance. ``init_dynamical_matrix()`` must have been called.
    is_kappa_star : bool, optional
        When True, sum the products over the star. Default True.
    gv_delta_q : float or None, optional
        Finite-difference step for velocity matrix. Default None.
    degenerate_intraband : {"n0", "direction-mean", "intra-set"}, optional
        Intra-band products at sets of degenerate bands.  With ``"n0"``, only
        ``vm_by_vm`` is computed, whose diagonal elements are the products in
        the basis of ``_rotate_to_lifting_basis``.  With
        ``"direction-mean"``, ``vm_by_vm_intra`` is also computed, see
        ``_sum_vm_by_vm_intra_over_star``.  With ``"intra-set"``, the kappa solver
        sums the elements of ``vm_by_vm`` over the blocks of the sets, and
        ``vm_by_vm_intra`` is computed only to be written to the output
        file, see ``_get_vm_by_vm_intra_set_over_star``.  Default "n0".
    log_level : int, optional
        Verbosity level. Default 0.

    """

    produces_gv_by_gv: bool = False
    produces_vm_by_vm: bool = True

    def __init__(
        self,
        pp: Interaction,
        is_kappa_star: bool = True,
        gv_delta_q: float | None = None,
        degenerate_intraband: DegenerateIntraband = "n0",
        log_level: int = 0,
    ):
        """Init method."""
        if pp.dynamical_matrix is None:
            raise RuntimeError("Interaction.init_dynamical_matrix() must be called.")
        if degenerate_intraband not in get_args(DegenerateIntraband):
            raise ValueError(
                f"degenerate_intraband='{degenerate_intraband}' is not one of "
                f"{get_args(DegenerateIntraband)}."
            )
        self._pp = pp
        self._is_kappa_star = is_kappa_star
        self._degenerate_intraband = degenerate_intraband
        self._log_level = log_level
        self._reciprocal_operations, self._rotations_cartesian = (
            get_kappa_star_operations(pp.bz_grid, is_kappa_star)
        )
        self._velocity_obj = VelocityMatrix(
            pp.dynamical_matrix,
            q_length=gv_delta_q,
            rotations_cartesian=self._rotations_cartesian,
            reciprocal_operations=self._reciprocal_operations,
            frequency_factor_to_THz=pp.frequency_factor_to_THz,
        )

    def compute(self, grid_points: NDArray[np.int64]) -> VelocityResult:
        """Compute velocity matrix quantities at grid points.

        Velocity matrices at all grid points are computed by one call of
        ``VelocityMatrix.run`` of phonopy.  The group velocities are obtained
        from them in the basis of ``_LIFTING_DIRECTION`` by
        ``_get_group_velocities``.  With ``"n0"``, the products are also
        formed in this basis.  The other choices of ``degenerate_intraband``
        do not depend on the basis.  The phonons are solved at the grid points
        where they are not yet, because the sets of degenerate bands are taken
        from their degenerate_ids.

        Parameters
        ----------
        grid_points : ndarray of int64, shape (num_gp,)
            BZ grid point indices.

        Returns
        -------
        VelocityResult
            ``group_velocities`` (num_gp, num_band, 3) real and ``vm_by_vm``
            (num_gp, num_band, num_band, 6) complex are set.
            ``vm_by_vm_intra`` (num_gp, num_band, 6) real is set when
            ``degenerate_intraband`` is ``"direction-mean"`` or
            ``"intra-set"``.

        """
        grid_points = np.asarray(grid_points, dtype="int64")
        num_band = len(self._pp.primitive) * 3
        gv = np.zeros((len(grid_points), num_band, 3), dtype="double", order="C")
        vm_by_vm = np.zeros(
            (len(grid_points), num_band, num_band, 6), dtype="cdouble", order="C"
        )
        vm_by_vm_intra = np.zeros(
            (len(grid_points), num_band, 6), dtype="double", order="C"
        )
        if len(grid_points) > 0:
            phonons = self._pp.phonons
            assert phonons is not None
            unsolved = grid_points[phonons.phonon_done[grid_points] == 0]
            if len(unsolved) > 0:
                self._pp.run_phonon_solver(grid_points=unsolved)
            qpoints = get_qpoints_from_bz_grid_points(grid_points, self._pp.bz_grid)
            self._velocity_obj.run(qpoints)
            assert self._velocity_obj.velocity_matrices is not None
            for i_gp, grid_point in enumerate(grid_points):
                gp = int(grid_point)
                vm = self._velocity_obj.velocity_matrices[i_gp]
                vm_n0 = _rotate_to_lifting_basis(
                    vm, phonons.degenerate_ids[gp], _LIFTING_DIRECTION
                )
                gv[i_gp] = _get_group_velocities(
                    vm_n0,
                    qpoints[i_gp],
                    self._reciprocal_operations,
                    self._rotations_cartesian,
                )
                if self._degenerate_intraband == "n0":
                    vm = vm_n0
                vm_by_vm[i_gp] = self._sum_vm_by_vm_over_star(gp, vm)
                if self._degenerate_intraband == "direction-mean":
                    vm_by_vm_intra[i_gp] = self._sum_vm_by_vm_intra_over_star(gp, vm)
                elif self._degenerate_intraband == "intra-set":
                    vm_by_vm_intra[i_gp] = self._get_vm_by_vm_intra_set_over_star(
                        gp, vm_by_vm[i_gp]
                    )
        if self._degenerate_intraband == "n0":
            return VelocityResult(group_velocities=gv, vm_by_vm=vm_by_vm)
        return VelocityResult(
            group_velocities=gv, vm_by_vm=vm_by_vm, vm_by_vm_intra=vm_by_vm_intra
        )

    # ------------------------------------------------------------------
    # Private helpers
    # ------------------------------------------------------------------

    def _sum_vm_by_vm_intra_over_star(
        self,
        grid_point: int,
        vm: NDArray[np.cdouble],
    ) -> NDArray[np.double]:
        """Return intra-band products with the direction mean over the star.

        A band s that is not degenerate is given V^a_{ss} V^b_{ss}, the
        diagonal of ``vm_by_vm``.  Each band of a set I of degenerate bands,
        given by the degenerate_ids of the phonons, is given M^{ab} / |I|,
        where M is the mean over the directions of ``_get_set_direction_mean``.
        The products are then summed over the star as in
        ``_sum_vm_by_vm_over_star``.

        Returns
        -------
        vm_by_vm_intra : ndarray of double, shape (num_band, 6)
            In Voigt order (xx, yy, zz, yz, xz, xy).

        """
        bz_grid = self._pp.bz_grid
        num_band = vm.shape[1]
        diagonal = vm[:, np.arange(num_band), np.arange(num_band)].real.T
        products = diagonal[:, :, None] * diagonal[:, None, :]

        phonons = self._pp.phonons
        assert phonons is not None
        ids = phonons.degenerate_ids[grid_point]
        gps_rotated = get_grid_points_by_rotations(
            grid_point, bz_grid, with_surface=False
        )
        little_group = bz_grid.rotations_cartesian[gps_rotated == grid_point]
        for set_id in np.unique(ids):
            bands = np.flatnonzero(ids == set_id)
            if len(bands) < 2:
                continue
            mean = _get_set_direction_mean(vm[:, bands][:, :, bands], little_group)
            products[bands] = mean / len(bands)

        vm_by_vm_intra = np.zeros((num_band, 6), dtype="double")
        for r in self._rotations_cartesian:
            rotated = np.einsum("ac,scd,bd->sab", r, products, r)
            for i_pair, (a, b) in enumerate(VOIGT_INDEX_PAIRS):
                vm_by_vm_intra[:, i_pair] += rotated[:, a, b]
        vm_by_vm_intra /= get_little_cogroup_order(
            grid_point, self._pp.bz_grid, self._is_kappa_star
        )
        return vm_by_vm_intra

    def _get_vm_by_vm_intra_set_over_star(
        self,
        grid_point: int,
        vm_by_vm: NDArray[np.cdouble],
    ) -> NDArray[np.double]:
        """Return the sums of vm_by_vm over the blocks of the sets per band.

        For a set I of degenerate bands, each band of I is given

            sum_{s, s' in I} Re vm_by_vm[s, s'] / |I|,

        and a band that is not degenerate is given its diagonal element.  The
        sum of these products times C_s / (2 gamma_s) over the bands is the
        intra-band part with ``"intra-set"`` when the frequencies and the
        linewidths of the bands of each set are equal.  The sets are those of
        the degenerate_ids of the phonons.  vm_by_vm is already summed over the
        star, so the result is also.

        Parameters
        ----------
        grid_point : int
            BZ grid point index.
        vm_by_vm : ndarray of cdouble, shape (num_band, num_band, 6)
            Products summed over the star at the grid point, see
            ``_sum_vm_by_vm_over_star``.

        Returns
        -------
        ndarray of double, shape (num_band, 6)

        """
        phonons = self._pp.phonons
        assert phonons is not None
        ids = phonons.degenerate_ids[grid_point]
        bands = np.arange(len(ids))
        set_mean = vm_by_vm[bands, bands].real.copy()
        for set_id in np.unique(ids):
            set_bands = np.flatnonzero(ids == set_id)
            if len(set_bands) < 2:
                continue
            block = vm_by_vm[np.ix_(set_bands, set_bands)].real
            set_mean[set_bands] = block.sum(axis=(0, 1)) / len(set_bands)
        return set_mean

    def _sum_vm_by_vm_over_star(
        self,
        grid_point: int,
        vm: NDArray[np.cdouble],
    ) -> NDArray[np.cdouble]:
        """Return products of velocity matrix elements summed over the star.

        The products differ between the q-points Rq of the star of the
        irreducible grid point q.  The thermal conductivity needs only their
        sum over the star, and the sum is taken here from the velocity matrix
        V(q) at q,

            vm_by_vm[s, s', ab]
                = sum_R (R V(q))^a_{ss'} conj((R V(q))^b_{ss'}) / m,

        where R runs over the operations of the BZ grid and m is the order of
        the little co-group of q, so that each q-point of the star is counted
        once.  With ``is_kappa_star=False``, R is the identity only and m = 1.

        R V(q) differs from the velocity matrix computed at Rq by a unitary
        matrix within each set of degenerate bands, which leaves the sums of
        the products over the blocks of two sets unchanged.

        Parameters
        ----------
        grid_point : int
            BZ grid point index.
        vm : ndarray of cdouble, shape (3, num_band, num_band)
            Velocity matrix at the grid point.  The first index is the
            Cartesian component of the velocity.

        Returns
        -------
        ndarray of cdouble, shape (num_band, num_band, 6)
            In Voigt order (xx, yy, zz, yz, xz, xy).

        """
        multi = get_little_cogroup_order(
            grid_point, self._pp.bz_grid, self._is_kappa_star
        )

        vm_by_vm = np.zeros(vm.shape[1:] + (6,), order="C", dtype="complex128")
        for r in self._rotations_cartesian:
            _vm = np.einsum("ab, bcd -> acd", r, vm)
            for i_pair, (a, b) in enumerate(VOIGT_INDEX_PAIRS):
                vm_by_vm[:, :, i_pair] += _vm[a] * _vm[b].conj()
        vm_by_vm /= multi

        return vm_by_vm
