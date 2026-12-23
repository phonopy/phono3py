# SPDX-License-Identifier: BSD-3-Clause
"""Utilities to handle q-point triplets."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, Literal

import numpy as np
from numpy.typing import NDArray
from phonopy.phonon.grid import (
    BZGrid,
    get_neighboring_grid_points,
    get_reduced_bases_and_tmat_inv,
)
from phonopy.phonon.tetrahedron_method import (
    TetrahedronMethod,
    get_tetrahedra_relative_gr_grid_address,
)

from phono3py._lang import resolve_lang
from phono3py.phonon.degeneracy import (
    average_over_degenerate_sets,
    minimum_over_degenerate_sets,
)
from phono3py.phonon.func import gaussian

if TYPE_CHECKING:
    from phono3py.phonon3.interaction import Interaction
    from phono3py.phonon3.joint_dos import JointDos


@dataclass(frozen=True)
class TripletsAtQ:
    """Triplets (q0, q1, q2) of one grid point q0.

    The q-points are given by grid point indices, either in BZ-grid or in
    GR-grid. See the details of the two grid systems at ``BZGrid`` of phonopy.

    Attributes
    ----------
    triplets : ndarray
        Symmetrically independent triplets in BZ-grid. The number is that of
        the unique elements of triplets_map.
        shape=(num_triplets, 3), dtype='int64', order='C'
    weights : ndarray
        Numbers of equivalent triplets. The sum is prod(D_diag).
        shape=(num_triplets,), dtype='int64', order='C'
    triplets_map : ndarray
        Map from all triplets to the independent triplets. Each triplet is
        represented by q1 in GR-grid. Triplets are equivalent by the stabilizer
        of q0 and by the exchange of q1 and q2.
        shape=(prod(D_diag),), dtype='int64', order='C'
    q_map : ndarray
        Map from all q-points to the irreducible q-points in GR-grid by the
        stabilizer of q0. It differs from ir_grid_map of phonopy's
        get_ir_grid_points, for which all symmetry operations are used.
        shape=(prod(D_diag),), dtype='int64', order='C'

    """

    triplets: NDArray[np.int64]
    weights: NDArray[np.int64]
    triplets_map: NDArray[np.int64]
    q_map: NDArray[np.int64]


@dataclass(frozen=True)
class IntegrationWeights:
    """Integration weights of the triplets of one grid point.

    Attributes
    ----------
    g : ndarray
        Weights at the frequency points for bands of q1 and q2. g[0], g[1],
        and g[2] correspond to different delta functions, which are given in
        ``get_triplets_integration_weights``. g[0] and g[1] are used for the
        imaginary part of self-energy. g[2] exists only when it is needed, for
        the collision matrix and for the joint density of states without
        temperature.
        shape=(2 or 3, num_triplets, num_freq_points, num_band, num_band),
        dtype='double', order='C'
    g_zero : ndarray
        1 for elements of which all the weights are zero, and 0 otherwise.
        shape=(num_triplets, num_freq_points, num_band, num_band),
        dtype='byte', order='C'

    """

    g: NDArray[np.double]
    g_zero: NDArray[np.byte]


def get_triplets_at_q(
    grid_point: int,
    bz_grid: BZGrid,
    reciprocal_rotations: Sequence[Sequence[Sequence[int]]]
    | NDArray[np.int64]
    | None = None,
    is_time_reversal: bool = True,
    swappable: bool = True,
    lang: Literal["C", "Rust"] = "Rust",
) -> tuple[NDArray[np.int64], NDArray[np.int64], NDArray[np.int64], NDArray[np.int64]]:
    """Generate q-point triplets.

    Parameters
    ----------
    grid_point : int
        A grid point in the grid type chosen by `store_dense_gp_map`.
    bz_grid : BZGrid
        Data structure to represent BZ grid.
    reciprocal_rotations : array_like or None, optional
        Rotation matrices {R} with respect to reciprocal basis vectors.
        Defined by q'=Rq.
        dtype='int64', shape=(rotations, 3, 3)
    is_time_reversal : bool, optional
        Inversion symemtry is added if it doesn't exist. Default is True.
    swappable : bool, optional
        q1 and q2 among (q0, q1, q2) can be swapped. Default is True.

    Returns
    -------
    triplets_at_q : ndarray
        Symmetry reduced number of triplets are stored as grid point
        integer numbers in BZGrid system.
        shape=(n_triplets, 3), dtype='int64'
    weights : ndarray
        Weights of triplets in Brillouin zone
        shape=(n_triplets,), dtype='int64'
    map_triplets : ndarray or None
        Mapping table of all triplets to symmetrically independent
        tripelts in generalized regular grid system. More precisely,
        this gives a list of index mapping from all q-points to
        independent q' of q+q'+q''=G. Considering q' is enough because
        q is fixed and q''=G-q-q' where G is automatically determined
        to choose smallest |G|.
        shape=(prod(mesh),), dtype='int64'
    map_q : ndarray
        Irreducible q-points stabilized by q-point of specified grid_point
        in generalized regular grid system.
        shape=(prod(mesh),), dtype='int64'

    """
    lang = resolve_lang(lang)
    rotations: Sequence[Sequence[Sequence[int]]] | NDArray[np.int64]
    if reciprocal_rotations is None:
        rotations = bz_grid.rotations
    else:
        rotations = reciprocal_rotations

    map_triplets, map_q = _get_triplets_reciprocal_mesh_at_q(
        bz_grid.bzg2grg[grid_point],
        bz_grid.D_diag,
        rotations,
        is_time_reversal=is_time_reversal,
        swappable=swappable,
        lang=lang,
    )
    triplets_at_q, weights = _get_BZ_triplets_at_q(
        grid_point, bz_grid, map_triplets, lang=lang
    )

    assert np.prod(bz_grid.D_diag) == weights.sum(), (
        "Num grid points %d, sum of weight %d"
        % (np.prod(bz_grid.D_diag), weights.sum())
    )

    return triplets_at_q, weights, map_triplets, map_q


def get_all_triplets(
    grid_point: int, bz_grid: BZGrid, lang: Literal["C", "Rust"] = "Rust"
) -> NDArray[np.int64]:
    """Return all triplets of a grid point.

    Almost equivalent to ``get_nosym_triplets_at_q``.
    Symmetry reduced set of triplets is obtained by ``get_triplets_at_q``.

    """
    triplets_at_q, _ = _get_BZ_triplets_at_q(
        grid_point,
        bz_grid,
        np.arange(np.prod(bz_grid.D_diag), dtype="int64"),
        lang=lang,
    )

    return triplets_at_q


def get_nosym_triplets_at_q(
    grid_point: int, bz_grid: BZGrid, lang: Literal["C", "Rust"] = "Rust"
) -> tuple[NDArray[np.int64], NDArray[np.int64], NDArray[np.int64], NDArray[np.int64]]:
    """Return triplets information without imposing mesh symmetry.

    See the docstring of get_triplets_at_q.

    """
    map_triplets = np.arange(np.prod(bz_grid.D_diag), dtype="int64")
    map_q = np.arange(np.prod(bz_grid.D_diag), dtype="int64")
    triplets_at_q, weights = _get_BZ_triplets_at_q(
        grid_point, bz_grid, map_triplets, lang=lang
    )

    return triplets_at_q, weights, map_triplets, map_q


def get_triplets_integration_weights(
    interaction: Interaction | JointDos,
    frequency_points: NDArray[np.double],
    sigma: float | None,
    sigma_cutoff: float | None = None,
    is_collision_matrix: bool = False,
    average_degenerate_weights: bool = False,
    lang: Literal["C", "Python", "Rust"] = "Rust",
) -> tuple[NDArray[np.double], NDArray[np.byte]]:
    """Calculate triplets integration weights.

    A triplet is a set of three q-points (q, q', q''). For band j at q' and
    band k at q'', the weights are the following delta functions evaluated
    at each frequency point omega:

        g[0] = delta(omega - omega'_j - omega''_k)
        g[1] = delta(omega + omega'_j - omega''_k)
               - delta(omega - omega'_j + omega''_k)
        g[2] = delta(omega - omega'_j - omega''_k)
               + delta(omega + omega'_j - omega''_k)
               + delta(omega - omega'_j + omega''_k)

    g[2] is computed only for the collision matrix. With sigma=None the delta
    functions are integrated by the linear tetrahedron method. With a value
    of sigma the delta functions are replaced by Gaussians of that width.

    Parameters
    ----------
    interaction : Interaction or JointDos
        The triplets are taken from interaction.triplets_at_q. The
        phonon frequencies are taken from interaction.phonons. The
        phonons at the grid points of the triplets have to be solved before
        this function is called.
    frequency_points : ndarray
        The frequencies omega at which the weights are computed.
        shape=(freq_points,), dtype='double'
    sigma : float or None
        The width of the Gaussian. None selects the tetrahedron method.
    sigma_cutoff : float or None, optional, default=None
        This parameter is used only with sigma. An element is marked in
        g_zero when all the arguments of its delta functions are farther from
        zero than sigma_cutoff * sigma. The weights of a marked element are
        set to zero. With None no element is marked.
    is_collision_matrix : bool, optional, default=False
        When True, g[2] is computed in addition to g[0] and g[1].
    average_degenerate_weights : bool, optional, default=False
        This parameter is used only with the tetrahedron method. When True,
        the weights of each triplet are averaged over each set of degenerate
        bands at q' and over each set of degenerate bands at q''. The
        tetrahedron weights of a band are computed from the frequencies of
        that band at the neighbouring grid points, where the degeneracy is
        lifted. The weights are therefore different among degenerate bands.
        Without the average, the imaginary part of the self-energy depends on
        the choice of eigenvectors in the degenerate subspaces at q' and q''.
    lang : {"C", "Python", "Rust"}, optional, default="Rust"
        The implementation used to compute the weights. When "C" is given and
        the C extension is not installed, "Rust" is used.

    Returns
    -------
    g : ndarray
        Triplets integration weights.
        shape=(2 or 3, triplets, freq_points, bands, bands), dtype='double'.
    g_zero : ndarray
        An element is 1 when all the weights of that element are zero, and 0
        otherwise. The interaction strengths of the elements with 1 are not
        computed. With lang="Python" all elements are 0.
        shape=(triplets, freq_points, bands, bands), dtype='byte'

    """
    if lang in ("C", "Rust"):
        lang = resolve_lang(lang)

    assert interaction.triplets_at_q is not None
    triplets = interaction.triplets_at_q.triplets
    assert interaction.phonons is not None
    frequencies = interaction.phonons.frequencies
    assert frequencies is not None
    num_band = frequencies.shape[1]

    if is_collision_matrix:
        g = np.empty(  # type: ignore[call-overload]
            (3, len(triplets), len(frequency_points), num_band, num_band),
            dtype="double",
            order="C",
        )
    else:
        g = np.empty(  # type: ignore[call-overload]
            (2, len(triplets), len(frequency_points), num_band, num_band),
            dtype="double",
            order="C",
        )
    g[:] = 0
    g_zero = np.zeros(g.shape[1:], dtype="byte", order="C")

    if sigma:
        if lang in ("C", "Rust"):
            cutoff: float
            if sigma_cutoff is None:
                cutoff = -1.0
            else:
                cutoff = float(sigma_cutoff)
            # cutoff < 0 disables g_zero feature.
            if lang == "Rust":
                import phonors

                phonors.triplets_integration_weights_with_sigma(
                    g, g_zero, frequency_points, triplets, frequencies, sigma, cutoff
                )
            else:
                import phono3py._phono3py as phono3c

                phono3c.triplets_integration_weights_with_sigma(
                    g, g_zero, frequency_points, triplets, frequencies, sigma, cutoff
                )
        else:
            for i, tp in enumerate(triplets):
                f1s = frequencies[tp[1]]
                f2s = frequencies[tp[2]]
                for j, k in list(np.ndindex((num_band, num_band))):
                    f1 = f1s[j]
                    f2 = f2s[k]
                    g0 = gaussian(frequency_points - f1 - f2, sigma)
                    g[0, i, :, j, k] = g0
                    g1 = gaussian(frequency_points + f1 - f2, sigma)
                    g2 = gaussian(frequency_points - f1 + f2, sigma)
                    g[1, i, :, j, k] = g1 - g2
                    if len(g) == 3:
                        g[2, i, :, j, k] = g0 + g1 + g2
    else:
        if lang in ("C", "Rust"):
            if lang == "Rust":
                _set_triplets_integration_weights_rust(
                    g,
                    g_zero,
                    interaction,
                    frequency_points,
                )
            else:
                _set_triplets_integration_weights_c(
                    g,
                    g_zero,
                    interaction,
                    frequency_points,
                )
        else:
            _set_triplets_integration_weights_py(g, interaction, frequency_points)
        if average_degenerate_weights:
            phonons = interaction.phonons
            if phonons is None:
                raise RuntimeError(
                    "average_degenerate_weights needs phonons of Interaction."
                )
            _average_weights_over_degenerate_sets(
                g, g_zero, triplets, phonons.degenerate_ids
            )

    return g, g_zero


def _average_weights_over_degenerate_sets(
    g: NDArray[np.double],
    g_zero: NDArray[np.byte],
    triplets: NDArray[np.int64],
    degenerate_ids: NDArray[np.int64],
) -> None:
    """Average integration weights over the degenerate blocks in place.

    A degenerate block is a degenerate set of bands at q' times a degenerate
    set at q'', one of them possibly a single band. All weights of a block
    are replaced by their mean.

    An element with zero weights can be in the same degenerate block as an
    element with nonzero weights. After the average, both elements have the
    nonzero mean. g_zero is therefore reduced over each block by AND: an
    element stays marked only when every element of its block was marked,
    that is, when the whole block has zero weights. The interaction
    strengths of the other elements are computed. Marks are only removed
    and never added.

    Parameters
    ----------
    g : ndarray
        Triplets integration weights.
        shape=(2 or 3, triplets, freq_points, bands, bands), dtype='double'.
    g_zero : ndarray
        Location of strictly zero elements.
        shape=(triplets, freq_points, bands, bands), dtype='byte'
    triplets : ndarray
        Grid points of triplets. shape=(triplets, 3), dtype='int64'
    degenerate_ids : ndarray
        Smallest band index in the degenerate set of each band, see
        Phonons.degenerate_ids. shape=(grid_points, bands), dtype='int64'

    """
    for i, (_, gp1, gp2) in enumerate(triplets):
        ids1 = degenerate_ids[gp1]
        ids2 = degenerate_ids[gp2]
        # Shape of g[:, i]: (2 or 3, freq_points, bands, bands).
        g[:, i] = average_over_degenerate_sets(
            average_over_degenerate_sets(g[:, i], ids1, 2), ids2, 3
        )
        g_zero[i] = minimum_over_degenerate_sets(
            minimum_over_degenerate_sets(g_zero[i], ids1, 1), ids2, 2
        )


def _get_triplets_reciprocal_mesh_at_q(
    fixed_grid_number: int,
    D_diag: NDArray[np.int64],
    rec_rotations: NDArray[np.int64] | Sequence[Sequence[Sequence[int]]],
    is_time_reversal: bool = True,
    swappable: bool = True,
    lang: Literal["C", "Rust"] = "Rust",
) -> tuple[NDArray[np.int64], NDArray[np.int64]]:
    """Search symmetry reduced triplets fixing one q-point.

    Triplets of (q0, q1, q2) are searched. This method doesn't consider
    translationally equivalent points on BZ surface.

    Parameters
    ----------
    fixed_grid_number : int
        Grid point of q0
    D_diag : array_like
        Diagonal part of the diagonal matrix by SNF. shape=(3,), dtype='int64'
    rec_rotations : array_like
        Rotation matrices in reciprocal space, where the rotation matrix R is
        defined like q'=Rq. Time reversal symmetry is taken care of by
        is_time_reversal. shape=(n_rot, 3, 3), dtype='int64'
    is_time_reversal : bool
        Inversion symemtry is added if it doesn't exist.
    swappable : bool
        q1 and q2 can be swapped. By this number of triplets decreases.

    Returns
    -------
    map_triplets : ndarray or None
        Mapping table of all triplets to symmetrically independent tripelts.
        More precisely, this gives a list of index mapping from all q-points to
        independent q' of q+q'+q''=G. Considering q' is enough because q is
        fixed and q''=G-q-q' where G is automatically determined to choose
        smallest |G| without considering BZ surface (see docstring of
        _get_BZ_triplets_at_q.) shape=(prod(mesh),), dtype='int64'
    map_q : ndarray
        Irreducible q-points stabilized by q-point of specified grid_point.
        shape=(prod(mesh),), dtype='int64'

    """
    lang = resolve_lang(lang)
    if lang == "Rust":
        import phonors

        map_triplets, map_q, num_triplets = phonors.ir_triplets_at_q(
            fixed_grid_number,
            np.array(D_diag, dtype="int64"),
            np.array(rec_rotations, dtype="int64", order="C"),
            is_time_reversal,
            swappable,
        )
    else:
        import phono3py._phono3py as phono3c

        map_triplets = np.zeros(np.prod(D_diag), dtype="int64")
        map_q = np.zeros(np.prod(D_diag), dtype="int64")
        num_triplets = phono3c.triplets_reciprocal_mesh_at_q(
            map_triplets,
            map_q,
            fixed_grid_number,
            np.array(D_diag, dtype="int64"),
            is_time_reversal * 1,
            np.array(rec_rotations, dtype="int64", order="C"),
            swappable * 1,
        )
    assert num_triplets == len(np.unique(map_triplets))

    return map_triplets, map_q


def _get_BZ_triplets_at_q(
    bz_grid_index: int,
    bz_grid: BZGrid,
    map_triplets: NDArray[np.int64],
    lang: Literal["C", "Rust"] = "Rust",
) -> tuple[NDArray[np.int64], NDArray[np.int64]]:
    """Grid point triplets are searched considering BZ surface.

    Looking for q+q'+q''=G with smallest |G|. In this condition,
    a pair in (q, q', q'') can be translationally equivalent points.
    This is treated on BZ-grid.

    Note
    ----
    Symmetry information of triplets is encoded in ``map_triplets``.

    Parameters
    ----------
    bz_grid_index : int
        Grid point of q0 as defined in BZ-grid.
    bz_grid : BZGrid
        Data structure to represent BZ grid.
    map_triplets : ndarray or None
        Mapping table of all triplets to symmetrically
        independent tripelts. More precisely, this gives a list of
        index mapping from all q-points to independent q' of
        q+q'+q''=G. Considering q' is enough because q is fixed and
        q''=G-q-q' where G is automatically determined to choose
        smallest |G| without considering BZ surface (see docstring of
        _get_BZ_triplets_at_q.)
        shape=(prod(mesh),), dtype='int64'

    Returns
    -------
    triplets : ndarray
        Symmetry reduced number of triplets are stored as grid point
        integer numbers.
        shape=(n_triplets, 3), dtype='int64'
    ir_weights : ndarray
        Weights of triplets at a fixed q0.
        shape=(n_triplets,), dtype='int64'

    """
    lang = resolve_lang(lang)
    weights = np.zeros(len(map_triplets), dtype="int64")
    for g in map_triplets:
        weights[g] += 1
    ir_weights = np.extract(weights > 0, weights)
    reduced_basis, tmat_inv_int = get_reduced_bases_and_tmat_inv(
        bz_grid.reciprocal_lattice
    )
    if lang == "Rust":
        import phonors

        triplets = phonors.bz_triplets_at_q(
            bz_grid_index,
            bz_grid.addresses,
            bz_grid.gp_map,
            map_triplets,
            bz_grid.D_diag,
            np.array(tmat_inv_int @ bz_grid.Q, dtype="int64", order="C"),
            reduced_basis,
            bz_grid.store_dense_gp_map * 1 + 1,
        )
        assert len(triplets) == len(ir_weights)
    else:
        import phono3py._phono3py as phono3c

        triplets = -np.ones((len(ir_weights), 3), dtype="int64", order="C")
        num_ir_ret = phono3c.BZ_triplets_at_q(
            triplets,
            bz_grid_index,
            bz_grid.addresses,
            bz_grid.gp_map,
            map_triplets,
            bz_grid.D_diag,
            np.array(tmat_inv_int @ bz_grid.Q, dtype="int64", order="C"),
            reduced_basis,
            bz_grid.store_dense_gp_map * 1 + 1,
        )
        assert num_ir_ret == len(ir_weights)

    return triplets, np.array(ir_weights, dtype="int64")


def _set_triplets_integration_weights_c(
    g: NDArray[np.double],
    g_zero: NDArray[np.byte],
    pp: Interaction | JointDos,
    frequency_points: NDArray[np.double],
) -> None:
    import phono3py._phono3py as phono3c

    if pp.symmetrize_tetrahedra:
        raise RuntimeError("symmetrize_tetrahedra is not supported with lang='C'.")
    assert pp.triplets_at_q is not None
    triplets_at_q = pp.triplets_at_q.triplets
    assert pp.phonons is not None
    frequencies = pp.phonons.frequencies
    phono3c.triplets_integration_weights(
        g,
        g_zero,
        frequency_points,  # f0
        get_tetrahedra_relative_gr_grid_address(pp.bz_grid),
        pp.bz_grid.D_diag,
        triplets_at_q,
        frequencies,  # f1
        frequencies,  # f2
        pp.bz_grid.addresses,
        pp.bz_grid.gp_map,
        pp.bz_grid.store_dense_gp_map * 1 + 1,
        g.shape[0],
    )


def _set_triplets_integration_weights_rust(
    g: NDArray[np.double],
    g_zero: NDArray[np.byte],
    pp: Interaction | JointDos,
    frequency_points: NDArray[np.double],
) -> None:
    import phonors

    assert pp.triplets_at_q is not None
    triplets_at_q = pp.triplets_at_q.triplets
    assert pp.phonons is not None
    frequencies = pp.phonons.frequencies
    phonors.triplets_integration_weights(
        g,
        g_zero,
        frequency_points,  # f0
        get_tetrahedra_relative_gr_grid_address(pp.bz_grid, pp.symmetrize_tetrahedra),
        pp.bz_grid.D_diag,
        triplets_at_q,
        frequencies,  # f1
        frequencies,  # f2
        pp.bz_grid.addresses,
        pp.bz_grid.gp_map,
        pp.bz_grid.store_dense_gp_map * 1 + 1,
        g.shape[0],
    )


def _set_triplets_integration_weights_py(
    g: NDArray[np.double],
    pp: Interaction | JointDos,
    frequency_points: NDArray[np.double],
) -> None:
    """Python version of _set_triplets_integration_weights_c.

    The tetrahedron method is phonopy's pure-Python TetrahedronMethod.

    """
    relative_grid_address = get_tetrahedra_relative_gr_grid_address(
        pp.bz_grid, pp.symmetrize_tetrahedra
    )
    thm = TetrahedronMethod(None, relative_grid_address=relative_grid_address)
    assert pp.triplets_at_q is not None
    triplets_at_q = pp.triplets_at_q.triplets
    tetrahedra_vertices = _get_tetrahedra_vertices(
        relative_grid_address, triplets_at_q, pp.bz_grid
    )
    pp.run_phonon_solver()
    assert pp.phonons is not None
    frequencies = pp.phonons.frequencies
    assert frequencies is not None
    num_band = frequencies.shape[1]
    for i, vertices in enumerate(tetrahedra_vertices):
        for j, k in list(np.ndindex((num_band, num_band))):
            f1_v = np.maximum(frequencies[vertices[0], j], 0)
            f2_v = np.maximum(frequencies[vertices[1], k], 0)
            thm.set_tetrahedra_omegas(f1_v + f2_v)
            thm.run(frequency_points)
            g0 = thm.get_integration_weight()
            assert g0 is not None
            g[0, i, :, j, k] = g0
            thm.set_tetrahedra_omegas(-f1_v + f2_v)
            thm.run(frequency_points)
            g1 = thm.get_integration_weight()
            assert g1 is not None
            thm.set_tetrahedra_omegas(f1_v - f2_v)
            thm.run(frequency_points)
            g2 = thm.get_integration_weight()
            assert g2 is not None
            g[1, i, :, j, k] = g1 - g2
            if len(g) == 3:
                g[2, i, :, j, k] = g0 + g1 + g2


def _get_tetrahedra_vertices(
    relative_address: NDArray[np.int64],
    triplets_at_q: NDArray[np.int64],
    bz_grid: BZGrid,
) -> NDArray[np.int64]:
    """Return vertices of tetrahedra used for tetrahedron method.

    Equivalent function is implemented in C and this python version exists
    only for the test and assumes q1+q2+q3=G.

    """
    num_triplets = len(triplets_at_q)
    vertices = np.zeros((num_triplets, 2, len(relative_address), 4), dtype="int64")
    for i, tp in enumerate(triplets_at_q):
        for j, adrs_shift in enumerate((relative_address, -relative_address)):
            vertices[i, j] = get_neighboring_grid_points(
                tp[j + 1], adrs_shift, bz_grid, lang="Python"
            )
    return vertices
