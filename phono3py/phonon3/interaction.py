"""Calculate ph-ph interaction and phonons on grid."""

from __future__ import annotations

import copy
import warnings
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any, Literal, NoReturn

import numpy as np
from numpy.typing import NDArray
from phonopy.harmonic.dynamical_matrix import (
    DynamicalMatrix,
    DynamicalMatrixNAC,
    NacParams,
)
from phonopy.phonon.grid import BZGrid
from phonopy.physical_units import get_physical_units
from phonopy.structure.cells import Primitive, Supercell
from phonopy.structure.symmetry import Symmetry

from phono3py._lang import log_dispatch, resolve_lang
from phono3py.phonon.grid_phonons import GridPhonons, Phonons
from phono3py.phonon.solver import run_phonon_solver_with_eigvec_rotation
from phono3py.phonon3.real_to_reciprocal import RealToReciprocal
from phono3py.phonon3.reciprocal_to_normal import ReciprocalToNormal
from phono3py.phonon3.triplets import (
    TripletsAtQ,
    get_nosym_triplets_at_q,
    get_triplets_at_q,
)


@dataclass(frozen=True)
class InteractionStrength:
    """Ph-ph interaction strength of the triplets of one grid point.

    Attributes
    ----------
    values : ndarray
        Squared absolute values of the ph-ph interaction, |Phi|^2, in eV^2.
        shape=(num_triplets, num_specified_band, num_band, num_band),
        dtype='double', order='C'
    g_zero : ndarray or None
        Elements of values that are not needed for the calculation of the
        imaginary part of the self-energy are 1, and the others are 0. With the
        tetrahedron method or with a cutoff of the smearing width, these
        elements are outside the delta functions of the self-energy. When g_zero
        is given, the calculation of |Phi|^2 is skipped for these elements, and
        they are zero in values. This does not mean that |Phi|^2 is physically
        zero. None when all elements were calculated.
        shape=(num_triplets, num_specified_band, num_band, num_band),
        dtype='byte', order='C'

    """

    values: NDArray[np.double]
    g_zero: NDArray[np.byte] | None = None


def run_interaction_rust(
    interaction_strength: NDArray[np.double],
    g_zero: NDArray[np.byte],
    frequencies: NDArray[np.double],
    eigenvectors: NDArray[np.cdouble],
    triplets_at_q: NDArray[np.int64],
    bz_grid_addresses: NDArray[np.int64],
    d_diag: NDArray[np.int64],
    q_mat: NDArray[np.int64],
    fc3: NDArray[np.double],
    fc3_nonzero_indices: NDArray[np.byte],
    svecs: NDArray[np.double],
    multi: NDArray[np.int64],
    masses: NDArray[np.double],
    p2s_map: NDArray[np.int64],
    s2p_map: NDArray[np.int64],
    band_indices: NDArray[np.int64],
    symmetrize_fc3_q: bool,
    make_r0_average: bool,
    all_shortest: NDArray[np.byte],
    cutoff_frequency: float,
) -> None:
    """Compute ph-ph interaction strength via the Rust backend.

    Drop-in replacement for ``phono3c.interaction``.  Writes
    ``interaction_strength`` (shape
    ``(num_triplets, num_band0, num_band, num_band)``) in place.  The
    caller is responsible for multiplying by the unit-conversion
    factor, matching the existing ``Interaction._run_c`` convention.

    """
    import phonors

    # ``phono3c.interaction`` derives ``is_compact_fc3`` from
    # ``fc3.shape[0] == fc3.shape[1]``; do the same here.
    is_compact_fc3 = fc3.shape[0] != fc3.shape[1]

    phonors.interaction(
        interaction_strength,
        np.ascontiguousarray(g_zero, dtype="byte"),
        np.ascontiguousarray(frequencies, dtype="double"),
        np.ascontiguousarray(eigenvectors, dtype="complex128"),
        np.ascontiguousarray(triplets_at_q, dtype="int64"),
        np.ascontiguousarray(bz_grid_addresses, dtype="int64"),
        np.ascontiguousarray(d_diag, dtype="int64"),
        np.ascontiguousarray(q_mat, dtype="int64"),
        np.ascontiguousarray(fc3, dtype="double"),
        np.ascontiguousarray(fc3_nonzero_indices, dtype="byte"),
        np.ascontiguousarray(svecs, dtype="double"),
        np.ascontiguousarray(multi, dtype="int64"),
        np.ascontiguousarray(masses, dtype="double"),
        np.ascontiguousarray(p2s_map, dtype="int64"),
        np.ascontiguousarray(s2p_map, dtype="int64"),
        np.ascontiguousarray(band_indices, dtype="int64"),
        bool(symmetrize_fc3_q),
        bool(make_r0_average),
        np.ascontiguousarray(all_shortest, dtype="byte"),
        float(cutoff_frequency),
        is_compact_fc3,
    )


class Interaction:
    """Calculate ph-ph interaction strength |Phi|^2 on grid.

    The interaction strength is calculated for the triplets (q0, q1, q2) of one
    grid point q0 at a time:

        interaction.set_grid_point(grid_point)
        interaction.run()
        interaction.interaction_strength

    fc3, the phonons on the grid, and the settings are given when the instance
    is created, and they are common to all grid points. The results that depend
    on the grid point are stored in ``TripletsAtQ`` and ``InteractionStrength``.
    These are not modified but replaced as a whole: set_grid_point() makes new
    triplets and discards the interaction strength, and run() makes a new
    interaction strength.

    Attributes
    ----------
    interaction_strength : ndarray or None
        |Phi|^2 at the grid point. None until run() is called.
    zero_value_positions : ndarray or None
        g_zero of ``InteractionStrength``.
    averaged_interaction : ndarray
        Averaged ph-ph interaction P_qj of each band at the grid point.
    triplets_at_q : TripletsAtQ or None
        Triplets of the grid point.
    phonons : Phonons or None
        Phonons on all grid points.
    bz_grid : BZGrid
        Grid on which the phonons and the triplets are defined.
    band_indices : ndarray
        Bands at the grid point for which |Phi|^2 is calculated.

    """

    def __init__(
        self,
        primitive: Primitive,
        bz_grid: BZGrid,
        primitive_symmetry: Symmetry,
        fc3: NDArray[np.double] | None = None,
        fc3_nonzero_indices: NDArray[np.byte] | None = None,
        band_indices: NDArray[np.int64] | Sequence | None = None,
        constant_averaged_interaction: float | None = None,
        frequency_factor_to_THz: float | None = None,  # REMOVE-AT-V5
        frequency_scale_factor: float | None = None,  # REMOVE-AT-V5
        unit_conversion: float | None = None,
        is_mesh_symmetry: bool = True,
        symmetrize_fc3q: bool | None = None,  # REMOVE-AT-V5
        make_r0_average: bool = False,
        cutoff_frequency: float | None = None,
        lapack_zheev_uplo: Literal["L", "U"] | None = None,  # REMOVE-AT-V5
        openmp_per_triplets: bool | None = None,  # REMOVE-AT-V5
        symmetrize_tetrahedra: bool = False,
        exclude_gamma_acoustic: bool = False,  # REMOVE-AT-V5
        average_degenerate_weights: bool = False,
        lang: Literal["C", "Python", "Rust"] = "Rust",
        grid_phonons: GridPhonons | None = None,  # CHANGE-AT-V5: required
    ):
        """Init method.

        Parameters
        ----------
        primitive : Primitive
            Primitive cell.
        bz_grid : BZGrid
            Grid in reciprocal space.
        primitive_symmetry : Symmetry
            Symmetry of the primitive cell. Its tolerance is also used to
            compare distances of atoms.
        fc3 : ndarray, optional
            Third-order force constants. Without them, only
            ``constant_averaged_interaction`` gives the interaction strength.
            shape=(atoms in supercell, atoms in supercell, atoms in supercell,
            3, 3, 3) or (atoms in primitive, atoms in supercell, atoms in
            supercell, 3, 3, 3), dtype='double'
        fc3_nonzero_indices : ndarray, optional
            1 for the atom triplets of fc3 to be used, 0 for those to be
            skipped. If None, all are used.
            shape=fc3.shape[:3], dtype='byte'
        band_indices : array_like, optional
            Bands at the grid point for which the interaction is calculated.
            If None, all bands. shape=(bands,), dtype='int64'
        constant_averaged_interaction : float, optional
            If given, |Phi|^2 is not calculated but set to this value in eV^2
            divided by the number of grid points.
        frequency_factor_to_THz : float, optional
            Used only with ``init_dynamical_matrix``, and will be removed in
            v5.0. Give it to ``GridPhonons`` instead.
        frequency_scale_factor : float, optional
            Used only with ``init_dynamical_matrix``, and will be removed in
            v5.0. Give it to ``GridPhonons`` instead.
        unit_conversion : float, optional
            Factor multiplied to |Phi|^2. If None, the one that gives it in
            eV^2.
        is_mesh_symmetry : bool, optional, default=True
            Use the triplets reduced by the stabilizer of the grid point. When
            False, all triplets are used.
        symmetrize_fc3q : bool, optional
            Deprecated and will be removed in v5.0. Symmetrize |Phi|^2 by
            permutation of the three phonons when True. Not available with
            ``lang='C'``.
        make_r0_average : bool, optional, default=False
            Average the transformation of fc3 to reciprocal space over the
            three atoms of each triplet instead of taking it at the first.
        cutoff_frequency : float, optional
            Phonon modes with frequency below this value in THz are left out.
            If None, 0.
        lapack_zheev_uplo : str, optional
            Deprecated. It has no effect and will be removed in v5.0.
        openmp_per_triplets : bool, optional
            Deprecated and will be removed in v5.0. Used only with
            ``lang='C'``. Distribute the OpenMP work over triplets when True
            and over bands when False. If None, chosen automatically.
        symmetrize_tetrahedra : bool, optional, default=False
            When True, the integration weights of the tetrahedron method are
            averaged over the 24 tetrahedra rotated by all the point-group
            operations. The 24 tetrahedra are cut along one main diagonal, so
            the weights can differ between symmetrically equivalent q-points.
            Averaging removes the difference. Not available with
            ``lang='C'``.
        exclude_gamma_acoustic : bool, optional, default=False
            Used only with ``init_dynamical_matrix``, and will be removed in
            v5.0. Give it to ``GridPhonons`` instead.
        average_degenerate_weights : bool, optional, default=False
            When True, the integration weights of the tetrahedron method are
            averaged over the degenerate bands at q' and at q'' of each
            triplet. Without the average, the imaginary part of the
            self-energy depends on the choice of eigenvectors in the
            degenerate subspaces. See compute_integration_weights.
        lang : str, optional, default='Rust'
            Backend, 'C', 'Python' or 'Rust', used by ``run``.
        grid_phonons : GridPhonons, optional
            Phonons on ``bz_grid``. They are solved when they are first needed.
            fc3 is multiplied by the square of its ``frequency_scale_factor``.
            If None, ``init_dynamical_matrix`` has to be called. It will be
            required in v5.0.

        """
        # REMOVE-AT-V5
        if lapack_zheev_uplo is not None:
            warnings.warn(
                "lapack_zheev_uplo parameter is deprecated and will be removed in "
                "v5.0. It has no effect.",
                DeprecationWarning,
                stacklevel=2,
            )

        # REMOVE-AT-V5
        if symmetrize_fc3q is not None:
            warnings.warn(
                "symmetrize_fc3q parameter is deprecated and will be removed in "
                "v5.0. With make_r0_average=True, the ph-ph interaction strengths "
                "are symmetric without it when fc3 is symmetric under index "
                "exchange.",
                DeprecationWarning,
                stacklevel=2,
            )

        # REMOVE-AT-V5
        if openmp_per_triplets is not None:
            warnings.warn(
                "openmp_per_triplets parameter is deprecated and will be removed in "
                "v5.0. It is used only with lang='C'.",
                DeprecationWarning,
                stacklevel=2,
            )

        if grid_phonons is not None:
            # REMOVE-AT-V5
            if (
                frequency_factor_to_THz is not None
                or frequency_scale_factor is not None
                or exclude_gamma_acoustic
            ):
                raise ValueError(
                    "Give frequency_factor_to_THz, frequency_scale_factor and "
                    "exclude_gamma_acoustic to GridPhonons, not to Interaction."
                )
            if grid_phonons.bz_grid is not bz_grid:
                raise ValueError("grid_phonons has to be made with the same bz_grid.")

        self._primitive = primitive
        self._bz_grid = bz_grid
        self._primitive_symmetry = primitive_symmetry
        num_band = len(self._primitive) * 3
        if band_indices is None:
            self._band_indices = np.arange(num_band, dtype="int64")
        else:
            self._band_indices = np.array(band_indices, dtype="int64")
        self._constant_averaged_interaction = constant_averaged_interaction
        self._grid_phonons = grid_phonons
        if grid_phonons is not None:
            self._frequency_factor_to_THz = grid_phonons.frequency_factor_to_THz
            self._frequency_scale_factor = grid_phonons.frequency_scale_factor
            self._exclude_gamma_acoustic = grid_phonons.exclude_gamma_acoustic
        else:  # REMOVE-AT-V5
            if frequency_factor_to_THz is None:
                self._frequency_factor_to_THz = get_physical_units().DefaultToTHz
            else:
                self._frequency_factor_to_THz = frequency_factor_to_THz
            self._frequency_scale_factor = frequency_scale_factor
            self._exclude_gamma_acoustic = exclude_gamma_acoustic

        if fc3 is not None:
            self._set_fc3(fc3, fc3_nonzero_indices=fc3_nonzero_indices)

        # Unit to eV^2
        if unit_conversion is None:
            num_grid = np.prod(self.mesh_numbers)
            self._unit_conversion = float(
                (get_physical_units().Hbar * get_physical_units().EV) ** 3
                / 36
                / 8
                * get_physical_units().EV ** 2
                / get_physical_units().Angstrom ** 6
                / (2 * np.pi * get_physical_units().THz) ** 3
                / get_physical_units().AMU ** 3
                / num_grid
                / get_physical_units().EV ** 2
            )
        else:
            self._unit_conversion = unit_conversion
        if cutoff_frequency is None:
            self._cutoff_frequency = 0.0
        else:
            self._cutoff_frequency = cutoff_frequency
        self._is_mesh_symmetry = is_mesh_symmetry
        self._symmetrize_fc3q = bool(symmetrize_fc3q)  # REMOVE-AT-V5
        self._make_r0_average = make_r0_average
        self._openmp_per_triplets = openmp_per_triplets
        self._symmetrize_tetrahedra = symmetrize_tetrahedra
        self._average_degenerate_weights = average_degenerate_weights
        if lang in ("C", "Rust"):
            lang = resolve_lang(lang)
        if lang == "C" and symmetrize_fc3q:  # REMOVE-AT-V5
            raise RuntimeError("symmetrize_fc3q is not supported with lang='C'.")
        self._lang: Literal["C", "Python", "Rust"] = lang
        log_dispatch(lang, "Interaction.__init__")

        self._symprec = self._primitive_symmetry.tolerance

        self._triplets_at_q: TripletsAtQ | None = None
        self._pp_strength: InteractionStrength | None = None

        # Set in the instance made by get_interaction_at_gamma().
        self._gamma_q_direction: NDArray[np.double] | None = None

        self._svecs, self._multi = self._primitive.get_smallest_vectors()
        self._masses = self._primitive.masses
        self._p2s = self._primitive.p2s_map
        self._s2p = self._primitive.s2p_map
        n_satom, n_patom, _ = self._multi.shape
        self._all_shortest = np.zeros(
            (n_patom, n_satom, n_satom), dtype="byte", order="C"
        )
        self._get_all_shortest()

    def run(
        self,
        g_zero: NDArray[np.byte] | None = None,
    ) -> None:
        """Run ph-ph interaction calculation.

        The backend is determined by ``self._lang`` (set at construction).

        """
        self.run_phonon_solver()

        if self._triplets_at_q is None:
            raise RuntimeError("Set grid point first by set_grid_point().")

        # REMOVE-AT-V5
        # Bands are exchanged to symmetrize |Phi|^2, and all elements are needed.
        if self._symmetrize_fc3q:
            g_zero = None

        # Release the previous large array before making the new one.
        self._pp_strength = None

        num_band = len(self._primitive) * 3
        num_triplets = len(self._triplets_at_q.triplets)
        shape = (num_triplets, len(self._band_indices), num_band, num_band)

        if self._constant_averaged_interaction is not None:
            num_grid = np.prod(self.mesh_numbers)
            values = np.full(
                shape, self._constant_averaged_interaction / num_grid, dtype="double"
            )
            self._pp_strength = InteractionStrength(values)
        else:
            values = np.zeros(shape, dtype="double", order="C")
            if self._lang == "C":
                self._run_c(values, self._triplets_at_q.triplets, g_zero)
                self._pp_strength = InteractionStrength(values, g_zero=g_zero)
            elif self._lang == "Rust":
                self._run_rust(values, self._triplets_at_q.triplets, g_zero)
                self._pp_strength = InteractionStrength(values, g_zero=g_zero)
            else:
                self._run_py(values, self._triplets_at_q.triplets)
                self._pp_strength = InteractionStrength(values)

    @property
    def interaction_strength(self) -> NDArray[np.double] | None:
        """Return ph-ph interaction strength.

        None after set_grid_point() until run() is called.

        Returns
        -------
        ndarray
            shape=(num_ir_grid_points, num_specified_band, num_band, num_band),
            dtype='double', order='C'

        """
        return None if self._pp_strength is None else self._pp_strength.values

    @property
    def mesh_numbers(self) -> NDArray[np.int64]:
        """Return mesh numbers.

        Returns
        -------
        ndarray
           shape=(3, ), dtype='int64'

        """
        return self._bz_grid.D_diag

    @property
    def is_mesh_symmetry(self) -> bool:
        """Whether symmetry of grid is utilized or not."""
        return self._is_mesh_symmetry

    @property
    def fc3(self) -> NDArray[np.double]:
        """Return fc3."""
        return self._fc3

    @property
    def fc3_nonzero_indices(self) -> NDArray[np.byte]:
        """Return fc3_nonzero_indices."""
        return self._fc3_nonzero_indices

    @property
    def dynamical_matrix(self) -> DynamicalMatrix | None:
        """Return DynamicalMatrix class instance."""
        if self._grid_phonons is None:
            return None
        return self._grid_phonons.dynamical_matrix

    @property
    def primitive(self) -> Primitive:
        """Return Primitive class instance."""
        return self._primitive

    @property
    def primitive_symmetry(self) -> Symmetry:
        """Return Symmetry class instance of primitive cell."""
        return self._primitive_symmetry

    # REMOVE-AT-V5
    @property
    def phonon_all_done(self) -> bool:
        """Return whether phonons on all grid points have been solved or set.

        This attribute is deprecated and will be removed in v5.0. The
        ``phonons`` property solves the phonons first if needed.

        """
        warnings.warn(
            "phonon_all_done is deprecated and will be removed in v5.0. "
            "The phonons property solves the phonons first if needed.",
            DeprecationWarning,
            stacklevel=2,
        )
        return self._grid_phonons is not None and self._grid_phonons.solved

    @property
    def triplets_at_q(self) -> TripletsAtQ | None:
        """Return triplets of the grid point. None until set_grid_point() is called."""
        return self._triplets_at_q

    # REMOVE-AT-V5
    def get_triplets_at_q(
        self,
    ) -> tuple[
        NDArray[np.int64] | None,
        NDArray[np.int64] | None,
        NDArray[np.int64] | None,
        NDArray[np.int64] | None,
    ]:
        """Return the arrays of ``triplets_at_q``.

        This method is deprecated and will be removed in v5.0. Use the
        ``triplets_at_q`` attribute.

        """
        warnings.warn(
            "Interaction.get_triplets_at_q() is deprecated and will be removed in "
            "v5.0. Use the triplets_at_q attribute.",
            DeprecationWarning,
            stacklevel=2,
        )
        if self._triplets_at_q is None:
            return None, None, None, None
        return (
            self._triplets_at_q.triplets,
            self._triplets_at_q.weights,
            self._triplets_at_q.triplets_map,
            self._triplets_at_q.q_map,
        )

    @property
    def bz_grid(self) -> BZGrid:
        """Return BZGrid class instance."""
        return self._bz_grid

    @property
    def band_indices(self) -> NDArray[np.int64]:
        """Return band indices.

        Returns
        -------
        ndarray
            shape=(num_specified_bands, ), dtype='int64'

        """
        return self._band_indices

    # REMOVE-AT-V5
    @property
    def nac_params(self) -> NacParams | None:
        """Return NAC params, or None without NAC.

        This attribute is deprecated and will be removed in v5.0. Use
        ``Phono3py.nac_params``.

        """
        warnings.warn(
            "Interaction.nac_params is deprecated and will be removed in v5.0. "
            "Use Phono3py.nac_params.",
            DeprecationWarning,
            stacklevel=2,
        )
        dm = self.dynamical_matrix
        if isinstance(dm, DynamicalMatrixNAC):
            nac_params = dm.nac_params
            nac_params["method"] = dm.nac_method  # type: ignore[typeddict-item]
            return nac_params
        return None

    # REMOVE-AT-V5
    @property
    def nac_q_direction(self) -> NoReturn:
        """Raise an error. Use get_interaction_at_gamma() instead."""
        self._raise_removed("nac_q_direction")

    # REMOVE-AT-V5
    @nac_q_direction.setter
    def nac_q_direction(self, nac_q_direction: Any) -> None:
        self._raise_removed("nac_q_direction")

    @property
    def zero_value_positions(self) -> NDArray[np.byte] | None:
        """Return zero ph-ph interaction elements information.

        Returns
        -------
        shape is same as that of interaction_strength, dtype='byte', order='C'

        """
        return None if self._pp_strength is None else self._pp_strength.g_zero

    # REMOVE-AT-V5
    def get_phonons(
        self,
    ) -> tuple[
        NDArray[np.double] | None, NDArray[np.cdouble] | None, NDArray[np.byte] | None
    ]:
        """Return frequencies, eigenvectors and phonon_done on grid.

        This method is deprecated and will be removed in v5.0. Use the
        ``phonons`` property.

        """
        warnings.warn(
            "get_phonons() is deprecated and will be removed in v5.0. "
            "Use the phonons property.",
            DeprecationWarning,
            stacklevel=2,
        )
        if self._grid_phonons is None:
            return None, None, None
        phonons = self._grid_phonons.phonons
        phonon_done = np.ones(len(phonons.frequencies), dtype="byte")
        return phonons.frequencies, phonons.eigenvectors, phonon_done

    @property
    def phonons(self) -> Phonons | None:
        """Return phonons on all grid points, solving them first if needed.

        None when grid_phonons was not given. The arrays in the returned
        Phonons are those used in this instance, not copies. The phonons at
        Gamma are without NAC, except in the instance made by
        get_interaction_at_gamma().

        """
        if self._grid_phonons is None:
            return None
        self.run_phonon_solver()
        return self._grid_phonons.phonons

    @property
    def frequency_factor_to_THz(self) -> float:
        """Return phonon frequency conversion factor to THz."""
        return self._frequency_factor_to_THz

    # REMOVE-AT-V5
    @property
    def lapack_zheev_uplo(self) -> Literal["L", "U"]:
        """Return 'L'. Deprecated and will be removed in v5.0."""
        warnings.warn(
            "lapack_zheev_uplo is deprecated and will be removed in v5.0.",
            DeprecationWarning,
            stacklevel=2,
        )
        return "L"

    @property
    def cutoff_frequency(self) -> float:
        """Return cutoff phonon frequency to judge imaginary phonon."""
        return self._cutoff_frequency

    # REMOVE-AT-V5
    @property
    def openmp_per_triplets(self) -> bool | None:
        """Return whether OpenMP distribution over triplets or bands.

        Deprecated and will be removed in v5.0. Used only with lang='C'.

        """
        return self._openmp_per_triplets

    # REMOVE-AT-V5
    @property
    def symmetrize_fc3q(self) -> bool:
        """Return boolean of symmetrize_fc3q.

        Deprecated and will be removed in v5.0.

        """
        return self._symmetrize_fc3q

    @property
    def symmetrize_tetrahedra(self) -> bool:
        """Return whether tetrahedron weights are averaged over the point group."""
        return self._symmetrize_tetrahedra

    # REMOVE-AT-V5
    @property
    def exclude_gamma_acoustic(self) -> bool:
        """Return whether the acoustic frequencies at Gamma are set to zero.

        This attribute is deprecated and will be removed in v5.0.

        """
        warnings.warn(
            "Interaction.exclude_gamma_acoustic is deprecated and will be removed "
            "in v5.0.",
            DeprecationWarning,
            stacklevel=2,
        )
        return self._exclude_gamma_acoustic

    @property
    def average_degenerate_weights(self) -> bool:
        """Return whether tetrahedron weights are averaged over degenerate bands."""
        return self._average_degenerate_weights

    @property
    def make_r0_average(self) -> bool:
        """Return boolean of make_r0_average.

        This flag is used to activate averaging of fc3 transformation
        from real space to reciprocal space around three atoms. With False,
        it is done at the first atom. With True, it is done at three atoms
        and averaged.

        """
        return self._make_r0_average

    @property
    def all_shortest(self) -> NDArray[np.byte]:
        """Return the all-shortest flag array.

        Shape ``(num_patom, num_satom, num_satom)``, dtype ``byte``.
        ``all_shortest[i, j, k] == 1`` iff the three atoms
        ``(p2s[i], j, k)`` each sit at a unique shortest vector
        relative to the others (multiplicity 1 on all three legs and
        the j-k distance matches after mapping).  The r0-average
        transform from real to reciprocal space uses this flag to
        avoid triple-counting: the leg-1 contribution is tripled and
        the leg-2 / leg-3 contributions are skipped where the flag
        is set.

        """
        return self._all_shortest

    @property
    def averaged_interaction(self) -> NDArray[np.double]:
        """Return sum over phonon triplets of interaction strength.

        See Eq.(21) of PRB 91, 094306 (2015)

        """
        if self._pp_strength is None or self._triplets_at_q is None:
            raise RuntimeError(
                "Interaction strength and weights at q are not set. "
                "Run Interaction.run() first."
            )

        # v[triplet, band0, band, band]
        v = self._pp_strength.values
        w = self._triplets_at_q.weights
        v_sum = np.dot(w, v.sum(axis=2).sum(axis=2))
        return v_sum / np.prod(v.shape[2:])

    @property
    def unit_conversion_factor(self) -> float:
        """Return unit conversion factor."""
        return self._unit_conversion

    @property
    def constant_averaged_interaction(self) -> float | None:
        """Return constant averaged interaction."""
        return self._constant_averaged_interaction

    def set_interaction_strength(
        self,
        pp_strength: NDArray[np.double],
        g_zero: NDArray[np.byte] | None = None,
    ) -> None:
        """Set interaction strength."""
        self._pp_strength = InteractionStrength(pp_strength, g_zero=g_zero)

    def get_interaction_at_gamma(
        self, nac_q_direction: Sequence[float] | NDArray[np.double]
    ) -> Interaction:
        """Return a new Interaction used to calculate at Gamma with NAC.

        With NAC, the phonons at Gamma depend on the direction in which q
        approaches Gamma. The new Interaction has the phonons at Gamma for
        nac_q_direction. Its set_grid_point() raises an error for a grid point
        other than Gamma.

        The original Interaction is not changed, and its phonons at Gamma are
        without NAC. The phonons are copied to the new Interaction. The other
        arrays, such as fc3, are shared and not copied.

        Parameters
        ----------
        nac_q_direction : array_like
            q-direction in reduced coordinates for NAC at Gamma. It determines
            both the phonons at Gamma and the symmetry used for the triplets.
            shape=(3,)

        """
        grid_phonons = self._get_initialized_grid_phonons()
        interaction = copy.copy(self)
        # With this attribute, set_grid_point() accepts only Gamma.
        interaction._gamma_q_direction = np.array(nac_q_direction, dtype="double")
        interaction._grid_phonons = grid_phonons.copy_with_nac(
            interaction._gamma_q_direction
        )
        interaction._triplets_at_q = None
        interaction._pp_strength = None
        return interaction

    def set_grid_point(
        self,
        grid_point: int,
        store_triplets_map: bool | None = None,  # REMOVE-AT-V5
    ) -> None:
        """Set grid point and prepare grid point triplets.

        The phonons on all grid points are solved first if needed. The
        interaction strength of the previous grid point is discarded.

        Parameters
        ----------
        grid_point : int
            Grid point index in the BZ grid. It has to be Gamma in the instance
            made by get_interaction_at_gamma().
        store_triplets_map : bool, optional
            Deprecated. It has no effect and will be removed in v5.0. The maps
            are always stored.

        """
        # REMOVE-AT-V5
        if store_triplets_map is not None:
            warnings.warn(
                "store_triplets_map parameter is deprecated and will be removed in "
                "v5.0. It has no effect.",
                DeprecationWarning,
                stacklevel=2,
            )

        self._check_grid_point(grid_point)
        self.run_phonon_solver()
        if not self._is_mesh_symmetry:
            found = get_nosym_triplets_at_q(grid_point, self._bz_grid)
        elif self._gamma_q_direction is not None:
            found = get_triplets_at_q(
                grid_point,
                self._bz_grid,
                reciprocal_rotations=self._get_rotations_keeping_direction(),
                is_time_reversal=False,
            )
        else:
            found = get_triplets_at_q(grid_point, self._bz_grid)
        triplets, weights, triplets_map, q_map = found
        self._triplets_at_q = TripletsAtQ(
            triplets=triplets,
            weights=weights,
            triplets_map=triplets_map,
            q_map=q_map,
        )
        self._pp_strength = None

    # REMOVE-AT-V5
    def init_dynamical_matrix(
        self,
        fc2: NDArray[np.double],
        supercell: Supercell,
        primitive: Primitive,
        nac_params: NacParams | None = None,
        decimals: int | None = None,
    ) -> None:
        """Prepare for phonon calculation on grid.

        Deprecated. Give a GridPhonons instance to Interaction as grid_phonons.

        """
        warnings.warn(
            "Interaction.init_dynamical_matrix() is deprecated and will be removed "
            "in v5.0. Give a GridPhonons instance to Interaction as grid_phonons.",
            DeprecationWarning,
            stacklevel=2,
        )
        self._grid_phonons = GridPhonons(
            fc2,
            supercell,
            primitive,
            self._bz_grid,
            nac_params=nac_params,
            frequency_factor_to_THz=self._frequency_factor_to_THz,
            frequency_scale_factor=self._frequency_scale_factor,
            decimals=decimals,
            exclude_gamma_acoustic=self._exclude_gamma_acoustic,
            lang=self._lang,
        )

    def set_phonon_data(
        self,
        frequencies: NDArray[np.double],
        eigenvectors: NDArray[np.cdouble],
        bz_grid_addresses: NDArray[np.int64],
    ) -> None:
        """Set phonons on grid.

        The phonons at Gamma are recalculated here without NAC, because the
        given ones may have been calculated with NAC along a q-direction.

        """
        if bz_grid_addresses.shape != self._bz_grid.addresses.shape:
            raise RuntimeError(
                "Input grid address size is inconsistent. Setting phonons failed."
            )

        if (self._bz_grid.addresses != bz_grid_addresses).any():
            raise RuntimeError(
                "Input grid addresses are inconsistent. Setting phonons failed."
            )

        self._get_initialized_grid_phonons().set_phonons(frequencies, eigenvectors)

    def run_phonon_solver(
        self,
        grid_points: Sequence[int] | NDArray[np.int64] | None = None,  # REMOVE-AT-V5
        solve_by_rotation: bool | None = None,  # REMOVE-AT-V5
    ) -> None:
        """Solve phonons on all BZ-grid points.

        Nothing is done when the phonons have already been solved, unless
        solve_by_rotation is True. Gamma is solved without NAC.

        Parameters
        ----------
        grid_points : array_like or None, optional
            Deprecated. It has no effect and will be removed in v5.0.
        solve_by_rotation : bool or None, optional
            Deprecated and will be removed in v5.0. When True,
            run_phonon_solver_with_eigvec_rotation is used. Default is None,
            which means False.

        """
        # REMOVE-AT-V5
        if grid_points is not None:
            warnings.warn(
                "grid_points parameter is deprecated and will be removed in v5.0. "
                "Phonons on all grid points are solved.",
                DeprecationWarning,
                stacklevel=2,
            )

        # REMOVE-AT-V5
        if solve_by_rotation is not None:
            warnings.warn(
                "solve_by_rotation parameter is deprecated and will be removed in "
                "v5.0. Use phono3py.phonon.solver."
                "run_phonon_solver_with_eigvec_rotation.",
                DeprecationWarning,
                stacklevel=2,
            )

        grid_phonons = self._get_initialized_grid_phonons()
        if solve_by_rotation:  # REMOVE-AT-V5
            self._set_phonons_by_rotation()
        else:
            grid_phonons.solve()

    def warn_gamma_acoustic_above_cutoff(self) -> None:
        """Warn about acoustic modes at Gamma not below the cutoff frequency.

        The three lowest modes at Gamma without NAC are expected to be below
        the cutoff frequency. Modes at or above the cutoff frequency are
        included in the calculation. Nothing is printed when the acoustic modes
        at Gamma are excluded.

        """
        lines = []
        if not self._exclude_gamma_acoustic and self._grid_phonons is not None:
            freqs = self._grid_phonons.solve_gamma().frequencies
            lines = [
                f"   band {i + 1}: {freq:.6g}"
                for i, freq in enumerate(freqs[:3])
                if not (freq < self._cutoff_frequency)
            ]
        if lines:
            print("=" * 27 + " Warning " + "=" * 27)
            print(" Acoustic modes at Gamma with frequencies at or above the")
            print(" cutoff frequency are included in the calculation.")
            print(f"   cutoff frequency: {self._cutoff_frequency:.6g}")
            print("\n".join(lines))
            print(" To exclude the three acoustic modes at Gamma, use")
            print(" --exclude-gamma-acoustic on the command line, or")
            print(" init_phph_interaction(exclude_gamma_acoustic=True) in Python.")
            print("=" * 63)

    # REMOVE-AT-V5
    def run_phonon_solver_at_gamma(self, is_nac: bool = False) -> NoReturn:
        """Raise an error. Use get_interaction_at_gamma() instead."""
        self._raise_removed("run_phonon_solver_at_gamma()")

    # REMOVE-AT-V5
    @staticmethod
    def _raise_removed(name: str) -> NoReturn:
        """Raise an error for the removed API.

        Without the error, an assignment to the removed attribute would be
        ignored silently.

        """
        raise AttributeError(
            f"{name} of Interaction was removed. "
            "Use get_interaction_at_gamma(nac_q_direction)."
        )

    # REMOVE-AT-V5
    def run_phonon_solver_with_eigvec_rotation(self) -> None:
        """Solve phonons at ir-grid points and rotate them to all grid points.

        Deprecated. Use phono3py.phonon.solver.run_phonon_solver_with_eigvec_rotation.
        All phonons are replaced even when they have already been solved.

        """
        warnings.warn(
            "Interaction.run_phonon_solver_with_eigvec_rotation() is deprecated and "
            "will be removed in v5.0. Use the function of the same name in "
            "phono3py.phonon.solver.",
            DeprecationWarning,
            stacklevel=2,
        )
        self._set_phonons_by_rotation()

    # REMOVE-AT-V5
    def _set_phonons_by_rotation(self) -> None:
        grid_phonons = self._get_initialized_grid_phonons()
        frequencies, eigenvectors = run_phonon_solver_with_eigvec_rotation(
            grid_phonons.dynamical_matrix,
            self._bz_grid,
            self._primitive_symmetry.atomic_permutations,
            frequency_conversion_factor=self._frequency_factor_to_THz,
            exclude_gamma_acoustic=self._exclude_gamma_acoustic,
        )
        grid_phonons.set_phonons(frequencies, eigenvectors)

    # REMOVE-AT-V5
    def delete_interaction_strength(self) -> None:
        """Delete large arrays loosely.

        Deprecated and will be removed in v5.0.

        Memory deallocation would rely on garbage collector of python.
        So this may not work as expected.

        """
        warnings.warn(
            "delete_interaction_strength() is deprecated and will be removed in v5.0.",
            DeprecationWarning,
            stacklevel=2,
        )
        self._pp_strength = None

    def _set_fc3(
        self,
        fc3: NDArray[np.double],
        fc3_nonzero_indices: NDArray[np.byte] | None = None,
    ) -> None:
        if (
            isinstance(fc3, np.ndarray)
            and fc3.dtype == np.dtype("double")
            and fc3.flags.aligned
            and fc3.flags.owndata
            and fc3.flags.c_contiguous
            and self._frequency_scale_factor is None
        ):
            self._fc3 = fc3
        elif self._frequency_scale_factor is None:
            self._fc3 = np.array(fc3, dtype="double", order="C")
        else:
            self._fc3 = np.array(
                fc3 * self._frequency_scale_factor**2, dtype="double", order="C"
            )

        if fc3_nonzero_indices is None:
            self._fc3_nonzero_indices = np.ones(
                self._fc3.shape[:3], dtype="byte", order="C"
            )
        else:
            self._fc3_nonzero_indices = np.asarray(
                fc3_nonzero_indices, dtype="byte", order="C"
            )

    # REMOVE-AT-V5
    def _run_c(
        self,
        interaction_strength: NDArray[np.double],
        triplets_at_q: NDArray[np.int64],
        g_zero: NDArray[np.byte] | None,
    ) -> None:
        import phono3py._phono3py as phono3c  # type: ignore

        phonons = self.phonons
        assert phonons is not None

        num_band = len(self._primitive) * 3
        if g_zero is None:
            _g_zero = np.zeros(
                interaction_strength.shape,
                dtype="byte",
                order="C",
            )
        else:
            _g_zero = g_zero

        # True: OpenMP over triplets
        # False: OpenMP over bands
        if self._openmp_per_triplets is None:
            if len(triplets_at_q) > num_band:
                openmp_per_triplets = True
            else:
                openmp_per_triplets = False
        else:
            openmp_per_triplets = self._openmp_per_triplets

        phono3c.interaction(
            interaction_strength,
            _g_zero,
            phonons.frequencies,
            phonons.eigenvectors,
            triplets_at_q,
            self._bz_grid.addresses,
            self._bz_grid.D_diag,
            self._bz_grid.Q,
            self._fc3,
            self._fc3_nonzero_indices,
            self._svecs,
            self._multi,
            self._masses,
            self._p2s,
            self._s2p,
            self._band_indices,
            self._symmetrize_fc3q * 1,
            self._make_r0_average * 1,
            self._all_shortest,
            self._cutoff_frequency,
            openmp_per_triplets * 1,
        )
        interaction_strength *= self._unit_conversion

    def _run_rust(
        self,
        interaction_strength: NDArray[np.double],
        triplets_at_q: NDArray[np.int64],
        g_zero: NDArray[np.byte] | None,
    ) -> None:
        phonons = self.phonons
        assert phonons is not None

        if g_zero is None:
            _g_zero = np.zeros(
                interaction_strength.shape,
                dtype="byte",
                order="C",
            )
        else:
            _g_zero = g_zero

        run_interaction_rust(
            interaction_strength,
            _g_zero,
            phonons.frequencies,
            phonons.eigenvectors,
            triplets_at_q,
            self._bz_grid.addresses,
            self._bz_grid.D_diag,
            self._bz_grid.Q,
            self._fc3,
            self._fc3_nonzero_indices,
            self._svecs,
            self._multi,
            self._masses,
            self._p2s,
            self._s2p,
            self._band_indices,
            self._symmetrize_fc3q,  # REMOVE-AT-V5: give False
            self._make_r0_average,
            self._all_shortest,
            self._cutoff_frequency,
        )
        interaction_strength *= self._unit_conversion

    def _get_initialized_grid_phonons(self) -> GridPhonons:
        """Return the GridPhonons instance, or raise if it does not exist yet."""
        if self._grid_phonons is None:
            raise RuntimeError("grid_phonons was not given to Interaction.")
        return self._grid_phonons

    def _check_grid_point(self, grid_point: int) -> None:
        """Raise if an instance made only for Gamma is used at another point."""
        if self._gamma_q_direction is not None and grid_point != self._bz_grid.gp_Gamma:
            raise RuntimeError(
                "This instance was made by get_interaction_at_gamma(), and only "
                "Gamma can be set as the grid point."
            )

    def _get_rotations_keeping_direction(self) -> NDArray[np.int64]:
        """Return the rotations that keep the q-direction for NAC at Gamma."""
        assert self._gamma_q_direction is not None
        direction = self._gamma_q_direction / np.linalg.norm(self._gamma_q_direction)
        diff = self._bz_grid.reciprocal_operations @ direction - direction
        return self._bz_grid.rotations[(abs(diff) < 1e-5).all(axis=1)]

    def _run_py(
        self,
        interaction_strength: NDArray[np.double],
        triplets_at_q: NDArray[np.int64],
    ) -> None:
        """Calculate the interaction strength in Python.

        This is the reference implementation of _run_rust. It is slow and
        calculates all elements without using g_zero. symmetrize_fc3q is not
        supported.

        """
        phonons = self.phonons
        assert phonons is not None

        r2r = RealToReciprocal(
            self._fc3,
            self._primitive,
            self.mesh_numbers,
            symprec=self._symprec,
            make_r0_average=self._make_r0_average,
            all_shortest=self._all_shortest if self._make_r0_average else None,
        )
        r2n = ReciprocalToNormal(
            self._primitive,
            phonons.frequencies,
            phonons.eigenvectors,
            self._band_indices,
            cutoff_frequency=self._cutoff_frequency,
        )

        for i, grid_triplet in enumerate(triplets_at_q):
            print("%d / %d" % (i + 1, len(triplets_at_q)))
            r2r.run(self._bz_grid.addresses[grid_triplet])
            fc3_reciprocal = r2r.get_fc3_reciprocal()
            assert fc3_reciprocal is not None
            r2n.run(fc3_reciprocal, grid_triplet)
            fc3_normal = r2n.get_reciprocal_to_normal()
            assert fc3_normal is not None
            interaction_strength[i] = np.abs(fc3_normal) ** 2 * self._unit_conversion

    def _get_all_shortest(self) -> None:
        """Return array indicating distances among three atoms are all shortest.

        multi.shape = (n_satom, n_patom)
        svecs : distance with respect to primitive cell basis
        perms.shape = (n_pure_trans, n_satom)

        """
        svecs = self._svecs
        multi = self._multi
        n_satom, n_patom, _ = multi.shape
        perms = self._primitive.atomic_permutations
        s2pp_map = [self._primitive.p2p_map[i] for i in self._s2p]
        lattice = self._primitive.cell

        for i_patom, j_atom in np.ndindex((n_patom, n_satom)):
            if multi[j_atom, i_patom, 0] > 1:
                continue
            j_patom = s2pp_map[j_atom]
            i_perm = np.where(perms[:, j_atom] == self._p2s[j_patom])[0]
            assert len(i_perm) == 1
            for k_atom in range(n_satom):
                if multi[k_atom, i_patom, 0] > 1:
                    continue
                k_atom_mapped = perms[i_perm[0], k_atom]
                if multi[k_atom_mapped, j_patom, 0] > 1:
                    continue
                vec_jk = (
                    svecs[multi[k_atom, i_patom, 1]] - svecs[multi[j_atom, i_patom, 1]]
                )
                d_jk = np.linalg.norm(vec_jk @ lattice)
                d_jk_mapped = np.linalg.norm(
                    svecs[multi[k_atom_mapped, j_patom, 1]] @ lattice
                )
                if abs(d_jk_mapped - d_jk) < self._symprec:
                    self._all_shortest[i_patom, j_atom, k_atom] = 1


def all_bands_exist(interaction: Interaction) -> bool:
    """Return if all bands are selected or not."""
    band_indices = interaction.band_indices
    num_band = len(interaction.primitive) * 3
    if len(band_indices) == num_band:
        if (band_indices - np.arange(num_band) == 0).all():
            return True
    return False
