# SPDX-License-Identifier: BSD-3-Clause
"""Phono3py command option argument parser."""

from __future__ import annotations

import argparse
import dataclasses
import os
import sys
from collections.abc import Sequence

from phonopy.cui.phonopy_argparse import fix_deprecated_option_names

from phono3py.interface.calculator import calculator_info

_CALCULATOR_DESTS = frozenset(f"{name}_mode" for name in calculator_info)


class _SortedHelpFormatter(argparse.HelpFormatter):
    """Help formatter that orders options independently of definition order.

    The options are split across shared / init helper functions, so their
    definition order does not give a tidy ``--help`` listing. This formatter
    sorts the display instead: ``-h`` first, then the calculator interface
    flags (alphabetically), then the remaining options alphabetically.

    """

    def add_arguments(self, actions):
        """Sort actions before the base formatter lays them out."""

        def sort_key(action):
            is_help = action.dest == "help"
            is_calculator = action.dest in _CALCULATOR_DESTS
            opt = (action.option_strings or [""])[0].lstrip("-").lower()
            # (help first, calculators next, then the rest), each then by name.
            return (not is_help, not is_calculator, opt)

        super().add_arguments(sorted(actions, key=sort_key))


def _add_shared_options(parser: argparse.ArgumentParser) -> None:
    """Add options accepted by both phono3py-init and phono3py."""
    parser.add_argument(
        "--pa",
        "--primitive-axis",
        "--primitive-axes",
        nargs="+",
        dest="primitive_axes",
        default=None,
        help="Same as PRIMITIVE_AXES tags",
    )
    parser.add_argument(
        "--magmom",
        nargs="+",
        dest="magmoms",
        default=None,
        help="Same as MAGMOM tag",
    )
    parser.add_argument(
        "--mass",
        nargs="+",
        dest="masses",
        default=None,
        help="Same as MASS tag",
    )
    parser.add_argument(
        "--nosym",
        dest="is_nosym",
        action="store_true",
        default=None,
        help="Symmetry is not imposed.",
    )
    parser.add_argument(
        "--tolerance",
        dest="symmetry_tolerance",
        type=float,
        default=None,
        help="Symmetry tolerance to search",
    )
    parser.add_argument(
        "--hdf5-compression",
        dest="hdf5_compression",
        default=None,
        help="hdf5 compression filter (default: gzip)",
    )
    parser.add_argument(
        "--sp",
        "--save-params",
        dest="save_params",
        action="store_true",
        default=None,
        help="Save parameters that can run phono3py in phono3py_params.yaml.",
    )
    parser.add_argument(
        "-d",
        "--disp",
        dest="is_displacement",
        action="store_true",
        default=None,
        help="As first stage, get least displacements",
    )
    parser.add_argument(
        "--rd",
        "--random-displacements",
        dest="random_displacements",
        default=None,
        help='Number of supercells with random displacements or "auto"',
    )
    parser.add_argument(
        "--random-seed",
        dest="random_seed",
        type=int,
        default=None,
        help="Random seed by a 32 bit unsigned integer",
    )
    parser.add_argument(
        "--loglevel",
        dest="log_level",
        type=int,
        default=None,
        help="Log level",
    )
    parser.add_argument(
        "-q",
        "--quiet",
        dest="quiet",
        action="store_true",
        default=None,
        help="Print out smallest information",
    )
    parser.add_argument(
        "-v",
        "--verbose",
        dest="verbose",
        action="store_true",
        default=None,
        help="Detailed run-time information is displayed",
    )


def _add_init_options(parser: argparse.ArgumentParser) -> None:
    """Add options that only apply to phono3py-init."""
    from phonopy.interface.calculator import add_arguments_of_calculators

    from phono3py.interface.calculator import calculator_info

    add_arguments_of_calculators(parser, calculator_info)

    parser.add_argument(
        "-c",
        "--cell",
        dest="cell_filename",
        metavar="FILE",
        default=None,
        help="Read unit cell",
    )
    parser.add_argument(
        "--dim",
        nargs="+",
        dest="supercell_dimension",
        default=None,
        help="Supercell dimension",
    )
    parser.add_argument(
        "--dim-fc2",
        nargs="+",
        dest="phonon_supercell_dimension",
        default=None,
        help="Supercell dimension for extra fc2",
    )
    parser.add_argument(
        "--rd-fc2",
        "--random-displacements-fc2",
        dest="random_displacements_fc2",
        default=None,
        help='Number of phonon supercells with random displacements or "auto"',
    )
    parser.add_argument(
        "--rd-auto-factor",
        dest="rd_number_estimation_factor",
        type=float,
        default=None,
        help="Factor to estimate number of supercells with random displacements",
    )
    parser.add_argument(
        "--amplitude",
        dest="displacement_distance",
        type=float,
        default=None,
        help="Distance of displacements",
    )
    parser.add_argument(
        "--pm",
        dest="is_plusminus_displacements",
        action="store_true",
        default=None,
        help="Set plus minus displacements",
    )
    parser.add_argument(
        "--pm-fc2",
        dest="is_plusminus_displacements_fc2",
        action="store_true",
        default=None,
        help="Set plus minus displacements for extra fc2",
    )
    parser.add_argument(
        "--nodiag",
        dest="is_nodiag",
        action="store_true",
        default=None,
        help="Set displacements parallel to axes",
    )
    parser.add_argument(
        "--cutoff-pair",
        "--cutoff-pair-distance",
        dest="cutoff_pair_distance",
        type=float,
        default=None,
        help=(
            "Cutoff distance between pairs of displaced atoms used for "
            "supercell creation with displacements and making third-order "
            "force constants"
        ),
    )
    parser.add_argument(
        "--cf3",
        "--create-f3",
        dest="create_forces_fc3",
        nargs="+",
        default=None,
        help="Create FORCES_FC3",
    )
    parser.add_argument(
        "--cf3-file",
        "--create-f3-from-file",
        metavar="FILE",
        dest="create_forces_fc3_file",
        default=None,
        help="Create FORCES_FC3 from file name list",
    )
    parser.add_argument(
        "--cf2",
        "--create-f2",
        dest="create_forces_fc2",
        nargs="+",
        default=None,
        help="Create FORCES_FC2",
    )
    parser.add_argument(
        "--cfz",
        "--subtract-forces",
        metavar="FILE",
        dest="subtract_forces",
        default=None,
        help="Subtract residual forces from supercell forces",
    )
    parser.add_argument(
        "--cfz-fc2",
        "--subtract-forces-fc2",
        metavar="FILE",
        dest="subtract_forces_fc2",
        default=None,
        help="Subtract residual forces from supercell forces for fc2",
    )
    parser.add_argument(
        "--cfs",
        "--create-force-sets",
        dest="force_sets_mode",
        action="store_true",
        default=None,
        help="Create phonopy FORCE_SETS from FORCES_FC2",
    )
    parser.add_argument(
        "--fs2f2",
        "--force-sets-to-forces-fc2",
        dest="force_sets_to_forces_fc2_mode",
        default=None,
        action="store_true",
        help="Create FORCES_FC2 from FORCE_SETS",
    )


def _add_run_options(parser: argparse.ArgumentParser) -> None:
    """Add options that only apply to phono3py (phonon + thermal calc)."""
    parser.add_argument(
        "--config",
        dest="conf_filename",
        metavar="FILE",
        default=None,
        help="Phono3py configuration file",
    )
    parser.add_argument(
        "--alm",
        dest="use_alm",
        action="store_true",
        default=None,
        help=("Use ALM for generating 2nd and 3rd force constants in one fitting"),
    )
    parser.add_argument(
        "--ave-pp",
        dest="use_ave_pp",
        action="store_true",
        default=None,
        help="Use averaged ph-ph interaction",
    )
    # REMOVE-AT-V5
    parser.add_argument(
        "--band",
        nargs="+",
        dest="band_paths",
        default=None,
        help=(
            "Band structure paths calculated for Gruneisen parameter. Deprecated "
            "and will be removed in v5.0."
        ),
    )
    # REMOVE-AT-V5
    parser.add_argument(
        "--band-points",
        dest="band_points",
        type=int,
        default=None,
        help=(
            "Number of points calculated on a band segment in the band "
            "structure Gruneisen parameter calculation. Deprecated and will be "
            "removed in v5.0."
        ),
    )
    parser.add_argument(
        "--bi",
        "--band-indices",
        nargs="+",
        dest="band_indices",
        default=None,
        help="Band indices where life time is calculated",
    )
    parser.add_argument(
        "--boundary-mfp",
        "--bmfp",
        dest="boundary_mfp",
        type=float,
        default=None,
        help=(
            "Boundary mean free path in micrometer for thermal conductivity calculation"
        ),
    )
    parser.add_argument(
        "--br",
        "--bterta",
        dest="is_bterta",
        action="store_true",
        default=None,
        help="Calculate thermal conductivity in BTE-RTA",
    )
    parser.add_argument(
        "--full-fc",
        dest="is_full_fc",
        action="store_true",
        default=None,
        help="Calculate full supercell force constants matrix",
    )
    parser.add_argument(
        "--const-ave-pp",
        dest="const_ave_pp",
        type=float,
        default=None,
        help="Set constant averaged ph-ph interaction (Pqj)",
    )
    parser.add_argument(
        "--cutoff-fc3",
        "--cutoff-fc3-distance",
        dest="cutoff_fc3_distance",
        type=float,
        default=None,
        help=(
            "Cutoff distance of third-order force constants. Elements where "
            "any pair of atoms has larger distance than cut-off distance "
            "are set zero."
        ),
    )
    parser.add_argument(
        "--cutoff-freq",
        "--cutoff-frequency",
        dest="cutoff_frequency",
        type=float,
        default=None,
        help="Phonon modes below this frequency are ignored.",
    )
    parser.add_argument(
        "--factor",
        dest="frequency_conversion_factor",
        type=float,
        default=None,
        help="Frequency unit conversion factor",
    )
    parser.add_argument(
        "--fc-calc",
        "--fc-calculator",
        dest="fc_calculator",
        default=None,
        help=("Force constants calculator"),
    )
    parser.add_argument(
        "--fc-calc-opt",
        "--fc-calculator-options",
        dest="fc_calculator_options",
        default=None,
        help=(
            "Options for force constants calculator as comma separated "
            "string with the style of key = values"
        ),
    )
    parser.add_argument(
        "--freq-scale",
        dest="frequency_scale_factor",
        type=float,
        default=None,
        help=(
            "Factor multiplied as fc2 * factor^2 and fc3 * factor^2. "
            "Phonon frequency is changed but the contribution from NAC is "
            "not changed."
        ),
    )
    parser.add_argument(
        "--freq-pitch",
        dest="fpitch",
        type=float,
        default=None,
        help="Pitch in frequency for spectrum",
    )
    parser.add_argument(
        "--full-pp",
        dest="is_full_pp",
        action="store_true",
        default=None,
        help=(
            "Calculate full ph-ph interaction for RTA conductivity."
            "This may be activated when full elements of ph-ph interaction "
            "strength are needed, i.e., to calculate average ph-ph "
            "interaction strength."
        ),
    )
    parser.add_argument(
        "--ga",
        "--grid-addresses",
        nargs="+",
        dest="grid_addresses",
        default=None,
        help="Fixed grid addresses where anharmonic properties are calculated",
    )
    parser.add_argument(
        "--gm",
        "--grid-matrix",
        nargs="+",
        dest="grid_matrix",
        default=None,
        help="Grid generating matrix for generalized regular grid",
    )
    parser.add_argument(
        "--gp",
        "--grid-points",
        nargs="+",
        dest="grid_points",
        default=None,
        help="Fixed grid points where anharmonic properties are calculated",
    )
    parser.add_argument(
        "--grg",
        "--generalized-regular-grid",
        dest="use_grg",
        action="store_true",
        default=None,
        help="Use generalized regular grid.",
    )
    # REMOVE-AT-V5
    parser.add_argument(
        "--gruneisen",
        dest="is_gruneisen",
        action="store_true",
        default=None,
        help=(
            "Calculate phonon Gruneisen parameter. Deprecated and will be removed "
            "in v5.0."
        ),
    )
    # REMOVE-AT-V5
    parser.add_argument(
        "--gv-delta-q",
        dest="gv_delta_q",
        type=float,
        default=None,
        help=(
            "Delta-q distance for finite-difference group velocity. "
            "Unset (default) uses the analytical derivative; set 1e-5 to "
            "reproduce phono3py v4.0.x behavior with NAC. Deprecated and will be "
            "removed in v5.0."
        ),
    )
    # REMOVE-AT-V5
    parser.add_argument(
        "--ion-clamped",
        dest="ion_clamped",
        action="store_true",
        default=None,
        help=(
            "Atoms are clamped under applied strain in Gruneisen parameter "
            "calculation. Deprecated and will be removed in v5.0."
        ),
    )
    parser.add_argument(
        "--ise",
        dest="is_imag_self_energy",
        action="store_true",
        default=None,
        help="Calculate imaginary part of self energy",
    )
    parser.add_argument(
        "--isotope",
        dest="is_isotope",
        action="store_true",
        default=None,
        help="Isotope scattering lifetime",
    )
    parser.add_argument(
        "--isotope-two-sided-weights",
        dest="use_isotope_two_sided_weights",
        action=argparse.BooleanOptionalAction,
        default=None,
        help=(
            "Tetrahedron weights of isotope scattering are the mean of those "
            "at the frequency points shifted by -1e-12 and +1e-12 THz, so "
            "that they do not depend on rounding errors of the frequencies "
            "(default: off)"
        ),
    )
    parser.add_argument(
        "--jdos",
        dest="is_joint_dos",
        action="store_true",
        default=None,
        help="Calculate joint density of states",
    )
    parser.add_argument(
        "--lbte",
        dest="is_lbte",
        action="store_true",
        default=None,
        help="Calculate thermal conductivity LBTE with Chaput's method",
    )
    parser.add_argument(
        "--mesh",
        nargs="+",
        dest="mesh_numbers",
        default=None,
        help="Mesh numbers",
    )
    parser.add_argument(
        "--mlp-params",
        dest="mlp_params",
        default=None,
        help=(
            "Parameters for machine learning potentials as comma separated "
            "string with the style of key = values"
        ),
    )
    parser.add_argument(
        "--mv",
        "--mass-variances",
        nargs="+",
        dest="mass_variances",
        default=None,
        help="Mass variance parameters for isotope scattering",
    )
    parser.add_argument(
        "--nac-method",
        dest="nac_method",
        default=None,
        help="Non-analytical term correction method: Gonze (default) or Wang",
    )
    parser.add_argument(
        "--no-fc-symmetry",
        "--no-sym-fc",
        dest="fc_symmetry",
        action="store_false",
        default=None,
        help="Do not symmetrize force constants",
    )
    parser.add_argument(
        "--no-read-fc2",
        dest="read_fc2",
        action="store_false",
        default=None,
        help="Read second order force constants",
    )
    parser.add_argument(
        "--no-read-fc3",
        dest="read_fc3",
        action="store_false",
        default=None,
        help="Read third order force constants",
    )
    parser.add_argument(
        "--noks",
        "--no-kappa-stars",
        dest="kappa_star",
        action="store_false",
        default=None,
        help="Deactivate summation of partial kappa at q-stars",
    )
    parser.add_argument(
        "--nomeshsym",
        dest="is_nomeshsym",
        action="store_true",
        default=None,
        help="No symmetrization of triplets is made.",
    )
    parser.add_argument(
        "--nonac",
        dest="is_nac",
        action="store_false",
        default=None,
        help="Non-analytical term correction",
    )
    parser.add_argument(
        "--nu",
        dest="is_N_U",
        action="store_true",
        default=None,
        help="Split Gamma into Normal and Umklapp processes",
    )
    parser.add_argument(
        "--num-freq-points",
        dest="num_frequency_points",
        type=int,
        default=None,
        help="Number of sampling points for spectrum",
    )
    parser.add_argument(
        "--num-points-in-batch",
        dest="num_points_in_batch",
        type=int,
        default=None,
        help=(
            "Number of frequency points in a batch for the frequency "
            "sampling modes of imag-self-energy calculation"
        ),
    )
    parser.add_argument(
        "-o",
        dest="output_yaml_filename",
        default=None,
        help="Output yaml filename instead of default filename of phono3py.yaml",
    )
    parser.add_argument(
        "--pinv-cutoff",
        dest="pinv_cutoff",
        type=float,
        default=None,
        help="Cutoff frequency (THz) for pseudo inversion of collision matrix",
    )
    parser.add_argument(
        "--pinv-solver",
        dest="pinv_solver",
        type=int,
        default=None,
        help="Switch of LBTE pinv solver",
    )
    parser.add_argument(
        "--pinv-method",
        dest="pinv_method",
        type=int,
        default=None,
        help="Switch of LBTE pinv method",
    )
    parser.add_argument(
        "--pp-unit-conversion",
        dest="pp_unit_conversion",
        type=float,
        default=None,
        help="Conversion factor for ph-ph interaction",
    )
    parser.add_argument(
        "--pypolymlp",
        dest="use_pypolymlp",
        action="store_true",
        default=None,
        help="Use pypolymlp and symfc for generating force constants",
    )
    # REMOVE-AT-V5
    parser.add_argument(
        "--qpoints",
        nargs="+",
        dest="qpoints",
        default=None,
        help=(
            "Calculate Gruneisen parameter at specified q-points. Deprecated and "
            "will be removed in v5.0."
        ),
    )
    parser.add_argument(
        "--q-direction",
        nargs="+",
        dest="nac_q_direction",
        default=None,
        help="q-vector direction at q->0 for non-analytical term correction",
    )
    parser.add_argument(
        "--read-collision",
        dest="read_collision",
        default=None,
        help="Read collision matrix and Gammas from files",
    )
    parser.add_argument(
        "--read-elph",
        dest="read_elph",
        type=int,
        default=None,
        help="An index (e.g., 1, 2, ...) to read Gammas of el-ph interaction from file",
    )
    parser.add_argument(
        "--read-gamma",
        dest="read_gamma",
        action="store_true",
        default=None,
        help="Read Gammas from files",
    )
    parser.add_argument(
        "--read-phonon",
        dest="read_phonon",
        action="store_true",
        default=None,
        help="Read phonons from files",
    )
    parser.add_argument(
        "--read-pp",
        dest="read_pp",
        action="store_true",
        default=None,
        help="Read phonon-phonon interaction strength",
    )
    parser.add_argument(
        "--reducible-colmat",
        dest="is_reducible_collision_matrix",
        action="store_true",
        default=None,
        help="Solve reducible collision matrix",
    )
    parser.add_argument(
        "--relax-atomic-positions",
        dest="relax_atomic_positions",
        action="store_true",
        default=None,
        help="Relax atomic positions using polynomial MLPs",
    )
    parser.add_argument(
        "--rse",
        dest="is_real_self_energy",
        action="store_true",
        default=None,
        help="Calculate real part of self energy",
    )
    # REMOVE-AT-V5
    parser.add_argument(
        "--rust",
        dest="use_rust",
        action="store_true",
        default=None,
        help=(
            "Deprecated no-op that will be removed in v5.0. The Rust backend "
            "(phonors) is the default in phono3py v4."
        ),
    )
    # REMOVE-AT-V5
    parser.add_argument(
        "--legacy-backend",
        dest="use_legacy_backend",
        action="store_true",
        default=None,
        help=(
            "Use the legacy C-extension backend instead of the default Rust "
            "backend. Deprecated and will be removed in v5.0."
        ),
    )
    parser.add_argument(
        "--scattering-event-class",
        dest="scattering_event_class",
        type=int,
        default=None,
        help=("Scattering event class 1 or 2 to draw imaginary part of self energy"),
    )
    parser.add_argument(
        "--sigma",
        nargs="+",
        dest="sigma",
        default=None,
        help=(
            "A sigma value or multiple sigma values (separated by space) "
            "for smearing function"
        ),
    )
    parser.add_argument(
        "--sigma-cutoff",
        dest="sigma_cutoff_width",
        type=float,
        default=None,
        help="Cutoff width of smearing function (ratio to sigma value)",
    )
    parser.add_argument(
        "--symfc",
        dest="use_symfc",
        action="store_true",
        default=None,
        help="Use symfc for generating force constants",
    )
    parser.add_argument(
        "--symfc-memshow",
        dest="show_symfc_memory_usage",
        action="store_true",
        default=None,
        help="Show symfc memory usage with respect to cutoff distance",
    )
    parser.add_argument(
        "--symfc-projector",
        dest="use_symfc_projector",
        action="store_true",
        default=None,
        help="Symmetrize force constants by symfc projector",
    )
    parser.add_argument(
        "--symfc-memsize",
        dest="symfc_memory_size",
        type=float,
        default=None,
        help="Memory size to estimate cutoff pair distance (GB)",
    )
    parser.add_argument(
        "--spf",
        dest="is_spectral_function",
        action="store_true",
        default=None,
        help="Calculate spectral function",
    )
    parser.add_argument(
        "--stp",
        "--show-num-triplets",
        dest="show_num_triplets",
        action="store_true",
        default=None,
        help=(
            "Show reduced number of triplets to be calculated at specified grid points"
        ),
    )
    parser.add_argument(
        "--sym-fc3q",
        dest="is_symmetrize_fc3_q",
        action="store_true",
        default=None,
        help="Symmetrize fc3 in reciprocal space by index exchange",
    )
    parser.add_argument(
        "--exclude-gamma-acoustic",
        dest="exclude_gamma_acoustic",
        action=argparse.BooleanOptionalAction,
        default=None,
        help=(
            "Set the frequencies of the three acoustic modes at Gamma to zero "
            "(default: off)"
        ),
    )
    parser.add_argument(
        "--symmetrize-tetrahedra",
        dest="symmetrize_tetrahedra",
        action=argparse.BooleanOptionalAction,
        default=None,
        help=(
            "Average the tetrahedron weights over the point group, so that "
            "symmetrically equivalent q-points get equal weights (default: off)"
        ),
    )
    parser.add_argument(
        "--average-degenerate-weights",
        dest="average_degenerate_weights",
        action=argparse.BooleanOptionalAction,
        default=None,
        help=(
            "Average the tetrahedron weights over degenerate bands, so that "
            "the results do not depend on the choice of degenerate "
            "eigenvectors (default: off)"
        ),
    )
    parser.add_argument(
        "--thm",
        "--tetrahedron-method",
        dest="is_tetrahedron_method",
        action="store_true",
        default=None,
        help="Use tetrahedron method.",
    )
    parser.add_argument(
        "--tmax",
        dest="tmax",
        default=None,
        help="Maximum calculated temperature",
    )
    parser.add_argument(
        "--tmin",
        dest="tmin",
        default=None,
        help="Minimum calculated temperature",
    )
    parser.add_argument(
        "--tt",
        "--transport-type",
        dest="transport_type",
        default=None,
        help=("Transport type of thermal conductivity calculation"),
    )
    parser.add_argument(
        "--degenerate-intraband",
        dest="degenerate_intraband",
        default=None,
        help=(
            "Experimental. Intra-band part at sets of degenerate bands with "
            "--tt NJC23 or IBDB19 in RTA: n0 (default), direction-mean or "
            "intra-set"
        ),
    )
    parser.add_argument(
        "--ts",
        "--temperature",
        nargs="+",
        dest="temperatures",
        default=None,
        help="Temperatures for damping functions",
    )
    parser.add_argument(
        "--tstep",
        dest="tstep",
        default=None,
        help="Calculated temperature step",
    )
    parser.add_argument(
        "--uplo",
        dest="lapack_zheev_uplo",
        default=None,
        help="Lapack zheev UPLO for phonon solver (default: L)",
    )
    parser.add_argument(
        "--v2",
        dest="is_fc3_r0_average",
        action="store_false",
        default=None,
        help="Disable taking average in fc3-r2q transformation around three atoms",
    )
    parser.add_argument(
        "--v5",
        dest="v5",
        action="store_true",
        default=None,
        help=(
            "Turn on the options that will be on by default in v5.0, which "
            "are listed in the documentation of --v5. Each of these options "
            "given explicitly takes precedence"
        ),
    )
    parser.add_argument(
        "--wgp",
        "--write-grid-points",
        dest="write_grid_points",
        action="store_true",
        default=None,
        help=(
            "Write grid address of irreducible grid points for specified "
            "mesh numbers to ir_grid_address.yaml"
        ),
    )
    parser.add_argument(
        "--write-collision",
        dest="write_collision",
        action="store_true",
        default=None,
        help="Write collision matrix and Gammas to files",
    )
    parser.add_argument(
        "--write-gamma",
        dest="write_gamma",
        action="store_true",
        default=None,
        help="Write imag-part of self energy to files",
    )
    parser.add_argument(
        "--write-gamma-detail",
        "--write_detailed_gamma",
        dest="write_gamma_detail",
        action="store_true",
        default=None,
        help="Write out detailed imag-part of self energy",
    )
    parser.add_argument(
        "--write-phonon",
        dest="write_phonon",
        action="store_true",
        default=None,
        help="Write all phonons on grid points to files",
    )
    parser.add_argument(
        "--write-pp",
        dest="write_pp",
        action="store_true",
        default=None,
        help="Write phonon-phonon interaction strength",
    )
    parser.add_argument(
        "--write-lbte-solution",
        dest="write_LBTE_solution",
        action="store_true",
        default=None,
        help="Write direct solution of LBTE to hdf5 files",
    )


class _MigratedToInitAction(argparse.Action):
    """Reject setup-only flags that moved to 'phono3py-init' in v4."""

    def __call__(self, parser, namespace, values, option_string=None):
        parser.exit(
            2,
            f"phono3py: error: '{option_string}' is a setup operation that "
            "moved to 'phono3py-init' in v4.\n"
            "Replace 'phono3py' with 'phono3py-init' in your command.\n"
            "See https://phonopy.github.io/phono3py/migration-v4.html\n",
        )


def _make_removed_action(message: str, url: str | None = None) -> type[argparse.Action]:
    """Build an argparse Action that rejects a removed-in-v4 flag."""
    if url is None:
        url = "https://phonopy.github.io/phono3py/migration-v4.html"

    class _RemovedAction(argparse.Action):
        def __call__(self, parser, namespace, values, option_string=None):
            parser.exit(
                2,
                f"phono3py: error: {message}\nSee {url}\n",
            )

    return _RemovedAction


# Flags removed in phono3py v4. Mapping: option_strings -> (nargs, message, url).
# url is None to fall back to the generic migration page.
_REMOVED_OPTIONS: dict[tuple[str, ...], tuple[int | str, str, str | None]] = {
    ("--nac",): (
        0,
        "'--nac' was removed in phono3py v4. NAC is now enabled "
        "automatically when a BORN file is present or nac_params are "
        "stored in phono3py.yaml. Use '--nonac' to disable NAC.",
        None,
    ),
    ("--cfc", "--compact-fc"): (
        0,
        "'--cfc' / '--compact-fc' was removed in phono3py v4. Compact "
        "force constants are now the default. Use '--full-fc' to switch "
        "to the full-array layout.",
        None,
    ),
    ("--wigner",): (
        0,
        "'--wigner' was removed in phono3py v4. The Wigner transport "
        "equation solver is now provided as a separate plugin, "
        "'phono3py-wte' (https://github.com/MSimoncelli/phono3py-wte), "
        "invoked via '--tt wte'.",
        "https://phonopy.github.io/phono3py/wigner-solution.html",
    ),
}


def _reject_removed_options(parser: argparse.ArgumentParser) -> None:
    """Register removed-in-v4 flags so both parsers emit a friendly error."""
    for option_strings, (nargs, message, url) in _REMOVED_OPTIONS.items():
        kwargs: dict = {
            "action": _make_removed_action(message, url),
            "nargs": nargs,
            "help": argparse.SUPPRESS,
            "default": argparse.SUPPRESS,
        }
        if nargs == 0:
            kwargs["const"] = True
        parser.add_argument(*option_strings, **kwargs)


def _reject_init_options(parser: argparse.ArgumentParser) -> None:
    """Register setup-only flags so phono3py emits a migration error.

    Without this, argparse rejects unknown setup flags with a generic
    'unrecognized arguments' message and a long usage dump. ``-d`` and
    ``--rd`` are intentionally not included because they are also valid
    on the run parser (pypolymlp workflow); v3-style setup invocations
    are caught here via the companion ``--dim`` flag instead.

    """
    specs: list[tuple[tuple[str, ...], int | str]] = [
        (("-c", "--cell"), 1),
        (("--dim",), "+"),
        (("--dim-fc2",), "+"),
        (("--rd-fc2", "--random-displacements-fc2"), 1),
        (("--rd-auto-factor",), 1),
        (("--amplitude",), 1),
        (("--pm",), 0),
        (("--pm-fc2",), 0),
        (("--nodiag",), 0),
        (("--cutoff-pair", "--cutoff-pair-distance"), 1),
        (("--cf3", "--create-f3"), "+"),
        (("--cf3-file", "--create-f3-from-file"), 1),
        (("--cf2", "--create-f2"), "+"),
        (("--cfz", "--subtract-forces"), 1),
        (("--cfz-fc2", "--subtract-forces-fc2"), 1),
        (("--cfs", "--create-force-sets"), 0),
        (("--fs2f2", "--force-sets-to-forces-fc2"), 0),
    ]
    for option_strings, nargs in specs:
        kwargs: dict = {
            "action": _MigratedToInitAction,
            "nargs": nargs,
            "help": argparse.SUPPRESS,
            "default": argparse.SUPPRESS,
        }
        if nargs == 0:
            kwargs["const"] = True
        parser.add_argument(*option_strings, **kwargs)


def get_init_parser() -> tuple[argparse.ArgumentParser, list[str]]:
    """Return argument parser for the phono3py-init command."""
    deprecated = fix_deprecated_option_names(sys.argv)
    parser = argparse.ArgumentParser(
        description=(
            "phono3py-init: set up supercells, displacements, and "
            "FORCES_FC3 / FORCES_FC2 / FORCE_SETS files."
        ),
        formatter_class=_SortedHelpFormatter,
        allow_abbrev=False,
    )
    _add_shared_options(parser)
    _add_init_options(parser)
    _reject_removed_options(parser)
    parser.add_argument("filename", nargs="*", help="Phono3py configure file")
    return parser, deprecated


def get_run_parser() -> tuple[argparse.ArgumentParser, list[str]]:
    """Return argument parser for the phono3py command (phonon + thermal calc)."""
    deprecated = fix_deprecated_option_names(sys.argv)
    parser = argparse.ArgumentParser(
        description=(
            "phono3py: phonon and thermal-conductivity calculation from a "
            "phono3py.yaml-like file."
        ),
        formatter_class=_SortedHelpFormatter,
        allow_abbrev=False,
    )
    _add_shared_options(parser)
    _add_run_options(parser)
    _reject_init_options(parser)
    _reject_removed_options(parser)
    parser.add_argument("filename", nargs="*", help="phono3py.yaml like file")
    return parser, deprecated


def get_parser(
    load_phono3py_yaml: bool = False,
) -> tuple[argparse.ArgumentParser, list[str]]:
    """Return ArgumentParser instance for the requested command flavor.

    This is kept for backward compatibility. New code should call
    ``get_init_parser`` or ``get_run_parser`` directly.

    """
    if load_phono3py_yaml:
        return get_run_parser()
    return get_init_parser()


@dataclasses.dataclass
class Phono3pyMockArgs:
    """Mock args of ArgumentParser.

    Default values should be None to centralize them in Settings and
    Phono3pySettings classes.

    """

    average_degenerate_weights: bool | None = None
    band_indices: Sequence[str] | None = None
    cell_filename: str | os.PathLike | None = None
    conf_filename: str | os.PathLike | None = None
    create_forces_fc2: Sequence[str | os.PathLike] | None = None
    create_forces_fc3: Sequence[str | os.PathLike] | None = None
    create_forces_fc3_file: str | os.PathLike | None = None
    degenerate_intraband: str | None = None
    exclude_gamma_acoustic: bool | None = None
    fc_calculator: str | None = None
    fc_calculator_options: str | None = None
    fc_symmetry: bool | None = None
    use_symfc_projector: bool | None = None
    filename: Sequence[str | os.PathLike] | None = None
    force_sets_mode: bool | None = None
    force_sets_to_forces_fc2_mode: bool | None = None
    grid_points: Sequence[str] | None = None
    input_filename: None = None
    input_output_filename: None = None
    log_level: int | None = None
    is_bterta: bool | None = None
    is_displacement: bool | None = None
    is_fc3_r0_average: bool | None = None
    is_full_fc: bool | None = None
    is_isotope: bool | None = None
    use_isotope_two_sided_weights: bool | None = None
    is_N_U: bool | None = None
    is_lbte: bool | None = None
    mesh_numbers: Sequence[str] | None = None
    mlp_params: str | None = None
    phonon_supercell_dimension: Sequence[str] | None = None
    rd_number_estimation_factor: float | None = None
    read_elph: bool | None = None
    read_gamma: bool | None = None
    output_filename: None = None
    output_yaml_filename: str | os.PathLike | None = None
    random_displacements: int | str | None = None
    save_params: bool | None = None
    show_num_triplets: bool | None = None
    supercell_dimension: Sequence[str] | None = None
    symmetrize_tetrahedra: bool | None = None
    temperatures: Sequence[str] | None = None
    transport_type: str | None = None
    use_pypolymlp: bool | None = None
    use_rust: bool | None = None  # REMOVE-AT-V5
    use_legacy_backend: bool | None = None
    v5: bool | None = None
    write_collision: bool | None = None
    write_gamma: bool | None = None
    write_gamma_detail: bool | None = None
    write_grid_points: bool | None = None
    write_phonon: bool | None = None
