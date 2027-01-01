# SPDX-License-Identifier: BSD-3-Clause
"""Phono3py command option and conf file parser."""

from __future__ import annotations

import argparse
import os
from typing import Literal

import numpy as np
from numpy.typing import NDArray
from phonopy.cui.settings import ConfParser, Settings, fracval

# REMOVE-AT-V6
# Conf keys turned on by V5 = .TRUE. (--v5) unless given explicitly.
V5_DEFAULT_KEYS = (
    "exclude_gamma_acoustic",
    "symmetry_adapted",
    "average_degenerate_weights",
    "isotope_two_sided_weights",
)


class Phono3pySettings(Settings):
    """Setting parameter container."""

    def __init__(self, load_phono3py_yaml: bool = False) -> None:
        """Init method."""
        super().__init__(load_phonopy_yaml=load_phono3py_yaml)
        self.boundary_mfp: float = (
            1.0e6  # In micrometer. Value is for avoiding divergence.
        )
        self.constant_averaged_pp_interaction: float | None = None
        self.create_forces_fc2: list[str] | None = None
        self.create_forces_fc3: list[str] | None = None
        self.create_forces_fc3_file: str | os.PathLike | None = None
        self.cutoff_fc3_distance: float | None = None
        self.cutoff_pair_distance: float | None = None
        self.grid_addresses: NDArray[np.int64] | None = None
        self.grid_points: NDArray[np.int64] | None = None
        self.grid_matrix: NDArray[np.int64] | None = None
        self.ion_clamped: bool = False  # REMOVE-AT-V5
        self.is_bterta: bool = False
        self.is_compact_fc: bool = True
        self.is_fc3_r0_average: bool = True
        self.is_full_pp: bool = False
        self.is_gruneisen: bool = False  # REMOVE-AT-V5
        self.is_imag_self_energy: bool = False
        self.is_isotope: bool = False
        self.use_isotope_two_sided_weights: bool = False
        self.is_joint_dos: bool = False
        self.is_kappa_star: bool = True
        self.is_lbte: bool = False
        self.is_N_U: bool = False
        self.is_plusminus_displacement_fc2: bool | Literal["auto"] = "auto"
        self.is_real_self_energy: bool = False
        self.is_reducible_collision_matrix: bool = False
        self.is_spectral_function: bool = False
        self.is_symmetrize_fc2: bool = False
        self.is_symmetrize_fc3_q: bool = False  # REMOVE-AT-V5
        self.is_symmetrize_fc3_r: bool = False
        self.symmetrize_tetrahedra: bool = False
        self.average_degenerate_weights: bool = False
        self.is_tetrahedron_method: bool = False
        self.lapack_zheev_uplo: Literal["L", "U"] | None = None  # REMOVE-AT-V5
        self.mass_variances: list[float] | None = None
        self.max_freepath: float | None = None
        self.num_points_in_batch: int | None = None
        self.read_collision: str | list[int] | None = None
        self.read_fc2: bool = load_phono3py_yaml
        self.read_fc3: bool = load_phono3py_yaml
        self.read_elph: int | None = None
        self.read_gamma: bool = False
        self.read_phonon: bool = False
        self.read_pp: bool = False
        self.output_yaml_filename: str | os.PathLike | None = None
        self.phonon_supercell_matrix: NDArray[np.int64] | None = None
        self.pinv_cutoff: float | None = None
        self.pinv_solver: int = 0
        self.pinv_method: int = 0
        self.pp_conversion_factor: float | None = None
        self.random_displacements_fc2: int | Literal["auto"] | None = None
        self.scattering_event_class: int | None = None  # scattering event class 1 or 2
        self.sigma_cutoff_width: float | None = None
        self.show_symfc_memory_usage: bool = False
        self.use_symfc_projector: bool = False
        self.symfc_memory_size: float | None = None
        self.subtract_forces: str | None = None
        self.subtract_forces_fc2: str | None = None
        self.temperatures: list[float] | None = None
        self.transport_type: str | None = None
        self.degenerate_intraband: str = "n0"
        self.use_ave_pp: bool = False
        self.use_grg: bool = False
        self.use_legacy_backend: bool = False
        self.write_collision: bool = False
        self.write_gamma_detail: bool = False
        self.write_gamma: bool = False
        self.write_phonon: bool = False
        self.write_pp: bool = False
        self.write_LBTE_solution: bool = False


class Phono3pyConfParser(ConfParser[Phono3pySettings]):
    """Phonopy conf parser.

    Attributes
    ----------
    settings : Phono3pySettings
        Phono3py settings container.
    confs : dict
        Dictionary of settings read from conf file or command options.

    """

    def __init__(
        self,
        filename: str | os.PathLike | None = None,
        args: argparse.Namespace | None = None,
        load_phono3py_yaml: bool = False,
    ) -> None:
        """Init method."""
        super().__init__()
        if filename is not None:
            self._read_file(filename)
        if args is not None:
            self._read_options(args)
        self._set_v5_defaults()  # REMOVE-AT-V6
        self._parse_conf()
        self.settings = Phono3pySettings(load_phono3py_yaml=load_phono3py_yaml)
        self._set_settings(self.settings)

    # CHANGE-AT-V5: only print a warning that V5 and --v5 have no effect.
    # REMOVE-AT-V6: delete this method.
    def _set_v5_defaults(self) -> None:
        """Turn on the options that will be on by default in v5.0.

        With V5 = .TRUE. in the conf file or --v5, the conf keys in
        V5_DEFAULT_KEYS are set to .TRUE. unless they are given in the conf
        file or by command options, which take precedence.

        """
        if self._confs.get("v5", "").lower() != ".true.":
            return
        for key in V5_DEFAULT_KEYS:
            self._confs.setdefault(key, ".true.")

    def _read_options(self, args: argparse.Namespace) -> None:
        super()._read_options(args)  # store data in self._confs
        arg_list = vars(args)
        if "phonon_supercell_dimension" in arg_list:
            phonon_supercell_dimension = args.phonon_supercell_dimension
            if phonon_supercell_dimension is not None:
                self._confs["phonon_supercell_dimension"] = " ".join(
                    phonon_supercell_dimension
                )

        if "boundary_mfp" in arg_list:
            if args.boundary_mfp is not None:
                self._confs["boundary_mfp"] = args.boundary_mfp

        if "const_ave_pp" in arg_list:
            const_ave_pp = args.const_ave_pp
            if const_ave_pp is not None:
                self._confs["const_ave_pp"] = const_ave_pp

        if "create_forces_fc2" in arg_list:
            if args.create_forces_fc2:
                self._confs["create_forces_fc2"] = args.create_forces_fc2

        if "create_forces_fc3" in arg_list:
            if args.create_forces_fc3:
                self._confs["create_forces_fc3"] = args.create_forces_fc3

        if "create_forces_fc3_file" in arg_list:
            if args.create_forces_fc3_file:
                cfc3_file = args.create_forces_fc3_file
                self._confs["create_forces_fc3_file"] = cfc3_file

        if "cutoff_fc3_distance" in arg_list:
            cutoff_fc3 = args.cutoff_fc3_distance
            if cutoff_fc3 is not None:
                self._confs["cutoff_fc3_distance"] = cutoff_fc3

        if "cutoff_pair_distance" in arg_list:
            cutoff_pair = args.cutoff_pair_distance
            if cutoff_pair is not None:
                self._confs["cutoff_pair_distance"] = cutoff_pair

        if "grid_addresses" in arg_list:
            grid_adrs = args.grid_addresses
            if grid_adrs is not None:
                self._confs["grid_addresses"] = " ".join(grid_adrs)

        if "grid_points" in arg_list:
            if args.grid_points is not None:
                self._confs["grid_points"] = " ".join(args.grid_points)

        if "grid_matrix" in arg_list:
            if args.grid_matrix is not None:
                self._confs["grid_matrix"] = " ".join(args.grid_matrix)

        # REMOVE-AT-V5
        if "ion_clamped" in arg_list:
            if args.ion_clamped:
                self._confs["ion_clamped"] = ".true."
            elif args.ion_clamped is False:
                self._confs["ion_clamped"] = ".false."

        if "is_bterta" in arg_list:
            if args.is_bterta:
                self._confs["bterta"] = ".true."
            elif args.is_bterta is False:
                self._confs["bterta"] = ".false."

        if "is_full_fc" in arg_list:
            if args.is_full_fc:
                self._confs["full_force_constants"] = ".true."

        # REMOVE-AT-V5
        if "is_gruneisen" in arg_list:
            if args.is_gruneisen:
                self._confs["gruneisen"] = ".true."
            elif args.is_gruneisen is False:
                self._confs["gruneisen"] = ".false."

        if "is_fc3_r0_average" in arg_list:
            if args.is_fc3_r0_average:
                self._confs["fc3_r0_average"] = ".true."
            elif args.is_fc3_r0_average is False:
                self._confs["fc3_r0_average"] = ".false."

        if "is_full_pp" in arg_list:
            if args.is_full_pp:
                self._confs["full_pp"] = ".true."
            elif args.is_full_pp is False:
                self._confs["full_pp"] = ".false."

        if "is_imag_self_energy" in arg_list:
            if args.is_imag_self_energy:
                self._confs["imag_self_energy"] = ".true."
            elif args.is_imag_self_energy is False:
                self._confs["imag_self_energy"] = ".false."

        if "is_isotope" in arg_list:
            if args.is_isotope:
                self._confs["isotope"] = ".true."
            elif args.is_isotope is False:
                self._confs["isotope"] = ".false."

        if "use_isotope_two_sided_weights" in arg_list:
            if args.use_isotope_two_sided_weights:
                self._confs["isotope_two_sided_weights"] = ".true."
            elif args.use_isotope_two_sided_weights is False:
                self._confs["isotope_two_sided_weights"] = ".false."

        if "v5" in arg_list:  # REMOVE-AT-V6
            if args.v5:
                self._confs["v5"] = ".true."

        if "is_joint_dos" in arg_list:
            if args.is_joint_dos:
                self._confs["joint_dos"] = ".true."
            elif args.is_joint_dos is False:
                self._confs["joint_dos"] = ".false."

        if "kappa_star" in arg_list:
            if args.kappa_star:
                self._confs["kappa_star"] = ".true."
            elif args.kappa_star is False:
                self._confs["kappa_star"] = ".false."

        if "is_lbte" in arg_list:
            if args.is_lbte:
                self._confs["lbte"] = ".true."
            elif args.is_lbte is False:
                self._confs["lbte"] = ".false."

        if "is_N_U" in arg_list:
            if args.is_N_U:
                self._confs["N_U"] = ".true."
            elif args.is_N_U is False:
                self._confs["N_U"] = ".false."

        if "is_plusminus_displacements_fc2" in arg_list:
            if args.is_plusminus_displacements_fc2:
                self._confs["pm_fc2"] = ".true."
            elif args.is_plusminus_displacements_fc2 is False:
                self._confs["pm_fc2"] = ".false."

        if "is_real_self_energy" in arg_list:
            if args.is_real_self_energy:
                self._confs["real_self_energy"] = ".true."
            elif args.is_real_self_energy is False:
                self._confs["real_self_energy"] = ".false."

        if "is_reducible_collision_matrix" in arg_list:
            if args.is_reducible_collision_matrix:
                self._confs["reducible_collision_matrix"] = ".true."
            elif args.is_reducible_collision_matrix is False:
                self._confs["reducible_collision_matrix"] = ".false."

        if "is_spectral_function" in arg_list:
            if args.is_spectral_function:
                self._confs["spectral_function"] = ".true."
            elif args.is_spectral_function is False:
                self._confs["spectral_function"] = ".false."

        if "is_symmetrize_fc2" in arg_list:
            if args.is_symmetrize_fc2:
                self._confs["symmetrize_fc2"] = ".true."
            elif args.is_symmetrize_fc2 is False:
                self._confs["symmetrize_fc2"] = ".false."

        # REMOVE-AT-V5
        if "is_symmetrize_fc3_q" in arg_list:
            if args.is_symmetrize_fc3_q:
                self._confs["symmetrize_fc3_q"] = ".true."
            elif args.is_symmetrize_fc3_q is False:
                self._confs["symmetrize_fc3_q"] = ".false."

        if "is_symmetrize_fc3_r" in arg_list:
            if args.is_symmetrize_fc3_r:
                self._confs["symmetrize_fc3_r"] = ".true."
            elif args.is_symmetrize_fc3_r is False:
                self._confs["symmetrize_fc3_r"] = ".false."

        if "symmetrize_tetrahedra" in arg_list:
            if args.symmetrize_tetrahedra:
                self._confs["symmetrize_tetrahedra"] = ".true."
            elif args.symmetrize_tetrahedra is False:
                self._confs["symmetrize_tetrahedra"] = ".false."

        if "average_degenerate_weights" in arg_list:
            if args.average_degenerate_weights:
                self._confs["average_degenerate_weights"] = ".true."
            elif args.average_degenerate_weights is False:
                self._confs["average_degenerate_weights"] = ".false."

        if "is_tetrahedron_method" in arg_list:
            if args.is_tetrahedron_method:
                self._confs["tetrahedron"] = ".true."
            elif args.is_tetrahedron_method is False:
                self._confs["tetrahedron"] = ".false."

        if "transport_type" in arg_list:
            if args.transport_type:
                self._confs["transport_type"] = args.transport_type

        if "degenerate_intraband" in arg_list:
            if args.degenerate_intraband:
                self._confs["degenerate_intraband"] = args.degenerate_intraband

        # REMOVE-AT-V5
        if "lapack_zheev_uplo" in arg_list:
            if args.lapack_zheev_uplo is not None:
                self._confs["lapack_zheev_uplo"] = args.lapack_zheev_uplo

        if "mass_variances" in arg_list:
            mass_variances = args.mass_variances
            if mass_variances is not None:
                self._confs["mass_variances"] = " ".join(mass_variances)

        if "max_freepath" in arg_list:
            if args.max_freepath is not None:
                self._confs["max_freepath"] = args.max_freepath

        if "num_points_in_batch" in arg_list:
            num_points_in_batch = args.num_points_in_batch
            if num_points_in_batch is not None:
                self._confs["num_points_in_batch"] = num_points_in_batch

        if "output_yaml_filename" in arg_list:
            if args.output_yaml_filename is not None:
                self._confs["output_yaml_filename"] = args.output_yaml_filename

        if "pinv_cutoff" in arg_list:
            if args.pinv_cutoff is not None:
                self._confs["pinv_cutoff"] = args.pinv_cutoff

        if "pinv_method" in arg_list:
            if args.pinv_method is not None:
                self._confs["pinv_method"] = args.pinv_method

        if "pinv_solver" in arg_list:
            if args.pinv_solver is not None:
                self._confs["pinv_solver"] = args.pinv_solver

        if "pp_conversion_factor" in arg_list:
            pp_conv_factor = args.pp_conversion_factor
            if pp_conv_factor is not None:
                self._confs["pp_conversion_factor"] = pp_conv_factor

        if "random_displacements_fc2" in arg_list:
            rd_fc2 = args.random_displacements_fc2
            if rd_fc2 is not None:
                self._confs["random_displacements_fc2"] = rd_fc2

        if "read_elph" in arg_list:
            if args.read_elph is not None:
                self._confs["read_elph"] = args.read_elph

        if "read_fc2" in arg_list:
            if args.read_fc2:
                self._confs["read_fc2"] = ".true."
            elif args.read_fc2 is False:
                self._confs["read_fc2"] = ".false."

        if "read_fc3" in arg_list:
            if args.read_fc3:
                self._confs["read_fc3"] = ".true."
            elif args.read_fc3 is False:
                self._confs["read_fc3"] = ".false."

        if "read_gamma" in arg_list:
            if args.read_gamma:
                self._confs["read_gamma"] = ".true."
            elif args.read_gamma is False:
                self._confs["read_gamma"] = ".false."

        if "read_phonon" in arg_list:
            if args.read_phonon:
                self._confs["read_phonon"] = ".true."
            elif args.read_phonon is False:
                self._confs["read_phonon"] = ".false."

        if "read_pp" in arg_list:
            if args.read_pp:
                self._confs["read_pp"] = ".true."
            elif args.read_pp is False:
                self._confs["read_pp"] = ".false."

        if "read_collision" in arg_list:
            if args.read_collision is not None:
                self._confs["read_collision"] = args.read_collision

        if "scattering_event_class" in arg_list:
            scatt_class = args.scattering_event_class
            if scatt_class is not None:
                self._confs["scattering_event_class"] = scatt_class

        if "sigma_cutoff_width" in arg_list:
            if args.sigma_cutoff_width is not None:
                self._confs["sigma_cutoff_width"] = args.sigma_cutoff_width

        if "show_symfc_memory_usage" in arg_list:
            if args.show_symfc_memory_usage:
                self._confs["show_symfc_memory_usage"] = ".true."
            elif args.show_symfc_memory_usage is False:
                self._confs["show_symfc_memory_usage"] = ".false."

        if "use_symfc_projector" in arg_list:
            if args.use_symfc_projector:
                self._confs["use_symfc_projector"] = ".true."
            elif args.use_symfc_projector is False:
                self._confs["use_symfc_projector"] = ".false."

        if "subtract_forces" in arg_list:
            if args.subtract_forces:
                self._confs["subtract_forces"] = args.subtract_forces

        if "subtract_forces_fc2" in arg_list:
            if args.subtract_forces_fc2:
                self._confs["subtract_forces_fc2"] = args.subtract_forces_fc2

        if "symfc_memory_size" in arg_list:
            if args.symfc_memory_size is not None:
                self._confs["symfc_memory_size"] = args.symfc_memory_size

        if "temperatures" in arg_list:
            if args.temperatures is not None:
                self._confs["temperatures"] = " ".join(args.temperatures)

        if "use_ave_pp" in arg_list:
            if args.use_ave_pp:
                self._confs["use_ave_pp"] = ".true."
            elif args.use_ave_pp is False:
                self._confs["use_ave_pp"] = ".false."

        if "use_grg" in arg_list:
            if args.use_grg:
                self._confs["use_grg"] = ".true."
            elif args.use_grg is False:
                self._confs["use_grg"] = ".false."

        if "use_legacy_backend" in arg_list:
            if args.use_legacy_backend:
                self._confs["use_legacy_backend"] = ".true."
            elif args.use_legacy_backend is False:
                self._confs["use_legacy_backend"] = ".false."

        if "write_gamma_detail" in arg_list:
            if args.write_gamma_detail:
                self._confs["write_gamma_detail"] = ".true."
            elif args.write_gamma_detail is False:
                self._confs["write_gamma_detail"] = ".false."

        if "write_gamma" in arg_list:
            if args.write_gamma:
                self._confs["write_gamma"] = ".true."
            elif args.write_gamma is False:
                self._confs["write_gamma"] = ".false."

        if "write_collision" in arg_list:
            if args.write_collision:
                self._confs["write_collision"] = ".true."
            elif args.write_collision is False:
                self._confs["write_collision"] = ".false."

        if "write_phonon" in arg_list:
            if args.write_phonon:
                self._confs["write_phonon"] = ".true."
            elif args.write_phonon is False:
                self._confs["write_phonon"] = ".false."

        if "write_pp" in arg_list:
            if args.write_pp:
                self._confs["write_pp"] = ".true."
            elif args.write_pp is False:
                self._confs["write_pp"] = ".false."

        if "write_LBTE_solution" in arg_list:
            if args.write_LBTE_solution:
                self._confs["write_LBTE_solution"] = ".true."
            elif args.write_LBTE_solution is False:
                self._confs["write_LBTE_solution"] = ".false."

    def _parse_conf(self) -> None:
        super()._parse_conf()
        confs = self._confs

        for conf_key in confs.keys():
            # Boolean
            if conf_key in (
                "read_fc2",
                "read_fc3",
                "read_gamma",
                "read_phonon",
                "read_pp",
                "use_ave_pp",
                "use_grg",
                "use_legacy_backend",
                "write_gamma_detail",
                "write_gamma",
                "write_collision",
                "write_phonon",
                "write_pp",
                "write_LBTE_solution",
                "full_pp",
                "ion_clamped",  # REMOVE-AT-V5
                "bterta",
                "compact_fc",  # REMOVE-AT-V5
                "full_force_constants",
                "fc3_r0_average",
                "real_self_energy",
                "gruneisen",  # REMOVE-AT-V5
                "imag_self_energy",
                "isotope",
                "isotope_two_sided_weights",
                "joint_dos",
                "lbte",
                "N_U",
                "spectral_function",
                "reducible_collision_matrix",
                "show_symfc_memory_usage",
                "use_symfc_projector",
                "symmetrize_fc2",
                "symmetrize_fc3_q",  # REMOVE-AT-V5
                "symmetrize_fc3_r",
                "symmetrize_tetrahedra",
                "average_degenerate_weights",
                "kappa_star",
            ):
                if confs[conf_key].lower() == ".true.":
                    self._set_parameter(conf_key, True)
                elif confs[conf_key].lower() == ".false.":
                    self._set_parameter(conf_key, False)

            # float
            if conf_key in (
                "boundary_mfp",
                "const_ave_pp",
                "cutoff_fc3_distance",
                "cutoff_pair_distance",
                "max_freepath",
                "pinv_cutoff",
                "pp_conversion_factor",
                "sigma_cutoff_width",
                "symfc_memory_size",
            ):
                self._set_parameter(conf_key, float(confs[conf_key]))

            # int
            if conf_key in (
                "read_elph",
                "pinv_method",
                "pinv_solver",
                "num_points_in_batch",
                "scattering_event_class",
            ):
                self._set_parameter(conf_key, int(confs[conf_key]))

            # string
            if conf_key in (
                "transport_type",
                "degenerate_intraband",
                "create_forces_fc3_file",
                "output_yaml_filename",
                "subtract_forces",
                "subtract_forces_fc2",
            ):
                self._set_parameter(conf_key, confs[conf_key])

            # specials
            if conf_key in ("create_forces_fc2", "create_forces_fc3"):
                if isinstance(confs[conf_key], str):
                    fnames = confs[conf_key].split()
                else:
                    fnames = confs[conf_key]
                self._set_parameter(conf_key, fnames)

            if conf_key == "phonon_supercell_dimension":
                matrix: list[int] = [
                    int(x) for x in confs["phonon_supercell_dimension"].split()
                ]
                if len(matrix) == 9:
                    _matrix = np.array(matrix, dtype="int64").reshape(3, 3)
                elif len(matrix) == 3:
                    _matrix = np.array(np.diag(matrix), dtype="int64", order="C")
                else:
                    self.setting_error(
                        "Number of elements of dim-fc2 has to be 3 or 9."
                    )

                if _matrix.shape == (3, 3):
                    if np.linalg.det(_matrix) < 1:
                        self.setting_error(
                            "Determinant of supercell matrix has " + "to be positive."
                        )
                    else:
                        self._set_parameter("phonon_supercell_dimension", _matrix)

            if conf_key == "grid_addresses":
                vals = [
                    int(x) for x in confs["grid_addresses"].replace(",", " ").split()
                ]
                if len(vals) % 3 == 0 and len(vals) > 0:
                    self._set_parameter(
                        "grid_addresses", np.array(vals, dtype="int64").reshape(-1, 3)
                    )
                else:
                    self.setting_error("Grid addresses are incorrectly set.")

            if conf_key == "grid_points":
                vals = [int(x) for x in confs["grid_points"].replace(",", " ").split()]
                self._set_parameter("grid_points", np.array(vals, dtype="int64"))

            if conf_key == "grid_matrix":
                vals = [int(x) for x in confs["grid_matrix"].replace(",", " ").split()]
                if len(vals) == 9:
                    self._set_parameter("grid_matrix", np.reshape(vals, (3, 3)))
                else:
                    self.setting_error("Grid matrix are incorrectly set.")

            # REMOVE-AT-V5
            if conf_key == "lapack_zheev_uplo":
                self._set_parameter(
                    "lapack_zheev_uplo", confs["lapack_zheev_uplo"].upper()
                )

            if conf_key == "mass_variances":
                vals = [fracval(x) for x in confs["mass_variances"].split()]
                if len(vals) < 1:
                    self.setting_error("Mass variance parameters are incorrectly set.")
                else:
                    self._set_parameter("mass_variances", vals)

            if conf_key == "read_collision":
                if confs["read_collision"] == "all":
                    self._set_parameter("read_collision", "all")
                else:
                    vals = [int(x) for x in confs["read_collision"].split()]
                    self._set_parameter("read_collision", vals)

            # For multiple T values.
            if conf_key == "temperatures":
                vals = [fracval(x) for x in confs["temperatures"].split()]
                if len(vals) < 1:
                    self.setting_error("Temperatures are incorrectly set.")
                else:
                    self._set_parameter("temperatures", vals)

            if conf_key == "random_displacements_fc2":
                rd = confs["random_displacements_fc2"]
                if rd.lower() == "auto":
                    self._set_parameter("random_displacements_fc2", "auto")
                else:
                    try:
                        self._set_parameter("random_displacements_fc2", int(rd))
                    except ValueError:
                        self.setting_error(f"{conf_key.upper()} is incorrectly set.")

            if conf_key == "pm_fc2":
                if confs["pm_fc2"].lower() == ".false.":
                    self._set_parameter("pm_fc2", False)
                elif confs["pm_fc2"].lower() == ".true.":
                    self._set_parameter("pm_fc2", True)

    def _set_settings(self, settings: Phono3pySettings) -> None:
        super()._set_settings(settings)
        params = self._parameters

        # Supercell dimension for fc2
        if "phonon_supercell_dimension" in params:
            settings.phonon_supercell_matrix = params["phonon_supercell_dimension"]

        # Boundary mean free path for thermal conductivity calculation
        if "boundary_mfp" in params:
            settings.boundary_mfp = params["boundary_mfp"]

        # Calculate thermal conductivity in BTE-RTA
        if "bterta" in params:
            settings.is_bterta = params["bterta"]

        # Choice of thermal conductivity type
        if "transport_type" in params:
            settings.transport_type = params["transport_type"]

        # Choice of intra-band part at sets of degenerate bands (experimental)
        if "degenerate_intraband" in params:
            settings.degenerate_intraband = params["degenerate_intraband"]

        # Compact force constants or full force constants
        # REMOVE-AT-V5: "compact_fc". "full_force_constants" takes precedence.
        if "compact_fc" in params:
            settings.is_compact_fc = params["compact_fc"]
        if "full_force_constants" in params:
            settings.is_compact_fc = not params["full_force_constants"]

        # Peierls type approximation for squared ph-ph interaction strength
        if "const_ave_pp" in params:
            settings.constant_averaged_pp_interaction = params["const_ave_pp"]

        # Trigger to create FORCES_FC2 and FORCES_FC3
        if "create_forces_fc2" in params:
            settings.create_forces_fc2 = params["create_forces_fc2"]

        if "create_forces_fc3" in params:
            settings.create_forces_fc3 = params["create_forces_fc3"]

        if "create_forces_fc3_file" in params:
            settings.create_forces_fc3_file = params["create_forces_fc3_file"]

        # Cutoff distance of third-order force constants. Elements where any
        # pair of atoms has larger distance than cut-off distance are set zero.
        if "cutoff_fc3_distance" in params:
            settings.cutoff_fc3_distance = params["cutoff_fc3_distance"]

        # Cutoff distance between pairs of displaced atoms used for supercell
        # creation with displacements and making third-order force constants
        if "cutoff_pair_distance" in params:
            settings.cutoff_pair_distance = params["cutoff_pair_distance"]

        # Grid addresses (sets of three integer values)
        if "grid_addresses" in params:
            settings.grid_addresses = params["grid_addresses"]

        # Grid points
        if "grid_points" in params:
            settings.grid_points = params["grid_points"]

        # Grid matrix
        if "grid_matrix" in params:
            settings.mesh_numbers = params["grid_matrix"]

        # REMOVE-AT-V5
        # Atoms are clamped under applied strain in Gruneisen parameter
        # calculation.
        if "ion_clamped" in params:
            settings.ion_clamped = params["ion_clamped"]

        # Take average in fc3-r2q transformation around three atoms
        if "fc3_r0_average" in params:
            settings.is_fc3_r0_average = params["fc3_r0_average"]

        # Calculate full ph-ph interaction strength for RTA conductivity
        if "full_pp" in params:
            settings.is_full_pp = params["full_pp"]

        # REMOVE-AT-V5
        # Calculate phonon-Gruneisen parameters
        if "gruneisen" in params:
            settings.is_gruneisen = params["gruneisen"]

        # Calculate imaginary part of self energy
        if "imag_self_energy" in params:
            settings.is_imag_self_energy = params["imag_self_energy"]

        # Calculate lifetime due to isotope scattering
        if "isotope" in params:
            settings.is_isotope = params["isotope"]

        # Tetrahedron weights of isotope scattering from both sides of vertices
        if "isotope_two_sided_weights" in params:
            settings.use_isotope_two_sided_weights = params["isotope_two_sided_weights"]

        # Calculate joint-DOS
        if "joint_dos" in params:
            settings.is_joint_dos = params["joint_dos"]

        # Sum partial kappa at q-stars
        if "kappa_star" in params:
            settings.is_kappa_star = params["kappa_star"]

        # REMOVE-AT-V5
        if "lapack_zheev_uplo" in params:
            settings.lapack_zheev_uplo = params["lapack_zheev_uplo"]

        # Calculate thermal conductivity in LBTE with Chaput's method
        if "lbte" in params:
            settings.is_lbte = params["lbte"]

        # Number of frequency points in a batch.
        if "num_points_in_batch" in params:
            settings.num_points_in_batch = params["num_points_in_batch"]

        # Calculate Normal and Umklapp processes
        if "N_U" in params:
            settings.is_N_U = params["N_U"]

        # Plus minus displacement for fc2
        if "pm_fc2" in params:
            settings.is_plusminus_displacement_fc2 = params["pm_fc2"]

        # Solve reducible collision matrix but not reduced matrix
        if "reducible_collision_matrix" in params:
            settings.is_reducible_collision_matrix = params[
                "reducible_collision_matrix"
            ]

        # Symmetrize fc2 by index exchange
        if "symmetrize_fc2" in params:
            settings.is_symmetrize_fc2 = params["symmetrize_fc2"]

        # REMOVE-AT-V5
        # Symmetrize phonon fc3 by index exchange
        if "symmetrize_fc3_q" in params:
            settings.is_symmetrize_fc3_q = params["symmetrize_fc3_q"]

        # Symmetrize fc3 by index exchange
        if "symmetrize_fc3_r" in params:
            settings.is_symmetrize_fc3_r = params["symmetrize_fc3_r"]

        # Average tetrahedron weights over the point group
        if "symmetrize_tetrahedra" in params:
            settings.symmetrize_tetrahedra = params["symmetrize_tetrahedra"]

        # Average tetrahedron weights over degenerate bands
        if "average_degenerate_weights" in params:
            settings.average_degenerate_weights = params["average_degenerate_weights"]

        # Mass variance parameters
        if "mass_variances" in params:
            settings.mass_variances = params["mass_variances"]

        # Maximum mean free path
        if "max_freepath" in params:
            settings.max_freepath = params["max_freepath"]

        # Output yaml filename instead of default filename of phono3py.yaml.
        if "output_yaml_filename" in params:
            settings.output_yaml_filename = params["output_yaml_filename"]

        # Cutoff frequency for pseudo inversion of collision matrix
        if "pinv_cutoff" in params:
            settings.pinv_cutoff = params["pinv_cutoff"]

        # Switch for pseudo-inverse method either taking abs or not.
        if "pinv_method" in params:
            settings.pinv_method = params["pinv_method"]

        # Switch for pseudo-inverse solver
        if "pinv_solver" in params:
            settings.pinv_solver = params["pinv_solver"]

        # Ph-ph interaction unit conversion factor
        if "pp_conversion_factor" in params:
            settings.pp_conversion_factor = params["pp_conversion_factor"]

        # Random displacements for fc2
        if "random_displacements_fc2" in params:
            settings.random_displacements_fc2 = params["random_displacements_fc2"]

        # Calculate real_self_energys
        if "real_self_energy" in params:
            settings.is_real_self_energy = params["real_self_energy"]

        # Read collision matrix and gammas from hdf5
        if "read_collision" in params:
            settings.read_collision = params["read_collision"]

        # Read gammas of electron-phonon interaction from hdf5
        if "read_elph" in params:
            settings.read_elph = params["read_elph"]

        # Read fc2 from hdf5
        if "read_fc2" in params:
            settings.read_fc2 = params["read_fc2"]

        # Read fc3 from hdf5
        if "read_fc3" in params:
            settings.read_fc3 = params["read_fc3"]

        # Read gammas from hdf5
        if "read_gamma" in params:
            settings.read_gamma = params["read_gamma"]

        # Read phonons from hdf5
        if "read_phonon" in params:
            settings.read_phonon = params["read_phonon"]

        # Read ph-ph interaction strength from hdf5
        if "read_pp" in params:
            settings.read_pp = params["read_pp"]

        # Scattering event class 1 or 2
        if "scattering_event_class" in params:
            settings.scattering_event_class = params["scattering_event_class"]

        # Show symfc memory usage
        if "show_symfc_memory_usage" in params:
            settings.show_symfc_memory_usage = params["show_symfc_memory_usage"]

        # Use symfc projector for symmetrization
        if "use_symfc_projector" in params:
            settings.use_symfc_projector = params["use_symfc_projector"]

        # Cutoff width of smearing function (ratio to sigma value)
        if "sigma_cutoff_width" in params:
            settings.sigma_cutoff_width = params["sigma_cutoff_width"]

        # Calculate spectral_functions
        if "spectral_function" in params:
            settings.is_spectral_function = params["spectral_function"]

        # Subtract residual forces to create FORCES_FC2 and FORCES_FC3
        if "subtract_forces" in params:
            settings.subtract_forces = params["subtract_forces"]

        # Subtract residual forces to create FORCES_FC2
        if "subtract_forces_fc2" in params:
            settings.subtract_forces_fc2 = params["subtract_forces_fc2"]

        if "symfc_memory_size" in params:
            settings.symfc_memory_size = params["symfc_memory_size"]

        # Temperatures for scatterings
        if "temperatures" in params:
            settings.temperatures = params["temperatures"]

        # Use averaged ph-ph interaction
        if "use_ave_pp" in params:
            settings.use_ave_pp = params["use_ave_pp"]

        # Use generalized regular grid
        if "use_grg" in params:
            settings.use_grg = params["use_grg"]

        # Opt back into the legacy C-extension backend
        if "use_legacy_backend" in params:
            settings.use_legacy_backend = params["use_legacy_backend"]

        # Write detailed imag-part of self energy to hdf5
        if "write_gamma_detail" in params:
            settings.write_gamma_detail = params["write_gamma_detail"]

        # Write imag-part of self energy to hdf5
        if "write_gamma" in params:
            settings.write_gamma = params["write_gamma"]

        # Write collision matrix and gammas to hdf5
        if "write_collision" in params:
            settings.write_collision = params["write_collision"]

        # Write all phonons on grid points to hdf5
        if "write_phonon" in params:
            settings.write_phonon = params["write_phonon"]

        # Write phonon-phonon interaction amplitudes to hdf5
        if "write_pp" in params:
            settings.write_pp = params["write_pp"]

        # Write direct solution of LBTE to hdf5 files
        if "write_LBTE_solution" in params:
            settings.write_LBTE_solution = params["write_LBTE_solution"]
