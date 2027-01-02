(changelog)=

# Change Log

## Unreleased

- Phono3py requires phonors 0.11.
- **The values in the `Phono3py` class are in Angstrom and eV for every
  calculator.** The calculator name selects the units of the files that are read
  by `phono3py.load` and written by `Phono3py.save`. Before,
  `Phono3py(unitcell, ..., calculator="qe")` followed by `save` accepted a unit
  cell in bohr. Now the file written in this way has wrong lengths. Use
  `phono3py.load(unitcell=unitcell, ..., calculator="qe")`, which converts the
  unit cell to Angstrom, or convert it before calling `Phono3py`. During v4,
  `Phono3py` gives a warning for the calculators whose units are not Angstrom
  and eV/Angstrom.
- Bug fix: For the same calculators (QE, Abinit, TURBOMOLE, WIEN2k and others),
  the file written by `Phono3py.save` after `phono3py.load` had values in
  Angstrom and eV, but the units of the calculator were written in it. Thermal
  conductivities calculated from such a file are wrong. **Create these files
  again from the original files.** The files written by the `phono3py-init` and
  `phono3py` commands are not affected.
- Bug fix: For the same calculators, `phono3py.load` used a wrong unit
  conversion factor of NAC when the factor was not given in the `BORN` file,
  `nac_params` or the yaml file. The `phono3py` command was not affected.
- Bug fix: For the calculators that use bohr, the distances between atoms in
  pairs of displacements were not converted to Angstrom in reading files, and
  the calculation from a `phono3py_params.yaml` file made with `--cutoff-pair`
  stopped with an error. `CUTOFF_PAIR_DISTANCE` in a configuration file of the
  `phono3py` command was taken as a value in bohr, and it is now in Angstrom.
- Bug fix: The supercell energies were not converted to eV in reading files. The
  energies of the polynomial machine learning potentials developed from them
  were wrong, while the forces were correct.
- Bug fix: `phono3py-kaccum --gv` gave wrong values when the crystal structure
  was read from a file in bohr.
- Bug fix: Pairs of displacements excluded by `--cutoff-pair` were not kept in
  yaml files with forces.

## Dec-26-2026: Version 4.16.0

- Phono3py requires phonopy 4.16.0 or later and phonors 0.10.
- Phono3py follows the change of the Gonze-Lee NAC in phonopy and phonors. The
  dipole-dipole interaction now includes the real-space sum of the Ewald method,
  and the phonon frequencies at symmetrically equivalent q-points agree within
  the rounding errors. The phonon frequencies can change slightly. The change is
  larger when the supercell is small for the size of the primitive cell.

## Dec-24-2026: Version 4.15.0

- Phono3py requires phonopy 4.15.0 or later and phonors 0.9.1 or later.
- New option {ref}`--symmetry-adapted <symmetry_adapted_option>`
  (`SYMMETRY_ADAPTED = .TRUE.`, `is_symmetry_adapted` in Python). The
  degenerate modes at each q-point are found from the symmetry of the q-point,
  not from the differences of the frequencies. It is off by default in v4, and
  it will be on by default in v5.0. {ref}`--v5 <v5_option>` turns it on.
- With {ref}`--exclude-gamma-acoustic <exclude_gamma_acoustic_option>`, and
  therefore with `--v5`, the default cutoff frequency is 0. It was 0.01 THz in
  the command and 0.0001 THz in Python. The results can change when a mode has
  a frequency between 0 and the previous default.
- Phonon frequencies with the Gonze-Lee NAC can change for some primitive cells
  whose basis vectors are not orthogonal, by a bug fix in phonopy 4.15.0.
- The `phono3py` and `phono3py-init` commands no longer accept abbreviated
  options. Before, `--sym-fc` was taken for `--sym-fc3q` without an error.
- The C extension is deprecated, and it will be removed in v5.0. This includes
  `lang="C"`, `--legacy-backend` and `USE_LEGACY_BACKEND`.
- The following options and tags are deprecated, and they will be removed in
  v5.0: `--gruneisen` with `--band`, `--band-points`, `--qpoints` and
  `--ion-clamped`, `--gv-delta-q`, `--uplo`, `--disp` (use `-d` or
  `--displacement`), `COMPACT_FC` (use `FULL_FORCE_CONSTANTS`) and `MP` (use
  `MESH`).
- The `nac_q_direction` attribute and the `run_phonon_solver_at_gamma` method
  of `Interaction` and `JointDos` are removed, and the functions in
  `phono3py.phonon.solver` have new parameters and return values. Many other
  methods and attributes are deprecated. The replacements are described in
  {ref}`migration_v5`.
- New property `Phono3py.phonons`, which solves the phonons on the grid if
  needed and returns the frequencies, eigenvectors and degenerate bands.
- Bug fix: Setting `Phono3py.masses` after `init_phph_interaction` gave wrong
  ph-ph interaction strengths.
- Bug fix: When `Phono3py.fc3` was replaced, the nonzero indices of the previous
  fc3 were still used, and elements of the new fc3 could be ignored.
- Bug fix: `Phono3py.set_translational_invariance` gave wrong values for compact
  force constants. It now raises an error for them.
- Bug fix: With `frequency_points_at_bands=True`, the detailed imaginary part of
  the self-energy was wrong with several sigmas.
- Bug fix: The detailed imaginary part of the self-energy at frequency points
  (`--ise` with `--write-gamma-detail`) failed without the C extension.
- Bug fix: `--rse` without `--sigma` failed when it wrote text files.
- Bug fix: `Phono3pyIsotope.run` failed when only some of the bands were
  selected.
- Bug fix: `COMPACT_FC` in a configuration file and `--cutoff-frequency 0` were
  ignored.

## Dec-6-2026: Version 4.14.0

- Phono3py requires phonopy 4.14.0 or later.
- New option `--degenerate-intraband` (`DEGENERATE_INTRABAND`), experimental,
  used with `--br` and `--tt njc23` or `--tt ibdb19`. It selects how the
  intra-band part of the thermal conductivity is formed at sets of degenerate
  bands: `n0` (default), `direction-mean` or `intra-set`. The total thermal
  conductivity does not depend on the choice. See {ref}`degenerate_intraband`.
- The heat capacity matrices of `--tt njc23` and `--tt ibdb19` evaluate
  $(n_{\mathbf{q}j} - n_{\mathbf{q}j'}) / (\omega_{\mathbf{q}j} - \omega_{\mathbf{q}j'})$
  in a form that keeps its precision when the two frequencies are close.

## Dec-1-2026: Version 4.13.0

- Phono3py requires phonopy 4.13.0 or later.
- New symfc option `penalty` of
  {ref}`--fc-calc-opt <fc_calculator_options_option>`. The least-squares fit
  of the force constants is solved by ridge regression with this value as the
  penalty. Its use is not encouraged in general, because the force constants
  then depend on its value.
- `Phono3py.produce_fc3` forwards only the options for fc3 (after `|`) of
  `fc_calculator_options`, as the command line does. Before, symfc ignored
  options containing `|` given there.

## Nov-30-2026: Version 4.12.0

- Phono3py requires phonopy 4.12.0 or later.
- phono3py is built as a pure Python package with setuptools, and PyPI has one
  wheel for all platforms. `pip install` no longer builds the C extension, and
  the environment variable `PHONO3PY_NO_C_EXT` is no longer used. The
  computationally heavy parts run in phonors, as before, and phonors is now a
  direct dependency of phono3py. The C extension is needed only for `lang="C"`
  and `--legacy-backend`. It is built by hand with CMake; see
  {ref}`install_c_extension`. Without the C extension, these options fall back
  to the Rust backend. To link LAPACKE, `-DBUILD_WITHOUT_LAPACKE=OFF` is given
  to CMake instead of the environment variable `BUILD_WITHOUT_LAPACKE=OFF`.
- New option {ref}`--isotope-two-sided-weights <isotope_two_sided_weights_option>`
  (`ISOTOPE_TWO_SIDED_WEIGHTS = .TRUE.`). The tetrahedron integration weights of
  the isotope scattering are the mean of those at the frequency of the mode
  shifted by -1e-12 and +1e-12 THz, so that they do not depend on the rounding
  errors of the frequencies at symmetrically equivalent grid points. It has no
  effect with `--sigma`. It is off by default in v4, and it will be on by
  default in v5.0.
- New option {ref}`--v5 <v5_option>` (`V5 = .TRUE.`). It turns on
  `--exclude-gamma-acoustic`, `--average-degenerate-weights` and
  `--isotope-two-sided-weights` unless they are given explicitly. These options
  will be on by default in v5.0.
- The experimental inter-band transport variant `smm19` (`--tt smm19`) is
  removed.

## Nov-21-2026: Version 4.11.0

- Phono3py requires phonopy 4.11.0 or later.
- Bug fix: With {ref}`--gp <gp_option>` and `--write-collision`, the collisions
  at all irreducible grid points were computed, and every collision file had
  those of the first grid point. Only the specified grid points are computed
  now, and the thermal conductivity is not computed. A grid point that is not
  irreducible is rejected.
- Bug fix: Boundary scattering ({ref}`--bmfp <boundary_mfp_option>`) was not
  included in the inter-band thermal conductivity with the direct solution.
- Bug fix: With the direct solution and an inter-band variant, `kappa` of
  `Phono3py.thermal_conductivity` was the intra-band part only. It is now the
  sum of the intra-band and inter-band parts, as with RTA.
- Bug fix: Without `--average-degenerate-weights`, the isotope scattering rates
  differed among degenerate bands with the tetrahedron method. They are averaged
  over degenerate bands now.
- `phono3py.phonon.velocity_matrix` is removed. `VelocityMatrix` is in
  `phonopy.phonon.velocity_matrix`.
- The inter-band part of the thermal conductivity of `--tt njc23`,
  `--tt ibdb19` and `--tt smm19` changed, because the velocity matrix is no
  longer averaged over the little group of the q-point. Instead, the products
  of its elements (`vm_by_vm`) are averaged over the little group. This item
  was missing from the release notes of version 4.11.0 and was added on
  Dec-4-2026.
- `read_collision_from_hdf5` is deprecated and will be removed in v5.0.
- `extra` of `VelocityResult`, `HeatCapacityResult`, `ScatteringResult` and
  `GridPointAggregates` is deprecated and will be removed in v5.0.

## Nov-6-2026: Version 4.10.0

- Phono3py requires phonopy 4.10.0 or later.
- The symfc projector uses the symmetry operations found by phono3py. Until this
  version, symfc searched the space group from the atomic positions and atomic
  numbers only, with its own tolerance. As a result, magnetic moments,
  `is_symmetry=False` and the value of `symprec` were ignored. The symmetrized
  force constants can change in calculations that use these settings. The symfc
  projector is used with `--symfc-projector`, with
  `use_symfc_projector=True` of `Phono3py.symmetrize_fc3` and
  `Phono3py.symmetrize_fc2`, and in `phono3py.load` unless `fc_calculator` is
  specified.
- `phono3py.phonon.func.bose_einstein` is removed. Use
  `phonopy.phonon.thermal_properties.bose_einstein_dist` instead.

## Nov-6-2026: Version 4.9.0

- Phono3py requires phonopy 4.9.0 or later.
- Python 3.10 is no longer supported. Python 3.11 or later is required.

## Oct-5-2026: Version 4.8.2

- Scattering rates are averaged over degenerate bands for band indices given
  by {ref}`--bi <bi_option>` in any order.

## Oct-4-2026: Version 4.8.1

- Fix the averaging over degenerate bands of the collision matrix with
  `--reducible-colmat`. The thermal conductivity now agrees better with that
  obtained with the default (symmetry-reduced) collision matrix.
- Scattering rates are averaged over a set of degenerate bands only when all the
  bands of the set are selected by {ref}`--bi <bi_option>`.

## Oct-3-2026: Version 4.8.0

- Phono3py requires phonopy 4.8.0 or later.
- New option {ref}`--average-degenerate-weights
  <average_degenerate_weights_option>` (`AVERAGE_DEGENERATE_WEIGHTS`). With it,
  the integration weights of the tetrahedron method are averaged over the
  degenerate modes at $\mathbf{q}'$ and at $\mathbf{q}''$, so that the results
  do not depend on the choice of the eigenvectors in the degenerate subspaces.
  It also applies to the isotope scattering, where the weights are averaged
  over the degenerate modes at $\mathbf{q}'$ and at the phonon mode of
  interest, and the scattering rates are averaged over the degenerate modes of
  the latter. In the API, it is the `average_degenerate_weights` parameter of
  `Phono3py.init_phph_interaction` and `Phono3pyIsotope`. The default is off,
  but the option is recommended for new calculations. It will be on by default
  in v5.0, see {ref}`migration_v5`.

## Sep-27-2026: Version 4.7.0

- Version 4.6 is skipped so that the minor version matches that of phonopy.
  Phono3py requires phonopy 4.7.0 or later.
- In the tetrahedron method, when a sampling frequency was exactly equal to the
  frequency at a vertex of a tetrahedron, the tetrahedron gave zero weight. It
  now gives the weight that the frequencies close to the vertex frequency give.
  This mainly changes isotope scattering, whose sampling frequencies are the
  phonon frequencies at the grid point itself. For the usual sampling mesh
  densities, the thermal conductivity changes only slightly. The fix is in
  phonors.
- New option {ref}`--symmetrize-tetrahedra <symmetrize_tetrahedra_option>`
  (`SYMMETRIZE_TETRAHEDRA`). With it, the integration weights of the
  tetrahedron method are averaged over the 24 tetrahedra rotated by all the
  point-group operations, so that symmetrically equivalent q-points get equal
  weights. In the API, it is the `symmetrize_tetrahedra` parameter of
  `Phono3py.init_phph_interaction`, `Phono3pyJointDos` and `Phono3pyIsotope`.
  The default is off.
- New option {ref}`--exclude-gamma-acoustic <exclude_gamma_acoustic_option>`
  (`EXCLUDE_GAMMA_ACOUSTIC`), which sets the frequencies of the three acoustic
  modes at the Gamma point to zero. In the API, it is the
  `exclude_gamma_acoustic` parameter of `Phono3py.init_phph_interaction`,
  `Phono3pyJointDos` and `Phono3pyIsotope`. The default is off.

## Sep-10-2026: Version 4.5.0

- Supercell file names keep a uniform number of digits when the number of
  displacements exceeds five digits, e.g. `POSCAR-000001`, ..., `POSCAR-100000`.
  Names are unchanged for up to 99999 displacements.
- `phono3py.load` accepts a file-pointer-like object as `phono3py_yaml`.

## Jul-18-2026: Version 4.4.0

- Maintenance release.

## Jul-03-2026: Version 4.3.3

- Release to create conda-forge package.

## Jul-02-2026: Version 4.3.2

- Added LAMMPS calculator interface with the Si-lammps-ace example and
  documentation.
- Improved the error message shown when reading FORCES_FC3 fails.

## Jun-28-2026: Version 4.3.1

- Release to create conda-forge package.

## Jun-28-2026: Version 4.3.0

- The Rust phonon solver now uses phonors batched diagonalization.

## Jun-21-2026: Version 4.2.0

- Requires phonopy>=4.2.0.
- Added the experimental inter-band transport variant `ibdb19`
  (`--tt ibdb19`), which evaluates the main-text Eq. (9) of Isaeva et al.
  (2019). A new documentation page describes the built-in inter-band transport
  options (`--tt njc23` / `ibdb19` / `smm19`). See {ref}`inter_band_transport`.

## May-26-2026: Version 4.1.0

- Requires phonopy>=4.1.0. Group-velocity calculation with Gonze-Lee
  non-analytical term correction now uses the analytical derivative of the
  dynamical matrix by default (provided by phonopy 4.1.0), instead of the
  former finite-difference scheme with an implicit dq=1e-5. Thermal
  conductivity results are essentially unchanged. The finite-difference path
  remains available via ``GV_DELTA_Q`` / ``--gv-delta-q``; set
  ``--gv-delta-q 1e-5`` to reproduce the previous behavior.

## May-18-2026: Version 4.0.1

- Fixed a bug introduced in 4.0.0 where the symfc projector was automatically
  applied when running `phono3py` with a phono3py yaml file and the traditional
  FC solver. The default is now traditional symmetrization, consistent with v3
  behaviour. Use `--symfc-projector` to opt in explicitly.
- Added `--symfc-projector` option to symmetrize force constants by the symfc
  projector. This applies when computing FCs from displacements and also when
  reading existing `fc3.hdf5` / `fc2.hdf5` files, in which case the
  symmetrized FCs are written back to the hdf5 files.

## May-16-2026: Version 4.0.0

Major breaking changes. See {ref}`migration_v4` for the upgrade guide.

- CLI split into `phono3py-init` (setup: displacements, FORCES_FC3 /
  FORCES_FC2 / FORCE_SETS file creation, `--cfs`, `--fs2f2`) and
  `phono3py` (phonon and thermal-conductivity calculation). `phono3py-load`
  is kept as a deprecated alias of `phono3py`. The `phono3py` argument
  parser now rejects setup flags (`--cf3`, `--cf3-file`, `--cf2`, `--cfs`,
  `--fs2f2`, `--rd-fc2`, `--dim`, `--dim-fc2`, `-c`, etc.) and points the
  user to `phono3py-init`.
- The default of `primitive_matrix` in `Phono3py(...)` /
  `phono3py.load(...)` and of `--pa` on the CLI changed from the 3x3
  identity matrix to `"auto"`. When auto-detection returns a non-identity
  matrix a `PrimitiveMatrixAutoDefaultWarning` is emitted. Pass
  `primitive_matrix="P"` (or `--pa P`) to restore the v3 behaviour.
- Compact force constants are now the default; `--cfc` / `--compact-fc`
  was removed. Use `--full-fc` for the full-array format.
- `--nac` was removed. NAC is now enabled automatically when a `BORN`
  file is present or `nac_params` is stored in `phono3py.yaml`. Pass
  `--nonac` to disable NAC explicitly.
- For `phono3py.load`, symfc-projector is now used to symmetrize force
  constants calculated by the traditional fc-solver, matching the existing
  default of `phono3py`. Pass `fc_calculator="traditional"` to recover
  the previous behaviour.
- Grid, tetrahedron-method, and kaccum modules migrated from phono3py to
  phonopy. The new import paths are `phonopy.phonon.grid.BZGrid`,
  `phonopy.phonon.tetrahedron_method`, and the
  `phonopy.phonon.spectrum` accumulator API.
- Rust backend (`phonors`) is now the default. `phonors` is a required
  runtime dependency and is installed automatically with phono3py.
  `Phono3py(...)`, `phono3py.load(...)`, and the CLI all run on the Rust
  backend out of the box. The C extension is still built and remains
  selectable per call via `lang="C"` / `--legacy-backend`.
- `--rust` is a deprecated no-op (the Rust backend is already active)
  and emits a `DeprecationWarning`. `--legacy-backend` opts back into
  the C kernels; the conf-file equivalent is `USE_LEGACY_BACKEND = .true.`.
- LAPACKE-based pseudo-inversion solvers (`--pinv-solver=1`,
  `--pinv-solver=2`) are deprecated and remain available only on the
  legacy C-extension backend (`--legacy-backend` / `lang="C"`). The
  default `--pinv-solver=4` (`scipy.linalg.lapack.dsyev`) works on both
  backends.

## Apr-25-2026: Version 3.31.1

- Improved conductivity computation performance.

## Apr-24-2026: Version 3.31.0

- Experimental release of the Rust port of the C implementation.

## Apr-11-2026: Version 3.30.1

- Added external plugin discovery via entry_points to the conductivity factory.

## Apr-10-2026: Version 3.30.0

- Big refactoring of thermal conductivity calculation routines. This version is
  not yet fully stable, so it should be used with the utmost caution.

## Mar-29-2026: Version 3.29.0

- Refactoring along with type hints coverage improvement.

## Mar-10-2026: Version 3.28.0

- Update following changes in phonopy to fix writing supercells to files for
  various calculators.

## Mar-5-2026: Version 3.27.1

- Phonopy dependency update following the fix in phonopy.

## Mar-4-2026: Version 3.27.0

- Update following changes in phonopy.

## Mar-3-2026: Version 3.26.0

- Refactoring of lattice thermal conductivity routines.

## Jan-7-2026: Version 3.24.0

- Bug fix in combination use of traditional displacement method (finite
  difference) and symfc or ALM.
- Fix `--cf3` option with traditional displacement method (finite difference)

## Jan-5-2026: Version 3.23.0

- From v3.16.0, the calculation method to transform supercell third-order force
  constants (fc3) from real to reciprocal space, introduced in version 3.0.2
  (see {ref}`changelog_v290`), had been accidentally turned off. This has been
  turned on again in this version. Note that the behavior before v3.0.2 can be
  restored using the `--v2` option.

## Dec-21-2025: Version 3.22.0

- Drop python 3.9 support
- Support reading `FORCES_FC3` and `FORCES_FC2` compressed with xz, lzma, bz2,
  or gz. The compression format is determined by the file extension, e.g.,
  `FORCES_FC3.xz` for xz compression.

## Dec-9-2025: Version 3.21.0

- Maintenance release including avoiding nanobind 2.10.0

## Nov-20-2025: Version 3.20.0

- Automatic generalized-regular-grid mesh generation with a scalar value is
  chosen when a conventional regular grid cannot satisfies symmetry.

## Oct-23-2025: Version 3.19.4

- Refactoring of `grid.py`.

## Oct-21-2025: Version 3.19.3

- Fixed an issue where the `--read-gamma` option did not work.

## Aug-9-2025: Version 3.19.2

- Fixed an issue where the `--write-phonon` option did not work.

## Aug-5-2025: Version 3.19.1

- Typehint fix for running on python 3.9 with phonon supercell matrix

## Aug-2-2025: Version 3.19.0

- Release to follow the change of phonopy

## Jul-22-2025: Version 3.18.0

- Changed `Phono3py.run_imag_self_energy()` to return `ImagSelfEnergyValues`.
- Traditional force constants symmetrizer now applies translational and
  permutation symmetries alternately 3 times in succession (previously once).

## Jul-5-2025: Version 3.17.1

- Fix direct-solution crashing when executed via command line

## Jun-26-2025: Version 3.17.0

- Major refactoring of command-user interface. Most of routines behind the
  `phono3py` and `phono3py` commands were unified.
- For `phono3py`, symfc-projector is used to symmetrize force constants
  calculated by finite difference approach as the default behavior. The previous
  behavior of the symmetrization can be recovered by `--fc-calculator
  traditional` option.

## Jun-12-2025: Version 3.16.0

- Release to follow the change of phonopy

## Apr-30-2025: Version 3.15.1

- Release to follow the change of phonopy

## Mar-4-2025: Version 3.15.0

- Release to follow the change of phonopy

## Mar-1-2025: Version 3.14.1

- Release to follow the change of phonopy

## Feb-7-2025: Version 3.14.0

- Release to follow the change of phonopy

## Feb-5-2025: Version 3.13.0

- Release to follow the change of phonopy

## Feb-1-2025: Version 3.12.2

- Fix an openmp related bug in computing collision matrix in C

## Jan-28-2025: Version 3.12.1

- Update `pyproject.toml`.

## Jan-28-2025: Version 3.12.0

- `dtype="long"` was replaced by `dtype="int64"` aiming making Windows build. In
  C, `long` was replaced by `int64_t`.
- Fix `phono3py-kaccum`.

## Jan-18-2025: Version 3.11.2

- Maintenance release.

## Jan-12-2025: Version 3.11.1

- `-i`, `-o`, `--io` options have been deprecated.
- The `--amplitude` option can now be used to specify the displacement distance
  for `phono3py --pypolymlp`.

## Jan-2-2025: Version 3.11.0

- Release to follow the change of phonopy
- Add `--rd auto` and `--rd-fc2 auto` options

## Dec-26-2024: Version 3.10.2

- `BUILD_WITHOUT_LAPACKE=ON` was made as the default compilation choice.

## Dec-23-2024: Version 3.10.1

- Replace `dtype="int_"` by `dtype="long"`.

## Dec-6-2024: Version 3.10.0

- Update to follow the change of phonopy's internal functions

## Dec-6-2024: Version 3.9.0

- Update to follow the change of phonopy's internal functions

## Nov-25-2024: Version 3.8.0

- Follow the change due to phonopy's refactoring of MLP interface.
- Experimental option (`BUILD_WITHOUT_LAPACKE=ON`) to compile phono3py without
  LAPACKE in C

## Nov-13-2024: Version 3.7.0

- Update to follow the change of phonopy's internal functions

## Nov-3-2024: Version 3.6.0

- Maintenance release.

## Sep-24-2024: Version 3.5.2

- Fix a memory leak.

## Sep-19-2024: Version 3.5.1

- A small fix.

## Sep-13-2024: Version 3.5

- Maintenance release.

## Aug-23-2024: Version 3.4

- Update for spglib v2.5 and for following the change in phonopy.

## Aug-8-2024: Version 3.3.4

- Fix of command line user interface.
- Fix of phono3py yaml parser.

## Aug-6-2024: Version 3.3.3

- Provide functionality by `--cf3` and `--cf2` command options to create force
  constants from displacement-force dataset of random displacements when
  an external force constants calculator is specified.
- New command line options `--rd`, `--rd-fc2`, `--fc-calc`, `--fc-calc-opt` and
  `--sp` to support random displacements.

## Jul-22-2024: Version 3.3.2

- Minor fix of `phono3py.load` function for reading displacements from
  `phono3py_disp.yaml` like file that doesn't contain forces.

## Jul-8-2024: Version 3.3.1

- Major refactoring to isolate reciprocal space grid code.

## Jul-8-2024: Version 3.3.0

- Build system of phono3py was renewed. Now nanobind, cmake, and
  scikit-build-core are used for the building, and the receipt is written in
  `CMakeLists.txt` and `pyproject.toml`.

## Jun-29-2024: Version 3.2.0

- `--rd` and `--rd-fc2` options for generating random directional displacements.
- Experimental implementation for using pypolymlp.

## Jun-19-2024: Version 3.1.2

- Treatment of numpy 2.0.
- Experimental support of symfc.

## Jun-7-2024: Version 3.1.1

- Minor fix related to typehint for python-3.8.

## Jun-7-2024: Version 3.1.0

- Change to write forces in phono3py-yaml as default.

## Jun-7-2024: Version 3.0.4

- Bug fix when handling different supercell size of fc2 than that of fc3.

## May-4-2024: Version 3.0.3

- Release to follow the update of phonopy.

## Apr-21-2024: Version 3.0.2

- New way of ph-ph interaction calculation (see {ref}`changelog_v290`) is used as
  default. In versions 3.0.0 and 3.0.1, it was not the default by mistake.

## Apr-20-2024: Version 3.0.1

- Minor fix to build phono3py C-library on conda-forge.

## Apr-19-2024: Version 3.0.0

This is a major version release. There are backward-incompatible changes.

- Calculation method to transform supercell third-order force constants fc3 in
  real to reciprocal space was changed as described at {ref}`changelog_v290`.
  This results in the change of results with respect to those obtained by
  phono3py version 2. To emulate v2 behavior, use `--v2` option in phono3py
  command line script. For `Phono3py` class , `make_r0_average=True` (default)
  when instantiating it, and similarly for `phono3py.load` function.
- Completely dropped support of `disp_fc3.yaml` and `disp_fc2.yaml`.
- Dropped support of old style usage of `phono3py-kaccum` script.
- Removed functions `write_fc3_dat`, `write_triplets`, `write_grid_address` in
  `file_IO.py`.
- Removed methods marked by `DeprecationWarning`.
- Removed `masses`, `band_indices`, `sigmas`, `sigma_cutoff` parameters from
  `Phono3py.__init__()`.

## Mar-20-2024: Version 2.10.0

- Maintenance release

## Feb-2-2024: Version 2.9.2

- `boundary_mfp` value is stored in `kappa-*.hdf5` file when it is specified.

## Dec-26-2023: Version 2.9.1

- Release to build conda-forge package.

(changelog_v290)=

## Dec-25-2023: Version 2.9.0

- Pre-release of version 3.0.
- `--v3` option enables phono3py version 3 behavior. In phono3py-v3, it is
  planned to replace $\sum_{l'l''}\Phi_{\alpha\beta\gamma}(0\kappa, l'\kappa',
  l''\kappa'') \cdots$ in Eq.(41) of
  <https://journals.jps.jp/doi/10.7566/JPSJ.92.012001> by
  $[\sum_{l'l''}\Phi_{\alpha\beta\gamma}(0\kappa, l'\kappa', l''\kappa'') \cdots + \sum_{ll''}\Phi_{\alpha\beta\gamma}(l\kappa, 0\kappa', l''\kappa'') \cdots + \sum_{ll'}\Phi_{\alpha\beta\gamma}(l\kappa, l'\kappa', 0\kappa'') \cdots] / 3$
  for better treatment of lattice sum in supercell although this requires more
  computational demand. In phono3py-v3, `--v2` option will be prepared.

## Dec-4-2023: Version 2.8.0

- Maintenance release
- Fix unit conversion for non-VASP calculators

## Jul-3-2023: Version 2.7.0

- Drop python 3.7 support

## Apr-3-2023: Version 2.6.0

- Release to follow the change of phonopy at v2.18, which fixes to be able to
  read `phono3py*.yaml` file with `phono3py`.

## Dec-31-2022: Version 2.5.1

- Release to trigger phono3py conda-forge package build.

## Dec-29-2022: Version 2.5.0

- Maintenance release to follow the change of phonopy at v2.17.
- Bug fix of phonon-isotope scattering strength. The scattering strength was
  slightly overestimated (commit c4c54c73).

## Oct-6-2022: Version 2.4.1

- Release for pypi packaging

## Oct-5-2022: Version 2.4.0

- Maintenance release to follow the change of phonopy at v2.16.
- Installation procedure from source code is changed. See
  {ref}`install_from_source_code`.

## May-28-2022: Version 2.3.2

- Fix `--cf2` command.

## May-7-2022: Version 2.3.1

- Fix wrongly displaying q-point in conductivity calculation.

## Apr-9-2022: Version 2.3.0

- Maintenance release including small bug fixes.

## Feb-14-2022: Version 2.2.0

- Maintenance release to follow the change of phonopy at v2.12.1.
- Installation using `setup.py` now requires creating `site.cfg` file. See
  <https://phonopy.github.io/phono3py/install.html> and
  [PR #59](https://github.com/phonopy/phono3py/pull/59).
- Drop python 3.6 support, and dependencies of numpy and matplotlib versions are
  updated:

  - Python >= 3.7
  - numpy >= 1.15.0
  - matplotlib >= 2.2.2

## Nov-3-2021: Version 2.1.0

- Fix of a critical bung in the direct solution. See the detail as commit log of
  [54d4ddab](https://github.com/phonopy/phono3py/commit/54d4ddab6f3fbf9435bdfe8b27757be1d5c4ebf6).
- Aiming modernizing phono3py code, required python version and package versions
  were changed to

  - Python >= 3.6
  - numpy >= 1.11
  - matplotlib >= 2.0

- For developers, flake8, black, pydocstyle, and isort were introduced. See
  `REAEME.md` and `.pre-commit-config.yaml`.

## Jul-22-2021: Version 2.0.0

This is a major version release. There are some backward-incompatible changes.

1. Grid point indexing system to address grid points of q-points is changed.
2. Array data types of most of the integer arrays are changed to `dtype='int_'`
   from `dtype='intc'`.
3. Python 3.5 or later is required.

To emulate the version 1.x behavior in `phono3py` command, try `--v1` option.
To emurate the version 1.x behavior in API, specify `store_dense_gp_map=False`
and `store_dense_svecs=False` in instantiation of `Phono3py` class or phono3py
loader.

## Mar-17-2021: Version 1.22.3

- Fix `--read-gamma` option to work.

## Feb-21-2021: Version 1.22.2

- Fix PyPI source distribution package

## Feb-21-2021: Version 1.22.1

- `phono3py` command didn't work. This was fixed.
- Fix behavior when specifying `--thm` and `--sigma` simultaneously.

## Jan-29-2021: Version 1.22.0

- Maintenance release to follow phonopy v2.9.0.

## Sep-30-2020: Version 1.21.0

- Maintenance release to follow the change of phonopy at v2.8.1
- Improvements of phono3py loader (`phono3py.load`), `phono3py` command,
  API, and `phono3py_disp.yaml`.
- Harmonic phonon calculation on mesh was multithreaded. This is effective when
  using very dense mesh with non-analytical term correction (probably rare
  case).
- Real and imaginary parts of self energy and spectral function of bubble
  diagram at API level

## Mar-3-2020: Version 1.20.0

- `phono3py_disp.yaml` is made when creating displacements in addition to
  `disp_fc3.yaml` and `disp_fc2.yaml`. `phono3py_disp.yaml` will be used instead
  of `disp_fc3.yaml` and `disp_fc2.yaml` in the future major release (v2.0).

## Mar-3-2020: Version 1.19.1

- Release for pypi and conda (atztogo channel) packagings

## Mar-2-2020: Version 1.19.0

- Improvements of phono3py loader and API.
- Improvement of interfaces to calculators. Now it is expected to be much easier
  to implement calculator interface if it exists in phonopy.
- Fixed dependency to phonopy v2.6.0.

## Dec-22-2019: Version 1.18.2

- Initial version of phono3py loader (`phono3py.load`) was implemented. See
  docstring of `phono3py.load`.

## Oct-17-2019: Version 1.18.1

- Fix of phono3py-kaccum to follow the latest phonopy.

## Oct-9-2019: Version 1.18.0

- Maintenance release

## Apr-18-2019: Version 1.17.0

- `--cfz` option was made to subtract residual forces. See {ref}`cfz_option`.
- `--cutoff-pair` was made to override the cutoff pair distance written in
  `disp_fc3.yaml` when using on calculating force constants. This is useful when
  checking cutoff distance dependency. So the use case of having fully computed
  `FORCES_FC3` is assumed.
- TURBOMOLE interface is provided by Antti Karttunen (`--turbomole`).
- Compatibility of `fc2.hdf5` and `force_constants.hdf5` was improved for all
  calculators to store physical unit information in the hdf5 file.

## Mar-24-2019: Version 1.16.0

- Bug fixes and catching up the updates of phonopy.
- Most of hdf5 output files are compressed by `gzip` as default. This
  compression can be set off, see {ref}`hdf5_compression_option`.
- (Experimental) `phono3py` command accepts `phono3py.yaml` type file as an
  input crystal structure by `-c` option. When `DIM` and any structure file are
  not given, `phono3py_disp.yaml` (primary) or `phono3py.yaml` (secondary) is
  searched in the current directory. Then `phono3py.yaml` type file is used as
  the input. By this, semi-automatic phono3py mode is invocked, which acts as

  1. `supercell_matrix` corresponding to `DIM` in the `phono3py.yaml` type file
     is used if it exists.
  2. `phonon_supercell_matrix` corresponding to `DIM_FC2` in the `phono3py.yaml`
     type file is used if it exists.
  3. `primitive_matrix` in the `phono3py.yaml` type file is used if it exists.
     Otherwise, set `PRIMITIVE_AXES = AUTO` when `PRIMITIVE_AXES` is not given.
  4. NAC params are read (`NAC = .TRUE.`) if NAC params are contained (primary)
     in the `phono3py.yaml` type file or if `BORN` file exists in the current
     directory (secondary).

## Nov-22-2018: version 1.14.3

- Update to work with phonopy v1.14.2.
- Ph-ph interaction can be read (`--read-pp`) and write (`--write-pp`) in RTA
  thermal conductivity calculation, too. Mind that the data stored are different
  with and without `--full-pp`. Without `--full-pp` the data are stored in
  complicated way to save data side, so it is not considered readable by usual
  users.

## June-20-2018: version 1.13.3

- `--lw` (linewidth) option was removed. Use `--br` option and find 2\*gamma
  values as linewidths in `kappa-xxx.hdf5` file.
- Documentation of `--lbte` option is available at {ref}`direct_solution`.
- This version is dependent on phonopy>=1.13.2.

## May-17-2018: version 1.13.1

- Compact force constants are implemented (See {ref}`compact_fc_option`).

## Mar-16-2018: version 1.12.9

- Definition of `mode_kappa` values in output hdf5 file is changed. Previously
  they were divided by number of grid points, but now not. Therefore users who
  compute `kappa` from `mode_kappa` need to be careful about this change. This
  does not affect to `phono3py-kaccum` results.

## Feb-1-2018: version 1.12.7

- `--tsym` option is removed. Now with `--sym-fc3r` and `--sym-fc2` options,
  translational invariance symmetry is also applied.
- `--sym-fc` option is added. This is just an alias to specify both `--sym-fc3r`
  and `--sym-fc2` together.
- Documentation on `--write-phonon` and `--read-phonon` options is written.
  These options are used to save harmonic phonon information on storage.

## Nov-22-2017: version 1.12.5

- Bug fix of RTA thermal conductivity. This bug exists from version 1.10.11.18
  (git e40cd059). This bug exhibits when all the following conditions are met:

  1. RTA thermal conductivity calculation.
  2. Tetrahedron method for Brillouin zone integration is used.
  3. Number of triplets is smaller than number of bands at each grid point.
  4. Without using `--full-pp`.

  (3) happens when the primitive cell is relatively large. Number of triplets
  can be shown using `--stp` option. A race condition of OpenMP multithreading
  is the source of the bug. Therefore, if it occurs, the same calculation comes
  up with the different thermal conductivity value in every run time, for which
  it behaves like randomly.

- RTA thermal conductivity with smearing method (`--sigma`) is made to run with
  smaller memory consumption as similar as tetrahedron method (`--thm`).

## Nov-17-2017: version 1.12.3

- Command option parser of the phonopy tools is replaced from `optparse` to
  `argparse`.
- The filenames used with these options were the positional arguments
  previously. Now they are the command-line arguments, i.e., filenames have to
  be put just after the option name like
  `-f vasprun.xml-001 vasprun.xml-002 ...`.
- The names of auxiliary tools (`kdeplot` and `kaccum`) are changed, for which
  the prefix phono3py- is added to the old names to avoid accidental conflict
  with other script names already existing under bin directory.
- {ref}`sigma_cutoff_option` option was created.

## Jun-18-2017: version 1.11.13

- {ref}`normal_umklapp_option` option was made.
- Many minor updates: fixing bugs, improving usabilities.
- Improve of {ref}`auxiliary_tools_kaccum` and {ref}`auxiliary_tools_kdeplot`.

## Mar-31-2017: version 1.11.11

- Abinit code interface is implemented and now under the testing.
- Reduction of memory usage in RTA thermal conductivity calculation. This is
  especially effective for larger unit cell case. Currently combinations with
  --full_pp, --write_gamma_detail, and --simga(smearing method) are not
  supported for this. Performance tuning is under going. In some case,
  computation can be slower than the previous versions.

## Feb-9-2017: version 1.11.9

- This version works coupled with phonopy-1.11.8 or later.
- CRYSTAL code interface is implemented by Antti J. Karttunen.

## Dec-14-2016: version 1.11.7

- This is a maintenance release. This version must be used with phonopy-1.11.6
  or later.

## Nov-27-2016: version 1.11.5

- `gaccum` is merged to `kaccum`. `gaccum` is removed. See
  {ref}`auxiliary_tools_kaccum`.
- `kdeplot` is added. See {ref}`auxiliary_tools_kdeplot`.

## Apr-24-2016: version 1.10.9

- Failure of writing `kappa-mxxx-gx.hdf5` was fixed.

## Apr-16-2016: version 1.10.7

- API example is prepared and it is found in `Si` example. No documentation yet.
- Si pwscf example was placed in `example-phono3py` directory.
- User interface bug fix.

## Mar-15-2016: version 1.10.5

- Numbering way of phono3py version was just changed (No big updates were made
  against previous version.) The number is given based on the phonopy version.
  For example, the harmonic part of phono3py-1.10.5 is based on the code close
  to phonopy-1.10.4.
- Python3 support
- For the RTA thermal conductivity calculation mode with using the linear
  tetrahedron method, only necessary part of phonon-phonon interaction strength
  among phonons is calculated. This improves lifetime calculation performance,
  but as the drawback, averaged ph-ph interaction strength can not be given.
  See {ref}`full_pp_option`.
- Pwscf interface ({ref}`calculator_interfaces`)

## Oct-10-2015: version 0.9.14

- Computational performance tuning for phonon-phonon interaction strength
  calculation was made by Jonathan Skelton. Depending on systems, but 10-20%
  performance improvement may be possible.
- `--stp` option is created to show numbers of q-point triplets to be
  calculated. See {ref}`command_options`.
- `--write_gamma` and `--read_gamma` support using with `--bi` option. Therefore
  a thermal conductivity calculation can be distributed over band index, too.
  This may be useful for the system whose unit cell is large.

## Sep-26-2015: version 0.9.13

- Changed so that `--wgp` option writes `grid_address-mxxx.hdf5` instead of
  `grid_address-mxxx.dat`.
- `--write_detailed_gamma` is implemented. See {ref}`command_options`.
- When running without setting `--thm` and `--sigma` options, linear tetrahedron
  method corresponding to `--thm` is used as the default behavior.
- `--ise` options is created.

## Aug-12-2015: version 0.9.12

- Spglib update to version 1.8.2.1.
- Improve computational performance of `kaccum` and `gaccum`.

## Jun-18-2015: version 0.9.10.1

- Bug fix of `gcaccum`

## Jun-17-2015: version 0.9.10

- Fix bug in `kaccum`. When using with `--pa` option, irreducible q-points were
  incorrectly indexed.
- `gaccum` is implemented. `gaccum` is very similar to `kaccum`, but for
  $\Gamma_\lambda(\omega_\lambda)$.
- spglib update.

## Changes in version 0.9.7

- The definition of MSPP is modified so as to be averaged ph-ph interaction
  defined as $P_{\mathbf{q}j}$ in the arXiv manuscript. The key in the kappa
  hdf5 file is changed from `mspp` to `ave_pp`. The physical unit of
  $P_{\mathbf{q}j}$ is set to $\text{eV}^2$.

## Changes in version 0.9.6

- Silicon example is put in `example-phono3py` directory.
- Accumulated lattice thermal conductivity is calculated by `kaccum` script.
- JDOS output format was changed.

## Changes in version 0.9.5

- In `kappa-xxx.hdf5` file, `heat_capacity` format was changed from
  `(irreducible q-point, temperature, phonon band)` to
  `(temperature, irreducible q-point, phonon band)`. For `gamma`, previous
  document was wrong in the array shape. It is
  `(temperature, irreducible q-point, phonon band)`

## Changes in version 0.9.4

- The option of `--cutoff_mfp` is renamed to `--boundary_mfp` and now it's on
  the document.
- Detailed contribution of `kappa` at each **q**-point and phonon mode is output
  to .hdf5 with the keyword `mode_kappa`.

## Changes in version 0.8.11

- A new option of `--cutoff_mfp` for including effective boundary mean free
  path.
- The option name `--cutfc3` is changed to `--cutoff_fc3`.
- The option name `--cutpair` is changed to `--cutoff_pair`.
- A new option `--ga` is created.
- Fix spectrum plot of joint dos and imaginary part of self energy

## Changes in version 0.8.10

- Different supercell size of fc2 from fc3 can be specified using `--dim_fc2`
  option.
- `--isotope` option is implemented. This is used instead of `--mass_variances`
  option without specifying the values. Mass variance parameters are read from
  database.

## Changes in version 0.8.2

- Phono3py python interface is rewritten and a lot of changes are introduced.
- `FORCES_SECOND` and `FORCES_THIRD` are no more used. Instead just one file of
  `FORCES_FC3` is used. Now `FORCES_FC3` is generated by `--cf3` option and the
  backward compatibility is simple:
  `cat FORCES_SECOND FORCES_THIRD > FORCES_FC3`.
- `--multiple_sigmas` is removed. The same behavior is achieved by `--sigma`.

## Changes in version 0.8.0

- `--q_direction` didn't work. Fix it.
- Implementation of tetrahedron method which is activated by `--thm`.
- Grid addresses are written out by `--wgp` option.

## Changes in version 0.7.6

- Cut-off distance for fc3 is implemented. This is activated by `--cutfc3`
  option. FC3 elements where any atomic pair has larger distance than cut-off
  distance are set zero.
- `--cutpair` works only when creating displacements. The cut-off pair distance
  is written into `disp_fc3.yaml` and FC3 is created from `FORCES_THIRD` with
  this information. Usually sets of pair displacements are more redundant than
  that needed for creating fc3 if index permutation symmetry is considered.
  Therefore using index permutation symmetry, some elements of fc3 can be
  recovered even if some of supercell force calculations are missing. In
  particular, all pair distances among triplet atoms are larger than cutoff
  pair distance, any fc3 elements are not recovered, i.e., the element will be
  zero.

## Changes in version 0.7.2

- Default displacement distance is changed to 0.03.
- Files names of displacement supercells now have 5 digits numbering,
  `POSCAR-xxxxx`.
- Cutoff distance between pair displacements is implemented. This is triggered
  by `--cutpair` option. This option works only for calculating atomic forces in
  supercells with configurations of pairs of displacements.

## Changes in version 0.7.1

- It is changed to sampling q-points in Brillouin zone. Previously q-points are
  sampled in reciprocal primitive lattice. Usually this change affects very
  little to the result.
- q-points of phonon triplets are more carefully sampled when a q-point is on
  Brillouin zone boundary. Usually this change affects very little to the
  result.
- Isotope effect to thermal conductivity is included.

## Changes in version 0.6.0

- `disp.yaml` is renamed to `disp_fc3.yaml`. Old calculations with `disp.yaml`
  can be used without any problem just by changing the file name.
- Group velocity is calculated from analytical derivative of dynamical matrix.
- Group velocities at degenerate phonon modes are better handled. This improves
  the accuracy of group velocity and thus for thermal conductivity.
- Re-implementation of third-order force constants calculation from supercell
  forces, which makes the calculation much faster
- When any phonon of triplets can be on the Brillouin zone boundary, i.e., when
  a mesh number is an even number, it is more carefully treated.
