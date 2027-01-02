(migration_v5)=

# Migrating toward phono3py v5

Some options of phono3py are off by default in v4.x and will be on by default in
v5.0. Each section of this page describes one of these options, shows how to
get the v5.0 result now, and shows how to keep the v4.x result after v5.0.

Phono3py builds on phonopy, so the phonopy v5 changes also apply. See the
[phonopy v5 migration guide](https://phonopy.github.io/phonopy/migration-v5.html)
for the changes in phonopy.

```{note}
v5.0 has not been released yet. This page is provisional. The set of options
whose defaults change, and the timing of the change, may still be revised
before v5.0. Check the {ref}`changelog` of the version you upgrade to for the
final list.
```

```{contents}
:depth: 2
:local:
```

## Changed default: acoustic frequencies at Gamma set to zero

The frequencies of the three acoustic modes at the Gamma point are zero in
theory. In a calculation, they have small nonzero values from rounding, and
these values depend on the linear algebra library. The results that use these
modes can therefore differ between computers.

The option `exclude_gamma_acoustic` sets the three frequencies at the Gamma
point with the smallest absolute values to zero after the phonons are solved.
The option is described under
{ref}`--exclude-gamma-acoustic <exclude_gamma_acoustic_option>`. It is off by
default in v4.x and will be on by default in v5.0.

This option also changes the default cutoff frequency. With the option, the
default is 0. The option will be on by default in v5.0, so the default cutoff
frequency will also be 0 in v5.0.

Without the option, the default in v4.x is 0.01 THz in the command, and 0.0001
THz in `Phono3py` and `Phono3pyJointDos`. In v5.0, it will be 0.01 THz in all of
them. To keep the v4.x value in Python after v5.0, pass `cutoff_frequency=1e-4`
together with `exclude_gamma_acoustic=False`.

To get the v5.0 result now, add `--exclude-gamma-acoustic` to the command, or
`EXCLUDE_GAMMA_ACOUSTIC = .TRUE.` to the configuration file:

```bash
% phono3py --mesh 19 19 19 --br --exclude-gamma-acoustic
```

From Python, pass `exclude_gamma_acoustic=True` to
`Phono3py.init_phph_interaction`, `Phono3pyJointDos` or `Phono3pyIsotope`. To
keep the v4.x result after v5.0, use `--no-exclude-gamma-acoustic`,
`EXCLUDE_GAMMA_ACOUSTIC = .FALSE.` or `exclude_gamma_acoustic=False`.

## Changed default: degenerate modes found from symmetry

At some q-points, two or three phonon modes have the same frequency because of
crystal symmetry. In v4.x, two modes at a q-point are taken as degenerate when
the difference of their frequencies is smaller than a threshold. The threshold
is a small value chosen for convenience, such as 0.0001 THz, and it has no
physical meaning. Two modes that are not degenerate by symmetry are also taken
as degenerate when their frequencies happen to be close.

The option `is_symmetry_adapted` finds the degenerate modes from the symmetry of
the q-point. The modes of one degenerate set then have the same frequency. The
calculated thermal conductivity can change slightly when the option is turned
on, because the choice of the eigenvectors of degenerate modes changes. The
option is described under
{ref}`--symmetry-adapted <symmetry_adapted_option>`. It is off by default in
v4.x and will be on by default in v5.0.

To get the v5.0 result now, add `--symmetry-adapted` to the command, or
`SYMMETRY_ADAPTED = .TRUE.` to the configuration file:

```bash
% phono3py --mesh 19 19 19 --br --symmetry-adapted
```

From Python, pass `is_symmetry_adapted=True` to
`Phono3py.init_phph_interaction`, `Phono3pyJointDos` or `Phono3pyIsotope`. To
keep the v4.x result after v5.0, use `--no-symmetry-adapted`,
`SYMMETRY_ADAPTED = .FALSE.` or `is_symmetry_adapted=False`.

## Changed default: triplet tetrahedron weights averaged over degenerate modes

At some q-points, two or three phonon modes have the same frequency. Any
orthonormal combination of their eigenvectors is also a set of eigenvectors,
and the combination returned by the eigenvalue solver depends on the linear
algebra library. The imaginary part of the self energy is a sum over the
triplets of q-points $(\mathbf{q}, \mathbf{q}', \mathbf{q}'')$. For each
triplet, the tetrahedron method gives degenerate modes at $\mathbf{q}'$ and
$\mathbf{q}''$ different integration weights. The imaginary part of the self
energy therefore depends on which combination was returned, and so can differ
between computers.

The option `average_degenerate_weights` averages the integration weights of
each triplet over each set of degenerate modes. The imaginary part of the self energy then does
not depend on the choice of eigenvectors. The option is described under
{ref}`--average-degenerate-weights <average_degenerate_weights_option>`. It is
off by default in v4.x and will be on by default in v5.0.

To get the v5.0 result now, add `--average-degenerate-weights` to the command,
or `AVERAGE_DEGENERATE_WEIGHTS = .TRUE.` to the configuration file:

```bash
% phono3py --mesh 19 19 19 --br --average-degenerate-weights
```

From Python, pass `average_degenerate_weights=True` to
`Phono3py.init_phph_interaction`. To keep the v4.x result after v5.0, use
`--no-average-degenerate-weights`, `AVERAGE_DEGENERATE_WEIGHTS = .FALSE.` or
`average_degenerate_weights=False`.

## Changed default: isotope tetrahedron weights from both sides of vertices

The isotope scattering rate of a phonon mode at $\mathbf{q}$ is calculated with
the integration weights of the tetrahedron method at the frequency of that mode.
The vertices of the tetrahedra include $\mathbf{q}$ itself and the grid points
that are symmetrically equivalent to $\mathbf{q}$. At these vertices, the
frequencies of the same band are equal to the frequency of the mode in theory.
In a calculation, they differ by rounding errors, and the integration weights of
some modes depend on these rounding errors. The isotope scattering rates can
therefore differ between computers.

The option `isotope_two_sided_weights` calculates the integration weights at the
frequency of the mode shifted by $-10^{-12}$ THz and by $+10^{-12}$ THz, and uses
their average. The integration weights then do not depend on the rounding
errors. The option is described under
{ref}`--isotope-two-sided-weights <isotope_two_sided_weights_option>`. It is off
by default in v4.x and will be on by default in v5.0.

To get the v5.0 result now, add `--isotope-two-sided-weights` to the command, or
`ISOTOPE_TWO_SIDED_WEIGHTS = .TRUE.` to the configuration file:

```bash
% phono3py --mesh 19 19 19 --br --isotope --isotope-two-sided-weights
```

From Python, pass `use_isotope_two_sided_weights=True` to
`Phono3py.run_thermal_conductivity`, or `use_two_sided_weights=True` to
`Phono3pyIsotope`. To keep the v4.x result after v5.0, use
`--no-isotope-two-sided-weights`, `ISOTOPE_TWO_SIDED_WEIGHTS = .FALSE.`,
`use_isotope_two_sided_weights=False` or `use_two_sided_weights=False`.

## Deprecated API: `get_phonons`

`Interaction.get_phonons()`, `JointDos.get_phonons()` and `Isotope.get_phonons()`
return the tuple of frequencies, eigenvectors and `phonon_done`. They emit a
`DeprecationWarning` and will be removed in v5.0. Use the `phonons` property
instead.

The `phonons` property of `Phono3py`, `Interaction`, `JointDos` and `Isotope`
returns a `phono3py.phonon.grid_phonons.Phonons` instance. Its attributes are
`frequencies`, `eigenvectors` and `degenerate_ids`. The phonons on all grid
points are solved first if needed, so `phonon_done` is not included. The arrays
are those used in the calculation, not copies.

```python
# v4.x
frequencies, eigenvectors, phonon_done = interaction.get_phonons()

# v5.0
phonons = interaction.phonons
frequencies = phonons.frequencies
eigenvectors = phonons.eigenvectors
```

`phono3py.phonon.solver.PhononData` will be removed in v5.0. Before phono3py
v4.15, the `phonons` property of `Interaction`, `JointDos` and `Isotope`
returned it.

## Deprecated API: setting phonons of `Phono3pyIsotope` and `Isotope` after creation

This section is for scripts that create `Phono3pyIsotope` or `Isotope`. Scripts
that use `Phono3py.run_thermal_conductivity` do not need to be changed.

`Phono3pyIsotope.init_dynamical_matrix()` is deprecated and will be removed in
v5.0. Pass the second-order force constants and their supercell to
`Phono3pyIsotope`.

```python
# v4.x
iso = Phono3pyIsotope(mesh, primitive)
iso.init_dynamical_matrix(fc2, supercell, primitive, nac_params=nac_params)

# v5.0
iso = Phono3pyIsotope(
    mesh, primitive, fc2=fc2, supercell=supercell, nac_params=nac_params
)
```

`Isotope.init_dynamical_matrix()`, `Isotope.set_phonons()` and
`Isotope.set_nac__qdirection()` are deprecated and will be removed in v5.0. Pass
the phonons to `Isotope` as `phonons`, together with the grid as `bz_grid`.

```python
# v4.x
isotope = Isotope(mesh, primitive, bz_grid=bz_grid)
isotope.init_dynamical_matrix(fc2, supercell, primitive, nac_params=nac_params)

# v5.0
from phono3py.phonon.grid_phonons import GridPhonons

grid_phonons = GridPhonons(fc2, supercell, primitive, bz_grid, nac_params=nac_params)
isotope = Isotope(mesh, primitive, bz_grid=bz_grid, phonons=grid_phonons.phonons)
```

For the non-analytical term correction along a q-direction at $\Gamma$, pass
`grid_phonons.copy_with_nac(nac_q_direction).phonons`.

The `frequency_factor_to_THz` and `exclude_gamma_acoustic` parameters of `Isotope`
will also be removed in v5.0. Pass them to `GridPhonons`. Passing them to `Isotope`
together with `phonons` raises a `ValueError`.

`Phono3pyIsotope.set_sigma()` is deprecated and will be removed in v5.0. It has no
effect. Pass `sigmas` to `Phono3pyIsotope`.

## Deprecated API: attributes of `Interaction`

The following attributes of `Interaction` are deprecated and will be removed in
v5.0.

- `phonon_all_done`: It is not necessary to check whether the phonons have been
  solved. The `phonons` property solves them first if needed.
- `nac_params`: Use `Phono3py.nac_params`.
- `exclude_gamma_acoustic`: There is no replacement.

## Deprecated API: `get_triplets_at_q` of `Interaction` and `JointDos`

`Interaction.get_triplets_at_q()` and `JointDos.get_triplets_at_q()` are deprecated
and will be removed in v5.0. Use the `triplets_at_q` attribute, whose arrays are
obtained by their names.

```python
# v4.x
interaction.set_grid_point(grid_point, store_triplets_map=True)
triplets, weights, triplets_map, ir_map = interaction.get_triplets_at_q()

# v5.0
interaction.set_grid_point(grid_point)
interaction.triplets_at_q.triplets
interaction.triplets_at_q.weights
interaction.triplets_at_q.triplets_map
interaction.triplets_at_q.q_map
```

The `store_triplets_map` parameter of `Interaction.set_grid_point()` is also
deprecated. It has no effect, and the maps are always stored. The function
`phono3py.phonon3.triplets.get_triplets_at_q` is not changed.

## Deprecated API: methods of `ImagSelfEnergy` that compute its inputs

The integration weights and the ph-ph interaction strengths are computed outside
`ImagSelfEnergy` and given to it. The following methods of `ImagSelfEnergy` and
`CollisionMatrix` are deprecated and will be removed in v5.0:
`set_sigma()`, `run_integration_weights()`, `run_interaction()`,
`set_interaction_strength()`, `set_averaged_pp_interaction()`, and
`delete_integration_weights()`.

```python
from phono3py.phonon3.imag_self_energy import ImagSelfEnergy
from phono3py.phonon3.triplets import compute_integration_weights

# v4.x
ise = ImagSelfEnergy(interaction)
ise.set_grid_point(grid_point)
ise.set_sigma(sigma)
ise.run_integration_weights()
ise.run_interaction(is_full_pp=False)
ise.temperature = 300
ise.run()

# v5.0
ise = ImagSelfEnergy(interaction)
ise.set_grid_point(grid_point)
frequencies_at = interaction.phonons.frequencies[grid_point][interaction.band_indices]
weights = compute_integration_weights(
    interaction.triplets_at_q,
    interaction.phonons,
    interaction.bz_grid,
    frequencies_at,
    sigma,
    symmetrize_tetrahedra=interaction.symmetrize_tetrahedra,
    average_degenerate_weights=interaction.average_degenerate_weights,
)
interaction.run(g_zero=weights.g_zero)
ise.integration_weights = weights
ise.interaction_strength = interaction.interaction_strength
ise.temperature = 300
ise.run()
```

For `CollisionMatrix`, `is_collision_matrix=True` is given to
`compute_integration_weights`. In v5.0, `run()` no longer computes the
interaction strengths when they are not given.

`ImagSelfEnergy.get_integration_weights()` is also deprecated. Use
`integration_weights.g` and `integration_weights.g_zero`.

## Deprecated API: `ImagSelfEnergy.frequency_points`

The `frequency_points` attribute and the `set_frequency_points()` method of
`ImagSelfEnergy` are deprecated and will be removed in v5.0. To compute a
spectrum, give the integration weights at the sampling frequency points, and give
the index of a frequency point to `run()`.

```python
# v4.x
ise.frequency_points = frequency_points
ise.integration_weights = weights  # computed at frequency_points
ise.run()
spectrum = ise.imag_self_energy

# v5.0
ise.integration_weights = weights  # computed at frequency_points
spectrum = []
for i in range(len(frequency_points)):
    ise.run(frequency_point_index=i)
    spectrum.append(ise.imag_self_energy)
```

## Deprecated API: `get_triplets_integration_weights`

`phono3py.phonon3.triplets.get_triplets_integration_weights()` is deprecated and
will be removed in v5.0. Use `compute_integration_weights()` in the same module as
above. It does not take `Interaction` or `JointDos`, but the triplets, the phonons,
and the grid, and it returns `IntegrationWeights` with the attributes `g` and
`g_zero`.

## Deprecated parameter: `openmp_per_triplets`

The `openmp_per_triplets` parameter of `Phono3py.init_phph_interaction()` and
`Interaction` is deprecated and will be removed in v5.0. It is used only by the C
extension.

## Deprecated parameter: `rust_gp_batch_size`

The `rust_gp_batch_size` parameter of `conductivity_calculator()` is deprecated
and will be removed in v5.0. It set the number of grid points that were computed
in one call of the Rust backend. The grid points are now computed one by one, and
the parameter has no effect. Remove it from the call.

The environment variable `PHONO3PY_RUST_GP_BATCH_SIZE` set the same number. It is
no longer read, and no warning is shown when it is set.

The thermal conductivity does not depend on this number.

## Deprecated API: `Interaction.init_dynamical_matrix`

This section is for scripts that create `Interaction` directly. Scripts that use
`Phono3py.init_phph_interaction` do not need to be changed.

`Interaction.init_dynamical_matrix()` is deprecated and will be removed in v5.0.
Make a `GridPhonons` instance from the second-order force constants, and pass it
to `Interaction` as `grid_phonons`. The phonons are solved when they are first
needed.

```python
# v4.x
interaction = Interaction(primitive, bz_grid, primitive_symmetry, fc3=fc3)
interaction.init_dynamical_matrix(
    fc2, phonon_supercell, phonon_primitive, nac_params=nac_params
)

# v5.0
from phono3py.phonon.grid_phonons import GridPhonons

grid_phonons = GridPhonons(
    fc2, phonon_supercell, phonon_primitive, bz_grid, nac_params=nac_params
)
interaction = Interaction(
    primitive, bz_grid, primitive_symmetry, fc3=fc3, grid_phonons=grid_phonons
)
```

The `frequency_factor_to_THz`, `frequency_scale_factor` and
`exclude_gamma_acoustic` parameters of `Interaction` will also be removed in v5.0.
Pass them to `GridPhonons`. Passing them to `Interaction` together with
`grid_phonons` raises a `ValueError`.

## Changed behavior: changing force constants, `nac_params` or `masses` after `init_phph_interaction`

In v5.0, changing `Phono3py.fc2`, `Phono3py.fc3`, `Phono3py.nac_params` or
`Phono3py.masses` after `Phono3py.init_phph_interaction` will discard the prepared
calculation, as setting `Phono3py.mesh_numbers` does now. Call
`init_phph_interaction` again after the change. This works in the same way in v4.x
and v5.0:

```python
ph3.nac_params = None
ph3.init_phph_interaction()
```

In v4.x, `init_phph_interaction` does not need to be called again after a change of
`nac_params`. This is also the case for `masses` since v4.15. In earlier versions,
changing `masses` after `init_phph_interaction` gave wrong results or had no effect.
After a change of `fc2` or `fc3`, including one by a method such as `produce_fc3` or
`symmetrize_fc2`, call it again to use the new force constants. Since v4.15, a
warning is shown when they are changed.

## Changed API: functions in `phono3py.phonon.solver`

`run_phonon_solver_c`, `run_phonon_solver_rust` and `run_phonon_solver_py` were
changed in phono3py v4.15. They return the frequencies and eigenvectors instead of
writing them into the given arrays, and the `phonon_done`, `grid_points`,
`degenerate_ids` and `lapack_zheev_uplo` parameters were removed. The phonons at
all the given grid addresses are solved. A call in the old form raises a
`TypeError`.

```python
# Before v4.15
run_phonon_solver_rust(
    dm,
    frequencies,
    eigenvectors,
    phonon_done,
    grid_points,
    bz_grid.addresses,
    bz_grid.QDinv,
)

# v4.15 and later
frequencies, eigenvectors = run_phonon_solver_rust(
    dm, bz_grid.addresses[grid_points], bz_grid.QDinv
)
```

The `phonon_done` parameter of `zero_gamma_acoustic_frequencies` was also removed.

## Deprecated API: `get_phonon_data` and `run_phonon_solver` of `Phono3py`

`Phono3py.get_phonon_data()` and `Phono3py.run_phonon_solver()` are deprecated and
will be removed in v5.0. Use `Phono3py.phonons`, which solves the phonons first
if needed. The grid addresses are `Phono3py.grid.addresses`.

```python
# v4.x
ph3.run_phonon_solver()
frequencies, eigenvectors, grid_address = ph3.get_phonon_data()

# v5.0
phonons = ph3.phonons
frequencies = phonons.frequencies
eigenvectors = phonons.eigenvectors
grid_address = ph3.grid.addresses
```

## Removed API: `nac_q_direction` of `Interaction` and `JointDos`

The `nac_q_direction` attribute and the `run_phonon_solver_at_gamma` method of
`Interaction` and `JointDos` were removed in phono3py v4.15, and using them raises
an error. The `nac_q_direction` parameter of `JointDos` was also removed, and the
parameters after `nac_params` are keyword-only.

Use `Interaction.get_interaction_at_gamma` and `JointDos.get_joint_dos_at_gamma`.
They return an instance for the calculation at Gamma with NAC along the
q-direction. The original instance is not changed.

```python
# Before v4.15
interaction.nac_q_direction = [1, 0, 0]
interaction.set_grid_point(gp_Gamma)
interaction.run()

# v4.15 and later
interaction_at_gamma = interaction.get_interaction_at_gamma([1, 0, 0])
interaction_at_gamma.set_grid_point(gp_Gamma)
interaction_at_gamma.run()
```

The `nac_q_direction` parameters of `Phono3py.init_phph_interaction` and
`Phono3pyJointDos` are not changed. The calculations run from `Phono3py` use the
q-direction at Gamma. However, `Phono3py.phph_interaction` itself does not use
it: a direct call of `Phono3py.phph_interaction.set_grid_point` for Gamma, which
used it before v4.15, now gives the calculation without NAC at Gamma. After a
calculation at Gamma with a q-direction, `Phono3py.phph_interaction` does not hold
the triplets and the interaction strength of that calculation. In both cases, use
`get_interaction_at_gamma`.

`Phono3py.phonons` and `Isotope.phonons` always return the phonons without NAC at
Gamma.

## Deprecated API: phonon solver with rotated eigenvectors

`Interaction.run_phonon_solver_with_eigvec_rotation()` and the
`solve_by_rotation` parameter of `Interaction.run_phonon_solver` are deprecated
and will be removed in v5.0. The function
`phono3py.phonon.solver.run_phonon_solver_with_eigvec_rotation` returns the
frequencies and eigenvectors.

## Deprecated parameter: `grid_points` of `run_phonon_solver`

The `grid_points` parameter of `Interaction.run_phonon_solver` and
`JointDos.run_phonon_solver` is deprecated and will be removed in v5.0. It has
no effect: the phonons on all grid points are solved. Remove it from the call.

## Deprecated API: `Interaction.delete_interaction_strength`

`Interaction.delete_interaction_strength()` is deprecated and will be removed in
v5.0. There is no replacement.

## Deprecated API: `set_permutation_symmetry` and `set_translational_invariance`

`Phono3py.set_permutation_symmetry()` and `Phono3py.set_translational_invariance()`
are deprecated and will be removed in v5.0. Use `Phono3py.symmetrize_fc2()` and
`Phono3py.symmetrize_fc3()`. The resulting force constants are not the same,
because the new methods apply both symmetries, three times alternately by default.

The deprecated methods do not support compact force constants. Since v4.15, they
raise a `RuntimeError` for them. In earlier versions, `set_translational_invariance`
gave wrong compact force constants without an error.

## Deprecated API: `Phono3py.force_constants`

`Phono3py.force_constants`, which returns fc2, is deprecated and will be removed in
v5.0. Use `Phono3py.fc2`.

## Deprecated: the C extension

The C extension, the legacy backend of phono3py, is deprecated and will be
removed in v5.0. The Rust backend, phonors, has been the default since v4.0.

Remove `--legacy-backend` from the command, `USE_LEGACY_BACKEND = .TRUE.` from
the configuration file, and `lang="C"` from `Phono3py`, `phono3py.load`,
`Phono3pyJointDos` and `Phono3pyIsotope`.

The phonons with the non-analytical term correction of Gonze and Lee are solved
by the Rust backend also with the C extension, because the C extension does not
have the real-space sum of the dipole-dipole interaction.

The LAPACKE solvers, `--pinv-solver=1` and `--pinv-solver=2`, need the C
extension and will be removed with it. Use `--pinv-solver=4`, the default, or
`--pinv-solver=5` instead.

## Deprecated: `--gruneisen` and its options

The option `--gruneisen` (`GRUNEISEN`) is deprecated and will be removed in
v5.0. The options `--band`, `--band-points`, `--qpoints` and `--ion-clamped`
(`BAND`, `BAND_POINTS`, `QPOINTS` and `ION_CLAMPED`) are used only with
`--gruneisen` and will be removed with it.

To calculate mode Gruneisen parameters, use the `Gruneisen` class from Python:

```python
import phono3py
from phono3py.phonon3.gruneisen import Gruneisen

ph3 = phono3py.load("phono3py_params.yaml")
gruneisen = Gruneisen(
    ph3.fc2, ph3.fc3, ph3.supercell, ph3.primitive, nac_params=ph3.nac_params
)
gruneisen.set_sampling_mesh([11, 11, 11], primitive_symmetry=ph3.primitive_symmetry)
gruneisen.run()
gruneisen.write("gruneisen")
```

Instead of `set_sampling_mesh`, use `set_band_structure` for band paths and
`set_qpoints` for a list of q-points. `ion_clamped=True` of `Gruneisen`
corresponds to `--ion-clamped`.

## Deprecated: `--gv-delta-q`

The option `--gv-delta-q` (`GV_DELTA_Q`) is deprecated and will be removed in
v5.0. Without it, group velocities are calculated with the analytical derivative
of the dynamical matrix.

To calculate group velocities with finite differences, pass `gv_delta_q` to
`Phono3py.run_thermal_conductivity`. This parameter is not deprecated.

## Deprecated: `--uplo` and `lapack_zheev_uplo`

The option `--uplo` (`LAPACK_ZHEEV_UPLO`) and the `lapack_zheev_uplo` parameter of
`Phono3py.init_phph_interaction`, `Phono3pyIsotope`, `Interaction`, `JointDos` and
`Isotope` are deprecated and will be removed in v5.0. They have had no effect since
phono3py v4.15. The option selected the upper or lower triangle of the dynamical
matrix used to solve the phonons. The matrix is Hermitian, so both give the same
phonons. The attribute `Interaction.lapack_zheev_uplo` is also deprecated.

## Deprecated: `--sym-fc3q` and `symmetrize_fc3q`

The option `--sym-fc3q` (`SYMMETRIZE_FC3_Q`) and the `symmetrize_fc3q` parameter of
`Phono3py.init_phph_interaction` and `Interaction` are deprecated and will be
removed in v5.0. The attribute `Interaction.symmetrize_fc3q` is also deprecated.

The option averages the ph-ph interaction strength over the permutations of the
three phonons. By default, the transformation of fc3 to reciprocal space is
averaged over the three atoms of each triplet. With this average, the strength is
already symmetric under the permutations when fc3 is symmetric under index
exchange. Removing `--sym-fc3q` then changes the results only within the rounding
errors.

The results change in the following two cases.

- The average over the three atoms is turned off by `--v2`
  (`FC3_R0_AVERAGE = .FALSE.`) or `make_r0_average=False`. Turn on the average to
  obtain symmetric strengths.
- fc3 is not symmetric under index exchange, for example because
  `--no-fc-symmetry` was used when fc3 was calculated. Calculate fc3 without
  `--no-fc-symmetry`, or call `Phono3py.symmetrize_fc3()` from Python.

In a thermal conductivity calculation, `--sym-fc3q` also turns on
{ref}`--full-pp <full_pp_option>`. Add `--full-pp` to the command if the averaged
ph-ph interaction strengths are needed.

## Deprecated: `--disp`

The option `--disp` is deprecated and will be removed in v5.0. Use `-d` or
`--displacement` instead, as in phonopy.

## Deprecated configuration file tags: `COMPACT_FC` and `MP`

These tags are deprecated and will be removed in v5.0. Replace them as follows:

| Deprecated | Replacement |
|---|---|
| `COMPACT_FC = .FALSE.` | `FULL_FORCE_CONSTANTS = .TRUE.` |
| `COMPACT_FC = .TRUE.` | None. This is the default, so remove the tag. |
| `MP` | `MESH` |

## Deprecated configuration file tags: `SYMMETRIZE_FC2` and `SYMMETRIZE_FC3_R`

These tags are deprecated and will be removed in v5.0. They have no effect, so
remove them from the configuration file. The results do not change.

By default, the `phono3py` command symmetrizes the force constants calculated by
the finite difference method. To turn it off, use `FC_SYMMETRY = .FALSE.` or
{ref}`--no-fc-symmetry <symmetrization_option>`.

## Getting all the v5.0 defaults now

To get the v5.0 result of a thermal conductivity calculation now, add `--v5` to
the command, or `V5 = .TRUE.` to the configuration file. They turn on all the
options whose defaults change, described on this page:

```bash
% phono3py --mesh 19 19 19 --br --isotope --v5
```

An option given explicitly takes priority over `--v5`. For example,
`--v5 --no-average-degenerate-weights` turns on the other options and turns off
the averaging over degenerate modes. See {ref}`--v5 <v5_option>`.

In v5.0, these options will be on by default. `--v5` and `V5` will still be
accepted there, so that a script with `--v5` runs without changes. They will
have no effect in v5.0 and a warning will be printed. They will be removed in
v6.0. After updating to v5.0, delete them from the scripts and the
configuration files.

From Python, pass each option. Pass `exclude_gamma_acoustic=True`,
`is_symmetry_adapted=True` and `average_degenerate_weights=True` to
`Phono3py.init_phph_interaction`, and
`use_isotope_two_sided_weights=True` to `Phono3py.run_thermal_conductivity`.

Tests that compare results with reference values made by v4.x will need new
reference values after v5.0, or these options turned off.
