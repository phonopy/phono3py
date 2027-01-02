(command_options)=

# Command options / Setting tags

(use_config_with_option)=

## Use of configuration file

Phono3py is operated with command options or with a configuration file that
contains setting tags. In this page, the command options are explained. Most of
command options have their respective setting tags.

A configuration file with setting tags like phonopy can be used instead of and
together with the command options. The setting tags are mostly equivalent to the
respective most command options, but when both are set simultaneously, the
command options are preferred. An example of configuration (e.g., saved in a
file `setting.conf`) is as follow:

```bash
DIM = 2 2 2
DIM_FC2 = 4 4 4
PRIMITIVE_AXES = 0 1/2 1/2 1/2 0 1/2 1/2 1/2 0
MESH = 11 11 11
BTERTA = .TRUE.
NAC = .TRUE.
READ_FC2 = .TRUE.
READ_FC3 = .TRUE.
CELL_FILENAME = POSCAR-unitcell
```

where the setting tag names are case insensitive. This is run by

```bash
% phono3py setting.conf [OPTIONS]
```

or

```bash
% phono3py [OPTIONS] -- setting.conf
```

When using `phono3py` (see also {ref}`phono3py_command`)

```bash
% phono3py --config setting.conf [OPTIONS]
```

```{contents}
:depth: 2
:local:
```

## Input cell file name

### `-c` (`CELL_FILENAME`)

This specifies input unit cell filename.

```bash
% phono3py-init -c POSCAR-unitcell [OPTIONS]
```

## Calculator interface

### `--qe` (`CALCULATOR = QE`)

Quantum espresso (pw) interface is invoked. See the detail at
{ref}`qe_interface`.

### `--crystal` (`CALCULATOR = CRYSTAL`)

CRYSTAL interface is invoked. See the detail at {ref}`crystal_interface`.

### `--turbomole` (`CALCULATOR = TURBOMOLE`)

TURBOMOLE interface is invoked. See the details at {ref}`turbomole_interface`.

## Utilities to create default input files

These options have no respective configuration file tags.

(cf3_option)=

### `--cf3` (command option only)

This is used to create `FORCES_FC3` from `phono3py_disp.yaml` and force
calculator outputs containing forces in supercells. `phono3py_disp.yaml` has to
be located at the current directory.

```bash
% phono3py-init --cf3 disp-{00001..00755}/vasprun.xml
```

```bash
% phono3py-init --cf3 supercell_out/disp-{00001..00111}/Si.out
```

````{note}
The calculator interface should be stored in `phono3py_disp.yaml`, so it is not
needed to set it manually. Command-line-options like `--qe` will be ignored. If
the calculator interface is missing from `phono3py_disp.yaml` but needed, please
update the `phono3py` section in the file as follows:

```yaml
phono3py:
  calculator: qe
```
````

(cf3_file_option)=

### `--cf3-file` (command option only)

This is used to create `FORCES_FC3` from a text file containing a list of
calculator output file names. `phono3py_disp.yaml` has to be located at the
current directory. The calculator interface is unnecessary to specify, see the
note at {ref}`--cf3 <cf3_option>`.

```bash
% phono3py-init --cf3-file file_list.dat
```

where `file_list.dat` contains file names that can be recognized from the
current directory and is expected to be like:

```bash
disp-00001/vasprun.xml
disp-00002/vasprun.xml
disp-00003/vasprun.xml
disp-00004/vasprun.xml
...
```

The order of the file names is important. This option may be useful to be used
together with `--cutoff-pair` option.

(cf2_option)=

### `--cf2` (command option only)

This is used to create `FORCES_FC2` similarly to `--cf3` option.
`phono3py_disp.yaml` has to be located at the current directory. This is
optional. `FORCES_FC2` is necessary to run with `--dim-fc2` option. The
calculator interface is unnecessary to specify, see the note at {ref}`--cf3
<cf3_option>`.

```bash
% phono3py-init --cf2 disp_fc2-{00001..00002}/vasprun.xml
```

(cfz_option)=

### `--cfz` (command option only)

This is used to create `FORCES_FC3` and `FORCES_FC2` subtracting residual forces
combined with `--cf3` and `--cf2`, respectively. The calculator interface is
unnecessary to specify, see the note at {ref}`--cf3 <cf3_option>`.

In the following example, it is supposed that `disp3-00000/vasprun.xml` and
`disp2-00000/vasprun.xml` contain the forces of the perfect supercells. In ideal
case, these forces are zero, but often they are not. Here, this is called
"residual forces". Sometimes quality of force constants is improved in this way.

```bash
% phono3py-init --cf3 disp3-{00001..01254}/vasprun.xml --cfz disp3-00000/vasprun.xml
% phono3py-init --cf2 disp2-{00001..00006}/vasprun.xml --cfz disp2-00000/vasprun.xml
```

(fs2f2_option)=

### `--fs2f2` or `--force-sets-to-forces-fc2` (command option only)

`FORCES_FC2` is created from phonopy's `FORCE_SETS` file. Necessary yaml lines
for `phono3py_disp.yaml` is displayed as text.

```bash
% phono3py-init --fs2f2
```

(cfs_option)=

### `--cfs` or `--create-force-sets` (command option only)

Phonopy's `FORCE_SETS` is created from `FORCES_FC3` and `phono3py_disp.yaml`.

```bash
% phono3py-init --cfs
```

In conjunction with {ref}`--dim-fc2 <dim_fc2_option>`, phonopy's `FORCE_SETS` is
created from `FORCES_FC2` and `phono3py_disp.yaml` instead of `FORCES_FC3` and
`phono3py_disp.yaml`.

```bash
% phono3py-init --cfs --dim-fc2 4 4 4
```

(sp_option)=
### `--sp` or `--save-params`

Instead of `FORCES_FC3`, `phono3py_params.yaml` is generated. This option must
be used with `--cf3`, and optionally with `--cf2`. If the force calculator
supports reading energy of supercell, those are written into
`phono3y_params.yaml`. These energies are necessary for using `--pypolymlp`
option.

```bash
% phono3py-init --cf3 disp-{00001..00755}/vasprun.xml --sp
```

When using with `--cf2`, `--cf3` has to be specified simultaneously as below,

```bash
% phono3py-init --cf3 disp-{00001..00755}/vasprun.xml --cf2 disp_fc2-{00001..00002}/vasprun.xml --sp
```

## Supercell, primitive cell, masses, magnetic moments

(dim_option)=

### `--dim` (`DIM`)

**`phono3py` doesn't have this option.**

Supercell dimension is specified. See the detail at
<http://phonopy.github.io/phonopy/setting-tags.html#dim>. When
`phono3py_disp.yaml` is found in the current directory, it is read
automatically. Since supercell dimension is written in this file, `--dim` is
unnecessary to specify. For example, just

```bash
% phono3py
```

or

```bash
% phono3py --symfc
```

can be used to calculate force constants.

(dim_fc2_option)=

### `--dim-fc2` (`DIM_FC2`)

**`phono3py` doesn't have this option.**

Supercell dimension for 2nd order force constants (for harmonic phonons) is
specified. This is optional. When a proper `phono3py_disp.yaml` exists in the
current directory, this is unnecessary to be specified.

A larger and different supercell size for 2nd order force constants than that
for 3rd order force constants can be specified with this option. Often
interaction between a pair of atoms has longer range in real space than
interaction among three atoms. Therefore to reduce computational demand,
choosing larger supercell size only for 2nd order force constants may be a good
idea.

Using this option with `-d` option, the structure files (e.g. `POSCAR_FC2-xxxxx`
or equivalent files for the other interfaces) and `phono3py_disp.yaml` are
created. These are used to calculate 2nd order force constants for the larger
supercell size and these force calculations have to be done in addition to the
usual force calculations for 3rd order force constants.

```bash
% phono3py-init -d --dim 2 2 2 --dim-fc2 4 4 4 --pa auto -c POSCAR-unitcell
```

After the force calculations, `--cf2` option is used to create `FORCES_FC2`.

```bash
% phono3py-init --cf2 disp-{001,002}/vasprun.xml
```

To calculate 2nd order force constants for the larger supercell size,
`FORCES_FC2` and `phono3py_disp.yaml` are necessary. `phono3py` reads the
supercell size for the 2nd order force constants from `phono3py_disp.yaml`.
`fc2.hdf5` created as a result of running phono3py contains the 2nd order force
constants with larger supercell size. The filename is the same as that created
without using `--dim-fc2` option.

```bash
% phono3py [OPTIONS]
```

(pa_option)=

### `--pa`, `--primitive-axes` (`PRIMITIVE_AXES`)

Transformation matrix from a non-primitive cell to the primitive cell. See
phonopy `PRIMITIVE_AXES` tag (`--pa` option) at [primitive-axis
(phonopy)](https://phonopy.github.io/phonopy/setting-tags.html#primitive-axes-or-primitive-axis).
When `phono3py_disp.yaml` contains this information and `phono3py_disp.yaml` is
read when running `phono3py` or `phono3py` command, this is unnecessary to
be specified.

### `--mass` (`MASS`)

Atomic masses of **primitive cell** are overwritten. See more details in
[phonopy web page](https://phonopy.github.io/phonopy/setting-tags.html#mass).

### `--magmom` (`MAGMOM`)

Magnetic moments of **unit cell** are specified. This information is used to find crystal symmetry. See more details in [phonopy
web page](https://phonopy.github.io/phonopy/setting-tags.html#magmom).

## Displacement creation

(create_displacements_option)=

### `-d` or `--displacement` (`CREATE_DISPLACEMENTS = .TRUE.`)

**`phono3py` doesn't have this option.**

Supercells with displacements and `phono3py_disp.yaml` are created. Using with
`--amplitude` option, atomic displacement distances are controlled. With this
option, files for supercells with displacements and `phono3py_disp.yaml` file
are created.

It is recommended to use this option with `--pa auto` option to store
information about primitive cell (`primitive_matrix` key) in
`phono3py_disp.yaml`, e.g.,

```bash
% phono3py-init -c POSCAR-unitcell -d --dim 2 2 2 --dim-fc2 4 4 4 --pa auto
```

(random_displacements_option)=
### `--rd` (`RANDOM_DISPLACEMENTS`), `--rd-fc2` (`RANDOM_DISPLACEMENTS_FC2`) and `--random-seed` (`RANDOM_SEED`)

See also {ref}`random-displacements`.

Random directional displacements are generated for fc3 and fc2 supercells by
`--rd` and `--rd-fc2`, respectively. `--rd auto` can estimate a possible number
of supercells required (see {ref}`rd_number_estimation_factor_option`).
`--amplitude` and `--random-seed` options may be used together. These are used
in the equivalent way to [`--rd` of
phonopy](https://phonopy.github.io/phonopy/setting-tags.html#random-displacements).

Like `-d` option, it is recommended to specify `--pa auto` together with `--rd`
and/or `--rd-fc2`,

```bash
% phono3py-init -c POSCAR-unitcell --dim 2 2 2 --dim-fc2 4 4 4 --rd 100 --rd-fc2 2 --pa auto
```

(rd_number_estimation_factor_option)=
### `--rd-auto-factor` (`RD_NUMBER_ESTIMATION_FACTOR`)

This scales the number of supercells generated by `--rd auto` by the specified
factor.

See
[RD_NUMBER_ESTIMATION_FACTOR](https://phonopy.github.io/phonopy/setting-tags.html#rd-number-estimation-factor).

(amplitude_option)=

### `--amplitude` (`DISPLACEMENT_DISTANCE`)

**`phono3py` doesn't have this option.**

Atomic displacement distance is specified. This value may be increased for the
weak interaction systems and decreased when the force calculator is numerically
very accurate.

The default value depends on calculator. See
{ref}`default_displacement_distance_for_calculator`.

(fc_calculator_option)=

### `--fc-calc`, `--fc-calculator` (`FC_CALCULATOR`)

Choice of force constants calculator.

```bash
% phono3py --fc-calc symfc ...
```

To use different force constants calculators for fc2 and fc3

```bash
% phono3py --fc-calc "symfc|" ...
```

Those for fc2 and fc3 are separated by `|` such as `symfc|` . Blank means to
employ the finite difference method for systematic displacements generated by
the option `-d`.

(fc_calculator_options_option)=

### `--fc-calc-opt`, `--fc-calculator-options` (`FC_CALCULATOR_OPTIONS`)

Special options for force constants calculators.

```bash
% phono3py --fc-calc-opt "cutoff=8" ...
```

Similarly to `--fc-calc`, `|` can be used to separated those for fc2 and fc3.

#### Options for symfc

* cutoff : cutoff pair distance beyond that third-order force constants are zero
  (fc3 only).
* use_mkl : sparse_dot_mkl is employed when it is available.
* penalty (**New in v4.13**) : The least-squares fit of the force constants is
  solved by ridge regression with this value as the penalty. Without it, symfc
  stops with an error when the displacement-force dataset does not determine
  all the force constants; the remedy is to add supercells with displacements.
  The use of `penalty` is not encouraged in general, because the force
  constants then depend on its value, and even a small value can change them
  much.

fc3 is solved together with fc2 in the supercell for fc3 using the options for
fc3 (after `|`), so `penalty` given there applies to both. With
{ref}`--dim-fc2 <dim_fc2_option>`, fc2 in its own supercell is solved
separately using the options for fc2 (before `|`). For example, with
`--dim-fc2`,

```bash
% phono3py --symfc --fc-calc-opt "|penalty = 1e-8" ...
```

uses the penalty only in the fit of fc3, and fc2 is solved without it.

### `--symfc` and `--alm`

These are shortcuts of `--fc-calc symfc` and `--fc-calc alm`, respectively.

The option `--sym-fc` of earlier versions, which symmetrized force constants, is
different from `--symfc`. It is no longer accepted.

Refer to the [symfc](https://phonopy.github.io/phonopy/setting-tags.html#symfc)
and [alm](https://phonopy.github.io/phonopy/setting-tags.html#alm) sections in
the Phonopy documentation for additional details.

## Force constants

(full_fc_option)=

### `--full-fc` (`FULL_FORCE_CONSTANTS = .TRUE.`)

When creating force constants from `FORCES_FC3` and/or `FORCES_FC2`, the
compact-array format is used by default. The shape of the data array is
`(num_patom, num_satom)` for fc2 and `(num_patom, num_satom, num_satom)` for
fc3, where `num_patom` and `num_satom` are the numbers of atoms in the primitive
cell and supercell. With `--full-fc`, the full-size arrays are computed instead,
where `num_patom` is replaced by `num_satom`. The compact form reduces data
size, and the reduction grows with supercell dimension. If the input crystal
structure has centring, {ref}`--pa <pa_option>` is necessary to have the
smallest data size. In this case, `--pa` option has to be specified on reading.
Otherwise phono3py can recognize if `fc2.hdf5` and `fc3.hdf5` are compact or
full automatically. The results with and without `--full-fc` are slightly
different when force constants are symmetrized in the simple way described in
{ref}`--no-fc-symmetry <symmetrization_option>`, because this symmetrization is
not perfect.

```bash
% phono3py --full-fc
```

The tag `COMPACT_FC = .FALSE.`, which is the same as
`FULL_FORCE_CONSTANTS = .TRUE.`, is deprecated and will be removed in v5.0.

(compact_fc_option)=

### `--cfc` or `--compact-fc` (removed in v4)

These options were removed in v4, because compact force constants are the
default. Phono3py stops with an error message when one of them is given. Use
`--full-fc` to calculate force constants in the full-array format.

(symmetrization_option)=

### `--no-fc-symmetry` (`FC_SYMMETRY = .FALSE.`)

By default, second- and third-order force constants are symmetrized after they
are calculated from displacements and forces by the finite difference method
(`traditional`). With `--no-fc-symmetry`, they are not symmetrized. This option
has no effect on force constants calculated by symfc or ALM, because phono3py
does not apply this symmetrization to them.

In this symmetrization, the index exchange of real space force constants and
translational invariance symmetry are applied in a simple way. It just removes
drift force constants evenly from all elements and then averages the elements
that are equivalent by index exchange. Therefore the different symmetries are
not simultaneously enforced. For better symmetrization, it is recommended to use
an external force constants calculator like symfc or ALM.

The options `--fc-symmetry`, `--sym-fc2` and `--sym-fc3r` of earlier versions are
no longer accepted.

### `--symfc-projector` (`USE_SYMFC_PROJECTOR = .TRUE.`)

Symmetrize force constants using the symfc projector instead of the traditional
approach. This applies both when force constants are computed from displacements
and when they are read from existing `fc3.hdf5` / `fc2.hdf5` files. In the
latter case, the symmetrized force constants are written back to those files.

```bash
% phono3py phono3py.yaml --symfc-projector
```

### `--cutoff-fc3` or `--cutoff-fc3-distance` (`CUTOFF_FC3_DISTANCE`)

This option is **not** used to reduce number of supercells with displacements,
but this option is used to set zero in elements of given third-order force
constants. The zero elements are selected by the condition that any
pair-distance of atoms in each atom triplet is larger than the specified cut-off
distance.

If one wants to reduce number of supercells, the first choice is to reduce the
supercell size and the second choice is using `--cutoff-pair` option.

(cutoff_pair_option)=

### `--cutoff-pair` or `--cutoff-pair-distance` (`CUTOFF_PAIR_DISTANCE`)

This option works in two ways.

When using with `-d` options, a cutoff pair-distance in a supercell is used to
reduce the number of necessary supercells with displacements to obtain third
order force constants. As the drawback, a certain number of
third-order-force-constants elements are abandoned or computed with less
numerical accuracy. More details are found at {ref}`command_cutoff_pair`.

When using with an external force constants calculator, `--cutoff-pair VAL` works
equivalent to `--fc-calc-opt "cutoff=VAL"`.

### `--alm`

This invokes ALM as the force constants calculator for fc2 and fc3. See the
detail at
[phonopy documentation](https://phonopy.github.io/phonopy/setting-tags.html#alm).
This option is useful for fitting random displacement dataset or MD data to
force constants. Phono3py doesn't provide command-line interface to generate
random displacements. Instead simply
[phonopy can be used for this purpose](https://phonopy.github.io/phonopy/setting-tags.html#random-displacements),
because `FORCE_SETS` in the type-II format obtained using phonopy can be used as
`FORCES_FC3` and `FORCES_FC2` just renaming the file name.

## Reciprocal space sampling mesh and grid points, and band indices

### `--mesh` (`MESH` or `MESH_NUMBERS`)

Mesh sampling grids in reciprocal space are generated with the specified
numbers. This mesh is made along reciprocal axes and is always Gamma-centered.
Except for that this mesh is always Gamma-centered, this works in the same way
as written
[here](https://phonopy.github.io/phonopy/setting-tags.html#mesh-mp-or-mesh-numbers).

(gp_option)=

### `--gp` (`GRID_POINTS`)

Grid points are specified by their unique indices, e.g., for selecting the
q-points where imaginary parts of self energies are calculated. For thermal
conductivity calculation, this can be used to distribute its calculation over
q-points (see {ref}`workload_distribution`).

Indices of grid points are specified by space or comma (`,`) separated numbers.
The mapping table between grid points to its indices is obtained by running with
`--loglevel=2` option.

```bash
% phono3py --mesh 19 19 19 --br --write-gamma --gp 0 1 2 3 4 5
```

where `--gp 0 1 2 3 4 5` can be also written `--gp="0,1,2,3,4,5"`. `--ga`
option below can be used similarly for the same purpose.

(ga_option)=

### `--ga` (`GRID_ADDRESSES`)

This is used to specify grid points like `--gp` option but in their addresses
represented by integer numbers. For example with `--mesh 16 16 16`, a q-point
of (0.5, 0.5, 0.5) is given by `--ga 8 8 8`. The values have to be integers.
If you want to specify the point on a path,
`--ga 0 0 0 1 1 1 2 2 2 3 3 3 ...`, where each three values are recognized as
a grid point. The grid points given by `--ga` option are translated to grid
point indices as given by `--gp` option, and the values given by `--ga` option
will not be shown in log files.

(bi_option)=

### `--bi` (`BAND_INDICES`)

Band indices are specified. The calculated values at indices separated by space
are averaged, and those separated by comma are separately calculated. The output
file name will be, e.g., `gammas-mxxx-gxx(-sx)-bx.dat` where `bxbx...` shows the
band indices where the values are calculated and summed and averaged over those
bands.

```bash
% phono3py --mesh 16 16 16 --gp 34 --bi "4 5, 6"
```

This option may be also useful to distribute the computational demand such like
that the unit cell is large and the calculation of phonon-phonon interaction is
heavy.

(wgp_option)=

### `--wgp` (command option only)

Irreducible grid point indices and related information are written into
`ir_grid_points.yaml`. This information may be used when we want to distribute
thermal conductivity calculation into small pieces or to find specific grid
points to calculate imaginary part of self energy, for which
{ref}`--gp option <gp_option>` can be used to specify the grid point indices.

`grid_address-mxxx.hdf5` is also written. This file contains all the grid points
and their grid addresses in integers. Q-points corresponding to grid points are
calculated divided these integers by sampling mesh numbers for respective
reciprocal axes.

```bash
% phono3py --mesh 19 19 19 --wgp
```

(stp_option)=

### `--stp` (command option only)

Numbers of q-point triplets to be calculated for irreducible grid points for
specified sampling mesh numbers are shown. This can be used to estimate how
large a calculation is. Only those for specific grid points are shown by using
with `--gp` or `--ga` option.

```bash
% phono3py --mesh 19 19 19 --stp --gp 20
```

## Brillouin zone integration

(thm_option)=

### `--thm` (`TETRAHEDRON = .TRUE.`)

Tetrahedron method is used for calculation of imaginary part of self energy.
This is the default option. Therefore it is not necessary to specify this unless
both results by tetrahedron method and smearing method in one time execution are
expected.

(symmetrize_tetrahedra_option)=

### `--symmetrize-tetrahedra` (`SYMMETRIZE_TETRAHEDRA = .TRUE.`)

The tetrahedron method divides the space around each grid point into 24
tetrahedra. The tetrahedra are cut along one of the four main diagonals of the
grid, and the same diagonal is used at every grid point.

Take a grid point $\mathbf{q}$ and a point-group operation $R$, which maps
$\mathbf{q}$ to the symmetrically equivalent grid point $R\mathbf{q}$. Rotating
the 24 tetrahedra around $\mathbf{q}$ by $R$ gives 24 tetrahedra around
$R\mathbf{q}$, and they are cut along the rotated diagonal. The 24 tetrahedra
used around $R\mathbf{q}$ in the calculation are cut along the fixed diagonal,
which is in general a different one. The two sets of tetrahedra around
$R\mathbf{q}$ are therefore different, and the integration weights at
$\mathbf{q}$ and $R\mathbf{q}$ can differ.

With this option, the 24 tetrahedra around each grid point are rotated by each
point-group operation. The integration weights are calculated with each of the
rotated sets of 24 tetrahedra, and their average is used. The averaged
integration weights at $\mathbf{q}$ and $R\mathbf{q}$ are equal. The number of
tetrahedra in the integration is multiplied by the number of different sets of
24 tetrahedra.

The average is used for the imaginary part of the self energy, the thermal
conductivity, the joint density of states and the isotope scattering. The
option is off by default, and `--no-symmetrize-tetrahedra` turns it off
explicitly. The option cannot be combined with `--legacy-backend`, which
selects the C implementation.

(exclude_gamma_acoustic_option)=

### `--exclude-gamma-acoustic` (`EXCLUDE_GAMMA_ACOUSTIC = .TRUE.`)

The frequencies of the three acoustic modes at the Gamma point are zero in
theory. In a calculation, they have small nonzero values from rounding, and
these values depend on the linear algebra library. With this option, the three
frequencies at the Gamma point with the smallest absolute values are set to
zero after the phonons are solved.

This option changes the default cutoff frequency. Phonon modes with frequencies
below the cutoff frequency are excluded from the calculation. The cutoff
frequency is given in THz by `--cutoff-frequency` (`CUTOFF_FREQUENCY`).

- Without `--exclude-gamma-acoustic`, the default cutoff frequency is 0.01 THz.
  The acoustic modes at the Gamma point are excluded, because their frequencies
  are normally much smaller than 0.01 THz.
- With `--exclude-gamma-acoustic`, the default cutoff frequency is 0. The
  frequencies of the acoustic modes at the Gamma point are set to zero, and a
  positive cutoff frequency is not needed for these modes.

Imaginary modes have negative frequencies, and they are excluded with both
default values. A mode with a frequency between 0 and 0.01 THz is excluded with
the default of 0.01 THz and included with the default of 0. To exclude such
modes together with `--exclude-gamma-acoustic`, give the cutoff frequency
explicitly, for example `--cutoff-frequency 0.01`.

The option is off by default, and `--no-exclude-gamma-acoustic` turns it off
explicitly.

(symmetry_adapted_option)=

### `--symmetry-adapted` (`SYMMETRY_ADAPTED = .TRUE.`)

At some q-points, two or three phonon modes have the same frequency because of
crystal symmetry. These modes are degenerate. Several quantities, such as the
imaginary part of the self energy, are averaged over each set of degenerate
modes, so phono3py has to find these sets.

Without this option, two modes at a q-point are taken as degenerate when the
difference of their frequencies is smaller than a threshold. The threshold is a
small value chosen for convenience, such as 0.0001 THz, and it has no physical
meaning. Two modes that are not degenerate by symmetry are also taken as
degenerate when their frequencies happen to be close. With this option, no
threshold of frequency is used. The degenerate modes are found from the symmetry
of the q-point, and the modes of one degenerate set have the same frequency. The
method is described in the
[phonopy documentation](https://phonopy.github.io/phonopy/symmetry-adapted-modes.html).

The option is used for the phonons on the sampling mesh of the ph-ph
interaction, the joint density of states and the isotope scattering. It is not
used with `--nac-method wang`, with {ref}`--read-phonon <read_phonon_option>`,
or when the cell given by {ref}`--pa <pa_option>` is not primitive. These
settings are normally not recommended.

The option is off by default, and `--no-symmetry-adapted` turns it off
explicitly. It will be on by default in v5.0, see {ref}`migration_v5`.

(average_degenerate_weights_option)=

### `--average-degenerate-weights` (`AVERAGE_DEGENERATE_WEIGHTS = .TRUE.`)

At some q-points, two or three phonon modes have the same frequency. These
modes are degenerate. Any orthonormal combination of their eigenvectors is also
a set of eigenvectors, and the combination returned by the eigenvalue solver
depends on the linear algebra library.

The imaginary part of the self energy of a phonon mode is a sum over pairs of
modes at $\mathbf{q}'$ and $\mathbf{q}''$. Each pair contributes its ph-ph
interaction strength multiplied by an integration weight. When the degenerate
modes at $\mathbf{q}'$ have the same integration weight, their summed
contribution does not depend on the choice of eigenvectors.

The tetrahedron method computes the integration weight of a mode from the
frequencies of the same band index at the neighbouring grid points. At the
neighbouring grid points the modes are in general not degenerate, so the
degenerate modes at $\mathbf{q}'$ get different integration weights. The
imaginary part of the self energy then depends on the choice of eigenvectors at
$\mathbf{q}'$ and $\mathbf{q}''$, and so on the linear algebra library.

With this option, the integration weights are averaged over each set of
degenerate modes at $\mathbf{q}'$ and over each set at $\mathbf{q}''$. The
imaginary part of the self energy then does not depend on the choice of
eigenvectors at $\mathbf{q}'$ and $\mathbf{q}''$.

The isotope scattering rate is a sum over the modes at $\mathbf{q}'$ of the
overlap of the eigenvectors multiplied by an integration weight, and has the
same dependence. With this option, the integration weights are averaged over
each set of degenerate modes at $\mathbf{q}'$ and over each set of degenerate
modes at the phonon mode of interest. The isotope scattering rates of
degenerate modes are averaged with and without this option, as the imaginary
parts of the self energy are.

The averaged weights are used for the imaginary part of the self energy, the
isotope scattering and the thermal conductivity. The joint density of states
does not use this option. With `--sigma`, the option has no effect,
because the Gaussian function gives degenerate modes the same weight.

For the isotope scattering, use this option together with
{ref}`--exclude-gamma-acoustic <exclude_gamma_acoustic_option>`. Without it,
the three acoustic modes at the Gamma point have small nonzero frequencies, and
the modes with frequencies below the cutoff frequency are left out. Which modes
are left out depends on the eigenvectors.

The option is recommended for new calculations. It is off by default, and
`--no-average-degenerate-weights` turns it off explicitly. It will be on by
default in v5.0, see {ref}`migration_v5`.

(isotope_two_sided_weights_option)=

### `--isotope-two-sided-weights` (`ISOTOPE_TWO_SIDED_WEIGHTS = .TRUE.`)

The isotope scattering rate of a phonon mode at $\mathbf{q}$ is calculated with
the integration weights of the tetrahedron method at the frequency of that mode.
The vertices of the tetrahedra include $\mathbf{q}$ itself and the grid points
that are symmetrically equivalent to $\mathbf{q}$. At these vertices, the
frequencies of the same band are equal to the frequency of the mode in theory.

In a calculation, the phonons at each grid point are solved separately, and
these frequencies differ by rounding errors of about $10^{-14}$ THz. The
frequency of the mode can then be slightly below some of these vertex
frequencies and slightly above others. The tetrahedron method uses different
formulas below and above a vertex frequency, so the integration weights of some
modes depend on the rounding errors. The isotope scattering rates of these modes
can therefore differ between computers.

With this option, the integration weights are calculated at the frequency of
the mode shifted by $-10^{-12}$ THz and by $+10^{-12}$ THz, and their average is
used. The shift is much larger than the rounding errors, so the shifted
frequencies are below and above all these vertex frequencies. The integration
weights then do not depend on the rounding errors. In a test with Si and a
$9\times 9\times 9$ mesh, this option changed the lattice thermal conductivity
with isotope scattering from 97.08 to 96.99 W/m-K.

The option is used only for the isotope scattering, and it has no effect with
`--sigma`. The option is recommended for new calculations with isotope
scattering. It is off by default, and `--no-isotope-two-sided-weights` turns it
off explicitly. It will be on by default in v5.0, see {ref}`migration_v5`.

% CHANGE-AT-V5: say that this option has no effect.
% REMOVE-AT-V6: delete this section.

(v5_option)=

### `--v5` (`V5 = .TRUE.`)

Some options are off by default in v4.x and will be on by default in v5.0. The
option `--v5` turns on all of them:

- {ref}`--exclude-gamma-acoustic <exclude_gamma_acoustic_option>`
- {ref}`--symmetry-adapted <symmetry_adapted_option>`
- {ref}`--average-degenerate-weights <average_degenerate_weights_option>`
- {ref}`--isotope-two-sided-weights <isotope_two_sided_weights_option>`

```bash
% phono3py --mesh 19 19 19 --br --isotope --v5
```

Because `--exclude-gamma-acoustic` is turned on, the default cutoff frequency
becomes 0 instead of 0.01 THz.

An option in this list that is given explicitly takes priority over `--v5`. For
example, `--v5 --no-average-degenerate-weights` turns on the other options in
the list and turns off the averaging over degenerate modes. In a configuration
file, `V5 = .TRUE.` works in the same way, and a tag such as
`AVERAGE_DEGENERATE_WEIGHTS = .FALSE.` in the same file takes priority over it.

The Python API has no option that corresponds to `--v5`. From Python, pass each
option, see {ref}`migration_v5`.

In v5.0, the options in this list will be on by default. `--v5` and `V5` will
still be accepted there, but they will have no effect and a warning will be
printed. They will be removed in v6.0.

(sigma_option)=

### `--sigma` (`SIGMA`)

$\sigma$ value of Gaussian function for smearing when calculating imaginary part
of self energy.

Multiple $\sigma$ values are also specified by space separated numerical values.
This is used when we want to test several $\sigma$ values simultaneously.

(sigma_cutoff_option)=

### `--sigma-cutoff` (`SIGMA_CUTOFF_WIDTH`)

The tails of the Gaussian functions that are used to replace delta functions in
the equation shown at {ref}`--full-pp <full_pp_option>` are cut with this
option. The value is specified in number of standard deviation.
`--sigma-cutoff 5` gives the Gaussian functions to be cut at $5\sigma$. Using
this option scarifies the numerical accuracy. So the number has to be carefully
tested. But computation of phonon-phonon interaction strength becomes much
faster in exchange for it.

(full_pp_option)=

### `--full-pp` (`FULL_PP = .TRUE.`)

For thermal conductivity calculation using the linear tetrahedron method (from
version 1.10.5) and smearing method with `--sigma-cutoff` (from version 1.12.3),
only necessary elements (i.e., that have non-zero delta functions) of
phonon-phonon interaction strength,
$\bigl|\Phi_{-\lambda\lambda'\lambda''}\bigl|^2$, is calculated due to delta
functions in calculation of $\Gamma_\lambda(\omega)$,

$$
\Gamma_\lambda(\omega) = \frac{18\pi}{\hbar^2}
 \sum_{\lambda' \lambda''}
 \bigl|\Phi_{-\lambda\lambda'\lambda''}\bigl|^2
 \left\{(n_{\lambda'}+ n_{\lambda''}+1)
  \delta(\omega-\omega_{\lambda'}-\omega_{\lambda''}) \right.
  + (n_{\lambda'}-n_{\lambda''})
 \left[\delta(\omega+\omega_{\lambda'}-\omega_{\lambda''})
- \left. \delta(\omega-\omega_{\lambda'}+\omega_{\lambda''})
\right]\right\}.
$$

But using this option, full elements of phonon-phonon interaction strength are
calculated and averaged phonon-phonon interaction strength ($P_{\mathbf{q}j}$,
see {ref}`--ave-pp <ave_pp_option>`) is also given and stored.

(LTC_options)=

## Methods to solve phonon Boltzmann equation and inter-band transport

### `--br` (`BTERTA = .TRUE.`)

Run calculation of lattice thermal conductivity tensor with the single mode
relaxation time approximation (RTA) and linearized phonon Boltzmann equation.
Without specifying `--gp` (or `--ga`) option, all necessary phonon lifetime
calculations for grid points are sequentially executed and then thermal
conductivity is calculated under RTA. The thermal conductivity and many related
properties are written into `kappa-mxxx.hdf5`.

With `--gp` (or `--ga`) option, phonon lifetimes on the specified grid points
are calculated. To save the results, `--write-gamma` option has to be specified
and the physical properties belonging to the grid points are written into
`kappa-mxxx-gx(-sx).hdf5`.

### `--lbte` (`LBTE = .TRUE.`)

Run calculation of lattice thermal conductivity tensor with a direct solution of
linearized phonon Boltzmann equation. The basis usage of this option is
equivalent to that of `--br`. More detail is documented at
{ref}`direct_solution`.

### `--tt`, `--transport-type` (`TRANSPORT_TYPE`)

Select the transport formulation used to evaluate the inter-band
contributions to the thermal conductivity. This option is combined with `--br`
(RTA) or `--lbte` (direct solution). Without `--tt`, the standard particle-like
formulation is used. The built-in variants `njc23` and `ibdb19` are
experimental.
`wte` invokes the external phono3py-wte plugin. More detail is documented at
{ref}`inter_band_transport`.

### `--degenerate-intraband` (`DEGENERATE_INTRABAND`)

Experimental. Select how the intra-band part of the thermal conductivity is
formed at sets of degenerate bands, with `--br` and `--tt njc23` or `--tt
ibdb19`. The choices are `n0` (default), `direction-mean` and `intra-set`. The
total thermal conductivity is the same for every choice. More detail is
documented at {ref}`degenerate_intraband`.

## Scattering

### `--isotope` (`ISOTOPE =.TRUE.`)

Phonon-isotope scattering is calculated based on the formula by Shin-ichiro
Tamura, Phys. Rev. B, **27**, 858 (1983). Mass variance parameters are read from
database of the natural abundance data for elements, which refers Laeter _et
al._, Pure Appl. Chem., **75**, 683 (2003).

```bash
% phono3py -v --mesh 32 32 20 --br --isotope
```

### `--mass-variances` or `--mv` (`MASS_VARIANCES`)

Mass variance parameters are specified by this option to include phonon-isotope
scattering effect in the same way as `--isotope` option. For example of GaN,
this may be set like `--mv 1.97e-4 1.97e-4 0 0`. The number of elements has to
correspond to the number of atoms in the primitive cell.

Isotope effect to thermal conductivity may be checked first running without
isotope calculation:

```bash
% phono3py -v --mesh 32 32 20 --br
```

Then running with isotope calculation:

```bash
% phono3py -v --mesh 32 32 20 --br --read-gamma --mv 1.97e-4 1.97e-4 0 0
```

In the result hdf5 file, currently isotope scattering strength is not written
out, i.e., `gamma` is still imaginary part of self energy of ph-ph scattering.

(boundary_mfp_option)=

### `--boundary-mfp`, `--bmfp` (`BOUNDARY_MFP`)

A most simple phonon boundary scattering treatment is included. $v_g/L$ is just
used as the scattering rate, where $v_g$ is the group velocity and $L$ is the
boundary mean free path. The value is given in micrometer. The default value, 1
metre, is just used to avoid divergence of phonon lifetime and the contribution
to the thermal conductivity is considered negligible.

(ave_pp_option)=

### `--ave-pp` (`USE_AVE_PP = .TRUE.`)

Averaged phonon-phonon interaction strength ($P_{\mathbf{q}j}=P_\lambda$) is
used to calculate imaginary part of self energy in thermal conductivity
calculation. $P_\lambda$ is defined as

$$
P_\lambda = \frac{1}{(3n_\text{a})^2}\sum_{\lambda'
\lambda''}|\Phi_{\lambda \lambda' \lambda''}|^2,
$$

where $n_\text{a}$ is the number of atoms in unit cell. This is roughly constant
with respect to the sampling mesh density for converged
$|\Phi_{\lambda \lambda' \lambda''}|^2$. Then for all $\mathbf{q}',j',j''$,

$$
|\Phi_{\mathbf{q}j,\mathbf{q}'j',\mathbf{G-q-q'}j''}|^2 :=
P_{\mathbf{q}j} / N,
$$

where $N$ is the number of grid points on the sampling mesh.
$\Phi_{\lambda \lambda' \lambda''} \equiv 0$ unless
$\mathbf{q} + \mathbf{q}' + \mathbf{q}'' = \mathbf{G}$.

<!-- See also references {cite}`Togo-PRB-2015,Mizokami-PRB-2018`. -->

See also {ref}`reference papers <ave_pp_reference>`.

This option works only when `--read-gamma` and `--br` options are activated
where the averaged phonon-phonon interaction that is read from
`kappa-mxxx(-sx-sdx).hdf5` file is used if it exists in the file. Therefore the
averaged phonon-phonon interaction has to be stored before using this option
(see {ref}`--full-pp <full_pp_option>`). The calculation result **overwrites**
`kappa-mxxx(-sx-sdx).hdf5` file. Therefore the original
`kappa-mxxx(-sx-sdx).hdf5` file should be backed up.

First, run full conductivity calculation,

```bash
% phono3py -v --mesh 32 32 20 --br
```

Then

```bash
% phono3py -v --mesh 32 32 20 --br --read-gamma --ave-pp -o ave_pp
```

### `--const-ave-pp` (`CONST_AVE_PP = .TRUE.`)

Averaged phonon-phonon interaction ($P_{\mathbf{q}j}$) is replaced by this
constant value and $|\Phi_{\lambda \lambda'
\lambda''}|^2$ are set as written in
{ref}`--ave-pp <ave_pp_option>` for thermal conductivity calculation. This
option works only when `--br` options are activated. Therefore third-order force
constants are not necessary to input. The physical unit of the value is
$\text{eV}^2$.

<!-- See also references {cite}`Togo-PRB-2015,Mizokami-PRB-2018`. -->

See also {ref}`reference papers <ave_pp_reference>`.

```bash
% phono3py -v --mesh 32 32 20 --br --const-ave-pp 1e-10
```

(normal_umklapp_option)=

### `--nu` (`N_U = .TRUE.`)

Integration over q-point triplets for the calculation of
$\Gamma_\lambda(\omega_\lambda)$ is made separately for normal
$\Gamma^\text{N}_\lambda(\omega_\lambda)$ and Umklapp
$\Gamma^\text{U}_\lambda(\omega_\lambda)$ processes. The sum of them is usual
$\Gamma_\lambda(\omega_\lambda) =
\Gamma^\text{N}_\lambda(\omega_\lambda) +
\Gamma^\text{U}_\lambda(\omega_\lambda)$
and this is used to calculate thermal conductivity in single-mode RTA. The
separation, i.e., the choice of G-vector, is made based on the first Brillouin
zone. See {ref}`iofile_kappa_hdf5_gamma_NU`.


### `--scattering-event-class` (`SCATTERING_EVENT_CLASS`)

Scattering event class of imaginary part of self energy is specified by `1` or
`2`. This only works with {ref}`ise_option` option. The classes 1 and 2 are
given by

$$
\begin{align*}
 \Gamma_\lambda^{(1)}(\omega) = \frac{18\pi}{\hbar^2}
 \sum_{\lambda_1 \lambda_2}
 \bigl|\Phi_{-\lambda\lambda_1\lambda_2}\bigl|^2
 (n_{\lambda_1}-n_{\lambda_2})
 \left[\delta(\omega+\omega_{\lambda_1}-\omega_{\lambda_2})
 - \delta(\omega-\omega_{\lambda_1}+\omega_{\lambda_2})
 \right]
 \end{align*}
$$

and

$$
\begin{align*}
 \Gamma_\lambda^{(2)}(\omega) = \frac{18\pi}{\hbar^2}
 \sum_{\lambda_1 \lambda_2}
 \bigl|\Phi_{-\lambda\lambda_1\lambda_2}\bigl|^2
(n_{\lambda_1}+ n_{\lambda_2}+1)
 \left[ \delta(\omega-\omega_{\lambda_1}-\omega_{\lambda_2})
 - \delta(\omega + \omega_{\lambda_1} + \omega_{\lambda_2}) \right]
 \end{align*},
$$

respectively, and

$$
\Gamma_\lambda(\omega) = \Gamma_\lambda^{(1)}(\omega) + \Gamma_\lambda^{(2)}(\omega).
$$

## Temperature

(ts_option)=

### `--ts` (`TEMPERATURES`): Temperatures

Specific temperatures are specified by `--ts`.

```bash
% phono3py -v --mesh 11 11 11 --br --ts 200 300 400
```

### `--tmax`, `--tmin`, `--tstep` (`TMAX`, `TMIN`, `TSTEP`)

Temperatures at equal interval are specified by `--tmax`, `--tmin`, `--tstep`.
See phonopy's document for the same tags at
<http://phonopy.github.io/phonopy/setting-tags.html#tprop-tmin-tmax-tstep>.

```bash
% phono3py -v --mesh 11 11 11 --br --tmin 100 --tmax 1000 --tstep 50
```

## Non-analytical term correction

(nac_option)=

### `--nac` (`NAC = .TRUE.`)

Non-analytical term correction for harmonic phonons. Like as phonopy, `BORN`
file has to be put on the same directory. Always the default value of unit
conversion factor is used even if it is written in the first line of `BORN`
file.

### `--q-direction` (`Q_DIRECTION`)

This is used with `--nac` to specify reciprocal-space direction at
$\mathbf{q}\rightarrow \mathbf{0}$. See the detail at
<http://phonopy.github.io/phonopy/setting-tags.html#q-direction>.

(self_energy_options)=

## Imaginary and real parts of self energy

Phonon self-energy of bubble diagram is written as,

$$
\Sigma_\lambda(\omega) = \Delta_\lambda(\omega) - i \Gamma_\lambda(\omega).
$$

The imaginary part and real part are written as

$$
\begin{align*}
 \Gamma_\lambda(\omega) = \frac{18\pi}{\hbar^2}
 \sum_{\lambda_1 \lambda_2}
 \bigl|\Phi_{-\lambda\lambda_1\lambda_2}\bigl|^2 &
 \left\{(n_{\lambda_1}+ n_{\lambda_2}+1)
 \left[ \delta(\omega-\omega_{\lambda_1}-\omega_{\lambda_2})
 - \delta(\omega+\omega_{\lambda_1}+\omega_{\lambda_2}) \right] \right.
 \\
 & + (n_{\lambda_1}-n_{\lambda_2})
 \left[\delta(\omega+\omega_{\lambda_1}-\omega_{\lambda_2})
 - \left. \delta(\omega-\omega_{\lambda_1}+\omega_{\lambda_2})
 \right]\right\},
\end{align*}
$$

and

$$
\begin{align*}
\Delta_\lambda(\omega) = \frac{18\pi}{\hbar^2}
 \sum_{\lambda_1 \lambda_2}
 \bigl|\Phi_{-\lambda\lambda_1\lambda_2}\bigl|^2 &
 \left\{
 \left[ \frac{(n_{\lambda_1}+ n_{\lambda_2}+1)}{
 (\omega-\omega_{\lambda_1}-\omega_{\lambda_2})_\mathrm{p}}
 - \frac{(n_{\lambda_1}+ n_{\lambda_2}+1)}{
 (\omega+\omega_{\lambda_1}+\omega_{\lambda_2})_\mathrm{p}}
 \right]
 \right. \\
  & + \left[
 \frac{(n_{\lambda_1}-n_{\lambda_2})}{(\omega +
 \omega_{\lambda_1} - \omega_{\lambda_2})_\mathrm{p}}
 - \left. \frac{(n_{\lambda_1}-n_{\lambda_2})}{(\omega -
 \omega_{\lambda_1} + \omega_{\lambda_2})_\mathrm{p}}
 \right]\right\},
\end{align*}
$$

respectively. In the above formulae, angular frequency $\omega$ is used, but in
the calculation results, ordinal frequency $\nu$ is used. Be careful about
$2\pi$ treatment.

See also {ref}`reference papers <spectral_function_reference>`.

(ise_option)=

### `--ise` (`IMAG_SELF_ENERGY = .TRUE.`)

Imaginary part of self energy $\Gamma_\lambda(\omega)$ is calculated with
respect to frequency $\omega$, where $\omega$ is sampled following
{ref}`freq_sampling_option`. The output of $\Gamma_\lambda(\omega)$ is written
to `gammas-mxxx-gx(-sx)-tx-bx.dat` in THz (without $2\pi$) with respect to
samplied frequency points of $\omega$ in THz (without $2\pi$).

```bash
% phono3py --mesh 16 16 16 --q-direction 1 0 0 --gp 0 --ise --bi "4 5, 6"
```

(rse_option)=

### `--rse` (`REAL_SELF_ENERGY = .TRUE.`)

Real part of self energy $\Delta_\lambda(\omega)$ is calculated with respect to
frequency $\omega$, where $\omega$ is sampled following
{ref}`freq_sampling_option`. With this option, only smearing approach is
provided, for which values given by `--sigma` option are used to approximate the
principal value as $\varepsilon$ in the following equation:

$$
\mathcal{P} \int^{\omega_\text{min}}_{\omega_\text{max}}
\frac{f(\omega)}{\omega} dx
\sim
\lim_{\varepsilon \rightarrow 0} \int^{\omega_\text{min}}_{\omega_\text{max}}
\frac{\omega}{\omega^2 + \varepsilon^2} f(\omega) dx
$$

where $\mathcal{P}$ denotes the Cauchy principal value. The output of
$\Delta_\lambda(\omega)$ is written to `deltas-mxxx-gx-sx-tx-bx.dat` in THz
(without $2\pi$) with respect to samplied frequency points of $\omega$ in THz
(without $2\pi$).

```bash
% phono3py --mesh 16 16 16 --q-direction 1 0 0 --gp 0 --rse --sigma 0.1 --bi "4 5, 6"
```

The value is 0 at frequency points below the cutoff frequency. With
{ref}`--exclude-gamma-acoustic <exclude_gamma_acoustic_option>`, the default
cutoff frequency is 0, and the value at $\omega = 0$ is calculated.

(spectral_function_option)=

## Spectral function

Phonon spectral function of bubble diagram is written as

$$
A_\lambda(\omega) = \frac{1}{\pi} \frac{4\Omega^2_\lambda
 \Gamma_\lambda(\omega)}
 {\left[\omega^2 - \Omega^2_\lambda -
 2\Omega_\lambda \Delta_\lambda(\omega) \right]^2
 - \left[ 2\Omega_\lambda
 \Gamma_\lambda(\omega) \right]^2},
$$

where $A_\lambda(\omega)$ is defined to be normalized as

$$
 \int_0^\infty \frac{d\omega}{2\pi} A_\lambda(\omega) = 1.
$$

See also {ref}`reference papers <spectral_function_reference>`.

### `--spf` (`SPECTRAL_FUNCTION = .TRUE.`)

Spectral function of self energy $A_\lambda(\omega)$ is calculated with respect
to frequency $\omega$, where $\omega$ is sampled following
{ref}`freq_sampling_option`. First, imaginary part of self-energy is calculated
and then the real part is calculated using the Kramers–Kronig relation. The
output of $A_\lambda(\omega)$ is written to `spectral-mxxx-gx(-sx)-tx-bx.dat` in
THz (without $2\pi$) with respect to samplied frequency points of $\omega$ in
THz (without $2\pi$), and `spectral-mxxx-gx.hdf5`.

```bash
% phono3py --mesh 16 16 16 --q-direction 1 0 0 --gp 0 --spf
```

```{note}
When `--bi` option is unspecified, spectral functions of all bands are
calculated and the sum divided by the number of bands is stored in
`spectral-mxxx-gx(-sx)-tx-bx.dat`, i.e.,
$(\sum_j A_{\mathbf{q}j}) / N_\text{b}$, where $N_\text{b}$ is the
number of bands and $\lambda \equiv (\mathbf{q},j)$ is the phonon mode.
The spectral function of each band is written in the hdf5
file, where $A_{\mathrm{q}j}$ is normalied as given above, i.e., numerical
sum of stored value for each band should become roughly 1.
```

(jdos_option)=

## Joint density of states (JDOS) and weighted-JDOS

### `--jdos` (`JOINT_DOS = .TRUE.`)

Two classes of joint density of states (JDOS) are calculated. The result is
written into `jdos-mxxx-gx(-sx-sdx).dat` in $\text{THz}^{-1}$ (without
$(2\pi)^{-1}$) with respect to frequency in THz (without $2\pi$). Frequency
sampling points can be specified by {ref}`freq_sampling_option`.

The first column is the frequency, and the second and third columns are the
values given as follows, respectively,

$$
\begin{align}
& D_2^{(1)}(\mathbf{q}, \omega) = \frac{1}{N}
\sum_{\lambda',\lambda''} \Delta(-\mathbf{q}+\mathbf{q}'+\mathbf{q}'')
\left[\delta(\omega+\omega_{\lambda'}-\omega_{\lambda''}) +
\delta(\omega-\omega_{\lambda'}+\omega_{\lambda''}) \right], \\
& D_2^{(2)}(\mathbf{q}, \omega) = \frac{1}{N}
\sum_{\lambda',\lambda''}
\Delta(-\mathbf{q}+\mathbf{q}'+\mathbf{q}'') \delta(\omega-\omega_{\lambda'}
-\omega_{\lambda''}).
\end{align}
$$

See also {ref}`reference papers <spectral_function_reference>`.

```bash
% phono3py --mesh 16 16 16 --jdos --ga 0 0 0 8 8 8
```

When temperatures are specified, two classes of weighted JDOS are calculated.
The result is written into `jdos-mxxx-gx(-sx)-txxx.dat` in $\text{THz}^{-1}$
(without $(2\pi)^{-1}$) with respect to frequency in THz (without $2\pi$). In
the file name, `txxx` shows the temperature. The first column is the frequency,
and the second and third columns are the values given as follows, respectively,

$$
\begin{align}
& N_2^{(1)}(\mathbf{q}, \omega) = \frac{1}{N}
\sum_{\lambda'\lambda''} \Delta(-\mathbf{q}+\mathbf{q}'+\mathbf{q}'')
(n_{\lambda'} - n_{\lambda''}) [ \delta( \omega + \omega_{\lambda'} -
\omega_{\lambda''}) - \delta( \omega - \omega_{\lambda'} +
\omega_{\lambda''})], \\
& N_2^{(2)}(\mathbf{q}, \omega) = \frac{1}{N}
\sum_{\lambda'\lambda''} \Delta(-\mathbf{q}+\mathbf{q}'+\mathbf{q}'')
(n_{\lambda'}+ n_{\lambda''}+1) \delta( \omega - \omega_{\lambda'} -
\omega_{\lambda''}).
\end{align}
$$

See also {ref}`reference papers <spectral_function_reference>`.

```bash
% phono3py --mesh 16 16 16 --jdos --ga 0 0 0 8 8 8 --ts 300
```

This is an example of `Si-PBEsol`.

```{image} Si-JDOS.png
:width: 50%
```

## Sampling frequency for distribution functions

(freq_sampling_option)=

### `--num-freq-points`, `--freq-pitch` (`NUM_FREQUENCY_POINTS`)

For spectrum-like calculations of imaginary part of self energy, spectral
function, and JDOS, number or interval of uniform sampling frequency points is
controlled by `--num-freq-points` or `--freq-pitch`. Both are unspecified,
default value of `--num-freq-points` of 200 is used.

## Mode-Gruneisen parameter from 3rd order force constants

### `--gruneisen` (`GRUNEISEN = .TRUE.`)

Mode-Gruneisen-parameters are calculated from fc3.

Mesh sampling mode:

```bash
% phono3py -v --mesh 16 16 16 --gruneisen
```

Band path mode:

```bash
% phono3py -v --gruneisen --band "0 0 0  0 0 1/2"
```

## File I/O

### `--no-read-fc2` (`READ_FC2 = .FALSE.`)

By default, 2nd order force constants are read from `fc2.hdf5` when this file
exists. With `--no-read-fc2`, `fc2.hdf5` is not read, and the force constants are
calculated from displacements and forces.

### `--no-read-fc3` (`READ_FC3 = .FALSE.`)

By default, 3rd order force constants are read from `fc3.hdf5` when this file
exists. With `--no-read-fc3`, `fc3.hdf5` is not read, and the force constants are
calculated from displacements and forces.

The options `--fc2` and `--fc3` of earlier versions are no longer accepted.

(write_gamma_option)=

### `--write-gamma` (`WRITE_GAMMA = .TRUE.`)

Imaginary parts of self energy at harmonic phonon frequencies
$\Gamma_\lambda(\omega_\lambda)$ are written into file in hdf5 format. The
result is written into `kappa-mxxx-gx(-sx-sdx).hdf5` or
`kappa-mxxx-gx-bx(-sx-sdx).hdf5` with `--bi` option. With `--sigma` and
`--sigma-cutoff` options, `-sx` and `--sdx` are inserted, respectively, in front
of `.hdf5`.

(read_gamma_option)=

### `--read-gamma` (`READ_GAMMA = .TRUE.`)

Imaginary parts of self energy at harmonic phonon frequencies
$\Gamma_\lambda(\omega_\lambda)$ are read from `kappa` file in hdf5 format.
Initially the usual result file of `kappa-mxxx(-sx-sdx).hdf5` is searched.
Unless it is found, it tries to read `kappa` file for each grid point,
`kappa-mxxx-gx(-sx-sdx).hdf5`. Then, similarly, `kappa-mxxx-gx(-sx-sdx).hdf5`
not found, `kappa-mxxx-gx-bx(-sx-sdx).hdf5` files for band indices are searched.

(write_detailed_gamma_option)=

### `--write-gamma-detail` (`WRITE_GAMMA_DETAIL = .TRUE.`)

Each q-point triplet contribution to imaginary part of self energy is written
into `gamma_detail-mxxx-gx(-sx-sdx).hdf5` file. Be careful that this can be a
large file. See {ref}`iofile_gamma_detail_hdf5`.


(write_phonon_option)=

### `--write-phonon` (`WRITE_PHONON = .TRUE.`)

Phonon frequencies, eigenvectors, and grid point addresses are stored in
`phonon-mxxx.hdf5` file. {ref}`--pa <pa_option>` and {ref}`--nac <nac_option>`
may be required depending on calculation setting. See {ref}`iofile_phonon_hdf5`.

```bash
% phono3py --mesh 11 11 11 --write-phonon
```


(read_phonon_option)=

### `--read-phonon` (`READ_PHONON = .TRUE.`)

Phonon frequencies, eigenvectors, and grid point addresses are read from
`phonon-mxxx.hdf5` file and the calculation is continued using these phonon
values. This is useful when we want to use fixed phonon eigenvectors that can be
different for degenerate bands when using different eigenvalue solvers or
different CPU architectures. {ref}`--pa <pa_option>` and
{ref}`--nac <nac_option>` may be required depending on calculation setting.

```bash
% phono3py --mesh 11 11 11 --read-phonon --br
```

(write_read_pp_option)=

### `--write-pp` (`WRITE_PP = .TRUE.`) and `--read-pp` (`READ_PP = .TRUE.`)

Phonon-phonon (ph-ph) interaction strengths are written to and read from
`pp-mxxx-gx.hdf5`. This works only in the calculation of lattice thermal
conductivity, i.e., usable only with `--br` or `--lbte`. The stored data are
different with and without specifying `--full-pp` option. In the former case,
all the ph-ph interaction strengths among considered phonon triplets are stored
in a simple manner, but in the later case, only necessary elements to calculate
collisions are stored in a complicated way. In the case of RTA conductivity
calculation, in writing and reading, ph-ph interaction strength has to be stored
in memory, so there is overhead in memory than usual RTA calculation.

```bash
% phono3py --mesh 11 11 11 --write-pp --br --gp 1
```

```bash
% phono3py --mesh 11 11 11 --read-pp --br --gp 1
```

(hdf5_compression_option)=

### `--hdf5-compression` (command option only)

Most of phono3py HDF5 output file is compressed by default with the `gzip`
compression filter. To avoid compression, `--hdf5-compression=None` has to be
set. Other filters (`lzf` or integer values of 0 to 9) may be used, see h5py
documentation
(<http://docs.h5py.org/en/stable/high/dataset.html#filter-pipeline>).

<!-- (output_filename_option)=
### `-o` (command option only)

This modifies default output file names to write.

Using this option, output file names are slightly modified. For example, with
`-o iso`, a file name `kappa-m191919.hdf5` is changed to
`kappa-m191919.iso.hdf5`.

This rule is applied to

* `fc3.hdf5`
* `fc2.hdf5`
* `kappa-xxx.hdf5`
* `phonon-xxx.hdf5`
* `pp-xxx.hdf5`
* `gamma_detail-xxx.hdf5` (write only)

(input_filename_option)=
### `-i` (command option only)

This modifies default input file names to read.

Using this option, input file names are slightly modified. For example,
specifying `-i iso --fc3`, a file name `fc3.iso.hdf5` is read instead of
`fc3.hdf5`.

This rule is applied to

* `fc3.hdf5`
* `fc2.hdf5`
* `kappa-xxx.hdf5`
* `phonon-xxx.hdf5`
* `pp-xxx.hdf5`

### `--io` (command option only)

This modifies default input and output file names.

This is equivalent to setting `-i` and `-o` simultaneously. -->

<!-- ## References

```{bibliography}
:filter: docname in docnames
``` -->
