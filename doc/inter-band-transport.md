(inter_band_transport)=

# Inter-band transport

The standard lattice thermal conductivity calculation of phono3py (selected by
`--br` or `--lbte`) treats phonons as particles and accumulates only the
diagonal (intra-band) contributions of the heat flux. In systems with many phonon
bands that are close in frequency (e.g. crystals of large unit cells or
glass-like), the off-diagonal (inter-band) terms
of the heat-flux operator between such distinct bands provide an additional
contribution to the thermal conductivity.

The `--tt` (`--transport-type`) option selects which transport formulation is
used to evaluate these contributions:

```
phono3py ... --br --tt njc23
phono3py ... --lbte --tt ibdb19
```

- `--tt` is combined with `--br` (RTA) or `--lbte` (direct solution). Without
  `--tt`, the standard particle-like formulation is used.
- The built-in variants `njc23` and `ibdb19` are **experimental**.
  Their interface and behavior may change without notice.
- `wte` invokes the external
  [phono3py-wte](https://github.com/MSimoncelli/phono3py-wte) plugin, which must
  be installed separately (see {ref}`wigner_solution`).

In the following, the phonon frequency, eigenvector, Bose-Einstein
distribution, and scattering half-linewidth (HWHM) of mode $(\mathbf{q}, j)$ are
denoted by $\omega_{\mathbf{q}j}$, $e_{\mathbf{q}j}$, $n_{\mathbf{q}j}$, and
$\Gamma_{\mathbf{q}j}$, respectively. $T$ is the temperature and $D(\mathbf{q})$
is the dynamical matrix.

(velocity_matrix)=

## Velocity matrix

The off-diagonal contributions are built from the velocity matrix, which
generalizes the group velocity to pairs of bands $(j, j')$ at the same q-point.
For the Cartesian direction $\alpha$,

$$
v^{\alpha}_{\mathbf{q}jj'} =
\frac{1}{2\sqrt{\omega_{\mathbf{q}j}\omega_{\mathbf{q}j'}}}
\langle e_{\mathbf{q}j} |
\frac{\partial D(\mathbf{q})}{\partial q_{\alpha}}
| e_{\mathbf{q}j'} \rangle .
$$

The diagonal element ($j = j'$) reduces to the ordinary group velocity
$v_{\mathbf{q}j}$.

(mode_conductivity)=

## Mode thermal conductivity

All inter-band variants build the thermal conductivity from the velocity matrix
and a heat capacity matrix $C_{\mathbf{q}jj'}$. They differ only in the
definition of this matrix, given in the sections below. The mode contribution
to the thermal conductivity tensor for the band pair $(j, j')$ at q-point
$\mathbf{q}$ is

$$
\kappa^{\alpha\beta}_{\mathbf{q}jj'} =
C_{\mathbf{q}jj'}\,
v^{\alpha}_{\mathbf{q}jj'} v^{\beta *}_{\mathbf{q}jj'}
\frac{\Gamma_{\mathbf{q}j} + \Gamma_{\mathbf{q}j'}}
{(\omega_{\mathbf{q}j} - \omega_{\mathbf{q}j'})^{2}
+ (\Gamma_{\mathbf{q}j} + \Gamma_{\mathbf{q}j'})^{2}} .
$$

Each heat capacity matrix reduces on the diagonal ($j = j'$) to the ordinary
mode heat capacity $C_{\mathbf{q}j}$, so the diagonal terms reproduce the
standard particle-like (populations) conductivity, while the off-diagonal terms
($j \ne j'$) give the additional inter-band contribution. The thermal
conductivity tensor is obtained by summing the mode contributions over the
Brillouin zone and all band pairs (with the usual normalization by the cell
volume and the number of grid points).

The built-in variants `njc23` and `ibdb19` arise from the Green-Kubo
formulation. Both reduce to the formula above with a variant-specific heat
capacity matrix.

The `njc23` and `ibdb19` heat capacity matrices are closely related. `ibdb19`
evaluates the main-text Eq. (9) of Isaeva, Barbalinardo, Donadio, and Baroni
(2019), a further approximation of a more detailed formula derived in the
Supplementary Information of the same paper. The expression of Ndour, Jund, and
Chaput (`njc23`) was obtained independently and turns out to coincide with the
first term of Eq. (19) of that Supplementary Information, so `njc23` is the more
accurate of the two. The sections below are ordered from the more accurate
(`njc23`) to the more approximate (`ibdb19`).

## `--tt njc23`

This variant evaluates the expression of Ndour, Jund, and Chaput. Its heat
capacity matrix, generalizing the scalar mode heat capacity to a band pair, is

$$
C_{\mathbf{q}jj'} =
-\frac{\hbar\,(\omega_{\mathbf{q}j} + \omega_{\mathbf{q}j'})^{2}}
{4 T (\omega_{\mathbf{q}j} - \omega_{\mathbf{q}j'})}
(n_{\mathbf{q}j} - n_{\mathbf{q}j'}) .
$$

- M. Ndour, P. Jund, and L. Chaput, "Practical approach to thermal conductivity
  calculations of small SiO2 samples", J. Non-Cryst. Solids **621**, 122618
  (2023). DOI:
  [10.1016/j.jnoncrysol.2023.122618](https://doi.org/10.1016/j.jnoncrysol.2023.122618)

## `--tt ibdb19`

This variant evaluates the main-text Eq. (9) of Isaeva, Barbalinardo, Donadio,
and Baroni. Its heat capacity matrix is

$$
C_{\mathbf{q}jj'} =
-\frac{\hbar\,\omega_{\mathbf{q}j} \omega_{\mathbf{q}j'}}
{T (\omega_{\mathbf{q}j} - \omega_{\mathbf{q}j'})}
(n_{\mathbf{q}j} - n_{\mathbf{q}j'}) .
$$

The two heat capacity matrices differ only in the frequency prefactor: `njc23`
uses the arithmetic-mean-square
$(\omega_{\mathbf{q}j} + \omega_{\mathbf{q}j'})^{2} / 4$, while `ibdb19` uses the
geometric-mean-square $\omega_{\mathbf{q}j} \omega_{\mathbf{q}j'}$. Since
$\omega_{\mathbf{q}j} \omega_{\mathbf{q}j'} \le (\omega_{\mathbf{q}j} + \omega_{\mathbf{q}j'})^{2} / 4$
with equality only at $\omega_{\mathbf{q}j} = \omega_{\mathbf{q}j'}$, the two
coincide on the diagonal (and thus give the same particle-like conductivity),
while the off-diagonal contribution of `ibdb19` is slightly smaller than that of
`njc23`.

- L. Isaeva, G. Barbalinardo, D. Donadio, and S. Baroni, "Modeling heat
  transport in crystals and glasses from a unified lattice-dynamical approach",
  Nat. Commun. **10**, 3853 (2019). DOI:
  [10.1038/s41467-019-11572-4](https://doi.org/10.1038/s41467-019-11572-4)

## Evaluation of the heat capacity matrix

Both heat capacity matrices contain the quotient
$(n_{\mathbf{q}j} - n_{\mathbf{q}j'}) / (\omega_{\mathbf{q}j} - \omega_{\mathbf{q}j'})$.
At degenerate bands, $\omega_{\mathbf{q}j} = \omega_{\mathbf{q}j'}$, and the
quotient is $0/0$. When two frequencies are close, $n_{\mathbf{q}j}$ and
$n_{\mathbf{q}j'}$ are close, and their difference computed in floating point
keeps only a few significant digits. phono3py therefore computes the quotient in
another form.

With $x_{\mathbf{q}j} = \hbar\omega_{\mathbf{q}j} / (k_\mathrm{B} T)$, the
quotient is

$$
\frac{n_{\mathbf{q}j} - n_{\mathbf{q}j'}}
{\omega_{\mathbf{q}j} - \omega_{\mathbf{q}j'}}
= \frac{\hbar}{k_\mathrm{B} T}\,
\frac{n_{\mathbf{q}j} - n_{\mathbf{q}j'}}
{x_{\mathbf{q}j} - x_{\mathbf{q}j'}} .
$$

The Bose-Einstein distribution
$n_{\mathbf{q}j} = 1 / (e^{x_{\mathbf{q}j}} - 1)$ satisfies the identity

$$
n_{\mathbf{q}j} - n_{\mathbf{q}j'} =
-n_{\mathbf{q}j} (n_{\mathbf{q}j'} + 1)
\left( e^{x_{\mathbf{q}j} - x_{\mathbf{q}j'}} - 1 \right) ,
$$

which gives

$$
\frac{n_{\mathbf{q}j} - n_{\mathbf{q}j'}}
{x_{\mathbf{q}j} - x_{\mathbf{q}j'}}
= -n_{\mathbf{q}j} (n_{\mathbf{q}j'} + 1)
\frac{e^{x_{\mathbf{q}j} - x_{\mathbf{q}j'}} - 1}
{x_{\mathbf{q}j} - x_{\mathbf{q}j'}} .
$$

phono3py evaluates the right-hand side. The numerator $e^{d} - 1$ is computed
by a function that keeps its full precision for small $d$ (`numpy.expm1`), so
the right-hand side has no subtraction of close numbers. At
$x_{\mathbf{q}j} = x_{\mathbf{q}j'}$, the last fraction is replaced by its
limit 1. The quotient is then $-n_{\mathbf{q}j} (n_{\mathbf{q}j} + 1)$, and both heat
capacity matrices give the mode heat capacity $C_{\mathbf{q}j}$ on the diagonal.

The quotient does not change when $j$ and $j'$ are exchanged. phono3py evaluates
the right-hand side with $j$ taken as the band with the smaller value of $x$, so
that the exponent $x_{\mathbf{q}j} - x_{\mathbf{q}j'}$ is zero or negative. With
the other order, $e^{x_{\mathbf{q}j} - x_{\mathbf{q}j'}}$ exceeds the largest
floating-point number when the two frequencies differ much compared with
$k_\mathrm{B} T / \hbar$, as at low temperatures.

## Example

The lattice thermal conductivity is reported split into the intra-band part
`K_intra`, the inter-band part `K_inter`, and their sum `K_TOT`. As an example,
NaMgF3 (an orthorhombic perovskite with 20 atoms per unit cell, mp-2955 in the
[phonondb LTC list](https://github.com/atztogo/phonondb/blob/main/mdr/phonondb_LTC/README.md))
at 300 K in the RTA with `--tt njc23 --mesh 50` gives roughly

```
#          T(K)        xx         yy         zz         yz         xz         xy
K_intra   300.0       3.022      3.230      3.234      0.000      0.000      0.000

K_inter   300.0       0.702      0.746      0.740      0.000      0.000      0.000

K_TOT     300.0       3.724      3.976      3.975      0.000      0.000      0.000
```

For this system the two built-in variants `njc23` and `ibdb19` give `K_inter`
values that agree to within about 1%.

(degenerate_intraband)=

## Intra-band part at degenerate bands

At some q-points two or more bands have the same frequency, for example the
transverse acoustic bands along a high-symmetry line of a cubic crystal. Such a
set of degenerate bands has no unique eigenvectors: any orthonormal combination
of the eigenvectors phonopy chooses is also a valid set of eigenvectors. The
velocity matrix elements between bands of the same set change with this choice.

`K_TOT` does not depend on the choice. The diagonal elements of the velocity
matrix in a set do depend on it, and so does the split of `K_TOT` into `K_intra`
and `K_inter`. The option `--degenerate-intraband` (experimental) selects how
`K_intra` is formed at such sets. It is used with `--br` and `--tt njc23` or
`--tt ibdb19`:

```
phono3py ... --br --tt njc23 --degenerate-intraband direction-mean
```

- `n0` (default) forms `K_intra` from the diagonal elements of the velocity
  matrix with the eigenvectors that diagonalize the velocity matrix of each set
  of degenerate bands along the Cartesian direction (1, 2, 3). `K_intra`
  therefore depends on this choice at the sets of degenerate bands.
- `direction-mean` uses the group velocities near the q-point. Away from the
  q-point the degenerate bands split, and the group velocity of each band
  depends on the direction from which the q-point is approached. `K_intra` is
  formed from the products of these group velocities, averaged over the
  directions. It does not depend on the choice of the eigenvectors. Away from
  the sets of degenerate bands, it is the same as with `n0`.
- `intra-set` counts every pair of bands of the same set in `K_intra`, the
  pairs of different bands included. `K_inter` then has only the pairs of bands
  of different sets. This `K_intra` does not depend on the choice of the
  eigenvectors either. It differs more from the other two choices, and the
  difference decreases slowly as the sampling mesh is refined, so a converged
  `K_intra` needs a denser mesh.

The group velocities shown on the screen and written as `group_velocity` in
the kappa file are the diagonal elements of the velocity matrix with the
eigenvectors of `n0`, averaged over the little group of the q-point, for every
choice of this option. At the sets of degenerate bands, `K_intra` with
`direction-mean` or `intra-set` is not formed from these group velocities, and
the products of the group velocities in the file do not give this `K_intra`.

With `direction-mean` or `intra-set`, the kappa file contains two more
datasets. `degenerate_intraband` is the choice. `vm_by_vm_intra` contains the
products $P^{\alpha\beta}_{\mathbf{q}j}$ of the velocities from which `K_intra`
is formed, for each irreducible q-point and band, summed over the arms of the
star of $\mathbf{q}$. The six components are in the order xx, yy, zz, yz, xz,
xy. With `intra-set`, each band of a set has the sum of the velocity products
over all pairs of bands of the set, divided by the number of bands of the set.
`K_intra` is

$$
\kappa^{\alpha\beta}_{\mathrm{intra}} =
\frac{c}{N} \sum_{\mathbf{q}} \sum_{j}
\frac{C_{\mathbf{q}j}}{2\Gamma_{\mathbf{q}j}} P^{\alpha\beta}_{\mathbf{q}j} ,
$$

where the sum runs over the irreducible q-points, $N$ is the number of grid
points of the mesh, $c$ is `kappa_unit_conversion`, $C_{\mathbf{q}j}$ is
`heat_capacity` and $\Gamma_{\mathbf{q}j}$ is `gamma`. Modes with
$\Gamma_{\mathbf{q}j} = 0$ are left out of the sum. When isotope scattering
is included, $\Gamma_{\mathbf{q}j}$ is the sum of `gamma` and `gamma_isotope`.
With boundary scattering (`--bmfp`), $\Gamma_{\mathbf{q}j}$ also includes the
boundary scattering rate, which is not written in the file. Without isotope and
boundary scattering, for the 8x8x8 mesh,

```python
import h5py
import numpy as np

with h5py.File("kappa-m888.hdf5") as f:
    cv = f["heat_capacity"][:]
    gamma = f["gamma"][:]
    products = f["vm_by_vm_intra"][:]
    conversion = f["kappa_unit_conversion"][()]
    num_grid_points = np.prod(f["mesh"][:])

weights = np.zeros_like(gamma)
weights[gamma > 0] = cv[gamma > 0] / (2 * gamma[gamma > 0])
kappa_intra = np.einsum("tgj,gjc->tc", weights, products) * conversion / num_grid_points
```

gives `kappa_intra` with the shape (temperatures, 6), the same as the
`kappa_intra` dataset of the file.

## `--tt wte`

The solution of the Wigner transport equation is provided as a separate plugin,
phono3py-wte, and is invoked with `--tt wte`. The plugin must be installed
separately (it is not bundled with phono3py). See {ref}`wigner_solution` for
installation and usage.

```{toctree}
:hidden:
wigner-solution
```
