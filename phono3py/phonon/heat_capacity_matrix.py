# SPDX-License-Identifier: BSD-3-Clause
"""Calculate group velocity matrix."""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray
from phonopy.physical_units import get_physical_units


def _bose_einstein_difference_ratio(x: NDArray[np.double]) -> NDArray[np.double]:
    r"""Return (n_j - n_j') / (x_j - x_j') with x = E / (k_B T).

    n = 1 / (e^x - 1) is the Bose-Einstein distribution.  The ratio is
    computed without the quotient.  When x_j and x_j' are close, n_j and
    n_j' are close, and their difference keeps only a few significant
    digits.  At degenerate bands the quotient is 0/0.  The identity

    n_{\mathbf{q}j} - n_{\mathbf{q}j'} =
    -n_{\mathbf{q}j} (n_{\mathbf{q}j'} + 1)
    \left( e^{x_{\mathbf{q}j} - x_{\mathbf{q}j'}} - 1 \right)

    gives

    \frac{n_{\mathbf{q}j} - n_{\mathbf{q}j'}}{x_{\mathbf{q}j} - x_{\mathbf{q}j'}}
    = -n_{\mathbf{q}j} (n_{\mathbf{q}j'} + 1)
    \frac{e^{x_{\mathbf{q}j} - x_{\mathbf{q}j'}} - 1}
    {x_{\mathbf{q}j} - x_{\mathbf{q}j'}},

    whose right-hand side has no subtraction of close numbers when e^d - 1
    is computed by ``np.expm1``.  At x_{\mathbf{q}j} = x_{\mathbf{q}j'} the
    last fraction is replaced by its limit 1, which gives
    -n_{\mathbf{q}j} (n_{\mathbf{q}j} + 1).

    The ratio is symmetric in j and j'.  The right-hand side is evaluated
    with the smaller of the two values of x as x_{\mathbf{q}j}, so that the
    argument of ``np.expm1`` is zero or negative.  With the larger value as
    x_{\mathbf{q}j}, e^d would overflow when the difference of x is large,
    as at low temperatures, and the product with n_{\mathbf{q}j}, which is
    then zero, would be NaN.  Evaluated in this order, the result is also
    exactly symmetric in j and j'.

    Parameters
    ----------
    x : ndarray of double
        E / (k_B T), shape (num_temps, num_band).

    Returns
    -------
    ndarray of double
        shape (num_temps, num_band, num_band).

    """
    x_j = x[:, :, None]
    x_jp = x[:, None, :]
    x_smaller = np.minimum(x_j, x_jp)
    x_larger = np.maximum(x_j, x_jp)
    d = x_smaller - x_larger
    is_zero = d == 0
    fraction = np.where(is_zero, 1.0, np.expm1(d) / np.where(is_zero, 1.0, d))
    return -(1.0 / np.expm1(x_smaller)) * (1.0 / np.expm1(x_larger) + 1) * fraction


def _mode_cv_matrix(
    temps: NDArray[np.double],
    freqs: NDArray[np.double],
    prefactor: NDArray[np.double],
) -> NDArray[np.double]:
    r"""Assemble mode heat capacity matrix from a frequency prefactor.

    Both NJC23 and IBDB19 heat capacity matrices share the common form

    C_{\mathbf{q}jj'} = -\frac{P_{\mathbf{q}jj'}}{T}
    \frac{n_{\mathbf{q}j} - n_{\mathbf{q}j'}}
    {\omega_{\mathbf{q}j} - \omega_{\mathbf{q}j'}}

    and differ only in the frequency prefactor P_{\mathbf{q}jj'}.

    Parameters
    ----------
    temps : NDArray[np.double]
        Temperatures in K.
    freqs : NDArray[np.double]
        Phonon frequencies at a q-point in eV.
    prefactor : NDArray[np.double]
        Frequency prefactor P_{\mathbf{q}jj'} in eV^2, shape (num_band, num_band).

    Returns
    -------
    ndarray
        Heat capacity matrix in eV/K.
        shape=(num_temps, num_band, num_band), dtype='double', order='C'.

    """
    kb_temps = get_physical_units().KB * temps
    x = np.divide.outer(freqs, kb_temps).T
    ratio = _bose_einstein_difference_ratio(x)
    cvm = -prefactor[None, :, :] * ratio / (temps * kb_temps)[:, None, None]
    return np.ascontiguousarray(cvm)


def mode_cv_matrix_njc23(
    temps: NDArray[np.double],
    freqs: NDArray[np.double],
) -> NDArray[np.double]:
    r"""Calculate mode heat capacity matrix, Cqjj', of NJC23.

    This implements the heat capacity matrix used by M. Ndour, P. Jund,
    and L. Chaput, J. Non-Cryst. Solids 621, 122618 (2023).

    C_{\mathbf{q}jj'} =
    k_\text{B} \frac{e^{x_{\mathbf{q}j} - x_{\mathbf{q}j'}} - 1}
    {x_{\mathbf{q}j} - x_{\mathbf{q}j'}} \left( \frac{
    x_{\mathbf{q}j} + x_{\mathbf{q}j'}}{2}
    \right)^2 n_{\mathbf{q}j}(n_{\mathbf{q}j'} + 1)

    This is reduced to

    C_{\mathbf{q}jj'} = k_\text{B}
    -\left( \frac{x_{\mathbf{q}j} + x_{\mathbf{q}j'}}{2} \right)^2
    \frac{n_{\mathbf{q}j} - n_{\mathbf{q}j'}}
    {x_{\mathbf{q}j} - x_{\mathbf{q}j'}}

    With x = \frac{\hbar \omega}{k_\text{B} T},

    C_{\mathbf{q}jj'} =
    -\frac{\hbar(\omega_{\mathbf{q}j} + \omega_{\mathbf{q}j'})^2}
    {4T(\omega_{\mathbf{q}j} - \omega_{\mathbf{q}j'})}
    (n_{\mathbf{q}j} - n_{\mathbf{q}j'})

    Note
    ----
    Diagonal (j=j') terms reduce to normal mode heat capacity.

    Parameters
    ----------
    temps: NDArray[np.double]
        Temperatures in K.
    freqs : NDArray[np.double]
        Phonon frequencies at a q-point in eV.

    Returns
    -------
    ndarray
        Heat capacity matrix in eV/K.
        shape=(num_temps, num_band, num_band), dtype='double', order='C'.

    """
    f_add = np.add.outer(freqs, freqs)
    return _mode_cv_matrix(temps, freqs, f_add**2 / 4)


def mode_cv_matrix_ibdb19(
    temps: NDArray[np.double],
    freqs: NDArray[np.double],
) -> NDArray[np.double]:
    r"""Calculate mode heat capacity matrix, Cqjj', of Eq. (9) of IBDB19.

    This implements the heat capacity matrix of the quasi-harmonic
    Green-Kubo formula, Eq. (9) of L. Isaeva, G. Barbalinardo, D. Donadio,
    and S. Baroni, Nat. Commun. 10, 3853 (2019),

    c_{\mathbf{q}jj'} =
    -\frac{\hbar \omega_{\mathbf{q}j} \omega_{\mathbf{q}j'}}{T}
    \frac{n_{\mathbf{q}j} - n_{\mathbf{q}j'}}
    {\omega_{\mathbf{q}j} - \omega_{\mathbf{q}j'}}

    With the energy E = \hbar \omega (in the same unit as ``freqs``), the
    factor \hbar cancels and this becomes

    c_{\mathbf{q}jj'} =
    -\frac{E_{\mathbf{q}j} E_{\mathbf{q}j'}}{T}
    \frac{n_{\mathbf{q}j} - n_{\mathbf{q}j'}}
    {E_{\mathbf{q}j} - E_{\mathbf{q}j'}}

    Note
    ----
    Diagonal (j=j') terms reduce to normal mode heat capacity.

    Parameters
    ----------
    temps: NDArray[np.double]
        Temperatures in K.
    freqs : NDArray[np.double]
        Phonon frequencies at a q-point in eV.

    Returns
    -------
    ndarray
        Heat capacity matrix in eV/K.
        shape=(num_temps, num_band, num_band), dtype='double', order='C'.

    """
    f_mul = np.multiply.outer(freqs, freqs)
    return _mode_cv_matrix(temps, freqs, f_mul)
