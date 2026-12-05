"""Generic inter-band mode-kappa formula shared by NJC23, IBDB19, etc.

All inter-band (coherence) variants share the same mode-kappa expression

    kappa_mat[s, s'] = C[s, s'] * V[s, s'] V*[s, s'] * g / (dw^2 + g^2)

where C is the variant-specific heat capacity matrix, V is the velocity
matrix, g = gamma_s + gamma_s' is the sum of half-linewidths, and
dw = w_s - w_s'. The variants differ only in the heat capacity matrix C,
so they all use this kernel with their own C.

"""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray


def compute_interband_mode_kappa_matrix(
    frequencies: NDArray[np.double],
    gamma: NDArray[np.double],
    heat_capacity_matrix: NDArray[np.double],
    vm_by_vm: NDArray[np.cdouble],
    conversion_factor: float,
) -> NDArray[np.double]:
    """Compute inter-band mode-kappa matrix for one grid point.

    The mode-kappa for each band pair (s, s'):

        kappa_mat[s, s'] = C[s,s'] * V[s,s']*V*[s,s'] * g / (dw^2 + g^2)

    where g = gamma_s + gamma_s' is the sum of half-linewidths and all
    frequencies are in THz.

    Parameters
    ----------
    frequencies : ndarray of double, shape (num_band,)
        Phonon frequencies at this grid point in THz.
    gamma : ndarray of double, shape (num_sigma, num_temp, num_band)
        Effective scattering half-linewidths.
    heat_capacity_matrix : ndarray of double, shape (num_temp, num_band, num_band)
        Off-diagonal heat capacity matrix C_{ss'}.
    vm_by_vm : ndarray of complex, shape (num_band, num_band, 6)
        Products of velocity matrix elements summed over the star, in Voigt
        order.
    conversion_factor : float
        Unit conversion factor to W/(m*K).

    Returns
    -------
    mode_kappa_mat : ndarray of double,
        shape (num_sigma, num_temp, num_band, num_band, 6)

    """
    g_sum = gamma[:, :, :, None] + gamma[:, :, None, :]  # stbb
    delta_omega = frequencies[None, None, :, None] - frequencies[None, None, None, :]
    denom = delta_omega**2 + g_sum**2  # stbb

    with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
        kappa_mat = (  # stbb6
            heat_capacity_matrix[None, :, :, :, None]
            * vm_by_vm.real[None, None, :, :, :]
            * g_sum[:, :, :, :, None]
            / denom[:, :, :, :, None]
            * conversion_factor
        )
        mode_kappa_mat = np.where(np.isfinite(kappa_mat), kappa_mat, 0)

    return mode_kappa_mat


def compute_interband_intra_mode_kappa(
    gamma: NDArray[np.double],
    heat_capacity: NDArray[np.double],
    vm_by_vm_intra: NDArray[np.double],
    conversion_factor: float,
) -> NDArray[np.double]:
    """Compute intra-band mode-kappa from ``vm_by_vm_intra`` for one grid point.

    The kernel is the diagonal (s = s') of that of
    ``compute_interband_mode_kappa_matrix``,

        kappa[s] = C[s,s] * P[s] * g / g^2,  g = 2 * gamma_s,

    where P[s] is ``vm_by_vm_intra`` of band s.  The operations are done in
    the same order as there, so for a band whose P[s] equals the diagonal of
    ``vm_by_vm``, the result equals the diagonal element of the mode-kappa
    matrix.

    Parameters
    ----------
    gamma : ndarray of double, shape (num_sigma, num_temp, num_band)
        Effective scattering half-linewidths.
    heat_capacity : ndarray of double, shape (num_temp, num_band)
        Diagonal C[s,s] of the heat capacity matrix.
    vm_by_vm_intra : ndarray of double, shape (num_band, 6)
        Intra-band velocity products P[s] in Voigt order.
    conversion_factor : float
        Unit conversion factor to W/(m*K).

    Returns
    -------
    mode_kappa : ndarray of double, shape (num_sigma, num_temp, num_band, 6)

    """
    g_sum = gamma + gamma  # stb
    denom = g_sum**2

    with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
        kappa = (  # stb6
            heat_capacity[None, :, :, None]
            * vm_by_vm_intra[None, None, :, :]
            * g_sum[:, :, :, None]
            / denom[:, :, :, None]
            * conversion_factor
        )
        mode_kappa = np.where(np.isfinite(kappa), kappa, 0)

    return mode_kappa
