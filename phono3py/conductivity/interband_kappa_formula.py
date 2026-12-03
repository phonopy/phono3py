"""Generic inter-band mode-kappa formula shared by NJC23, IBDB19, etc.

All inter-band (coherence) variants share the same mode-kappa expression

    kappa_mat[s, s'] = C[s, s'] * V[s, s'] V*[s, s'] * g / (dw^2 + g^2)

where C is the variant-specific heat capacity matrix, V is the velocity
matrix, g = gamma_s + gamma_s' is the sum of half-linewidths, and
dw = w_s - w_s'. The variants differ only in the heat capacity matrix C,
so they all use this kernel and supply their own C via the aggregates.

"""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray

from phono3py.conductivity.grid_point_data import GridPointAggregates


def _compute_interband_mode_kappa_matrix(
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
        k-star-averaged velocity outer product in Voigt order.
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


def compute_interband_mode_kappa(
    frequencies: NDArray[np.double],
    gamma: NDArray[np.double],
    aggregates: GridPointAggregates,
    i_gp: int,
    conversion_factor: float,
) -> NDArray[np.double]:
    """Adapter for InterBandRTA/LBTEKappaSolver."""
    assert aggregates.vm_by_vm is not None
    assert aggregates.heat_capacity_matrix is not None
    return _compute_interband_mode_kappa_matrix(
        frequencies=frequencies,
        gamma=gamma,
        heat_capacity_matrix=aggregates.heat_capacity_matrix[:, i_gp, :, :],
        vm_by_vm=aggregates.vm_by_vm[i_gp],
        conversion_factor=conversion_factor,
    )


def compute_interband_intra_mode_kappa(
    frequencies: NDArray[np.double],
    gamma: NDArray[np.double],
    aggregates: GridPointAggregates,
    i_gp: int,
    conversion_factor: float,
) -> NDArray[np.double]:
    """Compute intra-band mode-kappa from ``vm_by_vm_intra`` at one grid point.

    The kernel is the diagonal (s = s') of that of
    ``_compute_interband_mode_kappa_matrix``,

        kappa[s] = C[s,s] * P[s] * g / g^2,  g = 2 * gamma_s,

    where P[s] is ``vm_by_vm_intra`` of band s.  The operations are done in
    the same order as there, so for a band whose P[s] equals the diagonal of
    ``vm_by_vm``, the result equals the diagonal element of the mode-kappa
    matrix.

    Returns
    -------
    mode_kappa : ndarray of double, shape (num_sigma, num_temp, num_band, 6)

    """
    assert aggregates.vm_by_vm_intra is not None
    assert aggregates.heat_capacity_matrix is not None
    num_band = len(frequencies)
    bands = np.arange(num_band)
    heat_capacity = aggregates.heat_capacity_matrix[:, i_gp, bands, bands]  # tb
    g_sum = gamma + gamma  # stb
    denom = g_sum**2

    with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
        kappa = (  # stb6
            heat_capacity[None, :, :, None]
            * aggregates.vm_by_vm_intra[i_gp][None, None, :, :]
            * g_sum[:, :, :, None]
            / denom[:, :, :, None]
            * conversion_factor
        )
        mode_kappa = np.where(np.isfinite(kappa), kappa, 0)

    return mode_kappa
