"""Test for kappa-spectrum / DOS aggregation."""

from __future__ import annotations

import numpy as np
import pytest
from phonopy.phonon.grid import get_ir_grid_points
from phonopy.phonon.spectrum import (
    SmearingDOSAccumulator,
    TetrahedronDOSAccumulator,
)

from phono3py import Phono3py
from phono3py.conductivity.utils import get_mfp


def test_kappados_si(si_pbesol: Phono3py):
    """Test KappaDOS class with Si.

    * 3x3 tensor vs frequency
    * scalar vs frequency
    * kappa vs mean free path

    """
    kappados_si = [
        [-0.0000002, 0.0000000, 0.0000000],
        [1.6966400, 2.1922837, 5.1685301],
        [3.3932803, 25.7531903, 15.5264125],
        [5.0899206, 56.6169498, 19.4570054],
        [6.7865608, 68.5796002, 3.1708639],
        [8.4832011, 72.5416471, 1.6261990],
        [10.1798413, 74.4921063, 0.7887700],
        [11.8764816, 76.9258372, 5.4408965],
        [13.5731219, 80.6207392, 0.6082414],
        [15.2697621, 81.1354590, 0.0000000],
    ]
    gammados_si = [
        [-0.0000002, 0.0000000, 0.0000000],
        [1.6966400, 0.0000009, 0.0000022],
        [3.3932803, 0.0000344, 0.0000771],
        [5.0899206, 0.0003871, 0.0002464],
        [6.7865608, 0.0005179, 0.0000449],
        [8.4832011, 0.0007143, 0.0002549],
        [10.1798413, 0.0017838, 0.0008826],
        [11.8764816, 0.0023032, 0.0001760],
        [13.5731219, 0.0026536, 0.0003565],
        [15.2697621, 0.0077552, 0.0000000],
    ]
    mfpdos_si = [
        [0.0000000, 0.0000000, 0.0000000],
        [806.8089241, 33.7476708, 0.0221434],
        [1613.6178483, 44.9465156, 0.0103746],
        [2420.4267724, 53.3005760, 0.0106908],
        [3227.2356966, 62.4569814, 0.0107737],
        [4034.0446207, 69.7898482, 0.0074698],
        [4840.8535449, 74.6692141, 0.0048194],
        [5647.6624690, 77.9978076, 0.0035563],
        [6454.4713932, 80.2961094, 0.0020435],
        [7261.2803173, 81.1354590, 0.0000000],
    ]

    ph3 = si_pbesol
    ph3.mesh_numbers = [7, 7, 7]
    ph3.init_phph_interaction(
        exclude_gamma_acoustic=True,
        is_symmetry_adapted=True,
        average_degenerate_weights=True,
    )
    ph3.run_thermal_conductivity(
        temperatures=[
            300,
        ]
    )
    tc = ph3.thermal_conductivity
    freq_points_in = np.array(kappados_si).reshape(-1, 3)[:, 0]
    freq_points, kdos = _calculate_kappados(
        ph3,
        tc.mode_kappa[0],
        freq_points=freq_points_in,
    )
    # for f, (jval, ival) in zip(freq_points, kdos):
    #     print("[%.7f, %.7f, %.7f]," % (f, jval, ival))
    np.testing.assert_allclose(
        kappados_si, np.vstack((freq_points, kdos.T)).T, rtol=0, atol=1e-4
    )

    freq_points, kdos = _calculate_kappados(
        ph3,
        tc.gamma[0, :, :, :, None],
        freq_points=freq_points_in,
    )
    # for f, (jval, ival) in zip(freq_points, kdos):
    #     print("[%.7f, %.7f, %.7f]," % (f, jval, ival))
    np.testing.assert_allclose(
        gammados_si, np.vstack((freq_points, kdos.T)).T, rtol=0, atol=1e-6
    )

    mfp_points_in = np.array(mfpdos_si).reshape(-1, 3)[:, 0]
    mfp_points, mfpdos = _calculate_mfpdos(ph3, mfp_points_in)
    # for f, (jval, ival) in zip(mfp_points, mfpdos):
    #     print("[%.7f, %.7f, %.7f]," % (f, jval, ival))
    np.testing.assert_allclose(
        mfpdos_si, np.vstack((mfp_points, mfpdos.T)).T, rtol=0, atol=1e-4
    )


def test_kappados_nacl(nacl_pbe: Phono3py):
    """Test KappaDOS class with NaCl.

    * 3x3 tensor vs frequency
    * scalar vs frequency
    * kappa vs mean free path

    """
    kappados_nacl = [
        [-0.0000002, 0.0000000, 0.0000000],
        [0.8051732, 0.0396427, 0.1969400],
        [1.6103466, 0.8404118, 1.6406441],
        [2.4155199, 2.1329268, 2.0335840],
        [3.2206933, 4.8036857, 2.8166686],
        [4.0258667, 6.7316860, 32.1423601],
        [4.8310401, 7.8227734, 0.6161282],
        [5.6362134, 8.0222549, 0.2368904],
        [6.4413868, 8.1371670, 0.0599801],
        [7.2465602, 8.1528825, 0.0000000],
    ]
    gammados_nacl = [
        [-0.0000002, 0.0000000, 0.0000000],
        [0.8051732, 0.0000106, 0.0000526],
        [1.6103466, 0.0002040, 0.0004690],
        [2.4155199, 0.0009438, 0.0012774],
        [3.2206933, 0.0022570, 0.0016591],
        [4.0258667, 0.0034029, 0.0054560],
        [4.8310401, 0.0061179, 0.0029539],
        [5.6362134, 0.0080071, 0.0019622],
        [6.4413868, 0.0106691, 0.0046552],
        [7.2465602, 0.0152116, 0.0000000],
    ]
    mfpdos_nacl = [
        [0.0000000, 0.0000000, 0.0000000],
        [117.4892903, 3.1984472, 0.0262077],
        [234.9785806, 5.7580650, 0.0152966],
        [352.4678709, 7.1645430, 0.0078068],
        [469.9571612, 7.5859992, 0.0017951],
        [587.4464515, 7.7835847, 0.0015425],
        [704.9357418, 7.9438142, 0.0011716],
        [822.4250321, 8.0571886, 0.0007573],
        [939.9143223, 8.1229882, 0.0003742],
        [1057.4036126, 8.1492735, 0.0000971],
    ]

    ph3 = nacl_pbe
    ph3.mesh_numbers = [7, 7, 7]
    ph3.init_phph_interaction(
        exclude_gamma_acoustic=True,
        is_symmetry_adapted=True,
        average_degenerate_weights=True,
    )
    ph3.run_thermal_conductivity(
        temperatures=[
            300,
        ]
    )
    tc = ph3.thermal_conductivity
    freq_points_in = np.array(kappados_nacl).reshape(-1, 3)[:, 0]
    freq_points, kdos = _calculate_kappados(
        ph3, tc.mode_kappa[0], freq_points=freq_points_in
    )
    # for f, (jval, ival) in zip(freq_points, kdos):
    #     print("[%.7f, %.7f, %.7f]," % (f, jval, ival))
    np.testing.assert_allclose(
        kappados_nacl, np.vstack((freq_points, kdos.T)).T, rtol=0, atol=1e-4
    )

    freq_points, kdos = _calculate_kappados(
        ph3,
        tc.gamma[0, :, :, :, None],
        freq_points=freq_points_in,
    )
    for f, (jval, ival) in zip(freq_points, kdos, strict=True):
        print("[%.7f, %.7f, %.7f]," % (f, jval, ival))
    np.testing.assert_allclose(
        gammados_nacl, np.vstack((freq_points, kdos.T)).T, rtol=0, atol=1e-6
    )

    mfp_points_in = np.array(mfpdos_nacl).reshape(-1, 3)[:, 0]
    mfp_points, mfpdos = _calculate_mfpdos(ph3, mfp_points_in)
    # for f, (jval, ival) in zip(mfp_points, mfpdos):
    #     print("[%.7f, %.7f, %.7f]," % (f, jval, ival))
    np.testing.assert_allclose(
        mfpdos_nacl, np.vstack((mfp_points, mfpdos.T)).T, rtol=0, atol=1e-4
    )


def test_GammaDOSsmearing(nacl_pbe: Phono3py):
    """Test for SmearingDOSAccumulator by computing phonon-DOS."""
    ph3 = nacl_pbe
    ph3.mesh_numbers = [21, 21, 21]
    ph3.init_phph_interaction()
    bz_grid = ph3.grid
    frequencies = ph3.phonons.frequencies
    ir_grid_points, ir_weights, _ = get_ir_grid_points(bz_grid)
    ir_frequencies = frequencies[bz_grid.grg2bzg[ir_grid_points]]
    res = SmearingDOSAccumulator(
        ir_frequencies, ir_weights, num_sampling_points=10
    ).result

    gdos_ref = [
        [-1.30357573e-07, 1.74828946e-03],
        [8.21332876e-01, 4.54582590e-02],
        [1.64266588e00, 2.53356134e-01],
        [2.46399889e00, 9.00558131e-01],
        [3.28533190e00, 1.62029335e00],
        [4.10666490e00, 1.99160666e00],
        [4.92799791e00, 2.59777233e00],
        [5.74933092e00, 4.50470780e-01],
        [6.57066392e00, 2.93647488e-01],
        [7.39199693e00, 2.86997789e-02],
    ]

    np.testing.assert_allclose(
        np.c_[res.sampling_points, res.density[0]], gdos_ref, rtol=0, atol=1e-5
    )


@pytest.mark.parametrize(
    "sigma,gdos_ref",
    [
        (
            0.5,
            [
                [-1.30235600e-07, 9.50477186e-03],
                [8.21332877e-01, 7.69536176e-02],
                [1.64266588e00, 3.13334519e-01],
                [2.46399889e00, 8.82406425e-01],
                [3.28533190e00, 1.40817939e00],
                [4.10666490e00, 1.85919540e00],
                [4.92799791e00, 1.70898105e00],
                [5.74933092e00, 6.65224558e-01],
                [6.57066392e00, 2.93999184e-01],
                [7.39199693e00, 8.24248337e-02],
            ],
        ),
        (
            0.3,
            [
                [-1.30235600e-07, 3.29817062e-03],
                [8.21332877e-01, 5.97326058e-02],
                [1.64266588e00, 2.64290543e-01],
                [2.46399889e00, 8.88151288e-01],
                [3.28533190e00, 1.41527252e00],
                [4.10666490e00, 1.90607496e00],
                [4.92799791e00, 1.98375766e00],
                [5.74933092e00, 4.97576075e-01],
                [6.57066392e00, 3.00025228e-01],
                [7.39199693e00, 5.74070952e-02],
            ],
        ),
    ],
)
def test_GammaDOSsmearing_with_sigma(nacl_pbe: Phono3py, sigma: float, gdos_ref: list):
    """Test for SmearingDOSAccumulator with user-specified sigma.

    Verifies that the sigma parameter is actually used (regression test for
    a bug where sigma was silently ignored and 0.1 was used instead).
    """
    ph3 = nacl_pbe
    ph3.mesh_numbers = [21, 21, 21]
    ph3.init_phph_interaction()
    bz_grid = ph3.grid
    frequencies = ph3.phonons.frequencies
    ir_grid_points, ir_weights, _ = get_ir_grid_points(bz_grid)
    ir_frequencies = frequencies[bz_grid.grg2bzg[ir_grid_points]]
    res = SmearingDOSAccumulator(
        ir_frequencies, ir_weights, sigma=sigma, num_sampling_points=10
    ).result
    np.testing.assert_allclose(
        np.c_[res.sampling_points, res.density[0]], gdos_ref, rtol=0, atol=1e-5
    )


def test_run_prop_dos(si_pbesol: Phono3py):
    """Test TetrahedronDOSAccumulator on the kappa(omega) and kappa(MFP) paths."""
    ph3 = si_pbesol
    ph3.mesh_numbers = [7, 7, 7]
    ph3.init_phph_interaction()
    ph3.run_thermal_conductivity(
        temperatures=[
            300,
        ]
    )
    bz_grid = ph3.grid
    ir_grid_points, _, ir_grid_map = get_ir_grid_points(bz_grid)
    tc = ph3.thermal_conductivity

    res_freq = TetrahedronDOSAccumulator(
        tc.frequencies,
        bz_grid,
        mode_property=tc.mode_kappa[0],
        ir_grid_points=ir_grid_points,
        ir_grid_map=ir_grid_map,
        num_sampling_points=10,
    ).result
    mean_freepath = get_mfp(tc.gamma[0], tc.group_velocities)
    res_mfp = TetrahedronDOSAccumulator(
        mean_freepath,
        bz_grid,
        mode_property=tc.mode_kappa[0],
        ir_grid_points=ir_grid_points,
        ir_grid_map=ir_grid_map,
        num_sampling_points=10,
    ).result

    # print(",".join([f"{v:10.5f}" for v in kdos[0, :, :, 0].ravel()]))
    ref_kdos = [
        0.00000,
        0.00000,
        2.19027,
        5.16378,
        25.73771,
        15.50548,
        56.63845,
        19.48634,
        68.64061,
        3.16016,
        72.58422,
        1.62370,
        74.53304,
        0.78480,
        76.94719,
        5.37456,
        80.63569,
        0.61517,
        81.15021,
        0.00000,
    ]
    # print(",".join([f"{v:10.5f}" for v in mfp[0, :, :, 0].ravel()]))
    ref_mfp = [
        0.00000,
        0.00000,
        33.66617,
        0.02216,
        44.81836,
        0.01032,
        53.09252,
        0.01062,
        62.18077,
        0.01085,
        69.59018,
        0.00765,
        74.58994,
        0.00496,
        77.95139,
        0.00359,
        80.27019,
        0.00209,
        81.15021,
        0.00000,
    ]
    # print(",".join([f"{v:10.5f}" for v in sampling_points[0]]))
    ref_sampling_points = [
        0.00000,
        1.69664,
        3.39328,
        5.08992,
        6.78656,
        8.48320,
        10.17984,
        11.87648,
        13.57312,
        15.26976,
    ]
    # print(",".join([f"{v:10.5f}" for v in sampling_points_mfp[0]]))
    ref_sampling_points_mfp = [
        0.00000,
        803.28312,
        1606.56625,
        2409.84937,
        3213.13249,
        4016.41562,
        4819.69874,
        5622.98186,
        6426.26499,
        7229.54811,
    ]
    kdos_freq = np.stack(
        [res_freq.cumulative[0, :, 0], res_freq.density[0, :, 0]], axis=-1
    ).ravel()
    kdos_mfp = np.stack(
        [res_mfp.cumulative[0, :, 0], res_mfp.density[0, :, 0]], axis=-1
    ).ravel()
    np.testing.assert_allclose(ref_kdos, kdos_freq, atol=0.5)
    np.testing.assert_allclose(ref_mfp, kdos_mfp, atol=0.5)
    np.testing.assert_allclose(ref_sampling_points, res_freq.sampling_points, atol=1e-4)
    np.testing.assert_allclose(
        ref_sampling_points_mfp, res_mfp.sampling_points[0], rtol=10
    )


def _calculate_kappados(
    ph3: Phono3py,
    mode_prop: np.ndarray,
    freq_points: np.ndarray | None = None,
):
    tc = ph3.thermal_conductivity
    bz_grid = ph3.grid
    ir_grid_points, _, ir_grid_map = get_ir_grid_points(bz_grid)
    res = TetrahedronDOSAccumulator(
        tc.frequencies,
        bz_grid,
        mode_property=mode_prop,
        ir_grid_points=bz_grid.bzg2grg[tc.grid_points],
        ir_grid_map=ir_grid_map,
        sampling_points=freq_points,
    ).result
    np.testing.assert_equal(bz_grid.bzg2grg[tc.grid_points], ir_grid_points)
    np.testing.assert_allclose(res.sampling_points, freq_points, rtol=0, atol=1e-5)

    return freq_points, np.stack(
        [res.cumulative[0, :, 0], res.density[0, :, 0]], axis=-1
    )


def _calculate_mfpdos(
    ph3: Phono3py,
    mfp_points=None,
):
    tc = ph3.thermal_conductivity
    bz_grid = ph3.grid
    mean_freepath = get_mfp(tc.gamma[0], tc.group_velocities)
    _, _, ir_grid_map = get_ir_grid_points(bz_grid)
    res = TetrahedronDOSAccumulator(
        mean_freepath[0],
        bz_grid,
        mode_property=tc.mode_kappa[0],
        ir_grid_points=bz_grid.bzg2grg[tc.grid_points],
        ir_grid_map=ir_grid_map,
        sampling_points=mfp_points,
        num_sampling_points=10,
    ).result

    return res.sampling_points, np.stack(
        [res.cumulative[0, :, 0], res.density[0, :, 0]], axis=-1
    )
