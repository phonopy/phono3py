"""Regression tests for inter-band (coherence) transport by NaMgF3.

NaMgF3 (orthorhombic perovskite, 20 atoms / 60 bands) has many phonon
bands close in frequency, so the inter-band (off-diagonal) contribution to
the lattice thermal conductivity is significant (~19% of the total here).
This makes it a meaningful test of the inter-band variants NJC23 and
IBDB19, unlike the small-cell Si/NaCl cases.

The scattering linewidths (gamma) are read from a bundled kappa hdf5
(``--read-gamma``), so fc3 is not needed and the computation is fast. Only
fc2 (for the dynamical matrix, frequencies, and velocity matrix) is loaded.

"""

import os
import pathlib
import shutil

import numpy as np
import pytest

import phono3py

data_dir = pathlib.Path(__file__).parent
mesh = [9, 7, 9]

# Reference kappa at 300 K for mesh 9x7x9 (xx, yy, zz) in W/m-K.
# The diagonal (intra) part is identical for both variants.
ref_intra = [3.0303, 3.2380, 3.2452]
ref_inter = {
    "NJC23": [0.7005, 0.7160, 0.7367],
    "IBDB19": [0.6967, 0.7116, 0.7327],
}


@pytest.fixture(scope="module")
def namgf3_kappa(tmp_path_factory) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    """Run NJC23/IBDB19 RTA for NaMgF3 with read_gamma.

    The bundled gamma file is copied into a temporary working directory
    under the mesh-convention name ``kappa-m979.hdf5`` expected by
    ``--read-gamma``, and the directory is used as the working directory
    while reading.

    Returns
    -------
    dict
        Mapping transport_type -> (kappa_intra, kappa_inter), each raveled
        to a length-6 Voigt vector.

    """
    workdir = tmp_path_factory.mktemp("namgf3")
    shutil.copy(data_dir / "kappa-NaMgF3-m979.hdf5", workdir / "kappa-m979.hdf5")

    cwd = os.getcwd()
    os.chdir(workdir)
    try:
        ph3 = phono3py.load(
            str(data_dir / "phono3py_params_NaMgF3.yaml.xz"),
            fc2_filename=str(data_dir / "fc2_NaMgF3.hdf5"),
            log_level=0,
        )
        ph3.mesh_numbers = mesh
        ph3.init_phph_interaction()
        results = {}
        for transport_type in ("NJC23", "IBDB19"):
            ph3.run_thermal_conductivity(
                temperatures=[300],
                read_gamma=True,
                transport_type=transport_type,
            )
            tc = ph3.thermal_conductivity
            results[transport_type] = (
                tc.kappa_intra.ravel().copy(),
                tc.kappa_inter.ravel().copy(),
            )
    finally:
        os.chdir(cwd)
    return results


@pytest.mark.parametrize("transport_type", ["NJC23", "IBDB19"])
def test_namgf3_kappa(namgf3_kappa, transport_type: str):
    """Intra-band and inter-band kappa match the reference values.

    The variants differ only in the heat capacity matrix prefactor: IBDB19 uses
    ``w_j w_j'`` while NJC23 uses ``(w_j + w_j')^2 / 4``. They are equal only on
    the diagonal, so the intra-band kappa is the same, and the inter-band kappa
    of IBDB19 is smaller.

    """
    kappa_intra, kappa_inter = namgf3_kappa[transport_type]
    np.testing.assert_allclose(kappa_intra, ref_intra + [0, 0, 0], atol=1e-3)
    np.testing.assert_allclose(
        kappa_inter, ref_inter[transport_type] + [0, 0, 0], atol=1e-3
    )
