"""Test spectral_function.py."""

from pathlib import Path

import h5py
import numpy as np
import pytest

from phono3py import Phono3py
from phono3py.phonon3.spectral_function import SpectralFunction, run_spectral_function


def test_SpectralFunction(si_pbesol: Phono3py):
    """Frequency shifts and spectral functions of Si."""
    ref_shifts = [
        [
            [
                -0.00842942,
                -0.00921169,
                -0.00456736,
                -0.00069714,
                0.00147206,
                0.00426932,
                0.00268400,
            ],
            [
                -0.00842942,
                -0.00921169,
                -0.00456736,
                -0.00069714,
                0.00147206,
                0.00426932,
                0.00268400,
            ],
            [
                -0.02115776,
                -0.02243651,
                -0.01666744,
                -0.01376594,
                -0.01213035,
                0.00749964,
                0.01697908,
            ],
            [
                -0.08571522,
                -0.07780689,
                -0.06085419,
                -0.05689121,
                -0.03788365,
                0.02678091,
                0.05806523,
            ],
            [
                -0.08758270,
                -0.07620261,
                -0.05618724,
                -0.04146004,
                -0.04588156,
                -0.00290361,
                0.05553010,
            ],
            [
                -0.08758270,
                -0.07620261,
                -0.05618724,
                -0.04146004,
                -0.04588156,
                -0.00290361,
                0.05553010,
            ],
        ],
        [
            [
                -0.02554585,
                -0.02785483,
                -0.01756369,
                -0.00762363,
                0.00324673,
                0.01514526,
                0.01046414,
            ],
            [
                -0.02057707,
                -0.02182060,
                -0.01333010,
                -0.00592269,
                -0.00004638,
                0.01043721,
                0.00963674,
            ],
            [
                -0.04206285,
                -0.04584050,
                -0.03548145,
                -0.02955483,
                -0.01434209,
                0.02527792,
                0.03075417,
            ],
            [
                -0.06529934,
                -0.06017110,
                -0.04371597,
                -0.04776096,
                -0.03019718,
                0.03354074,
                0.04733632,
            ],
            [
                -0.10048695,
                -0.08560399,
                -0.06791562,
                -0.07186565,
                -0.09893500,
                0.01375479,
                0.10487789,
            ],
            [
                -0.08319308,
                -0.07103629,
                -0.05316349,
                -0.05143352,
                -0.05008472,
                0.02408224,
                0.06725220,
            ],
        ],
    ]
    ref_spectral_functions = [
        [
            [
                0.00000000,
                0.00003784,
                0.00001153,
                0.00000051,
                0.00000050,
                0.00000003,
                0.00000000,
            ],
            [
                0.00000000,
                0.00003784,
                0.00001153,
                0.00000051,
                0.00000050,
                0.00000003,
                0.00000000,
            ],
            [
                0.00000000,
                0.00713394,
                0.00016549,
                0.00000745,
                0.00000781,
                0.00000443,
                0.00000022,
            ],
            [
                0.00000000,
                0.00027860,
                0.00119314,
                0.04172277,
                0.00080043,
                0.00020910,
                0.00001531,
            ],
            [
                0.00000000,
                0.00030965,
                0.00101545,
                0.67103577,
                0.00037543,
                0.00026948,
                0.00003714,
            ],
            [
                0.00000000,
                0.00030965,
                0.00101545,
                0.67103577,
                0.00037543,
                0.00026948,
                0.00003714,
            ],
        ],
        [
            [
                -0.00000002,
                0.00072522,
                0.00008737,
                0.00000613,
                0.00000480,
                0.00000046,
                0.00000000,
            ],
            [
                0.00000001,
                0.20564407,
                0.00015086,
                0.00000836,
                0.00000604,
                0.00000124,
                0.00000000,
            ],
            [
                -0.00000020,
                0.00023568,
                0.00518775,
                0.00007545,
                0.00006676,
                0.00001836,
                0.00000000,
            ],
            [
                -0.00000015,
                0.00025669,
                0.00185618,
                0.00147984,
                0.00049085,
                0.00011471,
                0.00000000,
            ],
            [
                -0.00000007,
                0.00040802,
                0.00111093,
                0.01111597,
                0.00033434,
                0.00044290,
                0.00000000,
            ],
            [
                -0.00000006,
                0.00033198,
                0.00101678,
                0.02841672,
                0.00053342,
                0.00027514,
                0.00000000,
            ],
        ],
    ]
    si_pbesol.mesh_numbers = [5, 5, 5]
    si_pbesol.init_phph_interaction(
        exclude_gamma_acoustic=True,
        is_symmetry_adapted=True,
        average_degenerate_weights=True,
    )
    sf = SpectralFunction(
        si_pbesol.phph_interaction,
        si_pbesol.grid.grg2bzg[[1, 7]],
        frequency_points=[0, 5, 10, 15, 20, 25, 30],
        temperatures=[300],
    )
    sf.run()
    np.testing.assert_allclose(sf.shifts[0, 0], ref_shifts, rtol=0, atol=1e-4)
    np.testing.assert_allclose(
        sf.spectral_functions[0, 0], ref_spectral_functions, rtol=0, atol=1e-4
    )


@pytest.mark.parametrize("write_txt", [False, True])
@pytest.mark.parametrize("write_hdf5", [False, True])
def test_run_spectral_function_messages(
    si_pbesol: Phono3py,
    write_txt: bool,
    write_hdf5: bool,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
):
    """The names of the written files, and no others, are shown."""
    monkeypatch.chdir(tmp_path)
    si_pbesol.mesh_numbers = [4, 4, 4]
    si_pbesol.init_phph_interaction()
    assert si_pbesol.phph_interaction is not None
    capsys.readouterr()
    run_spectral_function(
        si_pbesol.phph_interaction,
        [1],
        temperatures=[300],
        num_frequency_points=5,
        band_indices=[np.array([0, 1]), np.array([2, 3])],
        write_txt=write_txt,
        write_hdf5=write_hdf5,
        log_level=1,
    )
    shown = [
        line.split('"')[1]
        for line in capsys.readouterr().out.splitlines()
        if line.startswith("Spectral functions were")
    ]
    assert len(shown) == 2 * write_txt + write_hdf5
    assert sorted(shown) == sorted(path.name for path in tmp_path.iterdir())


def test_run_spectral_function_band_index(
    si_pbesol: Phono3py, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    """band_index in the hdf5 file has one dimension for sets of any sizes."""
    monkeypatch.chdir(tmp_path)
    si_pbesol.mesh_numbers = [4, 4, 4]
    results = {}
    for name, band_indices in (("all", None), ("sets", [[3], [0, 1]])):
        with monkeypatch.context() as context:
            context.setattr(si_pbesol, "band_indices", band_indices)
            si_pbesol.init_phph_interaction()
            si_pbesol.run_spectral_function(
                [1],
                [300],
                frequency_points=np.linspace(0, 15, 6),
                write_hdf5=True,
                output_filename=name,
            )
        (filename,) = tmp_path.glob(f"*.{name}.hdf5")
        with h5py.File(filename) as f:
            results[name] = (f["band_index"][:], f["spectral_function"][:])
    np.testing.assert_array_equal(results["all"][0], np.arange(6))
    band_index, spectral_functions = results["sets"]
    np.testing.assert_array_equal(band_index, [3, 0, 1])
    np.testing.assert_allclose(
        spectral_functions, results["all"][1][:, band_index], rtol=1e-6, atol=1e-10
    )
