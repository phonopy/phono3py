"""Test spectral_function.py."""

from pathlib import Path

import h5py
import numpy as np
import pytest

from phono3py import Phono3py
from phono3py.phonon3.spectral_function import SpectralFunction, run_spectral_function


@pytest.mark.parametrize("check_bands", [False, True])
def test_SpectralFunction(si_pbesol: Phono3py, check_bands: bool):
    """Spectral function of Si."""
    ref_shifts = [
        [
            [
                -0.00491549,
                -0.00513379,
                -0.00549296,
                -0.00377646,
                -0.00342792,
                -0.00178271,
                0.00063823,
                0.00208652,
                0.00376214,
                0.00262103,
            ],
            [
                -0.00491549,
                -0.00513379,
                -0.00549296,
                -0.00377646,
                -0.00342792,
                -0.00178271,
                0.00063823,
                0.00208652,
                0.00376214,
                0.00262103,
            ],
            [
                -0.01200352,
                -0.01272740,
                -0.01213832,
                -0.00902171,
                -0.01079296,
                -0.01033632,
                -0.00661888,
                0.00196845,
                0.01212704,
                0.01037479,
            ],
            [
                -0.12224881,
                -0.12186476,
                -0.10950402,
                -0.09619987,
                -0.10705652,
                -0.13503653,
                -0.20145401,
                -0.07468261,
                0.15954608,
                0.16311580,
            ],
            [
                -0.12117175,
                -0.11966157,
                -0.10786945,
                -0.09635481,
                -0.10686396,
                -0.12762500,
                -0.20163789,
                -0.08374266,
                0.15834565,
                0.16375939,
            ],
            [
                -0.12117175,
                -0.11966157,
                -0.10786945,
                -0.09635481,
                -0.10686396,
                -0.12762500,
                -0.20163789,
                -0.08374266,
                0.15834565,
                0.16375939,
            ],
        ],
        [
            [
                -0.01895098,
                -0.01944799,
                -0.02343492,
                -0.01391542,
                -0.00562335,
                -0.00675556,
                -0.00299433,
                0.00568717,
                0.01407410,
                0.01103152,
            ],
            [
                -0.01883020,
                -0.01904414,
                -0.02189420,
                -0.01497364,
                -0.00887001,
                -0.00907876,
                -0.00600166,
                0.00297018,
                0.01485332,
                0.01364674,
            ],
            [
                -0.04158644,
                -0.04204489,
                -0.04660642,
                -0.03449069,
                -0.02581911,
                -0.03329617,
                -0.02458896,
                -0.00519089,
                0.03119712,
                0.04283032,
            ],
            [
                -0.09542060,
                -0.09131037,
                -0.08642350,
                -0.07536168,
                -0.07744657,
                -0.10100751,
                -0.11855897,
                -0.05851935,
                0.08976609,
                0.12789279,
            ],
            [
                -0.11827973,
                -0.11431900,
                -0.10875016,
                -0.10196855,
                -0.10719767,
                -0.13236285,
                -0.19702133,
                -0.09252739,
                0.14584477,
                0.17195801,
            ],
            [
                -0.11277741,
                -0.10757643,
                -0.10150954,
                -0.09524697,
                -0.10202478,
                -0.12884057,
                -0.18556233,
                -0.08932224,
                0.13482432,
                0.16483631,
            ],
        ],
    ]
    ref_spec_funcs = [
        [
            [
                0.00000000,
                0.00001578,
                0.00000272,
                0.00000161,
                0.00000013,
                0.00000032,
                0.00000006,
                0.00000006,
                0.00000001,
                0.00000000,
            ],
            [
                0.00000000,
                0.00001578,
                0.00000272,
                0.00000161,
                0.00000013,
                0.00000032,
                0.00000006,
                0.00000006,
                0.00000001,
                0.00000000,
            ],
            [
                0.00000000,
                0.00223977,
                0.00005791,
                0.00001160,
                0.00000066,
                0.00000259,
                0.00000098,
                0.00000112,
                0.00000029,
                0.00000000,
            ],
            [
                0.00000000,
                0.00012503,
                0.00049470,
                0.00089500,
                0.00632551,
                0.00256627,
                0.00044659,
                0.00118653,
                0.00029733,
                0.00000000,
            ],
            [
                0.00000000,
                0.00013193,
                0.00044796,
                0.00083448,
                0.00540572,
                0.00352615,
                0.00026154,
                0.00125032,
                0.00031326,
                0.00000000,
            ],
            [
                0.00000000,
                0.00013193,
                0.00044796,
                0.00083448,
                0.00540572,
                0.00352615,
                0.00026154,
                0.00125032,
                0.00031326,
                0.00000000,
            ],
        ],
        [
            [
                -0.00000000,
                0.00320096,
                0.00007269,
                0.00008693,
                0.00000484,
                0.00000526,
                0.00000203,
                0.00000189,
                0.00000039,
                0.00000000,
            ],
            [
                0.00000000,
                0.00055197,
                0.00022117,
                0.00012818,
                0.00000952,
                0.00000843,
                0.00000335,
                0.00000334,
                0.00000105,
                0.00000000,
            ],
            [
                0.00000000,
                0.00014311,
                0.00162453,
                0.00335197,
                0.00009023,
                0.00005696,
                0.00004058,
                0.00002353,
                0.00001610,
                0.00000000,
            ],
            [
                0.00000000,
                0.00018525,
                0.00041136,
                0.00272557,
                0.01393003,
                0.00057594,
                0.00031515,
                0.00034235,
                0.00017612,
                0.00000000,
            ],
            [
                0.00000000,
                0.00016156,
                0.00034722,
                0.00132145,
                0.04066875,
                0.00134953,
                0.00030062,
                0.00087157,
                0.00029123,
                0.00000000,
            ],
            [
                -0.00000000,
                0.00016722,
                0.00030198,
                0.00114459,
                0.01745510,
                0.00141671,
                0.00035262,
                0.00084328,
                0.00029789,
                0.00000000,
            ],
        ],
    ]

    si_pbesol.mesh_numbers = [9, 9, 9]
    if check_bands:
        si_pbesol.band_indices = [[4, 5]]
    si_pbesol.init_phph_interaction()
    sf = SpectralFunction(
        si_pbesol.phph_interaction,
        si_pbesol.grid.grg2bzg[[1, 103]],
        temperatures=[
            300,
        ],
        num_frequency_points=10,
        log_level=1,
    )
    sf.run()

    if check_bands:
        np.testing.assert_allclose(
            np.array(ref_shifts)[:, [4, 5], :],
            sf.shifts[0, 0],
            atol=1e-2,
        )
        np.testing.assert_allclose(
            np.array(ref_spec_funcs)[:, [4, 5], :],
            sf.spectral_functions[0, 0],
            atol=1e-2,
            rtol=1e-2,
        )
    else:
        # for line in sf.shifts[0, 0, 0]:
        #     print("[", ",".join([f"{val:.8f}" for val in line]), "],")
        # print("")
        # for line in sf.shifts[0, 0, 1]:
        #     print("[", ",".join([f"{val:.8f}" for val in line]), "],")

        for line in sf.spectral_functions[0, 0, 0]:
            print("[", ",".join([f"{val:.8f}" for val in line]), "],")
        print("")
        for line in sf.spectral_functions[0, 0, 1]:
            print("[", ",".join([f"{val:.8f}" for val in line]), "],")

        np.testing.assert_allclose(ref_shifts, sf.shifts[0, 0], atol=1e-2)
        np.testing.assert_allclose(
            ref_spec_funcs, sf.spectral_functions[0, 0], atol=1e-2, rtol=1e-2
        )

    if check_bands:
        si_pbesol.band_indices = None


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
