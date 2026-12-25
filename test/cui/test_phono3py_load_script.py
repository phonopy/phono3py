"""Tests of phono3py-load script."""

from __future__ import annotations

import lzma
import os
import pathlib
import tempfile
from collections.abc import Sequence

import h5py
import numpy as np
import pytest

import phono3py
from phono3py.cui.phono3py_argparse import Phono3pyMockArgs, get_run_parser
from phono3py.cui.phono3py_script import main
from phono3py.cui.settings import Phono3pySettings
from phono3py.file_IO import write_FORCES_FC2, write_FORCES_FC3
from phono3py.phonon.grid_phonons import GridPhonons

cwd = pathlib.Path(__file__).parent


def test_phono3py_load():
    """Test phono3py-load script."""
    with tempfile.TemporaryDirectory() as temp_dir:
        original_cwd = pathlib.Path.cwd()
        os.chdir(temp_dir)

        try:
            # Check sys.exit(0)
            argparse_control = _get_phono3py_load_args(
                cwd / ".." / "phono3py_params_Si-111-222.yaml",
            )
            with pytest.raises(SystemExit) as excinfo:
                main(**argparse_control)
            assert excinfo.value.code == 0

            argparse_control = _get_phono3py_load_args(
                "phono3py.yaml",
                is_bterta=True,
                temperatures=[
                    "300",
                ],
                mesh_numbers=["9", "9", "9"],
            )
            with pytest.raises(SystemExit) as excinfo:
                main(**argparse_control)
            assert excinfo.value.code == 0

            with h5py.File("kappa-m999.hdf5", "r") as f:
                assert f["kappa"][0, 0] == pytest.approx(96.7, abs=0.5)  # type: ignore

            # Clean files created by phono3py-load script.
            for created_filename in (
                "phono3py.yaml",
                "fc2.hdf5",
                "fc3.hdf5",
                "kappa-m999.hdf5",
            ):
                file_path = pathlib.Path(created_filename)
                assert file_path.exists()
                file_path.unlink()

            _check_no_files()

        finally:
            os.chdir(original_cwd)


def test_phono3py_load_with_isotope():
    """Test phono3py-load script with isotope option."""
    with tempfile.TemporaryDirectory() as temp_dir:
        original_cwd = pathlib.Path.cwd()
        os.chdir(temp_dir)

        try:
            # Check sys.exit(0)
            argparse_control = _get_phono3py_load_args(
                cwd / ".." / "phono3py_params_Si-111-222.yaml",
            )
            with pytest.raises(SystemExit) as excinfo:
                main(**argparse_control)
            assert excinfo.value.code == 0

            argparse_control = _get_phono3py_load_args(
                "phono3py.yaml",
                is_bterta=True,
                is_isotope=True,
                temperatures=[
                    "300",
                ],
                mesh_numbers=["9", "9", "9"],
            )
            with pytest.raises(SystemExit) as excinfo:
                main(**argparse_control)
            assert excinfo.value.code == 0

            with h5py.File("kappa-m999.hdf5", "r") as f:
                assert f["kappa"][0, 0] == pytest.approx(87.9, abs=0.5)  # type: ignore

            # Clean files created by phono3py-load script.
            for created_filename in (
                "phono3py.yaml",
                "fc2.hdf5",
                "fc3.hdf5",
                "kappa-m999.hdf5",
            ):
                file_path = pathlib.Path(created_filename)
                assert file_path.exists()
                file_path.unlink()

            _check_no_files()

        finally:
            os.chdir(original_cwd)


def test_phono3py_load_symmetrize_tetrahedra():
    """Test phono3py-load script with --symmetrize-tetrahedra by AlN.

    The option lowers kappa_xx by about 0.9 W/m-K. The difference is checked
    instead of the values, which vary by about 0.5 W/m-K among builds.

    """
    kappa_xx = []
    for symmetrize_tetrahedra in (None, True):
        with tempfile.TemporaryDirectory() as temp_dir:
            original_cwd = pathlib.Path.cwd()
            os.chdir(temp_dir)

            try:
                argparse_control = _get_phono3py_load_args(
                    cwd / ".." / "phono3py_params_AlN332.yaml.xz",
                    is_bterta=True,
                    temperatures=[
                        "300",
                    ],
                    mesh_numbers=["4", "4", "3"],
                    symmetrize_tetrahedra=symmetrize_tetrahedra,
                )
                with pytest.raises(SystemExit) as excinfo:
                    main(**argparse_control)
                assert excinfo.value.code == 0

                with h5py.File("kappa-m443.hdf5", "r") as f:
                    kappa_xx.append(f["kappa"][0, 0])  # type: ignore

            finally:
                os.chdir(original_cwd)

    assert kappa_xx[0] - kappa_xx[1] > 0.5


def test_phono3py_load_exclude_gamma_acoustic():
    """Test phono3py-load script with --exclude-gamma-acoustic by Si.

    The frequencies of the acoustic modes at Gamma written in kappa-m555.hdf5
    are exactly zero.

    """
    with tempfile.TemporaryDirectory() as temp_dir:
        original_cwd = pathlib.Path.cwd()
        os.chdir(temp_dir)

        try:
            argparse_control = _get_phono3py_load_args(
                cwd / ".." / "phono3py_params_Si-111-222.yaml",
                is_bterta=True,
                temperatures=[
                    "300",
                ],
                mesh_numbers=["5", "5", "5"],
                exclude_gamma_acoustic=True,
            )
            with pytest.raises(SystemExit) as excinfo:
                main(**argparse_control)
            assert excinfo.value.code == 0

            with h5py.File("kappa-m555.hdf5", "r") as f:
                np.testing.assert_array_equal(f["frequency"][0, :3], 0)  # type: ignore

        finally:
            os.chdir(original_cwd)


@pytest.mark.parametrize("mode", ["--br", "--jdos", "--isotope"])
@pytest.mark.parametrize("option", [None, "--symmetry-adapted"])
def test_phono3py_load_symmetry_adapted(
    monkeypatch: pytest.MonkeyPatch, tmp_path: pathlib.Path, mode: str, option: str
):
    """--symmetry-adapted reaches GridPhonons in the three calculations."""
    flags = []
    init = GridPhonons.__init__

    def _init(self, *args, **kwargs):
        flags.append(kwargs["is_symmetry_adapted"])
        init(self, *args, **kwargs)

    monkeypatch.setattr(GridPhonons, "__init__", _init)
    monkeypatch.chdir(tmp_path)
    options = [str(cwd / ".." / "phono3py_params_Si-111-222.yaml"), mode]
    options += ["--mesh", "3", "3", "3", "--gp", "1", "--ts", "300", "--loglevel", "1"]
    if option is not None:
        options.append(option)
    parser, _ = get_run_parser()
    with pytest.raises(SystemExit) as excinfo:
        main(
            fc_symmetry=True,
            is_nac=True,
            load_phono3py_yaml=True,
            args=parser.parse_args(options),
        )
    assert excinfo.value.code == 0
    assert flags == [option is not None]


def test_phono3py_load_isotope_two_sided_weights(monkeypatch: pytest.MonkeyPatch):
    """Test phono3py-load script with --isotope-two-sided-weights by Si.

    The option reaches Isotope, and it is off without the option.

    """
    import phono3py.conductivity.calculators as calculators

    flags = []
    isotope_class = calculators.Isotope

    def _isotope(*args, **kwargs):
        flags.append(kwargs["use_two_sided_weights"])
        return isotope_class(*args, **kwargs)

    monkeypatch.setattr(calculators, "Isotope", _isotope)
    for use_isotope_two_sided_weights in (None, True):
        with tempfile.TemporaryDirectory() as temp_dir:
            original_cwd = pathlib.Path.cwd()
            os.chdir(temp_dir)

            try:
                argparse_control = _get_phono3py_load_args(
                    cwd / ".." / "phono3py_params_Si-111-222.yaml",
                    is_bterta=True,
                    is_isotope=True,
                    use_isotope_two_sided_weights=use_isotope_two_sided_weights,
                    temperatures=[
                        "300",
                    ],
                    mesh_numbers=["5", "5", "5"],
                )
                with pytest.raises(SystemExit) as excinfo:
                    main(**argparse_control)
                assert excinfo.value.code == 0
            finally:
                os.chdir(original_cwd)

    assert flags == [False, True]


def test_phono3py_load_generates_kappa_hdf5_contents():
    """Run phono3py-load and validate generated kappa hdf5 content."""
    with tempfile.TemporaryDirectory() as temp_dir:
        original_cwd = pathlib.Path.cwd()
        os.chdir(temp_dir)

        try:
            argparse_control = _get_phono3py_load_args(
                cwd / ".." / "phono3py_params_Si-111-222.yaml",
            )
            with pytest.raises(SystemExit) as excinfo:
                main(**argparse_control)
            assert excinfo.value.code == 0

            argparse_control = _get_phono3py_load_args(
                "phono3py.yaml",
                is_bterta=True,
                temperatures=["300"],
                mesh_numbers=["5", "5", "5"],
            )
            with pytest.raises(SystemExit) as excinfo:
                main(**argparse_control)
            assert excinfo.value.code == 0

            kappa_path = pathlib.Path("kappa-m555.hdf5")
            assert kappa_path.exists()

            with h5py.File(kappa_path, "r") as f:
                assert "kappa" in f
                assert "temperature" in f
                assert "mesh" in f
                assert f["kappa"].shape == (1, 6)  # type: ignore
                assert f["temperature"][0] == pytest.approx(300.0)  # type: ignore
                assert np.all(f["mesh"][:] == np.array([5, 5, 5]))  # type: ignore
                assert np.all(np.isfinite(f["kappa"][0]))  # type: ignore
                assert f["kappa"][0, 0] > 0  # type: ignore
                # gv_by_gv: (num_gp, num_band0, 6)
                assert "gv_by_gv" in f
                assert f["gv_by_gv"].ndim == 3  # type: ignore
                assert f["gv_by_gv"].shape[-1] == 6  # type: ignore
                assert np.all(np.isfinite(f["gv_by_gv"][:]))  # type: ignore

            for created_filename in (
                "phono3py.yaml",
                "fc2.hdf5",
                "fc3.hdf5",
                "kappa-m555.hdf5",
            ):
                file_path = pathlib.Path(created_filename)
                assert file_path.exists()
                file_path.unlink()

            _check_no_files()

        finally:
            os.chdir(original_cwd)


def test_phono3py_load_lbte():
    """Test phono3py-load script running direct solution."""
    with tempfile.TemporaryDirectory() as temp_dir:
        original_cwd = pathlib.Path.cwd()
        os.chdir(temp_dir)

        try:
            # Check sys.exit(0)
            argparse_control = _get_phono3py_load_args(
                cwd / ".." / "phono3py_params_Si-111-222.yaml",
            )
            with pytest.raises(SystemExit) as excinfo:
                main(**argparse_control)
            assert excinfo.value.code == 0

            argparse_control = _get_phono3py_load_args(
                "phono3py.yaml",
                is_lbte=True,
                temperatures=[
                    "300",
                ],
                mesh_numbers=["9", "9", "9"],
            )
            with pytest.raises(SystemExit) as excinfo:
                main(**argparse_control)
            assert excinfo.value.code == 0

            with h5py.File("kappa-m999.hdf5", "r") as f:
                assert "kappa" in f
                assert "kappa_RTA" in f
                assert "temperature" in f
                assert "mesh" in f

                kappa = f["kappa"][:]
                kappa_rta = f["kappa_RTA"][:]

                assert kappa.shape == (1, 6)
                assert kappa_rta.shape == (1, 6)
                assert f["temperature"][0] == pytest.approx(300.0)
                assert np.all(f["mesh"][:] == np.array([9, 9, 9]))
                assert np.all(np.isfinite(kappa))
                assert np.all(np.isfinite(kappa_rta))
                assert kappa[0, 0] == pytest.approx(96.14464298898757, abs=0.8)
                assert kappa_rta[0, 0] == pytest.approx(96.66875438843746, abs=0.8)

            with h5py.File("coleigs-m999.hdf5", "r") as f:
                assert "collision_eigenvalues" in f
                coleigs = f["collision_eigenvalues"][:]
                assert coleigs.shape == (1, 630)
                assert np.all(np.isfinite(coleigs))
                assert coleigs[0, 0] == pytest.approx(-4.627938906803178e-17, rel=0.7)

            # Clean files created by phono3py-load script.
            for created_filename in (
                "phono3py.yaml",
                "fc2.hdf5",
                "fc3.hdf5",
                "kappa-m999.hdf5",
                "coleigs-m999.hdf5",
            ):
                file_path = pathlib.Path(created_filename)
                assert file_path.exists()
                file_path.unlink()

            _check_no_files()

        finally:
            os.chdir(original_cwd)


@pytest.mark.parametrize("write_collision", [None, True])
def test_phono3py_load_lbte_with_band_indices(
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    write_collision: bool | None,
):
    """Test direct solution with a part of bands.

    Without --write-collision, the error message is shown and exit code is 1.
    With it, collisions of the bands are written and kappa is not computed.

    """
    monkeypatch.chdir(tmp_path)
    argparse_control = _get_phono3py_load_args(
        cwd / ".." / "phono3py_params_Si111.yaml",
        is_lbte=True,
        band_indices=["5", "6"],
        temperatures=["300"],
        mesh_numbers=["3", "3", "3"],
        write_collision=write_collision,
    )
    with pytest.raises(SystemExit) as excinfo:
        main(**argparse_control)
    out = capsys.readouterr().out

    if write_collision:
        assert excinfo.value.code == 0
        filenames = {p.name for p in tmp_path.glob("collision-*.hdf5")}
        assert filenames == {
            f"collision-m333-g{gp}-b{bi}.hdf5" for gp in (0, 1, 4, 5) for bi in (5, 6)
        }
        assert not list(tmp_path.glob("kappa-*.hdf5"))
        assert "Only collisions are computed" in out
    else:
        assert excinfo.value.code == 1
        assert "Direct solution of LBTE needs all bands." in out
        assert not list(tmp_path.glob("collision-*.hdf5"))


@pytest.mark.parametrize(
    "load_phono3py_yaml,fc_calculator,fc_calculator_options",
    [
        (True, None, None),
        (True, "symfc", None),
        (True, "symfc", "|cutoff=4.0"),
        (False, "symfc", "|cutoff=4.0"),
    ],
)
def test_phono3py_load_with_typeII_dataset(
    fc_calculator: str | None,
    fc_calculator_options: str | None,
    load_phono3py_yaml: bool,
):
    """Test phono3py-load script with typeII dataset.

    When None, fallback to symfc.

    """
    pytest.importorskip("symfc")

    with tempfile.TemporaryDirectory() as temp_dir:
        original_cwd = pathlib.Path.cwd()
        os.chdir(temp_dir)

        try:
            argparse_control = _get_phono3py_load_args(
                cwd / ".." / "phono3py_params_Si-111-222-rd.yaml.xz",
                load_phono3py_yaml=load_phono3py_yaml,
                fc_calculator=fc_calculator,
                fc_calculator_options=fc_calculator_options,
            )
            with pytest.raises(SystemExit) as excinfo:
                main(**argparse_control)
            assert excinfo.value.code == 0

            # Clean files created by phono3py-load script.
            for created_filename in ("phono3py.yaml", "fc2.hdf5", "fc3.hdf5"):
                file_path = pathlib.Path(created_filename)
                if file_path.exists():
                    if created_filename == "fc3.hdf5":
                        with h5py.File(file_path, "r") as f:
                            if fc_calculator_options is None:
                                assert "fc3_nonzero_indices" not in f
                            else:
                                assert "fc3_nonzero_indices" in f
                                assert "fc3_cutoff" in f
                                assert f["fc3_cutoff"][()] == pytest.approx(4.0)  # type: ignore
                    file_path.unlink()

            _check_no_files()

        finally:
            os.chdir(original_cwd)


@pytest.mark.parametrize("load_phono3py_yaml", [True, False])
def test_phono3py_with_QE_calculator(load_phono3py_yaml: bool):
    """Test phono3py-load script with QE calculator."""
    with tempfile.TemporaryDirectory() as temp_dir:
        original_cwd = pathlib.Path.cwd()
        os.chdir(temp_dir)

        try:
            argparse_control = _get_phono3py_load_args(
                cwd / "phono3py_params-qe-Si222.yaml.xz",
                load_phono3py_yaml=load_phono3py_yaml,
                is_bterta=True,
                temperatures=[
                    "300",
                ],
                mesh_numbers=["11", "11", "11"],
            )
            with pytest.raises(SystemExit):
                main(**argparse_control)

            with h5py.File("kappa-m111111.hdf5", "r") as f:
                if load_phono3py_yaml:
                    assert f["kappa"][0, 0] == pytest.approx(121.42, abs=0.15)  # type: ignore
                else:
                    assert f["kappa"][0, 0] == pytest.approx(100.25, abs=0.5)  # type: ignore

            # Clean files created by phono3py/phono3py-load script.
            for created_filename in (
                "phono3py.yaml",
                "fc2.hdf5",
                "fc3.hdf5",
                "kappa-m111111.hdf5",
            ):
                file_path = pathlib.Path(created_filename)
                assert file_path.exists()
                file_path.unlink()

            _check_no_files()

        finally:
            os.chdir(original_cwd)


def test_phono3py_load_with_pypolymlp_si():
    """Test phono3py-load script with pypolymlp.

    First run generates polymlp.yaml.
    Second run uses polymlp.yaml.

    """
    pytest.importorskip("pypolymlp", minversion="0.9.2")
    pytest.importorskip("symfc")

    with tempfile.TemporaryDirectory() as temp_dir:
        original_cwd = pathlib.Path.cwd()
        os.chdir(temp_dir)

        try:
            # Create fc2.hdf5
            argparse_control = _get_phono3py_load_args(
                cwd / ".." / "phono3py_params_Si-111-222-rd.yaml.xz",
                fc_calculator="symfc",
            )
            with pytest.raises(SystemExit) as excinfo:
                main(**argparse_control)
            assert excinfo.value.code == 0
            for created_filename in ("phono3py.yaml", "fc2.hdf5", "fc3.hdf5"):
                file_path = pathlib.Path(created_filename)
                assert file_path.exists()
            pathlib.Path("fc3.hdf5").unlink()

            # Create MLP (polymlp.yaml)
            argparse_control = _get_phono3py_load_args(
                cwd / ".." / "phono3py_params_Si-111-222-rd.yaml.xz",
                use_pypolymlp=True,
            )
            with pytest.raises(SystemExit) as excinfo:
                main(**argparse_control)
            assert excinfo.value.code == 0
            for created_filename in ("phono3py.yaml", "polymlp.yaml"):
                file_path = pathlib.Path(created_filename)
                assert file_path.exists()

            # Create phono3py_mlp_eval_dataset.yaml
            argparse_control = _get_phono3py_load_args(
                "phono3py.yaml",
                fc_calculator="symfc",
                random_displacements="auto",
                use_pypolymlp=True,
            )

            with pytest.raises(SystemExit) as excinfo:
                main(**argparse_control)
            assert excinfo.value.code == 0

            ph3 = phono3py.load("phono3py_mlp_eval_dataset.yaml")
            assert len(ph3.displacements) == 8

            for created_filename in (
                "phono3py.yaml",
                "fc2.hdf5",
                "fc3.hdf5",
                "polymlp.yaml",
                "phono3py_mlp_eval_dataset.yaml",
            ):
                file_path = pathlib.Path(created_filename)
                assert file_path.exists()
                file_path.unlink()

            _check_no_files()

        finally:
            os.chdir(original_cwd)


def test_phono3py_load_with_pypolymlp_nacl():
    """Test phono3py-load script with pypolymlp using NaCl.

    First run generates polymlp.yaml.
    Second run uses polymlp.yaml.

    """
    pytest.importorskip("pypolymlp", minversion="0.9.2")
    pytest.importorskip("symfc")

    with tempfile.TemporaryDirectory() as temp_dir:
        original_cwd = pathlib.Path.cwd()
        os.chdir(temp_dir)

        try:
            # Stage1 (preparation)
            argparse_control = _get_phono3py_load_args(
                cwd / ".." / "phono3py_params_MgO-222rd-444rd.yaml.xz",
                mlp_params="cutoff=4.0,gtinv_maxl=4 4,max_p=1,gtinv_order=2",
                fc_calculator="symfc",
                random_displacements="auto",
                use_pypolymlp=True,
            )
            with pytest.raises(SystemExit) as excinfo:
                main(**argparse_control)
            assert excinfo.value.code == 0

            ph3 = phono3py.load("phono3py_mlp_eval_dataset.yaml")
            assert len(ph3.displacements) == 32

            for created_filename in (
                "phono3py.yaml",
                "fc2.hdf5",
                "fc3.hdf5",
                "polymlp.yaml",
                "phono3py_mlp_eval_dataset.yaml",
            ):
                file_path = pathlib.Path(created_filename)
                assert file_path.exists()

            for created_filename in (
                "fc3.hdf5",
                "phono3py_mlp_eval_dataset.yaml",
            ):
                file_path = pathlib.Path(created_filename)
                assert file_path.exists()
                file_path.unlink()

            # Stage2 (cutoff test)
            argparse_control = _get_phono3py_load_args(
                "phono3py.yaml",
                fc_calculator="symfc",
                fc_calculator_options="|cutoff=4.0",
                random_displacements="auto",
                use_pypolymlp=True,
            )
            with pytest.raises(SystemExit) as excinfo:
                main(**argparse_control)
            assert excinfo.value.code == 0

            ph3 = phono3py.load("phono3py_mlp_eval_dataset.yaml")
            assert len(ph3.displacements) == 8

            for created_filename in (
                "phono3py.yaml",
                "fc2.hdf5",
                "fc3.hdf5",
                "polymlp.yaml",
                "phono3py_mlp_eval_dataset.yaml",
            ):
                file_path = pathlib.Path(created_filename)
                assert file_path.exists()

            for created_filename in (
                "fc3.hdf5",
                "phono3py_mlp_eval_dataset.yaml",
            ):
                file_path = pathlib.Path(created_filename)
                assert file_path.exists()
                file_path.unlink()

            # Stage3 (memsize test)
            argparse_control = _get_phono3py_load_args(
                "phono3py.yaml",
                fc_calculator="symfc",
                fc_calculator_options="|memsize=0.05",
                random_displacements="auto",
                use_pypolymlp=True,
            )
            with pytest.raises(SystemExit) as excinfo:
                main(**argparse_control)
            assert excinfo.value.code == 0

            ph3 = phono3py.load("phono3py_mlp_eval_dataset.yaml")
            assert len(ph3.displacements) == 16

            for created_filename in (
                "phono3py.yaml",
                "fc2.hdf5",
                "fc3.hdf5",
                "polymlp.yaml",
                "phono3py_mlp_eval_dataset.yaml",
            ):
                file_path = pathlib.Path(created_filename)
                assert file_path.exists()

            for created_filename in (
                "fc3.hdf5",
                "phono3py_mlp_eval_dataset.yaml",
            ):
                file_path = pathlib.Path(created_filename)
                assert file_path.exists()
                file_path.unlink()

            # Stage4 (number_estimation_factor)
            argparse_control = _get_phono3py_load_args(
                "phono3py.yaml",
                fc_calculator="symfc",
                fc_calculator_options="|cutoff=4.0",
                random_displacements="auto",
                rd_number_estimation_factor=2.0,
                use_pypolymlp=True,
            )
            with pytest.raises(SystemExit) as excinfo:
                main(**argparse_control)
            assert excinfo.value.code == 0

            ph3 = phono3py.load("phono3py_mlp_eval_dataset.yaml")
            assert len(ph3.displacements) == 4

            for created_filename in (
                "phono3py.yaml",
                "fc2.hdf5",
                "fc3.hdf5",
                "polymlp.yaml",
                "phono3py_mlp_eval_dataset.yaml",
            ):
                file_path = pathlib.Path(created_filename)
                assert file_path.exists()
                file_path.unlink()

            _check_no_files()

        finally:
            os.chdir(original_cwd)


def test_phono3py_load_fc2_fc3_cutoff():
    """Test --fc-calc-opt option for both fc2 and fc3 cutoff."""
    pytest.importorskip("symfc")

    with tempfile.TemporaryDirectory() as temp_dir:
        original_cwd = pathlib.Path.cwd()
        os.chdir(temp_dir)

        try:
            # Stage1 (preparation)
            argparse_control = _get_phono3py_load_args(
                cwd / ".." / "phono3py_params_MgO-222rd-444rd.yaml.xz",
                fc_calculator="symfc",
                fc_calculator_options="cutoff=3.5|cutoff=3.0",
            )
            with pytest.raises(SystemExit) as excinfo:
                main(**argparse_control)
            assert excinfo.value.code == 0

            for created_filename in ("phono3py.yaml", "fc2.hdf5", "fc3.hdf5"):
                file_path = pathlib.Path(created_filename)
                if file_path.exists():
                    if created_filename == "fc3.hdf5":
                        with h5py.File(file_path, "r") as f:
                            assert "fc3_cutoff" in f
                            assert f["fc3_cutoff"][()] == pytest.approx(3.0)  # type: ignore
                    elif created_filename == "fc2.hdf5":
                        with h5py.File(file_path, "r") as f:
                            assert "cutoff" in f
                            assert f["cutoff"][()] == pytest.approx(3.5)  # type: ignore
                    file_path.unlink()

            _check_no_files()

        finally:
            os.chdir(original_cwd)


def test_phono3py_load_write_phonon():
    """Test phono3py-load script with write_phonon."""
    with tempfile.TemporaryDirectory() as temp_dir:
        original_cwd = pathlib.Path.cwd()
        os.chdir(temp_dir)

        try:
            # Check sys.exit(0)
            argparse_control = _get_phono3py_load_args(
                cwd / ".." / "phono3py_params_Si-111-222.yaml",
                write_phonon=True,
                mesh_numbers=["5", "5", "5"],
            )
            with pytest.raises(SystemExit) as excinfo:
                main(**argparse_control)
            assert excinfo.value.code == 0

            # Clean files created by phono3py-load script.
            for created_filename in (
                "phonon-m555.hdf5",
                "fc3.hdf5",
            ):
                file_path = pathlib.Path(created_filename)
                assert file_path.exists()
                file_path.unlink()

            argparse_control = _get_phono3py_load_args(
                "phono3py.yaml",
                write_phonon=True,
                mesh_numbers=["5", "5", "5"],
            )
            with pytest.raises(SystemExit) as excinfo:
                main(**argparse_control)
            assert excinfo.value.code == 0

            for created_filename in (
                "phono3py.yaml",
                "fc2.hdf5",
                "phonon-m555.hdf5",
            ):
                file_path = pathlib.Path(created_filename)
                assert file_path.exists()
                file_path.unlink()

            _check_no_files()

        finally:
            os.chdir(original_cwd)


def test_phono3py_load_write_phonon_with_q_direction():
    """The phonons at Gamma are written without NAC although q-direction is given."""
    with tempfile.TemporaryDirectory() as temp_dir:
        original_cwd = pathlib.Path.cwd()
        os.chdir(temp_dir)

        try:
            argparse_control = _get_phono3py_load_args(
                cwd / ".." / "phono3py_params_NaCl222.yaml.xz",
                write_phonon=True,
                nac_q_direction=["1", "0", "0"],
                mesh_numbers=["5", "5", "5"],
            )
            with pytest.raises(SystemExit) as excinfo:
                main(**argparse_control)
            assert excinfo.value.code == 0

            with h5py.File("phonon-m555.hdf5") as f:
                assert (f["grid_address"][0] == 0).all()
                np.testing.assert_allclose(f["frequency"][0, 3:], 4.59488262, atol=1e-5)
        finally:
            os.chdir(original_cwd)


def test_phono3py_load_read_gamma():
    """Test phono3py-load script with read_gamma."""
    with tempfile.TemporaryDirectory() as temp_dir:
        original_cwd = pathlib.Path.cwd()
        os.chdir(temp_dir)

        try:
            # Check sys.exit(0)
            argparse_control = _get_phono3py_load_args(
                cwd / ".." / "phono3py_params_Si-111-222.yaml",
                mesh_numbers=["5", "5", "5"],
                is_bterta=True,
                temperatures=[
                    "300",
                ],
            )
            with pytest.raises(SystemExit) as excinfo:
                main(**argparse_control)
            assert excinfo.value.code == 0

            with h5py.File("kappa-m555.hdf5", "r") as f:
                kappa_val = f["kappa"][0, 0]  # type: ignore

            for created_filename in ("fc3.hdf5",):
                file_path = pathlib.Path(created_filename)
                assert file_path.exists()
                file_path.unlink()

            argparse_control = _get_phono3py_load_args(
                "phono3py.yaml",
                read_gamma=True,
                mesh_numbers=["5", "5", "5"],
                is_bterta=True,
                temperatures=[
                    "300",
                ],
            )
            with pytest.raises(SystemExit) as excinfo:
                main(**argparse_control)
            assert excinfo.value.code == 0

            assert not pathlib.Path("fc3.hdf5").exists()

            with h5py.File("kappa-m555.hdf5", "r") as f:
                np.testing.assert_almost_equal(f["kappa"][0, 0], kappa_val, decimal=3)  # type: ignore

            for created_filename in (
                "phono3py.yaml",
                "fc2.hdf5",
                "kappa-m555.hdf5",
            ):
                file_path = pathlib.Path(created_filename)
                assert file_path.exists()
                file_path.unlink()

            _check_no_files()

        finally:
            os.chdir(original_cwd)


def test_phono3py_load_write_gamma():
    """Test phono3py-load script with read_gamma."""
    with tempfile.TemporaryDirectory() as temp_dir:
        original_cwd = pathlib.Path.cwd()
        os.chdir(temp_dir)

        try:
            # Check sys.exit(0)
            argparse_control = _get_phono3py_load_args(
                cwd / ".." / "phono3py_params_Si-111-222.yaml",
                mesh_numbers=["5", "5", "5"],
                is_bterta=True,
                temperatures=[
                    "300",
                ],
                write_gamma=True,
            )
            with pytest.raises(SystemExit) as excinfo:
                main(**argparse_control)
            assert excinfo.value.code == 0

            with h5py.File("kappa-m555.hdf5", "r") as f:
                kappa_val = f["kappa"][0, 0]  # type: ignore

            # Clean files created by phono3py-load script.
            for created_filename in ("fc3.hdf5", "kappa-m555.hdf5"):
                file_path = pathlib.Path(created_filename)
                assert file_path.exists()
                file_path.unlink()

            argparse_control = _get_phono3py_load_args(
                "phono3py.yaml",
                read_gamma=True,
                mesh_numbers=["5", "5", "5"],
                is_bterta=True,
                temperatures=[
                    "300",
                ],
            )
            with pytest.raises(SystemExit) as excinfo:
                main(**argparse_control)
            assert excinfo.value.code == 0

            assert not pathlib.Path("fc3.hdf5").exists()

            with h5py.File("kappa-m555.hdf5", "r") as f:
                np.testing.assert_almost_equal(f["kappa"][0, 0], kappa_val, decimal=3)  # type: ignore

            for created_filename in (
                "phono3py.yaml",
                "fc2.hdf5",
                "kappa-m555.hdf5",
            ):
                file_path = pathlib.Path(created_filename)
                assert file_path.exists()
                file_path.unlink()

            for gp in [0, 1, 2, 6, 7, 8, 9, 12, 13, 40]:
                created_filename = f"kappa-m555-g{gp}.hdf5"
                file_path = pathlib.Path(created_filename)
                assert file_path.exists()
                file_path.unlink()

            _check_no_files()

        finally:
            os.chdir(original_cwd)


def test_phono3py_load_write_gamma_contains_isotope_and_N_U():
    """Test write_gamma output contains gamma datasets and expected element values."""
    with tempfile.TemporaryDirectory() as temp_dir:
        original_cwd = pathlib.Path.cwd()
        os.chdir(temp_dir)

        try:
            argparse_control = _get_phono3py_load_args(
                cwd / ".." / "phono3py_params_Si-111-222.yaml",
                mesh_numbers=["9", "9", "9"],
                is_bterta=True,
                is_isotope=True,
                is_N_U=True,
                temperatures=["300"],
                write_gamma=True,
            )
            with pytest.raises(SystemExit) as excinfo:
                main(**argparse_control)
            assert excinfo.value.code == 0

            kappa_file = pathlib.Path("kappa-m999.hdf5")
            assert kappa_file.exists()
            with h5py.File(kappa_file, "r") as f:
                assert "gamma" in f
                assert "gamma_isotope" in f
                assert "gamma_N" in f
                assert "gamma_U" in f

                gamma = f["gamma"][:]
                gamma_isotope = f["gamma_isotope"][:]
                gamma_n = f["gamma_N"][:]
                gamma_u = f["gamma_U"][:]

                assert gamma.shape == (1, 35, 6)
                assert gamma_isotope.shape == (35, 6)
                assert gamma_n.shape == (1, 35, 6)
                assert gamma_u.shape == (1, 35, 6)
                assert np.all(np.isfinite(gamma))
                assert np.all(np.isfinite(gamma_isotope))
                assert np.all(np.isfinite(gamma_n))
                assert np.all(np.isfinite(gamma_u))

                assert np.max(gamma) == pytest.approx(0.07279890065189869, rel=0.2)
                assert np.max(gamma_n) == pytest.approx(0.04573886317305927, rel=0.2)
                assert np.max(gamma_u) == pytest.approx(0.045010833987380004, rel=0.2)
                assert np.max(gamma_isotope) == pytest.approx(
                    0.014355506081254441, rel=0.2
                )
                assert np.max(np.abs(gamma - (gamma_n + gamma_u))) < 1e-10

            # Per-grid-point files should contain gv_by_gv.
            gp_files = sorted(pathlib.Path(".").glob("kappa-m999-g*.hdf5"))
            assert gp_files, "No per-grid-point kappa files found"
            with h5py.File(gp_files[0], "r") as f_gp:
                assert "gv_by_gv" in f_gp
                gv_by_gv = f_gp["gv_by_gv"][:]
                # gv_by_gv shape: (num_band0, 6)
                assert gv_by_gv.ndim == 2
                assert gv_by_gv.shape[-1] == 6
                assert np.all(np.isfinite(gv_by_gv))

            for created_filename in (
                "phono3py.yaml",
                "fc2.hdf5",
                "fc3.hdf5",
                "kappa-m999.hdf5",
            ):
                file_path = pathlib.Path(created_filename)
                assert file_path.exists()
                file_path.unlink()

            for file_path in pathlib.Path(".").glob("kappa-m999-g*.hdf5"):
                file_path.unlink()

            _check_no_files()

        finally:
            os.chdir(original_cwd)


def test_phono3py_load_write_gamma_detail_outputs_hdf5():
    """Test write_gamma_detail creates gamma_detail hdf5 files with core datasets."""
    with tempfile.TemporaryDirectory() as temp_dir:
        original_cwd = pathlib.Path.cwd()
        os.chdir(temp_dir)

        try:
            argparse_control = _get_phono3py_load_args(
                cwd / ".." / "phono3py_params_Si-111-222.yaml",
                mesh_numbers=["9", "9", "9"],
                is_bterta=True,
                is_full_fc=True,
                temperatures=["300"],
                write_gamma=True,
                write_gamma_detail=True,
            )
            with pytest.raises(SystemExit) as excinfo:
                main(**argparse_control)
            assert excinfo.value.code == 0

            gamma_detail_files = sorted(
                pathlib.Path(".").glob("gamma_detail-m999*.hdf5")
            )
            assert gamma_detail_files

            with h5py.File(gamma_detail_files[0], "r") as f:
                assert "gamma_detail" in f
                assert "temperature" in f
                assert "mesh" in f
                assert "triplet" in f
                assert "triplet_all" in f
                assert f["temperature"][0] == pytest.approx(300.0)
                assert np.all(f["mesh"][:] == np.array([9, 9, 9]))

                gamma_detail = f["gamma_detail"][:]
                assert gamma_detail.shape == (1, 35, 6, 6, 6)
                assert gamma_detail.size > 0
                assert gamma_detail[0, 0, 0, 0, 0] == pytest.approx(0.0, abs=1e-16)
                assert np.max(gamma_detail) == pytest.approx(
                    2.243623483101439e-04, abs=0.0001
                )
                assert np.count_nonzero(gamma_detail) > 100

                gp = int(f["grid_point"][()])
                weight = f["weight"][:]
                gamma_tp = gamma_detail.sum(axis=-1).sum(axis=-1)
                gamma_from_detail = np.dot(weight, gamma_tp[0])

            with h5py.File(f"kappa-m999-g{gp}.hdf5", "r") as f_gp:
                gamma_gp = f_gp["gamma"][0]

            assert np.sum(gamma_from_detail) == pytest.approx(
                np.sum(gamma_gp), rel=1e-10
            )

            for created_filename in (
                "phono3py.yaml",
                "fc2.hdf5",
                "fc3.hdf5",
                "kappa-m999.hdf5",
            ):
                file_path = pathlib.Path(created_filename)
                assert file_path.exists()
                file_path.unlink()

            for file_path in pathlib.Path(".").glob("gamma_detail-m999*.hdf5"):
                file_path.unlink()

            for file_path in pathlib.Path(".").glob("kappa-m999-g*.hdf5"):
                file_path.unlink()

            _check_no_files()

        finally:
            os.chdir(original_cwd)


def test_phono3py_load_fc3_r0_average():
    """Test phono3py-load script with is_fc3_r0_average."""
    is_fc3_r0_average = Phono3pySettings().is_fc3_r0_average
    assert is_fc3_r0_average is True

    with tempfile.TemporaryDirectory() as temp_dir:
        original_cwd = pathlib.Path.cwd()
        os.chdir(temp_dir)

        try:
            argparse_control = _get_phono3py_load_args(
                cwd / ".." / "phono3py_params_AlN332.yaml.xz",
                load_phono3py_yaml=True,
            )
            with pytest.raises(SystemExit) as excinfo:
                main(**argparse_control)
            assert excinfo.value.code == 0

            argparse_control = _get_phono3py_load_args(
                "phono3py.yaml",
                mesh_numbers="11 11 6",
                is_bterta=True,
                temperatures=[
                    "300",
                ],
                is_fc3_r0_average=not is_fc3_r0_average,
                load_phono3py_yaml=True,
                v5=True,
            )
            with pytest.raises(SystemExit) as excinfo:
                main(**argparse_control)
            assert excinfo.value.code == 0

            with h5py.File("kappa-m11116.hdf5", "r") as f:
                np.testing.assert_allclose(
                    f["kappa"][0, :3],  # type: ignore
                    [233.2308, 233.2308, 213.5125],
                    atol=0.01,
                )

            file_path = pathlib.Path("kappa-m11116.hdf5")
            assert file_path.exists()
            file_path.unlink()

            argparse_control = _get_phono3py_load_args(
                "phono3py.yaml",
                mesh_numbers="11 11 6",
                is_bterta=True,
                temperatures=[
                    "300",
                ],
                is_fc3_r0_average=is_fc3_r0_average,
                load_phono3py_yaml=True,
                v5=True,
            )
            with pytest.raises(SystemExit) as excinfo:
                main(**argparse_control)
            assert excinfo.value.code == 0

            with h5py.File("kappa-m11116.hdf5", "r") as f:
                np.testing.assert_allclose(
                    f["kappa"][0, :3],  # type: ignore
                    [241.1145, 241.1145, 220.1515],
                    atol=0.01,
                )

            # Clean files created by phono3py-load script.
            for created_filename in (
                "fc3.hdf5",
                "fc2.hdf5",
                "phono3py.yaml",
                "kappa-m11116.hdf5",
            ):
                file_path = pathlib.Path(created_filename)
                assert file_path.exists()
                file_path.unlink()

            _check_no_files()

        finally:
            os.chdir(original_cwd)


def test_phono3py_load_FORCES_FC3_xz():
    """Test phono3py-load script with reading FORCES_FC3.xz."""
    with tempfile.TemporaryDirectory() as temp_dir:
        original_cwd = pathlib.Path.cwd()
        os.chdir(temp_dir)

        with open(cwd / ".." / "FORCES_FC3_si_pbesol", "rb") as f_in:
            with lzma.open("FORCES_FC3.xz", "wb") as f_out:
                f_out.write(f_in.read())

        try:
            # Check sys.exit(0)
            argparse_control = _get_phono3py_load_args(
                cwd / ".." / "phono3py_si_pbesol.yaml",
            )
            with pytest.raises(SystemExit) as excinfo:
                main(**argparse_control)
            assert excinfo.value.code == 0

            pathlib.Path("FORCES_FC3.xz").unlink()

            for created_filename in ("phono3py.yaml", "fc3.hdf5", "fc2.hdf5"):
                file_path = pathlib.Path(created_filename)
                assert file_path.exists()
                file_path.unlink()

            _check_no_files()

        finally:
            os.chdir(original_cwd)


def test_phono3py_load_FORCES_FC2_xz():
    """Test phono3py-load script with reading FORCES_FC2.xz."""
    with tempfile.TemporaryDirectory() as temp_dir:
        original_cwd = pathlib.Path.cwd()
        os.chdir(temp_dir)

        ph3 = phono3py.load(cwd / ".." / "phono3py_params_Si-111-222-fd.yaml.xz")
        ph3.save("phono3py_disp.yaml", settings={"force_sets": False})
        assert ph3.dataset is not None
        assert ph3.forces is not None
        assert ph3.phonon_forces is not None
        write_FORCES_FC2(ph3.dataset, ph3.phonon_forces)
        write_FORCES_FC3(ph3.dataset, ph3.forces)

        with open("FORCES_FC2", "rb") as f_in:
            with lzma.open("FORCES_FC2.xz", "wb") as f_out:
                f_out.write(f_in.read())

        pathlib.Path("FORCES_FC2").unlink()

        try:
            # Check sys.exit(0)
            argparse_control = _get_phono3py_load_args()
            with pytest.raises(SystemExit) as excinfo:
                main(**argparse_control)
            assert excinfo.value.code == 0

            pathlib.Path("FORCES_FC2.xz").unlink()
            pathlib.Path("FORCES_FC3").unlink()
            pathlib.Path("phono3py_disp.yaml").unlink()

            for created_filename in ("phono3py.yaml", "fc3.hdf5", "fc2.hdf5"):
                file_path = pathlib.Path(created_filename)
                assert file_path.exists()
                file_path.unlink()

            _check_no_files()

        finally:
            os.chdir(original_cwd)


@pytest.mark.parametrize("save_params", [False, True])
def test_create_forces_fc3_fc2_rd(save_params: bool):
    """Test phono3py with random displacements."""

    def check_supercell_energies(num_fc3_force_files: int, num_fc2_force_files: int):
        ph3 = phono3py.load("phono3py_params.yaml", produce_fc=False)
        assert ph3.supercell_energies is not None
        np.testing.assert_allclose(
            ph3.supercell_energies,
            [
                -223.886324,
                -223.875031,
                -223.880732,
                -223.885302,
                -223.886291,
                -223.880438,
                -223.879852,
                -223.885472,
                -223.881605,
                -223.884761,
                -223.876625,
                -223.880542,
                -223.883219,
                -223.88378,
                -223.879651,
                -223.884732,
                -223.87873,
                -223.884416,
                -223.881279,
                -223.877764,
            ][:num_fc3_force_files],
        )
        assert ph3.phonon_supercell_energies is not None
        np.testing.assert_allclose(
            ph3.phonon_supercell_energies,
            [-1791.121997, -1791.131866][:num_fc2_force_files],
        )

    if save_params:
        created_filenames = ("phono3py_params.yaml",)
    else:
        created_filenames = ("FORCES_FC3", "FORCES_FC2")

    with tempfile.TemporaryDirectory() as temp_dir:
        original_cwd = pathlib.Path.cwd()
        os.chdir(temp_dir)

        try:
            argparse_control = _get_phono3py_load_args(
                phono3py_yaml_filepath=cwd
                / "vaspruns_NaCl_rd"
                / "phono3py_disp.yaml.xz",
                create_forces_fc3=[
                    cwd / "vaspruns_NaCl_rd" / f"vasprun-000{i:02d}.xml.xz"
                    for i in range(1, 21)
                ],
                create_forces_fc2=[
                    cwd / "vaspruns_NaCl_rd" / f"vasprun-ph000{i:02d}.xml.xz"
                    for i in range(1, 3)
                ],
                load_phono3py_yaml=False,
                save_params=save_params,
            )
            with pytest.raises(SystemExit) as excinfo:
                main(**argparse_control)
            assert excinfo.value.code == 0

            if save_params:
                check_supercell_energies(20, 2)

            for created_filename in created_filenames:
                file_path = pathlib.Path(created_filename)
                assert file_path.exists()
                file_path.unlink()

            _check_no_files()

            # Allows less number of force files (three disps in phonopy_disp.yaml).
            argparse_control = _get_phono3py_load_args(
                phono3py_yaml_filepath=cwd
                / "vaspruns_NaCl_rd"
                / "phono3py_disp.yaml.xz",
                create_forces_fc3=[
                    cwd / "vaspruns_NaCl_rd" / f"vasprun-000{i:02d}.xml.xz"
                    for i in range(1, 20)
                ],
                create_forces_fc2=[
                    cwd / "vaspruns_NaCl_rd" / f"vasprun-ph000{i:02d}.xml.xz"
                    for i in range(1, 3)
                ],
                load_phono3py_yaml=False,
                save_params=save_params,
            )
            with pytest.raises(SystemExit) as excinfo:
                main(**argparse_control)
            assert excinfo.value.code == 0

            if save_params:
                check_supercell_energies(19, 2)

            for created_filename in created_filenames:
                file_path = pathlib.Path(created_filename)
                assert file_path.exists()
                file_path.unlink()

            _check_no_files()

            argparse_control = _get_phono3py_load_args(
                phono3py_yaml_filepath=cwd
                / "vaspruns_NaCl_rd"
                / "phono3py_disp.yaml.xz",
                create_forces_fc3=[
                    cwd / "vaspruns_NaCl_rd" / f"vasprun-000{i:02d}.xml.xz"
                    for i in range(1, 21)
                ],
                create_forces_fc2=[
                    cwd / "vaspruns_NaCl_rd" / f"vasprun-ph000{i:02d}.xml.xz"
                    for i in range(1, 3)
                ],
                load_phono3py_yaml=False,
                save_params=save_params,
            )
            with pytest.raises(SystemExit) as excinfo:
                main(**argparse_control)
            assert excinfo.value.code == 0

            if save_params:
                check_supercell_energies(20, 2)

            for created_filename in created_filenames:
                file_path = pathlib.Path(created_filename)
                assert file_path.exists()
                file_path.unlink()

            _check_no_files()

            # Allows less number of force files (three disps in phonopy_disp.yaml).
            argparse_control = _get_phono3py_load_args(
                phono3py_yaml_filepath=cwd
                / "vaspruns_NaCl_rd"
                / "phono3py_disp.yaml.xz",
                create_forces_fc3=[
                    cwd / "vaspruns_NaCl_rd" / f"vasprun-000{i:02d}.xml.xz"
                    for i in range(1, 20)
                ],
                create_forces_fc2=[
                    cwd / "vaspruns_NaCl_rd" / f"vasprun-ph000{i:02d}.xml.xz"
                    for i in range(1, 2)
                ],
                load_phono3py_yaml=False,
                save_params=save_params,
            )
            with pytest.raises(SystemExit) as excinfo:
                main(**argparse_control)
            assert excinfo.value.code == 0

            if save_params:
                check_supercell_energies(19, 1)

            for created_filename in created_filenames:
                file_path = pathlib.Path(created_filename)
                assert file_path.exists()
                file_path.unlink()

            _check_no_files()

        finally:
            os.chdir(original_cwd)


def test_create_forces_fc3_fc2_fd():
    """Test phono3py with finite differentce."""
    created_filenames = ("FORCES_FC3", "FORCES_FC2")

    with tempfile.TemporaryDirectory() as temp_dir:
        original_cwd = pathlib.Path.cwd()
        os.chdir(temp_dir)

        try:
            argparse_control = _get_phono3py_load_args(
                phono3py_yaml_filepath=cwd
                / "vaspruns_Si_PBEsol"
                / "phono3py_disp.yaml.xz",
                create_forces_fc3=[
                    cwd / "vaspruns_Si_PBEsol" / f"vasprun-00{i:03d}.xml.xz"
                    for i in range(1, 112)
                ],
                load_phono3py_yaml=False,
            )
            with pytest.raises(SystemExit) as excinfo:
                main(**argparse_control)
            assert excinfo.value.code == 0

            for created_filename in created_filenames[:1]:
                file_path = pathlib.Path(created_filename)
                assert file_path.exists()
                file_path.unlink()

            _check_no_files()

            with open("cf3_filenames.txt", "w") as f:
                for i in range(1, 112):
                    print(
                        str(cwd / "vaspruns_Si_PBEsol" / f"vasprun-00{i:03d}.xml.xz"),
                        file=f,
                    )
            argparse_control = _get_phono3py_load_args(
                phono3py_yaml_filepath=cwd
                / "vaspruns_Si_PBEsol"
                / "phono3py_disp.yaml.xz",
                create_forces_fc3_file="cf3_filenames.txt",
                load_phono3py_yaml=False,
            )
            with pytest.raises(SystemExit) as excinfo:
                main(**argparse_control)
            assert excinfo.value.code == 0

            for created_filename in (created_filenames[0], "cf3_filenames.txt"):
                file_path = pathlib.Path(created_filename)
                assert file_path.exists()
                file_path.unlink()

            _check_no_files()

            argparse_control = _get_phono3py_load_args(
                phono3py_yaml_filepath=cwd
                / "vaspruns_Si_PBEsol"
                / "phono3py_disp_dimfc2.yaml.xz",
                create_forces_fc3=[
                    cwd / "vaspruns_Si_PBEsol" / f"vasprun-00{i:03d}.xml.xz"
                    for i in range(1, 112)
                ],
                create_forces_fc2=[
                    cwd / "vaspruns_Si_PBEsol" / "vasprun-ph00001.xml.xz"
                ],
                load_phono3py_yaml=False,
            )
            with pytest.raises(SystemExit) as excinfo:
                main(**argparse_control)
            assert excinfo.value.code == 0

            for created_filename in created_filenames:
                file_path = pathlib.Path(created_filename)
                assert file_path.exists()
                file_path.unlink()

            _check_no_files()

        finally:
            os.chdir(original_cwd)


def test_VASP_create_displacements_fc3_fc2():
    """Test create displacements."""
    created_filenames = [
        "phono3py_disp.yaml",
        "SPOSCAR",
        "SPOSCAR_FC2",
        "phono3py.yaml",
    ]
    created_filenames += [f"POSCAR-{i:05d}" for i in range(1, 27)]
    created_filenames += [f"POSCAR_FC2-{i:05d}" for i in range(1, 3)]

    with tempfile.TemporaryDirectory() as temp_dir:
        original_cwd = pathlib.Path.cwd()
        os.chdir(temp_dir)

        try:
            argparse_control = _get_phono3py_load_args(
                phono3py_yaml_filepath=cwd / "POSCAR-unitcell-NaCl",
                load_phono3py_yaml=False,
                is_displacement=True,
                supercell_dimension="1 1 1",
                phonon_supercell_dimension="2 2 2",
            )
            with pytest.raises(SystemExit) as excinfo:
                main(**argparse_control)
            assert excinfo.value.code == 0

            for created_filename in created_filenames:
                file_path = pathlib.Path(created_filename)
                assert file_path.exists()
                file_path.unlink()

            _ls()

            _check_no_files()

        finally:
            os.chdir(original_cwd)


def test_phono3py_run_mode_rejects_init_flag(
    capsys: pytest.CaptureFixture[str],
):
    """Phono3py in mode='run' errors when an init-only flag like -d is given."""
    with tempfile.TemporaryDirectory() as temp_dir:
        original_cwd = pathlib.Path.cwd()
        os.chdir(temp_dir)
        try:
            argparse_control = _get_phono3py_load_args(
                cwd / ".." / "phono3py_params_Si-111-222.yaml",
                is_displacement=True,
            )
            argparse_control["mode"] = "run"
            with pytest.raises(SystemExit) as excinfo:
                main(**argparse_control)
            assert excinfo.value.code == 1
            captured = capsys.readouterr()
            assert "phono3py-init" in captured.out
        finally:
            os.chdir(original_cwd)


def test_phono3py_init_mode_requires_init_flag(
    capsys: pytest.CaptureFixture[str],
):
    """Phono3py-init (mode='init') errors when no init flag is given."""
    with tempfile.TemporaryDirectory() as temp_dir:
        original_cwd = pathlib.Path.cwd()
        os.chdir(temp_dir)
        try:
            argparse_control = _get_phono3py_load_args(
                cwd / ".." / "phono3py_params_Si-111-222.yaml",
            )
            argparse_control["mode"] = "init"
            with pytest.raises(SystemExit) as excinfo:
                main(**argparse_control)
            assert excinfo.value.code == 1
            captured = capsys.readouterr()
            assert "No setup operation" in captured.out
        finally:
            os.chdir(original_cwd)


# REMOVE-AT-V5
def test_phono3py_load_deprecation_warning(
    capsys: pytest.CaptureFixture[str],
):
    """Phono3py-load prints a deprecation message pointing to phono3py."""
    with tempfile.TemporaryDirectory() as temp_dir:
        original_cwd = pathlib.Path.cwd()
        os.chdir(temp_dir)
        try:
            argparse_control = _get_phono3py_load_args(
                cwd / ".." / "phono3py_params_Si-111-222.yaml",
            )
            argparse_control["mode"] = "run"
            argparse_control["deprecated_command"] = "phono3py-load"
            with pytest.raises(SystemExit) as excinfo:
                main(**argparse_control)
            assert excinfo.value.code == 0
            captured = capsys.readouterr()
            assert "phono3py-load' is deprecated" in captured.out

            for created_filename in ("phono3py.yaml", "fc2.hdf5", "fc3.hdf5"):
                file_path = pathlib.Path(created_filename)
                if file_path.exists():
                    file_path.unlink()
            _check_no_files()
        finally:
            os.chdir(original_cwd)


def _ls():
    current_dir = pathlib.Path(".")
    for file in current_dir.iterdir():
        print(file.name)


def _check_no_files():
    assert not list(pathlib.Path(".").iterdir())


def _get_phono3py_load_args(
    phono3py_yaml_filepath: str | os.PathLike | None = None,  # =cell_filename
    create_forces_fc2: list[str | os.PathLike] | None = None,
    create_forces_fc3: list[str | os.PathLike] | None = None,
    create_forces_fc3_file: str | os.PathLike | None = None,
    fc_calculator: str | None = None,
    fc_calculator_options: str | None = None,
    load_phono3py_yaml: bool = True,
    band_indices: Sequence | None = None,
    grid_points: Sequence | None = None,
    is_bterta: bool | None = None,
    is_displacement: bool | None = None,
    is_fc3_r0_average: bool | None = None,
    is_full_fc: bool | None = None,
    is_isotope: bool | None = None,
    use_isotope_two_sided_weights: bool | None = None,
    is_N_U: bool | None = None,
    is_lbte: bool | None = None,
    mesh_numbers: Sequence | None = None,
    mlp_params: str | None = None,
    nac_q_direction: Sequence | None = None,
    phonon_supercell_dimension: Sequence | None = None,
    random_displacements: int | str | None = None,
    rd_number_estimation_factor: float | None = None,
    read_gamma: bool | None = None,
    save_params: bool | None = None,
    supercell_dimension: Sequence | None = None,
    symmetrize_tetrahedra: bool | None = None,
    exclude_gamma_acoustic: bool | None = None,
    temperatures: Sequence | None = None,
    use_pypolymlp: bool | None = None,
    v5: bool | None = None,
    write_collision: bool | None = None,
    write_gamma: bool | None = None,
    write_gamma_detail: bool | None = None,
    write_phonon: bool | None = None,
):
    # Mock of ArgumentParser.args.
    if load_phono3py_yaml:
        if phono3py_yaml_filepath is None:
            filename = []
        else:
            filename = [phono3py_yaml_filepath]
        # assert phono3py_yaml_filepath is not None
        mockargs = Phono3pyMockArgs(
            filename=filename,
            band_indices=band_indices,
            grid_points=grid_points,
            create_forces_fc2=create_forces_fc2,
            create_forces_fc3=create_forces_fc3,
            create_forces_fc3_file=create_forces_fc3_file,
            fc_calculator=fc_calculator,
            fc_calculator_options=fc_calculator_options,
            is_bterta=is_bterta,
            is_displacement=is_displacement,
            is_fc3_r0_average=is_fc3_r0_average,
            is_full_fc=is_full_fc,
            is_isotope=is_isotope,
            use_isotope_two_sided_weights=use_isotope_two_sided_weights,
            is_N_U=is_N_U,
            is_lbte=is_lbte,
            log_level=1,
            mesh_numbers=mesh_numbers,
            mlp_params=mlp_params,
            nac_q_direction=nac_q_direction,
            phonon_supercell_dimension=phonon_supercell_dimension,
            random_displacements=random_displacements,
            read_gamma=read_gamma,
            rd_number_estimation_factor=rd_number_estimation_factor,
            save_params=save_params,
            supercell_dimension=supercell_dimension,
            symmetrize_tetrahedra=symmetrize_tetrahedra,
            exclude_gamma_acoustic=exclude_gamma_acoustic,
            temperatures=temperatures,
            use_pypolymlp=use_pypolymlp,
            v5=v5,
            write_collision=write_collision,
            write_gamma=write_gamma,
            write_gamma_detail=write_gamma_detail,
            write_phonon=write_phonon,
        )
    else:
        mockargs = Phono3pyMockArgs(
            filename=[],
            create_forces_fc2=create_forces_fc2,
            create_forces_fc3=create_forces_fc3,
            create_forces_fc3_file=create_forces_fc3_file,
            fc_calculator=fc_calculator,
            fc_calculator_options=fc_calculator_options,
            log_level=1,
            cell_filename=phono3py_yaml_filepath,
            is_bterta=is_bterta,
            is_displacement=is_displacement,
            is_fc3_r0_average=is_fc3_r0_average,
            is_full_fc=is_full_fc,
            is_isotope=is_isotope,
            use_isotope_two_sided_weights=use_isotope_two_sided_weights,
            is_N_U=is_N_U,
            is_lbte=is_lbte,
            mesh_numbers=mesh_numbers,
            mlp_params=mlp_params,
            nac_q_direction=nac_q_direction,
            phonon_supercell_dimension=phonon_supercell_dimension,
            random_displacements=random_displacements,
            rd_number_estimation_factor=rd_number_estimation_factor,
            read_gamma=read_gamma,
            save_params=save_params,
            supercell_dimension=supercell_dimension,
            symmetrize_tetrahedra=symmetrize_tetrahedra,
            exclude_gamma_acoustic=exclude_gamma_acoustic,
            temperatures=temperatures,
            use_pypolymlp=use_pypolymlp,
            v5=v5,
            write_gamma=write_gamma,
            write_gamma_detail=write_gamma_detail,
            write_phonon=write_phonon,
        )

    # See phono3py-load script.
    argparse_control = {
        "fc_symmetry": load_phono3py_yaml,
        "is_nac": load_phono3py_yaml,
        "load_phono3py_yaml": load_phono3py_yaml,
        "args": mockargs,
    }
    return argparse_control
