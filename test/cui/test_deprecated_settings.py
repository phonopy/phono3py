"""Tests of the warnings for deprecated options and conf tags."""

# REMOVE-AT-V5: delete this file. Keep the test of FULL_FORCE_CONSTANTS.

from __future__ import annotations

import pathlib

import h5py
import pytest

from phono3py.cui.phono3py_argparse import get_run_parser
from phono3py.cui.phono3py_script import _start_phono3py, main
from phono3py.cui.settings import Phono3pyConfParser
from phono3py.cui.show_log import show_deprecated_settings

PARAMS_YAML = pathlib.Path(__file__).parent / ".." / "phono3py_params_Si111.yaml"


def _parse(tmp_path: pathlib.Path, options: list[str], conf: str) -> Phono3pyConfParser:
    """Return the conf parser given both a conf file and command options."""
    conf_filename = tmp_path / "phono3py.conf"
    conf_filename.write_text(conf + "\n")
    parser, _ = get_run_parser()
    return Phono3pyConfParser(filename=conf_filename, args=parser.parse_args(options))


@pytest.mark.parametrize(
    "options,conf,expected",
    [
        ([], "", []),
        (["--mesh", "3", "3", "3", "--full-fc"], "", []),
        ([], "MESH = 3 3 3\nFULL_FORCE_CONSTANTS = .TRUE.", []),
        (["--gruneisen"], "", ["--gruneisen"]),
        (["--band", "0 0 0 1/2 0 0"], "", ["--gruneisen"]),
        (["--band-points", "5"], "", ["--gruneisen"]),
        (["--qpoints", "0 0 0"], "", ["--gruneisen"]),
        (["--ion-clamped"], "", ["--gruneisen"]),
        ([], "GRUNEISEN = .TRUE.", ["--gruneisen"]),
        (["--gv-delta-q", "1e-5"], "", ["--gv-delta-q"]),
        ([], "GV_DELTA_Q = 1e-5", ["--gv-delta-q"]),
        (["--uplo", "U"], "", ["--uplo"]),
        ([], "LAPACK_ZHEEV_UPLO = U", ["--uplo"]),
        (["--sym-fc3q"], "", ["--sym-fc3q"]),
        ([], "SYMMETRIZE_FC3_Q = .TRUE.", ["--sym-fc3q"]),
        ([], "SYMMETRIZE_FC3_Q = .FALSE.", ["--sym-fc3q"]),
        ([], "SYMMETRIZE_FC2 = .TRUE.", ["SYMMETRIZE_FC2"]),
        ([], "SYMMETRIZE_FC3_R = .FALSE.", ["SYMMETRIZE_FC2"]),
        ([], "SYMMETRIZE_FC2 = .TRUE.\nSYMMETRIZE_FC3_R = .TRUE.", ["SYMMETRIZE_FC2"]),
        ([], "FC_SYMMETRY = .FALSE.", []),
        (["--no-fc-symmetry"], "", []),
        ([], "COMPACT_FC = .FALSE.", ["COMPACT_FC"]),
        ([], "MP = 3 3 3", ["MP"]),
        (["--gruneisen"], "MP = 3 3 3", ["--gruneisen", "MP"]),
    ],
)
def test_deprecated_settings(
    tmp_path: pathlib.Path,
    capsys: pytest.CaptureFixture[str],
    options: list[str],
    conf: str,
    expected: list[str],
):
    """Each deprecated option or tag shows its warning, and the others none."""
    conf_parser = _parse(tmp_path, options, conf)
    show_deprecated_settings(conf_parser.settings, conf_parser.confs)
    lines = capsys.readouterr().out.splitlines()
    warned = [line.split()[1] for line in lines if line.startswith("WARNING:")]
    assert warned == expected


@pytest.mark.parametrize(
    "options,conf,is_compact_fc",
    [
        ([], "", True),
        (["--full-fc"], "", False),
        ([], "FULL_FORCE_CONSTANTS = .TRUE.", False),
        ([], "COMPACT_FC = .FALSE.", False),
        ([], "COMPACT_FC = .FALSE.\nFULL_FORCE_CONSTANTS = .FALSE.", True),
        ([], "FULL_FORCE_CONSTANTS = .FALSE.\nCOMPACT_FC = .FALSE.", True),
        (["--full-fc"], "FULL_FORCE_CONSTANTS = .FALSE.", False),
    ],
)
def test_full_force_constants(
    tmp_path: pathlib.Path, options: list[str], conf: str, is_compact_fc: bool
):
    """The tags work with command options, and FULL_FORCE_CONSTANTS precedes."""
    settings = _parse(tmp_path, options, conf).settings
    assert settings.is_compact_fc is is_compact_fc


def test_deprecated_tags_by_command(
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
):
    """The phono3py command shows the warnings, and COMPACT_FC takes effect."""
    conf_filename = tmp_path / "phono3py.conf"
    conf_filename.write_text("COMPACT_FC = .FALSE.\nMP = 3 3 3\n")
    argv = ["phono3py", str(PARAMS_YAML.resolve()), "--config", str(conf_filename)]
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr("sys.argv", argv)
    with pytest.raises(SystemExit) as excinfo:
        main(load_phono3py_yaml=True)
    assert excinfo.value.code == 0
    out = capsys.readouterr().out
    assert "WARNING: COMPACT_FC is deprecated" in out
    assert "WARNING: MP is deprecated" in out
    with h5py.File(tmp_path / "fc3.hdf5") as f:
        assert f["fc3"].shape[:3] == (8, 8, 8)  # type: ignore[union-attr]


@pytest.mark.parametrize("load_phono3py_yaml", [False, True])
@pytest.mark.parametrize(
    "options,expected",
    [
        ([], None),
        (["-d"], None),
        (["--displacement"], None),
        (["--disp"], "WARNING: --disp is deprecated"),
        (["--random_seed", "1"], "accepted in phono3py v5.0"),
    ],
)
def test_deprecated_option_names(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    load_phono3py_yaml: bool,
    options: list[str],
    expected: str | None,
):
    """--disp and names with underscores work and show their warnings."""
    monkeypatch.setattr("sys.argv", ["phono3py", *options])
    args, _ = _start_phono3py(load_phono3py_yaml=load_phono3py_yaml)
    out = " ".join(capsys.readouterr().out.split())
    if expected is None:
        assert "WARNING" not in out
    else:
        assert expected in out
    is_displacement = bool({"-d", "--displacement", "--disp"} & set(options))
    assert bool(args.is_displacement) is is_displacement
