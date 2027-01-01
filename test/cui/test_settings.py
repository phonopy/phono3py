"""Tests for the settings read from command-line options and conf files."""

from __future__ import annotations

import pathlib
from collections.abc import Callable

import pytest

from phono3py.cui.phono3py_argparse import get_init_parser, get_run_parser
from phono3py.cui.settings import Phono3pyConfParser

# Option name, which is also the conf tag, and the attribute of the settings.
BOOLEAN_OPTIONS = {
    "symmetrize_tetrahedra": "symmetrize_tetrahedra",
    "exclude_gamma_acoustic": "exclude_gamma_acoustic",
    "symmetry_adapted": "is_symmetry_adapted",
    "average_degenerate_weights": "average_degenerate_weights",
    "isotope_two_sided_weights": "use_isotope_two_sided_weights",
}
V5_OPTIONS = [  # REMOVE-AT-V6
    "exclude_gamma_acoustic",
    "symmetry_adapted",
    "average_degenerate_weights",
    "isotope_two_sided_weights",
]


@pytest.mark.parametrize("name", BOOLEAN_OPTIONS)
@pytest.mark.parametrize(
    "prefix,expected", [(None, False), ("--", True), ("--no-", False)]
)
def test_boolean_option(name: str, prefix: str | None, expected: bool):
    """--name and --no-name set the setting, which is off without them."""
    options = [] if prefix is None else [prefix + name.replace("_", "-")]
    parser, _ = get_run_parser()
    args = parser.parse_args(options)
    settings = Phono3pyConfParser(args=args).settings
    assert getattr(settings, BOOLEAN_OPTIONS[name]) is expected


@pytest.mark.parametrize("name", BOOLEAN_OPTIONS)
@pytest.mark.parametrize("override,expected", [(False, True), (True, False)])
def test_boolean_tag(tmp_path: pathlib.Path, name: str, override: bool, expected: bool):
    """The tag in a conf file is read, and --no-name overrides it."""
    conf = tmp_path / "phono3py.conf"
    conf.write_text(f"{name.upper()} = .TRUE.\n")
    options = ["--no-" + name.replace("_", "-")] if override else []
    parser, _ = get_run_parser()
    args = parser.parse_args(options)
    settings = Phono3pyConfParser(filename=conf, args=args).settings
    assert getattr(settings, BOOLEAN_OPTIONS[name]) is expected


# CHANGE-AT-V5: V5 and --v5 have no effect and print a warning.
# REMOVE-AT-V6
@pytest.mark.parametrize("v5", [False, True])
def test_v5_option(v5: bool):
    """--v5 turns on the options that will be on by default in v5.0."""
    parser, _ = get_run_parser()
    args = parser.parse_args(["--v5"] if v5 else [])
    settings = Phono3pyConfParser(args=args).settings
    for name in V5_OPTIONS:
        assert getattr(settings, BOOLEAN_OPTIONS[name]) is v5


# CHANGE-AT-V5: V5 and --v5 have no effect and print a warning.
# REMOVE-AT-V6
@pytest.mark.parametrize("name", V5_OPTIONS)
def test_v5_option_overridden(name: str):
    """--no-name given with --v5 turns off only that option."""
    parser, _ = get_run_parser()
    args = parser.parse_args(["--v5", "--no-" + name.replace("_", "-")])
    settings = Phono3pyConfParser(args=args).settings
    for other in V5_OPTIONS:
        assert getattr(settings, BOOLEAN_OPTIONS[other]) is (other != name)


# CHANGE-AT-V5: V5 and --v5 have no effect and print a warning.
# REMOVE-AT-V6
@pytest.mark.parametrize("name", V5_OPTIONS)
def test_v5_tag(tmp_path: pathlib.Path, name: str):
    """V5 = .TRUE. in a conf file, where a tag given as .FALSE. takes precedence."""
    conf = tmp_path / "phono3py.conf"
    conf.write_text(f"V5 = .TRUE.\n{name.upper()} = .FALSE.\n")
    parser, _ = get_run_parser()
    args = parser.parse_args([])
    settings = Phono3pyConfParser(filename=conf, args=args).settings
    for other in V5_OPTIONS:
        assert getattr(settings, BOOLEAN_OPTIONS[other]) is (other != name)


@pytest.mark.parametrize(
    "options,expected",
    [([], "n0"), (["--degenerate-intraband", "direction-mean"], "direction-mean")],
)
def test_degenerate_intraband_option(options: list[str], expected: str):
    """--degenerate-intraband sets the choice, which is n0 without it."""
    parser, _ = get_run_parser()
    args = parser.parse_args(options)
    settings = Phono3pyConfParser(args=args).settings
    assert settings.degenerate_intraband == expected


def test_degenerate_intraband_tag(tmp_path: pathlib.Path):
    """DEGENERATE_INTRABAND in a conf file is read, and the option overrides it."""
    conf = tmp_path / "phono3py.conf"
    conf.write_text("DEGENERATE_INTRABAND = intra-set\n")
    parser, _ = get_run_parser()
    settings = Phono3pyConfParser(filename=conf, args=parser.parse_args([])).settings
    assert settings.degenerate_intraband == "intra-set"
    args = parser.parse_args(["--degenerate-intraband", "direction-mean"])
    settings = Phono3pyConfParser(filename=conf, args=args).settings
    assert settings.degenerate_intraband == "direction-mean"


@pytest.mark.parametrize(
    "get_parser,abbreviation,option",
    [
        (get_init_parser, "--amp", "--amplitude"),
        # REMOVE-AT-V5: delete the line of --sym-fc3q.
        (get_run_parser, "--sym-fc", "--sym-fc3q"),
        (get_run_parser, "--io", "--ion-clamped"),
    ],
)
def test_abbreviated_option_rejected(
    capsys: pytest.CaptureFixture[str],
    get_parser: Callable,
    abbreviation: str,
    option: str,
):
    """An abbreviation is an error, not taken for the option it begins.

    --sym-fc and --io were options of earlier versions, unrelated to the options
    that begin with them now.

    """
    parser, _ = get_parser()
    assert option in parser.format_help()
    values = ["0.03"] if option == "--amplitude" else []
    parser.parse_args([option, *values])
    with pytest.raises(SystemExit) as excinfo:
        parser.parse_args([abbreviation, *values])
    assert excinfo.value.code == 2
    assert "unrecognized arguments" in capsys.readouterr().err
