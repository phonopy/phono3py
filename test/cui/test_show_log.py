"""Tests of the calculation settings shown by the phono3py command."""

from __future__ import annotations

import pathlib
from types import SimpleNamespace
from typing import cast

import pytest

from phono3py import Phono3py
from phono3py.cui.phono3py_argparse import get_run_parser
from phono3py.cui.phono3py_script import _get_default_values
from phono3py.cui.settings import Phono3pyConfParser
from phono3py.cui.show_log import show_phono3py_settings


@pytest.mark.parametrize(
    "options,conf,cutoff_frequency,is_warned",
    [
        ([], "", "0.01", False),
        (["--exclude-gamma-acoustic"], "", "0.0", False),
        ([], "EXCLUDE_GAMMA_ACOUSTIC = .TRUE.", "0.0", False),
        (["--v5"], "", "0.0", False),  # REMOVE-AT-V6
        (["--v5", "--no-exclude-gamma-acoustic"], "", "0.01", False),  # REMOVE-AT-V6
        (["--v5", "--cutoff-frequency", "1e-4"], "", "0.0001", False),  # REMOVE-AT-V6
        (["--cutoff-frequency", "1e-4"], "", "0.0001", False),
        (["--cutoff-frequency", "0"], "", "0.0", True),
        ([], "CUTOFF_FREQUENCY = 0", "0.0", True),
        (["--cutoff-frequency", "0", "--exclude-gamma-acoustic"], "", "0.0", False),
        (["--cutoff-frequency", "0"], "EXCLUDE_GAMMA_ACOUSTIC = .TRUE.", "0.0", False),
        (["--cutoff-frequency", "0", "--v5"], "", "0.0", False),  # REMOVE-AT-V6
        (  # REMOVE-AT-V6
            ["--cutoff-frequency", "0", "--v5", "--no-exclude-gamma-acoustic"],
            "",
            "0.0",
            True,
        ),
    ],
)
def test_cutoff_frequency(
    tmp_path: pathlib.Path,
    capsys: pytest.CaptureFixture[str],
    options: list[str],
    conf: str,
    cutoff_frequency: str,
    is_warned: bool,
):
    """The cutoff is always shown, and zero warns unless Gamma is excluded.

    The default cutoff is zero when the acoustic modes at Gamma are excluded.

    """
    conf_filename = tmp_path / "phono3py.conf"
    conf_filename.write_text(conf + "\n")
    parser, _ = get_run_parser()
    settings = Phono3pyConfParser(
        filename=conf_filename, args=parser.parse_args(options)
    ).settings
    phono3py = cast(Phono3py, SimpleNamespace(nac_params=None))
    show_phono3py_settings(phono3py, settings, _get_default_values(settings), 1)
    out = capsys.readouterr().out
    assert f"Cutoff frequency: {cutoff_frequency}\n" in out
    assert ("WARNING: With a cutoff frequency of 0" in out) is is_warned
