"""Tests of the deprecation of the C extension and its options."""

# REMOVE-AT-V5: delete this file.

from __future__ import annotations

import pathlib
import warnings
from collections.abc import Callable

import pytest

import phono3py
from phono3py import Phono3py, Phono3pyIsotope, Phono3pyJointDos
from phono3py._lang import C_DEPRECATION_MESSAGE
from phono3py.cui.phono3py_argparse import get_run_parser
from phono3py.cui.phono3py_script import _start_phono3py
from phono3py.cui.settings import Phono3pyConfParser
from phono3py.cui.show_log import show_general_settings

PARAMS_YAML = pathlib.Path(__file__).parent / ".." / "phono3py_params_Si111.yaml"


def _call_phono3py(ph3: Phono3py, **kwargs):
    return Phono3py(ph3.unitcell, ph3.supercell_matrix, **kwargs)


def _call_load(ph3: Phono3py, **kwargs):
    return phono3py.load(PARAMS_YAML, produce_fc=False, **kwargs)


def _call_jointdos(ph3: Phono3py, **kwargs):
    return Phono3pyJointDos(
        ph3.phonon_supercell, ph3.phonon_primitive, ph3.fc2, mesh=[3, 3, 3], **kwargs
    )


def _call_isotope(ph3: Phono3py, **kwargs):
    return Phono3pyIsotope([3, 3, 3], ph3.phonon_primitive, **kwargs)


@pytest.mark.parametrize("have_c_ext", [False, True])
@pytest.mark.parametrize(
    "call", [_call_phono3py, _call_load, _call_jointdos, _call_isotope]
)
def test_lang_c_warns_once(
    si_pbesol_111: Phono3py,
    monkeypatch: pytest.MonkeyPatch,
    call: Callable,
    have_c_ext: bool,
):
    """lang="C" emits one warning at the caller, and lang="Rust" emits none.

    phono3py.load calls Phono3py, which receives lang="C" only when the C
    extension is found. Both cases are therefore simulated.

    """
    monkeypatch.setattr("phono3py._lang.have_c_ext", lambda: have_c_ext)
    for options, num_warnings in (({"lang": "C"}, 1), ({"lang": "Rust"}, 0), ({}, 0)):
        with warnings.catch_warnings(record=True) as record:
            warnings.simplefilter("always")
            call(si_pbesol_111, **options)
        found = [w for w in record if str(w.message) == C_DEPRECATION_MESSAGE]
        assert len(found) == num_warnings
        for w in found:
            assert w.category is DeprecationWarning
            assert w.filename == __file__


@pytest.mark.parametrize(
    "options,conf_text,expected",
    [
        ([], "", False),
        (["--legacy-backend"], "", True),
        ([], "USE_LEGACY_BACKEND = .TRUE.\n", True),
    ],
)
def test_legacy_backend_notice(
    si_pbesol_111: Phono3py,
    tmp_path: pathlib.Path,
    capsys: pytest.CaptureFixture[str],
    options: list[str],
    conf_text: str,
    expected: bool,
):
    """--legacy-backend and USE_LEGACY_BACKEND show the deprecation notice."""
    conf = tmp_path / "phono3py.conf"
    conf.write_text(conf_text)
    parser, _ = get_run_parser()
    settings = Phono3pyConfParser(
        filename=conf, args=parser.parse_args(options)
    ).settings
    show_general_settings(settings, "run", si_pbesol_111, "phono3py.yaml", None)
    out = capsys.readouterr().out
    assert ("WARNING: The legacy C-extension backend" in out) is expected


@pytest.mark.parametrize(
    "options,expected", [([], False), (["--rust"], True), (["--rust", "-q"], False)]
)
def test_rust_option_notice(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    options: list[str],
    expected: bool,
):
    """--rust shows the deprecation notice, unless -q is given."""
    monkeypatch.setattr("sys.argv", ["phono3py", *options])
    _start_phono3py(load_phono3py_yaml=True)
    out = capsys.readouterr().out
    assert ("WARNING: --rust is deprecated" in out) is expected
