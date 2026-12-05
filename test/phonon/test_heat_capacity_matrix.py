"""Tests of the ratio of Bose-Einstein distributions in heat_capacity_matrix."""

from __future__ import annotations

from decimal import Decimal, getcontext

import numpy as np
import pytest

from phono3py.phonon.heat_capacity_matrix import _bose_einstein_difference_ratio


def _reference_ratio(x_j: float, x_jp: float) -> float:
    """Return (n_j - n_j') / (x_j - x_j') computed with 50 decimal digits."""
    getcontext().prec = 50
    a = Decimal(x_j)
    b = Decimal(x_jp)
    n_a = 1 / (a.exp() - 1)
    n_b = 1 / (b.exp() - 1)
    return float((n_a - n_b) / (a - b))


@pytest.mark.parametrize("x0", [0.01, 0.5, 2.0, 10.0])
@pytest.mark.parametrize(
    "dx", [5e-7, 9.99e-7, 1.001e-6, 2e-6, 1e-5, 1e-3, 0.1, 1.0, -1.001e-6, -1.0]
)
def test_ratio_close_values(x0: float, dx: float):
    """Ratio is accurate for close values of x.

    The quotient (n_j - n_j') / (x_j - x_j') loses digits when x_j and x_j'
    are close.  Near a difference of 1e-6 its relative error is about 1e-10,
    which this tolerance rejects.

    """
    x = np.array([[x0 + dx, x0]])
    ratio = _bose_einstein_difference_ratio(x)[0, 0, 1]
    reference = _reference_ratio(x[0, 0], x[0, 1])
    assert ratio == pytest.approx(reference, rel=1e-14, abs=0)


@pytest.mark.parametrize("x_pair", [(800.0, 10.0), (720.0, 5.0), (10.0, 800.0)])
def test_ratio_large_difference(x_pair: tuple[float, float]):
    """Ratio is finite and accurate for a large difference of x.

    With the larger x first, e^(x_j - x_j') overflows for these pairs.

    """
    x = np.array([x_pair])
    with np.errstate(over="ignore"):
        ratio = _bose_einstein_difference_ratio(x)[0, 0, 1]
    reference = _reference_ratio(*x_pair)
    assert ratio == pytest.approx(reference, rel=1e-14, abs=0)


def test_ratio_symmetric():
    """Ratio is exactly symmetric in j and j'."""
    x = np.array([[0.3, 0.3 + 4e-7, 0.3 + 3e-6, 1.7, 25.0], [2.0, 2.0, 5.0, 9.0, 1.0]])
    ratio = _bose_einstein_difference_ratio(x)
    np.testing.assert_array_equal(ratio, ratio.transpose(0, 2, 1))


def test_ratio_equal_values():
    """Ratio at x_j = x_j' is the limit -n (n + 1)."""
    x = np.array([[0.05, 0.05, 3.0, 3.0]])
    ratio = _bose_einstein_difference_ratio(x)
    n = 1 / np.expm1(x[0])
    np.testing.assert_allclose(
        [ratio[0, 0, 1], ratio[0, 2, 3], ratio[0, 0, 0]],
        [-n[0] * (n[0] + 1), -n[2] * (n[2] + 1), -n[0] * (n[0] + 1)],
        rtol=1e-15,
    )
