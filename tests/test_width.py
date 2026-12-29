"""Deterministic identities from docs/width.md, not extra optimizer evaluations."""

from fractions import Fraction as F

import pytest
import torch


@pytest.mark.parametrize("c", [F(1, 10), F(16, 75), F(1)])
def test_midpoint_recovers_candidate_difference_on_both_terrains_and_tie(c):
    # Both candidate points have y=1, so only the horizontal derivative matters.
    def f(x):
        return 3 - 3 * x + F(4, 3) * x**2 + c * (2 * x - 3) ** 2 / 2

    p, r = F(5, 4), F(13, 11)
    m = (p + r) / 2
    derivative = -3 + F(8, 3) * m + 2 * c * (2 * m - 3)
    assert m == F(107, 88)
    assert derivative == (16 - 75 * c) / 66
    assert (r - p) * derivative == f(r) - f(p) == (75 * c - 16) / 968


@pytest.mark.parametrize("u,delta", [([2, 0], [1, 3]), ([1, 3], [2, 0]), ([2, 1], [1, -2])])
def test_history_determines_cross_terms_but_not_transverse_curvature(u, delta):
    # Current point is the origin. One past observation along s supplies Hs.
    s = torch.tensor([2, 0], dtype=torch.float64)
    u, delta = s.new_tensor(u), s.new_tensor(delta)
    p, r = u - delta / 2, u + delta / 2
    g = s.new_tensor([2, -1])
    y = s.new_tensor([6, 2])

    def coeff(v):
        return (s @ v) / (s @ s)

    du = u - coeff(u) * s
    dd = delta - coeff(delta) * s
    prediction = g @ delta + (delta @ y) * coeff(u) + (du @ y) * coeff(delta)
    differences = []
    for curvature in (2, 6):
        h = s.new_tensor([[3, 1], [1, curvature]])
        torch.testing.assert_close(h @ s, y)
        actual = g @ (r - p) + (r @ h @ r - p @ h @ p) / 2
        differences.append(actual.item())
        torch.testing.assert_close(actual - prediction, dd @ h @ du)
        # For these symmetric matrices all absolute row sums are at most 7.
        assert (actual - prediction).abs() <= 7 * dd.norm() * du.norm()
        if u[1] == 0 or delta[1] == 0:
            torch.testing.assert_close(actual, prediction)
    assert (differences[0] == differences[1]) == (u[1].item() == 0 or delta[1].item() == 0)


def test_cubic_midpoint_error_can_reverse_the_sign_and_attain_the_bound():
    def f(t):
        return t**3 - t / 2

    p, r = -1, 1
    midpoint = (p + r) / 2
    prediction = (3 * midpoint**2 - 0.5) * (r - p)
    actual = f(r) - f(p)
    assert prediction == -1 and actual == 1
    assert abs(actual - prediction) == 6 * abs(r - p) ** 3 / 24 == 2
