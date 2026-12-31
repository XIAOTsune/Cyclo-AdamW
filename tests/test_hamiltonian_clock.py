"""Finite checks for docs/hamiltonian_clock.md, not the 2.2 optimizer."""

from fractions import Fraction as F
from math import sqrt

import pytest
import torch


def test_same_uphill_step_opposite_energy_signs():
    x, old, beta, eta = -0.04, 1.5, 0.999, 0.002
    u0, ref = 0.0005, 0.5
    alpha = eta / (1 - beta)

    def phi(u):
        return sqrt((u + u0) / ref)

    def potential(u):
        return 2 * sqrt(ref) * (sqrt(u + u0) - sqrt(u0))

    u = x**2 / 2
    m = beta * old + (1 - beta) * x
    v = (x - eta * phi(u) * m) ** 2 / 2
    mass = v - u + alpha * (phi(v) * m**2 - phi(u) * old**2) / 2
    clock = potential(v) - potential(u) + alpha * (m**2 - old**2) / 2
    assert v > u
    assert mass == pytest.approx(4.0036987113e-5, abs=1e-14)
    assert clock == pytest.approx(-4.4976637355e-3, abs=1e-14)


def test_clock_bound_and_units():
    # f = c ||x||^2/2; both D and the kinetic scale must change units with f.
    x = torch.tensor([1.0, -0.5], dtype=torch.float64)
    eta, beta, k0 = 0.08, 0.9, 0.7
    alpha = eta / (1 - beta)

    def step(c):
        d, old = c * x.new_tensor([1, 3]), c * x.new_tensor([-2, 1])
        d_next = d + c * x.new_tensor([1, 0])
        u0, ref = c / 8, 3 * c / 4
        k2 = k0**2 * ref / eta

        def kinetic(m, metric):
            return k2 * (sqrt(1 + float(m @ (m / metric)) / k2) - 1)

        def potential(u):
            return 2 * sqrt(ref) * (sqrt(u + u0) - sqrt(u0))

        u = c * float(x @ x) / 2
        phi = sqrt((u + u0) / ref)
        m = beta * old + (1 - beta) * c * x
        r = float(m @ (m / d))
        q = 1 / sqrt(1 + r / k2)
        dx = -eta * phi * q * m / d
        torch.testing.assert_close(
            dx, -eta * sqrt((u + u0) / (ref + eta * r / k0**2)) * m / d
        )
        assert float(dx @ (d * dx)) < eta * k0**2 * (u + u0)
        v = c * float((x + dx) @ (x + dx)) / 2
        change = (
            potential(v) - potential(u) + alpha * (kinetic(m, d_next) - kinetic(old, d))
        )
        drift = alpha * (kinetic(m, d_next) - kinetic(m, d))
        bound = -eta * (kinetic(old, d) + (1 / (1 + q) - eta * phi / 2) * q**2 * r)
        assert change <= bound + drift < 0
        return dx, q, change / c

    for c in (0.125, 17):
        torch.testing.assert_close(step(c), step(1), rtol=1e-12, atol=1e-14)


@pytest.mark.parametrize(
    "model,first,stay,certificate",
    [
        ("plain", 28, 66, 78),
        ("q", 29, 66, 78),
        ("phi", 58, 58, 69),
        ("clock", 59, 59, 70),
        ("mass", 49, 79, 82),
    ],
)
def test_first_entry_and_settling(monkeypatch, model, first, stay, certificate):
    # Interval endpoints must decide every comparison. No floating point input data.
    iv = pytest.importorskip("mpmath").iv
    monkeypatch.setattr(iv, "dps", 80)
    one = iv.mpf(1)
    beta, eta, u0, ref, target = (
        9 * one / 10,
        2 * one / 25,
        one / 8,
        5 * one / 8,
        one / 10000,
    )
    k2, alpha = ref / eta, eta / (1 - beta)
    feedback = model in ("phi", "clock", "mass")
    capped = model in ("q", "clock", "mass")

    def phi(u):
        return iv.sqrt((u + u0) / ref) if feedback else one

    def potential(u):
        if feedback and model != "mass":
            return 2 * iv.sqrt(ref) * (iv.sqrt(u + u0) - iv.sqrt(u0))
        return u

    x, m = one, iv.mpf(0)
    previous = potential(one / 2)
    inside, certified = [], []
    last_outside = 0
    for n in range(1, 101):
        speed = phi(x**2 / 2)
        p = beta * m + (1 - beta) * x
        m = p
        if model == "mass":
            # Solve in z = 1/q - 1, m = p + a*z. Positive quadratic root.
            a = eta * k2 * x / (2 * ref * speed)
            b = k2 - a * p
            assert k2 - a**2 > 0
            z = p**2 / (b + iv.sqrt(b**2 + (k2 - a**2) * p**2))
            m = p + a * z
        inv_q = iv.sqrt(1 + m**2 / k2) if capped else one
        if model == "mass":
            assert 0 in (inv_q - 1 - z)
            # Same incoming state; compare the two first-order decreases.
            assert x * m / inv_q > x * p / iv.sqrt(1 + p**2 / k2)
        d = eta * speed * m
        if model == "clock":
            # Toggle only the current cap, always continuing the capped path.
            q = one / inv_q
            gap = ((x - q * d) ** 2 - (x - d) ** 2) / 2
            assert 0 in (gap - (1 - q) * (x * d - (1 + q) * d**2 / 2))
            if 68 <= n <= 85:
                assert q > 9999 * one / 10000
                assert -one / 10**10 < gap < 0
            else:
                assert gap > 0
            if n == 10:
                assert gap > one / 2000
        x = x - d / inv_q
        u = x**2 / 2
        kinetic = k2 * (inv_q - 1) if capped else m**2 / 2
        energy = potential(u) + alpha * (phi(u) if model == "mass" else 1) * kinetic
        assert energy < previous
        previous = energy
        assert u < target or u > target
        assert energy < potential(target) or energy > potential(target)
        if u < target:
            inside.append(n)
        else:
            last_outside = n
        if energy < potential(target):
            certified.append(n)

    # The decreasing energy rules out all later exits, beyond the computed prefix.
    assert (inside[0], last_outside + 1, certified[0]) == (first, stay, certificate)


def test_step_and_memory_reparameterization():
    # Identity for arbitrary positive multipliers; not a second implicit solver.
    beta = F(9, 10)
    m, n, w = F(0), F(0), F(1)
    for g, s, gain in [(2, 3, F(1, 2)), (-1, F(11, 10), F(2, 3)), (3, 1, F(1, 8))]:
        m = beta * m + (1 - beta) * s * g
        new_w = beta * w + (1 - beta) * s
        memory = beta * w / new_w
        n = memory * n + (1 - memory) * g
        assert 0 <= memory < 1
        assert (memory < beta) == (s > w)
        assert gain * m == (gain * new_w) * n
        w = new_w


def test_unit_metric_without_feedback_matches_first_order_relativistic_momentum():
    beta, eta, kappa = F(9, 10), F(1, 8), F(7, 3)
    delta = 1 - beta
    mass, c = 1 / (eta * delta), eta * kappa
    p, m = F(0), F(0)
    for g in (1, -3, 2, 0):
        p, m = beta * p - g, beta * m + delta * g
        # Compare the signed numerator and the radicand separately, exactly.
        assert p / mass == -eta * m
        assert 1 + (p / (mass * c)) ** 2 == 1 + (m / kappa) ** 2
