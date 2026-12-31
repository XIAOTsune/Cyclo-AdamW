"""Finite checks of the variational principle, not of the 2.2 optimizer."""

from fractions import Fraction as F
from math import cos, pi, sin, sqrt

import pytest
import torch


def response(x, radius, sigma):
    return radius * x / torch.sqrt(sigma**2 + x @ x)


@pytest.mark.parametrize("n", [2, 5])
@pytest.mark.parametrize("r", [0.0, 0.01, 3.0, 80.0])
def test_full_jacobian_and_tangent_budget(n, r):
    radius, sigma = 2, 4
    u = torch.arange(1, n + 1, dtype=torch.float64)
    u = u / u.norm()
    x = r * u
    y = response(x, radius, sigma)
    jac = torch.autograd.functional.jacobian(lambda z: response(z, radius, sigma), x)
    gain = radius / sqrt(sigma**2 + r**2)
    torch.testing.assert_close(jac @ u, gain * sigma**2 / (sigma**2 + r**2) * u)
    singular = torch.linalg.svdvals(jac)
    torch.testing.assert_close(singular[:-1], x.new_full((n - 1,), gain))
    # A centered pair in a transverse direction realizes the worst tangent risk.
    v = torch.zeros_like(u)
    v[0], v[1] = -u[1], u[0]
    xi = sigma * v / v.norm()
    risk = sum(float((y + sign * (jac @ xi)).square().sum()) for sign in (-1, 1)) / 2
    assert risk == pytest.approx(radius**2, abs=2e-13, rel=0)
    if r > 0:
        assert float(y @ y + sigma**2 / n * jac.square().sum()) < radius**2


def test_circle_bound_does_not_require_a_radial_competitor():
    # An anisotropic contraction with a skew part and a constant offset.
    a = torch.tensor([[0.45, -0.3], [0.2, 0.6]], dtype=torch.float64)
    bias = a.new_tensor([0.1, -0.1])
    radius, sigma, r = 2, 4, 3
    assert float(torch.linalg.matrix_norm(a, 2) + bias.norm() / radius) < 1

    def competitor(z):
        return a @ response(z, radius, sigma) + bias

    angles = torch.arange(64, dtype=a.dtype) * (2 * pi / 64)
    u = torch.stack((angles.cos(), angles.sin()), dim=1)
    v = torch.stack((-angles.sin(), angles.cos()), dim=1)
    y = torch.stack([competitor(r * t) for t in u])
    jac = torch.stack(
        [torch.autograd.functional.jacobian(competitor, r * t) for t in u]
    )
    work = (u * y).sum(dim=1)
    by_parts = r * torch.einsum("bi,bij,bj->b", v, jac, v)
    torch.testing.assert_close(work.mean(), by_parts.mean(), rtol=0, atol=1e-14)
    assert float(work.min()) < float(work.mean()) < radius * r / sqrt(sigma**2 + r**2)


def test_non_diagonal_metric_and_change_of_loss_units():
    d = torch.tensor([[3.0, 1.0], [1.0, 2.0]], dtype=torch.float64)
    m = d.new_tensor([-2, 3])
    eta, k0, rho = 0.25, 0.8, 0.2
    lipschitz = 2 * rho / (eta * k0**2)

    def step(c, offset):
        f, low, u0, ref = 5 * c + offset, 2 * c + offset, c / 8, 4 * c
        energy = f - low + u0
        radius = sqrt(2 * rho * energy / lipschitz)
        sigma = k0 * sqrt(ref / eta)
        # D = C C^T; coordinates may be whitened up to an orthogonal transform.
        chol = torch.linalg.cholesky(c * d)
        x = torch.linalg.solve(chol, c * m)
        dx = -torch.linalg.solve(chol.T, response(x, radius, sigma))
        wm = torch.linalg.solve(c * d, c * m)
        clock = -eta * sqrt(energy / (ref + eta * float((c * m) @ wm) / k0**2)) * wm
        torch.testing.assert_close(dx, clock, atol=1e-14, rtol=0)
        return dx

    torch.testing.assert_close(step(1, 0), step(8, -70), atol=1e-14, rtol=0)


@pytest.mark.parametrize(
    "error,best,nominal_drop,best_drop",
    [
        (0, F(6, 5), F(72, 25), F(72, 25)),
        (2, 1, F(12, 25), F(1, 2)),
        (3, 0, F(-18, 25), 0),
    ],
)
def test_sharp_quadratic_with_momentum_error(error, best, nominal_drop, best_drop):
    # At theta=0, U=8, L_D=1, rho=1/4, R=2, sigma=4, x=3*u.
    u = (F(3, 5), F(4, 5))
    k = max(3 - error, 0)
    b = F(6, 5)
    assert b**2 + 4**2 * (b / 3) ** 2 == 4
    assert min(b, k) == best

    def loss(z):
        return 8 + k * sum(t * v for t, v in zip(u, z)) + sum(v**2 for v in z) / 2

    assert loss([-k * t for t in u]) >= 0
    assert 8 - loss([-b * t for t in u]) == nominal_drop
    assert 8 - loss([-best * t for t in u]) == best_drop


def test_real_decrease_gap_and_two_distinct_thresholds():
    # Manuscript (11), Fig. 1. The fixed-radius optimum need not define a
    # feasible response across radii. Vary only e, keeping r = 3 fixed.
    b = F(6, 5)
    for i in range(301):
        e = F(i, 100)
        k = 3 - e
        best = min(b, k)
        nominal_drop = k * b - b**2 / 2
        best_drop = k * best - best**2 / 2
        assert best_drop - nominal_drop == max(0, b - k) ** 2 / 2
        assert (best_drop > nominal_drop) == (e > F(9, 5))
        assert (nominal_drop < 0) == (e > F(12, 5))


def test_one_dimension_has_no_transverse_cost():
    radius, sigma = 2, 4
    for r in (0, 3, 2 * pi, 9):
        a = min(r / sigma, pi / 2)
        y, derivative = radius * sin(a), radius / sigma * cos(a)
        assert y**2 + sigma**2 * derivative**2 == pytest.approx(radius**2)
        if r:
            assert y > radius * r / sqrt(sigma**2 + r**2)


def test_same_step_but_radius_dependent_clipping_breaks_budget():
    radius, sigma, error = 2, 4, 2
    x = torch.tensor([3, 0], dtype=torch.float64)

    def rescaled(z):
        return (5 / 6) * response(z, radius, sigma)

    def clipped(z):
        norm = z.norm()
        h = torch.minimum(radius / torch.sqrt(sigma**2 + norm**2), 1 - error / norm)
        return h * z

    def risk(rule):
        jac = torch.autograd.functional.jacobian(rule, x)
        return float(
            rule(x) @ rule(x) + sigma**2 * torch.linalg.matrix_norm(jac, 2) ** 2
        )

    torch.testing.assert_close(rescaled(x), clipped(x))
    assert risk(rescaled) == pytest.approx(25 / 9)
    assert risk(clipped) == pytest.approx(17)


def test_energy_recovered_from_the_response():
    x = torch.tensor([1.0, -0.5], dtype=torch.float64, requires_grad=True)
    m = torch.tensor([-2.0, 1.0], dtype=torch.float64, requires_grad=True)
    d = x.new_tensor([1.0, 3.0])
    delta, sigma, rho, lipschitz, ref, u0 = 0.1, 4, 0.25, 1, 2, 0.125
    eta = sqrt(2 * rho * ref / (lipschitz * sigma**2))
    u = (x @ x) / 2
    r2 = m @ (m / d)
    inv_q = torch.sqrt(1 + r2 / sigma**2)
    energy = 2 * sqrt(ref) * (
        torch.sqrt(u + u0) - sqrt(u0)
    ) + eta / delta * sigma**2 * (inv_q - 1)
    bx, bm = torch.autograd.grad(energy, (x, m))
    radius = torch.sqrt(2 * rho * (u + u0) / lipschitz)
    dx = -response(m / d.sqrt(), radius, sigma) / d.sqrt()
    dm = delta * (x - m)
    assert float((x @ dx).detach()) > 0  # Upslope, even as the total decreases.
    torch.testing.assert_close(bx @ dx + bm @ dm, -eta * r2 / inv_q, rtol=0, atol=1e-14)
