"""Finite checks for docs/hamiltonian_rotation.md. Not the 2.2 optimizer."""

from fractions import Fraction as F
from math import isqrt, sqrt

import pytest
import torch


def vec(*xs):
    return torch.tensor(xs, dtype=torch.float64)


def turn(h, D, y, b):
    """Apply the plane Cayley map without forming a matrix, even near normal incidence."""
    assert 0 <= b < 1
    x, w = h / D.sqrt(), y / D.sqrt()
    if not b or x @ w >= 0:  # Includes zero momentum or secant.
        return h
    z = x - b * (x @ w) / (w @ w) * w
    u, v = x / x.norm(), z / z.norm()

    def wedge(t):
        return v * (u @ t) - u * (v @ t)

    return D.sqrt() * (x + wedge(x) + wedge(wedge(x)) / (1 + u @ v))


def test_weighted_cayley_and_discrete_power():
    # A general plane, not chosen using the incoming momentum.
    D, h = vec(1, 4, 9, 16), vec(-2, 1, 3, 2)
    u, v = vec(3, 4, 0, 0) / 5, vec(0, 0, 4, -3) / 5
    J = torch.outer(v, u) - torch.outer(u, v)
    eye, W = torch.eye(4, dtype=h.dtype), (1 / D).diag()
    for a in (0, -0.2, 1, 9):
        Q = eye + 2 * (a * J + a**2 * J @ J) / (1 + a**2)
        R = D.sqrt().diag() @ Q @ W.sqrt()
        torch.testing.assert_close(R.T @ W @ R, W, rtol=0, atol=1e-14)
        assert torch.linalg.det(R).item() == pytest.approx(1.0)
        k2, scale = 3, 0.7  # scale = eta * phi / (1-beta)
        r, t = R @ h, sqrt(1 + h @ W @ h / k2)
        t_new = sqrt(1 + r @ W @ r / k2)
        omega = 2 * a * t / scale * D.sqrt().diag() @ J @ D.sqrt().diag()
        discrete_grad = scale * W @ (r + h) / (t_new + t)
        torch.testing.assert_close(r - h, omega @ discrete_grad, rtol=1e-13, atol=1e-14)
        assert abs((r - h) @ discrete_grad) < 1e-14


def test_one_sided_sphere_flow():
    D, h = vec(2, 5, 3), vec(-3, 1, 2)
    for y in (vec(1, 2, -1), -h, -h + vec(0, 1e-10, 0), h, 0 * h):
        for b in (0, 3 / 22, 0.99):
            r = turn(h, D, y, b)
            # Independently scale the covector form of 2.2's directional contraction.
            z = h - b * (y @ (h / D)) / (y @ (y / D)) * y if y @ (h / D) < 0 else h
            target = z * sqrt((h @ (h / D)) / (z @ (z / D)))
            torch.testing.assert_close(r, target, rtol=0, atol=1e-13)
    assert turn(0 * h, D, h, 0.5).norm() == 0
    assert turn(vec(-1), vec(2), vec(1), 0.5).item() == pytest.approx(-1)


def test_sharp_turn_bound_in_whitened_coordinates():
    D, y = vec(9, 4), vec(1, 0)
    for b in (3 / 22, 0.5, 0.99):
        for t in (0, 0.3, 1 / (2 - b), 1):
            x = vec(-sqrt(t), sqrt(1 - t))
            z = turn(D.sqrt() * x, D, y, b) / D.sqrt()
            sine = abs(x[0] * z[1] - x[1] * z[0]).item()
            assert z.norm().item() == pytest.approx(1, abs=1e-14)
            assert sine**2 == pytest.approx(b**2 * t * (1 - t) / (1 - b * (2 - b) * t))
            assert sine <= b / (2 - b) + 1e-14
            if t == 1 / (2 - b):
                assert sine == pytest.approx(b / (2 - b), abs=1e-14)


def solve(r, g, D, beta, c, k2):
    """Closed root in u=s-1. Check the unsquared equation, not just the polynomial."""
    d = (1 - beta) * g
    p = beta * r + d
    A = 1 - c**2 * k2 * (d @ (d / D)).item()
    B = c * k2 * (1 - c * (p @ (d / D)).item())
    C = c**2 * k2 * (p @ (p / D)).item()
    assert A > 0
    root = sqrt(B**2 + A * C)
    u = 0 if C == 0 else (C / (root + B) if B >= 0 else (root - B) / A)
    m = p + u * d
    q = 1 / sqrt(1 + m @ (m / D) / k2)
    assert u == pytest.approx(c * k2 * (1 / q - 1), rel=1e-12, abs=1e-14)
    return 1 + u, m, q


def test_root_limits_and_wrong_order():
    e, g = vec(1, 1), vec(1, 0)
    assert solve(-g, g, e, 0.5, 1, 1)[0] == 1  # p=0
    assert solve(10 * g, g, e, 0.5, 1, 1)[0] > 1  # B<0
    # beta=0 removes the old momentum, even with nonconstant refraction.
    assert solve(g, g, e, 0, 0.5, 1)[0] == solve(-g, g, e, 0, 0.5, 1)[0]
    # Rotate the NEW momentum instead: U=||theta||^2/2, theta=e_1.
    eta = 1 / 8
    s, m, q = solve(0 * g, g, e, 0, 0, 1)
    assert s == 1
    new = g - eta * q * vec(-m[1], m[0])
    delta = (new @ new - g @ g) / 2 + eta * (1 / q - 1)
    assert delta.item() == pytest.approx(eta**2 / 4 + eta * (sqrt(2) - 1))
    assert delta > 0


def test_same_proposal_exact_ordering():
    # Displacements from (3/4,1/2). After normalization X=19/sqrt(1690), Y=22/sqrt(1690).
    X, Y = F(19, 44), F(1, 2)
    denom = 2 * (19**2 + 22**2)
    assert 2 * (X**2 + Y**2) == F(845, 968) and denom == 1690
    for c in (F(1, 10), F(1, 3), F(1)):
        proj = 1 - X - Y + (4 * X**2 - 1) / 3 + c * ((2 * X - 3 * Y) ** 2 - F(1, 4)) / 2
        assert proj == (75 * c - 16) / 968
        # Rotated loss difference = rational - 41/sqrt(1690). Compare by squaring.
        rational = 1 + (4 * F(19**2, denom) - 1) / 3
        rational += c * (F((2 * 19 - 3 * 22) ** 2, denom) - F(1, 4)) / 2
        assert rational == F(804, 845) + c * F(723, 6760)
        assert (proj < 0) == (c == F(1, 10))
        for reference in (0, proj):
            assert rational > reference
            gap = (rational - reference) ** 2 - F(41**2, denom)
            assert gap > 0 if c == 1 else gap < 0
    r = turn(vec(-1, -1), vec(2, 2), vec(2, 0), 3 / 22)
    torch.testing.assert_close(-r / 2, vec(19, 22) / sqrt(denom), rtol=0, atol=1e-15)


def sqrt_bounds(x):
    n = 10**12
    i = isqrt(int(x * n**2))
    return F(i, n), F(i + 1, n)


def loss_bounds(c, rotate):
    """Rational enclosures for the second full step, independent of solve()."""
    # Ratio of metric norms squared, computed before any radical enclosure.
    normal, tangent = F(7, 4) ** 2 / 2, F(7, 12) ** 2
    ratio = (normal + tangent) / (normal * F(19, 22) ** 2 + tangent)
    assert ratio == F(5324, 4217)
    a, b = sqrt_bounds(F(11, 28))
    lo, hi = sqrt_bounds(ratio) if rotate else (1, 1)
    u = F(7, 4) * (F(19, 22) if rotate else 1)
    v = F(7, 12)
    sl = F("1.2151796564" if rotate else "1.2119360915")
    sh = sl + F(1, 10**10)

    def polynomial(s, C, r):
        return (
            (s - 1) ** 2
            + 2 * C * (s - 1)
            - ((u * r + s) ** 2 + 2 * (v * r + s) ** 2) / 49
        )

    assert polynomial(sl, b, lo) < 0 < polynomial(sh, a, hi)
    xl, xh = (u * lo + sl) / (7 * (b + sh - 1)), (u * hi + sh) / (7 * (a + sl - 1))
    yl, yh = (
        2 * (v * lo + sl) / (7 * (b + sh - 1)),
        2 * (v * hi + sh) / (7 * (a + sl - 1)),
    )
    assert 3 * yl > 2 * xh
    low = 2 - xh - yh + F(4, 3) * xl**2 + c * (3 * yl - 2 * xh) ** 2 / 2
    high = 2 - xl - yl + F(4, 3) * xh**2 + c * (3 * yh - 2 * xl) ** 2 / 2
    assert 0 < low <= high
    assert high + 7 * (sh - 1) * sqrt_bounds((2 * high + 3) / 7)[1] < F(31, 10)
    return low, high


@pytest.mark.parametrize("c", [F(1, 10), F(1)])
def test_two_steps_energy_and_joint_rescaling(c):
    direct, bent = loss_bounds(c, False), loss_bounds(c, True)
    lower, upper = (
        (F("-0.018756"), F("-0.018755")) if c < 1 else (F("0.051780"), F("0.051781"))
    )
    assert lower < bent[0] - direct[1] < bent[1] - direct[0] < upper

    def loss(theta):
        x, y = theta.tolist()
        return 4 - 3 * x - y + 4 * x**2 / 3 + float(c) * (2 * x - 3 * y) ** 2 / 2

    eta, beta = 8 / 7, 0.5
    for scale in (1e-5, 1, 1e5):
        D, k2 = scale * vec(2, 1), scale * 77 / 32
        g1, g2 = scale * vec(-3, -1), scale * vec(-1, -1)
        s1, h, q1 = solve(0 * g1, g1, D, beta, eta / (5.5 * scale), k2)
        start = -eta * q1 * h / D
        assert (s1, q1) == pytest.approx((7 / 6, 3 / 4))
        torch.testing.assert_close(start, vec(0.75, 0.5), rtol=0, atol=1e-14)
        U = loss(start) * scale
        phi = sqrt((U / scale + 1.5) / 5.5)
        derivative = phi / (2 * (U + scale * 1.5))
        b = (1 - (4 * scale - U) / (-g1 @ start).item()) / 2

        def kinetic(m, diag, k2=k2):
            return k2 * (sqrt(1 + m @ (m / diag) / k2) - 1)

        H = U + 2 * eta * phi * kinetic(h, D)
        assert H / scale == pytest.approx(2 + 11 / 6 * sqrt(7 / 11), rel=1e-14)
        for strength, bounds in ((0, direct), (b, bent)):
            r = turn(h, D, g2 - g1, strength)
            s, m, q = solve(r, g2, D, beta, 2 * eta * derivative, k2)
            vel = q * m / D
            new = start - eta * phi * vel
            assert float(bounds[0]) < loss(new) < float(bounds[1])
            U_new = loss(new) * scale
            phi_new = sqrt((U_new / scale + 1.5) / 5.5)
            B = kinetic(r, D) - kinetic(m, D) - ((r - m) @ vel).item()
            error_loss = U_new - U + eta * phi * (g2 @ vel).item()
            error_phi = phi + derivative * (U_new - U) - phi_new
            assert B > 0 and error_loss > 0 and error_phi > 0
            # Check the signed identity even when the next metric softens.
            for D_new in (D, 2 * D, D / 8):
                H_new = U_new + 2 * eta * phi_new * kinetic(m, D_new)
                drift = 2 * eta * phi_new * (kinetic(m, D_new) - kinetic(m, D))
                rhs = -eta * phi * (kinetic(h, D) + k2 * (1 - q) + B)
                rhs += s * error_loss - 2 * eta * kinetic(m, D) * error_phi + drift
                assert abs(H_new - H - rhs) < scale * 1e-13
                assert (H_new > H) == bool((D_new < D).all())


def test_small_step_budget_with_arbitrary_plane_angles():
    # f=||theta||^2/2, U0=1, E*=4, L=eps=1. The theorem gives chi<=1/2, s<=4.5.
    theta, h = vec(1, -2), vec(0, 0)
    eta, beta, k2 = 1 / 16, 0.75, 4
    bound = 5 / 2
    for t in range(1, 42):
        D = vec(1, 9 - 8 / t)
        U = (theta @ theta).item() / 2
        phi = sqrt((U + 1) / 4)
        c = eta * phi / (2 * (U + 1) * (1 - beta))
        a = (0, -3, 0.2, 1)[t % 4]
        x = h / D.sqrt()
        r = D.sqrt() * ((1 - a**2) * x + 2 * a * vec(-x[1], x[0])) / (1 + a**2)
        s, m, q = solve(r, theta, D, beta, c, k2)
        assert 1 <= s <= 4.5
        old = k2 * (sqrt(1 + x @ x / k2) - 1)
        H = U + eta * phi * old / (1 - beta)
        assert H <= bound + 1e-14
        B = old - k2 * (1 / q - 1) - q * ((r - m) @ (m / D)).item()
        assert B >= -1e-14
        bound = H - eta * phi * (
            old + q**2 * (m @ (m / D)).item() / 4 + beta * B / (1 - beta)
        )
        theta, h = theta - eta * phi * q * m / D, m
