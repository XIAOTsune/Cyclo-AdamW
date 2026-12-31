"""Paper §6: finite checks of the two-query game, independent of Cyclo-AdamW."""

from fractions import Fraction as F
from math import cos, hypot, sin, sqrt

import pytest
import torch

from examples.two_step_memory import TwoStep, paired_weights, two_steps

MODES = ("fresh", "old", "joint", "replay")
BASE = TwoStep(4.5, 3, 1, 0.25, 4)


def vector(*entries):
    return torch.tensor(entries, dtype=torch.float64)


def test_exact_two_step_example_and_query_count():
    r, radius, sigma = F(3), F(3, 2), F(4)
    s = r - radius * r / 5
    assert s == F(21, 10)
    assert (s / 2) ** 2 / 2 == F(441, 800)
    assert (s / 2) ** 2 * (1 + sigma**2 / r**2) == F(49, 16)
    for mode, ratio in zip(MODES, (F(441, 2041), F(9, 25), F(1341, 2941), F(1))):
        if mode != "replay":
            k2 = (0 if mode == "old" else s**2) + (0 if mode == "fresh" else r**2)
            assert ratio == k2 / (sigma**2 + k2)
        visited = []

        def oracle(p, visited=visited):
            visited.append(p)
            return float(p @ p) / 2, p

        u = vector(0.6, 0.8)
        end = two_steps(BASE, oracle, 3 * u, mode)
        assert len(visited) == 2
        torch.testing.assert_close(visited[1], float(s) * u)
        torch.testing.assert_close(
            end, float(s) * (1 - sqrt(ratio) / 2) * u, rtol=0, atol=2e-15
        )


def test_joint_jacobian_charges_the_old_input_and_replay_fails_it():
    old, current = vector(3, 0), vector(2.1, 0)
    gap = 2.205
    for mode in MODES:

        def response(x, y, mode=mode):
            return BASE.second(x, y, gap, mode)

        j0, j1 = torch.autograd.functional.jacobian(response, (old, current))
        b2 = float(response(old, current).square().sum())
        cost = b2 + 16 * float(torch.linalg.matrix_norm(torch.cat([j0, j1], 1), 2)) ** 2
        if mode == "replay":
            assert torch.count_nonzero(j1) == 0
            assert b2 == pytest.approx(1.05**2)
            assert cost == pytest.approx(49 / 16)
        else:
            assert cost == pytest.approx(1.05**2, rel=1e-14)
            if mode == "joint":
                torch.testing.assert_close(j0 * 2.1, j1 * 3)
            elif mode == "old":
                assert torch.count_nonzero(j1) == 0
                value = response(old, current)
                torch.testing.assert_close(value, vector(0.63, 0))
                torch.testing.assert_close(
                    value, BASE.second(old, current, gap, "paired", cross_bound=1)
                )
            else:
                assert torch.count_nonzero(j0) == 0


@pytest.mark.parametrize(
    "problem", [BASE, TwoStep(10, 2, 2, 0.25, 0.25, 1), TwoStep(5, 2, 1, 0.25, 2, 1)]
)
def test_whole_maps_including_saturated_and_off_trajectory_inputs(problem):
    gap = problem.initial_gap
    for x in (vector(0, 0), vector(2, -1), vector(-0.01, 14)):
        for fun, inputs in [(problem.first, (x,))] + [
            (lambda a, b, mode=m: problem.second(a, b, gap, mode), (x, x.flip(0)))
            for m in ("fresh", "old", "joint")
        ]:
            j = torch.cat(torch.autograd.functional.jacobian(fun, inputs), dim=1)
            cost = (
                fun(*inputs).square().sum()
                + problem.sigma**2 * torch.linalg.matrix_norm(j, 2) ** 2
            )
            assert cost <= problem.radius(gap) ** 2 + 2e-14


@pytest.mark.parametrize(
    "rho,sigma,offset", [(0.04, 0.8, 0), (0.25, 4, 2), (0.25, 1, 8), (27 / 32, 12, 0)]
)
@pytest.mark.parametrize("angle", [0, 0.61, 1.14])
@pytest.mark.parametrize("h", [0, 0.5, 1])
def test_worst_quadratic_dominates_rotated_and_nonconvex_functions(
    rho, sigma, offset, angle, h
):
    # Hessian eigenvalues in [-2, 2], dent <= 2, lower bound 0 is valid globally.
    start = vector(1.5, 0)
    L, floor = 2, 2.5
    problem = TwoStep(4.75, 3, L, rho, sigma, offset)
    s = max(0, 1.5 - sqrt(rho * (4.75 + offset)) * 3 / hypot(sigma, 3))
    cap = sqrt(rho * (floor + s**2 + offset))
    direction = vector(cos(angle), sin(angle))

    def oracle(p):
        phase = 2 * float((p - start) @ direction)
        gap = floor + float(p @ p) - h * (1 - cos(phase))
        grad = L * p - 2 * h * sin(phase) * direction
        return gap, grad

    for mode, cross in [(m, 0) for m in MODES] + [("paired", c) for c in (0, 0.3, 1)]:
        k = 3 if mode == "old" else hypot(3 if mode == "joint" else 0, L * s)
        if mode == "paired":
            k = (
                3
                if L * s <= 3 * cross
                else sqrt((9 - 6 * cross * L * s + (L * s) ** 2) / (1 - cross**2))
            )
        gain = 1 if mode == "replay" else k / hypot(sigma, k)
        bound = floor + max(0, s - cap * gain) ** 2
        end = two_steps(problem, oracle, start, mode, cross_bound=cross)
        actual, _ = oracle(end)
        assert actual <= bound + 2e-14
        if h == 0:
            assert actual == pytest.approx(bound, abs=2e-14)


def test_change_of_units_and_loss_origin_with_non_diagonal_metric():
    def run(c, offset, mode, cross):
        d = c * torch.tensor([[2.0, 1.0], [1.0, 2.0]], dtype=torch.float64)
        chol = torch.linalg.cholesky(d)
        start = vector(1, -1)

        def oracle(p):
            theta = torch.linalg.solve(chol.T, p)
            loss = c * (3 + float(theta @ theta) / 2) + offset
            return loss - offset, torch.linalg.solve(chol, c * theta)

        problem = TwoStep(4 * c, sqrt(2 * c), 1, 0.125, sqrt(c) * 2, c / 4)
        end = two_steps(problem, oracle, chol.T @ start, mode, cross_bound=cross)
        return torch.linalg.solve(chol.T, end)

    for mode, cross in [(m, 0) for m in MODES] + [("paired", 0.5), ("paired", 1)]:
        torch.testing.assert_close(
            run(1, 0, mode, cross), run(8, -70, mode, cross), atol=1e-14, rtol=0
        )


def test_replay_can_stall_away_from_stationarity():
    # L=1 is valid but loose for f=||p||^2/4. The initial model stops halfway.
    p = vector(2, 0)
    problem = TwoStep(1, 1, 1, 0.25, 0.25)
    end = two_steps(problem, lambda x: (float(x @ x) / 4, x / 2), p, "replay")
    torch.testing.assert_close(end, vector(1, 0))
    assert float((end / 2).norm()) == pytest.approx(0.5)


def test_zeros_and_failed_comparison_outside_the_proved_regime():
    for mode in MODES:
        end = two_steps(
            TwoStep(2, 0, 1, 0.25, 1), lambda x: (2, 0 * x), vector(0, 0), mode
        )
        assert not end.any()
    with pytest.raises(ValueError):
        TwoStep(1, 2, 1, 0.25, 1)
    with pytest.raises(ValueError):
        TwoStep(1, 1, 1, 1, 1)
    # rho=1, L=sigma=1, C=U0=0: the fresh residual need not be monotone.
    assert 2 - 4 / sqrt(5) < 1 - 1 / sqrt(2)


def test_comparison_threshold_and_saturation_boundary():
    # Max of [a(2-a^2)]^2 on [0,1] occurs at a^2=2/3.
    assert F(27, 32) * F(2, 3) * (2 - F(2, 3)) ** 2 == 1
    for rho in (0.125, 0.5, 27 / 32):
        for c in (0, 0.2, 10):
            for old in (0, 1.75):
                prev = 0
                for j in range(601):
                    t = j / 100
                    k = hypot(t, old)
                    b = sqrt(rho * (2 * c + t * t)) * k / hypot(1, k)
                    residual = max(t - b, 0)
                    assert residual >= prev - 1e-14
                    prev = residual


def test_multistep_replay_bound_when_the_radius_changes():
    # L=1; the smaller curvature both shrinks the available budget and changes the gap.
    for curvature in (F(1), F(3, 4), F(1, 8)):
        start = 3 / curvature
        gap = curvature * start**2 / 2
        problem = TwoStep(float(gap), 3, 1, 0.125, 4)
        floor = float(gap - F(9, 2))
        s = remaining = problem.remaining
        for _ in range(10):
            value = float(curvature) * (float(start) - 3 + remaining) ** 2 / 2
            worst = floor + s * s / 2
            assert value <= worst + 1e-14
            if curvature == 1:
                assert value == pytest.approx(worst, abs=1e-14)
            remaining = max(0, remaining - problem.radius(value))
            s = max(0, s - problem.radius(worst))


def test_paired_exact_cross_moment_threshold_and_corner():
    r, ell, chi = F(3), F(21, 10), F(1, 2)
    assert ell / r == F(7, 10)
    assert (r - chi * ell) / (ell - chi * r) == F(13, 4)
    k2 = r**2 + (ell - chi * r) ** 2 / (1 - chi**2)
    assert k2 == F(237, 25) and k2 / (16 + k2) == F(237, 637)
    assert (ell - ell / 2 * r / 5) ** 2 / 2 == F(21609, 20000)
    a, b, k = paired_weights(float(r), float(ell), float(chi))
    assert a / b == pytest.approx(13 / 4)
    assert k * k == pytest.approx(float(k2))
    assert paired_weights(4, 3, 0.75) == paired_weights(4, 3, 1) == (1, 0, 4)
    assert paired_weights(3, 3, 1) == (1, 0, 3)
    a, b, k = paired_weights(3, 3, 1 - 2**-53)
    assert a == pytest.approx(b, abs=1e-15)
    for invalid in (-0.1, 1.1, float("nan")):
        with pytest.raises(ValueError):
            paired_weights(4, 3, invalid)


@pytest.mark.parametrize("cross", [0, 0.5, 0.7, 0.8, 1])
def test_paired_tangent_cost_is_attained_by_correlated_signs(cross):
    # Rank-one perturbations ±sigma v in both slots, same sign with probability
    # (1+cross)/2, jointly symmetrized to make each input mean zero.
    old, current = vector(3, 0), vector(2.1, 0)
    gap = 2.205

    def response(x, y):
        return BASE.second(x, y, gap, "paired", cross_bound=cross)

    j0, j1 = torch.autograd.functional.jacobian(response, (old, current))
    value = response(old, current)
    tangent = vector(0, 4)
    same = (j0 + j1) @ tangent
    opposite = (j0 - j1) @ tangent
    cost = (
        value @ value
        + ((1 + cross) * (same @ same) + (1 - cross) * (opposite @ opposite)) / 2
    )
    assert float(cost) == pytest.approx(1.05**2, abs=2e-15)
    if cross == 0:
        torch.testing.assert_close(value, BASE.second(old, current, gap, "joint"))
    if cross >= 0.7:
        assert float(j1.abs().max()) < 1e-15
        torch.testing.assert_close(value, vector(0.63, 0))
    else:
        assert float(j1[1, 1]) > 0


def test_paired_support_against_competing_weights_and_swapped_signal_order():
    # Independent one-dimensional search on the positive quadrant of the ellipse.
    for cross in (0, 0.3, 0.75, 1 - 2**-40, 1):
        for r, ell in [(3, 3), (3, 2.1), (3, 0), (3, 12)]:
            a, b = max(r, ell), min(r, ell)
            w0, w1, k = paired_weights(a, b, cross)
            assert min(w0, w1) >= 0
            assert w0**2 + w1**2 + 2 * cross * w0 * w1 == pytest.approx(1, abs=1e-14)
            assert w0 * a + w1 * b == pytest.approx(k, abs=1e-14)
            for j in range(1001):
                x, y = j / 1000, 1 - j / 1000
                assert (a * x + b * y) / sqrt(
                    x * x + y * y + 2 * cross * x * y
                ) <= k + 1e-14


@pytest.mark.parametrize("gap, fresh_reaches_floor", [(2.25, False), (3, True)])
def test_second_step_saturates_with_or_without_memory(gap, fresh_reaches_floor):
    problem = TwoStep(gap, 1, 1, 0.25, 1)
    assert problem.remaining > 0

    def oracle(x):
        return problem.floor + float(x @ x) / 2, x

    for mode in MODES:
        end = two_steps(problem, oracle, vector(1, 0), mode)
        if mode == "fresh" and not fresh_reaches_floor:
            assert oracle(end)[0] > problem.floor
        else:
            torch.testing.assert_close(end, vector(0, 0), rtol=0, atol=1e-15)


def test_measured_strength_instead_of_external_strength_breaks_joint_budget():
    # docs/hamiltonian_memory.md §5.4: the same point and the same action,
    # but differentiating the observed norm changes the tangent cost.
    rho = F(2704, 3625)
    assert 2 * rho * F(145, 2) == F(52, 5) ** 2
    assert F(145, 2) - 72 * F(150, 149) == F(5, 298) > 0
    assert 2 * rho * (F(1, 2) + F(12, 5) ** 2 / 2) < F(12, 5) ** 2
    problem = TwoStep(72.5, 12, 1, float(rho), 5)
    old = vector(12, 0)
    a = vector(1, 10)
    hessian = torch.eye(2, dtype=old.dtype) - torch.outer(a, a) / 250
    y = -problem.first(old)
    gap = problem.initial_gap + float(old @ y + y @ hessian @ y / 2)
    current = old + hessian @ y
    assert gap == pytest.approx(19973 / 6250)
    torch.testing.assert_close(current, vector(2.4 + 24 / 625, 48 / 125))

    def external(x, z):
        return problem.second(x, z, gap, "joint")

    def measured(x, z):
        ratio = 1 - problem.radius(problem.initial_gap) / torch.sqrt(25 + x @ x)
        mixed = (x + ratio * z) / torch.sqrt(1 + ratio**2)
        return problem.radius(gap) * mixed / torch.sqrt(25 + mixed @ mixed)

    def cost_ratio(response):
        action = response(old, current)
        jac = torch.cat(
            torch.autograd.functional.jacobian(response, (old, current)), dim=1
        )
        return (
            float(action @ action + 25 * torch.linalg.matrix_norm(jac, 2) ** 2)
            / problem.radius(gap) ** 2
        )

    torch.testing.assert_close(external(old, current), measured(old, current))
    assert cost_ratio(external) == pytest.approx(1, abs=2e-15)
    assert cost_ratio(measured) > 1.0000249
