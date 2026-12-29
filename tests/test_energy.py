"""Finite algebraic checks for docs/energy.md, not convergence experiments."""

from fractions import Fraction as F

import pytest
import torch

from cyclo_adamw import CycloAdamW


@pytest.mark.parametrize("beta,L", [(F(1, 11), 1), (F(9, 10), F(3, 2))])
def test_energy_square_identity(beta, L):
    # Compare the coefficients of u^2, uv and v^2, without sampling u and v.
    c = 1 / (2 * beta * L)
    k = L * beta / (1 - beta)
    a = (1 - beta**2) * c
    assert (c * (beta**2 - 1), 1 + 2 * c * beta**2 * L, c * beta**2 * L**2) == (
        -a,
        2 * a * k,
        k - a * k**2,
    )


def test_energy_at_the_minimum_with_momentum():
    # Compare three real optimizer updates to the exact four observation points.
    beta = F(1, 11)
    x = F(1, 2)
    m = 0
    p = torch.tensor(float(x), dtype=torch.float64)
    opt = CycloAdamW(
        [p],
        lr=1,
        eps=1,
        betas=(float(beta), 0),
        weight_decay=0,
        gamma=0,
        gate="none",
        warmup_steps=0,
    )
    rows = []
    for t in range(1, 5):
        m = beta * m + (1 - beta) * x
        corrected = m / (1 - beta**t)
        loss = x**2 / 2
        energy = loss + F(11, 2) * (corrected - x) ** 2
        rows.append((x, loss, energy))
        assert p.item() == pytest.approx(float(x), abs=1e-15)
        if t < 4:
            p.grad = p.clone()  # f'(x) = x
            opt.step()
            assert opt.state[p]["exp_avg"].item() == pytest.approx(float(m), abs=1e-15)
            x -= corrected / (1 + abs(x))

    assert rows == [
        (F(1, 2), F(1, 8), F(1, 8)),
        (F(1, 6), F(1, 72), F(47, 2592)),
        (0, 0, F(11, 6498)),
        (-F(1, 57), F(1, 6498), F(730403, 3481784352)),
    ]
    assert rows[2][1] < rows[3][1] and rows[2][2] > rows[3][2]


@pytest.mark.parametrize("beta", [0, 0.25])
def test_energy_bound_with_directional_response(beta):
    # f(x,y) = x^2/2 + y^2/4, L = eps = 1. The second step turns and is gated.
    p = torch.tensor([1.0, 2.0], dtype=torch.float64)
    h = p.new_tensor([1.0, 0.5])
    eta = 0.5
    k = beta / (1 - beta)
    delta = 1 - eta * (k + 0.5)
    assert delta > 0
    opt = CycloAdamW(
        [p],
        lr=eta,
        eps=1,
        betas=(beta, 0),
        weight_decay=0,
        gamma=0,
        gate="relative",
        warmup_steps=0,
        track_stats=True,
    )
    previous_g = None
    for t in (1, 2):
        before = p.clone()
        g = h * before
        loss = g @ before / 2
        p.grad = g
        opt.step(loss=loss, objective_id=0)
        stats = opt.diagnostics()["tensors"][0]
        q, b = stats["gate"], stats["damping"]
        m = opt.state[p]["exp_avg"]
        corrected = m / (1 - beta**t)
        s = before - p
        z = s / (eta * q)
        if previous_g is not None:
            assert 0 < b < 1 and 0 < q < 1
            y = g - previous_g
            denom = 1 + g.abs()
            extra = (b / (1 - b)) * (y @ z) ** 2 / (y @ (y / denom))
            torch.testing.assert_close(corrected @ z, z @ (denom * z) + extra)
        previous_g = g

        next_g = h * p
        change = next_g @ p / 2 - loss
        remainder = 0
        if beta:
            next_corrected = (beta * m + (1 - beta) * next_g) / (1 - beta ** (t + 1))
            u = (corrected - g).norm()
            change += ((next_corrected - next_g).square().sum() - u**2) / (2 * beta)
            remainder = (1 - beta**2) / (2 * beta) * (u - k * s.norm()) ** 2
        local_bound = -(corrected @ s) + (k + 0.5) * (s @ s) - remainder
        assert change <= local_bound + 1e-14
        assert local_bound <= -delta * eta * q * (z @ z) - remainder + 1e-14
