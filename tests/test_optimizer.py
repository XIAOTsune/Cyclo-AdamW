"""CPU-only identities and hand-calculated transitions. No models or datasets."""

import copy
import io
import math

import pytest
import torch

from cyclo_adamw import CycloAdamW


def param(values=(1.0,)):
    return torch.tensor(values, dtype=torch.float64, requires_grad=True)


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
@pytest.mark.parametrize("gate", ["none", "fixed", "relative", "aligned"])
def test_adamw_warmup_and_disabled_feedback(dtype, gate):
    # Small gradients expose moving eps to the wrong side of bias correction.
    p = torch.tensor([0.0, 1.0], dtype=dtype)
    ref = p.clone()
    opts = {"lr": 0.001, "weight_decay": 0.03, "betas": (0.85, 0.997)}
    adam = torch.optim.AdamW([ref], foreach=False, **opts)
    warmup = 0 if gate == "none" else 3
    cyclo = CycloAdamW(
        [p],
        gate=gate,
        h_dl=10,
        warmup_steps=warmup,
        gamma=0 if not warmup else 0.5,
        track_stats=True,
        **opts,
    )
    for grad in ([1e-8, 0], [0, -2], [-0.5, 1]):
        p.grad = ref.grad = torch.tensor(grad, dtype=dtype)
        adam.step()
        cyclo.step(loss=2.0) if warmup else cyclo.step()
        torch.testing.assert_close(p, ref, rtol=1e-6, atol=1e-12)
        for name in ("exp_avg", "exp_avg_sq"):
            torch.testing.assert_close(cyclo.state[p][name], adam.state[ref][name])
        assert cyclo.phi == 1.0
        assert cyclo.diagnostics()["tensors"][0]["gate"] == 1.0


def test_reference_is_locked_at_last_warmup_ema():
    p = param()
    p.grad = torch.ones_like(p)
    opt = CycloAdamW([p], warmup_steps=2, loss_alpha=0.5, gate="none")
    opt.step(loss=6)
    assert opt.diagnostics()["reference"] is None
    opt.step(loss=2)
    assert opt.diagnostics()["reference"] == 4
    opt.step(loss=0)
    assert opt.phi == pytest.approx(math.sqrt(0.5))
    opt.step(loss=100)
    assert opt.phi == 1.2
    assert opt.diagnostics()["reference"] == 4


def test_zero_reference_extreme_ratios_and_nondefault_gamma():
    p = param()
    p.grad = torch.ones_like(p)
    opt = CycloAdamW([p], loss_alpha=0, gamma=0.25, warmup_steps=0, phi_bounds=(0.2, 1.1))
    for loss, expected in [(0, 1), (16, 1), (1, 0.5), (0, 0.2), (1e300, 1.1)]:
        opt.step(loss=loss)
        assert opt.phi == pytest.approx(expected)
    assert opt.diagnostics()["reference"] == 16


def test_fixed_gate_uses_eta_but_weight_decay_does_not():
    p = param([2.0, 2.0])
    p.grad = torch.tensor([1.0, 0.0], dtype=p.dtype)
    opt = CycloAdamW(
        [p],
        lr=0.4,
        eps=1,
        weight_decay=0.25,
        betas=(0, 0),
        warmup_steps=1,
        loss_alpha=0,
        h_dl=0.1,
        track_stats=True,
    )
    opt.step(loss=4)
    before = p.detach().clone()
    opt.step(loss=1)
    # d=(1/2,0), A=1/4, eta=0.2, q=0.5, decay factor=0.9.
    expected = 0.9 * before - param([0.05, 0.0])
    torch.testing.assert_close(p, expected)
    stats = opt.diagnostics()["tensors"][0]
    assert stats["gate"] == pytest.approx(0.5)
    assert stats["effective_lr"] == pytest.approx(0.1)
    assert stats["action"] == pytest.approx(0.25)


@pytest.mark.parametrize("gate", ["relative", "aligned"])
def test_previous_action_includes_warmup_and_excludes_current_sample(gate):
    p = param()
    opt = CycloAdamW(
        [p],
        lr=0.5,
        eps=1,
        weight_decay=0,
        betas=(0, 0),
        gate=gate,
        kappa=2,
        action_beta=0.5,
        loss_alpha=0,
        warmup_steps=1,
        track_stats=True,
    )
    p.grad = param([2]).detach()
    opt.step(loss=4)  # R1 = 4/3 (per unit eta)
    assert opt.state[p]["action_ema"].item() == pytest.approx(4 / 3)
    p.grad = torch.ones_like(p)
    opt.step(loss=1)  # A2 = 1/2 regardless of phi=1/2
    assert opt.diagnostics()["tensors"][0]["gate"] == pytest.approx(3 / 16)
    assert opt.state[p]["action_ema"].item() == pytest.approx(11 / 12)
    assert p.item() == pytest.approx(1 - 1 / 3 - 0.25 * 0.5 * 3 / 16)


@pytest.mark.parametrize("gate", ["relative", "aligned"])
def test_adaptive_gate_zero_and_first_nonzero_work(gate):
    p = param()
    opt = CycloAdamW([p], gate=gate, gamma=0, warmup_steps=0, track_stats=True)
    for grad, gate_value in [(0, 0), (1, 1)]:
        p.grad = torch.full_like(p, grad)
        opt.step()
        assert opt.diagnostics()["tensors"][0]["gate"] == gate_value
        assert torch.isfinite(p).all()


def test_aligned_rejects_opposing_momentum_but_keeps_moments_and_decay():
    p = param()
    opt = CycloAdamW(
        [p], lr=0.1, weight_decay=0.2, gate="aligned", gamma=0, warmup_steps=0, track_stats=True
    )
    p.grad = torch.full_like(p, 5.0)
    opt.step()
    before = p.item()
    p.grad = torch.full_like(p, -1.0)
    opt.step()
    stats = opt.diagnostics()["tensors"][0]
    assert stats["signed_action"] < 0
    assert stats["gate"] == 0
    assert opt.state[p]["step"] == 2
    assert opt.state[p]["exp_avg"].item() == pytest.approx(0.35)
    assert p.item() == pytest.approx(0.98 * before)


def test_alignment_uses_signed_sum_not_coordinate_mask():
    p = param([1, 1])
    opt = CycloAdamW(
        [p],
        betas=(0.5, 0),
        eps=1,
        kappa=0.01,
        gate="aligned",
        gamma=0,
        warmup_steps=0,
        track_stats=True,
        weight_decay=0,
    )
    p.grad = param([6, 6]).detach()
    opt.step()
    before = p.detach().clone()
    p.grad = param([1, -1]).detach()
    opt.step()
    # d=(4/3,2/3); S=1/3, A=1, q=1/3 for BOTH coordinates.
    stats = opt.diagnostics()["tensors"][0]
    assert stats["gate"] == pytest.approx(1 / 3)
    torch.testing.assert_close(before - p, 1e-3 * param([4 / 9, 2 / 9]))


@pytest.mark.parametrize("gate", ["relative", "aligned"])
def test_joint_rescaling_of_loss_gradients_and_epsilon(gate):
    p, r = param([0, 1]), param([0, 1])
    opts = {"gate": gate, "warmup_steps": 0, "track_stats": True}
    a, b = CycloAdamW([p], eps=0.1, **opts), CycloAdamW([r], eps=1, **opts)
    for loss, grad in [(4, [2, 3]), (1, [-0.2, 0.6])]:
        p.grad = param(grad).detach()
        r.grad = 10 * p.grad
        a.step(loss=loss)
        b.step(loss=10 * loss)
        torch.testing.assert_close(p, r, atol=1e-14, rtol=1e-14)
        assert a.phi == pytest.approx(b.phi)
        assert a.diagnostics()["tensors"][0]["gate"] == pytest.approx(
            b.diagnostics()["tensors"][0]["gate"]
        )


def test_group_clocks_missing_gradients_and_no_grad_call():
    p, r = param(), param()
    opt = CycloAdamW(
        [{"params": [p], "gate": "none"}],
        warmup_steps=0,
        loss_alpha=0,
        lr=0.1,
        eps=1,
        weight_decay=0,
        track_stats=True,
    )
    opt.add_param_group({"params": [r], "lr": 0.2, "h_dl": 0.1})
    opt.step(loss=999)
    assert opt.diagnostics()["step"] == 0
    p.grad = torch.ones_like(p)
    opt.step(loss=4)
    assert r not in opt.state
    r.grad = torch.ones_like(r)
    opt.step(loss=1)
    assert opt.diagnostics()["step"] == 2
    assert opt.state[p]["step"] == 2 and opt.state[r]["step"] == 1
    assert opt.phi == pytest.approx(0.5)
    assert p.item() == pytest.approx(0.925)
    assert r.item() == pytest.approx(0.975)


def test_loss_and_single_closure_apis_are_equivalent():
    p, r = param(), param()
    a, b = CycloAdamW([p]), CycloAdamW([r])
    calls = []

    def closure():
        calls.append(1)
        b.zero_grad()
        value = r.square().sum()
        value.backward()
        return value

    loss = p.square().sum()
    loss.backward()
    assert a.step(loss=loss) is loss
    assert b.step(closure).item() == loss.item()
    torch.testing.assert_close(p, r)
    with pytest.raises(ValueError, match="either"):
        b.step(closure, loss=loss)
    assert len(calls) == 1
    assert isinstance(a.state["cyclo"]["loss_ema"], float)


@pytest.mark.parametrize("checkpoint_step", [1, 3])
def test_state_dict_roundtrip_before_and_after_warmup(checkpoint_step):
    p = param()
    a = CycloAdamW([p], warmup_steps=2, gate="aligned", gamma=0.25, kappa=1.5, track_stats=True)
    p.grad = torch.ones_like(p)
    for i in range(checkpoint_step):
        a.step(loss=4 - i)
    buffer = io.BytesIO()
    torch.save(a.state_dict(), buffer)
    buffer.seek(0)
    r = p.detach().clone()
    b = CycloAdamW([r], gamma=0, track_stats=True)
    b.load_state_dict(torch.load(buffer, weights_only=True))
    assert b.diagnostics()["tensors"] == []
    p.grad = r.grad = torch.full_like(r, 0.1)
    for loss in (1, 0.5):
        a.step(loss=loss)
        b.step(loss=loss)
        torch.testing.assert_close(p, r, rtol=0, atol=0)
        assert a.diagnostics() == b.diagnostics()
    torch.testing.assert_close(a.state[p], b.state[r])


@pytest.mark.parametrize("loss", [None, -1, math.nan, math.inf, torch.ones(2), True])
def test_invalid_loss_does_not_mutate_state(loss):
    p = param()
    p.grad = torch.ones_like(p)
    opt = CycloAdamW([p])
    before = copy.deepcopy(opt.state_dict())
    with pytest.raises(ValueError, match="loss"):
        opt.step(loss=loss)
    assert opt.state_dict() == before
    assert p.item() == 1


@pytest.mark.parametrize(
    "kwargs",
    [
        {"gamma": -0.1},
        {"warmup_steps": 1.5},
        {"loss_alpha": 1},
        {"phi_bounds": (0, 1)},
        {"phi_bounds": (1.2, 1.3)},
        {"betas": (0.1, 1)},
        {"eps": 0},
        {"lr": math.inf},
        {"weight_decay": -1},
        {"gate": "typo"},
        {"h_dl": -1},
        {"action_beta": 1},
        {"kappa": 0},
    ],
)
def test_invalid_options(kwargs):
    with pytest.raises(ValueError):
        CycloAdamW([param()], **kwargs)


def test_invalid_group_or_legacy_checkpoint():
    opt = CycloAdamW([param()])
    with pytest.raises(ValueError, match="Global"):
        opt.add_param_group({"params": [param()], "gamma": 1})
    with pytest.raises(ValueError, match="lr"):
        opt.add_param_group({"params": [param()], "lr": -1})
    with pytest.raises(ValueError, match="legacy"):
        opt.load_state_dict({"state": {"global_step": 2}})


def test_sparse_gradient_rejected_before_any_update():
    p, r = param(), param()
    p.grad = torch.ones_like(p)
    r.grad = torch.ones_like(r).to_sparse()
    opt = CycloAdamW([p, r])
    with pytest.raises(RuntimeError, match="sparse"):
        opt.step(loss=1)
    assert p.item() == 1
    assert opt.diagnostics()["step"] == 0


@pytest.mark.parametrize("gate", ["none", "fixed", "relative", "aligned"])
def test_two_cycle(gate):
    # L=eps=1, lr=4 gives r=1. The two prescribed gradients have equal squares.
    p = param()
    opt = CycloAdamW(
        [p],
        lr=4,
        eps=1,
        betas=(0, 0.5),
        weight_decay=0,
        gate=gate,
        h_dl=2,
        warmup_steps=0,
        track_stats=True,
    )
    for grad, expected in [(1, -1), (-1, 1)]:
        p.grad = torch.full_like(p, grad)
        opt.step(loss=0.5)
        stats = opt.diagnostics()["tensors"][0]
        assert opt.phi == stats["gate"] == 1
        assert stats["action"] == stats["signed_action"] == 0.5
        assert p.item() == expected


@pytest.mark.parametrize("gate", ["relative", "aligned"])
def test_conditional_bias_at_a_stationary_point(gate):
    # Exact enumeration from docs/stationarity.md, not a sampling test.
    mean_grad = mean_direction = mean_gated = 0.0
    for grad, count in [(1, 6), (-2, 9), (3, 4)]:
        p = param()
        opt = CycloAdamW(
            [p], gate=gate, gamma=0, lr=1.5, warmup_steps=1, betas=(0, 0), eps=1, weight_decay=0
        )
        p.grad = torch.full_like(p, 2.0)
        opt.step()
        assert p.item() == pytest.approx(0)
        assert opt.state[p]["action_ema"].item() == pytest.approx(4 / 3)
        p.grad = torch.full_like(p, grad)
        opt.step()
        mean_grad += count * grad / 19
        mean_direction += count * (grad / (abs(grad) + 1)) / 19
        mean_gated += count * (-p.item() / 1.5) / 19
    assert mean_grad == pytest.approx(0)
    assert mean_direction == pytest.approx(0)
    assert mean_gated == pytest.approx(-15 / 152)


@pytest.mark.parametrize("gate", ["none", "fixed", "relative", "aligned"])
def test_diagnostics_do_not_change_updates(gate):
    p, r = param([0, 1]), param([0, 1])
    opts = {"gate": gate, "warmup_steps": 1, "h_dl": 0.2}
    a = CycloAdamW([p], **opts)
    b = CycloAdamW([r], track_stats=True, **opts)
    for grad in ([1, 2], [0, 0], [-1, 1]):
        p.grad = r.grad = param(grad).detach()
        a.step(loss=1)
        b.step(loss=1)
        torch.testing.assert_close(p, r, rtol=0, atol=0)
        torch.testing.assert_close(a.state[p], b.state[r], rtol=0, atol=0)
        assert a.diagnostics()["tensors"] == []
        assert len(b.diagnostics()["tensors"]) == 1


def test_deepcopy_preserves_control_and_discards_diagnostics():
    p = param()
    opt = CycloAdamW([p], track_stats=True, warmup_steps=0)
    p.grad = torch.ones_like(p)
    opt.step(loss=4)
    clone = copy.deepcopy(opt)
    assert clone.track_stats and clone.diagnostics()["tensors"] == []
    r = clone.param_groups[0]["params"][0]
    r.grad = torch.ones_like(r)
    clone.step(loss=1)
    assert clone.phi < 1 and opt.phi == 1
    assert opt.diagnostics()["step"] == 1


def test_invalid_group_after_scheduler_does_not_partially_step():
    p, r = param(), param()
    opt = CycloAdamW([{"params": [p]}, {"params": [r]}])
    p.grad = r.grad = torch.ones_like(p)
    opt.param_groups[1]["lr"] = -1
    with pytest.raises(ValueError, match="lr"):
        opt.step(loss=1)
    assert opt.diagnostics()["step"] == 0 and p.item() == 1
    assert p not in opt.state


@pytest.mark.parametrize("key", ["maximize", "amsgrad", "capturable", "fused"])
def test_unsupported_adamw_group_options_are_not_silently_ignored(key):
    with pytest.raises(ValueError, match=key):
        CycloAdamW([{"params": [param()], key: True}])


@pytest.mark.parametrize("key", ["eps", "h_dl"])
def test_reject_underflowing_denominators(key):
    p = torch.tensor([1.0], dtype=torch.float32)
    opt = CycloAdamW([p], warmup_steps=0, **{key: 1e-60})
    p.grad = torch.zeros_like(p)
    with pytest.raises(ValueError, match=key):
        opt.step(loss=1)
    assert opt.diagnostics()["step"] == 0 and p.item() == 1


def test_invalid_checkpoint_feedback_does_not_replace_state():
    p = param()
    opt = CycloAdamW([p])
    bad = copy.deepcopy(opt.state_dict())
    bad["state"]["cyclo"]["phi"] = 2
    with pytest.raises(ValueError, match="phi"):
        opt.load_state_dict(bad)
    assert opt.phi == 1
