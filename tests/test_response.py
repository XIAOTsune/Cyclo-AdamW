"""Algebraic checks of the optional, lagged response. No training or sampling."""

import copy
import io
import math

import pytest
import torch

from cyclo_adamw import CycloAdamW, _steer


def setup(**overrides):
    p = torch.zeros(2, dtype=torch.float64, requires_grad=True)
    opts = {
        "lr": 1,
        "eps": 1,
        "weight_decay": 0,
        "betas": (0, 0),
        "gamma": 0,
        "gate": "none",
        "warmup_steps": 0,
        "track_stats": True,
    }
    return p, CycloAdamW([p], **{**opts, **overrides})


def observe(opt, p, grad, loss, objective_id=0):
    p.grad = p.new_tensor(grad)
    opt.step(loss=loss, objective_id=objective_id)
    return opt.diagnostics()


@pytest.mark.parametrize(
    "gate,q", [("none", 1), ("fixed", 41 / 88), ("relative", 41 / 121), ("aligned", 41 / 121)]
)
def test_hand_calculated_turn_before_gate(gate, q):
    # f=4-3x-y+4x^2/3. At (3/4,1/2) the decrease fell short by 3/4.
    p, opt = setup(gate=gate, h_dl=1)
    first = observe(opt, p, [-3, -1], 4)
    assert first["response"]["status"] == "first"
    start = p.new_tensor([3 / 4, 1 / 2])
    torch.testing.assert_close(p, start)
    p.grad.zero_()  # history must not alias .grad
    stats = observe(opt, p, [-1, -1], 2)
    assert stats["response"] == {
        "status": "matched",
        "predicted": 11 / 4,
        "actual": 2,
        "damping": pytest.approx(3 / 22),
    }
    tensor = stats["tensors"][0]
    assert tensor["damping"] == pytest.approx(3 / 22)
    assert tensor["action"] == tensor["signed_action"] == pytest.approx(41 / 88)
    assert tensor["gate"] == pytest.approx(q)
    torch.testing.assert_close(p - start, q * p.new_tensor([19 / 44, 1 / 2]))
    torch.testing.assert_close(opt.state[p]["exp_avg"], p.grad)
    assert opt.state["cyclo"]["response"]["predicted"] == pytest.approx(q * 41 / 44)


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
@pytest.mark.parametrize("change", [[2.0, 1.0], [2e-28, 1e-28], [-2.0, -1.0], [0.0, 0.0]])
def test_one_sided_projection_in_adam_metric(dtype, change):
    # Check against the dense matrix, NOT a Euclidean projection.
    d = torch.tensor([-2.0, 1.0], dtype=dtype)
    denom = d.new_tensor([2.0, 7.0])
    m = denom * d
    z, a = _steer(d.clone(), denom, d.new_tensor(change), 0.75)
    if change[0] > 0:
        y = d.new_tensor([2.0, 1.0])
        w = y / denom
        inverse = torch.diag(denom.reciprocal()) - 0.75 * torch.outer(w, w) / (y @ w)
        torch.testing.assert_close(z, inverse @ m)
        torch.testing.assert_close(y @ z, 0.25 * (y @ d))
        assert a == 0.75
    else:
        assert a == 0
        torch.testing.assert_close(z, d)
    assert m @ z >= (z * denom) @ z - 1e-5
    assert (z * denom) @ z <= (d * denom) @ d + 1e-5


@pytest.mark.parametrize("loss,expected", [(1, 0), (1.25, 0), (4, 0.5), (5, 0.5)])
def test_bounded_response_uses_raw_loss_not_ema(loss, expected):
    p, opt = setup(gamma=0.5, loss_alpha=0.99)
    observe(opt, p, [-3, -1], 4)
    stats = observe(opt, p, [-1, -1], loss)
    assert stats["response"]["actual"] == 4 - loss
    assert stats["tensors"][0]["damping"] == expected


def test_prediction_uses_actual_displacement_with_decay_and_all_groups():
    p, opt = setup(weight_decay=0.25)
    r = torch.tensor(2.0, dtype=p.dtype)
    opt.add_param_group({"params": [r], "lr": 0.5, "weight_decay": 0})
    with torch.no_grad():
        p.fill_(1)
    r.grad = r.new_tensor(1.0)
    observe(opt, p, [-3, -1], 4)
    # p moves (1/2, 1/4) including decay; r moves -1/4, P=2, not 3.
    stats = observe(opt, p, [-1, -1], 3)
    assert stats["response"]["predicted"] == pytest.approx(2)
    assert stats["tensors"][0]["damping"] == pytest.approx(0.25)
    assert stats["tensors"][1]["damping"] == 0  # unchanged gradient


@pytest.mark.parametrize("lr,loss", [(0, 1), (1, 1e18)])
def test_zero_or_unresolved_predicted_work(lr, loss):
    p, opt = setup(lr=lr)
    observe(opt, p, [-3, -1], loss)
    assert observe(opt, p, [-1, -1], loss)["response"]["status"] == "unreliable"


def test_negative_prediction_is_not_a_measure_of_resistance():
    p, opt = setup(weight_decay=1)
    with torch.no_grad():
        p.fill_(2)
    observe(opt, p, [-3, -1], 1)
    info = observe(opt, p, [-1, -1], 1)["response"]
    assert info["predicted"] < 0 and info["damping"] == 0


def test_changed_or_missing_id_does_not_compare_batches_and_drops_history():
    p, opt = setup()
    observe(opt, p, [-3, -1], 4)
    info = observe(opt, p, [-1, -1], 2, 1)["response"]
    assert info["status"] == "changed" and info["actual"] is None
    torch.testing.assert_close(p, p.new_tensor([1.25, 1]))
    assert "response" not in observe(opt, p, [-3, -1], None, None)
    assert opt.state["cyclo"]["response"] is None
    assert "response_grad" not in opt.state[p]
    assert observe(opt, p, [-1, -1], 2, 1)["response"]["status"] == "first"


def test_missing_gradient_invalidates_only_that_tensor():
    p, opt = setup()
    r = torch.zeros_like(p)
    opt.add_param_group({"params": [r]})
    r.grad = r.new_tensor([-3, -1])
    observe(opt, p, [-3, -1], 4)
    r.grad = p.grad = None
    opt.step(loss=9, objective_id=6)  # no actual update: neither advance nor invalidate
    assert "response_grad" in opt.state[r]
    assert observe(opt, p, [-2, -1], 4)["response"]["status"] == "matched"
    assert "response_grad" not in opt.state[r]
    r.grad = r.new_tensor([-1, -1])
    stats = observe(opt, p, [-1, -1], 4)
    assert [t["damping"] for t in stats["tensors"]] == [0.5, 0]


def test_warmup_records_but_does_not_steer_and_closure_runs_once():
    p, opt = setup(warmup_steps=2)
    calls = []

    def closure():
        calls.append(True)
        opt.zero_grad()
        x, y = p
        value = 4 - 3 * x - y + 4 * x.square() / 3
        value.backward()
        return value

    opt.step(closure, objective_id=0)
    assert opt.step(closure, objective_id=0).item() == pytest.approx(2)
    assert len(calls) == 2
    assert opt.diagnostics()["response"]["status"] == "warmup"
    torch.testing.assert_close(p, p.new_tensor([1.25, 1]))
    assert observe(opt, p, [-0.5, -1], 2)["tensors"][0]["damping"] == 0.5


def test_checkpoint_continues_pair_and_legacy_starts_unpaired():
    p, opt = setup(response_strength=0.75, track_stats=False)
    observe(opt, p, [-3, -1], 4)
    buf = io.BytesIO()
    torch.save(opt.state_dict(), buf)
    buf.seek(0)
    r, copy_opt = setup()
    copy_opt.load_state_dict(torch.load(buf, weights_only=True))
    with torch.no_grad():
        r.copy_(p)
    assert "response" not in copy_opt.diagnostics()
    for learner, t in [(opt, p), (copy_opt, r)]:
        info = observe(learner, t, [-1, -1], 2)
        assert info["response"]["damping"] == pytest.approx(9 / 44)
    torch.testing.assert_close(p, r, rtol=0, atol=0)
    torch.testing.assert_close(opt.state[p], copy_opt.state[r])
    legacy = copy.deepcopy(opt.state_dict())
    c = legacy["state"]["cyclo"]
    c["version"] = 1
    del c["response"], c["response_strength"], legacy["state"][0]["response_grad"]
    copy_opt.load_state_dict(legacy)
    assert observe(copy_opt, r, [-1, -1], 1)["response"]["status"] == "first"
    assert c["version"] == 1


def test_joint_scaling_and_shifting_with_gamma_zero():
    p, a = setup()
    r, b = setup(eps=10)
    for grad, loss in [([-3, -1], 4), ([-1, -1], 2)]:
        observe(a, p, grad, loss)
        observe(b, r, [10 * x for x in grad], 10 * loss - 100)
    torch.testing.assert_close(p, r)
    assert a.diagnostics()["response"]["damping"] == b.diagnostics()["response"]["damping"]


def test_disabled_response_needs_no_loss_or_storage():
    p, opt = setup(response_strength=0)
    stats = observe(opt, p, [-3, -1], None)
    assert "response" not in stats and "response_grad" not in opt.state[p]


def test_response_validation_precedes_mutation():
    p, opt = setup()
    for bad in [-1, math.nan, 1, True]:
        with pytest.raises(ValueError, match="response_strength"):
            setup(response_strength=bad)
    for bad in [-1, True, "batch"]:
        with pytest.raises(ValueError, match="objective_id"):
            observe(opt, p, [-3, -1], 4, bad)
    with pytest.raises(ValueError, match="loss"):
        observe(opt, p, [-3, -1], None)
    assert opt.diagnostics()["step"] == 0
    observe(opt, p, [-3, -1], 4)
    state = copy.deepcopy(opt.state_dict())
    state["state"]["cyclo"]["response"]["predicted"] = math.nan
    with pytest.raises(ValueError, match="predicted"):
        opt.load_state_dict(state)
    assert opt.state["cyclo"]["response"]["predicted"] == 11 / 4


@pytest.mark.parametrize("c,better", [(0.1, True), (1.0, False)])
def test_invisible_transverse_curvature_reverses_benefit(c, better):
    # Both quadratics give identical loss AND gradient everywhere on 2x=3y.
    # Only the two observed endpoints and algebraic candidate values are needed.
    def f(point):
        x, y = point.unbind()
        return 4 - 3 * x - y + 4 * x**2 / 3 + c * (2 * x - 3 * y) ** 2 / 2

    p, opt = setup(track_stats=False)
    for loss, grad in [(4, [-3, -1]), (2, [-1, -1])]:
        value = f(p)
        (g,) = torch.autograd.grad(value, p)
        assert value.item() == pytest.approx(loss)
        torch.testing.assert_close(g, p.new_tensor(grad))
        p.grad = g
        opt.step(loss=value, objective_id=0)
    torch.testing.assert_close(p, p.new_tensor([13 / 11, 1]))
    difference = (f(p) - f(p.new_tensor([5 / 4, 1]))).item()
    assert difference == pytest.approx((75 * c - 16) / 968)
    assert (difference < 0) is better


def test_response_does_not_break_overshoot_cycle():
    # On x^2/2, x flips sign. A shortfall is real, but -d points away from y.
    p, opt = setup(lr=4, gamma=0.5, gate="aligned")
    with torch.no_grad():
        p[0] = 1
    observe(opt, p, [1, 0], 0.5)
    assert p[0].item() == -1
    info = observe(opt, p, [-1, 0], 0.5)
    assert info["response"]["damping"] == 0.5
    assert info["tensors"][0]["damping"] == 0
    assert p[0].item() == 1


def test_nonfinite_projection_falls_back_for_entire_tensor():
    d = torch.tensor([-1e30, 0.0], dtype=torch.float32)
    z, fraction = _steer(d.clone(), d.new_tensor([1e20, 2.0]), d.new_tensor([1, 0]), 0.5)
    torch.testing.assert_close(z, d)
    assert fraction == 0


def test_unresolved_prediction_uses_precision_of_newly_active_parameters():
    p, opt = setup()
    r = torch.zeros(1, dtype=torch.float32)
    opt.add_param_group({"params": [r]})
    observe(opt, p, [-3, -1], 1e6)
    assert opt.state["cyclo"]["response"]["precision"] == torch.finfo(torch.float64).eps
    r.grad = torch.zeros_like(r)
    # The float32 floor is now ~3.81, larger than the float64 prediction of 2.75.
    stats = observe(opt, p, [-1, -1], 1e6 - 2)
    assert stats["response"]["status"] == "unreliable"
    torch.testing.assert_close(p, p.new_tensor([1.25, 1]))


@pytest.mark.parametrize("gate", ["none", "fixed", "relative", "aligned"])
def test_omitting_id_keeps_the_disabled_update_and_no_gradient_history(gate):
    p, enabled = setup(gate=gate, gamma=0.5, warmup_steps=1, h_dl=1)
    r, disabled = setup(gate=gate, gamma=0.5, warmup_steps=1, h_dl=1, response_strength=0)
    for grad, loss in [([-3, -1], 4), ([-1, -1], 2), ([1, 2], 1)]:
        stats = observe(enabled, p, grad, loss, None)
        assert stats == observe(disabled, r, grad, loss, None)
        assert "response_grad" not in enabled.state[p]
        assert enabled.state["cyclo"]["response"] is None
        torch.testing.assert_close(p, r, rtol=0, atol=0)
        torch.testing.assert_close(enabled.state[p], disabled.state[r], rtol=0, atol=0)
