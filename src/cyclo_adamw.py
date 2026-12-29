"""Cyclo-AdamW: loss feedback, tensor gates and optional directional response."""

import math
from numbers import Real

import torch
from torch.optim import Optimizer

_GLOBAL_OPTIONS = {
    "gamma",
    "loss_alpha",
    "warmup_steps",
    "phi_bounds",
    "track_stats",
    "response_strength",
    "objective_id",
}


def _number(name, value, *, positive=False, signed=False):
    if not isinstance(value, Real) or isinstance(value, bool) or not math.isfinite(value):
        raise ValueError(f"{name} must be a finite real number")
    if not signed and (value < 0 or (positive and value == 0)):
        raise ValueError(f"{name} must be {'positive' if positive else 'nonnegative'}")


def _decay(name, value):
    _number(name, value)
    if value >= 1:
        raise ValueError(f"{name} must be in [0, 1)")


def _validate_group(group):
    invalid = _GLOBAL_OPTIONS.intersection(group)
    if invalid:
        raise ValueError(f"Global options cannot vary by parameter group: {sorted(invalid)}")
    for option in ("amsgrad", "maximize", "differentiable", "capturable", "fused", "foreach"):
        if group.get(option):
            raise ValueError(f"CycloAdamW does not support {option}=True")
    for key in ("lr", "weight_decay", "h_dl"):
        _number(key, group[key])
    _number("eps", group["eps"], positive=True)
    _number("kappa", group["kappa"], positive=True)
    _decay("action_beta", group["action_beta"])
    betas = group["betas"]
    if not isinstance(betas, (list, tuple)) or len(betas) != 2:
        raise ValueError("betas must be a pair")
    for beta in betas:
        _decay("betas", beta)
    if group["gate"] not in ("none", "fixed", "relative", "aligned"):
        raise ValueError("gate must be 'none', 'fixed', 'relative' or 'aligned'")


def _validate_feedback(gamma, loss_alpha, warmup_steps, phi_bounds):
    _number("gamma", gamma)
    _decay("loss_alpha", loss_alpha)
    if type(warmup_steps) is not int or warmup_steps < 0:
        raise ValueError("warmup_steps must be a nonnegative integer")
    if not isinstance(phi_bounds, (list, tuple)) or len(phi_bounds) != 2:
        raise ValueError("phi_bounds must be a pair")
    for bound in phi_bounds:
        _number("phi_bounds", bound, positive=True)
    if not phi_bounds[0] <= 1 <= phi_bounds[1]:
        raise ValueError("phi_bounds must contain 1")


def _loss_value(loss, *, signed=False):
    if isinstance(loss, torch.Tensor):
        if loss.numel() != 1:
            raise ValueError("loss must contain exactly one value")
        loss = loss.detach().item()
    _number("loss", loss, signed=signed)
    return float(loss)


def _validate_id(value):
    if type(value) is not int or value < 0:
        raise ValueError("objective_id must be a nonnegative integer or None")


def _validate_response(control, state):
    _decay("response_strength", control.get("response_strength"))
    record = control.get("response")
    if record is not None:
        if not isinstance(record, dict):
            raise ValueError("Invalid checkpoint response")
        _validate_id(record.get("objective_id"))
        _number("response loss", record.get("loss"), signed=control["gamma"] == 0)
        _number("predicted", record.get("predicted"), signed=True)
        _number("absolute_work", record.get("absolute_work"))
        _number("precision", record.get("precision"), positive=True)
    for key, entry in state.items():
        if key != "cyclo" and "response_grad" in entry:
            grad = entry["response_grad"]
            if (
                record is None
                or not isinstance(grad, torch.Tensor)
                or grad.shape != entry["exp_avg"].shape
            ):
                raise ValueError("Invalid checkpoint response_grad")


def _loss_precision(loss):
    if isinstance(loss, torch.Tensor) and loss.is_floating_point():
        return torch.finfo(loss.dtype).eps
    return math.ulp(1.0)


def _response(control, objective_id, loss, precision, warmup):
    """Score the previous *completed* move, never the one about to be made."""
    previous = control["response"]
    stats = {"status": "first", "predicted": None, "actual": None, "damping": 0.0}
    if previous is None:
        return stats
    if previous["objective_id"] != objective_id:
        stats["status"] = "changed"
        return stats
    predicted = previous["predicted"]
    actual = previous["loss"] - loss
    stats.update(predicted=predicted, actual=actual)
    scale = max(abs(previous["loss"]), abs(loss), previous["absolute_work"])
    floor = 32 * max(precision, previous["precision"]) * scale
    if not math.isfinite(actual) or predicted <= floor:
        stats["status"] = "unreliable"
    elif warmup:
        stats["status"] = "warmup"
    else:
        stats["status"] = "matched"
        shortfall = 1 - min(1.0, max(0.0, actual / predicted))
        stats["damping"] = control["response_strength"] * shortfall
    return stats


def _steer(direction, denom, change, damping):
    """One-sided rank-one contraction in the Adam metric; the step is -direction."""
    # Normalization cancels in the projection, but avoids squaring tiny gradients.
    scale = change.abs().amax()
    y = change.div_(scale.masked_fill(scale == 0, 1)).nan_to_num_(nan=0.0)
    normal = y / denom
    norm_sq = (y * normal).sum()
    approach = -(y * direction).sum()
    apply = (norm_sq > 0) & (approach > 0) & torch.isfinite(norm_sq) & torch.isfinite(approach)
    fraction = apply.to(direction.dtype) * damping
    coefficient = fraction * approach.masked_fill(~apply, 0) / norm_sq.masked_fill(~apply, 1)
    # A finite score need not give a representable correction. Skip this entire
    # tensor on overflow rather than returning a partially steered direction.
    candidate = direction.addcmul(normal, coefficient)
    valid = torch.isfinite(candidate).all()
    return torch.where(valid, candidate, direction), fraction.masked_fill(~valid, 0)


def _advance(control, loss):
    """Advance the shared loss clock once, not once per parameter group."""
    control["step"] += 1
    if control["gamma"] == 0:
        return

    old = control["loss_ema"]
    alpha = control["loss_alpha"]
    ema = loss if old is None else alpha * old + (1 - alpha) * loss
    control["loss_ema"] = ema
    if control["step"] < control["warmup_steps"]:
        return
    if control["reference"] is None:
        # Do not introduce an absolute loss floor when warmup ends at zero.
        if ema > 0:
            control["reference"] = ema
        return

    lo, hi = control["phi_bounds"]
    if ema == 0:
        control["phi"] = lo
    else:
        # Clamp in log space so large ratios/exponents cannot overflow pow().
        log_phi = control["gamma"] * (math.log(ema) - math.log(control["reference"]))
        control["phi"] = hi if log_phi >= math.log(hi) else max(lo, math.exp(log_phi))


def _action_bound(group, state, action):
    """Use the previous baseline for this decision, then include this sample."""
    previous = state.get("action_ema")
    if previous is None:
        state["action_ema"] = action.clone()
        return action
    bound = torch.maximum(action, previous * group["kappa"])
    previous.lerp_(action, 1 - group["action_beta"])
    return bound


def _update_tensor(p, group, state, eta, warmup, track_stats, damping):
    """Update one active tensor, returning only scalar diagnostics on request."""
    grad = p.grad
    if not state:
        state.update(step=0, exp_avg=torch.zeros_like(p), exp_avg_sq=torch.zeros_like(p))
    state["step"] += 1
    t = state["step"]
    beta1, beta2 = group["betas"]
    lr = group["lr"]
    if group["weight_decay"]:
        p.mul_(1 - lr * group["weight_decay"])

    m, v = state["exp_avg"], state["exp_avg_sq"]
    m.lerp_(grad, 1 - beta1)
    v.mul_(beta2).addcmul_(grad, grad, value=1 - beta2)
    correction = 1 - beta1**t
    denom = v.sqrt().div_(math.sqrt(1 - beta2**t)).add_(group["eps"])

    mode = group["gate"]
    adaptive = mode in ("relative", "aligned")
    fixed = mode == "fixed" and group["h_dl"] > 0 and not warmup
    steer = damping > 0 and "response_grad" in state
    if warmup or not (adaptive or fixed or steer):
        # Keep the same arithmetic even when diagnostics are enabled.
        p.addcdiv_(m, denom, value=-eta / correction)
        if not (adaptive or track_stats):
            return None

    applied = None
    if steer:
        direction, applied = _steer(
            (m / denom).div_(correction), denom, grad - state["response_grad"], damping
        )
    else:
        direction = torch.div(m, denom, out=denom).div_(correction)
    if not (adaptive or fixed or track_stats):
        # The non-steered fast path returned above; no gate needs work here.
        p.add_(direction, alpha=-eta)
        return None
    work = grad * direction
    signed = work.mean() if mode == "aligned" or track_stats else None
    action = work.abs_().mean()
    q = None
    if adaptive:
        bound = _action_bound(group, state, action)
        if not warmup:
            # If bound is zero so is the numerator. Avoid a scale-dependent floor.
            numerator = signed.clamp_min(0) if mode == "aligned" else action
            q = (numerator / bound.masked_fill(bound == 0, 1)).clamp_max_(1)
    elif fixed:
        q = (action * eta / group["h_dl"]).clamp_max_(1)
    if q is not None:
        p.addcmul_(direction, q, value=-eta)
    elif steer:
        p.add_(direction, alpha=-eta)
    if track_stats:
        return action, signed, q, applied
    return None


class CycloAdamW(Optimizer):
    """AdamW with bounded loss feedback and an optional per-tensor gate.

    Use ``loss.backward(); opt.step(loss=loss)`` or supply a closure that
    computes gradients and returns the loss. ``gamma=0`` allows plain step()
    without an objective ID.
    Loss must be finite and nonnegative when feedback is enabled. Parameters
    and gradients must be real dense float32/float64 tensors.

    Global options: ``warmup_steps`` AdamW updates, ``loss_alpha`` EMA decay,
    ``gamma`` loss exponent, ``phi_bounds`` clipping interval, ``track_stats``
    to record per-tensor diagnostics. The reference is the first positive EMA
    at or after the last warmup step. Weight decay always uses the base LR.

    Group options: standard AdamW lr, betas, eps (>0), weight_decay; ``gate``
    is 'fixed' (threshold h_dl), 'relative' (kappa times historical work),
    'aligned' (relative with signed work), or 'none'. ``action_beta`` controls
    the EMA of absolute work for relative and aligned gates. See the design
    note for the equations and assumptions.

    Optional: pass the same nonnegative integer ``objective_id`` to consecutive
    steps ONLY for evaluations of the same deterministic objective. This enables
    a one-step-delayed directional correction, capped by ``response_strength``
    in [0, 1). A positive strength and an ID require a loss even if gamma=0.
    Omitting the ID on an active update breaks the chain.
    """

    def __init__(
        self,
        params,
        lr=1e-3,
        betas=(0.9, 0.999),
        eps=1e-8,
        weight_decay=1e-2,
        h_dl=1e-8,
        loss_alpha=0.9,
        warmup_steps=500,
        *,
        gamma=0.5,
        phi_bounds=(0.1, 1.2),
        gate="fixed",
        kappa=1.0,
        action_beta=0.9,
        track_stats=False,
        response_strength=0.5,
    ):
        _validate_feedback(gamma, loss_alpha, warmup_steps, phi_bounds)
        _decay("response_strength", response_strength)
        if not isinstance(track_stats, bool):
            raise TypeError("track_stats must be a bool")

        defaults = {
            "lr": lr,
            "betas": betas,
            "eps": eps,
            "weight_decay": weight_decay,
            "h_dl": h_dl,
            "gate": gate,
            "kappa": kappa,
            "action_beta": action_beta,
        }
        _validate_group(defaults)
        super().__init__(params, defaults)
        self.state["cyclo"] = {
            "version": 2,
            "response_strength": response_strength,
            "response": None,
            "step": 0,
            "loss_ema": None,
            "reference": None,
            "phi": 1.0,
            "loss_alpha": loss_alpha,
            "warmup_steps": warmup_steps,
            "gamma": gamma,
            "phi_bounds": tuple(phi_bounds),
        }
        self.track_stats = track_stats
        self._response_stats = None
        self._stats = []

    def add_param_group(self, param_group):
        _validate_group({**self.defaults, **param_group})
        super().add_param_group(param_group)

    def __getstate__(self):
        return {
            **super().__getstate__(),
            "track_stats": self.track_stats,
            "_stats": [],
            "_response_stats": None,
        }

    def load_state_dict(self, state_dict):
        control = state_dict["state"].get("cyclo", {})
        if control.get("version") == 1:
            # 2.1 has no paired observation; retain the constructor's new option.
            control = dict(
                control,
                version=2,
                response_strength=self.state["cyclo"]["response_strength"],
                response=None,
            )
            state_dict = {**state_dict, "state": {**state_dict["state"], "cyclo": control}}
        if control.get("version") != 2:
            raise ValueError(
                "Expected a CycloAdamW 2.1 or 2.2 checkpoint, not a legacy optimizer state"
            )
        _validate_response(control, state_dict["state"])
        _validate_feedback(
            control["gamma"], control["loss_alpha"], control["warmup_steps"], control["phi_bounds"]
        )
        if type(control["step"]) is not int or control["step"] < 0:
            raise ValueError("Invalid checkpoint step")
        _number("phi", control["phi"], positive=True)
        if not control["phi_bounds"][0] <= control["phi"] <= control["phi_bounds"][1]:
            raise ValueError("Checkpoint phi outside phi_bounds")
        if control["reference"] is not None:
            _number("reference", control["reference"], positive=True)
        if control["loss_ema"] is not None:
            _number("loss_ema", control["loss_ema"])
        for group in state_dict["param_groups"]:
            _validate_group(group)
        super().load_state_dict(state_dict)
        # PyTorch leaves state not associated with a parameter as-is.
        loaded = self.state["cyclo"].copy()
        loaded["response"] = loaded["response"].copy() if loaded.get("response") else None
        self.state["cyclo"] = loaded
        self._stats = []
        self._response_stats = None

    @property
    def phi(self):
        """Last shared step multiplier, before tensor gating."""
        return self.state["cyclo"]["phi"]

    def diagnostics(self):
        """Return the last update's scalars. Reading tracked tensors can sync CUDA."""
        control = self.state["cyclo"]
        result = {k: control[k] for k in ("step", "loss_ema", "reference", "phi")}
        tensors = []
        for group, index, eta, action, signed, gate, applied in self._stats:
            q = 1.0 if gate is None else gate.item()
            tensors.append(
                {
                    "group": group,
                    "index": index,
                    "action": action.item(),
                    "signed_action": signed.item(),
                    "gate": q,
                    "effective_lr": eta * q,
                }
            )
            if self._response_stats is not None:
                tensors[-1]["damping"] = 0.0 if applied is None else applied.item()
        if self._response_stats is not None:
            result["response"] = self._response_stats.copy()
        result["tensors"] = tensors
        return result

    @torch.no_grad()
    def step(self, closure=None, *, loss=None, objective_id=None):
        """Use existing gradients or one closure. An ID certifies comparable losses and gradients."""
        if objective_id is not None:
            _validate_id(objective_id)
        if closure is not None:
            if loss is not None:
                raise ValueError("Pass either closure or loss, not both")
            if not callable(closure):
                raise TypeError("Use step(loss=loss) for a precomputed loss")
            with torch.enable_grad():
                loss = closure()

        control = self.state["cyclo"]
        value = None
        observe = objective_id is not None and control["response_strength"] > 0
        if control["gamma"] != 0 or observe:
            if loss is None:
                raise ValueError("Feedback requires step(loss=loss) or a closure returning loss")
            value = _loss_value(loss, signed=control["gamma"] == 0)

        # Check the entire update before modifying the clock, moments or weights.
        active = []
        precision = _loss_precision(loss) if observe else None
        for gi, group in enumerate(self.param_groups):
            # Groups are mutable (e.g. learning rate schedulers).
            _validate_group(group)
            for pi, p in enumerate(group["params"]):
                if p.grad is None or not p.numel():
                    continue
                if p.grad.layout != torch.strided or p.layout != torch.strided:
                    raise RuntimeError("CycloAdamW does not support sparse tensors")
                if p.dtype not in (torch.float32, torch.float64):
                    raise RuntimeError("CycloAdamW requires float32 or float64 parameters")
                finfo = torch.finfo(p.dtype)
                if observe:
                    precision = max(precision, finfo.eps)
                tiny = finfo.tiny
                if group["eps"] < tiny or (group["gate"] == "fixed" and 0 < group["h_dl"] < tiny):
                    raise ValueError(
                        f"eps and nonzero fixed h_dl must be at least {tiny} for {p.dtype}"
                    )
                active.append((gi, pi, group, p))
        if not active:
            return loss

        _advance(control, value)
        warmup = control["step"] <= control["warmup_steps"]
        self._stats = []
        self._response_stats = None
        damping = 0.0
        if control["response"] is not None:
            # A skipped tensor cannot supply a secant across nonadjacent updates.
            for group in self.param_groups:
                for p in group["params"]:
                    if not observe or p.grad is None or not p.numel():
                        self.state.get(p, {}).pop("response_grad", None)
        if observe:
            self._response_stats = _response(control, objective_id, value, precision, warmup)
            damping = self._response_stats["damping"]
            totals = {}
        control["response"] = None
        for gi, pi, group, p in active:
            eta = group["lr"] * control["phi"]
            state = self.state[p]
            if observe:
                before = p.clone()
            stats = _update_tensor(p, group, state, eta, warmup, self.track_stats, damping)
            if stats is not None:
                self._stats.append((gi, pi, eta, *stats))
            if observe:
                # Include gates, decay and rounding. No extra forward/backward pass.
                work = before.sub_(p).mul_(p.grad)
                pair = torch.stack((work.sum(), work.abs_().sum()))
                del work, before
                totals[p.device] = totals[p.device] + pair if p.device in totals else pair
                state["response_grad"] = p.grad.detach().clone()
        if observe:
            predicted, absolute = map(sum, zip(*(pair.tolist() for pair in totals.values())))
            if math.isfinite(predicted) and math.isfinite(absolute):
                control["response"] = {
                    "objective_id": objective_id,
                    "loss": value,
                    "predicted": predicted,
                    "absolute_work": absolute,
                    "precision": precision,
                }
            else:
                # Do not carry an overflowed observation into the next step/checkpoint.
                for _, _, _, p in active:
                    self.state[p].pop("response_grad")
        return loss
