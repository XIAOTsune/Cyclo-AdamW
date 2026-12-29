"""Cyclo-AdamW: loss feedback and tensor-wise action gating."""

import math
from numbers import Real

import torch
from torch.optim import Optimizer

_GLOBAL_OPTIONS = {"gamma", "loss_alpha", "warmup_steps", "phi_bounds", "track_stats"}


def _number(name, value, *, positive=False):
    if not isinstance(value, Real) or isinstance(value, bool) or not math.isfinite(value):
        raise ValueError(f"{name} must be a finite real number")
    if value < 0 or (positive and value == 0):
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


def _loss_value(loss):
    if isinstance(loss, torch.Tensor):
        if loss.numel() != 1:
            raise ValueError("loss must contain exactly one value")
        loss = loss.detach().item()
    _number("loss", loss)
    return float(loss)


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


def _update_tensor(p, group, state, eta, warmup, track_stats):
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
    if warmup or not (adaptive or fixed):
        # Keep the same arithmetic even when diagnostics are enabled.
        p.addcdiv_(m, denom, value=-eta / correction)
        if not (adaptive or track_stats):
            return None

    direction = torch.div(m, denom, out=denom).div_(correction)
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
    if track_stats:
        return action, signed, q
    return None


class CycloAdamW(Optimizer):
    """AdamW with bounded loss feedback and an optional per-tensor gate.

    Use ``loss.backward(); opt.step(loss=loss)`` or supply a closure that
    computes gradients and returns the loss. ``gamma=0`` allows plain step().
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
    ):
        _validate_feedback(gamma, loss_alpha, warmup_steps, phi_bounds)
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
            "version": 1,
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
        self._stats = []

    def add_param_group(self, param_group):
        _validate_group({**self.defaults, **param_group})
        super().add_param_group(param_group)

    def __getstate__(self):
        return {**super().__getstate__(), "track_stats": self.track_stats, "_stats": []}

    def load_state_dict(self, state_dict):
        control = state_dict["state"].get("cyclo", {})
        if control.get("version") != 1:
            raise ValueError("Expected a CycloAdamW 2.1 checkpoint, not a legacy optimizer state")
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
        self.state["cyclo"] = self.state["cyclo"].copy()
        self._stats = []

    @property
    def phi(self):
        """Last shared step multiplier, before tensor gating."""
        return self.state["cyclo"]["phi"]

    def diagnostics(self):
        """Return the last update's scalars. Reading tracked tensors can sync CUDA."""
        control = self.state["cyclo"]
        result = {k: control[k] for k in ("step", "loss_ema", "reference", "phi")}
        tensors = []
        for group, index, eta, action, signed, gate in self._stats:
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
        result["tensors"] = tensors
        return result

    @torch.no_grad()
    def step(self, closure=None, *, loss=None):
        """Use existing gradients or invoke one closure. Return the original loss."""
        if closure is not None:
            if loss is not None:
                raise ValueError("Pass either closure or loss, not both")
            if not callable(closure):
                raise TypeError("Use step(loss=loss) for a precomputed loss")
            with torch.enable_grad():
                loss = closure()

        control = self.state["cyclo"]
        value = None
        if control["gamma"] != 0:
            if loss is None:
                raise ValueError(
                    "Loss feedback requires step(loss=loss) or a closure returning loss"
                )
            value = _loss_value(loss)

        # Check the entire update before modifying the clock, moments or weights.
        active = []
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
                tiny = torch.finfo(p.dtype).tiny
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
        for gi, pi, group, p in active:
            eta = group["lr"] * control["phi"]
            stats = _update_tensor(p, group, self.state[p], eta, warmup, self.track_stats)
            if stats is not None:
                self._stats.append((gi, pi, eta, *stats))
        return loss
