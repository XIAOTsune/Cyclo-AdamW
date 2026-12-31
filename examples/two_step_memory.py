"""Two-query minimax responses in whitened coordinates (paper §6, not AdamW).

Inputs are exact (not negated) gradients D^{-1/2} g, outputs are subtracted in
whitened space. Scalar side information is fixed when differentiating a map.
Run with `python examples/two_step_memory.py` from the repository root.
"""

from dataclasses import dataclass
from math import hypot, isclose, isfinite, sqrt

import torch


def paired_weights(strong, weak, cross_bound):
    """Maximize the weighted signal under the paired tangent budget (paper §6.4).

    Return the two coefficients, in descending signal order, and the resulting
    reference strength. Inputs are fixed model predictions, not tensor norms.
    """
    if not 0 <= cross_bound <= 1 or not 0 <= weak <= strong:
        raise ValueError("require cross_bound in [0, 1] and strong >= weak >= 0")
    # For nearly equal signals and cross_bound near one, subtracting
    # cross_bound * strong directly loses most of the significant bits.
    excess = (
        (1 - cross_bound) * strong - (strong - weak)
        if cross_bound > 0.5
        else weak - cross_bound * strong
    )
    if excess <= 0:  # Includes the singular case cross_bound == 1.
        return 1.0, 0.0, strong
    det = (1 - cross_bound) * (1 + cross_bound)
    k = hypot(strong, excess / sqrt(det))
    w_weak = (excess / det) / k
    return strong / k - cross_bound * w_weak, w_weak, k


@dataclass(frozen=True)
class TwoStep:
    initial_gap: float
    strength: float  # prescribed initial norm, not a function of the input
    smoothness: float
    rho: float
    sigma: float
    tolerance: float = 0.0

    def __post_init__(self):
        if not all(isfinite(x) for x in vars(self).values()):
            raise ValueError("parameters must be finite")
        if self.smoothness <= 0 or self.sigma <= 0 or not 0 < self.rho <= 27 / 32:
            raise ValueError("require L, sigma > 0 and 0 < rho <= 27/32")
        if self.tolerance < 0 or self.strength < 0 or self.floor < 0:
            raise ValueError("require tolerance, strength and quadratic floor >= 0")

    def radius(self, gap):
        if not isfinite(gap) or gap < 0:
            raise ValueError("gap must be finite and nonnegative")
        return sqrt(2 * self.rho * (gap + self.tolerance) / self.smoothness)

    @property
    def floor(self):
        return self.initial_gap - self.strength**2 / (2 * self.smoothness)

    @property
    def remaining(self):
        step = (
            self.radius(self.initial_gap)
            * self.strength
            / hypot(self.sigma, self.strength)
        )
        return max(0.0, self.strength / self.smoothness - step)

    def _map(self, z, gap, reference_gap, reference_norm, distance):
        # Scale the WHOLE response by a precomputed constant, never clip by ||z||.
        nominal = (
            self.radius(reference_gap)
            * reference_norm
            / hypot(self.sigma, reference_norm)
        )
        scale = min(1.0, distance / nominal) if nominal else 0.0
        return scale * self.radius(gap) * z / torch.sqrt(self.sigma**2 + z @ z)

    def first(self, x):
        return self._map(
            x,
            self.initial_gap,
            self.initial_gap,
            self.strength,
            self.strength / self.smoothness,
        )

    def second(self, old, current, gap, mode, *, cross_bound=0.0):
        """joint: both charged; fresh / old: only the named input is used and charged.

        replay: use the old direction but charge only the (unused) current input.
        paired: each input has its own RMS budget, with absolute expected
        inner product bounded by cross_bound * sigma**2.
        """
        if not 0 <= cross_bound <= 1 or (mode != "paired" and cross_bound != 0):
            raise ValueError(
                "cross_bound must be in [0, 1] and is only used in paired mode"
            )
        s = self.remaining
        if mode == "replay":
            # A constant map of the current gradient for each fixed history.
            norm = old.norm()
            if norm == 0:
                return torch.zeros_like(old)
            return min(s, self.radius(gap)) * old / norm
        if mode not in ("joint", "fresh", "old", "paired"):
            raise ValueError("mode must be fresh, old, joint, paired or replay")
        if not s:
            return torch.zeros_like(current)
        predicted = self.smoothness * s
        if mode == "fresh":
            z, k = current, predicted
        elif mode == "old":
            z, k = old, self.strength
        else:
            # The joint optimum uses the same weights as paired at zero cross bound.
            w0, w1, k = paired_weights(self.strength, predicted, cross_bound)
            z = w0 * old + w1 * current if w1 else old
        return self._map(z, gap, self.floor + self.smoothness * s**2 / 2, k, s)


def two_steps(problem, oracle, start, mode, *, cross_bound=0.0):
    """Exactly two calls to oracle(point) -> (loss above lower bound, gradient)."""
    gap, old = oracle(start)
    if not (
        isclose(float(old.norm()), problem.strength, rel_tol=1e-6)
        and isclose(gap, problem.initial_gap, rel_tol=1e-6)
    ):
        raise ValueError("initial observation does not match the prescribed problem")
    middle = start - problem.first(old)
    gap, current = oracle(middle)
    return middle - problem.second(old, current, gap, mode, cross_bound=cross_bound)


if __name__ == "__main__":
    problem = TwoStep(initial_gap=4.5, strength=3, smoothness=1, rho=0.25, sigma=4)
    start = torch.tensor([3.0, 0.0], dtype=torch.float64)

    def quadratic(point):
        return float(point @ point) / 2, point

    print("mode         terminal distance    terminal loss")
    for mode, cross in [
        ("fresh", 0),
        ("old", 0),
        ("joint", 0),
        ("paired", 0.5),
        ("paired", 1),
        ("replay", 0),
    ]:
        end = two_steps(problem, quadratic, start, mode, cross_bound=cross)
        label = f"paired({cross})" if mode == "paired" else mode
        # Terminal evaluation is for reporting only, not an input to the policy.
        print(f"{label:<11}  {float(end.norm()):17.10f}  {float(end @ end) / 2:15.10f}")
