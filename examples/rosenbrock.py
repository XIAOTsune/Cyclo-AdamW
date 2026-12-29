import math

import torch

from cyclo_adamw import CycloAdamW


def rosenbrock(x, y, a=1, b=100):
    return (a - x) ** 2 + b * (y - x**2) ** 2


def run_rosenbrock(optimizer_cls, name="CycloAdamW", steps=2000):
    print(f"\n--- Testing {name} on Rosenbrock Function ---")

    # Starting point: (-1.2, 1.0) is standard hard start
    x = torch.tensor([-1.2], requires_grad=True)
    y = torch.tensor([1.0], requires_grad=True)

    if name == "CycloAdamW":
        optimizer = optimizer_cls([x, y], lr=1e-3, weight_decay=0, h_dl=1e-8, warmup_steps=100)
    else:
        optimizer = optimizer_cls([x, y], lr=1e-3, weight_decay=0)

    history = []

    def closure():
        optimizer.zero_grad()
        loss = rosenbrock(x, y)
        loss.backward()
        return loss

    for i in range(steps):
        loss = optimizer.step(closure)
        history.append(loss.item())

        if i % 200 == 0:
            print(f"Step {i + 1}: pre-update loss = {loss.item():.6f}")

    final_loss = rosenbrock(x, y).item()
    print(f"Final Loss: {final_loss:.8f}")
    print(f"Final Position: ({x.item():.4f}, {y.item():.4f})")

    # Check if close to (1, 1)
    dist = math.sqrt((x.item() - 1) ** 2 + (y.item() - 1) ** 2)
    print(f"Distance to optimum (1, 1): {dist:.6f}")
    return history


if __name__ == "__main__":
    print("Rosenbrock (non-convex)")

    # Test Baseline AdamW
    run_rosenbrock(torch.optim.AdamW, name="AdamW")

    # Test CycloAdamW
    run_rosenbrock(CycloAdamW, name="CycloAdamW")
