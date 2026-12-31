"""Compare gradient descent and heavy-ball momentum on quadratic objectives."""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


class VanillaGD:
    """Update parameters with w_next = w - lr * gradient."""

    def __init__(self, lr):
        """Set a positive learning rate."""
        if lr <= 0:
            raise ValueError("lr must be positive")
        self.lr = lr

    def step(self, parameters, gradient):
        """Return updated parameters."""
        return parameters - self.lr * gradient


class Momentum(VanillaGD):
    """Accumulate velocity with v_next = beta * v - lr * gradient."""

    def __init__(self, lr, beta=0.9):
        """Set the learning rate and momentum coefficient."""
        super().__init__(lr)
        if not 0 <= beta < 1:
            raise ValueError("beta must be in [0, 1)")
        self.beta = beta
        self.velocity = 0.0

    def step(self, parameters, gradient):
        """Update the velocity and return w_next = w + v_next."""
        self.velocity = self.beta * self.velocity - self.lr * gradient
        return parameters + self.velocity


def trajectory(optimizer, gradient, initial=(5.0, 5.0), iterations=100):
    """Record the initial point and every update using a fresh optimizer."""
    point = np.array(initial, dtype=float)
    path = [point]
    for _ in range(iterations):
        point = optimizer.step(point, gradient(point))
        path.append(point)
    return np.array(path)


def plot_convergence(ax, paths, curvature=1, title=""):
    """Overlay labeled optimization paths on quadratic loss contours."""
    extent = 1.08 * max(np.abs(path).max() for path in paths.values())
    grid = np.linspace(-extent, extent, 300)
    x, y = np.meshgrid(grid, grid)
    levels = np.geomspace(0.04, extent**2 * (1 + curvature) * 0.85, 12)
    ax.contour(x, y, x**2 + curvature * y**2, levels=levels, colors="0.76")
    for label, path in paths.items():
        ax.plot(*path.T, "o--", markersize=3, markevery=max(1, len(path) // 25),
                linewidth=1.25, label=label)
    ax.scatter(0, 0, marker="+", color="black", zorder=4)
    ax.set(title=title, xlabel="x", ylabel="y", aspect="equal",
           xlim=(-extent, extent), ylim=(-extent, extent))
    ax.legend()


def quadratic_paths(curvature, lr):
    """Run both optimizers with the same initial point, step size and budget."""
    def gradient(point):
        """Compute the gradient of x² + curvature*y²."""
        return 2 * point * np.array([1, curvature])

    return {
        "Vanilla GD": trajectory(VanillaGD(lr), gradient),
        "Momentum": trajectory(Momentum(lr), gradient),
    }


def settling_step(path, radius=0.1):
    """Return the first step after which all recorded points stay in the radius."""
    outside = np.flatnonzero(np.linalg.norm(path, axis=1) > radius)
    step = int(outside[-1] + 1) if outside.size else 0
    return step if step < len(path) else None


def main():
    """Verify convergence and save the comparison and stability plots."""
    output = Path(__file__).resolve().parents[1] / "outputs"
    output.mkdir(exist_ok=True)
    circle = quadratic_paths(1, 0.1)
    ellipse = quadratic_paths(10, 0.01)
    assert np.linalg.norm(circle["Vanilla GD"][-1]) <= 0.1
    assert settling_step(ellipse["Momentum"]) is not None
    assert settling_step(ellipse["Vanilla GD"]) is None

    fig, axes = plt.subplots(1, 2, figsize=(12, 6), constrained_layout=True)
    plot_convergence(axes[0], circle, title="x² + y², lr=0.1")
    plot_convergence(axes[1], ellipse, curvature=10, title="x² + 10y², lr=0.01")
    fig.savefig(output / "optimizer_comparison.png", dpi=150)
    for objective, paths in (("Circle", circle), ("Ellipse", ellipse)):
        for name, path in paths.items():
            print(f"{objective}, {name}: final radius={np.linalg.norm(path[-1]):.6g}, "
                  f"settling step={settling_step(path)}")

    def gradient(point):
        """Compute the gradient of x² + y²."""
        return 2 * point

    rates = (0.5, 1.0, 1.1)
    paths = {lr: trajectory(VanillaGD(lr), gradient, iterations=8) for lr in rates}
    radii = {lr: np.linalg.norm(path, axis=1) for lr, path in paths.items()}
    assert radii[0.5][1] == 0
    assert np.allclose(radii[1.0], radii[1.0][0])
    assert np.all(np.diff(radii[1.1]) > 0)
    fig, axes = plt.subplots(1, 2, figsize=(12, 6), constrained_layout=True)
    plot_convergence(axes[0], {f"lr={lr}": path for lr, path in paths.items()},
                     title="Vanilla GD paths on x² + y²")
    for lr, radius in radii.items():
        axes[1].plot(radius, "o--", label=f"lr={lr}")
    axes[1].set(xlabel="Iteration", ylabel="Distance to origin",
                title="Exact step multiplier: 1 − 2lr")
    axes[1].legend()
    fig.savefig(output / "gd_stability.png", dpi=150)
    plt.close("all")


if __name__ == "__main__":
    main()
