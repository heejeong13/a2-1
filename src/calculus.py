"""Central differences and gradient vectors on circular contours."""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


def numerical_derivative(function, x, h=1e-5):
    """Approximate f'(x) by (f(x+h) - f(x-h)) / (2h)."""
    if h <= 0:
        raise ValueError("h must be positive")
    return (function(x + h) - function(x - h)) / (2 * h)


def plot_gradient():
    """Draw gradients and tangents at marked points on f(x,y)=x²+y²."""
    grid = np.linspace(-3.5, 3.5, 240)
    x, y = np.meshgrid(grid, grid)
    angles = np.arange(0, 2 * np.pi, np.pi / 4)
    points = 2 * np.column_stack((np.cos(angles), np.sin(angles)))
    gradients = 2 * points
    tangents = np.column_stack((-points[:, 1], points[:, 0])) / 2
    assert np.allclose(np.sum(gradients * tangents, axis=1), 0)
    fig, ax = plt.subplots(figsize=(6, 6), constrained_layout=True)
    contours = ax.contour(x, y, x**2 + y**2, levels=[1, 2, 4, 6, 9], cmap="Blues")
    ax.clabel(contours)
    ax.quiver(*points.T, *gradients.T, angles="xy", scale_units="xy", scale=5,
              color="C1", label="Gradient (scaled)")
    for index, (point, tangent) in enumerate(zip(points, tangents)):
        segment = np.array([point - 0.28 * tangent, point + 0.28 * tangent])
        ax.plot(*segment.T, color="C2", label="Tangent" if index == 0 else None)
    ax.set(xlabel="x", ylabel="y", title="Gradient of f(x, y) = x² + y²", aspect="equal")
    ax.legend(loc="upper right")
    return fig


def main():
    """Validate central differences and save the gradient plot."""
    estimate = numerical_derivative(np.square, 3.0)
    error = abs(estimate - 6.0)
    assert error <= 1e-4
    print(f"f'(3) = {estimate:.10f}, absolute error = {error:.3e}")
    output = Path(__file__).resolve().parents[1] / "outputs"
    output.mkdir(exist_ok=True)
    fig = plot_gradient()
    fig.savefig(output / "gradient.png", dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    main()
