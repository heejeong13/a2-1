"""Visualize linear maps and approximate matrices with SVD."""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


def polygon_area(points):
    """Compute polygon area from ordered (x, y) vertices by the shoelace formula."""
    x, y = np.asarray(points).T
    return 0.5 * abs(x @ np.roll(y, -1) - y @ np.roll(x, -1))


def plot_transformations():
    """Overlay a unit circle and its image, and verify each absolute determinant."""
    theta = np.linspace(0, 2 * np.pi, 400, endpoint=False)
    circle = np.column_stack((np.cos(theta), np.sin(theta)))
    angle = np.pi / 4
    c, s = np.cos(angle), np.sin(angle)
    transforms = {
        "Rotation (45°)": np.array([[c, -s], [s, c]]),
        "Scaling (2, 0.5)": np.diag([2, 0.5]),
        "Shear (k=1)": np.array([[1, 1], [0, 1]]),
    }
    fig, axes = plt.subplots(1, 3, figsize=(12, 4), constrained_layout=True)
    for ax, (name, matrix) in zip(axes, transforms.items()):
        transformed = circle @ matrix.T
        determinant = np.linalg.det(matrix)
        ratio = polygon_area(transformed) / polygon_area(circle)
        error = abs(ratio - abs(determinant)) / abs(determinant)
        assert error <= 0.01
        print(f"{name}: det={determinant:.6f}, area ratio={ratio:.6f}, error={error:.3%}")
        for points, style, label in (
            (circle, "--", "Unit circle"),
            (transformed, "-", "Transformed"),
        ):
            closed = np.vstack((points, points[0]))
            ax.plot(*closed.T, style, label=label)
        ax.scatter(*transformed[0], color="C1", s=20, zorder=3, label="Image of (1, 0)")
        ax.scatter(1, 0, marker="+", color="C0", zorder=3)
        ax.set(title=f"{name}\nDet = {determinant:.2f}, area ratio = {ratio:.2f}",
               xlim=(-2.2, 2.2), ylim=(-2.2, 2.2), aspect="equal")
        ax.grid(alpha=0.25)
    axes[-1].legend(loc="lower center", fontsize=8)
    return fig


def power_iteration(matrix, max_iterations=1000, tolerance=1e-8, seed=42):
    """Estimate the real eigenpair of dominant magnitude using normalized products.

    The initial vector must overlap the dominant eigenspace. A unique dominant
    magnitude is assumed. The Rayleigh quotient retains the eigenvalue's sign.
    """
    matrix = np.asarray(matrix, dtype=float)
    if matrix.ndim != 2 or matrix.shape[0] != matrix.shape[1] or not matrix.size:
        raise ValueError("matrix must be nonempty and square")
    if max_iterations < 1 or tolerance <= 0:
        raise ValueError("max_iterations and tolerance must be positive")
    vector = np.random.default_rng(seed).standard_normal(matrix.shape[0])
    vector /= np.linalg.norm(vector)
    scale = np.linalg.norm(matrix)
    for iteration in range(1, max_iterations + 1):
        product = matrix @ vector
        norm = np.linalg.norm(product)
        if norm == 0:
            if scale == 0:
                return 0.0, vector, iteration
            raise RuntimeError("Iteration reached the null space")
        vector = product / norm
        product = matrix @ vector
        eigenvalue = vector @ product
        if np.linalg.norm(product - eigenvalue * vector) <= tolerance * scale:
            return eigenvalue, vector, iteration
    raise RuntimeError("Power iteration did not converge")


def compress_image(image, k):
    """Store up to k singular triplets of a two-dimensional grayscale image."""
    image = np.asarray(image, dtype=float)
    if image.ndim != 2 or not image.size:
        raise ValueError("image must be a nonempty grayscale matrix")
    if not isinstance(k, (int, np.integer)) or k < 1:
        raise ValueError("k must be a positive integer")
    u, s, vt = np.linalg.svd(image, full_matrices=False)
    return u[:, :k], s[:k], vt[:k]


def reconstruct_image(factors):
    """Reconstruct the image as U_k diag(s_k) V_k^T."""
    u, s, vt = factors
    return (u * s) @ vt


def sample_image():
    """Generate a reproducible 64 by 64 grayscale landscape for the SVD demo."""
    x, y = np.meshgrid(np.linspace(0, 1, 64), np.linspace(0, 1, 64))
    ridge = 0.55 + 0.09 * np.sin(12 * x) + 0.06 * np.sin(27 * x)
    sun = (x - 0.72) ** 2 + (y - 0.25) ** 2 < 0.009
    sky = 0.69 - 0.23 * y + 0.28 * sun
    ground = 0.21 + 0.1 * np.sin(18 * x + 24 * y) * np.cos(11 * y)
    noise = np.random.default_rng(42).normal(0, 0.025, x.shape)
    return np.clip(np.where(y < ridge, sky, ground) + noise, 0, 1)


def plot_image_comparison(image):
    """Compare original and reconstructed images with their reconstruction errors."""
    fig, axes = plt.subplots(1, 4, figsize=(12, 4), constrained_layout=True)
    axes[0].imshow(image, cmap="gray", vmin=0, vmax=1)
    axes[0].set_title("Original (64 × 64)")
    for ax, k in zip(axes[1:], (10, 50, 100)):
        factors = compress_image(image, k)
        result = reconstruct_image(factors)
        entries = sum(factor.size for factor in factors)
        rmse = np.sqrt(np.mean((result - image) ** 2))
        ax.imshow(result, cmap="gray", vmin=0, vmax=1)
        ax.set_title(f"k={k} (used {len(factors[1])})\nRMSE {rmse:.4f}")
        print(f"k={k}: RMSE={rmse:.6f}, stored entries={entries}/{image.size}")
    for ax in axes:
        ax.axis("off")
    return fig


def main():
    """Verify power iteration and save both linear algebra figures."""
    np.random.seed(42)
    output = Path(__file__).resolve().parents[1] / "outputs"
    output.mkdir(exist_ok=True)
    plot_transformations().savefig(output / "matrix_transforms.png", dpi=150)
    matrix = np.array([[4, 1], [1, 3]])
    value, vector, iterations = power_iteration(matrix)
    reference = np.linalg.eig(matrix)[0]
    expected = reference[np.argmax(np.abs(reference))]
    error = abs(value - expected) / abs(expected)
    assert error <= 0.05
    print(f"Power iteration: {value:.8f}, v={vector}, iterations={iterations}")
    print(f"NumPy eig: {expected:.8f}, relative error={error:.3%}")
    plot_image_comparison(sample_image()).savefig(output / "svd_comparison.png", dpi=150)
    plt.close("all")


if __name__ == "__main__":
    main()
