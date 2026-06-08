from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def load_loss_file(path: Path) -> np.ndarray:
    """Load a single loss curve from a text file."""
    losses = np.loadtxt(path, dtype=float)
    losses = np.atleast_1d(losses)
    return losses


def build_loss_landscape(loss_curves: list[np.ndarray]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Align curves by minimum length and compute mean/min/max statistics."""
    if not loss_curves:
        raise ValueError("No loss curves were provided.")

    min_len = min(len(curve) for curve in loss_curves)
    aligned = np.array([curve[:min_len] for curve in loss_curves], dtype=float)

    mean_curve = aligned.mean(axis=0)
    min_curve = aligned.min(axis=0)
    max_curve = aligned.max(axis=0)
    return mean_curve, min_curve, max_curve


def plot_group(
    ax: plt.Axes,
    loss_curves: list[np.ndarray],
    title: str,
    color: str,
) -> None:
    """Plot the loss landscape for one group of runs."""
    mean_curve, min_curve, max_curve = build_loss_landscape(loss_curves)
    steps = np.arange(len(mean_curve))

    ax.plot(steps, mean_curve, linewidth=2, color=color, label=title)
    ax.fill_between(steps, min_curve, max_curve, alpha=0.18, color=color, label=f"{title} range")
    ax.set_title(title)
    ax.set_xlabel("Step")
    ax.set_ylabel("Loss")
    ax.grid(True, alpha=0.3)
    ax.legend()


def main() -> None:
    root = Path(__file__).resolve().parent
    log_dir = root / "log"

    bn_files = sorted(log_dir.glob("BN_*.txt"))
    nobn_files = sorted(log_dir.glob("NoBN_*.txt"))

    if len(bn_files) != 4 or len(nobn_files) != 4:
        raise FileNotFoundError(
            f"Expected 4 BN_*.txt and 4 NoBN_*.txt files in {log_dir}, "
            f"but found {len(bn_files)} BN files and {len(nobn_files)} NoBN files."
        )

    bn_curves = [load_loss_file(path) for path in bn_files]
    nobn_curves = [load_loss_file(path) for path in nobn_files]

    fig, ax = plt.subplots(1, 1, figsize=(10, 6))
    plot_group(ax, nobn_curves, "No BatchNorm", color="red")
    plot_group(ax, bn_curves, "BatchNorm", color="blue")

    ax.set_title("Loss Landscape Comparison")
    ax.legend()
    fig.tight_layout()

    output_path = log_dir / "loss_landscape.png"
    fig.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.close(fig)

    print(f"Saved loss landscape figure to: {output_path}")


if __name__ == "__main__":
    main()
