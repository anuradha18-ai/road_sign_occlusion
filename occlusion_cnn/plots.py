"""Matplotlib figures (headless-safe)."""
from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from sklearn.metrics import precision_recall_curve  # noqa: E402

from .occlusion import OCCLUDER_KINDS, OcclusionGenerator  # noqa: E402


def save_occlusion_report(y_true, probs, cm: dict, thresholds: dict, path: Path) -> None:
    """Precision-recall curve with operating points + confusion matrix at the safety threshold."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10, 4))
    precision, recall, _ = precision_recall_curve(y_true, probs)
    ax1.plot(recall, precision, color="tab:blue")
    for name, m in thresholds.items():
        ax1.scatter(m["recall"], m["precision"], s=60, label=f"{name} (thr={m['threshold']:.2f})", zorder=3)
    ax1.set(xlabel="Recall", ylabel="Precision", title="Occlusion detection: PR curve", xlim=(0, 1.02), ylim=(0, 1.02))
    ax1.legend(loc="lower left")
    ax1.grid(alpha=0.3)

    matrix = np.array([[cm["tn"], cm["fp"]], [cm["fn"], cm["tp"]]])
    ax2.imshow(matrix, cmap="Blues")
    for (i, j), v in np.ndenumerate(matrix):
        ax2.text(j, i, str(v), ha="center", va="center", color="white" if v > matrix.max() / 2 else "black")
    ax2.set(xticks=[0, 1], yticks=[0, 1], xticklabels=["clean", "occluded"], yticklabels=["clean", "occluded"],
            xlabel="Predicted", ylabel="Actual", title="Confusion matrix (safety threshold)")
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def save_training_curves(history: list[dict], path: Path) -> None:
    epochs = [h["epoch"] for h in history]
    fig, axes = plt.subplots(1, 3, figsize=(14, 3.8))
    axes[0].plot(epochs, [h["train_loss"] for h in history], label="train")
    axes[0].set(title="Joint loss", xlabel="epoch")
    axes[1].plot(epochs, [h["val_class_accuracy"] for h in history], color="tab:green")
    axes[1].set(title="Val sign accuracy", xlabel="epoch")
    axes[2].plot(epochs, [h["val_occ_precision"] for h in history], label="precision")
    axes[2].plot(epochs, [h["val_occ_recall"] for h in history], label="recall")
    axes[2].set(title="Val occlusion P/R @0.5", xlabel="epoch")
    axes[0].legend(); axes[2].legend()
    for ax in axes:
        ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def save_occlusion_examples(images: np.ndarray, path: Path, per_kind: int = 6, seed: int = 0) -> None:
    """Grid: one row per occluder type, columns alternate clean / occluded."""
    gen, rng = OcclusionGenerator(), np.random.default_rng(seed)

    rows = len(OCCLUDER_KINDS)
    fig, axes = plt.subplots(rows, per_kind * 2, figsize=(per_kind * 1.6, rows * 1.7))
    for r, name in enumerate(OCCLUDER_KINDS):
        for c in range(per_kind):
            clean = images[int(rng.integers(len(images)))]
            occ = gen(clean, rng, kind=r).image
            axes[r, 2 * c].imshow(clean)
            axes[r, 2 * c + 1].imshow(occ)
        axes[r, 0].set_ylabel(name, fontsize=9)
    for ax in axes.ravel():
        ax.set_xticks([]); ax.set_yticks([])
    fig.suptitle("Synthetic occluders (clean | occluded pairs)")
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)
