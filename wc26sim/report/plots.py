"""Curva de calibración (reliability plot) del test final."""
from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from wc26sim.config import OUTPUT_DIR


def reliability_plot(
    probs: np.ndarray,
    outcomes: np.ndarray,
    path: Path | None = None,
    n_bins: int = 8,
    title: str = "Calibración — test final (WC2022 + Euro2024)",
) -> Path:
    """Agrupa las 3 clases (V/E/D) en una sola curva prob. predicha vs frecuencia."""
    path = path or OUTPUT_DIR / "reliability_plot.png"
    path.parent.mkdir(parents=True, exist_ok=True)

    n = len(outcomes)
    onehot = np.zeros_like(probs)
    onehot[np.arange(n), outcomes] = 1.0
    p_flat = probs.ravel()
    y_flat = onehot.ravel()

    edges = np.linspace(0.0, 1.0, n_bins + 1)
    centers, observed, counts = [], [], []
    for lo, hi in zip(edges[:-1], edges[1:]):
        mask = (p_flat >= lo) & (p_flat < hi if hi < 1.0 else p_flat <= hi)
        if mask.sum() >= 5:
            centers.append(float(p_flat[mask].mean()))
            observed.append(float(y_flat[mask].mean()))
            counts.append(int(mask.sum()))

    fig, ax = plt.subplots(figsize=(7, 6))
    ax.plot([0, 1], [0, 1], "k--", lw=1, label="Calibración perfecta")
    ax.plot(centers, observed, "o-", color="#1f77b4", label="Modelo")
    for x, y, c in zip(centers, observed, counts):
        ax.annotate(str(c), (x, y), textcoords="offset points", xytext=(6, -4), fontsize=8)
    ax.set_xlabel("Probabilidad predicha")
    ax.set_ylabel("Frecuencia observada")
    ax.set_title(title)
    ax.legend()
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return path
