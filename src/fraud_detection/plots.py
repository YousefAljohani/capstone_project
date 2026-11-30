"""Save charts in one place with the same settings."""

from __future__ import annotations

from pathlib import Path


def save_figure(fig, name: str, cfg: dict, dpi: int = 150) -> Path:
    """Save a Matplotlib figure as reports/figures/<name>.png and return its path.

    150 dpi keeps each file small enough to commit and sharp enough for slides.
    """
    folder = Path(cfg["paths"]["figures_dir"])
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / f"{name}.png"
    fig.savefig(path, dpi=dpi, bbox_inches="tight", facecolor="white")
    return path
