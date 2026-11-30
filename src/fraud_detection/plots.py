"""Save charts in one place with the same settings."""

from __future__ import annotations

from pathlib import Path


def figure_name(name: str, prefix: str | None = None) -> str:
    """File name for a chart: lower case, words joined with hyphens.

    The prefix is the notebook number (for example "03c"), so the charts sort
    in the order the notebooks run: 03c-ps-main-model-choice.png.
    """
    stem = name.lower().replace("_", "-").replace(" ", "-")
    return f"{prefix}-{stem}" if prefix else stem


def save_figure(fig, name: str, cfg: dict, prefix: str | None = None, dpi: int = 150) -> Path:
    """Save a Matplotlib figure as reports/figures/<prefix>-<name>.png and return its path.

    150 dpi keeps each file small enough to commit and sharp enough for slides.
    """
    folder = Path(cfg["paths"]["figures_dir"])
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / f"{figure_name(name, prefix)}.png"
    fig.savefig(path, dpi=dpi, bbox_inches="tight", facecolor="white")
    return path
