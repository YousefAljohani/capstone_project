"""Make the tables and charts for the final report from the saved results.

    uv run python -m fraud_detection.report                 # results table + comparison chart
    uv run python -m fraud_detection.report --smote creditcard   # SMOTE before/after chart

Charts go to reports/figures/, the table to reports/results/summary.md.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402
from imblearn.over_sampling import SMOTE  # noqa: E402

from fraud_detection.config import find_project_root, load_config  # noqa: E402
from fraud_detection.data import DATASETS  # noqa: E402
from fraud_detection.features import build_preprocessor, get_spec, prepare_data  # noqa: E402
from fraud_detection.train import training_settings  # noqa: E402

DATASET_LABELS = {"creditcard": "Credit card", "paysim": "PaySim"}
MODEL_LABELS = {
    "logistic_regression": "Logistic Regression",
    "random_forest": "Random Forest",
    "xgboost": "XGBoost",
    "tabm": "TabM",
    "kumo": "Kumo-Tabular",
    "kumo_eng": "Kumo Tabular (+2 error features)",
}
# One fixed colour per model (same in every chart): blue, orange, green, yellow, purple.
MODEL_COLORS = {
    "logistic_regression": "#2a78d6",
    "random_forest": "#eb6834",
    "xgboost": "#1baf7a",
    "tabm": "#eda100",
    "kumo": "#8a5cd8",
    "kumo_eng": "#c0488f",
}
METRICS = [("pr_auc", "PR-AUC"), ("precision", "Precision"), ("recall", "Recall")]
INK, INK_SOFT, GRID = "#0b0b0b", "#52514e", "#e4e3df"


def load_results(results_dir: Path) -> pd.DataFrame:
    """One row per (dataset, model) from the saved JSON files."""
    rows = []
    for dataset in DATASET_LABELS:
        for model in MODEL_LABELS:
            path = results_dir / f"{dataset}_{model}.json"
            if not path.exists():
                continue
            data = json.loads(path.read_text(encoding="utf-8"))
            rows.append(
                {
                    "dataset": dataset,
                    "model": model,
                    **{k: data["test"][k] for k in ("pr_auc", "precision", "recall", "f1")},
                    "tp": data["test"]["tp"],
                    "fp": data["test"]["fp"],
                    "fn": data["test"]["fn"],
                    "cv_pr_auc": data["tuning"]["cv_pr_auc_mean"],
                    "cv_folds": data["tuning"]["cv_folds"],
                    "n_iter": data["tuning"]["n_iter"],
                    "fit_seconds": data["tuning"]["fit_seconds"],
                }
            )
    return pd.DataFrame(rows)


def write_summary_table(df: pd.DataFrame, path: Path) -> Path:
    """Markdown table of the test results, ready to paste into the report."""
    lines = [
        "| Dataset | Model | PR-AUC | Precision | Recall | F1 | Frauds caught | False alarms |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for r in df.itertuples():
        caught = f"{r.tp} of {r.tp + r.fn}"
        lines.append(
            f"| {DATASET_LABELS[r.dataset]} | {MODEL_LABELS[r.model]} | {r.pr_auc:.3f} | "
            f"{r.precision:.3f} | {r.recall:.3f} | {r.f1:.3f} | {caught} | {r.fp} |"
        )
    lines += [
        "",
        "Test set, threshold 0.5. PR-AUC of a random guess = the fraud rate (about 0.0013-0.0017).",
    ]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


def _style(ax) -> None:
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_color(GRID)
    ax.tick_params(colors=INK_SOFT, length=0)
    ax.yaxis.grid(True, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)


def plot_model_comparison(df: pd.DataFrame, path: Path) -> Path:
    """Grouped bars: PR-AUC, precision and recall for each model, one panel per dataset."""
    datasets = [d for d in DATASET_LABELS if d in set(df["dataset"])]
    fig, axes = plt.subplots(1, len(datasets), figsize=(5.6 * len(datasets), 4.2), sharey=True)
    axes = [axes] if len(datasets) == 1 else list(axes)
    models = [m for m in MODEL_LABELS if m in set(df["model"])]
    width = 0.8 / len(models)
    for ax, dataset in zip(axes, datasets, strict=True):
        sub = df[df["dataset"] == dataset].set_index("model")
        for i, model in enumerate(models):
            if model not in sub.index:
                continue
            xs = [j + (i - (len(models) - 1) / 2) * width for j in range(len(METRICS))]
            vals = [sub.loc[model, key] for key, _ in METRICS]
            bars = ax.bar(
                xs,
                vals,
                width=width * 0.92,
                color=MODEL_COLORS[model],
                label=MODEL_LABELS[model],
                edgecolor="white",
                linewidth=1.5,
            )
            for bar, v in zip(bars, vals, strict=True):
                ax.text(
                    bar.get_x() + bar.get_width() / 2,
                    v + 0.015,
                    f"{v:.2f}",
                    ha="center",
                    va="bottom",
                    fontsize=8,
                    color=INK,
                )
        ax.set_xticks(range(len(METRICS)), [label for _, label in METRICS], color=INK)
        ax.set_ylim(0, 1.08)
        ax.set_title(DATASET_LABELS[dataset], loc="left", fontsize=11, color=INK, pad=10)
        _style(ax)
    axes[0].set_ylabel("Score on the test set (threshold 0.5)", color=INK_SOFT)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=len(models), frameon=False, labelcolor=INK)
    fig.suptitle("Model comparison on both datasets", x=0.01, ha="left", fontsize=13, color=INK)
    fig.tight_layout(rect=(0, 0.07, 1, 0.95))
    fig.savefig(path, dpi=160)
    plt.close(fig)
    return path


def smote_counts(dataset: str, cfg: dict) -> dict[str, dict[str, int]]:
    """Class counts of the TRAINING data before and after SMOTE (same ratio as the models use)."""
    spec = get_spec(dataset)
    _, loader = DATASETS[dataset]
    df = loader(cfg[spec.config_section]["raw_path"])
    X_train, _, y_train, _ = prepare_data(df, cfg, dataset)
    settings = training_settings(cfg)
    X_scaled = build_preprocessor(spec).fit_transform(X_train)
    smote = SMOTE(
        sampling_strategy=settings["smote_ratio"],
        k_neighbors=settings["smote_k"],
        random_state=cfg.get("seed", 42),
    )
    _, y_res = smote.fit_resample(X_scaled, y_train)
    return {
        "before": {"normal": int((y_train == 0).sum()), "fraud": int((y_train == 1).sum())},
        "after": {"normal": int((y_res == 0).sum()), "fraud": int((y_res == 1).sum())},
    }


def plot_smote(counts: dict[str, dict[str, int]], title: str, path: Path) -> Path:
    """Two panels on the same scale: class counts before and after SMOTE."""
    fig, axes = plt.subplots(1, 2, figsize=(9, 4.2), sharey=True)
    colors = {"normal": "#2a78d6", "fraud": "#eb6834"}
    for ax, key, name in zip(
        axes, ("before", "after"), ("Before SMOTE", "After SMOTE"), strict=True
    ):
        c = counts[key]
        total = c["normal"] + c["fraud"]
        for x, cls in enumerate(("normal", "fraud")):
            ax.bar(x, c[cls], width=0.6, color=colors[cls], edgecolor="white", linewidth=1.5)
            ax.text(
                x,
                c[cls] + total * 0.012,
                f"{c[cls]:,}\n({c[cls] / total:.2%})",
                ha="center",
                va="bottom",
                fontsize=9,
                color=INK,
            )
        ax.set_xticks([0, 1], ["Normal", "Fraud"], color=INK)
        ax.set_title(name, loc="left", fontsize=11, color=INK, pad=10)
        _style(ax)
    axes[0].set_ylabel("Training rows", color=INK_SOFT)
    top = max(counts["before"]["normal"], counts["after"]["normal"])
    axes[0].set_ylim(0, top * 1.22)
    axes[0].yaxis.set_major_formatter(lambda v, _: f"{int(v):,}")
    fig.suptitle(title, x=0.01, ha="left", fontsize=13, color=INK)
    fig.text(
        0.01,
        0.01,
        "SMOTE is applied to training data only. The test set keeps its real fraud rate.",
        fontsize=8.5,
        color=INK_SOFT,
    )
    fig.tight_layout(rect=(0, 0.04, 1, 0.94))
    fig.savefig(path, dpi=160)
    plt.close(fig)
    return path


def main() -> None:
    parser = argparse.ArgumentParser(description="Tables and charts for the report")
    parser.add_argument(
        "--smote", choices=list(DATASETS), help="also make the SMOTE chart for this dataset"
    )
    args = parser.parse_args()

    root = find_project_root()
    figures, results = root / "reports" / "figures", root / "reports" / "results"
    df = load_results(results)
    if df.empty:
        raise SystemExit("No result files found in reports/results/")
    print("Wrote", write_summary_table(df, results / "summary.md"))
    print("Wrote", plot_model_comparison(df, figures / "model_comparison.png"))

    if args.smote:
        cfg = load_config()
        counts = smote_counts(args.smote, cfg)
        label = DATASET_LABELS[args.smote]
        out = plot_smote(
            counts,
            f"{label}: class balance in the training data",
            figures / f"smote_before_after_{args.smote}.png",
        )
        print("Wrote", out, counts)


if __name__ == "__main__":
    main()
