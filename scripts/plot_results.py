"""Render the published aggregate evidence without access to comments or weights."""
import csv
import json
from pathlib import Path
import statistics

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def derive(matrix):
    true = matrix.sum(axis=1)
    predicted = matrix.sum(axis=0)
    hits = np.diag(matrix)
    precision = hits / predicted
    recall = hits / true
    f1 = 2 * hits / (true + predicted)
    return {
        "accuracy": float(hits.sum() / matrix.sum()),
        "precision_macro": float(precision.mean()),
        "recall_macro": float(recall.mean()),
        "pooled_macro_f1": float(f1.mean()),
        "f1_by_class": f1,
    }


def main():
    root = Path(__file__).resolve().parents[1] / "results"
    data = json.loads((root / "verified_results.json").read_text(encoding="utf-8"))
    labels = data["labels"]
    models = data["models"]
    matrices = [np.array(model["confusion_matrix"]) for model in models]
    for index, (model, matrix) in enumerate(zip(models, matrices)):
        if matrix.sum(axis=1).tolist() != data["gold_class_counts"]:
            raise ValueError(f"Unexpected class counts for {model['name']}")
        metrics = derive(matrix)
        expected = metrics["pooled_macro_f1"] if index == 0 else statistics.mean(model["fold_macro_f1"])
        if not np.isclose(expected, model["reported_macro_f1"], rtol=0, atol=1e-10):
            raise ValueError(f"Unexpected macro-F1 for {model['name']}")
        model.update(metrics)
    figures = root / "figures"
    figures.mkdir(exist_ok=True)
    colors = ["#086b74", "#7445a0", "#aa5a13"]
    names = ["AmandaML\nEXP20", "MorganaDL\nE11 research", "MorganaDL\ndeployment rerun"]
    plt.rcParams.update({"font.size": 11, "axes.spines.top": False, "axes.spines.right": False})

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.7), layout="constrained")
    scores = [m["reported_macro_f1"] for m in models]
    bars = axes[0].bar(names, scores, color=colors, width=.66)
    axes[0].bar_label(bars, [f"{value:.4f}" for value in scores], padding=4)
    axes[0].set(ylim=(0, 1), ylabel="Macro-F1", title="Reported model scores")
    axes[0].grid(axis="y", alpha=.22)
    x = np.arange(len(labels))
    for index, (name, model, color) in enumerate(zip(names, models, colors)):
        axes[1].bar(x + (index-1)*.23, model["f1_by_class"], width=.22, label=name.replace("\n"," "), color=color)
    axes[1].set(ylim=(0, 1), ylabel="Pooled F1", title="Class-level F1 from confusion counts")
    axes[1].set_xticks(x, [label.title() for label in labels])
    axes[1].legend(loc="lower center", fontsize=8, frameon=True)
    axes[1].grid(axis="y", alpha=.22)
    fig.savefig(figures / "model-comparison.png", dpi=180)
    plt.close(fig)

    fig, axes = plt.subplots(1, 3, figsize=(12, 4.1), layout="constrained")
    for axis, name, matrix in zip(axes, names, matrices):
        fractions = matrix / matrix.sum(axis=1, keepdims=True)
        im = axis.imshow(fractions, vmin=0, vmax=1, cmap="Blues")
        axis.set(title=name, xlabel="Predicted class")
        axis.set_xticks(range(len(labels)), [s.title() for s in labels])
        axis.set_yticks(range(len(labels)), [s.title() for s in labels])
        for (i,j), value in np.ndenumerate(matrix):
            axis.text(j,i,f"{value}\n{fractions[i,j]:.1%}",ha="center",va="center",
                      color="white" if fractions[i,j] >= .56 else "#09253e", fontsize=10)
    axes[0].set_ylabel("Reference class")
    fig.colorbar(im, ax=axes, fraction=.026, pad=.025, label="Share of reference class")
    fig.savefig(figures / "confusion-matrices.png", dpi=180)
    plt.close(fig)

    fields = ["model", "reported_macro_f1", "pooled_macro_f1", "accuracy", "precision_macro", "recall_macro",
              *(f"f1_{label}" for label in labels)]
    with (root/"model_metrics.csv").open("w", encoding="utf-8", newline="") as file:
        rows = csv.writer(file)
        rows.writerow(fields)
        for model in models:
            rows.writerow([model["name"], *(f"{model[key]:.8f}" for key in fields[1:6]),
                           *(f"{value:.8f}" for value in model["f1_by_class"])])


if __name__ == "__main__":
    main()
