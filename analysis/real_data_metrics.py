import torch  # Initialize PyTorch before NumPy/Pandas on Windows.
import csv
import os
from pathlib import Path
from statistics import fmean, stdev

import numpy as np
from openpyxl import Workbook
from scipy.stats import spearmanr

from models.evaluation_Metric import cross_boundary_correctness, inner_cluster_coh


CONFIG = {
    "trunk": {
        "ranks": {"NMPs": 1, "PSM": 2, "Somites": 3, "Neural tube": 3},
        "edges": (("NMPs", "PSM"), ("PSM", "Somites"), ("NMPs", "Neural tube")),
    },
    "cortex": {
        "ranks": {"Isocortex L6": 1, "Isocortex L5": 2, "Isocortex L4": 3, "Isocortex L23": 4},
        "edges": (
            ("Isocortex L6", "Isocortex L5"),
            ("Isocortex L5", "Isocortex L4"),
            ("Isocortex L4", "Isocortex L23"),
        ),
    },
}
FIELDS = ("cbdir", "iccoh", "veloacc", "pseudotime_spearman")


def calculate_real_metrics(adata, dataset):
    config = CONFIG[dataset]
    missing = set(config["ranks"]) - set(adata.obs["Cluster"].astype(str))
    if missing:
        raise ValueError(f"{dataset} is missing configured clusters: {sorted(missing)}")
    cbdir_by_edge, cbdir = cross_boundary_correctness(
        adata, "Cluster", "velocity", config["edges"], x_emb="spatial"
    )
    iccoh_by_cluster, iccoh = inner_cluster_coh(adata, "Cluster", "velocity")
    ranks = adata.obs["Cluster"].map(config["ranks"]).astype(float)
    pseudotime_spearman = spearmanr(ranks, adata.obs["velocity_pseudotime"]).statistic
    values = np.array([cbdir, iccoh, pseudotime_spearman], dtype=float)
    if not np.isfinite(values).all():
        raise ValueError(f"non-finite real-data metric: {values.tolist()}")
    return {
        "cbdir": float(cbdir),
        "iccoh": float(iccoh),
        "veloacc": float((cbdir + iccoh) / 2),
        "pseudotime_spearman": float(pseudotime_spearman),
        "cbdir_by_edge": "; ".join(f"{a}->{b}={value:.8g}" for (a, b), value in cbdir_by_edge.items()),
        "iccoh_by_cluster": "; ".join(f"{name}={value:.8g}" for name, value in iccoh_by_cluster.items()),
    }


def save_run_metrics(adata, dataset, model, seed, output_dir):
    row = {"dataset": dataset, "model": model, "seed": int(seed), **calculate_real_metrics(adata, dataset)}
    os.makedirs(output_dir, exist_ok=True)
    filename = os.path.join(output_dir, "comparison_metrics.csv")
    with open(filename, "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=row)
        writer.writeheader()
        writer.writerow(row)
    print("Comparison metrics saved to:", filename)
    return row


def aggregate_comparison(dataset, batch_dirs, output_dir):
    rows = []
    counts = []
    for model, batch_dir in batch_dirs.items():
        filenames = sorted(batch_dir.glob("slide_*/comparison_metrics.csv"))
        counts.append(len(filenames))
        for filename in filenames:
            with filename.open(newline="", encoding="utf-8") as handle:
                row = next(csv.DictReader(handle))
            row["slide"] = int(filename.parent.name.split("_")[-1])
            row["seed"] = int(row["seed"])
            for metric in FIELDS:
                row[metric] = float(row[metric])
            if row["model"] != model:
                raise ValueError(f"model mismatch in {filename}: {row['model']} != {model}")
            rows.append(row)
    if not counts or min(counts) == 0 or len(set(counts)) != 1:
        raise ValueError("comparison aggregation requires one saved metric row per model and slide")

    summaries = []
    for model in batch_dirs:
        model_rows = [row for row in rows if row["model"] == model]
        for statistic in ("mean", "std"):
            summary = {"dataset": dataset, "model": model, "statistic": statistic, "n": len(model_rows)}
            for metric in FIELDS:
                values = [row[metric] for row in model_rows]
                summary[metric] = fmean(values) if statistic == "mean" else (stdev(values) if len(values) > 1 else 0.0)
            summaries.append(summary)

    os.makedirs(output_dir, exist_ok=True)
    workbook = Workbook()
    raw = workbook.active
    raw.title = "Per seed"
    raw_fields = ("dataset", "model", "slide", "seed", *FIELDS, "cbdir_by_edge", "iccoh_by_cluster")
    raw.append(raw_fields)
    for row in rows:
        raw.append([row[name] for name in raw_fields])
    summary_sheet = workbook.create_sheet("Summary")
    summary_fields = tuple(summaries[0])
    summary_sheet.append(summary_fields)
    for row in summaries:
        summary_sheet.append([row[name] for name in summary_fields])
    workbook.save(os.path.join(output_dir, "cccvelo_modify_metrics.xlsx"))
    _plot(rows, output_dir)
    return rows, summaries


def _plot(rows, output_dir):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    metrics = (("cbdir", "CBDir"), ("iccoh", "ICCoh"), ("veloacc", "VeloAcc"), ("pseudotime_spearman", "Pseudotime accuracy"))
    models = tuple(dict.fromkeys(row["model"] for row in rows))
    x = np.arange(len(metrics), dtype=float)
    width = 0.34
    fig, ax = plt.subplots(figsize=(8, 5.2))
    for index, model in enumerate(models):
        model_rows = [row for row in rows if row["model"] == model]
        values = np.array([[row[key] for row in model_rows] for key, _ in metrics])
        positions = x + (index - (len(models) - 1) / 2) * width
        errors = values.std(1, ddof=1) if values.shape[1] > 1 else np.zeros(len(metrics))
        ax.bar(positions, values.mean(1), width, yerr=errors, capsize=4, label=model)
        for metric_index, position in enumerate(positions):
            ax.scatter(position + np.linspace(-0.06, 0.06, values.shape[1]), values[metric_index], s=16, color="black", alpha=0.55)
    ax.axhline(0, color="#777777", linewidth=0.8)
    ax.set_xticks(x, [label for _, label in metrics])
    ax.set_ylabel("Value")
    ax.legend(frameon=False)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    for extension in ("png", "pdf"):
        fig.savefig(os.path.join(output_dir, f"{rows[0]['dataset']}_cccvelo_modify_comparison.{extension}"), dpi=300)
    plt.close(fig)


def main():
    import argparse

    parser = argparse.ArgumentParser(description="Calculate CCCvelo/modify real-data comparison metrics.")
    parser.add_argument("--dataset", choices=tuple(CONFIG))
    parser.add_argument("--model", choices=("cccvelo", "modify"))
    parser.add_argument("--input", help="H5AD or torch-saved AnnData file")
    parser.add_argument("--output")
    parser.add_argument("--seed", type=int, default=10)  # TODO: 需要自行替换随机种子。
    args = parser.parse_args()
    if not all((args.dataset, args.model, args.input, args.output)):
        parser.error("--dataset, --model, --input, and --output are required")
    if args.input.lower().endswith(".h5ad"):
        import scanpy as sc
        adata = sc.read_h5ad(args.input)
    else:
        adata = torch.load(args.input, map_location="cpu", weights_only=False)
    if "velocity_pseudotime" not in adata.obs or "velocity_spatial" not in adata.obsm:
        import scvelo as scv
        if "X_spatial" not in adata.obsm:
            adata.obsm["X_spatial"] = adata.obsm["spatial"]
        scv.tl.velocity_graph(adata, basis="spatial", vkey="velocity", xkey="Imputate", n_jobs=1)
        scv.tl.velocity_embedding(adata, basis="spatial", vkey="velocity")
        scv.tl.velocity_pseudotime(adata)
    save_run_metrics(adata, args.dataset, args.model, args.seed, args.output)


if __name__ == "__main__":
    main()
