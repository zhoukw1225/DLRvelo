import torch  # Initialize PyTorch before NumPy/Pandas on Windows.
import argparse
import os
import sys
import tempfile

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
ANALYSIS_DIR = os.path.abspath(os.path.join(SCRIPT_DIR, ".."))
if ANALYSIS_DIR not in sys.path:
    sys.path.insert(0, ANALYSIS_DIR)
CCCVELO_DIR = os.path.abspath(os.path.join(SCRIPT_DIR, "..", ".."))
RESULTS_ROOT = os.path.join(CCCVELO_DIR, "simulationData", "results_compare")

DATASETS = {
    "spiral": ("dynamic_lr_spiral", False),
    "fan": ("dynamic_lr_fan", True),
}
MODELS = ("static", "nonlinear", "dynamic")


def plot_kernel_density(x, y, xlabel, ylabel, annotation, title, output_file):
    x = np.asarray(x, dtype=float).ravel()
    y = np.asarray(y, dtype=float).ravel()
    finite = np.isfinite(x) & np.isfinite(y)
    x, y = x[finite], y[finite]
    if x.size < 2:
        raise ValueError("kernel density requires at least two finite paired values")

    lower, upper = min(x.min(), y.min()), max(x.max(), y.max())
    padding = max((upper - lower) * 0.05, 1e-6)
    limits = (lower - padding, upper + padding)

    fig, ax = plt.subplots(figsize=(6.5, 6))
    sns.kdeplot(x=x, y=y, fill=True, ax=ax, cmap="Blues", thresh=0.01, levels=5)
    ax.plot(limits, limits, "r--", linewidth=1)
    ax.set(xlabel=xlabel, ylabel=ylabel, title=title, xlim=limits, ylim=limits)
    ax.text(0.03, 0.97, annotation, transform=ax.transAxes, va="top")
    fig.tight_layout()
    fig.savefig(output_file, format="pdf")
    plt.close(fig)


def analyze_result(dataset, dataset_dir, explicit_root, slide, model, torch, scv, eval_mod, pre_mod):
    model_dir = os.path.join(RESULTS_ROOT, dataset_dir, f"slide_{slide}", model, "trained_model")
    pp_file = os.path.join(model_dir, "pp_adata.pt")
    velocity_file = os.path.join(model_dir, "CCCvelo.pt")
    for required in (pp_file, velocity_file):
        if not os.path.isfile(required):
            raise FileNotFoundError(f"Missing Simulation result: {required}")

    adata = torch.load(pp_file, map_location="cpu", weights_only=False)
    adata_gdt = pre_mod.calculate_groundTruth_velo_v0(adata)
    adata_spa = torch.load(velocity_file, map_location="cpu", weights_only=False).copy()
    scv.tl.velocity_graph(adata_spa, basis="spatial", vkey="velocity", xkey="Imputate", n_jobs=1)
    if explicit_root:
        scv.tl.velocity_pseudotime(adata_spa, root_key=adata_spa.uns["iroot"])
    else:
        scv.tl.velocity_pseudotime(adata_spa)

    adata_spa.layers["groundTruth_velo"] = adata_gdt.layers["groundTruth_velo"]
    correlation = eval_mod.calculate_Spearman(adata_spa)
    mse = eval_mod.calculate_mse(adata_spa)
    figure_dir = os.path.join(model_dir, "figure")
    os.makedirs(figure_dir, exist_ok=True)
    title = f"{dataset} slide {slide} - {model}"

    plot_kernel_density(
        adata_spa.obs["groundTruth_psd"],
        adata_spa.obs["velocity_pseudotime"],
        "Ground-truth pseudotime",
        "Velocity pseudotime",
        f"Spearman = {correlation[0]:.3f}\nMSE = {mse[0]:.3g}",
        title,
        os.path.join(figure_dir, "2D_kerneldensity_psd_vs_gdt_t.pdf"),
    )
    plot_kernel_density(
        adata_spa.layers["groundTruth_velo"],
        adata_spa.layers["velocity"],
        "Ground-truth velocity",
        "Predicted velocity",
        f"Mean cell Spearman = {correlation[1]:.3f}\nMSE = {mse[1]:.3g}",
        title,
        os.path.join(figure_dir, "2D_kerneldensity_velo_vs_gdt_velo.pdf"),
    )
    print(f"KDE complete: dataset={dataset} slide={slide} model={model} output={figure_dir}")


def self_check():
    x = np.linspace(-1, 1, 200)
    with tempfile.TemporaryDirectory() as output_dir:
        output_file = os.path.join(output_dir, "check.pdf")
        plot_kernel_density(x, x + 0.1 * np.sin(5 * x), "Truth", "Prediction", "check", "check", output_file)
        assert os.path.getsize(output_file) > 0
    print("3_pl_kernel_density self-check passed")


def main():
    parser = argparse.ArgumentParser(description="Plot Simulation kernel densities for Fan, Spiral, or both datasets.")
    parser.add_argument("dataset", nargs="?", choices=("fan", "spiral", "all"), default="all")
    parser.add_argument("--check", action="store_true", help="Run a plotting self-check without loading model results.")
    args = parser.parse_args()
    if args.check:
        self_check()
        return

    import scvelo as scv
    import torch
    from models import evaluation_Metric as base_eval
    from models import preprocess_CCCvelo as base_pre
    from models_static import evaluation_Metric as static_eval
    from models_static import preprocess_CCCvelo as static_pre
    from models_nonlinear import evaluation_Metric as nonlinear_eval
    from models_nonlinear import preprocess_CCCvelo as nonlinear_pre
    from models_dynamic import evaluation_Metric as modify_eval
    from models_dynamic import preprocess_CCCvelo as modify_pre

    modules = {
        "cccvelo": (base_eval, base_pre),
        "static": (static_eval, static_pre),
        "nonlinear": (nonlinear_eval, nonlinear_pre),
        "dynamic": (modify_eval, modify_pre),
    }
    datasets = DATASETS if args.dataset == "all" else {args.dataset: DATASETS[args.dataset]}
    for dataset, (dataset_dir, explicit_root) in datasets.items():
        for slide in range(1, 11):
            for model in MODELS:
                analyze_result(
                    dataset, dataset_dir, explicit_root, slide, model,
                    torch, scv, *modules[model]
                )


if __name__ == "__main__":
    main()
