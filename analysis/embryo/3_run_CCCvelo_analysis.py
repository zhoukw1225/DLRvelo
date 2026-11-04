import torch  # Initialize PyTorch before NumPy/Pandas on Windows.
import os
import sys
import warnings

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import scanpy as sc
import scvelo as scv
import seaborn as sns
from scipy.stats import spearmanr

warnings.filterwarnings("ignore")
warnings.filterwarnings("ignore", category=RuntimeWarning, module="tkinter")

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
ANALYSIS_DIR = os.path.abspath(os.path.join(SCRIPT_DIR, ".."))
if ANALYSIS_DIR not in sys.path:
    sys.path.insert(0, ANALYSIS_DIR)
RESULTS_DIR = os.environ.get("CCCVELO_RESULTS_DIR", os.path.join(SCRIPT_DIR, "results"))
MODEL_DIR = os.path.join(RESULTS_DIR, "trained_model")
VISUALIZE_DIR = os.path.join(RESULTS_DIR, "visualize")
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
IMAGES_ONLY = os.environ.get("CCCVELO_IMAGES_ONLY") == "1"
MODEL_PACKAGE = os.environ.get("CCCVELO_MODEL_PACKAGE", "models")
os.makedirs(VISUALIZE_DIR, exist_ok=True)

from real_data_metrics import save_run_metrics

CLUSTER_ORDER = ["NMPs", "PSM", "Somites", "Neural tube"]
PALETTE = {
    "NMPs": "#CE3D32E5",
    "PSM": "#749B58E5",
    "Somites": "#F0E685E5",
    "Neural tube": "#5050FFE5",
}


def main():
    adata_velo = torch.load(
        os.path.join(MODEL_DIR, "CCCvelo.pt"),
        map_location=DEVICE,
        weights_only=False,
    )
    adata_velo.obs["Cluster"] = pd.Categorical(
        adata_velo.obs["Cluster"], categories=CLUSTER_ORDER, ordered=True
    )
    adata_velo.uns["Cluster_colors"] = [PALETTE[name] for name in CLUSTER_ORDER]
    print(adata_velo)

    scv.settings.figdir = VISUALIZE_DIR
    adata_spa = adata_velo.copy()
    scv.tl.velocity_graph(adata_spa, basis="spatial", vkey="velocity", xkey="Imputate")
    scv.pl.velocity_embedding_stream(
        adata_spa,
        basis="spatial",
        vkey="velocity",
        smooth=0.5,
        cutoff_perc=0,
        color="Cluster",
        legend_loc="right margin",
        save="spatial_velocity_streamline.pdf",
        show=False,
    )
    scv.pl.velocity_embedding(
        adata_spa,
        basis="spatial",
        color="Cluster",
        dpi=300,
        arrow_size=2,
        arrow_length=2,
        save="spatial_velocity_embedding.pdf",
        show=False,
    )

    scv.tl.velocity_pseudotime(adata_spa)
    scv.pl.scatter(
        adata_spa,
        basis="spatial",
        color="velocity_pseudotime",
        cmap="gnuplot",
        save="spatial_velocity_psd.pdf",
        show=False,
    )
    scv.pl.scatter(
        adata_spa,
        basis="spatial",
        color="fit_t",
        cmap="gnuplot",
        save="spatial_fit_t.pdf",
        show=False,
    )
    scv.pl.heatmap(
        adata_spa,
        var_names=adata_spa.var_names,
        sortby="fit_t",
        col_color="Cluster",
        n_convolve=150,
        save="heatmap_TGs_with_fit_t_all.pdf",
        show=False,
    )
    if not IMAGES_ONLY:
        adata_spa.write_h5ad(os.path.join(MODEL_DIR, "adata_spa_result.h5ad"))

    fit_corr, fit_p = spearmanr(adata_spa.obs["fit_t"], adata_spa.obs["velocity_pseudotime"])
    print(f"Spearman(fit_t, velocity_pseudotime) = {fit_corr:.4f}, p = {fit_p:.3g}")

    fig, ax = plt.subplots(figsize=(6, 5.5))
    sc.pl.violin(
        adata_spa,
        keys="velocity_pseudotime",
        groupby="Cluster",
        order=CLUSTER_ORDER,
        ax=ax,
        show=False,
    )
    fig.savefig(os.path.join(VISUALIZE_DIR, "CCCvelo_violin_plot_psd.pdf"), bbox_inches="tight")
    plt.close(fig)

    plot_data = pd.DataFrame(
        {"cluster": adata_spa.obs["Cluster"], "psd": adata_spa.obs["velocity_pseudotime"]}
    )
    fig, ax = plt.subplots(figsize=(6, 5.5))
    sns.boxplot(
        data=plot_data,
        x="cluster",
        y="psd",
        hue="cluster",
        order=CLUSTER_ORDER,
        palette=PALETTE,
        width=0.5,
        fliersize=1.5,
        ax=ax,
    )
    ax.set_yticks(np.arange(0, 1, 0.2))
    ax.set_title("Velocity pseudotime")
    ax.set_xlabel("Cell type")
    fig.savefig(os.path.join(VISUALIZE_DIR, "CCCvelo_boxplot_psd.pdf"), bbox_inches="tight")
    plt.close(fig)

    cluster_rank = adata_spa.obs["Cluster"].map(
        {"NMPs": 1, "PSM": 2, "Somites": 3, "Neural tube": 3}
    )
    rank_corr, rank_p = spearmanr(cluster_rank, adata_spa.obs["velocity_pseudotime"])
    print(f"Spearman(cluster order, velocity_pseudotime) = {rank_corr:.4f}, p = {rank_p:.3g}")
    scv.tl.velocity_embedding(adata_spa, basis="spatial", vkey="velocity")
    save_run_metrics(
        adata_spa,
        "trunk",
        "cccvelo" if MODEL_PACKAGE == "models" else "modify",
        int(os.environ.get("CCCVELO_SEED", 10)),  # TODO: 需要自行替换随机种子。
        RESULTS_DIR,
    )

    adata_umap = adata_velo.copy()
    scv.tl.velocity_graph(adata_umap, basis="umap", vkey="velocity", xkey="Imputate")
    scv.pl.velocity_embedding_stream(
        adata_umap,
        basis="umap",
        vkey="velocity",
        smooth=0.5,
        cutoff_perc=0,
        color="Cluster",
        save="umap_velocity_streamline.pdf",
        show=False,
    )
    scv.tl.velocity_pseudotime(adata_umap)
    scv.pl.scatter(
        adata_umap,
        basis="umap",
        color="velocity_pseudotime",
        cmap="gnuplot",
        save="umap_velocity_psd.pdf",
        show=False,
    )

    for name, clusters, colors in (
        ("traj1", ["NMPs", "PSM", "Somites"], [PALETTE[x] for x in ["NMPs", "PSM", "Somites"]]),
        ("traj2", ["NMPs", "Neural tube"], [PALETTE[x] for x in ["NMPs", "Neural tube"]]),
    ):
        trajectory = adata_spa[adata_spa.obs["Cluster"].isin(clusters)].copy()
        trajectory.obs["Cluster"] = trajectory.obs["Cluster"].cat.remove_unused_categories()
        trajectory.uns["Cluster_colors"] = colors
        scv.pl.heatmap(
            trajectory,
            var_names=trajectory.var_names,
            sortby="velocity_pseudotime",
            col_color="Cluster",
            n_convolve=150,
            save=f"heatmap_TGs_with_psd_{name}.pdf",
            show=False,
        )


if __name__ == "__main__":
    main()
