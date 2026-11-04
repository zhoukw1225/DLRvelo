"""In-memory prior-network perturbations for the Simulation simulation experiments."""
import torch  # Initialize PyTorch before NumPy/Pandas on Windows.

from dataclasses import dataclass
from functools import lru_cache
from io import StringIO
import importlib.util
import os

import numpy as np
import pandas as pd
from scipy.spatial.distance import cdist


LAYERS = ("lig_rec", "rec_tf", "tf_tg")


@dataclass(frozen=True)
class NetworkPrior:
    lr_names: tuple
    tf_names: tuple
    tg_names: tuple
    receptor_names: tuple
    lig_rec: np.ndarray       # [LR pair]
    rec_tf: np.ndarray        # [receptor, TF]
    tf_tg: np.ndarray         # [TF, TG]
    changed_edges: tuple

    @property
    def tf_lr_mask(self):
        receptor_index = {name: i for i, name in enumerate(self.receptor_names)}
        return np.asarray([
            self.rec_tf[receptor_index[name.split("_", 1)[1]]] * self.lig_rec[j]
            for j, name in enumerate(self.lr_names)
        ], dtype=bool).T

    @property
    def tg_tf_mask(self):
        return self.tf_tg.T.copy()


def read_true_prior(adata, paths):
    """Read the unperturbed simulation topology, preserving the model's axis order."""
    lr_names = tuple(map(str, adata.uns["LR_pair_names"]))
    tf_names = tuple(map(str, adata.var_names[adata.var["TFs"].astype(bool)]))
    tg_names = tuple(map(str, adata.var_names[adata.var["TGs"].astype(bool)]))
    receptors = tuple(dict.fromkeys(name.split("_", 1)[1] for name in lr_names))
    if any(len(name.split("_", 1)) != 2 for name in lr_names):
        raise ValueError("LR pair names must have ligand_receptor format")

    link_table = pd.read_csv(paths["LR_link_file"])
    true_lr = set(zip(link_table["ligand"].astype(str), link_table["receptor"].astype(str)))
    lig_rec = np.asarray([tuple(name.split("_", 1)) in true_lr for name in lr_names], dtype=bool)
    lrtf = np.loadtxt(paths["LRTF_para_file"], delimiter=",", skiprows=1)
    tftg = np.loadtxt(paths["TFTG_para_file"], delimiter=",", skiprows=1)
    true_tf_lr = np.abs(lrtf[:len(lr_names), :len(tf_names)]).T > 0
    tf_tg = np.abs(tftg[:len(tf_names), :len(tg_names)]) > 0
    if true_tf_lr.shape != (len(tf_names), len(lr_names)) or tf_tg.shape != (len(tf_names), len(tg_names)):
        raise ValueError("simulation parameter dimensions do not match the model axes")

    rec_tf = np.zeros((len(receptors), len(tf_names)), dtype=bool)
    for r, receptor in enumerate(receptors):
        active_pairs = [j for j, name in enumerate(lr_names) if lig_rec[j] and name.split("_", 1)[1] == receptor]
        if not active_pairs:
            raise ValueError(f"no true LR pair for receptor {receptor}")
        rec_tf[r] = true_tf_lr[:, active_pairs[0]]
        if not np.all(true_tf_lr[:, active_pairs] == rec_tf[r, :, None]):
            raise ValueError(f"LR-TF topology cannot be factored through receptor {receptor}")

    prior = NetworkPrior(lr_names, tf_names, tg_names, receptors, lig_rec, rec_tf, tf_tg, ())
    saved_score_mask = np.asarray(adata.obsm["TFLR_signaling_score"]).max(axis=0) > 0
    saved_tg_tf = np.asarray(adata.varm["TGTF_regulate"])[adata.var["TGs"].astype(bool)] > 0
    if not np.array_equal(prior.tf_lr_mask, true_tf_lr) or not np.array_equal(saved_score_mask, true_tf_lr):
        raise ValueError("TF-LR input mask disagrees with the unperturbed simulation truth")
    if not np.array_equal(prior.tg_tf_mask, saved_tg_tf):
        raise ValueError("TF-TG input mask disagrees with the unperturbed simulation truth")
    return prior


def perturb_prior(true_prior, mode, fraction, seed, layers=LAYERS):
    """Add absent or remove present edges independently in the selected layers."""
    if mode not in ("add", "remove", "both"):
        raise ValueError("mode must be 'add', 'remove', or 'both'")
    if not 0 <= fraction <= 1:
        raise ValueError("fraction must be between 0 and 1")
    if not layers or any(layer not in LAYERS for layer in layers):
        raise ValueError(f"layers must be selected from {LAYERS}")
    rng = np.random.default_rng(seed)
    matrices = {
        "lig_rec": true_prior.lig_rec.copy(),
        "rec_tf": true_prior.rec_tf.copy(),
        "tf_tg": true_prior.tf_tg.copy(),
    }
    names = {
        "lig_rec": (true_prior.lr_names,),
        "rec_tf": (true_prior.receptor_names, true_prior.tf_names),
        "tf_tg": (true_prior.tf_names, true_prior.tg_names),
    }
    changes = []
    for layer in LAYERS:
        if layer not in layers or fraction == 0:
            continue
        matrix = matrices[layer]
        true_count = int(np.count_nonzero(matrix))
        change_count = max(1, int(np.floor(fraction * true_count + 0.5)))
        # The two candidate sets come from the unperturbed matrix, so one edge
        # cannot be selected for both addition and removal in a mixed run.
        original = matrix.copy()
        for action in (("add", "remove") if mode == "both" else (mode,)):
            candidates = np.argwhere(~original if action == "add" else original)
            count = min(len(candidates), change_count)
            if count == 0:
                continue
            for coordinate in candidates[rng.choice(len(candidates), size=count, replace=False)]:
                index = tuple(map(int, coordinate))
                matrix[index] = action == "add"
                edge = " -> ".join(axis[i] for axis, i in zip(names[layer], index))
                changes.append({"layer": layer, "edge": edge, "action": action})
    return NetworkPrior(
        true_prior.lr_names, true_prior.tf_names, true_prior.tg_names,
        true_prior.receptor_names, matrices["lig_rec"], matrices["rec_tf"],
        matrices["tf_tg"], tuple(changes),
    )


def calculate_unmasked_lr_signal(adata, lr_names, count_file=None, location_file=None):
    """Recreate R's LR score before its later zero-expression cell filtering."""
    if (count_file is None) != (location_file is None):
        raise ValueError("count_file and location_file must be supplied together")
    if count_file is None:
        coordinates = np.asarray(adata.obsm["spatial"], dtype=np.float64)
        expression = np.asarray(adata.layers["Imputate"], dtype=np.float64)
        gene_names = tuple(map(str, adata.var_names))
        retained = np.arange(adata.n_obs)
    else:
        counts = pd.read_csv(count_file, index_col=0)
        coordinates = pd.read_csv(location_file).to_numpy(dtype=np.float64)
        if len(counts.columns) != len(coordinates):
            raise ValueError("raw expression and location files have different cell counts")
        expression = counts.to_numpy(dtype=np.float64).T
        gene_names = tuple(map(str, counts.index))
        retained = counts.columns.get_indexer(adata.obs_names)
        if np.any(retained < 0) or not np.allclose(coordinates[retained], adata.obsm["spatial"]):
            raise ValueError("raw simulation cells do not align with cached AnnData")
    distance = cdist(coordinates, coordinates)
    np.fill_diagonal(distance, 1.0)
    if np.any(distance <= 0):
        raise ValueError("distinct cells have coincident coordinates")
    inverse_distance = 1.0 / distance
    gene_index = {gene: i for i, gene in enumerate(gene_names)}
    ligands = tuple(dict.fromkeys(name.split("_", 1)[0] for name in lr_names))
    ligand_index = {ligand: i for i, ligand in enumerate(ligands)}
    ligand_field = inverse_distance @ expression[:, [gene_index[ligand] for ligand in ligands]]
    score = np.empty((len(coordinates), len(lr_names)), dtype=np.float64)
    for j, name in enumerate(lr_names):
        ligand, receptor = name.split("_", 1)
        score[:, j] = expression[:, gene_index[receptor]] * ligand_field[:, ligand_index[ligand]]
    if not np.isfinite(score).all():
        raise ValueError("non-finite unmasked LR scores")
    return score[retained]


def apply_prior_to_model_data(data, raw_lr_signal, prior):
    """Replace only the network inputs; leave the truth-bearing AnnData untouched."""
    data = list(data)
    score = raw_lr_signal[:, None, :] * prior.tf_lr_mask[None, :, :]
    if score.shape != tuple(data[2].shape) or prior.tg_tf_mask.shape != tuple(data[3].shape):
        raise ValueError("perturbed network dimensions do not match model inputs")
    data[2] = torch.as_tensor(score, dtype=data[2].dtype)
    data[3] = torch.as_tensor(prior.tg_tf_mask, dtype=data[3].dtype)
    return data


def prepare_dynamic_lr_inputs_in_memory(prior):
    """Supply the dynamic dynamic scorer with DataFrames through in-memory CSV buffers."""
    parts = [name.split("_", 1) for name in prior.lr_names]
    candidates = pd.DataFrame(parts, columns=["ligand", "receptor"])
    diff_db = candidates.rename(columns={"ligand": "source", "receptor": "target"})
    tf_tg = pd.DataFrame(
        [(tf, tg) for i, tf in enumerate(prior.tf_names)
         for j, tg in enumerate(prior.tg_names) if prior.tf_tg[i, j]],
        columns=["source", "target"],
    )
    networks = {}
    mask = prior.tf_lr_mask
    for j, (ligand, receptor) in enumerate(parts):
        active_tfs = [tf for i, tf in enumerate(prior.tf_names) if mask[i, j]]
        networks[f"simulation_{j}_{prior.lr_names[j]}"] = {
            "LigRec": pd.DataFrame({"source": [ligand], "target": [receptor]}),
            "RecTF": pd.DataFrame({"source": [receptor] * len(active_tfs), "target": active_tfs}),
            "TFTar": tf_tg[tf_tg["source"].isin(active_tfs)].copy(),
        }
    return {
        "mulNetList": networks,
        "LR_link_file": StringIO(candidates.to_csv(index=False)),
        "diff_LigRecDB_path": StringIO(diff_db.to_csv(index=False)),
        "cont_LigRecDB_path": StringIO("source,target\n"),
        "expected_tfs": list(prior.tf_names),
        "expected_lrs": list(prior.lr_names),
        "expected_tf_lr_mask": mask,
    }


@lru_cache(maxsize=1)
def _kernel_plotter():
    filename = os.path.join(os.path.dirname(__file__), "3_pl_kernel_density.py")
    spec = importlib.util.spec_from_file_location("sim_kernel_density", filename)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.plot_kernel_density


def save_kernel_density_from_adata(adata_spa, correlation, mse, model_dir, title):
    """Reuse the Simulation KDE plotter and the already computed velocity graph."""
    plot_kernel_density = _kernel_plotter()
    figure_dir = os.path.join(model_dir, "figure")
    os.makedirs(figure_dir, exist_ok=True)
    plot_kernel_density(
        adata_spa.obs["groundTruth_psd"], adata_spa.obs["velocity_pseudotime"],
        "Ground-truth pseudotime", "Velocity pseudotime",
        f"Spearman = {correlation[0]:.3f}\nMSE = {mse[0]:.3g}", title,
        os.path.join(figure_dir, "2D_kerneldensity_psd_vs_gdt_t.pdf"),
    )
    plot_kernel_density(
        adata_spa.layers["groundTruth_velo"], adata_spa.layers["velocity"],
        "Ground-truth velocity", "Predicted velocity",
        f"Mean cell Spearman = {correlation[1]:.3f}\nMSE = {mse[1]:.3g}", title,
        os.path.join(figure_dir, "2D_kerneldensity_velo_vs_gdt_velo.pdf"),
    )
