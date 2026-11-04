"""Simulation-only loading of MATLAB dynamic-LR truth without modifying shared models."""
import torch  # Initialize PyTorch before NumPy/Pandas on Windows.

import json
import os

import numpy as np
import pandas as pd


TRUTH_FILES = {
    "groundTruth_ligand_concentration": "Ligand_concentration.csv",
    "groundTruth_x": "LR_state_groundtruth.csv",
    "groundTruth_velocity_x": "LR_velocity_groundtruth.csv",
    "groundTruth_u_raw": "LR_input_raw.csv",
    "groundTruth_u_eta": "LR_input_eta.csv",
    "groundTruth_velocity_y": "TF_velocity_groundtruth.csv",
    "groundTruth_velocity_z": "TG_velocity_groundtruth.csv",
    "groundTruth_y_deterministic": "TF_state_deterministic.csv",
    "groundTruth_z_deterministic": "TG_state_deterministic.csv",
    "observed_y_cle": "TF_state_observed.csv",
    "observed_z_cle": "TG_state_observed.csv",
}


def _read_aligned_matrix(adata, directory, filename):
    path = os.path.join(directory, filename)
    if not os.path.isfile(path):
        raise FileNotFoundError(f"Missing Simulation MATLAB truth file: {path}")
    frame = pd.read_csv(path, index_col=0)
    frame.index = frame.index.astype(str)
    missing = [name for name in adata.obs_names if name not in frame.index]
    if missing:
        raise ValueError(
            f"{filename} is missing {len(missing)} cells; first missing cell is {missing[0]}"
        )
    frame = frame.loc[adata.obs_names]
    values = frame.to_numpy(dtype=np.float64)
    if not np.isfinite(values).all():
        raise ValueError(f"{filename} contains nonfinite values")
    return values, frame.columns.astype(str).to_numpy()


def attach_dynamic_lr_truth(adata, truth_dir):
    columns = {}
    for key, filename in TRUTH_FILES.items():
        values, names = _read_aligned_matrix(adata, truth_dir, filename)
        adata.obsm[key] = values
        columns[key] = names

    lr_names = columns["groundTruth_x"]
    if len(lr_names) != 10:
        raise ValueError(f"Simulation requires ten candidate LR columns, received {len(lr_names)}")
    for key in ("groundTruth_velocity_x", "groundTruth_u_raw", "groundTruth_u_eta"):
        if not np.array_equal(columns[key], lr_names):
            raise ValueError(f"LR columns in {TRUTH_FILES[key]} do not match LR state columns")

    pair_table = pd.read_csv(os.path.join(truth_dir, "LR_pairs.csv"))
    if pair_table["pair_name"].astype(str).tolist() != lr_names.tolist():
        raise ValueError("LR_pairs.csv order does not match MATLAB LR state columns")
    active_mask = pair_table["active"].astype(bool).to_numpy()
    if active_mask.sum() != 5:
        raise ValueError("Simulation expects five active LR pairs among ten candidates")

    metadata_path = os.path.join(truth_dir, "metadata_dynamic_lr.json")
    with open(metadata_path, encoding="utf-8") as handle:
        metadata = json.load(handle)
    adata.uns["groundTruth_lr_pair_names"] = lr_names
    adata.uns["groundTruth_active_lr_mask"] = active_mask
    adata.uns["dynamic_lr_generation"] = metadata
    adata.uns["dynamic_lr_truth_dir"] = os.path.abspath(truth_dir)
    return adata


def preprocess_with_dynamic_truth(preprocess_module, paths):
    model_paths = {key: value for key, value in paths.items() if key != "dynamic_truth_dir"}
    adata = preprocess_module.PrerocessSimuData(
        **model_paths, using_low_emdding=False
    )
    return attach_dynamic_lr_truth(adata, paths["dynamic_truth_dir"])


def matlab_tg_ground_truth(adata):
    truth = np.asarray(adata.obsm["groundTruth_velocity_z"], dtype=np.float64)
    tg_mask = adata.var["TGs"].astype(bool)
    expected_shape = (adata.n_obs, int(tg_mask.sum()))
    if truth.shape != expected_shape:
        raise ValueError(f"MATLAB TG velocity has shape {truth.shape}, expected {expected_shape}")
    result = adata[:, tg_mask].copy()
    result.layers["groundTruth_velo"] = truth
    return result
