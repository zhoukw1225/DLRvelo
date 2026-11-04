import torch  # Initialize PyTorch before NumPy/Pandas on Windows.
import os
import random
import sys
import time
import warnings

import numpy as np
import scvelo as scv

warnings.filterwarnings("ignore")
warnings.filterwarnings("ignore", category=RuntimeWarning, module="tkinter")

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
ANALYSIS_DIR = os.path.abspath(os.path.join(SCRIPT_DIR, ".."))
if ANALYSIS_DIR not in sys.path:
    sys.path.insert(0, ANALYSIS_DIR)
CCCVELO_DIR = os.path.abspath(os.path.join(SCRIPT_DIR, "..", ".."))
SIMULATION_DIR = os.path.join(CCCVELO_DIR, "simulationData")
DATASET_NAME = "dynamic_lr_fan"
RESULTS_ROOT = "results_compare"
SEED = 10  # TODO: 需要自行替换随机种子；所有模型使用同一个 seed。

from models import Input_prepare as base_input
from models import evaluation_Metric as base_eval
from models import plot_CCCvelo as base_plot
from models import preprocess_CCCvelo as base_pre
from models import train_CCCvelo as base_train
from models_static import Input_prepare as static_input
from models_static import evaluation_Metric as static_eval
from models_static import plot_CCCvelo as static_plot
from models_static import preprocess_CCCvelo as static_pre
from models_static import train_CCCvelo as static_train
from models_nonlinear import Input_prepare as nonlinear_input
from models_nonlinear import evaluation_Metric as nonlinear_eval
from models_nonlinear import plot_CCCvelo as nonlinear_plot
from models_nonlinear import preprocess_CCCvelo as nonlinear_pre
from models_nonlinear import train_CCCvelo as nonlinear_train
from models_dynamic import Input_prepare as modify_input
from models_dynamic import evaluation_Metric as modify_eval
from models_dynamic import plot_CCCvelo as modify_plot
from models_dynamic import preprocess_CCCvelo as modify_pre
from models_dynamic import train_CCCvelo as modify_train
from models_dynamic.calculateLRscore import (
    TrainableLambdaDiffTFLRScore,
    prepare_simulation_demo_lr_inputs,
)
from dynamic_truth import preprocess_with_dynamic_truth
from network_perturbation import apply_prior_to_model_data, prepare_dynamic_lr_inputs_in_memory, save_kernel_density_from_adata
from quantitative_analysis import ORIGINAL_METRICS, add_scc_aliases, calculate_network_metrics, calculate_velocity_metrics, reset_results_dir, save_and_print, save_slide_results


def set_seed(seed):
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    random.seed(seed)
    np.random.seed(seed)


def get_paths(slide_num):
    input_dir = os.path.join(SIMULATION_DIR, "newInput", DATASET_NAME, f"slide_{slide_num}")
    truth_dir = os.path.join(SIMULATION_DIR, "data", DATASET_NAME, f"slide_{slide_num}")
    files = {
        "count_file": "raw_expression_mtx.csv",
        "meta_file": "pseudotime_value.csv",
        "loca_file": "cell_location.csv",
        "LR_link_file": "LR_links.csv",
        "TFTG_link_file": "TFTG_links.csv",
        "LRTF_score_file": "TFLR_score/",
        "TF_activity_file": "TF_activity_groundtruth_mtx.csv",
        "LRTF_para_file": "LRTF_paras.csv",
        "TFTG_para_file": "TFTG_paras.csv",
    }
    paths = {key: os.path.join(input_dir, fname) for key, fname in files.items()}
    paths["dynamic_truth_dir"] = truth_dir
    return paths


def plot_stream(
    adata,
    title,
    save_name,
    visualize_dir,
    color_key="velocity_pseudotime",
):
    scv.settings.figdir = visualize_dir
    adata_spa = adata.copy()

    scv.pp.neighbors(
    adata_spa,
    n_neighbors=30,
    n_pcs=None,
    use_rep="spatial",
    method="sklearn",
    )

    scv.tl.velocity_graph(adata_spa, basis="spatial", vkey="velocity", xkey="Imputate", n_jobs=1)
    if color_key == "velocity_pseudotime":
        scv.tl.velocity_pseudotime(
            adata_spa,
            # root_key=int(adata_spa.uns["iroot"]),
        )
    scv.pl.velocity_embedding_stream(
        adata_spa,
        basis="spatial",
        color=color_key,
        title=title,
        cmap="gnuplot",
        density=2,
        smooth=0.5,
        cutoff_perc=0,
        save=save_name,
    )
    return adata_spa


def run_model(
    paths,
    slide_dir,
    label,
    title,
    train_mod,
    input_mod,
    pre_mod,
    plot_mod,
    eval_mod,
    use_dynamic_lr=False,
    prepared_adata=None,
    network_prior=None,
    raw_lr_signal=None,
    kernel_density=False,
):
    model_dir = os.path.join(slide_dir, label, "trained_model")
    visualize_dir = os.path.join(slide_dir, "visualize") + os.sep
    os.makedirs(model_dir, exist_ok=True)
    os.makedirs(visualize_dir, exist_ok=True)

    adata = prepared_adata if prepared_adata is not None else preprocess_with_dynamic_truth(pre_mod, paths)
    iroot = np.argmin(adata.obs["groundTruth_psd"])
    print("The index of root cell is:", iroot)
    if "iroot" not in adata.uns or int(adata.uns["iroot"]) != int(iroot):
        adata = input_mod.root_cell(adata, select_root=int(iroot))
    torch.save(adata, os.path.join(model_dir, "pp_adata.pt"))
    print(adata)

    data = input_mod.PrepareData(adata, hidden_dims=[6, 6, 6])
    if network_prior is not None:
        if raw_lr_signal is None:
            raise ValueError("raw_lr_signal is required for a perturbed prior")
        data = apply_prior_to_model_data(data, raw_lr_signal, network_prior)
    if use_dynamic_lr:
        if network_prior is None:
            demo_lr_inputs = prepare_simulation_demo_lr_inputs(
                adata,
                output_dir=os.path.join(model_dir, "dynamic_lr_inputs"),
                tftg_link_file=paths["TFTG_link_file"],
            )
        else:
            demo_lr_inputs = prepare_dynamic_lr_inputs_in_memory(network_prior)
        expected_tf_lr_mask = demo_lr_inputs.pop("expected_tf_lr_mask")
        dynamic_lr = TrainableLambdaDiffTFLRScore(
            adata=adata,
            # Raw simulation coordinates stay in grid units. One grid step
            # represents one 10-um cell diameter for the generic Python API.
            scale_factor=10.0,
            cell_diameter_um=10.0,
            **demo_lr_inputs,
        )
        if dynamic_lr.N_LRs != data[2].shape[2]:
            raise RuntimeError(
                f"Demo dynamic LR dimension={dynamic_lr.N_LRs} does not match model LR dimension={data[2].shape[2]}"
            )
        if not np.array_equal(
            dynamic_lr.tf_lr_mask.detach().cpu().numpy() > 0,
            expected_tf_lr_mask,
        ):
            raise RuntimeError("Demo dynamic LR TF-LR mask does not match the simulation input")
        model = train_mod.SpatialVelocity(
            *data, lr=0.1, Lambda=0.1, tflr_score_fn=dynamic_lr
        )
        if model.tflr_score_fn is None:
            raise RuntimeError("modify model was requested with dynamic LR but received a static LR model")
        optimizer_parameters = {
            id(parameter)
            for group in model.optimizer_Adam.param_groups
            for parameter in group["params"]
        }
        required_parameters = {
            "eta_lr": model.raw_eta_lr,
            "d_lr": model.d_lr_raw,
            "lambda_diff": model.tflr_score_fn.lambda_diff_raw,
        }
        missing_parameters = [
            name for name, parameter in required_parameters.items()
            if id(parameter) not in optimizer_parameters
        ]
        if missing_parameters:
            raise RuntimeError(
                f"Demo dynamic LR parameters are not registered in the optimizer: {missing_parameters}"
            )
    else:
        model = train_mod.SpatialVelocity(*data, lr=0.1, Lambda=0.1)
    _, loss_adam = model.train(200)
    plot_mod.plotLossAdam(loss_adam, model_dir)

    adata_copy = adata[:, adata.var["TGs"].astype(bool)]
    adata_velo = input_mod.get_raw_velo(adata_copy, model)
    if use_dynamic_lr:
        required_dynamic_outputs = {"state_x", "velocity_x", "input_u_lr"}
        missing_outputs = required_dynamic_outputs.difference(adata_velo.obsm)
        if missing_outputs or not adata_velo.uns.get("dynamic_lr", {}).get("enabled", False):
            raise RuntimeError(
                "modify dynamic LR outputs were not exported: "
                f"missing={sorted(missing_outputs)}"
            )
    input_mod.save_model_and_data(model, adata_velo, model_dir)

    adata_spa = plot_stream(adata_velo, title, f"{label}_spatial_embedding_stream", visualize_dir)
    # Match the original apply_in_simutionData evaluation protocol: reconstruct
    # TG velocity in Python from ground-truth TF activity, TF-TG parameters, and
    # the imputed TG expression instead of reading MATLAB's exported dz/dt.
    adata_gdt = pre_mod.calculate_groundTruth_velo_v0(adata)
    adata_spa.layers["groundTruth_velo"] = adata_gdt.layers["groundTruth_velo"]
    correlation = eval_mod.calculate_Spearman(adata_spa)
    mse = eval_mod.calculate_mse(adata_spa)
    if kernel_density:
        save_kernel_density_from_adata(adata_spa, correlation, mse, model_dir, f"fan {label}")
    scores = dict(zip(ORIGINAL_METRICS, correlation + mse))
    add_scc_aliases(scores)
    scores.update(calculate_velocity_metrics(adata_spa.layers["groundTruth_velo"], adata_spa.layers["velocity"]))
    scores.update(calculate_network_metrics(model, paths["LRTF_para_file"], paths["TFTG_para_file"]))
    return scores


def plot_simu(paths, slide_dir, prepared_adata=None):
    visualize_dir = os.path.join(slide_dir, "visualize") + os.sep
    os.makedirs(visualize_dir, exist_ok=True)
    adata = prepared_adata.copy() if prepared_adata is not None else preprocess_with_dynamic_truth(base_pre, paths)
    iroot = np.argmin(adata.obs["groundTruth_psd"])
    adata = base_input.root_cell(adata, select_root=int(iroot))
    adata_gdt = base_pre.calculate_groundTruth_velo_v0(adata)
    adata_gdt.layers["velocity"] = adata_gdt.layers["groundTruth_velo"]
    plot_stream(
        adata_gdt,
        "simu",
        "simu_spatial_embedding_stream",
        visualize_dir,
        color_key="groundTruth_psd",
    )


if __name__ == "__main__":
    start_time = time.time()
    results = []
    results_dir = os.path.join(SIMULATION_DIR, RESULTS_ROOT, DATASET_NAME)
    reset_results_dir(results_dir, os.path.join(SIMULATION_DIR, RESULTS_ROOT))

    for i in range(10):
        slide_num = i + 1
        paths = get_paths(slide_num)
        slide_dir = os.path.join(results_dir, f"slide_{slide_num}")
        slide_results = []

        print(f"========================================Training slide{slide_num}=====================================")
        plot_simu(paths, slide_dir)
        set_seed(SEED)
        scores = run_model(
            paths,
            slide_dir,
            "nonlinear",
            "nonlinear",
            nonlinear_train,
            nonlinear_input,
            nonlinear_pre,
            nonlinear_plot,
            nonlinear_eval,
            use_dynamic_lr=False,
        )
        result = {"slide": slide_num, "model": "nonlinear", **scores}
        slide_results.append(result)
        results.append(result)
        save_slide_results(slide_results, slide_dir)
        set_seed(SEED)
        scores = run_model(
            paths,
            slide_dir,
            "static",
            "static",
            static_train,
            static_input,
            static_pre,
            static_plot,
            static_eval,
            use_dynamic_lr=False,
        )
        result = {"slide": slide_num, "model": "static", **scores}
        slide_results.append(result)
        results.append(result)
        save_slide_results(slide_results, slide_dir)
        set_seed(SEED)
        scores = run_model(
            paths,
            slide_dir,
            "dynamic",
            "dynamic",
            modify_train,
            modify_input,
            modify_pre,
            modify_plot,
            modify_eval,
            use_dynamic_lr=True,
        )
        result = {"slide": slide_num, "model": "dynamic", **scores}
        slide_results.append(result)
        results.append(result)
        save_slide_results(slide_results, slide_dir)

    end_time = time.time()
    save_and_print(results, results_dir)
    run_time = (end_time - start_time) / 60
    print(f"Running time is: {run_time} mins")
