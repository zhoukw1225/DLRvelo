"""Run Simulation prior perturbations by opening this file and clicking Run in VS Code."""
import torch  # Initialize PyTorch before NumPy/Pandas on Windows.

import importlib.util
import json
import os
from functools import lru_cache

import numpy as np

from network_perturbation import (
    LAYERS,
    calculate_unmasked_lr_signal,
    perturb_prior,
    read_true_prior,
)
from quantitative_analysis import reset_results_dir, save_and_print, save_slide_results


SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
SIMULATION_DIR = os.path.join(os.path.abspath(os.path.join(SCRIPT_DIR, "..", "..")), "simulationData")

# Edit these values here, then run this file directly in VS Code.
DATASETS = (
    "fan", 
    "spiral",
)
SLIDES = range(1, 11)             # Slides 1 through 10 for each geometry.
MODE = "both"                     # "both", "add", or "remove".
FRACTION = 0.1                    # With "both": add 10% AND remove 10% per layer.
SEED = 10  # TODO: 需要自行替换随机种子；网络扰动和模型训练使用同一个 seed。
LAYERS_TO_PERTURB = LAYERS        # ("lig_rec", "rec_tf", "tf_tg").
CHECK_ONLY = False                # True checks inputs without training.


@lru_cache(maxsize=2)
def _load_geometry(dataset):
    if dataset not in ("fan", "spiral"):
        raise ValueError("dataset must be 'fan' or 'spiral'")
    filename = "2_runCCCvelo_on_Fan_data.py" if dataset == "fan" else "2_runCCCvelo_on_Spiral_data.py"
    spec = importlib.util.spec_from_file_location(f"sim_{dataset}_runner", os.path.join(SCRIPT_DIR, filename))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _prepare_experiment(dataset, slide, mode, fraction, perturb_seed, layers):
    input_dir = os.path.join(SIMULATION_DIR, "newInput", f"dynamic_lr_{dataset}", f"slide_{slide}")
    files = {
        "count_file": "raw_expression_mtx.csv",
        "loca_file": "cell_location.csv",
        "LR_link_file": "LR_links.csv",
        "LRTF_para_file": "LRTF_paras.csv",
        "TFTG_para_file": "TFTG_paras.csv",
    }
    paths = {key: os.path.join(input_dir, filename) for key, filename in files.items()}
    cached_adata = os.path.join(
        SIMULATION_DIR, "results_compare", f"dynamic_lr_{dataset}",
        f"slide_{slide}", "static", "trained_model", "pp_adata.pt",
    )
    if not os.path.isfile(cached_adata):
        raise FileNotFoundError(
            f"Simulation preprocessed AnnData is missing: {cached_adata}. "
            "Run the ordinary Simulation experiment once to create this cache."
        )
    adata = torch.load(cached_adata, map_location="cpu", weights_only=False)
    print(f"Loaded cached preprocessed slide: {cached_adata}", flush=True)
    root = int(np.argmin(adata.obs["groundTruth_psd"]))
    if "iroot" not in adata.uns or int(adata.uns["iroot"]) != root:
        raise ValueError("cached Simulation root cell does not match pseudotime truth")
    truth = read_true_prior(adata, paths)
    raw_lr_signal = calculate_unmasked_lr_signal(
        adata, truth.lr_names, paths["count_file"], paths["loca_file"]
    )
    print("Reconstructed all candidate LR scores in memory", flush=True)
    original_score = np.asarray(adata.obsm["TFLR_signaling_score"])
    reconstructed = raw_lr_signal[:, None, :] * truth.tf_lr_mask[None, :, :]
    if not np.allclose(original_score, reconstructed, rtol=1e-5, atol=1e-8):
        maximum = float(np.max(np.abs(original_score - reconstructed)))
        raise ValueError(f"in-memory LR scores disagree with preprocessed input (max error={maximum:.6g})")
    prior = perturb_prior(truth, mode, fraction, perturb_seed, layers=layers)
    return adata, raw_lr_signal, truth, prior


def run_perturbation_experiment(
    dataset="fan",
    slide=1,
    mode="both",
    fraction=0.2,
    perturb_seed=SEED,  # TODO: 需要自行替换时修改文件开头的 SEED。
    layers=LAYERS,
    check_only=False,
):
    """Reuse preprocessed inputs and compare the configured models to fixed truth."""
    if dataset not in ("fan", "spiral"):
        raise ValueError("dataset must be 'fan' or 'spiral'")
    if not 1 <= int(slide) <= 10:
        raise ValueError("slide must be between 1 and 10")
    if isinstance(layers, str):
        layers = (layers,)
    layers = tuple(layers)
    adata, raw_lr_signal, truth, prior = _prepare_experiment(
        dataset, int(slide), mode, float(fraction), int(perturb_seed), layers
    )
    metadata = {
        "dataset": dataset,
        "slide": int(slide),
        "mode": mode,
        "fraction": float(fraction),
        "perturb_seed": int(perturb_seed),
        "layers": list(layers),
        "changed_edges": list(prior.changed_edges),
        "true_counts": {
            "lig_rec": int(truth.lig_rec.sum()),
            "rec_tf": int(truth.rec_tf.sum()),
            "tf_tg": int(truth.tf_tg.sum()),
        },
        "prior_counts": {
            "lig_rec": int(prior.lig_rec.sum()),
            "rec_tf": int(prior.rec_tf.sum()),
            "tf_tg": int(prior.tf_tg.sum()),
        },
        "true_tf_lr_mask": truth.tf_lr_mask.astype(int).tolist(),
        "prior_tf_lr_mask": prior.tf_lr_mask.astype(int).tolist(),
        "true_tg_tf_mask": truth.tg_tf_mask.astype(int).tolist(),
        "prior_tg_tf_mask": prior.tg_tf_mask.astype(int).tolist(),
    }
    print(json.dumps(metadata, indent=2), flush=True)
    if check_only:
        return metadata

    geometry = _load_geometry(dataset)
    geometry.SEED = int(perturb_seed)
    paths = geometry.get_paths(int(slide))
    result_root = os.path.join(geometry.SIMULATION_DIR, "results_network_perturbation")
    slide_dir = os.path.join(result_root, f"dynamic_lr_{dataset}", f"slide_{int(slide)}")
    os.makedirs(slide_dir, exist_ok=True)
    with open(os.path.join(slide_dir, "network_prior.json"), "w", encoding="utf-8") as output:
        json.dump(metadata, output, indent=2)

    geometry.plot_simu(paths, slide_dir, prepared_adata=adata)

    models = (
        ("static", geometry.SEED, geometry.static_train, geometry.static_input, geometry.static_pre,
         geometry.static_plot, geometry.static_eval, False),
        ("nonlinear", geometry.SEED, geometry.nonlinear_train, geometry.nonlinear_input,
         geometry.nonlinear_pre, geometry.nonlinear_plot, geometry.nonlinear_eval, False),
        ("dynamic", geometry.SEED, geometry.modify_train, geometry.modify_input, geometry.modify_pre,
         geometry.modify_plot, geometry.modify_eval, True),
    )
    results = []
    for label, model_seed, train_mod, input_mod, pre_mod, plot_mod, eval_mod, dynamic in models:
        geometry.set_seed(int(model_seed))
        scores = geometry.run_model(
            paths, slide_dir, label, label, train_mod, input_mod, pre_mod,
            plot_mod, eval_mod, use_dynamic_lr=dynamic, prepared_adata=adata,
            network_prior=prior, raw_lr_signal=raw_lr_signal,
            kernel_density=True,
        )
        results.append({
            "slide": int(slide), "model": label, **scores,
        })
        save_slide_results(results, slide_dir)
    return {"metadata": metadata, "results": results, "output_dir": slide_dir}


def run_all_perturbation_experiments(
    datasets=("fan", "spiral"),
    slides=range(1, 11),
    mode="both",
    fraction=0.2,
    perturb_seed=SEED,  # TODO: 需要自行替换时修改文件开头的 SEED。
    layers=LAYERS,
    check_only=False,
):
    """Replace each dataset's perturbation results and summarize its slides."""
    datasets = tuple(datasets)
    slides = tuple(slides)
    if any(dataset not in ("fan", "spiral") for dataset in datasets):
        raise ValueError("datasets must contain only 'fan' and 'spiral'")
    if any(not 1 <= int(slide) <= 10 for slide in slides):
        raise ValueError("slides must be between 1 and 10")
    layers = (layers,) if isinstance(layers, str) else tuple(layers)
    outputs = {}
    for dataset in datasets:
        results_root = os.path.join(SIMULATION_DIR, "results_network_perturbation")
        dataset_dir = os.path.join(results_root, f"dynamic_lr_{dataset}")
        if not check_only:
            reset_results_dir(dataset_dir, results_root)
        results = []
        for slide in slides:
            print(
                f"[{dataset} slide {slide}] {mode} {fraction:.0%} prior perturbation "
                f"(seed {int(perturb_seed)})", flush=True,
            )
            outcome = run_perturbation_experiment(
                dataset=dataset, slide=slide, mode=mode, fraction=fraction,
                perturb_seed=perturb_seed, layers=layers, check_only=check_only,
            )
            if not check_only:
                results.extend(outcome["results"])
        if check_only:
            outputs[dataset] = {"checked_slides": list(slides)}
            continue
        with open(os.path.join(dataset_dir, "experiment.json"), "w", encoding="utf-8") as output:
            json.dump({
                "dataset": dataset, "mode": mode, "fraction": float(fraction),
                "perturb_seed": int(perturb_seed),
                "layers": list(layers),
            }, output, indent=2)
        save_and_print(results, dataset_dir)
        outputs[dataset] = {"results": results, "summary_dir": dataset_dir}
    return outputs


def main():
    run_all_perturbation_experiments(
        datasets=DATASETS, slides=SLIDES, mode=MODE, fraction=FRACTION,
        perturb_seed=SEED,
        layers=LAYERS_TO_PERTURB, check_only=CHECK_ONLY,
    )


if __name__ == "__main__":
    main()
