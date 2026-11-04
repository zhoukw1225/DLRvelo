import torch  # Initialize PyTorch before NumPy/Pandas on Windows.
import os
import sys

from openpyxl import load_workbook


SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
ANALYSIS_DIR = os.path.abspath(os.path.join(SCRIPT_DIR, ".."))
if ANALYSIS_DIR not in sys.path:
    sys.path.insert(0, ANALYSIS_DIR)
CCCVELO_DIR = os.path.abspath(os.path.join(SCRIPT_DIR, "..", ".."))
SIMULATION_DIR = os.path.join(CCCVELO_DIR, "simulationData")
RESULTS_ROOT = os.path.join(SIMULATION_DIR, "results_compare")
DATASETS = ("dynamic_lr_spiral", "dynamic_lr_fan")

from quantitative_analysis import add_scc_aliases, calculate_network_metrics, save_and_print


def read_slide_metrics(filename):
    workbook = load_workbook(filename, read_only=True, data_only=True)
    rows = list(workbook["Metrics"].values)
    workbook.close()
    return [dict(zip(rows[0], row)) for row in rows[1:] if str(row[0]).isdigit()]


def main():
    for dataset in DATASETS:
        output_dir = os.path.join(RESULTS_ROOT, dataset)
        results = []
        for slide in range(1, 11):
            slide_dir = os.path.join(output_dir, f"slide_{slide}")
            rows = read_slide_metrics(os.path.join(slide_dir, "quantitative_metrics.xlsx"))
            input_dir = os.path.join(SIMULATION_DIR, "newInput", dataset, f"slide_{slide}")
            for row in rows:
                add_scc_aliases(row)
                model_file = os.path.join(slide_dir, row["model"], "trained_model", "model_spa_velo.pth")
                model = torch.load(model_file, weights_only=False)
                row.update(calculate_network_metrics(
                    model,
                    os.path.join(input_dir, "LRTF_paras.csv"),
                    os.path.join(input_dir, "TFTG_paras.csv"),
                ))
                results.append(row)
                print(dataset, slide, row["model"], row["auroc"], row["auprc"], flush=True)
        save_and_print(results, output_dir)


if __name__ == "__main__":
    main()
