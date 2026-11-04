import torch  # Initialize PyTorch before NumPy/Pandas on Windows.
import os
import shutil
from statistics import fmean, stdev

import numpy as np
from openpyxl import Workbook
from openpyxl.styles import Alignment, Font, PatternFill
from openpyxl.utils import get_column_letter
from openpyxl.worksheet.table import Table, TableStyleInfo
from sklearn.metrics import average_precision_score, roc_auc_score


ORIGINAL_METRICS = (
    "pseudotime_spearman",
    "velocity_spearman",
    "pseudotime_mse",
    "velocity_mse",
)
SCC_METRICS = ("pseudotime_scc", "velocity_scc")
VELOCITY_VECTOR_METRICS = (
    "relative_frobenius_error",
    "mean_cosine_similarity",
    "mean_angle_error_degrees",
    "magnitude_relative_error",
)
NETWORK_METRICS = ("auroc", "auprc")
METRICS = ORIGINAL_METRICS + SCC_METRICS + VELOCITY_VECTOR_METRICS + NETWORK_METRICS


def add_scc_aliases(scores):
    scores["pseudotime_scc"] = scores["pseudotime_spearman"]
    scores["velocity_scc"] = scores["velocity_spearman"]
    return scores


def reset_results_dir(output_dir, results_root):
    """Start one dataset run from an empty, direct child of the configured results root."""
    output_dir = os.path.realpath(output_dir)
    results_root = os.path.realpath(results_root)
    if os.path.dirname(output_dir) != results_root:
        raise ValueError(f"refusing to clear unexpected results path: {output_dir}")
    if os.path.isdir(output_dir):
        shutil.rmtree(output_dir)
    os.makedirs(output_dir)
    print("Cleared previous dataset results:", output_dir)


def calculate_velocity_metrics(ground_truth, predicted, eps=1e-12):
    """Compare cell-by-gene velocity matrices, separating total, direction, and magnitude errors."""
    ground_truth = np.asarray(ground_truth, dtype=float)
    predicted = np.asarray(predicted, dtype=float)
    if ground_truth.ndim != 2 or ground_truth.shape != predicted.shape:
        raise ValueError("ground_truth and predicted must be finite 2D arrays with the same shape")
    if not np.isfinite(ground_truth).all() or not np.isfinite(predicted).all():
        raise ValueError("ground_truth and predicted must be finite 2D arrays with the same shape")

    ground_norm = np.linalg.norm(ground_truth, "fro")
    if ground_norm <= eps:
        raise ValueError("velocity metrics require at least one non-zero ground-truth velocity")

    ground_speed = np.linalg.norm(ground_truth, axis=1)
    predicted_speed = np.linalg.norm(predicted, axis=1)
    valid = ground_speed > eps

    # Direction is undefined for true zero vectors. A zero prediction for a moving cell has cosine 0.
    cosine = np.zeros(valid.sum(), dtype=float)
    predicted_nonzero = predicted_speed[valid] > eps
    cosine[predicted_nonzero] = np.sum(
        ground_truth[valid][predicted_nonzero] * predicted[valid][predicted_nonzero], axis=1
    ) / (ground_speed[valid][predicted_nonzero] * predicted_speed[valid][predicted_nonzero])
    cosine = np.clip(cosine, -1.0, 1.0)

    return {
        "relative_frobenius_error": np.linalg.norm(predicted - ground_truth, "fro") / ground_norm,
        "mean_cosine_similarity": np.mean(cosine),
        "mean_angle_error_degrees": np.mean(np.degrees(np.arccos(cosine))),
        "magnitude_relative_error": np.linalg.norm(predicted_speed - ground_speed) / np.linalg.norm(ground_speed),
    }


def calculate_network_metrics(model, lrtf_parameter_file, tftg_parameter_file):
    """Score the mean absolute LR->TG Jacobian against the simulated non-zero topology."""
    import torch

    x = model.TFLR_allscore
    t = model.assign_latenttime()[1].detach().reshape(-1, 1, 1)
    y = model.solve_ym(t.reshape(-1)).detach()
    v1, k1 = model.V1.detach(), model.K1.detach()
    v2, k2 = model.V2.detach(), model.K2.detach()
    regulate = model.regulate.detach()

    # Network metrics are evaluation-only.  In the nonlinear model the Hill
    # exponent is learnable, so its derivative carries a computation graph
    # unless gradient tracking is disabled explicitly.
    with torch.no_grad():
        if hasattr(model, "lr_tf_response_derivative"):
            lr_tf_derivative = model.lr_tf_response_derivative(v1, k1, x)
        else:
            lr_tf_derivative = v1 * k1 / (k1 + x).pow(2)
        jac_lrtf = torch.where(
            x > 0,
            (t / 2) * model.TFs_expr[:, :, None] * lr_tf_derivative,
            torch.zeros_like(x),
        )
        jac_tftg = (
            v2[None, :, :] * k2[None, :, :] * regulate[None, :, :]
            / (k2[None, :, :] + regulate[None, :, :] * y[:, None, :]).pow(2)
        )
        prediction = (
            torch.bmm(jac_tftg.float(), jac_lrtf.float())
            .abs()
            .mean(0)
            .detach()
            .cpu()
            .numpy()
        )

    lrtf = np.genfromtxt(lrtf_parameter_file, delimiter=",", skip_header=1)
    tftg = np.genfromtxt(tftg_parameter_file, delimiter=",", skip_header=1)
    truth = (
        (np.abs(tftg[:model.N_TFs]).T > 0).astype(int)
        @ (np.abs(lrtf[:model.N_LRs]).T > 0).astype(int)
    ) > 0
    if prediction.shape != truth.shape or np.unique(truth).size != 2:
        raise ValueError(
            f"invalid LR->TG recovery inputs: prediction={prediction.shape}, "
            f"truth={truth.shape}, classes={np.unique(truth).tolist()}"
        )
    return {
        "auroc": roc_auc_score(truth.ravel(), prediction.ravel()),
        "auprc": average_precision_score(truth.ravel(), prediction.ravel()),
    }


def plot_comparisons(results, output_dir):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plots = (
        ("scc_comparison", SCC_METRICS, ("Pseudotime", "Velocity"), "Spearman correlation coefficient (SCC)"),
        ("network_recovery_comparison", NETWORK_METRICS, ("AUROC", "AUPRC"), "Value"),
    )
    models = tuple(dict.fromkeys(row["model"] for row in results))
    colors = ("#4472C4", "#70AD47", "#A64CA6", "#ED7D31")
    for filename, metrics, labels, ylabel in plots:
        if any(metric not in row for row in results for metric in metrics):
            continue
        x = np.arange(len(metrics), dtype=float)
        width = min(0.8 / max(len(models), 1), 0.34)
        fig, ax = plt.subplots(figsize=(6.4, 5.2))
        for index, model in enumerate(models):
            rows = [row for row in results if row["model"] == model]
            values = np.array([[float(row[metric]) for row in rows] for metric in metrics])
            means = values.mean(axis=1)
            errors = values.std(axis=1, ddof=1) if values.shape[1] > 1 else np.zeros(len(metrics))
            positions = x + (index - (len(models) - 1) / 2) * width
            display_name = {
                "static": "Static",
                "nonlinear": "Static-Nonlinear",
                "dynamic": "Dynamic",
            }.get(model, model)
            ax.bar(positions, means, width, yerr=errors, capsize=4, label=display_name, color=colors[index])
            for metric_index, position in enumerate(positions):
                jitter = np.linspace(-0.06, 0.06, values.shape[1]) if values.shape[1] > 1 else np.zeros(1)
                ax.scatter(position + jitter, values[metric_index], s=16, color="black", alpha=0.55, zorder=3)
        ax.set_xticks(x, labels)
        ax.set_ylabel(ylabel)
        ax.legend(frameon=False)
        ax.spines[["top", "right"]].set_visible(False)
        fig.tight_layout()
        for extension in ("png", "pdf"):
            fig.savefig(os.path.join(output_dir, f"{filename}.{extension}"), dpi=300)
        plt.close(fig)


def _metric_names(results):
    if not results or "slide" not in results[0] or "model" not in results[0]:
        raise ValueError("results must contain slide and model fields")
    return tuple(name for name in results[0] if name not in ("slide", "model"))


def summarize(results):
    metrics = _metric_names(results)
    summaries = []
    for model in dict.fromkeys(row["model"] for row in results):
        model_rows = [row for row in results if row["model"] == model]
        for statistic in ("mean", "std"):
            row = {"slide": statistic, "model": model}
            for metric in metrics:
                values = [float(item[metric]) for item in model_rows]
                row[metric] = fmean(values) if statistic == "mean" else (stdev(values) if len(values) > 1 else 0.0)
            summaries.append(row)
    return summaries


def summarize_nonnegative(results):
    """Summarize errors after excluding runs with a negative matching Spearman score."""
    metrics = _metric_names(results)
    summaries = []
    for model in dict.fromkeys(row["model"] for row in results):
        model_rows = [row for row in results if row["model"] == model]
        valid_rows = {
            "pseudotime": [row for row in model_rows if float(row.get("pseudotime_scc", row["pseudotime_spearman"])) >= 0],
            "velocity": [row for row in model_rows if float(row.get("velocity_scc", row["velocity_spearman"])) >= 0],
        }
        counts = {
            f"{kind}_{name}_n": len(rows) if name == "valid" else len(model_rows) - len(rows)
            for kind, rows in valid_rows.items()
            for name in ("valid", "negative")
        }
        counts.update({
            f"{kind}_negative_rate": counts[f"{kind}_negative_n"] / len(model_rows)
            for kind in valid_rows
        })
        for statistic in ("mean", "std"):
            row = {"model": model, "statistic": f"nonnegative_{statistic}", **counts}
            for metric in metrics:
                if metric in NETWORK_METRICS:
                    metric_rows = model_rows
                else:
                    kind = "pseudotime" if metric.startswith("pseudotime_") else "velocity"
                    metric_rows = valid_rows[kind]
                values = [float(item[metric]) for item in metric_rows]
                row[metric] = None if not values else (
                    fmean(values) if statistic == "mean" else (stdev(values) if len(values) > 1 else 0.0)
                )
            summaries.append(row)
    return summaries


def _write_table(sheet, rows, table_name):
    fieldnames = tuple(rows[0])
    if any(set(row) != set(fieldnames) for row in rows):
        raise ValueError("all result rows must contain the same fields")

    sheet.append(fieldnames)
    for row in rows:
        values = []
        for name in fieldnames:
            value = row[name]
            if isinstance(value, np.generic):
                value = value.item()
            if name == "slide" and str(value).isdigit():
                value = int(value)
            values.append(value)
        sheet.append(values)

    sheet.freeze_panes = "C2"
    sheet.sheet_view.showGridLines = False
    for cell in sheet[1]:
        cell.font = Font(bold=True, color="FFFFFF")
        cell.fill = PatternFill("solid", fgColor="1F4E78")
        cell.alignment = Alignment(horizontal="center")
    for index, name in enumerate(fieldnames, start=1):
        if name.endswith("_rate"):
            number_format = "0.0%"
        elif name.endswith("_n"):
            number_format = "0"
        elif name not in ("slide", "model", "statistic"):
            number_format = "0.000000"
        else:
            number_format = None
        if number_format:
            for cell in list(sheet.columns)[index - 1][1:]:
                cell.number_format = number_format
        width = max(len(name) + 2, *(len(str(sheet.cell(row=row, column=index).value)) + 2 for row in range(2, sheet.max_row + 1)))
        sheet.column_dimensions[get_column_letter(index)].width = min(max(width, 10), 32)

    table = Table(displayName=table_name, ref=f"A1:{get_column_letter(len(fieldnames))}{sheet.max_row}")
    table.tableStyleInfo = TableStyleInfo(name="TableStyleMedium2", showRowStripes=True, showColumnStripes=False)
    sheet.add_table(table)


def _save_excel(results, output_file, nonnegative_summaries=None):
    workbook = Workbook()
    sheet = workbook.active
    sheet.title = "Metrics"
    _write_table(sheet, results, "MetricsTable")
    if nonnegative_summaries:
        _write_table(workbook.create_sheet("Nonnegative summary"), nonnegative_summaries, "NonnegativeSummaryTable")

    os.makedirs(os.path.dirname(output_file), exist_ok=True)
    temporary_file = output_file + ".tmp"
    workbook.save(temporary_file)
    os.replace(temporary_file, output_file)


def save_slide_results(results, slide_dir):
    output_file = os.path.join(slide_dir, "quantitative_metrics.xlsx")
    _save_excel(results, output_file)
    print("Slide metrics saved to:", output_file)


def save_and_print(results, output_dir):
    metrics = _metric_names(results)
    summaries = summarize(results)
    nonnegative_summaries = summarize_nonnegative(results)
    output_file = os.path.join(output_dir, "quantitative_metrics.xlsx")
    _save_excel(results + summaries, output_file, nonnegative_summaries)
    plot_comparisons(results, output_dir)

    print("\n================ Per-slide quantitative results ================")
    for row in results:
        values = " ".join(f"{metric}={float(row[metric]):.6g}" for metric in metrics)
        print(f"slide={row['slide']} model={row['model']} {values}")

    print("\n================ Quantitative summary ================")
    for row in summaries:
        values = " ".join(f"{metric}={float(row[metric]):.6g}" for metric in metrics)
        print(f"model={row['model']} {row['slide']} {values}")

    print("\n================ Nonnegative-Spearman summary ================")
    for row in nonnegative_summaries:
        values = " ".join(
            f"{metric}={'NA' if row[metric] is None else f'{float(row[metric]):.6g}'}"
            for metric in metrics
        )
        print(
            f"model={row['model']} {row['statistic']} "
            f"pseudotime_negative={row['pseudotime_negative_n']}/{len([item for item in results if item['model'] == row['model']])} "
            f"velocity_negative={row['velocity_negative_n']}/{len([item for item in results if item['model'] == row['model']])} "
            f"{values}"
        )
    print("Metrics saved to:", output_file)
