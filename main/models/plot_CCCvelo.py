import torch  # Initialize PyTorch before NumPy/Pandas on Windows.
import numpy as np

import matplotlib.pyplot as plt
plt.switch_backend('agg')
import scvelo as scv
import matplotlib.cm as cm
import scipy
import os
import copy
import anndata as ad
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.patches import FancyArrowPatch


def _save_and_maybe_display(fig, save_path=None, show_plots=True):
    if save_path:
        fig.savefig(save_path, bbox_inches='tight', dpi=300)
        print(f"[plot saved] {save_path}")
    if show_plots:
        try:
            from IPython.display import display
            display(fig)
        except Exception:
            plt.show()
    plt.close(fig)


def _as_list(names, length, prefix):
    if names is None:
        return [f"{prefix}_{i}" for i in range(length)]
    names = list(names)
    if len(names) != length:
        return [f"{prefix}_{i}" for i in range(length)]
    return [str(x) for x in names]


def _format_lr_name(lr):
    if isinstance(lr, (tuple, list)) and len(lr) >= 2:
        return f"{lr[0]}-{lr[1]}"
    return str(lr)


def _get_tg_names(adata, n_tg):
    if adata is not None and getattr(adata, "n_vars", 0) == n_tg:
        return _as_list(adata.var_names, n_tg, "TG")
    if adata is not None and "TGs" in adata.var:
        tg_names = list(adata.var_names[adata.var["TGs"].astype(bool)])
        return _as_list(tg_names, n_tg, "TG")
    return _as_list(None, n_tg, "TG")


def _get_lr_names(adata, model, n_lr):
    if model is not None and hasattr(model, "tflr_score_fn") and hasattr(model.tflr_score_fn, "lr_pairs"):
        return _as_list([_format_lr_name(x) for x in model.tflr_score_fn.lr_pairs], n_lr, "LR")
    if adata is not None:
        velo_para = adata.uns.get("velo_para", {}) if hasattr(adata, "uns") else {}
        if "lr_names" in velo_para:
            return _as_list(velo_para["lr_names"], n_lr, "LR")
    return _as_list(None, n_lr, "LR")


def _to_numpy(x):
    if x is None:
        return None
    if isinstance(x, torch.Tensor):
        return x.detach().cpu().numpy()
    return np.asarray(x)


def _get_fit_t(adata, model=None):
    if adata is not None and "fit_t" in adata.obs:
        return np.asarray(adata.obs["fit_t"], dtype=float)
    if model is not None:
        return _to_numpy(model.assign_latenttime()[1]).astype(float)
    raise ValueError("fit_t is missing from adata.obs and no model was provided.")


def _get_cluster_values(adata):
    if adata is None or "Cluster" not in adata.obs:
        return np.asarray(["all"] * adata.n_obs)
    return adata.obs["Cluster"].astype(str).to_numpy()


def _select_top_indices(score, top_n):
    score = np.asarray(score, dtype=float)
    order = np.argsort(np.nan_to_num(score, nan=-np.inf))[::-1]
    order = order[np.isfinite(score[order])]
    return order[:min(int(top_n), len(order))]


def export_xode_visualization_state(adata, model, verbose=True):
    """Attach xODE state, velocity, and speed summaries to an AnnData copy."""
    if model is None:
        raise ValueError("export_xode_visualization_state requires a trained model.")
    out = adata.copy()
    device = model.TGs_expr.device
    z_dnn, dz_dt = model.net_z()
    if hasattr(model, "_assign_latenttime_from_z"):
        _, fit_t_torch, time_weights = model._assign_latenttime_from_z(z_dnn)
        z_pred_exp = time_weights.transpose(0, 1) @ z_dnn
        dz_dt_pred = time_weights.transpose(0, 1) @ dz_dt
    else:
        _, fit_t_torch = model.assign_latenttime()
        z_pred_exp = model.TGs_expr
        dz_dt_pred = None

    fit_t_torch = fit_t_torch.detach().to(device)
    out.obs["fit_t"] = _to_numpy(fit_t_torch)

    d_lr_used = None
    if not hasattr(model, "tflr_score_fn") or model.tflr_score_fn is None:
        tflr = model.TFLR_allscore.detach()
        x_lr = tflr.sum(dim=1)
        dx_dt_lr = torch.zeros_like(x_lr)
        u_lr = torch.zeros_like(x_lr)
    elif hasattr(model.tflr_score_fn, "compute_lr_components"):
        d_lr = model.lr_pair_degradation().detach()
        d_lr_used = d_lr
        eta_lr = model.eta_lr().detach() if hasattr(model, "eta_lr") else None
        with torch.no_grad():
            components = model.tflr_score_fn.compute_lr_components(
                fit_t_torch,
                verbose=False,
                d_lr=d_lr,
                eta_lr=eta_lr,
            )
        tflr = components["tflr"].detach()
        x_lr = components["x_lr"].detach()
        dx_dt_lr = components["dx_dt_lr"].detach()
        u_lr = components["u_lr"].detach()
        model.TFLR_allscore = tflr.to(device)
    else:
        score = model.tflr_score_fn(fit_t_torch)
        if isinstance(score, np.ndarray):
            score = torch.tensor(score, device=device)
        tflr = score.float().detach()
        x_lr = tflr.sum(dim=1)
        dx_dt_lr = torch.zeros_like(x_lr)
        u_lr = torch.zeros_like(x_lr)
        model.TFLR_allscore = tflr.to(device)

    y_ode = model.solve_ym(fit_t_torch).detach()
    dy_dt = model.y_velocity(y_ode, tflr_state=tflr.to(device)).detach() if hasattr(model, "y_velocity") else torch.zeros_like(y_ode)

    out.obsm["state_x"] = _to_numpy(x_lr)
    out.obsm["velocity_x"] = _to_numpy(dx_dt_lr)
    out.obsm["input_u_lr"] = _to_numpy(u_lr)
    if d_lr_used is not None and d_lr_used.numel() == x_lr.shape[1]:
        removal_d_x_lr = d_lr_used.unsqueeze(0) * x_lr
        ode_residual = dx_dt_lr - (u_lr - removal_d_x_lr)
        out.obsm["removal_d_x_lr"] = _to_numpy(removal_d_x_lr)
        out.obs["dxdt_ode_residual"] = np.linalg.norm(_to_numpy(ode_residual), axis=1)
        out.uns["xode_d_lr"] = _to_numpy(d_lr_used)
    out.obsm["state_y"] = _to_numpy(y_ode)
    out.obsm["velocity_y"] = _to_numpy(dy_dt)

    out.obs["dxdt_speed"] = np.linalg.norm(out.obsm["velocity_x"], axis=1)
    out.obs["x_state_strength"] = np.linalg.norm(out.obsm["state_x"], axis=1)
    out.obs["dydt_speed"] = np.linalg.norm(out.obsm["velocity_y"], axis=1)
    if "velocity" in out.layers:
        out.obs["dzdt_speed"] = np.linalg.norm(np.asarray(out.layers["velocity"]), axis=1)
    elif dz_dt_pred is not None:
        out.obs["dzdt_speed"] = np.linalg.norm(_to_numpy(dz_dt_pred), axis=1)
    if z_pred_exp is not None:
        out.obsm["z_pred_xode"] = _to_numpy(z_pred_exp)

    n_lr = out.obsm["state_x"].shape[1]
    out.uns["xode_lr_names"] = _get_lr_names(out, model, n_lr)
    out.uns["xode_tf_names"] = _as_list(
        list(getattr(model, "TF_names", [])) if hasattr(model, "TF_names") else None,
        y_ode.shape[1],
        "TF",
    )
    out.uns["xode_tg_names"] = _get_tg_names(out, model.N_TGs)

    if verbose:
        print("[xODE export] attached obsm['state_x'], obsm['velocity_x'], obsm['state_y'], obsm['velocity_y']")
        print(
            "[xODE export] dxdt_speed range: "
            f"{out.obs['dxdt_speed'].min():.3e} - {out.obs['dxdt_speed'].max():.3e}"
        )
        if "dxdt_ode_residual" in out.obs:
            print(
                "[xODE export] max ||dX/dt - (eta*u - d*X)||: "
                f"{out.obs['dxdt_ode_residual'].max():.3e}"
            )
    return out


def plot_xode_pseudotime_heatmap(
        adata,
        model=None,
        x_key="state_x",
        input_key="input_u_lr",
        top_n_lr=30,
        n_time_bins=80,
        rank_by="auc",
        normalize_by=None,
        absolute_reference_percentile=10,
        absolute_clip_percentile=98,
        save_plots=False,
        show_plots=True,
        plt_path="",
        save_prefix=""):
    """Show absolute X-state accumulation and progress toward u/d steady state.

    This replaces the old row-final-normalized cumulative heatmap. X is already
    the integrated state of the added ODE, so integrating X a second time and
    normalizing every LR to one obscures both effect size and kinetic contrast.
    """
    if x_key not in adata.obsm:
        raise KeyError(f"Missing adata.obsm['{x_key}']; run export_xode_visualization_state first.")
    if input_key not in adata.obsm:
        raise KeyError(f"Missing adata.obsm['{input_key}']; run export_xode_visualization_state first.")
    if "xode_d_lr" not in adata.uns:
        raise KeyError("Missing adata.uns['xode_d_lr']; LR degradation rates are required.")
    x_lr = np.asarray(adata.obsm[x_key], dtype=float)
    input_lr = np.asarray(adata.obsm[input_key], dtype=float)
    d_lr = np.asarray(adata.uns["xode_d_lr"], dtype=float).reshape(-1)
    if x_lr.shape != input_lr.shape or x_lr.shape[1] != d_lr.size:
        raise ValueError("state_x, input_u_lr, and xode_d_lr have incompatible shapes.")
    fit_t = _get_fit_t(adata, model)
    lr_names = adata.uns.get("xode_lr_names", _get_lr_names(adata, model, x_lr.shape[1]))

    time_centers, mean_x = _time_binned_mean(x_lr, fit_t, n_time_bins)
    x_ss = input_lr / np.maximum(d_lr[None, :], 1e-12)
    valid_ss = x_ss > 1e-12
    maturation_cell = np.full_like(x_lr, np.nan, dtype=float)
    maturation_cell[valid_ss] = x_lr[valid_ss] / x_ss[valid_ss]
    maturation_cell = np.clip(maturation_cell, 0.0, 1.0)
    _, mean_maturation = _time_binned_mean(maturation_cell, fit_t, n_time_bins)

    if rank_by == "variance":
        score = np.nanvar(x_lr, axis=0)
    elif rank_by == "mean":
        score = np.nanmean(np.abs(x_lr), axis=0)
    elif rank_by == "late_state":
        late = fit_t >= np.nanquantile(fit_t, 0.80)
        score = np.nanmean(x_lr[late], axis=0)
    elif rank_by == "auc":
        score = np.trapz(np.nan_to_num(mean_x), x=time_centers, axis=0)
    else:
        score = np.nanpercentile(x_lr, 95, axis=0)
    lr_idx = _select_top_indices(score, top_n_lr)
    if len(lr_idx) == 0:
        raise ValueError("No LR states available for heatmap.")

    # Order selected LR pairs by the time at which they first reach half peak.
    half_time = np.full(len(lr_idx), np.inf, dtype=float)
    for row, lr_i in enumerate(lr_idx):
        curve = mean_x[:, lr_i]
        peak = np.nanmax(curve)
        hit = np.where(curve >= 0.5 * peak)[0] if peak > 0 else np.asarray([], dtype=int)
        if hit.size:
            half_time[row] = time_centers[hit[0]]
    lr_idx = lr_idx[np.argsort(half_time)]

    absolute_heat = mean_x[:, lr_idx].T
    positive_absolute = absolute_heat[
        np.isfinite(absolute_heat) & (absolute_heat > 0)
    ]
    absolute_reference = (
        float(np.nanpercentile(positive_absolute, absolute_reference_percentile))
        if positive_absolute.size else 1.0
    )
    absolute_reference = max(absolute_reference, 1e-12)
    # A single dataset-wide positive reference brightens sub-unit values while
    # retaining absolute comparability across LR rows. This is not row scaling.
    log_absolute_heat = np.log1p(
        np.clip(absolute_heat, 0, None) / absolute_reference
    )
    maturation_heat = mean_maturation[:, lr_idx].T
    finite_absolute = log_absolute_heat[np.isfinite(log_absolute_heat)]
    absolute_vmax = (
        float(np.nanpercentile(finite_absolute, absolute_clip_percentile))
        if finite_absolute.size else 1.0
    )
    absolute_vmax = max(absolute_vmax, 1e-12)

    fig_h = max(6, 0.28 * len(lr_idx) + 2)
    fig, axes = plt.subplots(1, 2, figsize=(17, fig_h), sharey=True)
    im0 = axes[0].imshow(
        log_absolute_heat, aspect="auto", cmap="magma", vmin=0, vmax=absolute_vmax
    )
    fig.colorbar(
        im0, ax=axes[0],
        label=r"shared-scale absolute state: $\log(1+X_{LR}/X_{ref})$",
    )
    im1 = axes[1].imshow(
        maturation_heat, aspect="auto", cmap="viridis", vmin=0, vmax=1
    )
    fig.colorbar(im1, ax=axes[1], label=r"fraction of steady state: $X_{LR}/(u_{LR}/d_{LR})$")
    axes[0].set_yticks(np.arange(len(lr_idx)))
    axes[0].set_yticklabels([lr_names[i] for i in lr_idx], fontsize=7)
    axes[0].set_ylabel("LR pair (ordered by half-rise time)")
    xticks = np.linspace(0, len(time_centers) - 1, min(6, len(time_centers))).astype(int)
    for ax in axes:
        ax.set_xticks(xticks)
        ax.set_xticklabels([f"{time_centers[i]:.2f}" for i in xticks])
        ax.set_xlabel("latent time")
    axes[0].set_title("How much communication state has accumulated")
    axes[1].set_title("How far each LR state is from its quasi-steady limit")
    fig.suptitle("New xODE information: absolute LR-state magnitude and finite-exposure kinetics", y=1.01)
    fig.tight_layout()
    path = os.path.join(plt_path, f"{save_prefix}xode_pseudotime_heatmap.png") if save_plots else None
    _save_and_maybe_display(fig, path, show_plots=show_plots)
    return {
        "absolute_state_heatmap": absolute_heat,
        "log_absolute_state_heatmap": log_absolute_heat,
        "maturation_heatmap": maturation_heat,
        "mean_x_by_time": mean_x,
        "x_steady_state": x_ss,
        "maturation_per_cell": maturation_cell,
        "absolute_reference": absolute_reference,
        "absolute_reference_percentile": absolute_reference_percentile,
        "absolute_clip_percentile": absolute_clip_percentile,
        "lr_indices": lr_idx,
        "time_bins": time_centers,
    }


def plot_dxdt_speed_embedding(
        adata,
        basis="spatial",
        color_key="dxdt_speed",
        cmap="magma",
        point_size=12,
        save_plots=False,
        show_plots=True,
        plt_path="",
        save_prefix=""):
    if basis not in adata.obsm:
        raise KeyError(f"Missing adata.obsm['{basis}'].")
    if color_key not in adata.obs:
        raise KeyError(f"Missing adata.obs['{color_key}']; run export_xode_visualization_state first.")
    coords = np.asarray(adata.obsm[basis])
    value = np.asarray(adata.obs[color_key], dtype=float)

    fig, ax = plt.subplots(figsize=(7, 6))
    sc = ax.scatter(coords[:, 0], coords[:, 1], c=value, s=point_size, cmap=cmap, linewidths=0)
    fig.colorbar(sc, ax=ax, label=color_key)
    ax.set_xlabel(f"{basis}_1")
    ax.set_ylabel(f"{basis}_2")
    ax.set_title("xODE LR-state velocity speed")
    ax.set_aspect("equal" if basis == "spatial" else "auto")
    fig.tight_layout()
    path = os.path.join(plt_path, f"{save_prefix}{basis}_dxdt_speed.png") if save_plots else None
    _save_and_maybe_display(fig, path, show_plots=show_plots)
    return {"basis": basis, "color_key": color_key, "values": value}


def plot_xode_state_maturation_embedding(
        adata,
        basis="spatial",
        state_key="state_x",
        input_key="input_u_lr",
        velocity_key="velocity_x",
        point_size=12,
        clip_percentile=99,
        save_plots=False,
        show_plots=True,
        plt_path="",
        save_prefix=""):
    """Map interpretable consequences of the added X ODE instead of ||dX/dt||.

    Per cell, the panels show total accumulated state, the weighted fraction of
    the quasi-steady state u/d already reached, and the fraction of current
    input that is still increasing X rather than balancing removal.
    """
    required = (state_key, input_key, velocity_key)
    missing = [key for key in required if key not in adata.obsm]
    if missing:
        raise KeyError(f"Missing adata.obsm keys: {missing}.")
    if "xode_d_lr" not in adata.uns:
        raise KeyError("Missing adata.uns['xode_d_lr'].")
    basis_key = basis if basis in adata.obsm else f"X_{basis}"
    if basis_key not in adata.obsm:
        raise KeyError(f"Missing embedding {basis}.")

    coords = np.asarray(adata.obsm[basis_key], dtype=float)[:, :2]
    state = np.asarray(adata.obsm[state_key], dtype=float)
    input_u = np.asarray(adata.obsm[input_key], dtype=float)
    dxdt = np.asarray(adata.obsm[velocity_key], dtype=float)
    d_lr = np.asarray(adata.uns["xode_d_lr"], dtype=float).reshape(-1)
    if state.shape != input_u.shape or state.shape != dxdt.shape or state.shape[1] != d_lr.size:
        raise ValueError("state_x, input_u_lr, velocity_x, and xode_d_lr have incompatible shapes.")

    eps = 1e-12
    x_ss = input_u / np.maximum(d_lr[None, :], eps)
    total_state = np.nansum(np.clip(state, 0, None), axis=1)
    total_ss = np.nansum(np.clip(x_ss, 0, None), axis=1)
    total_input = np.nansum(np.clip(input_u, 0, None), axis=1)
    total_dxdt = np.nansum(np.clip(dxdt, 0, None), axis=1)
    maturation = np.divide(
        total_state, total_ss,
        out=np.full_like(total_state, np.nan), where=total_ss > eps,
    )
    remaining_input_fraction = np.divide(
        total_dxdt, total_input,
        out=np.full_like(total_dxdt, np.nan), where=total_input > eps,
    )
    maturation = np.clip(maturation, 0.0, 1.0)
    remaining_input_fraction = np.clip(remaining_input_fraction, 0.0, 1.0)
    log_total_state = np.log1p(total_state)

    out = adata.copy()
    out.obs["xode_total_accumulated_state"] = total_state
    out.obs["xode_steady_state_fraction"] = maturation
    out.obs["xode_remaining_input_fraction"] = remaining_input_fraction

    finite_state = log_total_state[np.isfinite(log_total_state)]
    state_vmax = (
        float(np.nanpercentile(finite_state, clip_percentile))
        if finite_state.size else 1.0
    )
    state_vmax = max(state_vmax, eps)
    panels = [
        (log_total_state, "magma", 0, state_vmax,
         r"Accumulated LR state: $\log(1+\sum X_{LR})$"),
        (maturation, "viridis", 0, 1,
         r"Fraction of quasi-steady state: $\sum X/\sum(u/d)$"),
        (remaining_input_fraction, "cividis", 0, 1,
         r"Input still stored as new state: $\sum dX/dt\,/\sum u$"),
    ]
    fig, axes = plt.subplots(1, 3, figsize=(18, 5.6), sharex=True, sharey=True)
    for ax, (values, cmap, vmin, vmax, title) in zip(axes, panels):
        scatter = ax.scatter(
            coords[:, 0], coords[:, 1], c=values, s=point_size,
            cmap=cmap, vmin=vmin, vmax=vmax, linewidths=0,
        )
        fig.colorbar(scatter, ax=ax, fraction=0.045, pad=0.03)
        ax.set_title(title, fontsize=10)
        ax.set_xlabel(f"{basis}_1")
        if basis == "spatial":
            ax.set_aspect("equal")
    axes[0].set_ylabel(f"{basis}_2")
    fig.suptitle(
        "What the added xODE resolves per cell: amount, kinetic maturity, and remaining accumulation",
        y=1.01,
    )
    fig.tight_layout()
    path = os.path.join(
        plt_path, f"{save_prefix}{basis}_xode_state_maturation.png"
    ) if save_plots else None
    _save_and_maybe_display(fig, path, show_plots=show_plots)
    return {
        "adata": out,
        "total_state": total_state,
        "steady_state_fraction": maturation,
        "remaining_input_fraction": remaining_input_fraction,
        "x_steady_state": x_ss,
    }


def _time_binned_mean(values, fit_t, n_time_bins=60):
    """Average a cell-by-feature matrix in equally spaced latent-time bins."""
    values = np.asarray(values, dtype=float)
    fit_t = np.asarray(fit_t, dtype=float).reshape(-1)
    if values.ndim != 2 or values.shape[0] != fit_t.shape[0]:
        raise ValueError("values must be a cell-by-feature matrix aligned with fit_t.")
    valid = np.isfinite(fit_t)
    if not np.any(valid):
        raise ValueError("fit_t contains no finite values.")
    values = values[valid]
    fit_t = fit_t[valid]
    t_min, t_max = float(np.min(fit_t)), float(np.max(fit_t))
    if np.isclose(t_min, t_max):
        raise ValueError("fit_t has no dynamic range.")
    edges = np.linspace(t_min, t_max, int(n_time_bins) + 1)
    centers = 0.5 * (edges[:-1] + edges[1:])
    bin_id = np.clip(np.digitize(fit_t, edges[1:-1]), 0, len(centers) - 1)
    binned = np.full((len(centers), values.shape[1]), np.nan, dtype=float)
    for idx in range(len(centers)):
        keep = bin_id == idx
        if np.any(keep):
            binned[idx] = np.nanmean(values[keep], axis=0)
    # Empty time bins are interpolated feature-by-feature for continuous curves.
    for feature_idx in range(binned.shape[1]):
        finite = np.isfinite(binned[:, feature_idx])
        if np.count_nonzero(finite) >= 2:
            binned[:, feature_idx] = np.interp(
                centers, centers[finite], binned[finite, feature_idx]
            )
        elif np.count_nonzero(finite) == 1:
            binned[:, feature_idx] = binned[finite, feature_idx][0]
        else:
            binned[:, feature_idx] = 0.0
    return centers, binned


def _time_kernel_smooth_ci(
        values,
        fit_t,
        n_time_points=70,
        bandwidth_fraction=0.025,
        ci_level=0.95):
    """Gaussian-kernel mean curves with pointwise normal confidence bands.

    ``bandwidth_fraction`` is relative to the full latent-time range.  The
    interval uses the local weighted variance and effective sample size; it is
    intended as an uncertainty band for the smoothed mean, not a prediction
    interval for individual cells.
    """
    if int(n_time_points) < 2:
        raise ValueError("n_time_points must be at least 2.")
    if not np.isfinite(bandwidth_fraction) or float(bandwidth_fraction) <= 0:
        raise ValueError("bandwidth_fraction must be finite and positive.")
    if not 0.0 < float(ci_level) < 1.0:
        raise ValueError("ci_level must lie strictly between 0 and 1.")
    values = np.asarray(values, dtype=float)
    fit_t = np.asarray(fit_t, dtype=float).reshape(-1)
    if values.ndim != 2 or values.shape[0] != fit_t.shape[0]:
        raise ValueError("values must be a cell-by-feature matrix aligned with fit_t.")
    valid_t = np.isfinite(fit_t)
    if not np.any(valid_t):
        raise ValueError("fit_t contains no finite values.")
    values = values[valid_t]
    fit_t = fit_t[valid_t]
    t_min, t_max = float(np.min(fit_t)), float(np.max(fit_t))
    t_range = t_max - t_min
    if np.isclose(t_range, 0.0):
        raise ValueError("fit_t has no dynamic range.")

    centers = np.linspace(t_min, t_max, int(n_time_points))
    bandwidth = max(
        float(bandwidth_fraction) * t_range,
        t_range / max(int(n_time_points) - 1, 1),
    )
    weights = np.exp(
        -0.5 * ((centers[:, None] - fit_t[None, :]) / bandwidth) ** 2
    )
    finite_values = np.isfinite(values)
    values_zeroed = np.where(finite_values, values, 0.0)
    local_weight = weights @ finite_values.astype(float)
    local_weight_sq = (weights ** 2) @ finite_values.astype(float)
    safe_weight = np.maximum(local_weight, np.finfo(float).eps)

    mean = (weights @ values_zeroed) / safe_weight
    second_moment = (weights @ (values_zeroed ** 2)) / safe_weight
    variance = np.maximum(second_moment - mean ** 2, 0.0)
    effective_n = local_weight ** 2 / np.maximum(
        local_weight_sq, np.finfo(float).eps
    )
    variance *= effective_n / np.maximum(effective_n - 1.0, 1.0)
    standard_error = np.sqrt(variance / np.maximum(effective_n, 1.0))
    z_value = float(scipy.stats.norm.ppf(0.5 + 0.5 * float(ci_level)))
    half_width = z_value * standard_error
    return centers, mean, mean - half_width, mean + half_width, effective_n


def _install_velocity_neighbor_graph(
        target,
        source,
        neighbor_rep="X_pca",
        n_neighbors=30,
        verbose=True):
    """Reuse the baseline neighbor graph, or rebuild it from the same representation.

    The Cortex notebook baseline stores a 30-NN graph computed from `X_pca`.
    Reusing its distance/connectivity matrices makes later velocity projections
    directly comparable while allowing each plot to use its own state/velocity
    feature space and its own display basis.
    """
    if target.n_obs != source.n_obs:
        raise ValueError(
            f"Neighbor source/target cell counts differ: {source.n_obs}/{target.n_obs}."
        )
    neighbor_rep = str(neighbor_rep)
    n_neighbors = max(2, min(int(n_neighbors), target.n_obs - 1))
    source_neighbors = source.uns.get("neighbors", {})
    params = source_neighbors.get("params", {})
    connectivities_key = source_neighbors.get("connectivities_key", "connectivities")
    distances_key = source_neighbors.get("distances_key", "distances")
    can_reuse = (
        params.get("use_rep") == neighbor_rep
        and int(params.get("n_neighbors", -1)) == n_neighbors
        and connectivities_key in source.obsp
        and distances_key in source.obsp
    )

    if can_reuse:
        target.uns["neighbors"] = copy.deepcopy(source_neighbors)
        target.obsp[connectivities_key] = source.obsp[connectivities_key].copy()
        target.obsp[distances_key] = source.obsp[distances_key].copy()
        mode = "reused"
    else:
        if neighbor_rep not in target.obsm:
            if neighbor_rep not in source.obsm:
                raise KeyError(
                    f"Missing neighbor representation adata.obsm['{neighbor_rep}']."
                )
            target.obsm[neighbor_rep] = np.asarray(
                source.obsm[neighbor_rep], dtype=float
            ).copy()
        scv.pp.neighbors(
            target, n_neighbors=n_neighbors, use_rep=neighbor_rep
        )
        mode = "rebuilt"

    target.uns["velocity_neighbor_rep"] = neighbor_rep
    target.uns["velocity_neighbor_graph_mode"] = mode
    if verbose:
        print(
            f"[velocity projection] {mode} {n_neighbors}-NN from "
            f"{neighbor_rep}; display basis is independent."
        )
    return neighbor_rep


def plot_dxdt_direction_embedding(
        adata,
        basis="spatial",
        state_key="state_x",
        velocity_key="velocity_x",
        color_key="Cluster",
        n_neighbors=30,
        neighbor_rep="X_pca",
        direction_only=False,
        density=2.0,
        smooth=0.5,
        linewidth=None,
        arrow_size=1.0,
        cutoff_perc=0,
        save_plots=False,
        show_plots=True,
        plt_path="",
        save_prefix=""):
    """Project the learned LR-state derivative onto a 2-D embedding.

    ``basis`` selects where the result is displayed.  ``neighbor_rep``
    independently selects the representation used to find candidate neighbors.
    For example, basis="spatial", neighbor_rep="X_pca" reproduces the baseline
    scVelo convention: expression/PCA neighbors projected onto spatial
    coordinates.  If neighbor_rep is None, the display basis is also used for
    neighbors for backward compatibility.
    """
    if state_key not in adata.obsm or velocity_key not in adata.obsm:
        raise KeyError(
            f"Missing adata.obsm['{state_key}'] or adata.obsm['{velocity_key}']; "
            "run export_xode_visualization_state first."
        )
    basis_key = basis if basis in adata.obsm else f"X_{basis}"
    if basis_key not in adata.obsm:
        raise KeyError(f"Missing embedding adata.obsm['{basis}'] or adata.obsm['X_{basis}'].")

    state = np.asarray(adata.obsm[state_key], dtype=float)
    velocity = np.asarray(adata.obsm[velocity_key], dtype=float)
    coords = np.asarray(adata.obsm[basis_key], dtype=float)
    if state.shape != velocity.shape:
        raise ValueError(f"{state_key} and {velocity_key} must have identical shapes.")
    if coords.shape[1] < 2:
        raise ValueError(f"Embedding {basis_key} must contain at least two dimensions.")

    plot_basis = basis[2:] if basis.startswith("X_") else basis
    plot_basis_key = f"X_{plot_basis}"
    dxdt_adata = ad.AnnData(X=state.copy(), obs=adata.obs.copy())
    dxdt_adata.layers[state_key] = state.copy()
    dxdt_adata.layers[velocity_key] = velocity.copy()
    dxdt_adata.obsm[plot_basis_key] = coords[:, :2].copy()
    if plot_basis == "spatial":
        dxdt_adata.obsm["spatial"] = coords[:, :2].copy()
    dxdt_adata.uns = adata.uns.copy()

    if direction_only:
        norm = np.linalg.norm(dxdt_adata.layers[velocity_key], axis=1, keepdims=True)
        dxdt_adata.layers[velocity_key] = (
            dxdt_adata.layers[velocity_key] / (norm + 1e-12)
        )
    neighbor_rep = _install_velocity_neighbor_graph(
        dxdt_adata, adata, neighbor_rep=neighbor_rep,
        n_neighbors=n_neighbors
    )
    scv.tl.velocity_graph(dxdt_adata, vkey=velocity_key, xkey=state_key)
    scv.tl.velocity_embedding(dxdt_adata, basis=plot_basis, vkey=velocity_key)
    dxdt_adata.uns["dxdt_neighbor_rep"] = str(neighbor_rep)

    fig, ax = plt.subplots(figsize=(8.2, 6.8))
    scv.pl.velocity_embedding_stream(
        dxdt_adata,
        basis=plot_basis,
        vkey=velocity_key,
        color=color_key if color_key in dxdt_adata.obs else None,
        density=density,
        smooth=smooth,
        cutoff_perc=cutoff_perc,
        linewidth=linewidth,
        arrow_size=arrow_size,
        legend_loc="right margin",
        title=(
            r"Learned $dX/dt$ direction: LR-state transitions"
            f"\nneighbors={neighbor_rep}; display={plot_basis}"
        ),
        show=False,
        ax=ax,
    )
    ax.text(
        0.01, -0.09,
        "Direction of inferred LR-state change; not physical cell migration.",
        transform=ax.transAxes, fontsize=8, color="dimgray"
    )
    path = os.path.join(
        plt_path, f"{save_prefix}{plot_basis}_dxdt_direction_stream.png"
    ) if save_plots else None
    _save_and_maybe_display(fig, path, show_plots=show_plots)
    return dxdt_adata


def plot_x_to_z_contribution_direction(
        adata,
        model=None,
        jacobian=None,
        basis="spatial",
        x_state_key="state_x",
        dxdt_key="velocity_x",
        expression_key="Imputate",
        total_velocity_key="velocity",
        contribution_velocity_key="velocity_x_to_z",
        parallel_velocity_key="velocity_x_to_z_parallel",
        outer_quantile=0.80,
        min_total_speed_percentile=10,
        color_key="Cluster",
        n_neighbors=30,
        neighbor_rep="X_pca",
        density=2.0,
        smooth=0.5,
        linewidth=None,
        arrow_size=1.0,
        save_plots=False,
        show_plots=True,
        plt_path="",
        save_prefix=""):
    """Compare total dZ/dt with the realized X-state contribution in TG space.

    The comparable velocity contribution is
        v_X_to_Z = sum_LR X_LR * partial(dZ/dt) / partial X_LR.
    In contrast, J * dX/dt has acceleration units (change of Z velocity),
    so it is exported as a diagnostic but is not plotted as another dZ/dt.
    """
    if x_state_key not in adata.obsm or dxdt_key not in adata.obsm:
        raise KeyError(
            f"Missing adata.obsm['{x_state_key}'] or adata.obsm['{dxdt_key}']; "
            "run export_xode_visualization_state first."
        )
    if expression_key not in adata.layers or total_velocity_key not in adata.layers:
        raise KeyError(
            f"Missing adata.layers['{expression_key}'] or "
            f"adata.layers['{total_velocity_key}']."
        )
    if jacobian is None:
        if model is None:
            raise ValueError("Provide either jacobian or model.")
        jacobian = compute_lrtg_jacobian_from_v6_model(model)

    jacobian = np.asarray(jacobian, dtype=float)
    x_state = np.asarray(adata.obsm[x_state_key], dtype=float)
    dxdt = np.asarray(adata.obsm[dxdt_key], dtype=float)
    total_velocity = np.asarray(adata.layers[total_velocity_key], dtype=float)
    if jacobian.ndim != 3:
        raise ValueError(f"Expected jacobian [cell, TG, LR], got {jacobian.shape}.")
    expected = (jacobian.shape[0], jacobian.shape[2])
    if x_state.shape != expected or dxdt.shape != expected:
        raise ValueError(
            f"Expected state_x and velocity_x shape {expected}, got "
            f"{x_state.shape} and {dxdt.shape}."
        )
    if total_velocity.shape != jacobian.shape[:2]:
        raise ValueError(
            f"Total dZ/dt shape {total_velocity.shape} is incompatible with "
            f"jacobian cell/TG shape {jacobian.shape[:2]}."
        )

    # Same TG feature space as total dZ/dt: these two vectors are comparable.
    x_to_z_velocity = np.einsum("ctl,cl->ct", jacobian, x_state)
    # This is d/dt(dZ/dt)|_X under the local linearization, not another dZ/dt.
    dxdt_to_z_acceleration = np.einsum("ctl,cl->ct", jacobian, dxdt)

    eps = 1e-12
    total_speed = np.linalg.norm(total_velocity, axis=1)
    contribution_speed = np.linalg.norm(x_to_z_velocity, axis=1)
    dot = np.sum(x_to_z_velocity * total_velocity, axis=1)
    finite_total_speed = total_speed[np.isfinite(total_speed)]
    if finite_total_speed.size == 0:
        raise ValueError("Total dZ/dt contains no finite cell-wise speeds.")
    valid_cutoff = np.nanpercentile(finite_total_speed, min_total_speed_percentile)
    valid = (
        np.isfinite(total_speed)
        & (total_speed >= float(valid_cutoff))
        & (total_speed > eps)
    )
    cosine = np.full(adata.n_obs, np.nan, dtype=float)
    parallel_fraction = np.full(adata.n_obs, np.nan, dtype=float)
    magnitude_ratio = np.full(adata.n_obs, np.nan, dtype=float)
    cosine[valid] = dot[valid] / (contribution_speed[valid] * total_speed[valid] + eps)
    parallel_fraction[valid] = dot[valid] / (total_speed[valid] ** 2 + eps)
    magnitude_ratio[valid] = contribution_speed[valid] / (total_speed[valid] + eps)
    # Orthogonal projection of the X contribution onto total dZ/dt.
    # Positive cells point exactly with total dZ/dt; negative cells oppose it.
    safe_parallel_fraction = np.nan_to_num(parallel_fraction, nan=0.0)
    x_to_z_parallel_velocity = safe_parallel_fraction[:, None] * total_velocity

    acceleration_speed = np.linalg.norm(dxdt_to_z_acceleration, axis=1)
    acceleration_cosine = np.full(adata.n_obs, np.nan, dtype=float)
    acceleration_cosine[valid] = np.sum(
        dxdt_to_z_acceleration[valid] * total_velocity[valid], axis=1
    ) / (acceleration_speed[valid] * total_speed[valid] + eps)

    basis_key = basis if basis in adata.obsm else f"X_{basis}"
    if basis_key not in adata.obsm:
        raise KeyError(f"Missing embedding adata.obsm['{basis}'] or adata.obsm['X_{basis}'].")
    coords = np.asarray(adata.obsm[basis_key], dtype=float)[:, :2]
    center = np.nanmedian(coords, axis=0)
    radial_distance = np.linalg.norm(coords - center[None, :], axis=1)
    outer_cutoff = np.nanquantile(radial_distance, outer_quantile)
    outer_mask = radial_distance >= outer_cutoff

    out = adata.copy()
    out.layers[contribution_velocity_key] = x_to_z_velocity
    out.layers[parallel_velocity_key] = x_to_z_parallel_velocity
    out.layers["acceleration_dx_to_z"] = dxdt_to_z_acceleration
    out.obs["x_to_z_cosine"] = cosine
    out.obs["x_to_z_parallel_fraction"] = parallel_fraction
    out.obs["x_to_z_magnitude_ratio"] = magnitude_ratio
    out.obs["dxdt_to_z_acceleration_cosine"] = acceleration_cosine
    out.obs["outer_embedding_region"] = outer_mask
    out.obs["embedding_radial_distance"] = radial_distance

    outer_valid = outer_mask & valid & np.isfinite(parallel_fraction)
    if np.any(outer_valid):
        outer_values = parallel_fraction[outer_valid]
        outer_summary = {
            "n_cells": int(np.count_nonzero(outer_valid)),
            "mean_parallel_fraction": float(np.nanmean(outer_values)),
            "median_parallel_fraction": float(np.nanmedian(outer_values)),
            "q25_parallel_fraction": float(np.nanpercentile(outer_values, 25)),
            "q75_parallel_fraction": float(np.nanpercentile(outer_values, 75)),
            "mean_cosine": float(np.nanmean(cosine[outer_valid])),
            "median_magnitude_ratio": float(np.nanmedian(magnitude_ratio[outer_valid])),
        }
    else:
        outer_summary = {
            "n_cells": 0,
            "mean_parallel_fraction": np.nan,
            "median_parallel_fraction": np.nan,
            "q25_parallel_fraction": np.nan,
            "q75_parallel_fraction": np.nan,
            "mean_cosine": np.nan,
            "median_magnitude_ratio": np.nan,
        }
    out.uns["x_to_z_outer_summary"] = outer_summary
    print(
        "[X->Z contribution] outer cells (top "
        f"{(1.0 - outer_quantile):.0%} radial distance): n={outer_summary['n_cells']}, "
        f"median parallel contribution={outer_summary['median_parallel_fraction']:.2%}, "
        f"mean cosine={outer_summary['mean_cosine']:.3f}, "
        f"median magnitude ratio={outer_summary['median_magnitude_ratio']:.2%}."
    )
    print(
        "[X->Z contribution] parallel fraction = dot(v_X->Z, total dZ/dt) / "
        "||total dZ/dt||^2; it can be negative (opposing) or above 100% "
        "when other model components cancel part of the X contribution."
    )

    plot_basis = basis[2:] if basis.startswith("X_") else basis
    # scVelo always resolves ``basis='spatial'`` as ``obsm['X_spatial']``.
    # Spatial AnnData objects commonly store the same coordinates only under
    # ``obsm['spatial']``; expose the alias on the local copy before projecting
    # all three TG-space velocity fields.
    scvelo_basis_key = f"X_{plot_basis}"
    if scvelo_basis_key not in out.obsm:
        out.obsm[scvelo_basis_key] = coords.copy()
    _install_velocity_neighbor_graph(
        out, adata, neighbor_rep=neighbor_rep, n_neighbors=n_neighbors
    )
    scv.tl.velocity_graph(
        out, basis=plot_basis, vkey=total_velocity_key, xkey=expression_key
    )
    scv.tl.velocity_embedding(out, basis=plot_basis, vkey=total_velocity_key)
    scv.tl.velocity_graph(
        out, basis=plot_basis, vkey=contribution_velocity_key, xkey=expression_key
    )
    scv.tl.velocity_embedding(out, basis=plot_basis, vkey=contribution_velocity_key)
    scv.tl.velocity_graph(
        out, basis=plot_basis, vkey=parallel_velocity_key, xkey=expression_key
    )
    scv.tl.velocity_embedding(out, basis=plot_basis, vkey=parallel_velocity_key)

    fig, axes = plt.subplots(1, 4, figsize=(24, 5.8))
    common_stream = dict(
        basis=plot_basis,
        color=color_key if color_key in out.obs else None,
        density=density,
        smooth=smooth,
        cutoff_perc=0,
        linewidth=linewidth,
        arrow_size=arrow_size,
        legend_loc="right margin",
        show=False,
    )
    scv.pl.velocity_embedding_stream(
        out,
        vkey=total_velocity_key,
        title=r"Total $dZ/dt$ (TG velocity)",
        ax=axes[0],
        **common_stream,
    )
    scv.pl.velocity_embedding_stream(
        out,
        vkey=contribution_velocity_key,
        title=r"Realized X-state contribution to $dZ/dt$",
        ax=axes[1],
        **common_stream,
    )
    scv.pl.velocity_embedding_stream(
        out,
        vkey=parallel_velocity_key,
        title=r"X contribution parallel to total $dZ/dt$",
        ax=axes[2],
        **common_stream,
    )

    finite_fraction = np.abs(parallel_fraction[np.isfinite(parallel_fraction)])
    color_limit = float(np.nanpercentile(finite_fraction, 95)) if finite_fraction.size else 1.0
    color_limit = min(max(color_limit, 0.25), 2.0)
    scatter = axes[3].scatter(
        coords[:, 0], coords[:, 1], c=parallel_fraction, s=12,
        cmap="coolwarm", vmin=-color_limit, vmax=color_limit, linewidths=0
    )
    axes[3].scatter(
        coords[outer_mask, 0], coords[outer_mask, 1], s=20,
        facecolors="none", edgecolors="black", linewidths=0.35,
        label=f"outer {(1.0 - outer_quantile):.0%}"
    )
    fig.colorbar(
        scatter, ax=axes[3],
        label=r"parallel contribution: $(v_{X\to Z}\cdot v_Z)/||v_Z||^2$"
    )
    axes[3].set_title(
        "Contribution along total dZ/dt\n"
        f"outer median = {outer_summary['median_parallel_fraction']:.1%}"
    )
    axes[3].set_xlabel(f"{plot_basis}_1")
    axes[3].set_ylabel(f"{plot_basis}_2")
    axes[3].legend(frameon=False, fontsize=8)
    if plot_basis == "spatial":
        axes[3].set_aspect("equal")
    fig.suptitle(
        "Comparable TG-space decomposition: total velocity versus the realized X-state contribution",
        y=1.02,
    )
    fig.tight_layout()
    path = os.path.join(
        plt_path, f"{save_prefix}{plot_basis}_x_to_z_velocity_contribution.png"
    ) if save_plots else None
    _save_and_maybe_display(fig, path, show_plots=show_plots)
    return {
        "adata": out,
        "jacobian": jacobian,
        "x_to_z_velocity": x_to_z_velocity,
        "x_to_z_parallel_velocity": x_to_z_parallel_velocity,
        "dxdt_to_z_acceleration": dxdt_to_z_acceleration,
        "cosine": cosine,
        "parallel_fraction": parallel_fraction,
        "magnitude_ratio": magnitude_ratio,
        "outer_mask": outer_mask,
        "outer_summary": outer_summary,
    }


def plot_xode_finite_exposure_effect(
        adata,
        model,
        basis="spatial",
        state_key="state_x",
        input_key="input_u_lr",
        expression_key="Imputate",
        total_velocity_key="velocity",
        outer_quantile=0.80,
        min_total_speed_percentile=10,
        color_key="Cluster",
        n_neighbors=30,
        neighbor_rep="X_pca",
        density=2.0,
        smooth=0.5,
        linewidth=None,
        arrow_size=1.0,
        save_plots=False,
        show_plots=True,
        plt_path="",
        save_prefix=""):
    """Compare the fitted xODE with its quasi-steady-state counterfactual.

    The counterfactual replaces the learned finite-exposure state X(t) by the
    equilibrium limit X_ss=u/d while keeping the learned downstream parameters
    and Z state fixed. Their TG-velocity difference isolates information that is
    unavailable to an instantaneous/quasi-steady LR score: exposure age.
    """
    if model is None:
        raise ValueError("plot_xode_finite_exposure_effect requires a trained model.")
    for key in (state_key, input_key):
        if key not in adata.obsm:
            raise KeyError(f"Missing adata.obsm['{key}'].")
    for key in (expression_key, total_velocity_key):
        if key not in adata.layers:
            raise KeyError(f"Missing adata.layers['{key}'].")
    if "xode_d_lr" not in adata.uns:
        raise KeyError("Missing adata.uns['xode_d_lr'].")
    if not hasattr(model, "tflr_score_fn") or not hasattr(model.tflr_score_fn, "tf_lr_mask"):
        raise AttributeError("The model does not expose tflr_score_fn.tf_lr_mask.")
    if not hasattr(model, "solve_ym") or not hasattr(model, "z_velocity_from_y_delta"):
        raise AttributeError("The model must provide solve_ym and z_velocity_from_y_delta.")

    state = np.asarray(adata.obsm[state_key], dtype=float)
    input_u = np.asarray(adata.obsm[input_key], dtype=float)
    d_lr = np.asarray(adata.uns["xode_d_lr"], dtype=float).reshape(-1)
    if state.shape != input_u.shape or state.shape[1] != d_lr.size:
        raise ValueError("state_x, input_u_lr, and xode_d_lr have incompatible shapes.")
    x_ss = input_u / np.maximum(d_lr[None, :], 1e-12)

    device = model.TGs_expr.device
    dtype = model.TGs_expr.dtype
    fit_t = torch.as_tensor(_get_fit_t(adata, model), device=device, dtype=dtype)
    tf_lr_mask = model.tflr_score_fn.tf_lr_mask.to(device=device, dtype=dtype)
    dynamic_tflr = tf_lr_mask.unsqueeze(0) * torch.as_tensor(
        state, device=device, dtype=dtype
    ).unsqueeze(1)
    steady_tflr = tf_lr_mask.unsqueeze(0) * torch.as_tensor(
        x_ss, device=device, dtype=dtype
    ).unsqueeze(1)

    original_tflr = model.TFLR_allscore
    try:
        with torch.no_grad():
            model.TFLR_allscore = dynamic_tflr
            y_dynamic = model.solve_ym(fit_t)
            model.TFLR_allscore = steady_tflr
            y_steady = model.solve_ym(fit_t)
            production_dynamic = model.z_velocity_from_y_delta(y_dynamic)
            production_steady = model.z_velocity_from_y_delta(y_steady)
    finally:
        model.TFLR_allscore = original_tflr

    z_state = torch.as_tensor(
        np.asarray(adata.layers[expression_key]), device=device, dtype=dtype
    )
    gamma = model.gamma.detach().to(device=device, dtype=dtype).clamp(min=0, max=5.0)
    degradation_z = gamma * z_state.clamp(min=-1e4, max=1e4)
    velocity_dynamic = _to_numpy(production_dynamic - degradation_z)
    velocity_steady = _to_numpy(production_steady - degradation_z)
    finite_exposure_effect = velocity_dynamic - velocity_steady
    total_velocity = np.asarray(adata.layers[total_velocity_key], dtype=float)
    if velocity_dynamic.shape != total_velocity.shape:
        raise ValueError("Counterfactual TG velocity and exported total velocity have different shapes.")

    eps = 1e-12
    total_speed = np.linalg.norm(total_velocity, axis=1)
    effect_speed = np.linalg.norm(finite_exposure_effect, axis=1)
    finite_speed = total_speed[np.isfinite(total_speed)]
    if finite_speed.size == 0:
        raise ValueError("Total dZ/dt contains no finite speeds.")
    cutoff = np.nanpercentile(finite_speed, min_total_speed_percentile)
    valid = np.isfinite(total_speed) & (total_speed >= cutoff) & (total_speed > eps)
    effect_parallel_fraction = np.full(adata.n_obs, np.nan, dtype=float)
    effect_magnitude_ratio = np.full(adata.n_obs, np.nan, dtype=float)
    effect_parallel_fraction[valid] = np.sum(
        finite_exposure_effect[valid] * total_velocity[valid], axis=1
    ) / (total_speed[valid] ** 2 + eps)
    effect_magnitude_ratio[valid] = effect_speed[valid] / (total_speed[valid] + eps)

    dynamic_speed = np.linalg.norm(velocity_dynamic, axis=1)
    steady_speed = np.linalg.norm(velocity_steady, axis=1)
    dynamic_vs_steady_cosine = np.sum(
        velocity_dynamic * velocity_steady, axis=1
    ) / (dynamic_speed * steady_speed + eps)
    fit_cosine = np.sum(
        velocity_dynamic * total_velocity, axis=1
    ) / (dynamic_speed * total_speed + eps)

    basis_key = basis if basis in adata.obsm else f"X_{basis}"
    if basis_key not in adata.obsm:
        raise KeyError(f"Missing embedding {basis}.")
    coords = np.asarray(adata.obsm[basis_key], dtype=float)[:, :2]
    center = np.nanmedian(coords, axis=0)
    radial_distance = np.linalg.norm(coords - center[None, :], axis=1)
    outer_cutoff = np.nanquantile(radial_distance, outer_quantile)
    outer_mask = radial_distance >= outer_cutoff
    outer_valid = outer_mask & valid & np.isfinite(effect_parallel_fraction)
    outer_summary = {
        "n_cells": int(np.count_nonzero(outer_valid)),
        "median_parallel_effect": (
            float(np.nanmedian(effect_parallel_fraction[outer_valid]))
            if np.any(outer_valid) else np.nan
        ),
        "median_magnitude_ratio": (
            float(np.nanmedian(effect_magnitude_ratio[outer_valid]))
            if np.any(outer_valid) else np.nan
        ),
        "median_dynamic_vs_steady_cosine": (
            float(np.nanmedian(dynamic_vs_steady_cosine[outer_valid]))
            if np.any(outer_valid) else np.nan
        ),
    }

    out = adata.copy()
    out.layers["velocity_xode_dynamic"] = velocity_dynamic
    out.layers["velocity_xode_steady_counterfactual"] = velocity_steady
    out.layers["velocity_xode_finite_exposure_effect"] = finite_exposure_effect
    out.obs["xode_effect_parallel_fraction"] = effect_parallel_fraction
    out.obs["xode_effect_magnitude_ratio"] = effect_magnitude_ratio
    out.obs["xode_dynamic_vs_steady_cosine"] = dynamic_vs_steady_cosine
    out.obs["xode_ode_vs_exported_velocity_cosine"] = fit_cosine
    out.obs["outer_embedding_region"] = outer_mask
    out.uns["xode_finite_exposure_outer_summary"] = outer_summary

    plot_basis = basis[2:] if basis.startswith("X_") else basis
    # scVelo accepts ``spatial`` for plotting but velocity_embedding looks for
    # the conventional ``X_spatial`` key internally. Keep both representations
    # so AnnData objects exported by the original notebook work without a
    # separate embedding-computation step.
    embedding_key = f"X_{plot_basis}"
    if embedding_key not in out.obsm:
        out.obsm[embedding_key] = coords.copy()
    if plot_basis == "spatial" and "spatial" not in out.obsm:
        out.obsm["spatial"] = coords.copy()
    _install_velocity_neighbor_graph(
        out, adata, neighbor_rep=neighbor_rep, n_neighbors=n_neighbors
    )
    velocity_keys = [
        total_velocity_key,
        "velocity_xode_steady_counterfactual",
        "velocity_xode_finite_exposure_effect",
    ]
    for vkey in velocity_keys:
        scv.tl.velocity_graph(out, basis=plot_basis, vkey=vkey, xkey=expression_key)
        scv.tl.velocity_embedding(out, basis=plot_basis, vkey=vkey)

    fig, axes = plt.subplots(1, 4, figsize=(24, 5.7))
    common_stream = dict(
        basis=plot_basis,
        color=color_key if color_key in out.obs else None,
        density=density,
        smooth=smooth,
        cutoff_perc=0,
        linewidth=linewidth,
        arrow_size=arrow_size,
        legend_loc="right margin",
        show=False,
    )
    stream_titles = [
        r"Exported total $dZ/dt$",
        r"Quasi-steady LR counterfactual: $X=u/d$",
        r"Finite-exposure xODE effect: $v_{dynamic}-v_{steady}$",
    ]
    for ax, vkey, title in zip(axes[:3], velocity_keys, stream_titles):
        scv.pl.velocity_embedding_stream(
            out, vkey=vkey, title=title, ax=ax, **common_stream
        )

    finite_effect = np.abs(effect_parallel_fraction[np.isfinite(effect_parallel_fraction)])
    color_limit = float(np.nanpercentile(finite_effect, 95)) if finite_effect.size else 1.0
    color_limit = min(max(color_limit, 0.10), 2.0)
    scatter = axes[3].scatter(
        coords[:, 0], coords[:, 1], c=effect_parallel_fraction, s=12,
        cmap="coolwarm", vmin=-color_limit, vmax=color_limit, linewidths=0,
    )
    axes[3].scatter(
        coords[outer_mask, 0], coords[outer_mask, 1], s=20,
        facecolors="none", edgecolors="black", linewidths=0.35,
        label=f"outer {(1.0 - outer_quantile):.0%}",
    )
    fig.colorbar(
        scatter, ax=axes[3],
        label=r"finite-exposure effect along total velocity: $\Delta v\cdot v/||v||^2$",
    )
    axes[3].set_title(
        "Where the added time-dependent equation changes the original velocity\n"
        f"outer median = {outer_summary['median_parallel_effect']:.1%}"
    )
    axes[3].set_xlabel(f"{plot_basis}_1")
    axes[3].set_ylabel(f"{plot_basis}_2")
    axes[3].legend(frameon=False, fontsize=8)
    if plot_basis == "spatial":
        axes[3].set_aspect("equal")
    fig.suptitle(
        "Value added by xODE: finite exposure versus an instantaneous quasi-steady LR assumption",
        y=1.02,
    )
    fig.tight_layout()
    path = os.path.join(
        plt_path, f"{save_prefix}{plot_basis}_xode_finite_exposure_effect.png"
    ) if save_plots else None
    _save_and_maybe_display(fig, path, show_plots=show_plots)
    print(
        "[xODE finite-exposure effect] outer cells: "
        f"n={outer_summary['n_cells']}, "
        f"median parallel effect={outer_summary['median_parallel_effect']:.2%}, "
        f"median magnitude ratio={outer_summary['median_magnitude_ratio']:.2%}."
    )
    return {
        "adata": out,
        "x_steady_state": x_ss,
        "velocity_dynamic": velocity_dynamic,
        "velocity_steady": velocity_steady,
        "finite_exposure_effect": finite_exposure_effect,
        "parallel_effect_fraction": effect_parallel_fraction,
        "magnitude_ratio": effect_magnitude_ratio,
        "outer_mask": outer_mask,
        "outer_summary": outer_summary,
    }


def plot_dxdt_signed_pseudotime_heatmap(
        adata,
        model=None,
        velocity_key="velocity_x",
        top_n_lr=30,
        n_time_bins=70,
        save_plots=False,
        show_plots=True,
        plt_path="",
        save_prefix=""):
    """Show which LR states increase (red) or decrease (blue) over latent time."""
    if velocity_key not in adata.obsm:
        raise KeyError(f"Missing adata.obsm['{velocity_key}'].")
    dxdt = np.asarray(adata.obsm[velocity_key], dtype=float)
    fit_t = _get_fit_t(adata, model)
    time_centers, mean_dxdt = _time_binned_mean(dxdt, fit_t, n_time_bins)
    score = np.nanmax(np.abs(mean_dxdt), axis=0)
    lr_idx = _select_top_indices(score, top_n_lr)
    if len(lr_idx) == 0:
        raise ValueError("No finite dX/dt values are available.")
    lr_names = adata.uns.get("xode_lr_names", _get_lr_names(adata, model, dxdt.shape[1]))
    selected = mean_dxdt[:, lr_idx].T
    row_scale = np.nanmax(np.abs(selected), axis=1, keepdims=True)
    selected_scaled = selected / (row_scale + 1e-12)

    fig_h = max(6, 0.27 * len(lr_idx) + 2)
    fig, ax = plt.subplots(figsize=(11, fig_h))
    im = ax.imshow(selected_scaled, aspect="auto", cmap="coolwarm", vmin=-1, vmax=1)
    fig.colorbar(im, ax=ax, label="row-scaled signed dX/dt")
    ax.set_yticks(np.arange(len(lr_idx)))
    ax.set_yticklabels([lr_names[i] for i in lr_idx], fontsize=7)
    xticks = np.linspace(0, len(time_centers) - 1, min(6, len(time_centers))).astype(int)
    ax.set_xticks(xticks)
    ax.set_xticklabels([f"{time_centers[i]:.2f}" for i in xticks])
    ax.set_xlabel("latent time")
    ax.set_ylabel("LR pair")
    ax.set_title("Signed communication dynamics: increasing vs decreasing LR states")
    fig.tight_layout()
    path = os.path.join(
        plt_path, f"{save_prefix}dxdt_signed_pseudotime_heatmap.png"
    ) if save_plots else None
    _save_and_maybe_display(fig, path, show_plots=show_plots)
    return {
        "mean_dxdt": mean_dxdt,
        "mean_dxdt_scaled": selected_scaled,
        "lr_indices": lr_idx,
        "time_bins": time_centers,
    }


def plot_top_lr_dxdt_embedding(
        adata,
        model=None,
        basis="spatial",
        velocity_key="velocity_x",
        top_n_lr=6,
        point_size=10,
        clip_percentile=99,
        save_plots=False,
        show_plots=True,
        plt_path="",
        save_prefix=""):
    """Map signed dX/dt for the most dynamic LR pairs on space or UMAP."""
    if velocity_key not in adata.obsm:
        raise KeyError(f"Missing adata.obsm['{velocity_key}'].")
    basis_key = basis if basis in adata.obsm else f"X_{basis}"
    if basis_key not in adata.obsm:
        raise KeyError(f"Missing embedding {basis}.")
    coords = np.asarray(adata.obsm[basis_key], dtype=float)
    dxdt = np.asarray(adata.obsm[velocity_key], dtype=float)
    score = np.nanmean(np.abs(dxdt), axis=0)
    lr_idx = _select_top_indices(score, top_n_lr)
    lr_names = adata.uns.get("xode_lr_names", _get_lr_names(adata, model, dxdt.shape[1]))
    ncols = min(3, len(lr_idx))
    nrows = int(np.ceil(len(lr_idx) / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(4.5 * ncols, 4.0 * nrows), squeeze=False)
    for panel, lr_feature_idx in enumerate(lr_idx):
        ax = axes.flat[panel]
        value = dxdt[:, lr_feature_idx]
        vmax = float(np.nanpercentile(np.abs(value), clip_percentile))
        vmax = max(vmax, 1e-12)
        scatter = ax.scatter(
            coords[:, 0], coords[:, 1], c=value, s=point_size,
            cmap="coolwarm", vmin=-vmax, vmax=vmax, linewidths=0
        )
        fig.colorbar(scatter, ax=ax, fraction=0.045, pad=0.03)
        ax.set_title(str(lr_names[lr_feature_idx]), fontsize=9)
        ax.set_xlabel(f"{basis}_1")
        ax.set_ylabel(f"{basis}_2")
        if basis == "spatial":
            ax.set_aspect("equal")
    for panel in range(len(lr_idx), axes.size):
        axes.flat[panel].axis("off")
    fig.suptitle(r"Where each LR program is increasing or decreasing ($dX/dt$)", y=1.01)
    fig.tight_layout()
    path = os.path.join(
        plt_path, f"{save_prefix}{basis}_top_lr_signed_dxdt.png"
    ) if save_plots else None
    _save_and_maybe_display(fig, path, show_plots=show_plots)
    return {"lr_indices": lr_idx, "scores": score}


def plot_dxdt_ode_balance(
        adata,
        model=None,
        state_key="state_x",
        velocity_key="velocity_x",
        input_key="input_u_lr",
        removal_key="removal_d_x_lr",
        top_n_lr=4,
        n_time_bins=70,
        smooth_bandwidth=0.025,
        ci_level=0.95,
        confidence_band_alpha=0.20,
        show_binned_means=True,
        save_plots=False,
        show_plots=True,
        plt_path="",
        save_prefix=""):
    """Visualize the learned ODE balance dX/dt = eta*u - d*X."""
    if not 0.0 <= float(confidence_band_alpha) <= 1.0:
        raise ValueError("confidence_band_alpha must lie in [0, 1].")
    missing = [key for key in (state_key, velocity_key, input_key) if key not in adata.obsm]
    if missing:
        raise KeyError(f"Missing adata.obsm keys: {missing}.")
    state = np.asarray(adata.obsm[state_key], dtype=float)
    dxdt = np.asarray(adata.obsm[velocity_key], dtype=float)
    input_u = np.asarray(adata.obsm[input_key], dtype=float)
    if state.shape != dxdt.shape or input_u.shape != dxdt.shape:
        raise ValueError("state_x, velocity_x, and input_u_lr must have identical shapes.")
    removal_is_direct = removal_key in adata.obsm
    removal = (
        np.asarray(adata.obsm[removal_key], dtype=float)
        if removal_is_direct else input_u - dxdt
    )
    if removal.shape != dxdt.shape:
        raise ValueError(f"{removal_key} must have the same shape as velocity_x.")
    fit_t = _get_fit_t(adata, model)
    time_centers, input_mean, input_low, input_high, input_effective_n = _time_kernel_smooth_ci(
        input_u, fit_t, n_time_points=n_time_bins,
        bandwidth_fraction=smooth_bandwidth, ci_level=ci_level,
    )
    _, removal_mean, removal_low, removal_high, removal_effective_n = _time_kernel_smooth_ci(
        removal, fit_t, n_time_points=n_time_bins,
        bandwidth_fraction=smooth_bandwidth, ci_level=ci_level,
    )
    _, dxdt_mean, dxdt_low, dxdt_high, dxdt_effective_n = _time_kernel_smooth_ci(
        dxdt, fit_t, n_time_points=n_time_bins,
        bandwidth_fraction=smooth_bandwidth, ci_level=ci_level,
    )
    binned_time, input_binned = _time_binned_mean(input_u, fit_t, n_time_bins)
    _, removal_binned = _time_binned_mean(removal, fit_t, n_time_bins)
    _, dxdt_binned = _time_binned_mean(dxdt, fit_t, n_time_bins)
    finite_t = np.asarray(fit_t, dtype=float).reshape(-1)
    finite_t = finite_t[np.isfinite(finite_t)]
    bin_edges = np.linspace(float(np.min(finite_t)), float(np.max(finite_t)), int(n_time_bins) + 1)
    bin_counts = np.histogram(finite_t, bins=bin_edges)[0]
    occupied_bins = bin_counts > 0
    score = np.nanmax(np.abs(dxdt_mean), axis=0)
    lr_idx = _select_top_indices(score, top_n_lr)
    lr_names = adata.uns.get("xode_lr_names", _get_lr_names(adata, model, dxdt.shape[1]))

    fig, axes = plt.subplots(len(lr_idx), 1, figsize=(10, max(3.2, 2.7 * len(lr_idx))), sharex=True, squeeze=False)
    for panel, lr_feature_idx in enumerate(lr_idx):
        ax = axes[panel, 0]
        ax.fill_between(
            time_centers,
            input_low[:, lr_feature_idx], input_high[:, lr_feature_idx],
            color="#1f77b4", alpha=confidence_band_alpha, linewidth=0,
            zorder=1,
        )
        ax.plot(
            time_centers, input_mean[:, lr_feature_idx],
            color="#1f77b4", lw=1.7, ls="-",
            label=r"input: $\eta u(t)$",
            zorder=2,
        )
        if show_binned_means:
            ax.plot(
                binned_time[occupied_bins], input_binned[occupied_bins, lr_feature_idx],
                color="#1f77b4", lw=0.7, marker="o", ms=2.1, alpha=0.62,
                label="_nolegend_", zorder=3,
            )
        removal_label = (
            r"removal magnitude: $dX$ (subtracted)"
            if removal_is_direct else
            r"removal magnitude: $\eta u-dX/dt$ (subtracted)"
        )
        ax.fill_between(
            time_centers,
            removal_low[:, lr_feature_idx], removal_high[:, lr_feature_idx],
            color="#ff7f0e", alpha=confidence_band_alpha, linewidth=0,
            zorder=1,
        )
        ax.plot(
            time_centers, removal_mean[:, lr_feature_idx],
            color="#ff7f0e", lw=1.7, ls="-",
            label=removal_label,
            zorder=2,
        )
        if show_binned_means:
            ax.plot(
                binned_time[occupied_bins], removal_binned[occupied_bins, lr_feature_idx],
                color="#ff7f0e", lw=0.7, marker="o", ms=2.1, alpha=0.62,
                label="_nolegend_", zorder=3,
            )
        ax.fill_between(
            time_centers,
            dxdt_low[:, lr_feature_idx], dxdt_high[:, lr_feature_idx],
            color="#2ca02c", alpha=confidence_band_alpha, linewidth=0,
            zorder=1,
        )
        ax.plot(
            time_centers, dxdt_mean[:, lr_feature_idx],
            color="#2ca02c", lw=2.0, ls="-",
            label=r"net velocity: $dX/dt=\eta u(t)-dX$",
            zorder=2,
        )
        if show_binned_means:
            ax.plot(
                binned_time[occupied_bins], dxdt_binned[occupied_bins, lr_feature_idx],
                color="#2ca02c", lw=0.8, marker="o", ms=2.2, alpha=0.68,
                label="_nolegend_", zorder=3,
            )
        ax.axhline(0, color="black", lw=0.6, alpha=0.6)
        ax.set_ylabel(str(lr_names[lr_feature_idx]), fontsize=8)
        ax.legend(
            frameon=True, framealpha=0.90, ncol=1,
            fontsize=7.5, loc="best",
        )
    axes[-1, 0].set_xlabel("latent time")
    fig.suptitle(
        f"Mechanistic balance: local trends and {100 * ci_level:.0f}% mean-confidence bands",
        y=0.995,
    )
    if show_binned_means:
        fig.text(
            0.5, 0.003,
            f"Dots/thin lines: means of all cells in {int(n_time_bins)} latent-time bins; "
            f"solid lines: Gaussian-kernel means (bandwidth={float(smooth_bandwidth):g} of time range).",
            ha="center", va="bottom", fontsize=8, color="dimgray",
        )
    fig.tight_layout(rect=(0, 0.025 if show_binned_means else 0, 1, 0.975))
    path = os.path.join(
        plt_path, f"{save_prefix}dxdt_ode_input_removal_balance.png"
    ) if save_plots else None
    _save_and_maybe_display(fig, path, show_plots=show_plots)
    return {
        "lr_indices": lr_idx,
        "time_bins": time_centers,
        "input_mean": input_mean,
        "input_ci": (input_low, input_high),
        "input_effective_n": input_effective_n,
        "removal_mean": removal_mean,
        "removal_ci": (removal_low, removal_high),
        "removal_effective_n": removal_effective_n,
        "dxdt_mean": dxdt_mean,
        "dxdt_ci": (dxdt_low, dxdt_high),
        "dxdt_effective_n": dxdt_effective_n,
        "binned_time": binned_time,
        "bin_counts": bin_counts,
        "input_binned_mean": input_binned,
        "removal_binned_mean": removal_binned,
        "dxdt_binned_mean": dxdt_binned,
        "smooth_bandwidth": float(smooth_bandwidth),
        "ci_level": float(ci_level),
        "confidence_band_alpha": float(confidence_band_alpha),
        "show_binned_means": bool(show_binned_means),
        "removal_is_direct": removal_is_direct,
    }


def plot_top_lr_phase_portraits(
        adata,
        model=None,
        x_key="state_x",
        dx_key="velocity_x",
        color_key="fit_t",
        top_n_lr=6,
        point_size=8,
        save_plots=False,
        show_plots=True,
        plt_path="",
        save_prefix=""):
    if x_key not in adata.obsm or dx_key not in adata.obsm:
        raise KeyError(f"Missing {x_key}/{dx_key}; run export_xode_visualization_state first.")
    x_lr = np.asarray(adata.obsm[x_key], dtype=float)
    dx_lr = np.asarray(adata.obsm[dx_key], dtype=float)
    fit_t = np.asarray(adata.obs[color_key], dtype=float) if color_key in adata.obs else _get_fit_t(adata, model)
    lr_names = adata.uns.get("xode_lr_names", _get_lr_names(adata, model, x_lr.shape[1]))
    score = np.nanmean(np.abs(dx_lr), axis=0)
    lr_idx = _select_top_indices(score, top_n_lr)
    if len(lr_idx) == 0:
        raise ValueError("No LR dx/dt values available for phase portrait.")

    ncols = min(3, len(lr_idx))
    nrows = int(np.ceil(len(lr_idx) / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(4.4 * ncols, 3.7 * nrows), squeeze=False)
    for ax, lr_i in zip(axes.ravel(), lr_idx):
        sc = ax.scatter(x_lr[:, lr_i], dx_lr[:, lr_i], c=fit_t, s=point_size, cmap="viridis", alpha=0.75, linewidths=0)
        ax.axhline(0, color="black", linewidth=0.8, alpha=0.5)
        ax.set_title(lr_names[lr_i], fontsize=9)
        ax.set_xlabel("x_LR")
        ax.set_ylabel("dx_LR/dt")
    for ax in axes.ravel()[len(lr_idx):]:
        ax.axis("off")
    fig.suptitle("Top LR xODE phase portraits", y=1.01)
    fig.tight_layout(rect=(0, 0, 0.90, 0.97))
    cbar_ax = fig.add_axes([0.925, 0.16, 0.018, 0.72])
    fig.colorbar(sc, cax=cbar_ax, label=color_key)
    path = os.path.join(plt_path, f"{save_prefix}top_lr_phase_portraits.png") if save_plots else None
    _save_and_maybe_display(fig, path, show_plots=show_plots)
    return {"lr_indices": lr_idx, "lr_scores": score, "lr_names": lr_names}

# for simulation data

def plot_gene_dynamic(adata, model, save_path):
    # data prepare
    latent_time = model.assign_latenttime()[0]
    gene_obs = adata.layers['Imputate']
    gene_pre = model.net_z()[0]
    gene_pre = torch.where(gene_pre > 0, gene_pre, torch.full_like(gene_pre, 0)).detach()  # 2000*2
    adata.obs['Cluster'] = adata.obs['Cluster'].astype('category')
    cluster_codes = adata.obs['Cluster'].cat.codes.values

    # color = ['green', 'blue', 'orange']
    cluster = np.unique(cluster_codes)
    num_clusters = len(cluster)
    # colormap = cm.get_cmap('viridis', num_clusters)
    # color_scatter = [colormap(i) for i in range(num_clusters)]
    color_scatter = adata.uns['Cluster_colors']
    # color_scatter = [np.array([31, 119, 180]) / 255,
    #                  np.array([255, 127, 14]) / 255,
    #                  np.array([44, 160, 44]) / 255,
    #                  np.array([214, 39, 40]) / 255]


    for i in range(gene_pre.shape[1]):
        plt.figure(figsize=(6, 4))
        labels = []
        labels_ins = []
        for id, num in zip(cluster, cluster_codes):
            idx = np.where(cluster_codes == id)[0]
            x = latent_time[idx]
            y = gene_obs[idx, i]
            plt.scatter(x, y, color=color_scatter[id], s=2)
            # lab, = plt.plot(gene_pre[:, i], c=color[i])
            lab, = plt.plot(gene_pre[:, i],color='blue')
            if id == 0:  
                labels_ins.append(lab)
                labels.append("Gene %s" % (i + 1))

        plt.title('Gene dynamics cluster')
        plt.legend(handles=labels_ins, labels=labels)
        plt.savefig(save_path + "gene%s_dynamics_cluster.png" % i, bbox_inches='tight', dpi=200)
        plt.close()

def plotLossAdam(loss_adam, save_path):
    torch.save(loss_adam, save_path + "Loss_adam.pt")
    plt.figure(figsize=(10, 4))
    plt.plot(loss_adam)  
    # plt.title('Loss of Adam at time %s'%(timepoint+1))
    plt.xlabel('iteration')
    plt.ylabel('loss of Adam')
    plt.savefig(save_path + "Loss_adam.png", bbox_inches='tight', dpi=600)
    plt.close()



def plot_velocity_streamline(adata, basis, vkey, xkey, root_key, density, smooth, cutoff_perc,plt_path,save_name):

    adata_copy = adata.copy()

    scv.tl.velocity_graph(adata_copy, basis=basis, vkey=vkey, xkey=xkey)
    scv.pl.velocity_embedding_stream(adata_copy, basis=basis, density=density, smooth=smooth, cutoff_perc=cutoff_perc,
                                     color='Cluster',legend_loc='right margin',
                                     save=plt_path + basis+'_streamline_'+save_name)
    # scv.pl.velocity_embedding(adata_copy, basis=basis, color='Cluster', dpi=300, arrow_size=2, arrow_length=2,
    #                           save=plt_path + basis+'_velocity_embedding_'+save_name)
    scv.pl.scatter(adata_copy, basis=basis, color='fit_t', color_map='gnuplot',save=plt_path + basis + '_latent_time_'+save_name)
    if root_key:
        scv.tl.velocity_pseudotime(adata_copy, root_key=adata_copy.uns['iroot'])  # root_key=adata_copy.uns['iroot']
        scv.pl.scatter(adata_copy, basis=basis, color='velocity_pseudotime', cmap='gnuplot',
                       save=plt_path + basis + '_velocity_psd_with_set_root_'+save_name)
        # torch.save(adata_copy, plt_path + basis+ "_CCCvelo_results_with_root.pt")
    else:
        scv.tl.velocity_pseudotime(adata_copy)  # root_key=adata_copy.uns['iroot']
        scv.pl.scatter(adata_copy, basis=basis, color='velocity_pseudotime', cmap='gnuplot',
                       save=plt_path + basis + '_velocity_psd_with_'+save_name)
        # torch.save(adata_copy, plt_path + basis + "_CCCvelo_results.pt")

    # torch.save(adata_copy, plt_path + "CCCvelo_results.pt")
    # calculate
    correlation, _ = scipy.stats.spearmanr(adata_copy.obs['fit_t'], adata_copy.obs['velocity_pseudotime'])
    print('the correlation between fit_t and velocity_pesudotime is:', correlation)
    # scv.pl.heatmap(adata_copy, var_names=adata_copy.var_names, sortby='velocity_pseudotime', col_color='Cluster', n_convolve=100,
    #                save=plt_path + basis+'_heatmap_TGs_with_psd')
    # scv.pl.heatmap(adata_copy, var_names=adata_copy.var_names, sortby='fit_t', col_color='Cluster', n_convolve=100,
    #                save=plt_path + basis+'_heatmap_TGs_with_fit_t')

def plot_xyz_velocity_streamlines(
        adata,
        basis='spatial',
        density=1,
        smooth=0.5,
        cutoff_perc=0,
        plot_z=False,
        normalize_state_velocity=True,
        save_plots=False,
        plt_path='',
        save_prefix=''):
    layer_pairs = [
        ('y', 'state_y', 'velocity_y', 'obsm', 'TF activity state-space diagnostic'),
        ('x', 'state_x', 'velocity_x', 'obsm', 'LR state-space diagnostic'),
    ]
    if plot_z:
        layer_pairs.insert(0, ('z', 'Imputate', 'velocity', 'layers', 'TG expression velocity'))
    for label, xkey, vkey, storage, plot_note in layer_pairs:
        print(
            f"[velocity plot] {label}: {plot_note}; "
            f"xkey={xkey}, vkey={vkey}, storage={storage}. "
            "For x/y, stream density is a diagnostic of the state-space velocity graph, not a physical cell-flow density."
        )
        if storage == 'layers':
            if xkey not in adata.layers or vkey not in adata.layers:
                print(f"skip {label}: missing {xkey} or {vkey}")
                continue
            adata_copy = adata.copy()
        else:
            if xkey not in adata.obsm or vkey not in adata.obsm:
                print(f"skip {label}: missing obsm {xkey} or {vkey}")
                continue
            if basis not in adata.obsm:
                print(f"skip {label}: missing obsm {basis}")
                continue
            basis_key = basis if basis.startswith("X_") else f"X_{basis}"
            adata_copy = ad.AnnData(
                X=adata.obsm[xkey],
                obs=adata.obs.copy(),
                obsm={
                    basis: adata.obsm[basis].copy(),
                    basis_key: adata.obsm[basis].copy(),
                },
            )
            adata_copy.layers[xkey] = adata.obsm[xkey].copy()
            adata_copy.layers[vkey] = adata.obsm[vkey].copy()
            adata_copy.uns = adata.uns.copy()
            if normalize_state_velocity:
                velocity = adata_copy.layers[vkey].astype(float)
                velocity_norm = np.linalg.norm(velocity, axis=1, keepdims=True)
                adata_copy.layers[vkey] = velocity / (velocity_norm + 1e-12)
                print(f"[velocity plot] {label}: normalized vectors for direction-only display")
            print(f"[velocity plot] {label}: computing neighbors with use_rep={basis_key}")
            scv.pp.neighbors(adata_copy, use_rep=basis_key)
        if adata_copy.layers[xkey].shape != adata_copy.layers[vkey].shape:
            print(f"skip {label}: {xkey} and {vkey} shape mismatch")
            continue
        if storage == 'layers':
            scv.tl.velocity_graph(adata_copy, basis=basis, vkey=vkey, xkey=xkey)
        else:
            scv.tl.velocity_graph(adata_copy, vkey=vkey, xkey=xkey)
        scv.pl.velocity_embedding_stream(
            adata_copy,
            basis=basis,
            vkey=vkey,
            density=density,
            smooth=smooth,
            cutoff_perc=cutoff_perc,
            color='Cluster',
            legend_loc='right margin',
            title=f"{label}: d{label}/dt direction in {label}-state space ({xkey}, {vkey})",
            save=plt_path + basis + f'_{label}_velocity_streamline_' + save_prefix if save_plots else None,
        )

def plot_xyz_velocity_metrics(
        adata,
        basis='spatial',
        include_energy_ratio=False,
        include_cosine=False,
        save_plots=False,
        show_plots=True,
        plt_path='',
        save_prefix=''):
    metric_keys = [
        'dxdt_speed',
        'dydt_speed',
        'dzdt_speed',
        'xyz_total_speed',
    ]
    if include_energy_ratio:
        metric_keys.extend([
            'dxdt_energy_ratio',
            'dydt_energy_ratio',
            'dzdt_energy_ratio',
        ])
    if include_cosine:
        metric_keys.append('lr_to_z_cosine')
    present_keys = [key for key in metric_keys if key in adata.obs]
    if len(present_keys) == 0:
        print("skip xyz velocity metrics: no metric keys found in adata.obs")
        return {"present_keys": [], "path": None}
    print("[velocity plot] metric scatter panels:", present_keys)

    basis_key = basis if basis in adata.obsm else f"X_{basis}"
    if basis_key not in adata.obsm:
        raise KeyError(
            f"Missing embedding adata.obsm['{basis}'] or adata.obsm['X_{basis}']."
        )
    coords = np.asarray(adata.obsm[basis_key], dtype=float)[:, :2]

    n_panels = len(present_keys)
    n_cols = min(3, n_panels)
    n_rows = int(np.ceil(n_panels / n_cols))
    fig, axes = plt.subplots(
        n_rows, n_cols, figsize=(5.2 * n_cols, 4.5 * n_rows), squeeze=False
    )
    flat_axes = axes.ravel()
    for ax, key in zip(flat_axes, present_keys):
        values = np.asarray(adata.obs[key], dtype=float)
        finite = values[np.isfinite(values)]
        if key == 'lr_to_z_cosine':
            cmap, vmin, vmax = 'coolwarm', -1.0, 1.0
        elif finite.size:
            cmap = 'viridis'
            vmin = max(0.0, float(np.nanpercentile(finite, 1)))
            vmax = float(np.nanpercentile(finite, 99))
            if not np.isfinite(vmax) or vmax <= vmin:
                vmax = vmin + 1.0
        else:
            cmap, vmin, vmax = 'viridis', 0.0, 1.0
        scatter = ax.scatter(
            coords[:, 0], coords[:, 1], c=values, s=10,
            cmap=cmap, vmin=vmin, vmax=vmax, linewidths=0,
        )
        fig.colorbar(scatter, ax=ax, fraction=0.046, pad=0.04)
        ax.set_title(key.replace('_', ' '))
        ax.set_xlabel(f"{basis}_1")
        ax.set_ylabel(f"{basis}_2")
        if basis == 'spatial':
            ax.set_aspect('equal')
    for ax in flat_axes[n_panels:]:
        ax.axis('off')
    fig.suptitle(
        "X/Y/Z velocity diagnostics (each panel has its own scale)", y=1.01
    )
    fig.tight_layout()
    path = os.path.join(
        plt_path, f"{save_prefix}{basis}_xyz_velocity_metrics.png"
    ) if save_plots else None
    _save_and_maybe_display(fig, path, show_plots=show_plots)
    return {"present_keys": present_keys, "path": path}


def plot_lr_to_z_cosine(adata, basis='spatial', save_plots=False, plt_path='', save_prefix=''):
    if 'lr_to_z_cosine' not in adata.obs:
        print("skip LR-to-z cosine plot: missing adata.obs['lr_to_z_cosine']")
        return
    print(
        "[velocity plot] lr_to_z_cosine: direction agreement between "
        "LR-propagated z velocity and final z velocity. This is alignment, not effect size."
    )
    scv.pl.scatter(
        adata,
        basis=basis,
        color='lr_to_z_cosine',
        cmap='coolwarm',
        vmin=-1,
        vmax=1,
        title='LR-propagated z velocity vs final z velocity: cosine alignment',
        save=plt_path + basis + '_lr_to_z_cosine_' + save_prefix if save_plots else None,
    )


def _legacy_calculate_y_ode(t_i, y0, x_i, Y_i, model):
    V1 = model.V1
    K1 = model.K1
    zero_y = torch.zeros(model.N_TFs, model.N_LRs, device=x_i.device, dtype=x_i.dtype)
    V1_ = torch.where(x_i > 0, V1.to(x_i.device, dtype=x_i.dtype), zero_y)
    K1_ = torch.where(x_i > 0, K1.to(x_i.device, dtype=x_i.dtype), zero_y)
    tmp1 = torch.sum((V1_ * x_i) / ((K1_ + x_i) + (1e-12)), dim=1) * Y_i
    tmp2 = tmp1 * torch.exp(t_i)
    return (((y0 + tmp2) * t_i) / 2 + y0) * torch.exp(-t_i)


def _legacy_pre_velo(y_ode_i, z_i, model):
    regulate = model.regulate.to(y_ode_i.device, dtype=y_ode_i.dtype)
    V2 = model.V2.detach().to(y_ode_i.device, dtype=y_ode_i.dtype)
    K2 = model.K2.detach().to(y_ode_i.device, dtype=y_ode_i.dtype)
    ym_ = regulate * y_ode_i
    tmp1 = V2 * ym_
    tmp2 = (K2 + ym_) + (1e-12)
    tmp3 = torch.sum(tmp1 / tmp2, dim=1)
    return tmp3 - z_i


def _grad_or_zero(output, inputs):
    if not output.requires_grad:
        return torch.zeros_like(inputs)
    grad = torch.autograd.grad(output, inputs, retain_graph=True, allow_unused=True)[0]
    if grad is None:
        return torch.zeros_like(inputs)
    return grad


def compute_lrtg_jacobian_from_v6_model(model):
    """Return the TG-space cell x TG x LR Jacobian: partial(dz/dt) / partial TFLR_allscore."""
    required = ["assign_latenttime", "solve_ym", "calculate_initial_y0"]
    missing = [name for name in required if not hasattr(model, name)]
    if missing:
        raise AttributeError(f"Missing model methods for legacy LR->TG Jacobian: {missing}")

    device = model.TGs_expr.device
    t = model.assign_latenttime()[1].detach().to(device)
    y_ode = model.solve_ym(t).detach().clone().requires_grad_(True)
    x = model.TFLR_allscore.detach().clone().to(device).requires_grad_(True)
    y0 = model.calculate_initial_y0().detach().to(device)
    TFs_expr = model.TFs_expr.detach().to(device)

    jac_tftg = []
    for i in range(y_ode.shape[0]):
        y_ode_i = y_ode[i, :]
        z_i = model.TGs_expr[i, :].detach().to(device)
        pre_velo_i = _legacy_pre_velo(y_ode_i, z_i, model)
        dv_dy_i = torch.stack([
            _grad_or_zero(pre_velo_i[j], y_ode_i)
            for j in range(pre_velo_i.shape[0])
        ])
        jac_tftg.append(dv_dy_i)
    jac_tftg = torch.stack(jac_tftg, dim=0).float()

    jac_lrtf = []
    for i in range(x.shape[0]):
        x_i = x[i, :, :]
        y_ode_i = _legacy_calculate_y_ode(t[i], y0, x_i, TFs_expr[i, :], model)
        dy_dx_i = torch.stack([
            _grad_or_zero(y_ode_i[j], x_i)
            for j in range(y_ode_i.shape[0])
        ])
        dy_dx_i = torch.sum(dy_dx_i, dim=1)
        jac_lrtf.append(dy_dx_i)
    jac_lrtf = torch.stack(jac_lrtf, dim=0).float()

    jacobian = torch.bmm(jac_tftg, jac_lrtf)
    nonzero = int((jacobian.detach().abs() > 0).sum().item())
    print(
        "[Jacobian plot] legacy partial(dz/dt)/partial x nonzero entries: "
        f"{nonzero}/{jacobian.numel()}"
    )
    return jacobian.detach().cpu().numpy()


def summarize_lrtg_path_coverage(model):
    if not hasattr(model, "tflr_score_fn") or not hasattr(model.tflr_score_fn, "tf_lr_mask"):
        raise AttributeError("LR->TG path coverage requires model.tflr_score_fn.tf_lr_mask.")

    tf_lr_mask = model.tflr_score_fn.tf_lr_mask.detach().cpu().numpy() > 0
    tg_tf_mask = model.regulate.detach().cpu().numpy() > 0
    reachable = tg_tf_mask.astype(np.int64) @ tf_lr_mask.astype(np.int64)
    reachable_mask = reachable > 0

    n_tg, n_tf = tg_tf_mask.shape
    _, n_lr = tf_lr_mask.shape
    summary = {
        "tf_lr_nonzero": int(tf_lr_mask.sum()),
        "tf_lr_total": int(tf_lr_mask.size),
        "tg_tf_nonzero": int(tg_tf_mask.sum()),
        "tg_tf_total": int(tg_tf_mask.size),
        "tg_lr_reachable_nonzero": int(reachable_mask.sum()),
        "tg_lr_total": int(n_tg * n_lr),
        "reachable_tf_count": reachable,
        "reachable_mask": reachable_mask,
    }
    return summary


def plot_lrtg_jacobian_effects(
        adata,
        model=None,
        jacobian=None,
        top_n_lr=25,
        top_n_tg=25,
        heatmap_top_lr=25,
        heatmap_top_tg=25,
        heatmap_scale='log',
        show_only_nonzero=True,
        clip_percentile=99,
        zero_color='black',
        save_plots=False,
        show_plots=True,
        plt_path='',
        save_prefix='',
        ranking_history_path='auto',
        ranking_history_top_n=10):
    if jacobian is None:
        if model is None:
            raise ValueError("plot_lrtg_jacobian_effects requires either jacobian or model.")
        print("[Jacobian plot] computing legacy TG-space LR->TG Jacobian: partial(dz/dt)/partial TFLR_allscore")
        jacobian = compute_lrtg_jacobian_from_v6_model(model)

    jacobian = np.asarray(jacobian, dtype=float)
    if jacobian.ndim != 3:
        raise ValueError(f"Expected jacobian with shape [cell, TG, LR], got {jacobian.shape}")

    _, n_tg, n_lr = jacobian.shape
    tg_names = _get_tg_names(adata, n_tg)
    lr_names = _get_lr_names(adata, model, n_lr)
    ranking_history_top_n = int(ranking_history_top_n)
    if ranking_history_top_n < 1:
        raise ValueError("ranking_history_top_n must be at least 1.")

    if model is not None:
        try:
            coverage = summarize_lrtg_path_coverage(model)
            print(
                "[Jacobian plot] LR->TG path coverage: "
                f"TF-LR {coverage['tf_lr_nonzero']}/{coverage['tf_lr_total']}, "
                f"TG-TF {coverage['tg_tf_nonzero']}/{coverage['tg_tf_total']}, "
                f"reachable TG-LR {coverage['tg_lr_reachable_nonzero']}/{coverage['tg_lr_total']}."
            )
            if coverage["tg_lr_reachable_nonzero"] <= 20:
                coords = np.argwhere(coverage["reachable_mask"])
                named = [
                    (tg_names[int(tg_i)], lr_names[int(lr_i)], int(coverage["reachable_tf_count"][tg_i, lr_i]))
                    for tg_i, lr_i in coords[:20]
                ]
                print("[Jacobian plot] reachable TG-LR paths:", named)
        except Exception as exc:
            print(f"[Jacobian plot] skipped LR->TG path coverage summary: {exc}")

    mean_abs = np.nanmean(np.abs(jacobian), axis=0)
    lr_scores = np.nansum(mean_abs, axis=0)
    tg_scores = np.nansum(mean_abs, axis=1)
    nonzero_effect = mean_abs > 0
    nonzero_count = int(nonzero_effect.sum())
    total_count = int(mean_abs.size)
    nonzero_values = mean_abs[nonzero_effect]
    if nonzero_values.size > 0:
        q = np.percentile(nonzero_values, [0, 25, 50, 75, 95, 99, 100])
        print(
            "[Jacobian plot] nonzero mean |effect| summary: "
            f"count={nonzero_count}/{total_count} ({nonzero_count / max(total_count, 1):.2%}), "
            f"min={q[0]:.3e}, q25={q[1]:.3e}, median={q[2]:.3e}, "
            f"q75={q[3]:.3e}, q95={q[4]:.3e}, q99={q[5]:.3e}, max={q[6]:.3e}."
        )
    else:
        print("[Jacobian plot] all mean |effect| entries are zero.")

    lr_order = np.argsort(lr_scores)[::-1]
    tg_order = np.argsort(tg_scores)[::-1]
    if show_only_nonzero:
        lr_order = np.array([idx for idx in lr_order if lr_scores[idx] > 0], dtype=int)
        tg_order = np.array([idx for idx in tg_order if tg_scores[idx] > 0], dtype=int)
    heat_lr = lr_order[:min(heatmap_top_lr, len(lr_order))]
    heat_tg = tg_order[:min(heatmap_top_tg, len(tg_order))]
    if len(heat_lr) == 0 or len(heat_tg) == 0:
        heat_lr = np.argsort(lr_scores)[::-1][:min(heatmap_top_lr, n_lr)]
        heat_tg = np.argsort(tg_scores)[::-1][:min(heatmap_top_tg, n_tg)]
    heat = mean_abs[np.ix_(heat_tg, heat_lr)]
    selected_nonzero = int((heat > 0).sum())
    print(
        "[Jacobian plot] heatmap selected matrix: "
        f"{len(heat_tg)} TG x {len(heat_lr)} LR, "
        f"nonzero={selected_nonzero}/{heat.size} ({selected_nonzero / max(heat.size, 1):.2%})."
    )

    fig_w = max(8, 0.35 * len(heat_lr) + 4)
    fig_h = max(6, 0.28 * len(heat_tg) + 3)
    fig, ax = plt.subplots(figsize=(fig_w, fig_h))
    heat_for_plot = heat.copy()
    colorbar_label = 'mean_cell |partial(dz/dt) / partial x_LR|'
    if heatmap_scale == 'log':
        positive = heat_for_plot[heat_for_plot > 0]
        if positive.size > 0:
            eps = max(float(positive.min()) * 0.1, 1e-300)
            heat_for_plot = np.log10(heat_for_plot + eps)
            vmax = np.percentile(heat_for_plot[heat > 0], clip_percentile)
            vmin = np.percentile(heat_for_plot[heat > 0], 5)
            colorbar_label = 'log10(mean_cell |partial(dz/dt) / partial x_LR| + eps)'
        else:
            vmax = None
            vmin = None
    else:
        positive = heat_for_plot[heat_for_plot > 0]
        vmax = np.percentile(positive, clip_percentile) if positive.size > 0 else None
        vmin = 0
    heat_masked = np.ma.masked_where(heat <= 0, heat_for_plot)
    cmap = plt.get_cmap('magma').copy()
    cmap.set_bad(color=zero_color)
    im = ax.imshow(heat_masked, aspect='auto', cmap=cmap, vmin=vmin, vmax=vmax)
    fig.colorbar(im, ax=ax, label=colorbar_label)
    ax.set_xticks(np.arange(len(heat_lr)))
    ax.set_xticklabels([lr_names[i] for i in heat_lr], rotation=90, fontsize=7)
    ax.set_yticks(np.arange(len(heat_tg)))
    ax.set_yticklabels([tg_names[i] for i in heat_tg], fontsize=7)
    ax.set_xlabel('LR pair state x_LR')
    ax.set_ylabel('Target gene (TG)')
    zero_note = f'{zero_color} = exact zero/no path'
    scale_note = 'log scaled' if heatmap_scale == 'log' else 'linear scaled'
    ax.set_title(f'LR -> TG global sensitivity heatmap ({scale_note}; {zero_note})')
    fig.tight_layout()
    heatmap_path = os.path.join(plt_path, f"{save_prefix}lrtg_jacobian_heatmap.png") if save_plots else None
    _save_and_maybe_display(fig, heatmap_path, show_plots=show_plots)

    top_lr = lr_order[:min(top_n_lr, n_lr)][::-1]
    fig, ax = plt.subplots(figsize=(8, max(4, 0.28 * len(top_lr) + 1.5)))
    ax.barh(np.arange(len(top_lr)), lr_scores[top_lr], color='#4C78A8')
    ax.set_yticks(np.arange(len(top_lr)))
    ax.set_yticklabels([lr_names[i] for i in top_lr], fontsize=8)
    ax.set_xlabel('sum_TG mean_cell |partial(dz/dt) / partial x_LR|')
    ax.set_title('Top LR pairs by total influence on TG velocity')
    fig.tight_layout()
    top_lr_path = os.path.join(plt_path, f"{save_prefix}lrtg_jacobian_top_lr.png") if save_plots else None
    _save_and_maybe_display(fig, top_lr_path, show_plots=show_plots)

    top_tg = tg_order[:min(top_n_tg, n_tg)][::-1]
    fig, ax = plt.subplots(figsize=(8, max(4, 0.28 * len(top_tg) + 1.5)))
    ax.barh(np.arange(len(top_tg)), tg_scores[top_tg], color='#F58518')
    ax.set_yticks(np.arange(len(top_tg)))
    ax.set_yticklabels([tg_names[i] for i in top_tg], fontsize=8)
    ax.set_xlabel('sum_LR mean_cell |partial(dz/dt) / partial x_LR|')
    ax.set_title('Top TGs by total sensitivity to LR state')
    fig.tight_layout()
    top_tg_path = os.path.join(plt_path, f"{save_prefix}lrtg_jacobian_top_tg.png") if save_plots else None
    _save_and_maybe_display(fig, top_tg_path, show_plots=show_plots)

    history_result = None
    if ranking_history_path == 'auto':
        history_root = os.path.dirname(os.path.normpath(plt_path)) if plt_path else '.'
        ranking_history_path = os.path.join(history_root, 'top_lr_tg_history.xlsx')
    if ranking_history_path is not None:
        from .ranking_history import append_top_rankings_excel

        history_result = append_top_rankings_excel(
            lr_names=lr_names,
            tg_names=tg_names,
            lr_scores=lr_scores,
            tg_scores=tg_scores,
            lr_order=lr_order,
            tg_order=tg_order,
            output_path=ranking_history_path,
            top_n=ranking_history_top_n,
        )
        print(
            "[Ranking history] appended LR-pair row "
            f"{history_result['lrpair_row']} and TG row "
            f"{history_result['toptg_row']} to {history_result['path']}"
        )

    return {
        "jacobian": jacobian,
        "mean_abs_jacobian": mean_abs,
        "lr_scores": lr_scores,
        "tg_scores": tg_scores,
        "lr_names": lr_names,
        "tg_names": tg_names,
        "top_lr_names": [lr_names[i] for i in lr_order[:ranking_history_top_n]],
        "top_tg_names": [tg_names[i] for i in tg_order[:ranking_history_top_n]],
        "top_lr_scores": [float(lr_scores[i]) for i in lr_order[:ranking_history_top_n]],
        "top_tg_scores": [float(tg_scores[i]) for i in tg_order[:ranking_history_top_n]],
        "ranking_history": history_result,
    }


def plot_lrtg_realized_contribution(
        adata,
        model=None,
        jacobian=None,
        x_key="state_x",
        top_n_lr=25,
        top_n_tg=25,
        heatmap_top_lr=25,
        heatmap_top_tg=25,
        heatmap_scale="log",
        clip_percentile=99,
        save_plots=False,
        show_plots=True,
        plt_path="",
        save_prefix=""):
    """Plot mean |x_LR * partial(dz/dt)/partial x_LR| as realized LR->TG contribution."""
    if x_key not in adata.obsm:
        raise KeyError(f"Missing adata.obsm['{x_key}']; run export_xode_visualization_state first.")
    if jacobian is None:
        if model is None:
            raise ValueError("plot_lrtg_realized_contribution requires either jacobian or model.")
        print("[Contribution plot] computing partial(dz/dt)/partial x before multiplying by dynamic x state")
        jacobian = compute_lrtg_jacobian_from_v6_model(model)

    jacobian = np.asarray(jacobian, dtype=float)
    x_lr = np.asarray(adata.obsm[x_key], dtype=float)
    if jacobian.ndim != 3:
        raise ValueError(f"Expected jacobian with shape [cell, TG, LR], got {jacobian.shape}")
    if x_lr.shape[0] != jacobian.shape[0] or x_lr.shape[1] != jacobian.shape[2]:
        raise ValueError(
            f"x state shape {x_lr.shape} is incompatible with jacobian shape {jacobian.shape}; "
            "expected [cell, LR] and [cell, TG, LR]."
        )

    contribution = jacobian * x_lr[:, None, :]
    mean_abs = np.nanmean(np.abs(contribution), axis=0)
    lr_scores = np.nansum(mean_abs, axis=0)
    tg_scores = np.nansum(mean_abs, axis=1)
    _, n_tg, n_lr = jacobian.shape
    lr_names = adata.uns.get("xode_lr_names", _get_lr_names(adata, model, n_lr))
    tg_names = _get_tg_names(adata, n_tg)

    positive = mean_abs[mean_abs > 0]
    if positive.size > 0:
        q = np.percentile(positive, [25, 50, 75, 95, 99])
        print(
            "[Contribution plot] mean |x * partial(dz/dt)/partial x| summary: "
            f"nonzero={positive.size}/{mean_abs.size}, median={q[1]:.3e}, "
            f"q75={q[2]:.3e}, q95={q[3]:.3e}, q99={q[4]:.3e}."
        )
    else:
        print("[Contribution plot] all realized contributions are zero.")

    lr_order = np.argsort(lr_scores)[::-1]
    tg_order = np.argsort(tg_scores)[::-1]
    heat_lr = lr_order[:min(heatmap_top_lr, n_lr)]
    heat_tg = tg_order[:min(heatmap_top_tg, n_tg)]
    heat = mean_abs[np.ix_(heat_tg, heat_lr)]

    heat_for_plot = heat.copy()
    colorbar_label = "mean_cell |x_LR * partial(dz/dt)/partial x_LR|"
    if heatmap_scale == "log":
        pos = heat_for_plot[heat_for_plot > 0]
        if pos.size > 0:
            eps = max(float(pos.min()) * 0.1, 1e-300)
            heat_for_plot = np.log10(heat_for_plot + eps)
            vmin = np.percentile(heat_for_plot[heat > 0], 5)
            vmax = np.percentile(heat_for_plot[heat > 0], clip_percentile)
            colorbar_label = "log10(mean_cell |x_LR * partial(dz/dt)/partial x_LR| + eps)"
        else:
            vmin = None
            vmax = None
    else:
        pos = heat_for_plot[heat_for_plot > 0]
        vmin = 0
        vmax = np.percentile(pos, clip_percentile) if pos.size > 0 else None

    fig, ax = plt.subplots(figsize=(max(8, 0.35 * len(heat_lr) + 4), max(6, 0.28 * len(heat_tg) + 3)))
    masked = np.ma.masked_where(heat <= 0, heat_for_plot)
    cmap = plt.get_cmap("magma").copy()
    cmap.set_bad(color="black")
    im = ax.imshow(masked, aspect="auto", cmap=cmap, vmin=vmin, vmax=vmax)
    fig.colorbar(im, ax=ax, label=colorbar_label)
    ax.set_xticks(np.arange(len(heat_lr)))
    ax.set_xticklabels([lr_names[i] for i in heat_lr], rotation=90, fontsize=7)
    ax.set_yticks(np.arange(len(heat_tg)))
    ax.set_yticklabels([tg_names[i] for i in heat_tg], fontsize=7)
    ax.set_xlabel("dynamic LR state x_LR")
    ax.set_ylabel("Target gene (TG)")
    ax.set_title("Realized LR -> TG velocity contribution")
    fig.tight_layout()
    heatmap_path = os.path.join(plt_path, f"{save_prefix}lrtg_realized_contribution_heatmap.png") if save_plots else None
    _save_and_maybe_display(fig, heatmap_path, show_plots=show_plots)

    top_lr = lr_order[:min(top_n_lr, n_lr)][::-1]
    fig, ax = plt.subplots(figsize=(8, max(4, 0.28 * len(top_lr) + 1.5)))
    ax.barh(np.arange(len(top_lr)), lr_scores[top_lr], color="#2F8F7B")
    ax.set_yticks(np.arange(len(top_lr)))
    ax.set_yticklabels([lr_names[i] for i in top_lr], fontsize=8)
    ax.set_xlabel("sum_TG mean_cell realized contribution")
    ax.set_title("Top LR pairs by realized TG velocity contribution")
    fig.tight_layout()
    top_lr_path = os.path.join(plt_path, f"{save_prefix}lrtg_realized_contribution_top_lr.png") if save_plots else None
    _save_and_maybe_display(fig, top_lr_path, show_plots=show_plots)

    top_tg = tg_order[:min(top_n_tg, n_tg)][::-1]
    fig, ax = plt.subplots(figsize=(8, max(4, 0.28 * len(top_tg) + 1.5)))
    ax.barh(np.arange(len(top_tg)), tg_scores[top_tg], color="#C44E52")
    ax.set_yticks(np.arange(len(top_tg)))
    ax.set_yticklabels([tg_names[i] for i in top_tg], fontsize=8)
    ax.set_xlabel("sum_LR mean_cell realized contribution")
    ax.set_title("Top TGs by realized LR-state contribution")
    fig.tight_layout()
    top_tg_path = os.path.join(plt_path, f"{save_prefix}lrtg_realized_contribution_top_tg.png") if save_plots else None
    _save_and_maybe_display(fig, top_tg_path, show_plots=show_plots)

    return {
        "contribution": contribution,
        "mean_abs_contribution": mean_abs,
        "lr_scores": lr_scores,
        "tg_scores": tg_scores,
        "lr_names": lr_names,
        "tg_names": tg_names,
    }


def plot_dynamic_ccc_network(
        adata,
        model=None,
        x_key="state_x",
        basis="spatial",
        n_windows=3,
        top_edges=24,
        top_n_clusters=None,
        top_lr_per_edge=2,
        min_edge_weight=0.0,
        zoom_to_nodes=True,
        node_size_range=(260, 1500),
        label_fontsize=9,
        cumulative_availability=None,
        causal_time_order=None,
        save_plots=False,
        show_plots=True,
        plt_path="",
        save_prefix=""):
    if cumulative_availability is not None or causal_time_order is not None:
        print(
            "[dynamic CCC network] deprecated time-gating arguments were ignored; "
            "pseudotime is treated as state stratification."
        )
    if x_key not in adata.obsm:
        raise KeyError(f"Missing adata.obsm['{x_key}']; run export_xode_visualization_state first.")
    if "Cluster" not in adata.obs:
        raise KeyError("Dynamic CCC network requires adata.obs['Cluster'].")
    if basis not in adata.obsm:
        raise KeyError(f"Missing adata.obsm['{basis}'].")

    x_lr = np.asarray(adata.obsm[x_key], dtype=float)
    fit_t = _get_fit_t(adata, model)
    clusters = adata.obs["Cluster"].astype(str).to_numpy()
    coords = np.asarray(adata.obsm[basis], dtype=float)
    lr_names = adata.uns.get("xode_lr_names", _get_lr_names(adata, model, x_lr.shape[1]))
    unique_clusters = np.asarray(sorted(pd_unique(clusters)))
    if top_n_clusters is not None and int(top_n_clusters) < len(unique_clusters):
        cluster_total_strength = {
            cl: float(np.nansum(np.nanmean(x_lr[clusters == cl], axis=0)))
            for cl in unique_clusters
            if np.any(clusters == cl)
        }
        kept_clusters = [
            cl for cl, _ in sorted(
                cluster_total_strength.items(),
                key=lambda item: item[1],
                reverse=True,
            )[:int(top_n_clusters)]
        ]
        unique_clusters = np.asarray(sorted(kept_clusters))
        print(f"[dynamic CCC network] keeping top {len(unique_clusters)} clusters by total xODE LR-state strength: {list(unique_clusters)}")
    cluster_pos = {
        cl: np.nanmean(coords[clusters == cl, :2], axis=0)
        for cl in unique_clusters
    }
    quantiles = np.linspace(0, 1, n_windows + 1)
    cuts = np.quantile(fit_t, quantiles)
    labels = []
    window_results = []

    fig, axes = plt.subplots(1, n_windows, figsize=(6 * n_windows, 5.5), squeeze=False)
    axes = axes.ravel()
    for w in range(n_windows):
        lo, hi = cuts[w], cuts[w + 1]
        if w == n_windows - 1:
            mask = (fit_t >= lo) & (fit_t <= hi)
        else:
            mask = (fit_t >= lo) & (fit_t < hi)
        label = ["early", "middle", "late"][w] if n_windows == 3 else f"window_{w + 1}"
        labels.append(label)
        ax = axes[w]
        ax.set_title(f"{label}: t {lo:.2f}-{hi:.2f}")

        node_strength = {}
        lr_strength_by_cluster = {}
        for cl in unique_clusters:
            idx = mask & (clusters == cl)
            if idx.any():
                mean_lr = np.nanmean(x_lr[idx], axis=0)
            else:
                mean_lr = np.zeros(x_lr.shape[1])
            lr_strength_by_cluster[cl] = mean_lr
            node_strength[cl] = float(np.nansum(mean_lr))

        edge_rows = []
        for sender in unique_clusters:
            for receiver in unique_clusters:
                if sender == receiver:
                    continue
                # Cluster-level available-state summary: sender/receiver shared LR state magnitude.
                pair_lr = np.sqrt(np.maximum(lr_strength_by_cluster[sender], 0) * np.maximum(lr_strength_by_cluster[receiver], 0))
                weight = float(np.nansum(pair_lr))
                if weight <= min_edge_weight:
                    continue
                top_lr = np.argsort(pair_lr)[::-1][:top_lr_per_edge]
                edge_rows.append({
                    "sender": sender,
                    "receiver": receiver,
                    "weight": weight,
                    "top_lr": [lr_names[i] for i in top_lr if pair_lr[i] > 0],
                })
        edge_rows = sorted(edge_rows, key=lambda x: x["weight"], reverse=True)[:top_edges]
        window_results.append({"label": label, "time_range": (float(lo), float(hi)), "edges": edge_rows, "node_strength": node_strength})

        strengths = np.asarray([node_strength[cl] for cl in unique_clusters], dtype=float)
        smax = max(float(np.nanmax(strengths)) if strengths.size else 0.0, 1e-12)
        size_min, size_max = node_size_range
        for cl in unique_clusters:
            pos = cluster_pos[cl]
            size = size_min + (size_max - size_min) * node_strength[cl] / smax
            ax.scatter(pos[0], pos[1], s=size, color="#4C78A8", alpha=0.85, edgecolor="white", linewidth=1.2, zorder=3)
            ax.text(pos[0], pos[1], cl, ha="center", va="center", fontsize=label_fontsize, color="black", zorder=4)

        if edge_rows:
            emax = max(edge["weight"] for edge in edge_rows)
            for edge in edge_rows:
                p0 = cluster_pos[edge["sender"]]
                p1 = cluster_pos[edge["receiver"]]
                width = 0.6 + 3.2 * edge["weight"] / max(emax, 1e-12)
                arrow = FancyArrowPatch(
                    p0,
                    p1,
                    arrowstyle="-|>",
                    mutation_scale=10,
                    linewidth=width,
                    color="#E45756",
                    alpha=0.55,
                    shrinkA=16,
                    shrinkB=16,
                    connectionstyle="arc3,rad=0.08",
                    zorder=2,
                )
                ax.add_patch(arrow)

        pad = 0.18 if zoom_to_nodes else 0.05
        plot_coords = np.asarray([cluster_pos[cl] for cl in unique_clusters]) if zoom_to_nodes else coords[:, :2]
        xmin, ymin = np.nanmin(plot_coords, axis=0)
        xmax, ymax = np.nanmax(plot_coords, axis=0)
        xr = xmax - xmin
        yr = ymax - ymin
        if xr <= 0:
            xr = 1.0
        if yr <= 0:
            yr = 1.0
        ax.set_xlim(xmin - pad * xr, xmax + pad * xr)
        ax.set_ylim(ymin - pad * yr, ymax + pad * yr)
        ax.set_xlabel(f"{basis}_1")
        ax.set_ylabel(f"{basis}_2")
        ax.set_aspect("equal" if basis == "spatial" else "auto")

    fig.suptitle("Dynamic CCC network from accumulated xODE LR states", y=1.02)
    fig.tight_layout()
    path = os.path.join(plt_path, f"{save_prefix}dynamic_ccc_network.png") if save_plots else None
    _save_and_maybe_display(fig, path, show_plots=show_plots)

    for result in window_results:
        print(f"[dynamic CCC network] {result['label']} top edges:")
        for edge in result["edges"][:min(8, len(result["edges"]))]:
            lr_note = ", ".join(edge["top_lr"]) if edge["top_lr"] else "no dominant LR"
            print(f"  {edge['sender']} -> {edge['receiver']}: {edge['weight']:.3e}; {lr_note}")
    return window_results


def plot_top_cell_xode_interaction_graph(
        adata,
        model,
        basis="spatial",
        top_n_cells=80,
        n_windows=3,
        select_by="x_state_strength",
        top_edges=90,
        top_lr_per_edge=2,
        node_size_by="x_state_strength",
        node_size_range=(45, 360),
        edge_width_range=(0.9, 6.0),
        annotate_top_cells=0,
        cumulative_availability=None,
        causal_time_order=None,
        save_plots=False,
        show_plots=True,
        plt_path="",
        save_prefix="E2_"):
    """Plot direct sender->receiver xODE interactions among top cells in each pseudotime window."""
    if cumulative_availability is not None or causal_time_order is not None:
        print(
            "[top-cell xODE graph] deprecated time-gating arguments were ignored; "
            "the original min(t_sender, t_receiver) calculation is used."
        )
    if model is None or not hasattr(model, "tflr_score_fn") or model.tflr_score_fn is None:
        raise ValueError("Top-cell direct xODE graph requires model.tflr_score_fn.")
    score_fn = model.tflr_score_fn
    required_attrs = [
        "lig_expr", "rec_expr", "lig_idx_per_lr", "rec_idx_per_lr", "valid_lr",
        "is_diff_lr", "base", "delta", "lr_pairs",
    ]
    missing = [name for name in required_attrs if not hasattr(score_fn, name)]
    if missing:
        raise AttributeError(f"model.tflr_score_fn is missing direct-interaction attributes: {missing}")
    if basis not in adata.obsm:
        raise KeyError(f"Missing adata.obsm['{basis}'].")
    if "Cluster" not in adata.obs:
        raise KeyError("Top-cell xODE graph requires adata.obs['Cluster'].")

    fit_t = _get_fit_t(adata, model)
    coords = np.asarray(adata.obsm[basis], dtype=float)[:, :2]
    clusters = adata.obs["Cluster"].astype(str).to_numpy()
    obs_names = np.asarray([str(x) for x in adata.obs_names])
    lr_names = adata.uns.get("xode_lr_names", _get_lr_names(adata, model, model.N_LRs))

    if select_by in adata.obs:
        select_score = np.asarray(adata.obs[select_by], dtype=float)
    elif select_by in adata.obsm:
        select_score = np.linalg.norm(np.asarray(adata.obsm[select_by], dtype=float), axis=1)
    else:
        raise KeyError(f"select_by='{select_by}' is missing from adata.obs/obsm.")
    if node_size_by in adata.obs:
        node_score = np.asarray(adata.obs[node_size_by], dtype=float)
    elif node_size_by in adata.obsm:
        node_score = np.linalg.norm(np.asarray(adata.obsm[node_size_by], dtype=float), axis=1)
    else:
        node_score = select_score

    lig_expr = _to_numpy(score_fn.lig_expr)
    rec_expr = _to_numpy(score_fn.rec_expr)
    lig_idx = _to_numpy(score_fn.lig_idx_per_lr).astype(int)
    rec_idx = _to_numpy(score_fn.rec_idx_per_lr).astype(int)
    valid_lr = _to_numpy(score_fn.valid_lr).astype(bool)
    is_diff_lr = _to_numpy(score_fn.is_diff_lr).astype(bool)
    base = _to_numpy(score_fn.base)
    delta = _to_numpy(score_fn.delta)
    d_lr = _to_numpy(model.lr_pair_degradation()).astype(float)
    eta_lr = float(_to_numpy(model.eta_lr())) if hasattr(model, "eta_lr") else 1.0
    lambda_per_lr = np.zeros(model.N_LRs, dtype=float)
    if hasattr(score_fn, "lambda_diff") and hasattr(score_fn, "lr_to_diff_param"):
        lambda_values = _to_numpy(score_fn.lambda_diff()).astype(float)
        lr_to_diff_param = _to_numpy(score_fn.lr_to_diff_param).astype(int)
        for lr_i, param_i in enumerate(lr_to_diff_param):
            if 0 <= param_i < len(lambda_values):
                lambda_per_lr[lr_i] = lambda_values[param_i]
    cont_neighbors = getattr(score_fn, "_cont_neighbors_np", None)
    cont_neighbor_sets = None
    if cont_neighbors is not None:
        cont_neighbor_sets = [set(np.asarray(neigh, dtype=int).tolist()) for neigh in cont_neighbors]

    cluster_values = np.asarray(sorted(pd_unique(clusters)))
    color_map = plt.get_cmap("tab20")
    cluster_color = {cl: color_map(i % 20) for i, cl in enumerate(cluster_values)}
    if "Cluster_colors" in adata.uns and len(adata.uns["Cluster_colors"]) >= len(cluster_values):
        for cl, color in zip(cluster_values, adata.uns["Cluster_colors"]):
            cluster_color[cl] = color

    cuts = np.quantile(fit_t, np.linspace(0, 1, n_windows + 1))
    fig, axes = plt.subplots(1, n_windows, figsize=(6.2 * n_windows, 5.8), squeeze=False)
    axes = axes.ravel()
    window_results = []

    def pair_x_vector(sender_i, receiver_i):
        tau = min(float(fit_t[sender_i]), float(fit_t[receiver_i]))
        u = np.zeros(model.N_LRs, dtype=float)
        valid = valid_lr & (lig_idx >= 0) & (rec_idx >= 0)
        if np.any(valid):
            lig_vals = lig_expr[sender_i, lig_idx[valid]]
            rec_vals = rec_expr[receiver_i, rec_idx[valid]]
            lr_ids = np.where(valid)[0]
            diff_mask = is_diff_lr[lr_ids]
            if np.any(diff_mask):
                diff_ids = lr_ids[diff_mask]
                spatial_w = base[receiver_i, sender_i] * np.exp(-lambda_per_lr[diff_ids] * delta[receiver_i, sender_i])
                u[diff_ids] = lig_expr[sender_i, lig_idx[diff_ids]] * rec_expr[receiver_i, rec_idx[diff_ids]] * spatial_w
            if np.any(~diff_mask):
                cont_ids = lr_ids[~diff_mask]
                is_neighbor = cont_neighbor_sets is None or sender_i in cont_neighbor_sets[receiver_i]
                if is_neighbor:
                    u[cont_ids] = lig_expr[sender_i, lig_idx[cont_ids]] * rec_expr[receiver_i, rec_idx[cont_ids]]
        d = np.maximum(d_lr, 1e-12)
        return eta_lr * u * (1.0 - np.exp(-d * tau)) / d

    for w in range(n_windows):
        lo, hi = cuts[w], cuts[w + 1]
        if w == n_windows - 1:
            window_mask = (fit_t >= lo) & (fit_t <= hi)
        else:
            window_mask = (fit_t >= lo) & (fit_t < hi)
        candidates = np.where(window_mask)[0]
        if candidates.size == 0:
            continue
        order = candidates[np.argsort(select_score[candidates])[::-1]]
        selected = order[:min(int(top_n_cells), len(order))]
        label = ["early", "middle", "late"][w] if n_windows == 3 else f"window_{w + 1}"

        edges = []
        for sender_i in selected:
            for receiver_i in selected:
                if sender_i == receiver_i:
                    continue
                x_vec = pair_x_vector(int(sender_i), int(receiver_i))
                weight = float(np.nansum(x_vec))
                if weight <= 0:
                    continue
                top_lr = np.argsort(x_vec)[::-1][:top_lr_per_edge]
                edges.append({
                    "sender": int(sender_i),
                    "receiver": int(receiver_i),
                    "weight": weight,
                    "top_lr": [lr_names[i] for i in top_lr if x_vec[i] > 0],
                })
        edges = sorted(edges, key=lambda item: item["weight"], reverse=True)[:top_edges]
        window_results.append({
            "label": label,
            "time_range": (float(lo), float(hi)),
            "selected_cells": selected.tolist(),
            "edges": edges,
        })

        ax = axes[w]
        ax.set_title(f"{label}: top {len(selected)} cells, edges={len(edges)}, t {lo:.2f}-{hi:.2f}")
        selected_scores = node_score[selected]
        smin = float(np.nanmin(selected_scores))
        smax = float(np.nanmax(selected_scores))
        size_min, size_max = node_size_range
        denom = max(smax - smin, 1e-12)

        if edges:
            emax = max(edge["weight"] for edge in edges)
            width_min, width_max = edge_width_range
            for edge in edges:
                p0 = coords[edge["sender"]]
                p1 = coords[edge["receiver"]]
                width = width_min + (width_max - width_min) * edge["weight"] / max(emax, 1e-12)
                arrow = FancyArrowPatch(
                    p0,
                    p1,
                    arrowstyle="-|>",
                    mutation_scale=14,
                    linewidth=width,
                    color="#D95F02",
                    alpha=0.62,
                    shrinkA=7,
                    shrinkB=7,
                    connectionstyle="arc3,rad=0.04",
                    zorder=1,
                )
                ax.add_patch(arrow)

        for cell_i in selected:
            size = size_min + (size_max - size_min) * (node_score[cell_i] - smin) / denom
            ax.scatter(
                coords[cell_i, 0],
                coords[cell_i, 1],
                s=size,
                color=cluster_color.get(clusters[cell_i], "#4C78A8"),
                edgecolor="white",
                linewidth=0.55,
                alpha=0.95,
                zorder=3,
            )

        if annotate_top_cells:
            label_cells = selected[:min(int(annotate_top_cells), len(selected))]
            for cell_i in label_cells:
                short = obs_names[cell_i]
                if len(short) > 10:
                    short = short[:9] + "."
                ax.text(coords[cell_i, 0], coords[cell_i, 1], short, fontsize=6, ha="center", va="center", zorder=4)

        plot_coords = coords[selected]
        xmin, ymin = np.nanmin(plot_coords, axis=0)
        xmax, ymax = np.nanmax(plot_coords, axis=0)
        xr = max(xmax - xmin, 1.0)
        yr = max(ymax - ymin, 1.0)
        ax.set_xlim(xmin - 0.08 * xr, xmax + 0.08 * xr)
        ax.set_ylim(ymin - 0.08 * yr, ymax + 0.08 * yr)
        ax.set_xlabel(f"{basis}_1")
        ax.set_ylabel(f"{basis}_2")
        ax.set_aspect("equal" if basis == "spatial" else "auto")

    handles = [
        plt.Line2D([0], [0], marker="o", color="w", label=cl, markerfacecolor=cluster_color.get(cl, "#4C78A8"), markersize=7)
        for cl in cluster_values
    ]
    if handles:
        fig.legend(handles=handles, loc="lower center", ncol=min(6, len(handles)), frameon=False)
    fig.suptitle("Direct top-cell xODE interactions", y=1.02)
    fig.tight_layout(rect=(0, 0.07, 1, 1))
    path = os.path.join(plt_path, f"{save_prefix}top_cell_xode_interaction_graph.png") if save_plots else None
    _save_and_maybe_display(fig, path, show_plots=show_plots)

    for result in window_results:
        print(f"[top-cell xODE graph] {result['label']} top direct cell-cell edges:")
        for edge in result["edges"][:min(10, len(result["edges"]))]:
            lr_note = ", ".join(edge["top_lr"]) if edge["top_lr"] else "no dominant LR"
            print(
                f"  {obs_names[edge['sender']]}({clusters[edge['sender']]}) -> "
                f"{obs_names[edge['receiver']]}({clusters[edge['receiver']]}): "
                f"{edge['weight']:.3e}; {lr_note}"
            )
    return window_results


def _dense_float_array(values):
    if scipy.sparse.issparse(values):
        values = values.toarray()
    return np.asarray(values, dtype=float)


def export_full_xyz_velocity_state(
        adata,
        model=None,
        jacobian=None,
        x_state_key="state_x",
        x_velocity_key="velocity_x",
        y_state_key="state_y",
        y_velocity_key="velocity_y",
        z_state_key="z_pred_xode",
        z_expression_key="Imputate",
        z_velocity_key="velocity",
        verbose=True):
    """Attach the block velocity V_xyz=(dX/dt,dY/dt,dZ/dt) and diagnostics.

    X, Y, and Z are concatenated without block-wise median normalization, so a
    block with a larger raw magnitude naturally dominates the full-state speed
    and direction.  Directional agreement is evaluated only after J_zx maps
    dX/dt into the TG feature space.
    """
    required_obsm = [x_state_key, x_velocity_key, y_state_key, y_velocity_key]
    missing_obsm = [key for key in required_obsm if key not in adata.obsm]
    if missing_obsm:
        raise KeyError(
            f"Missing obsm keys {missing_obsm}; run export_xode_visualization_state first."
        )
    if z_velocity_key not in adata.layers:
        raise KeyError(f"Missing adata.layers['{z_velocity_key}'] for dZ/dt.")

    out = adata.copy()
    state_x = _dense_float_array(out.obsm[x_state_key])
    state_y = _dense_float_array(out.obsm[y_state_key])
    dxdt = _dense_float_array(out.obsm[x_velocity_key])
    dydt = _dense_float_array(out.obsm[y_velocity_key])
    dzdt = _dense_float_array(out.layers[z_velocity_key])
    if z_state_key in out.obsm:
        state_z = _dense_float_array(out.obsm[z_state_key])
    elif z_expression_key in out.layers:
        state_z = _dense_float_array(out.layers[z_expression_key])
    else:
        raise KeyError(
            f"Missing obsm['{z_state_key}'] and layers['{z_expression_key}'] for Z state."
        )
    if not (
            state_x.shape == dxdt.shape
            and state_y.shape == dydt.shape
            and state_z.shape == dzdt.shape):
        raise ValueError(
            "Every XYZ state block must match its velocity block: "
            f"X={state_x.shape}/{dxdt.shape}, Y={state_y.shape}/{dydt.shape}, "
            f"Z={state_z.shape}/{dzdt.shape}."
        )

    eps = 1e-12
    block_speed = np.column_stack([
        np.linalg.norm(dxdt, axis=1),
        np.linalg.norm(dydt, axis=1),
        np.linalg.norm(dzdt, axis=1),
    ])
    velocity_xyz = np.concatenate([dxdt, dydt, dzdt], axis=1)
    state_xyz = np.concatenate([state_x, state_y, state_z], axis=1)
    raw_energy = np.sum(block_speed ** 2, axis=1) + eps

    out.obsm["velocity_xyz"] = velocity_xyz.astype(np.float32)
    out.obsm["state_xyz"] = state_xyz.astype(np.float32)
    out.obs["xyz_total_speed_raw"] = np.sqrt(raw_energy)
    for block_i, block_name in enumerate(["dxdt", "dydt", "dzdt"]):
        out.obs[f"{block_name}_energy_ratio_raw"] = block_speed[:, block_i] ** 2 / raw_energy
    # Avoid carrying obsolete normalized fields when an already-exported
    # AnnData object is passed back through this function.
    for stale_key in ("velocity_xyz_balanced", "state_xyz_balanced"):
        if stale_key in out.obsm:
            del out.obsm[stale_key]
    for stale_key in (
            "xyz_total_speed_balanced",
            "dxdt_energy_ratio_balanced",
            "dydt_energy_ratio_balanced",
            "dzdt_energy_ratio_balanced"):
        if stale_key in out.obs:
            del out.obs[stale_key]
    out.uns.pop("xyz_velocity_block_scales", None)
    # This literal block-space cosine equals ||dX/dt||/||V_xyz|| and therefore
    # measures X-block share, not cross-system direction.
    out.obs["dxdt_vs_xyz_block_cosine_raw"] = (
        block_speed[:, 0] / (np.sqrt(raw_energy) + eps)
    )
    out.uns["xyz_velocity_block_sizes"] = {
        "x_lr": int(dxdt.shape[1]),
        "y_tf": int(dydt.shape[1]),
        "z_tg": int(dzdt.shape[1]),
    }

    if jacobian is None and model is not None:
        jacobian = compute_lrtg_jacobian_from_v6_model(model)
    if jacobian is not None:
        jacobian = _dense_float_array(jacobian)
        expected = (out.n_obs, dzdt.shape[1], dxdt.shape[1])
        if jacobian.shape != expected:
            raise ValueError(f"Expected J_zx shape {expected}, got {jacobian.shape}.")
        dxdt_to_z = np.einsum("ctl,cl->ct", jacobian, dxdt)
        projected_speed = np.linalg.norm(dxdt_to_z, axis=1)
        dzdt_speed = block_speed[:, 2]
        valid = (projected_speed > eps) & (dzdt_speed > eps)
        alignment = np.full(out.n_obs, np.nan, dtype=float)
        alignment[valid] = np.sum(
            dxdt_to_z[valid] * dzdt[valid], axis=1
        ) / (projected_speed[valid] * dzdt_speed[valid] + eps)
        out.obsm["dxdt_projected_to_z"] = dxdt_to_z.astype(np.float32)
        out.obs["dxdt_to_z_projected_speed"] = projected_speed
        out.obs["dxdt_to_z_acceleration_cosine"] = alignment

    if verbose:
        print(
            "[full XYZ export] V_xyz shape="
            f"{out.obsm['velocity_xyz'].shape}; block sizes="
            f"{out.uns['xyz_velocity_block_sizes']}"
        )
        print(
            "[full XYZ export] no block-wise scaling applied; larger raw blocks "
            "dominate V_xyz. Formal cosine([dX,0,0], V_xyz) is an X-block "
            "share; J_zx*dX/dt versus dZ/dt is used for directional alignment."
        )
    return out


def plot_full_xyz_velocity_metrics(
        adata,
        basis="spatial",
        save_plots=False,
        show_plots=True,
        plt_path="",
        save_prefix=""):
    """Plot full XYZ metrics as three readable, semantically grouped figures."""
    metric_groups = [
        (
            "speed_magnitudes",
            "Velocity magnitudes",
            [
                ("xyz_total_speed_raw", r"Raw $||V_{xyz}||$", "viridis", None),
                ("dxdt_to_z_projected_speed", r"$||J_{zx}\,dX/dt||$", "viridis", None),
            ],
        ),
        (
            "raw_energy_fractions",
            "Unscaled X/Y/Z block energy fractions",
            [
                ("dxdt_energy_ratio_raw", "X-block energy fraction (raw)", "magma", (0, 1)),
                ("dydt_energy_ratio_raw", "Y-block energy fraction (raw)", "magma", (0, 1)),
                ("dzdt_energy_ratio_raw", "Z-block energy fraction (raw)", "magma", (0, 1)),
            ],
        ),
        (
            "directional_agreement",
            "X-block share and LR-to-TG directional agreement",
            [
                (
                    "dxdt_vs_xyz_block_cosine_raw",
                    r"formal cosine$([dX,0,0],V_{xyz})$",
                    "magma",
                    (0, 1),
                ),
                (
                    "dxdt_to_z_acceleration_cosine",
                    r"cosine$(J_{zx}dX/dt,dZ/dt)$",
                    "coolwarm",
                    (-1, 1),
                ),
            ],
        ),
    ]
    metric_spec = [metric for _, _, group in metric_groups for metric in group]
    missing = [key for key, _, _, _ in metric_spec if key not in adata.obs]
    if missing:
        raise KeyError(
            f"Missing full XYZ metrics {missing}; run export_full_xyz_velocity_state first."
        )
    basis_key = basis if basis in adata.obsm else f"X_{basis}"
    if basis_key not in adata.obsm:
        raise KeyError(f"Missing embedding adata.obsm['{basis}'] or adata.obsm['X_{basis}'].")
    coords = _dense_float_array(adata.obsm[basis_key])[:, :2]

    paths = {}
    for group_key, group_title, group_metrics in metric_groups:
        n_panels = len(group_metrics)
        fig, axes = plt.subplots(
            1, n_panels, figsize=(5.8 * n_panels, 5.5), squeeze=False
        )
        for ax, (key, title, cmap, fixed_range) in zip(axes.ravel(), group_metrics):
            values = np.asarray(adata.obs[key], dtype=float)
            finite = values[np.isfinite(values)]
            if fixed_range is None:
                vmin = float(np.percentile(finite, 1)) if finite.size else 0.0
                vmax = float(np.percentile(finite, 99)) if finite.size else 1.0
                if not np.isfinite(vmax) or vmax <= vmin:
                    vmax = vmin + 1.0
            else:
                vmin, vmax = fixed_range
            scatter = ax.scatter(
                coords[:, 0], coords[:, 1], c=values, s=12,
                cmap=cmap, vmin=vmin, vmax=vmax, linewidths=0,
            )
            fig.colorbar(scatter, ax=ax, fraction=0.046, pad=0.04)
            ax.set_title(title)
            ax.set_xlabel(f"{basis}_1")
            ax.set_ylabel(f"{basis}_2")
            if basis == "spatial":
                ax.set_aspect("equal")
        fig.suptitle(group_title, y=1.01)
        fig.tight_layout()
        path = os.path.join(
            plt_path, f"{save_prefix}{basis}_full_xyz_{group_key}.png"
        ) if save_plots else None
        paths[group_key] = path
        _save_and_maybe_display(fig, path, show_plots=show_plots)
    return {
        "metric_keys": [x[0] for x in metric_spec],
        "paths": paths,
        "path": paths["speed_magnitudes"],
    }


def plot_full_xyz_velocity_stream(
        adata,
        basis="spatial",
        color_key="Cluster",
        n_neighbors=30,
        neighbor_rep="X_pca",
        direction_only=False,
        density=2.0,
        smooth=0.5,
        linewidth=None,
        arrow_size=1.0,
        cutoff_perc=0,
        save_plots=False,
        show_plots=True,
        plt_path="",
        save_prefix=""):
    """Project the unscaled full state-space velocity onto cell neighbors."""
    state_key = "state_xyz"
    velocity_key = "velocity_xyz"
    if state_key not in adata.obsm or velocity_key not in adata.obsm:
        raise KeyError("Run export_full_xyz_velocity_state before plotting the stream.")
    basis_key = basis if basis in adata.obsm else f"X_{basis}"
    if basis_key not in adata.obsm:
        raise KeyError(f"Missing embedding for basis={basis}.")
    coords = _dense_float_array(adata.obsm[basis_key])[:, :2]
    state = _dense_float_array(adata.obsm[state_key])
    velocity = _dense_float_array(adata.obsm[velocity_key])
    if state.shape != velocity.shape:
        raise ValueError(f"Full XYZ state/velocity shapes differ: {state.shape}/{velocity.shape}.")

    plot_basis = basis[2:] if basis.startswith("X_") else basis
    plot_basis_key = f"X_{plot_basis}"
    stream_adata = ad.AnnData(X=state.copy(), obs=adata.obs.copy())
    stream_adata.layers[state_key] = state.copy()
    stream_adata.layers[velocity_key] = velocity.copy()
    stream_adata.obsm[plot_basis_key] = coords.copy()
    if plot_basis == "spatial":
        stream_adata.obsm["spatial"] = coords.copy()
    stream_adata.uns = adata.uns.copy()
    if direction_only:
        norm = np.linalg.norm(stream_adata.layers[velocity_key], axis=1, keepdims=True)
        stream_adata.layers[velocity_key] /= norm + 1e-12
    _install_velocity_neighbor_graph(
        stream_adata, adata, neighbor_rep=neighbor_rep,
        n_neighbors=n_neighbors
    )
    scv.tl.velocity_graph(stream_adata, vkey=velocity_key, xkey=state_key)
    scv.tl.velocity_embedding(stream_adata, basis=plot_basis, vkey=velocity_key)

    fig, ax = plt.subplots(figsize=(8.4, 6.8))
    scv.pl.velocity_embedding_stream(
        stream_adata,
        basis=plot_basis,
        vkey=velocity_key,
        color=color_key if color_key in stream_adata.obs else None,
        density=density,
        smooth=smooth,
        cutoff_perc=cutoff_perc,
        linewidth=linewidth,
        arrow_size=arrow_size,
        legend_loc="right margin",
        title=r"Unscaled full $d(X,Y,Z)/dt$ direction",
        show=False,
        ax=ax,
    )
    ax.text(
        0.01, -0.09,
        "Full state-space transition projected onto cell neighbors; not physical migration.",
        transform=ax.transAxes, fontsize=8, color="dimgray",
    )
    path = os.path.join(
        plt_path, f"{save_prefix}{plot_basis}_full_xyz_velocity_stream.png"
    ) if save_plots else None
    _save_and_maybe_display(fig, path, show_plots=show_plots)
    return stream_adata


def plot_xyz_speed_direction_pairs(
        adata,
        basis="spatial",
        color_key="Cluster",
        n_neighbors=30,
        neighbor_rep="X_pca",
        density=1.7,
        smooth=0.5,
        cutoff_perc=0,
        point_size=8,
        speed_vmax_percentile=99,
        dzdt_vmax_percentile=85,
        dzdt_cmap_floor=0.18,
        xyz_vmax_percentile=85,
        xyz_cmap_floor=0.18,
        save_plots=False,
        show_plots=True,
        plt_path="",
        save_prefix="SUPP_XYZ_SPEED_DIRECTION_"):
    """Create four speed/direction figures for X, Y, Z, and full XYZ.

    Each figure pairs a cell-wise L2 speed map with the corresponding high-
    dimensional velocity direction projected onto the shared cell-neighbor
    graph.  The full XYZ figure uses raw concatenated state and velocity blocks.
    The dZ/dt and full d(X,Y,Z)/dt speed-map color scales are capped more
    strongly (P85 by default), and the darkest low end of viridis is omitted,
    so a few upper-tail cells do not black out the remaining cells.  The
    value-to-color mapping remains linear; raw values and all direction
    calculations are unchanged.
    """
    required_obsm = ["state_x", "velocity_x", "state_y", "velocity_y"]
    missing_obsm = [key for key in required_obsm if key not in adata.obsm]
    if missing_obsm:
        raise KeyError(
            f"Missing obsm keys {missing_obsm}; run export_xode_visualization_state first."
        )
    if "Imputate" not in adata.layers or "velocity" not in adata.layers:
        raise KeyError("dZ/dt panels require layers['Imputate'] and layers['velocity'].")
    for name, percentile in (
            ("speed_vmax_percentile", speed_vmax_percentile),
            ("dzdt_vmax_percentile", dzdt_vmax_percentile),
            ("xyz_vmax_percentile", xyz_vmax_percentile)):
        if not 0.0 < float(percentile) <= 100.0:
            raise ValueError(f"{name} must lie in (0, 100].")
    if not 0.0 <= float(dzdt_cmap_floor) < 1.0:
        raise ValueError("dzdt_cmap_floor must lie in [0, 1).")
    if not 0.0 <= float(xyz_cmap_floor) < 1.0:
        raise ValueError("xyz_cmap_floor must lie in [0, 1).")

    out = adata.copy()
    if not {"state_xyz", "velocity_xyz"}.issubset(out.obsm.keys()):
        out = export_full_xyz_velocity_state(out, model=None, jacobian=None, verbose=False)

    plot_basis = basis[2:] if basis.startswith("X_") else basis
    basis_key = basis if basis in out.obsm else f"X_{plot_basis}"
    if basis_key not in out.obsm:
        raise KeyError(f"Missing embedding for basis={basis}.")
    coords = _dense_float_array(out.obsm[basis_key])[:, :2]

    state_z = (
        _dense_float_array(out.layers["Imputate"])
        if "Imputate" in out.layers
        else _dense_float_array(out.obsm["z_pred_xode"])
    )
    blocks = [
        (
            r"$X$ (LR state)",
            _dense_float_array(out.obsm["state_x"]),
            _dense_float_array(out.obsm["velocity_x"]),
            r"$||dX/dt||_2$",
            r"$dX/dt$ direction",
        ),
        (
            r"$Y$ (TF state)",
            _dense_float_array(out.obsm["state_y"]),
            _dense_float_array(out.obsm["velocity_y"]),
            r"$||dY/dt||_2$",
            r"$dY/dt$ direction",
        ),
        (
            r"$Z$ (TG state)",
            state_z,
            _dense_float_array(out.layers["velocity"]),
            r"$||dZ/dt||_2$",
            r"$dZ/dt$ direction",
        ),
        (
            r"Full $(X,Y,Z)$ (unscaled)",
            _dense_float_array(out.obsm["state_xyz"]),
            _dense_float_array(out.obsm["velocity_xyz"]),
            r"$||d(X,Y,Z)/dt||_2$ (raw)",
            r"$d(X,Y,Z)/dt$ direction (raw)",
        ),
    ]

    stream_adatas = {}
    speed_values = {}
    paths = {}
    cluster_palette = None
    if color_key in out.obs:
        palette_key = f"{color_key}_colors"
        if palette_key in out.uns:
            cluster_palette = list(out.uns[palette_key])
    for row_i, (row_label, state, velocity, speed_title, direction_title) in enumerate(blocks):
        print(f"[XYZ speed/direction] preparing {row_label}", flush=True)
        if state.shape != velocity.shape:
            raise ValueError(
                f"{row_label} state/velocity shapes differ: {state.shape}/{velocity.shape}."
            )
        speed = np.linalg.norm(velocity, axis=1)
        speed_values[row_label] = speed
        finite = speed[np.isfinite(speed)]
        vmin = max(0.0, float(np.nanpercentile(finite, 1))) if finite.size else 0.0
        if row_i == 2:
            vmax_percentile = dzdt_vmax_percentile
        elif row_i == 3:
            vmax_percentile = xyz_vmax_percentile
        else:
            vmax_percentile = speed_vmax_percentile
        vmax = (
            float(np.nanpercentile(finite, vmax_percentile))
            if finite.size else 1.0
        )
        if not np.isfinite(vmax) or vmax <= vmin:
            vmax = vmin + 1.0

        speed_cmap = "viridis"
        if row_i in (2, 3):
            cmap_floor = dzdt_cmap_floor if row_i == 2 else xyz_cmap_floor
            cmap_name = "dzdt" if row_i == 2 else "xyz"
            base_cmap = plt.get_cmap("viridis")
            speed_cmap = LinearSegmentedColormap.from_list(
                f"viridis_{cmap_name}_visible",
                base_cmap(np.linspace(float(cmap_floor), 1.0, 256)),
            )

        fig, axes = plt.subplots(1, 2, figsize=(13.6, 5.2), squeeze=False)
        speed_ax = axes[0, 0]
        scatter = speed_ax.scatter(
            coords[:, 0], coords[:, 1], c=speed, s=point_size,
            cmap=speed_cmap, vmin=vmin, vmax=vmax, linewidths=0,
        )
        cbar = fig.colorbar(scatter, ax=speed_ax, fraction=0.046, pad=0.025)
        cbar.ax.tick_params(labelsize=8)
        if row_i in (2, 3):
            cbar.set_label(
                f"display capped at P{float(vmax_percentile):g}; raw values retained",
                fontsize=8,
            )
        speed_ax.set_title(speed_title, fontsize=14, pad=7)
        speed_ax.set_xlabel(f"{plot_basis}_1", fontsize=9)
        speed_ax.set_ylabel(f"{plot_basis}_2", fontsize=9)
        speed_ax.tick_params(labelsize=8)

        stream_adata = ad.AnnData(X=state.copy(), obs=out.obs.copy())
        stream_adata.layers["state_field"] = state.copy()
        stream_adata.layers["velocity_field"] = velocity.copy()
        stream_adata.obsm[f"X_{plot_basis}"] = coords.copy()
        if plot_basis == "spatial":
            stream_adata.obsm["spatial"] = coords.copy()
        stream_adata.uns = copy.deepcopy(out.uns)
        _install_velocity_neighbor_graph(
            stream_adata, out, neighbor_rep=neighbor_rep,
            n_neighbors=n_neighbors, verbose=False,
        )
        scv.tl.velocity_graph(
            stream_adata, vkey="velocity_field", xkey="state_field"
        )
        print(f"[XYZ speed/direction] velocity graph ready for {row_label}", flush=True)
        scv.tl.velocity_embedding(
            stream_adata, basis=plot_basis, vkey="velocity_field"
        )

        direction_ax = axes[0, 1]
        scv.pl.velocity_embedding_stream(
            stream_adata,
            basis=plot_basis,
            vkey="velocity_field",
            color=color_key if color_key in stream_adata.obs else None,
            palette=cluster_palette,
            alpha=0.3,
            density=density,
            smooth=smooth,
            cutoff_perc=cutoff_perc,
            linewidth=None,
            arrow_size=1.0,
            legend_loc="none",
            title=direction_title,
            show=False,
            ax=direction_ax,
        )
        print(f"[XYZ speed/direction] stream ready for {row_label}", flush=True)
        direction_ax.set_title(direction_title, fontsize=14, pad=7)
        direction_ax.tick_params(labelsize=8)
        stream_adatas[row_label] = stream_adata

        if plot_basis == "spatial":
            speed_ax.set_aspect("equal")
            direction_ax.set_aspect("equal")

        fig.suptitle(f"{row_label}: velocity magnitude and direction", fontsize=17, y=0.995)
        fig.text(
            0.5, 0.004,
            "Direction is a high-dimensional velocity projection on the shared X_pca 30-NN graph; "
            "it does not represent physical migration.",
            ha="center", va="bottom", fontsize=9, color="dimgray",
        )
        fig.tight_layout(rect=(0, 0.04, 1, 0.94), w_pad=1.0)
        block_key = ("x", "y", "z", "xyz")[row_i]
        path = os.path.join(
            plt_path,
            f"{save_prefix}{plot_basis}_{block_key}_speed_direction_pair.png",
        ) if save_plots else None
        paths[block_key] = path
        _save_and_maybe_display(fig, path, show_plots=show_plots)

    return {
        "adata": out,
        "stream_adatas": stream_adatas,
        "speed_values": speed_values,
        # Backward-compatible notebook key; now contains four per-block paths.
        "path": paths,
        "paths": paths,
    }


def _hex_binned_signed_mean(coords, values, gridsize=24, min_cells=3):
    valid = np.isfinite(coords).all(axis=1) & np.isfinite(values)
    fig, ax = plt.subplots(figsize=(2, 2))
    collection = ax.hexbin(
        coords[valid, 0], coords[valid, 1], C=values[valid],
        gridsize=gridsize, reduce_C_function=np.mean, mincnt=min_cells,
    )
    centers = np.asarray(collection.get_offsets(), dtype=float)
    means = np.asarray(collection.get_array(), dtype=float)
    plt.close(fig)
    if centers.size == 0:
        return np.empty((0, 3), dtype=float)
    return np.column_stack([centers, means])


def plot_spatial_lrvelo_arrows(
        adata,
        model=None,
        basis="spatial",
        velocity_key="velocity_x",
        top_n_lr=6,
        gridsize=24,
        min_cells=3,
        min_relative_height=0.05,
        save_plots=False,
        show_plots=True,
        plt_path="",
        save_prefix=""):
    """Plot VeloCytoSignal-style binned vertical arrows for signed LR dX/dt."""
    if velocity_key not in adata.obsm:
        raise KeyError(
            f"Missing adata.obsm['{velocity_key}']; run export_xode_visualization_state first."
        )
    basis_key = basis if basis in adata.obsm else f"X_{basis}"
    if basis_key not in adata.obsm:
        raise KeyError(f"Missing embedding for basis={basis}.")
    coords = _dense_float_array(adata.obsm[basis_key])[:, :2]
    dxdt = _dense_float_array(adata.obsm[velocity_key])
    lr_names = _get_lr_names(adata, model, dxdt.shape[1])
    lr_activity = np.nanpercentile(np.abs(dxdt), 90, axis=0)
    top_lr = _select_top_indices(lr_activity, top_n_lr)

    n_cols = min(3, max(1, len(top_lr)))
    n_rows = int(np.ceil(len(top_lr) / n_cols))
    fig = plt.figure(figsize=(6.0 * n_cols, 5.0 * n_rows))
    per_lr_scale = {}
    for panel_i, lr_i in enumerate(top_lr, start=1):
        ax = fig.add_subplot(n_rows, n_cols, panel_i, projection="3d")
        binned = _hex_binned_signed_mean(
            coords, dxdt[:, lr_i], gridsize=gridsize, min_cells=min_cells
        )
        ax.scatter(
            coords[:, 0], coords[:, 1], np.zeros(adata.n_obs),
            c="#D9D9D9", s=1.5, alpha=0.18, depthshade=False,
        )
        if binned.shape[0]:
            abs_values = np.abs(binned[:, 2])
            nonzero = abs_values[abs_values > 0]
            scale = float(np.percentile(nonzero, 95)) if nonzero.size else 1.0
            per_lr_scale[lr_names[lr_i]] = scale
            height = np.clip(binned[:, 2] / (scale + 1e-12), -1.0, 1.0)
            keep = np.abs(height) >= float(min_relative_height)
            for x_pos, y_pos, z_height in zip(
                    binned[keep, 0], binned[keep, 1], height[keep]):
                color = "#D62728" if z_height > 0 else "#1F77B4"
                ax.quiver(
                    x_pos, y_pos, 0.0, 0.0, 0.0, z_height,
                    color=color, linewidth=0.8, arrow_length_ratio=0.25,
                )
        ax.set_title(lr_names[lr_i])
        ax.set_xlabel(f"{basis}_1")
        ax.set_ylabel(f"{basis}_2")
        ax.set_zlabel("mean signed dX/dt\n(scaled per LR)")
        ax.set_zlim(-1.05, 1.05)
        ax.view_init(elev=28, azim=-62)
        try:
            ax.set_box_aspect((1.4, 1.0, 0.65))
        except Exception:
            pass

    handles = [
        plt.Line2D([0], [0], color="#D62728", lw=2, label="positive dX/dt: increasing"),
        plt.Line2D([0], [0], color="#1F77B4", lw=2, label="negative dX/dt: decreasing"),
    ]
    fig.legend(handles=handles, loc="lower center", ncol=2, frameon=False)
    fig.suptitle("Spatial LR velocity: hex-bin mean signed dX/dt", y=0.99)
    fig.tight_layout(rect=(0, 0.05, 1, 0.96))
    path = os.path.join(
        plt_path, f"{save_prefix}{basis}_lrvelo_vertical_arrows.png"
    ) if save_plots else None
    _save_and_maybe_display(fig, path, show_plots=show_plots)
    return {
        "top_lr_indices": top_lr,
        "top_lr_names": [lr_names[i] for i in top_lr],
        "per_lr_95pct_abs_bin_velocity": per_lr_scale,
        "path": path,
    }


def compute_full_velocity_jacobian_norms(adata, model, jacobian_zx=None):
    """Summarize column norms of partial(dX,dY,dZ)/partial X_LR.

    J_xx uses the local derivative of dX/dt=eta*u-d*X with u held fixed.
    J_yx uses the analytic Hill derivative in ``model.y_velocity``.  J_zx is
    the existing cell x TG x LR Jacobian used by the earlier dynamic plots.
    """
    if model is None:
        raise ValueError("compute_full_velocity_jacobian_norms requires a trained model.")
    if "velocity_x" not in adata.obsm or "velocity_y" not in adata.obsm:
        raise KeyError("Run export_xode_visualization_state before the full Jacobian summary.")
    dxdt = _dense_float_array(adata.obsm["velocity_x"])
    dydt = _dense_float_array(adata.obsm["velocity_y"])
    if "velocity" not in adata.layers:
        raise KeyError("Missing adata.layers['velocity'] for dZ/dt.")
    dzdt = _dense_float_array(adata.layers["velocity"])
    n_cells, n_lr = dxdt.shape
    n_tf = dydt.shape[1]
    n_tg = dzdt.shape[1]

    if not hasattr(model, "lr_pair_degradation"):
        raise AttributeError("The model does not expose lr_pair_degradation().")
    d_lr = _to_numpy(model.lr_pair_degradation()).astype(float)
    if d_lr.size != n_lr:
        raise ValueError(f"d_lr has {d_lr.size} entries, expected {n_lr}.")
    jxx_sq = np.broadcast_to(d_lr[None, :] ** 2, (n_cells, n_lr)).copy()

    tflr_state = _to_numpy(model.TFLR_allscore).astype(float)
    expected_tflr = (n_cells, n_tf, n_lr)
    if tflr_state.shape != expected_tflr:
        raise ValueError(f"Expected model.TFLR_allscore shape {expected_tflr}, got {tflr_state.shape}.")
    v1 = np.clip(_to_numpy(model.V1).astype(float), 0, 5.0)
    k1 = np.clip(_to_numpy(model.K1).astype(float), 1e-6, 5.0)
    x_for_y = np.clip(tflr_state, 0, 10.0)
    jy_channels = v1[None, :, :] * k1[None, :, :] / (
        k1[None, :, :] + x_for_y + 1e-6
    ) ** 2
    if hasattr(model, "tflr_score_fn") and hasattr(model.tflr_score_fn, "tf_lr_mask"):
        jy_channels *= _to_numpy(model.tflr_score_fn.tf_lr_mask)[None, :, :]
    jyx_sq = np.sum(jy_channels ** 2, axis=1)

    if jacobian_zx is None:
        jacobian_zx = compute_lrtg_jacobian_from_v6_model(model)
    jacobian_zx = _dense_float_array(jacobian_zx)
    expected_jzx = (n_cells, n_tg, n_lr)
    if jacobian_zx.shape != expected_jzx:
        raise ValueError(f"Expected J_zx shape {expected_jzx}, got {jacobian_zx.shape}.")
    jzx_sq = np.sum(jacobian_zx ** 2, axis=1)

    column_norm = np.sqrt(jxx_sq + jyx_sq + jzx_sq)
    lr_names = _get_lr_names(adata, model, n_lr)
    return {
        "column_norm": column_norm,
        "cell_frobenius_norm": np.linalg.norm(column_norm, axis=1),
        "mean_jxx_norm": np.mean(np.sqrt(jxx_sq), axis=0),
        "mean_jyx_norm": np.mean(np.sqrt(jyx_sq), axis=0),
        "mean_jzx_norm": np.mean(np.sqrt(jzx_sq), axis=0),
        "mean_full_column_norm": np.mean(column_norm, axis=0),
        "lr_names": lr_names,
        "jacobian_zx": jacobian_zx,
    }


def plot_full_velocity_jacobian_effects(
        adata,
        jacobian_summary,
        basis="spatial",
        top_n_lr=25,
        bar_top_n_lr=15,
        n_time_bins=40,
        save_plots=False,
        show_plots=True,
        plt_path="",
        save_prefix=""):
    """Plot temporal heatmap, block norm bars, and spatial full-Jacobian norm."""
    column_norm = _dense_float_array(jacobian_summary["column_norm"])
    cell_norm = np.asarray(jacobian_summary["cell_frobenius_norm"], dtype=float)
    lr_names = list(jacobian_summary["lr_names"])
    mean_full = np.asarray(jacobian_summary["mean_full_column_norm"], dtype=float)
    top_lr = _select_top_indices(mean_full, top_n_lr)
    fit_t = _get_fit_t(adata)
    basis_key = basis if basis in adata.obsm else f"X_{basis}"
    if basis_key not in adata.obsm:
        raise KeyError(f"Missing embedding for basis={basis}.")
    coords = _dense_float_array(adata.obsm[basis_key])[:, :2]

    time_edges = np.linspace(np.nanmin(fit_t), np.nanmax(fit_t), int(n_time_bins) + 1)
    time_bin = np.clip(np.digitize(fit_t, time_edges) - 1, 0, len(time_edges) - 2)
    time_centers = 0.5 * (time_edges[:-1] + time_edges[1:])
    heat = np.full((len(time_centers), len(top_lr)), np.nan, dtype=float)
    for bin_i in range(len(time_centers)):
        mask = time_bin == bin_i
        if np.any(mask):
            heat[bin_i] = np.nanmean(column_norm[mask][:, top_lr], axis=0)

    fig, axes = plt.subplots(1, 3, figsize=(24, 7), gridspec_kw={"width_ratios": [1.2, 1.0, 0.9]})
    positive = heat[np.isfinite(heat) & (heat > 0)]
    heat_eps = max(float(np.min(positive)) * 0.1, 1e-12) if positive.size else 1e-12
    im = axes[0].imshow(
        np.log10(heat + heat_eps), aspect="auto", origin="lower", cmap="magma",
        extent=[-0.5, len(top_lr) - 0.5, time_centers[0], time_centers[-1]],
    )
    fig.colorbar(
        im, ax=axes[0],
        label=r"$\log_{10}\;mean_{cell\ bin}||\partial V/\partial x_{LR}||_2$",
    )
    axes[0].set_xticks(np.arange(len(top_lr)))
    axes[0].set_xticklabels([lr_names[i] for i in top_lr], rotation=90, fontsize=7)
    axes[0].set_xlabel("LR pair")
    axes[0].set_ylabel("fit_t")
    axes[0].set_title(r"Full $||\partial V_{xyz}/\partial x_{LR}||$ over latent time")

    bar_order = top_lr[:min(int(bar_top_n_lr), len(top_lr))][::-1]
    y_pos = np.arange(len(bar_order))
    bar_height = 0.22
    block_specs = [
        ("mean_jxx_norm", -bar_height, "#4C78A8", r"$||\partial(dX/dt)/\partial x||$"),
        ("mean_jyx_norm", 0.0, "#F58518", r"$||\partial(dY/dt)/\partial x||$"),
        ("mean_jzx_norm", bar_height, "#54A24B", r"$||\partial(dZ/dt)/\partial x||$"),
    ]
    for key, offset, color, label in block_specs:
        values = np.asarray(jacobian_summary[key], dtype=float)[bar_order]
        axes[1].barh(y_pos + offset, values, height=bar_height, color=color, label=label)
    axes[1].plot(mean_full[bar_order], y_pos, "ko", markersize=3.5, label="full column norm")
    axes[1].set_yticks(y_pos)
    axes[1].set_yticklabels([lr_names[i] for i in bar_order], fontsize=8)
    axes[1].set_xlabel("mean cell sensitivity norm")
    axes[1].set_title("X/Y/Z Jacobian block norms")
    axes[1].legend(fontsize=7, frameon=False)

    finite_cell = cell_norm[np.isfinite(cell_norm)]
    vmin = float(np.percentile(finite_cell, 1)) if finite_cell.size else 0.0
    vmax = float(np.percentile(finite_cell, 99)) if finite_cell.size else 1.0
    scatter = axes[2].scatter(
        coords[:, 0], coords[:, 1], c=cell_norm, s=10,
        cmap="inferno", vmin=vmin, vmax=vmax, linewidths=0,
    )
    fig.colorbar(scatter, ax=axes[2], label=r"$||\partial V_{xyz}/\partial x||_F$")
    axes[2].set_title("Spatial full-velocity sensitivity")
    axes[2].set_xlabel(f"{basis}_1")
    axes[2].set_ylabel(f"{basis}_2")
    if basis == "spatial":
        axes[2].set_aspect("equal")
    fig.tight_layout()
    path = os.path.join(
        plt_path, f"{save_prefix}{basis}_full_velocity_jacobian_effects.png"
    ) if save_plots else None
    _save_and_maybe_display(fig, path, show_plots=show_plots)
    return {"top_lr_indices": top_lr, "path": path}


def _y_state_from_lr_state(model, fit_t, x_lr, y0):
    """Evaluate the current dynamic X->Y map for an explicit cell x LR state."""
    dtype = x_lr.dtype
    tf_lr_mask = model.tflr_score_fn.tf_lr_mask.detach().to(
        device=x_lr.device, dtype=dtype
    )
    x_tflr_raw = tf_lr_mask.unsqueeze(0) * x_lr.unsqueeze(1)
    x_tflr = x_tflr_raw.clamp(min=0.0, max=10.0)

    v1 = model.V1.detach().to(device=x_lr.device, dtype=dtype).clamp(min=0.0, max=5.0)
    k1 = model.K1.detach().to(device=x_lr.device, dtype=dtype).clamp(min=1e-6, max=5.0)
    beta = model.beta.detach().to(device=x_lr.device, dtype=dtype).clamp(min=0.0, max=3.0)
    tf_expression = model.TFs_expr.detach().to(
        device=x_lr.device, dtype=dtype
    ).clamp(min=0.0, max=10.0)
    y0_raw = y0.detach().to(device=x_lr.device, dtype=dtype)
    y0_clamped = y0_raw.clamp(min=1e-6, max=10.0)

    hill = v1.unsqueeze(0) * x_tflr / (k1.unsqueeze(0) + x_tflr + 1e-6)
    production_y = (torch.sum(hill, dim=2) * tf_expression).clamp(
        min=-1e3, max=1e3
    )
    t = fit_t.to(device=x_lr.device, dtype=dtype).unsqueeze(1)
    beta_t = (beta.unsqueeze(0) * t).clamp(max=5.0)
    production_exp = (production_y * torch.exp(beta_t)).clamp(
        min=-1e5, max=1e5
    )
    trapezoid_term = (
        (y0_clamped.unsqueeze(0) + production_exp) * t / 2.0
        + y0_clamped.unsqueeze(0)
    ).clamp(min=-1e5, max=1e5)
    y_state = (trapezoid_term * torch.exp(-beta_t)).clamp(
        min=0.0, max=100.0
    )
    # ``solve_ym`` returns the un-clamped root state exactly when t == 0.
    return torch.where(t == 0.0, y0_raw.unsqueeze(0), y_state)


def _z_velocity_from_y_state(model, y_state, z_state):
    """Evaluate the current dynamic Y->dZ/dt map while holding Z fixed."""
    dtype = y_state.dtype
    regulate = model.regulate.detach().to(device=y_state.device, dtype=dtype)
    v2 = model.V2.detach().to(device=y_state.device, dtype=dtype)
    k2 = model.K2.detach().to(device=y_state.device, dtype=dtype)
    # Match Demo/models/Input_prepare.py:get_raw_velo exactly because that is
    # the function used to export adata.layers['velocity'] in this notebook.
    gamma = model.gamma.detach().to(device=y_state.device, dtype=dtype)
    zero = torch.zeros_like(v2)
    v2_masked = torch.where(regulate == 1, v2, zero)
    k2_masked = torch.where(regulate == 1, k2, zero)
    regulated_y = regulate.unsqueeze(0) * y_state.unsqueeze(1)
    denominator = k2_masked.unsqueeze(0) + regulated_y + 1e-12
    production_z = torch.sum(v2_masked.unsqueeze(0) * regulated_y / denominator, dim=2)
    return production_z - gamma.unsqueeze(0) * z_state


def _single_cell_z_velocity_from_lr_state(
        model, fit_t_cell, x_lr_cell, z_state_cell, y0, tf_expression_cell):
    """Single-cell dynamic X->Y->dZ/dt map used by batched automatic differentiation."""
    dtype = x_lr_cell.dtype
    device = x_lr_cell.device
    tf_lr_mask = model.tflr_score_fn.tf_lr_mask.detach().to(
        device=device, dtype=dtype
    )
    x_tflr = (tf_lr_mask * x_lr_cell.unsqueeze(0)).clamp(min=0.0, max=10.0)
    v1 = model.V1.detach().to(device=device, dtype=dtype).clamp(min=0.0, max=5.0)
    k1 = model.K1.detach().to(device=device, dtype=dtype).clamp(min=1e-6, max=5.0)
    beta = model.beta.detach().to(device=device, dtype=dtype).clamp(min=0.0, max=3.0)
    tf_expression = tf_expression_cell.to(device=device, dtype=dtype).clamp(
        min=0.0, max=10.0
    )
    y0_raw = y0.detach().to(device=device, dtype=dtype)
    y0_clamped = y0_raw.clamp(min=1e-6, max=10.0)

    hill = v1 * x_tflr / (k1 + x_tflr + 1e-6)
    production_y = (torch.sum(hill, dim=1) * tf_expression).clamp(
        min=-1e3, max=1e3
    )
    beta_t = (beta * fit_t_cell).clamp(max=5.0)
    production_exp = (production_y * torch.exp(beta_t)).clamp(
        min=-1e5, max=1e5
    )
    trapezoid = (
        (y0_clamped + production_exp) * fit_t_cell / 2.0 + y0_clamped
    ).clamp(min=-1e5, max=1e5)
    y_state = (trapezoid * torch.exp(-beta_t)).clamp(min=0.0, max=100.0)
    y_state = torch.where(fit_t_cell == 0.0, y0_raw, y_state)

    regulate = model.regulate.detach().to(device=device, dtype=dtype)
    v2 = model.V2.detach().to(device=device, dtype=dtype)
    k2 = model.K2.detach().to(device=device, dtype=dtype)
    gamma = model.gamma.detach().to(device=device, dtype=dtype)
    zero = torch.zeros_like(v2)
    v2_masked = torch.where(regulate == 1, v2, zero)
    k2_masked = torch.where(regulate == 1, k2, zero)
    regulated_y = regulate * y_state.unsqueeze(0)
    production_z = torch.sum(
        v2_masked * regulated_y
        / (k2_masked + regulated_y + 1e-12),
        dim=1,
    )
    return production_z - gamma * z_state_cell


def _cellwise_jacobian_autodiff(
        model, fit_t, x_lr, z_state, y0, chunk_size=64):
    """Return cell-wise d(dZ/dt)/dX without constructing cross-cell blocks."""
    if not hasattr(torch, "func"):
        raise RuntimeError("Current PyTorch does not provide torch.func.jacrev/vmap.")
    tf_expression = model.TFs_expr.detach().to(
        device=x_lr.device, dtype=x_lr.dtype
    )

    def single_forward(x_cell, t_cell, z_cell, tf_cell):
        return _single_cell_z_velocity_from_lr_state(
            model, t_cell, x_cell, z_cell, y0, tf_cell
        )

    single_jacobian = torch.func.jacrev(single_forward, argnums=0)
    chunks = []
    chunk_size = max(1, int(chunk_size))
    with torch.enable_grad():
        for start in range(0, x_lr.shape[0], chunk_size):
            stop = min(start + chunk_size, x_lr.shape[0])
            chunks.append(
                torch.func.vmap(single_jacobian)(
                    x_lr[start:stop],
                    fit_t[start:stop],
                    z_state[start:stop],
                    tf_expression[start:stop],
                ).detach()
            )
    return torch.cat(chunks, dim=0)


def _cellwise_jvp_autodiff(
        model, fit_t, x_lr, dxdt, z_state, y0, chunk_size=64):
    """Compute the same directional derivative independently with forward-mode AD."""
    tf_expression = model.TFs_expr.detach().to(
        device=x_lr.device, dtype=x_lr.dtype
    )

    def single_jvp(x_cell, direction_cell, t_cell, z_cell, tf_cell):
        def forward_for_x(x_value):
            return _single_cell_z_velocity_from_lr_state(
                model, t_cell, x_value, z_cell, y0, tf_cell
            )

        return torch.func.jvp(
            forward_for_x, (x_cell,), (direction_cell,)
        )[1]

    chunks = []
    chunk_size = max(1, int(chunk_size))
    with torch.enable_grad():
        for start in range(0, x_lr.shape[0], chunk_size):
            stop = min(start + chunk_size, x_lr.shape[0])
            chunks.append(
                torch.func.vmap(single_jvp)(
                    x_lr[start:stop],
                    dxdt[start:stop],
                    fit_t[start:stop],
                    z_state[start:stop],
                    tf_expression[start:stop],
                ).detach()
            )
    return torch.cat(chunks, dim=0)


def compute_x_growth_support_to_z(
        adata,
        model,
        x_state_key="state_x",
        dxdt_key="velocity_x",
        z_state_key="z_pred_xode",
        z_velocity_key="velocity",
        delta_t=0.02,
        jvp_check_step=1e-5,
        jacobian_chunk_size=64,
        min_z_speed_percentile=10,
        verbose=True):
    """Map dX/dt into TG space and measure whether X growth supports dZ/dt.

    The current-dynamic local directional derivative is

        a_X = [partial(dZ/dt) / partial X] (dX/dt).

    ``a_X`` has TG-velocity-change units (Z/time^2), not LR units.  Its cosine
    with dZ/dt therefore answers the intended directional question: positive
    means that continued X growth increases the current Z-velocity direction,
    while negative means that it reduces or reverses that direction.

    ``delta_t`` is used only to express the local effect as an intuitive
    one-step percentage.  The Jacobian-vector product itself is independent of
    that display step.
    """
    if model is None:
        raise ValueError("compute_x_growth_support_to_z requires a trained dynamic model.")
    for key in (x_state_key, dxdt_key):
        if key not in adata.obsm:
            raise KeyError(f"Missing adata.obsm['{key}']; run export_xode_visualization_state first.")
    if z_state_key not in adata.obsm:
        raise KeyError(f"Missing adata.obsm['{z_state_key}']; run export_xode_visualization_state first.")
    if z_velocity_key not in adata.layers:
        raise KeyError(f"Missing adata.layers['{z_velocity_key}'] for total dZ/dt.")
    if not hasattr(model, "tflr_score_fn") or not hasattr(model.tflr_score_fn, "tf_lr_mask"):
        raise AttributeError("The current-dynamic X->Z calculation requires model.tflr_score_fn.tf_lr_mask.")
    if float(delta_t) <= 0:
        raise ValueError("delta_t must be positive.")
    if float(jvp_check_step) <= 0:
        raise ValueError("jvp_check_step must be positive.")

    device = model.TGs_expr.device
    # Post-hoc directional derivatives are evaluated in float64.  The finite
    # step can be much smaller than the absolute TG production/degradation
    # terms, so float32 subtraction can otherwise create a misleadingly large
    # linearization error.
    calc_dtype = torch.float64
    x_lr = torch.as_tensor(
        _dense_float_array(adata.obsm[x_state_key]), dtype=calc_dtype, device=device
    )
    dxdt = torch.as_tensor(
        _dense_float_array(adata.obsm[dxdt_key]), dtype=calc_dtype, device=device
    )
    z_state = torch.as_tensor(
        _dense_float_array(adata.obsm[z_state_key]), dtype=calc_dtype, device=device
    )
    dzdt_reference = _dense_float_array(adata.layers[z_velocity_key])
    fit_t_np = _get_fit_t(adata, model=model)
    fit_t = torch.as_tensor(fit_t_np, dtype=calc_dtype, device=device)
    if x_lr.shape != dxdt.shape:
        raise ValueError(f"X and dX/dt shapes differ: {tuple(x_lr.shape)} vs {tuple(dxdt.shape)}.")
    if z_state.shape != torch.Size(dzdt_reference.shape):
        raise ValueError(
            f"Z and dZ/dt shapes differ: {tuple(z_state.shape)} vs {dzdt_reference.shape}."
        )

    with torch.no_grad():
        y0 = model.calculate_initial_y0().detach()
        y_state = _y_state_from_lr_state(model, fit_t, x_lr, y0)
        vz_from_current_x = _z_velocity_from_y_state(model, y_state, z_state)

        # Analytic current-dynamic partial Y / partial X.  y0 and the observed TF
        # abundance are held fixed, matching a local cell-state perturbation.
        tf_lr_mask = model.tflr_score_fn.tf_lr_mask.detach().to(
            device=device, dtype=calc_dtype
        )
        v1 = model.V1.detach().to(device=device, dtype=calc_dtype).clamp(min=0.0, max=5.0)
        k1 = model.K1.detach().to(device=device, dtype=calc_dtype).clamp(min=1e-6, max=5.0)
        beta = model.beta.detach().to(device=device, dtype=calc_dtype).clamp(min=0.0, max=3.0)
        tf_expression = model.TFs_expr.detach().to(
            device=device, dtype=calc_dtype
        ).clamp(min=0.0, max=10.0)
        x_tflr_raw = tf_lr_mask.unsqueeze(0) * x_lr.unsqueeze(1)
        x_tflr = x_tflr_raw.clamp(min=0.0, max=10.0)
        hill_derivative = (
            v1.unsqueeze(0) * (k1.unsqueeze(0) + 1e-6)
            / (k1.unsqueeze(0) + x_tflr + 1e-6).pow(2)
        )
        # Directional derivatives at clamp boundaries must follow the actual
        # dX/dt direction.  A saturated channel can re-enter the active range
        # when the direction points inward; an outward direction stays flat.
        x_direction = tf_lr_mask.unsqueeze(0) * dxdt.unsqueeze(1)
        x_active = (
            ((x_tflr_raw > 0.0) & (x_tflr_raw < 10.0))
            | ((x_tflr_raw == 0.0) & (x_direction > 0.0))
            | ((x_tflr_raw == 10.0) & (x_direction < 0.0))
        ).to(calc_dtype) * tf_lr_mask.unsqueeze(0)
        dproduction_dx = hill_derivative * x_active * tf_expression.unsqueeze(2)
        hill = v1.unsqueeze(0) * x_tflr / (
            k1.unsqueeze(0) + x_tflr + 1e-6
        )
        production_raw = torch.sum(hill, dim=2) * tf_expression
        production_y = production_raw.clamp(min=-1e3, max=1e3)
        production_direction = torch.sum(
            dproduction_dx * dxdt.unsqueeze(1), dim=2
        )
        production_active = (
            ((production_raw > -1e3) & (production_raw < 1e3))
            | ((production_raw == -1e3) & (production_direction > 0.0))
            | ((production_raw == 1e3) & (production_direction < 0.0))
        ).to(calc_dtype)
        dproduction_dx = dproduction_dx * production_active.unsqueeze(2)

        beta_t = (beta.unsqueeze(0) * fit_t.unsqueeze(1)).clamp(max=5.0)
        exp_beta_t = torch.exp(beta_t)
        production_exp_raw = production_y * exp_beta_t
        production_exp = production_exp_raw.clamp(min=-1e5, max=1e5)
        dproduction_exp_pre_dx = (
            dproduction_dx * exp_beta_t.unsqueeze(2)
        )
        production_exp_direction = torch.sum(
            dproduction_exp_pre_dx * dxdt.unsqueeze(1), dim=2
        )
        production_exp_active = (
            ((production_exp_raw > -1e5) & (production_exp_raw < 1e5))
            | ((production_exp_raw == -1e5) & (production_exp_direction > 0.0))
            | ((production_exp_raw == 1e5) & (production_exp_direction < 0.0))
        ).to(calc_dtype)
        dproduction_exp_dx = (
            dproduction_exp_pre_dx * production_exp_active.unsqueeze(2)
        )

        y0_clamped = y0.to(device=device, dtype=calc_dtype).clamp(min=1e-6, max=10.0)
        trapezoid_raw = (
            (y0_clamped.unsqueeze(0) + production_exp) * fit_t.unsqueeze(1) / 2.0
            + y0_clamped.unsqueeze(0)
        )
        dtrapezoid_pre_dx = (
            dproduction_exp_dx * fit_t[:, None, None] / 2.0
        )
        trapezoid_direction = torch.sum(
            dtrapezoid_pre_dx * dxdt.unsqueeze(1), dim=2
        )
        trapezoid_active = (
            ((trapezoid_raw > -1e5) & (trapezoid_raw < 1e5))
            | ((trapezoid_raw == -1e5) & (trapezoid_direction > 0.0))
            | ((trapezoid_raw == 1e5) & (trapezoid_direction < 0.0))
        ).to(calc_dtype)
        dtrapezoid_dx = (
            dtrapezoid_pre_dx * trapezoid_active.unsqueeze(2)
        )
        trapezoid_state = trapezoid_raw.clamp(min=-1e5, max=1e5)
        exp_neg_beta_t = torch.exp(-beta_t)
        y_pre_raw = trapezoid_state * exp_neg_beta_t
        dy_pre_dx = dtrapezoid_dx * exp_neg_beta_t.unsqueeze(2)
        y_direction = torch.sum(dy_pre_dx * dxdt.unsqueeze(1), dim=2)
        y_active = (
            ((y_pre_raw > 0.0) & (y_pre_raw < 100.0))
            | ((y_pre_raw == 0.0) & (y_direction > 0.0))
            | ((y_pre_raw == 100.0) & (y_direction < 0.0))
        ).to(calc_dtype)
        non_root = (fit_t != 0.0).to(calc_dtype)
        dy_dx = (
            dy_pre_dx * y_active.unsqueeze(2)
            * non_root[:, None, None]
        )

        regulate = model.regulate.detach().to(device=device, dtype=calc_dtype)
        v2 = model.V2.detach().to(device=device, dtype=calc_dtype)
        k2 = model.K2.detach().to(device=device, dtype=calc_dtype)
        zero = torch.zeros_like(v2)
        v2_masked = torch.where(regulate == 1, v2, zero)
        k2_masked = torch.where(regulate == 1, k2, zero)
        denominator = (
            k2_masked.unsqueeze(0) + regulate.unsqueeze(0) * y_state.unsqueeze(1)
            + 1e-12
        )
        dzvelocity_dy = (
            regulate.unsqueeze(0) * v2_masked.unsqueeze(0)
            * (k2_masked.unsqueeze(0) + 1e-12) / denominator.pow(2)
        )

        hand_jacobian_vz_x = torch.einsum("cgf,cfl->cgl", dzvelocity_dy, dy_dx)
        hand_x_growth_effect = torch.sum(
            hand_jacobian_vz_x * dxdt.unsqueeze(1), dim=2
        )

        # Use automatic differentiation of the exact same dynamic forward map for
        # all H1/H2 effects.  Chunked cell-wise jacrev avoids the enormous
        # cross-cell Jacobian while retaining the full TG x LR block per cell.
        jacobian_vz_x = _cellwise_jacobian_autodiff(
            model, fit_t, x_lr, z_state, y0,
            chunk_size=jacobian_chunk_size,
        )
        # torch.clamp uses a fixed subgradient at exact boundaries.  Convert it
        # to the one-sided derivative of the actual constrained step
        # max(0, X + eps*dX/dt): outward directions stay flat, inward
        # directions re-enter the differentiable interval.
        x_direction_gate = (
            ((x_lr > 0.0) & (x_lr < 10.0))
            | ((x_lr == 0.0) & (dxdt > 0.0))
            | ((x_lr == 10.0) & (dxdt < 0.0))
        ).to(calc_dtype)
        dxdt_effective = dxdt * x_direction_gate
        jacobian_vz_x = jacobian_vz_x * x_direction_gate.unsqueeze(1)
        effect_by_lr = jacobian_vz_x * dxdt_effective.unsqueeze(1)
        x_growth_effect = torch.sum(effect_by_lr, dim=2)
        # Independent forward-mode AD check of the reverse-mode jacrev
        # contraction.  This is the derivative-consistency invariant used by
        # H1; unlike a finite difference it does not depend on an arbitrary
        # epsilon or mix derivative error with local curvature.
        forward_autodiff_jvp = _cellwise_jvp_autodiff(
            model, fit_t, x_lr, dxdt_effective, z_state, y0,
            chunk_size=jacobian_chunk_size,
        )
        hand_vs_autodiff_jvp_error = torch.linalg.vector_norm(
            hand_x_growth_effect - x_growth_effect
        ) / (torch.linalg.vector_norm(x_growth_effect) + 1e-12)

        # The finite forward step provides the exact nonlinear display change.
        # JVP correctness is checked separately with the tiny jvp_check_step.
        x_future = torch.clamp(x_lr + float(delta_t) * dxdt, min=0.0)
        y_future = _y_state_from_lr_state(model, fit_t, x_future, y0)
        vz_future = _z_velocity_from_y_state(model, y_future, z_state)
        exact_step_change = vz_future - vz_from_current_x
        linear_step_change = float(delta_t) * x_growth_effect

        # Retain a float64 directional finite difference as a non-blocking
        # diagnostic for local curvature/nonsmoothness.  ``delta_t`` remains
        # the biologically readable display step.
        check_step = float(jvp_check_step)
        x_check = torch.clamp(x_lr + check_step * dxdt, min=0.0)
        y_check = _y_state_from_lr_state(model, fit_t, x_check, y0)
        vz_check = _z_velocity_from_y_state(model, y_check, z_state)
        numerical_jvp = (vz_check - vz_from_current_x) / check_step

    vz_from_current_x = _to_numpy(vz_from_current_x)
    jacobian_vz_x = _to_numpy(jacobian_vz_x)
    effect_by_lr = _to_numpy(effect_by_lr)
    x_growth_effect = _to_numpy(x_growth_effect)
    forward_autodiff_jvp = _to_numpy(forward_autodiff_jvp)
    exact_step_change = _to_numpy(exact_step_change)
    linear_step_change = _to_numpy(linear_step_change)
    numerical_jvp = _to_numpy(numerical_jvp)
    hand_vs_autodiff_jvp_error = float(
        hand_vs_autodiff_jvp_error.detach().cpu().item()
    )

    eps = 1e-12
    z_speed = np.linalg.norm(dzdt_reference, axis=1)
    effect_speed = np.linalg.norm(x_growth_effect, axis=1)
    finite_speed = z_speed[np.isfinite(z_speed)]
    if finite_speed.size == 0:
        raise ValueError("Total dZ/dt contains no finite cell-wise speeds.")
    speed_cutoff = np.nanpercentile(finite_speed, float(min_z_speed_percentile))
    valid_z = np.isfinite(z_speed) & (z_speed >= speed_cutoff) & (z_speed > eps)
    valid_direction = valid_z & np.isfinite(effect_speed) & (effect_speed > eps)

    dot = np.sum(x_growth_effect * dzdt_reference, axis=1)
    cosine = np.full(adata.n_obs, np.nan, dtype=float)
    cosine[valid_direction] = dot[valid_direction] / (
        effect_speed[valid_direction] * z_speed[valid_direction] + eps
    )
    parallel_rate = np.full(adata.n_obs, np.nan, dtype=float)
    parallel_rate[valid_z] = dot[valid_z] / (z_speed[valid_z] ** 2 + eps)
    linear_step_fraction = float(delta_t) * parallel_rate
    exact_step_fraction = np.full(adata.n_obs, np.nan, dtype=float)
    exact_step_fraction[valid_z] = np.sum(
        exact_step_change[valid_z] * dzdt_reference[valid_z], axis=1
    ) / (z_speed[valid_z] ** 2 + eps)

    lr_parallel_rate = np.full((adata.n_obs, x_lr.shape[1]), np.nan, dtype=float)
    lr_dot = np.einsum("cgl,cg->cl", effect_by_lr, dzdt_reference)
    lr_parallel_rate[valid_z] = lr_dot[valid_z] / (z_speed[valid_z, None] ** 2 + eps)
    lr_step_fraction = float(delta_t) * lr_parallel_rate

    baseline_relative_error = np.linalg.norm(vz_from_current_x - dzdt_reference) / (
        np.linalg.norm(dzdt_reference) + eps
    )
    autodiff_jvp_relative_error = np.linalg.norm(
        forward_autodiff_jvp - x_growth_effect
    ) / (np.linalg.norm(forward_autodiff_jvp) + eps)
    finite_difference_jvp_relative_error = np.linalg.norm(
        numerical_jvp - x_growth_effect
    ) / (np.linalg.norm(numerical_jvp) + eps)
    finite_step_linearization_error = np.linalg.norm(
        exact_step_change - linear_step_change
    ) / (
        np.linalg.norm(exact_step_change) + eps
    )
    valid_cosine = cosine[np.isfinite(cosine)]
    valid_step = exact_step_fraction[np.isfinite(exact_step_fraction)]
    summary = {
        "n_valid_direction_cells": int(valid_cosine.size),
        "supportive_cell_fraction": (
            float(np.mean(valid_cosine > 0.0)) if valid_cosine.size else np.nan
        ),
        "median_cosine": float(np.nanmedian(valid_cosine)) if valid_cosine.size else np.nan,
        "mean_cosine": float(np.nanmean(valid_cosine)) if valid_cosine.size else np.nan,
        "median_exact_step_fraction": (
            float(np.nanmedian(valid_step)) if valid_step.size else np.nan
        ),
        "mean_exact_step_fraction": float(np.nanmean(valid_step)) if valid_step.size else np.nan,
        "delta_t": float(delta_t),
        "baseline_relative_error": float(baseline_relative_error),
        "autodiff_jvp_relative_error": float(autodiff_jvp_relative_error),
        # Backward-compatible name used by earlier notebook cells.
        "analytic_jvp_relative_error": float(autodiff_jvp_relative_error),
        "finite_difference_jvp_relative_error": float(
            finite_difference_jvp_relative_error
        ),
        "hand_vs_autodiff_jvp_relative_error": hand_vs_autodiff_jvp_error,
        "jacobian_method": "torch.func.vmap(jacrev)",
        "jacobian_chunk_size": int(jacobian_chunk_size),
        "jvp_check_step": float(jvp_check_step),
        "finite_step_linearization_relative_error": float(finite_step_linearization_error),
        # Backward-compatible name for callers that consumed the old summary.
        "linear_jvp_step_relative_error": float(finite_step_linearization_error),
    }
    if verbose:
        print(
            "[dynamic X-growth -> dZ/dt] valid cells="
            f"{summary['n_valid_direction_cells']}; supportive="
            f"{summary['supportive_cell_fraction']:.1%}; median cosine="
            f"{summary['median_cosine']:.3f}."
        )
        print(
            f"[dynamic X-growth -> dZ/dt] over delta_t={float(delta_t):.3f}, median exact "
            f"parallel change={summary['median_exact_step_fraction']:.2%}; "
            f"mean={summary['mean_exact_step_fraction']:.2%}."
        )
        print(
            "[dynamic X-growth -> dZ/dt] current-forward vs exported dZ/dt relative error="
            f"{baseline_relative_error:.3e}; reverse-jacrev vs forward-jvp error="
            f"{autodiff_jvp_relative_error:.3e}; finite-difference vs autodiff "
            f"JVP diagnostic={finite_difference_jvp_relative_error:.3e}; "
            "finite-step linearization error="
            f"{finite_step_linearization_error:.3e}."
        )
        print(
            "[dynamic X-growth -> dZ/dt] hand-derived vs autodiff JVP diagnostic="
            f"{hand_vs_autodiff_jvp_error:.3e}; H1/H2 use autodiff."
        )

    return {
        "fit_t": fit_t_np,
        "lr_names": _get_lr_names(adata, model, x_lr.shape[1]),
        "dzdt": dzdt_reference,
        "vz_from_current_x": vz_from_current_x,
        "jacobian_vz_x": jacobian_vz_x,
        "effect_by_lr": effect_by_lr,
        "x_growth_effect": x_growth_effect,
        "forward_autodiff_jvp": forward_autodiff_jvp,
        "numerical_jvp": numerical_jvp,
        "exact_step_change": exact_step_change,
        "cosine": cosine,
        "parallel_rate": parallel_rate,
        "linear_step_fraction": linear_step_fraction,
        "exact_step_fraction": exact_step_fraction,
        "lr_step_fraction": lr_step_fraction,
        "valid_z": valid_z,
        "valid_direction": valid_direction,
        "summary": summary,
    }


def plot_x_growth_support_spatial(
        adata,
        growth_summary,
        basis="spatial",
        expression_key="Imputate",
        total_velocity_key="velocity",
        color_key="Cluster",
        n_neighbors=30,
        neighbor_rep="X_pca",
        density=2.0,
        smooth=0.5,
        save_plots=False,
        show_plots=True,
        plt_path="",
        save_prefix="H1_"):
    """Plot total dZ/dt and the current-dynamic X-growth JVP on one spatial graph."""
    if expression_key not in adata.layers:
        raise KeyError(f"Missing adata.layers['{expression_key}'] for velocity projection.")
    plot_basis = basis[2:] if basis.startswith("X_") else basis
    basis_key = basis if basis in adata.obsm else f"X_{plot_basis}"
    if basis_key not in adata.obsm:
        raise KeyError(f"Missing adata.obsm['{basis}'] or adata.obsm['X_{plot_basis}'].")
    coords = _dense_float_array(adata.obsm[basis_key])[:, :2]

    out = adata.copy()
    out.obsm[f"X_{plot_basis}"] = coords.copy()
    out.layers[total_velocity_key] = growth_summary["dzdt"]
    effect_key = "velocity_x_growth_effect_on_dzdt"
    out.layers[effect_key] = growth_summary["x_growth_effect"]
    out.obs["x_growth_to_dzdt_cosine"] = growth_summary["cosine"]
    out.obs["x_growth_exact_step_fraction"] = growth_summary["exact_step_fraction"]

    # Reuse the same PCA/expression neighbor graph as the original dZ/dt
    # baseline.  The two streams therefore differ only in their TG-space
    # vector fields; `basis='spatial'` controls display, not neighbor discovery.
    _install_velocity_neighbor_graph(
        out, adata, neighbor_rep=neighbor_rep, n_neighbors=n_neighbors
    )
    for vkey in (total_velocity_key, effect_key):
        scv.tl.velocity_graph(
            out, basis=plot_basis, vkey=vkey, xkey=expression_key
        )
        scv.tl.velocity_embedding(out, basis=plot_basis, vkey=vkey)

    fig, axes = plt.subplots(1, 4, figsize=(24, 5.8))
    common_stream = dict(
        basis=plot_basis,
        color=color_key if color_key in out.obs else None,
        density=density,
        smooth=smooth,
        cutoff_perc=0,
        linewidth=None,
        arrow_size=1.0,
        legend_loc="right margin",
        show=False,
    )
    scv.pl.velocity_embedding_stream(
        out, vkey=total_velocity_key, title=r"Total $dZ/dt$ (TG space)",
        ax=axes[0], **common_stream
    )
    scv.pl.velocity_embedding_stream(
        out, vkey=effect_key,
        title=r"X-growth effect: $J_{v_Z,X}(dX/dt)$",
        ax=axes[1], **common_stream
    )

    cosine = growth_summary["cosine"]
    scatter_cos = axes[2].scatter(
        coords[:, 0], coords[:, 1], c=cosine, s=12, cmap="coolwarm",
        vmin=-1.0, vmax=1.0, linewidths=0
    )
    fig.colorbar(scatter_cos, ax=axes[2], label=r"cosine with total $dZ/dt$")
    axes[2].set_title(
        "Does X growth support the current Z direction?\n"
        f"supportive cells = {growth_summary['summary']['supportive_cell_fraction']:.1%}"
    )

    step_percent = 100.0 * growth_summary["exact_step_fraction"]
    finite_abs = np.abs(step_percent[np.isfinite(step_percent)])
    limit = float(np.nanpercentile(finite_abs, 95)) if finite_abs.size else 1.0
    limit = max(limit, 1e-6)
    scatter_step = axes[3].scatter(
        coords[:, 0], coords[:, 1], c=step_percent, s=12, cmap="coolwarm",
        vmin=-limit, vmax=limit, linewidths=0
    )
    delta_t = growth_summary["summary"]["delta_t"]
    fig.colorbar(
        scatter_step, ax=axes[3],
        label=rf"parallel change over $\Delta t={delta_t:g}$ (%)"
    )
    axes[3].set_title(
        "How much does X growth change dZ/dt?\n"
        f"median = {100.0 * growth_summary['summary']['median_exact_step_fraction']:.2f}%"
    )
    for ax in axes[2:]:
        ax.set_xlabel(f"{plot_basis}_1")
        ax.set_ylabel(f"{plot_basis}_2")
        if plot_basis == "spatial":
            ax.set_aspect("equal")
    fig.suptitle(
        "Current-dynamic test of whether increasing X reinforces the observed TG-velocity direction",
        y=1.02,
    )
    fig.tight_layout()
    path = os.path.join(
        plt_path, f"{save_prefix}{plot_basis}_x_growth_supports_dzdt.png"
    ) if save_plots else None
    _save_and_maybe_display(fig, path, show_plots=show_plots)
    return {"adata": out, "path": path}


def plot_lr_x_growth_support(
        growth_summary,
        top_n_lr=20,
        n_time_bins=40,
        save_plots=False,
        show_plots=True,
        plt_path="",
        save_prefix="H2_"):
    """Attribute the common-TG-space X-growth support score to LR pairs."""
    fit_t = np.asarray(growth_summary["fit_t"], dtype=float)
    lr_step_fraction = np.asarray(growth_summary["lr_step_fraction"], dtype=float)
    lr_names = _as_list(
        growth_summary.get("lr_names"), lr_step_fraction.shape[1], "LR"
    )
    valid = np.asarray(growth_summary["valid_z"], dtype=bool)
    if not np.any(valid):
        raise ValueError("No cells pass the dZ/dt speed filter.")

    mean_lr = np.nanmean(lr_step_fraction[valid], axis=0)
    top_lr = _select_top_indices(np.abs(mean_lr), top_n_lr)
    if top_lr.size == 0:
        raise ValueError("No finite LR-specific X-growth contribution was found.")

    finite_t = fit_t[np.isfinite(fit_t)]
    t_min, t_max = float(np.min(finite_t)), float(np.max(finite_t))
    if t_max <= t_min:
        t_max = t_min + 1.0
    edges = np.linspace(t_min, t_max, int(n_time_bins) + 1)
    centers = 0.5 * (edges[:-1] + edges[1:])
    bin_id = np.clip(np.digitize(fit_t, edges) - 1, 0, int(n_time_bins) - 1)
    binned_lr = np.full((top_lr.size, int(n_time_bins)), np.nan, dtype=float)
    total_binned = np.full(int(n_time_bins), np.nan, dtype=float)
    supportive_binned = np.full(int(n_time_bins), np.nan, dtype=float)
    total_step = np.asarray(growth_summary["exact_step_fraction"], dtype=float)
    cosine = np.asarray(growth_summary["cosine"], dtype=float)
    for b in range(int(n_time_bins)):
        cells = valid & (bin_id == b)
        if np.any(cells):
            binned_lr[:, b] = np.nanmean(lr_step_fraction[cells][:, top_lr], axis=0)
            total_binned[b] = np.nanmean(total_step[cells])
            finite_cos = cosine[cells & np.isfinite(cosine)]
            if finite_cos.size:
                supportive_binned[b] = np.mean(finite_cos > 0.0)

    fig, axes = plt.subplots(
        1, 3, figsize=(23, max(6.5, 0.32 * top_lr.size + 2.2)),
        gridspec_kw={"width_ratios": [2.2, 1.15, 1.35]}
    )
    heat_percent = 100.0 * binned_lr
    finite_abs = np.abs(heat_percent[np.isfinite(heat_percent)])
    heat_limit = float(np.nanpercentile(finite_abs, 97)) if finite_abs.size else 1.0
    heat_limit = max(heat_limit, 1e-8)
    im = axes[0].imshow(
        heat_percent, aspect="auto", interpolation="nearest", cmap="coolwarm",
        vmin=-heat_limit, vmax=heat_limit,
        extent=[t_min, t_max, top_lr.size - 0.5, -0.5]
    )
    axes[0].set_yticks(np.arange(top_lr.size))
    axes[0].set_yticklabels([lr_names[i] for i in top_lr], fontsize=8)
    axes[0].set_xlabel("fitted pseudotime")
    axes[0].set_ylabel("LR pair")
    axes[0].set_title("LR-specific support over pseudotime")
    fig.colorbar(im, ax=axes[0], label="linearized one-step support (%)")

    bar_values = 100.0 * mean_lr[top_lr]
    colors = np.where(bar_values >= 0.0, "#c73e4d", "#3b6fb6")
    y_pos = np.arange(top_lr.size)
    axes[1].barh(y_pos, bar_values, color=colors)
    axes[1].axvline(0.0, color="black", linewidth=0.8)
    axes[1].set_yticks(y_pos)
    axes[1].set_yticklabels([lr_names[i] for i in top_lr], fontsize=8)
    axes[1].invert_yaxis()
    axes[1].set_xlabel("mean one-step support (%)")
    axes[1].set_title("Red helps; blue opposes")

    axes[2].plot(centers, 100.0 * total_binned, color="#7b3294", linewidth=2.0)
    axes[2].axhline(0.0, color="black", linewidth=0.8)
    axes[2].set_xlabel("fitted pseudotime")
    axes[2].set_ylabel("all-LR parallel change (%)", color="#7b3294")
    axes[2].tick_params(axis="y", labelcolor="#7b3294")
    ax_fraction = axes[2].twinx()
    ax_fraction.plot(
        centers, supportive_binned, color="#008837", linewidth=1.8, linestyle="--"
    )
    ax_fraction.set_ylim(0.0, 1.0)
    ax_fraction.set_ylabel("fraction of supportive cells", color="#008837")
    ax_fraction.tick_params(axis="y", labelcolor="#008837")
    axes[2].set_title("Overall strength and direction")

    delta_t = growth_summary["summary"]["delta_t"]
    fig.suptitle(
        rf"Which LR-pair growth helps $dZ/dt$?  Current-dynamic $J_{{v_Z,X}}dX/dt$, "
        rf"display step $\Delta t={delta_t:g}$",
        y=1.01,
    )
    fig.tight_layout()
    path = os.path.join(
        plt_path, f"{save_prefix}lr_x_growth_supports_dzdt.png"
    ) if save_plots else None
    _save_and_maybe_display(fig, path, show_plots=show_plots)
    return {
        "top_lr_indices": top_lr,
        "top_lr_names": [lr_names[i] for i in top_lr],
        "mean_lr_step_fraction": mean_lr,
        "binned_lr_step_fraction": binned_lr,
        "path": path,
    }


def pd_unique(values):
    try:
        import pandas as pd
        return pd.unique(values)
    except Exception:
        return np.unique(values)

def create_directory(path):
    if not os.path.exists(path):
        os.makedirs(path)
        print(f"Directory created at: {path}")

def plot_gene_expr_with_latenttime(adata_velo, velo_psd_new, results_path):
    plt_path = os.path.join(results_path, "figure")
    create_directory(plt_path)

    gene_obs = adata_velo.layers['Imputate']
    for i in range(gene_obs.shape[1]):
        plt.figure(figsize=(6, 4))
        plt.scatter(velo_psd_new, gene_obs[:, i], color='blue', s=2, label=f'Gene {i + 1} Observation')
        plt.title('Gene Dynamics')
        plt.xlabel('Latent Time')
        plt.ylabel('Gene Expression')
        plt.legend(loc='best', fontsize='small')
        plt.savefig(os.path.join(plt_path, f"gene{i + 1}_dynamics_with_velo_psd.png"), bbox_inches='tight', dpi=200)
        plt.close()
    # print(f"Gene dynamics plots saved at: {plt_path}")




