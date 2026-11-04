import torch  # Initialize PyTorch before NumPy/Pandas on Windows.
import numpy as np

import matplotlib.pyplot as plt
plt.switch_backend('agg')
import scvelo as scv
import matplotlib.cm as cm
import scipy
import os
import anndata as ad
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

    if not hasattr(model, "tflr_score_fn") or model.tflr_score_fn is None:
        tflr = model.TFLR_allscore.detach()
        x_lr = tflr.sum(dim=1)
        dx_dt_lr = torch.zeros_like(x_lr)
        u_lr = torch.zeros_like(x_lr)
    elif hasattr(model.tflr_score_fn, "compute_lr_components"):
        d_lr = model.lr_pair_degradation().detach()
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
    return out


def plot_xode_pseudotime_heatmap(
        adata,
        model=None,
        x_key="state_x",
        top_n_lr=30,
        n_time_bins=80,
        rank_by="dynamic_range",
        normalize_by="final",
        save_plots=False,
        show_plots=True,
        plt_path="",
        save_prefix=""):
    if x_key not in adata.obsm:
        raise KeyError(f"Missing adata.obsm['{x_key}']; run export_xode_visualization_state first.")
    x_lr = np.asarray(adata.obsm[x_key], dtype=float)
    fit_t = _get_fit_t(adata, model)
    lr_names = adata.uns.get("xode_lr_names", _get_lr_names(adata, model, x_lr.shape[1]))

    order_cells = np.argsort(fit_t)
    x_sorted = x_lr[order_cells]
    t_sorted = fit_t[order_cells]
    if rank_by == "variance":
        score = np.nanvar(x_lr, axis=0)
    elif rank_by == "mean":
        score = np.nanmean(np.abs(x_lr), axis=0)
    else:
        score = np.nanpercentile(x_lr, 95, axis=0) - np.nanpercentile(x_lr, 5, axis=0)
    lr_idx = _select_top_indices(score, top_n_lr)
    if len(lr_idx) == 0:
        raise ValueError("No LR states available for heatmap.")

    bins = np.array_split(np.arange(x_sorted.shape[0]), min(n_time_bins, x_sorted.shape[0]))
    mean_x_by_time = np.vstack([np.nanmean(x_sorted[b][:, lr_idx], axis=0) for b in bins]).T
    bin_t = np.asarray([np.nanmean(t_sorted[b]) for b in bins])
    if len(bin_t) > 1:
        mid_t = (bin_t[:-1] + bin_t[1:]) / 2.0
        edge_t = np.concatenate((
            [bin_t[0] - (mid_t[0] - bin_t[0])],
            mid_t,
            [bin_t[-1] + (bin_t[-1] - mid_t[-1])],
        ))
        delta_t = np.diff(edge_t)
        if not np.all(np.isfinite(delta_t)) or np.nanmax(delta_t) <= 0:
            delta_t = np.ones(len(bin_t), dtype=float)
        else:
            delta_t = np.clip(delta_t, 0, None)
    else:
        delta_t = np.ones(len(bin_t), dtype=float)
    cumulative_heat = np.cumsum(np.nan_to_num(mean_x_by_time) * delta_t[None, :], axis=1)
    row_max = np.nanmax(np.abs(cumulative_heat), axis=1, keepdims=True)
    if normalize_by == "final":
        norm_denominator = cumulative_heat[:, [-1]]
        empty_rows = np.abs(norm_denominator) <= 1e-12
        norm_denominator = np.where(empty_rows, row_max, norm_denominator)
        colorbar_label = "final-normalized cumulative x_ode state"
    elif normalize_by == "max_abs":
        norm_denominator = row_max
        colorbar_label = "row max-normalized cumulative x_ode state"
    else:
        raise ValueError("normalize_by must be 'final' or 'max_abs'.")
    heat_scaled = cumulative_heat / (norm_denominator + 1e-12)

    fig_h = max(6, 0.28 * len(lr_idx) + 2)
    fig, ax = plt.subplots(figsize=(11, fig_h))
    im = ax.imshow(heat_scaled, aspect="auto", cmap="viridis", vmin=0, vmax=1)
    fig.colorbar(im, ax=ax, label=colorbar_label)
    ax.set_yticks(np.arange(len(lr_idx)))
    ax.set_yticklabels([lr_names[i] for i in lr_idx], fontsize=7)
    xticks = np.linspace(0, len(bin_t) - 1, min(6, len(bin_t))).astype(int)
    ax.set_xticks(xticks)
    ax.set_xticklabels([f"{bin_t[i]:.2f}" for i in xticks])
    ax.set_xlabel("latent time")
    ax.set_ylabel("LR pair")
    ax.set_title("Cumulative xODE LR states along pseudotime")
    fig.tight_layout()
    path = os.path.join(plt_path, f"{save_prefix}xode_pseudotime_heatmap.png") if save_plots else None
    _save_and_maybe_display(fig, path, show_plots=show_plots)
    return {
        "heatmap": cumulative_heat,
        "heatmap_scaled": heat_scaled,
        "mean_x_by_time": mean_x_by_time,
        "delta_t": delta_t,
        "normalization_denominator": norm_denominator,
        "normalize_by": normalize_by,
        "lr_indices": lr_idx,
        "time_bins": bin_t,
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
    latent_time = _to_numpy(model.assign_latenttime()[0])
    gene_obs = adata.layers['Imputate']
    gene_pre = model.net_z()[0]
    gene_pre = _to_numpy(torch.where(gene_pre > 0, gene_pre, torch.full_like(gene_pre, 0)))  # 2000*2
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
        return
    print("[velocity plot] metric scatter panels:", present_keys)
    scv.pl.scatter(
        adata,
        basis=basis,
        color=present_keys,
        cmap='viridis',
        save=plt_path + basis + '_xyz_velocity_metrics_' + save_prefix if save_plots else None,
    )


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
        save_prefix=''):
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

    return {
        "jacobian": jacobian,
        "mean_abs_jacobian": mean_abs,
        "lr_scores": lr_scores,
        "tg_scores": tg_scores,
        "lr_names": lr_names,
        "tg_names": tg_names,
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
        save_plots=False,
        show_plots=True,
        plt_path="",
        save_prefix=""):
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
        save_plots=False,
        show_plots=True,
        plt_path="",
        save_prefix="E2_"):
    """Plot direct sender->receiver xODE interactions among top cells in each pseudotime window."""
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




