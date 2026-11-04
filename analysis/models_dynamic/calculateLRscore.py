import torch  # Initialize PyTorch before NumPy/Pandas on Windows.
import os
import re
import numpy as np
import pandas as pd
import pickle
from collections import defaultdict
from scipy.spatial.distance import pdist, squareform
from .utils import create_directory 
import scipy.sparse as sp
from scipy.spatial import Delaunay
from anndata import AnnData
import torch.nn.functional as F


def prepare_simulation_demo_lr_inputs(adata, output_dir, tftg_link_file):
    """Build the input artifacts required by the unmodified dynamic Demo scorer.

    The simulation pipeline stores all ten candidate LR pairs in the columns of
    ``TFLR_signaling_score``, whereas ``LR_links.csv`` contains only the five
    true LR links.  dynamic's ``TrainableLambdaDiffTFLRScore`` requires the complete
    candidate list and a multilayer-network object.  This function reconstructs
    those *input artifacts only*; the dynamic score itself is calculated by the
    original Demo class below, including sender/receiver integration and
    trainable ``lambda_diff``.

    All simulation LR scores were generated with the distance-weighted branch
    of ``calculate_LRTF_score_sc`` rather than a contact-neighbor branch, so all
    candidate LR pairs are registered as diffusion type.
    """
    score = np.asarray(adata.obsm["TFLR_signaling_score"], dtype=np.float32)
    if score.ndim != 3 or not np.isfinite(score).all():
        raise ValueError(
            "simulation TFLR score must be a finite [cell, TF, LR] tensor"
        )

    lr_names = [str(name) for name in adata.uns.get("LR_pair_names", [])]
    if len(lr_names) != score.shape[2]:
        raise ValueError(
            f"simulation LR names={len(lr_names)} do not match score LR dimension={score.shape[2]}"
        )
    lr_parts = [name.split("_", 1) for name in lr_names]
    if any(len(parts) != 2 for parts in lr_parts):
        raise ValueError("simulation LR names must use ligand_receptor format")

    tf_names = list(adata.var_names[adata.var["TFs"].astype(bool)])
    if len(tf_names) != score.shape[1]:
        raise ValueError(
            f"simulation TF names={len(tf_names)} do not match score TF dimension={score.shape[1]}"
        )
    tf_lr_mask = score.max(axis=0) > 0

    os.makedirs(output_dir, exist_ok=True)
    candidate_lr = pd.DataFrame(
        {
            "ligand": [parts[0] for parts in lr_parts],
            "receptor": [parts[1] for parts in lr_parts],
        }
    )
    candidate_lr_file = os.path.join(output_dir, "simulation_candidate_LR_links.csv")
    diff_db_file = os.path.join(output_dir, "simulation_diff_LigRecDB.csv")
    cont_db_file = os.path.join(output_dir, "simulation_cont_LigRecDB.csv")
    candidate_lr.to_csv(candidate_lr_file, index=False)
    candidate_lr.rename(columns={"ligand": "source", "receptor": "target"}).to_csv(
        diff_db_file, index=False
    )
    pd.DataFrame(columns=["source", "target"]).to_csv(cont_db_file, index=False)

    tftg = pd.read_csv(tftg_link_file)
    if not {"TF", "TG"}.issubset(tftg.columns):
        raise ValueError("simulation TFTG link file must contain TF and TG columns")
    tftar = tftg.rename(columns={"TF": "source", "TG": "target"})[
        ["source", "target"]
    ]

    # One network entry per candidate LR preserves pair-specific LR->TF masks.
    # A single receptor-level RecTF table would incorrectly make every ligand
    # sharing that receptor regulate the same TFs.
    mulnet_list = {}
    for lr_index, ((ligand, receptor), lr_name) in enumerate(zip(lr_parts, lr_names)):
        active_tfs = [
            tf_names[tf_index]
            for tf_index in range(len(tf_names))
            if tf_lr_mask[tf_index, lr_index]
        ]
        mulnet_list[f"simulation_{lr_index}_{lr_name}"] = {
            "LigRec": pd.DataFrame({"source": [ligand], "target": [receptor]}),
            "RecTF": pd.DataFrame(
                {"source": [receptor] * len(active_tfs), "target": active_tfs}
            ),
            "TFTar": tftar[tftar["source"].astype(str).isin(active_tfs)].copy(),
        }

    return {
        "mulNetList": mulnet_list,
        "LR_link_file": candidate_lr_file,
        "diff_LigRecDB_path": diff_db_file,
        "cont_LigRecDB_path": cont_db_file,
        "expected_tfs": tf_names,
        "expected_lrs": lr_names,
        "expected_tf_lr_mask": tf_lr_mask,
    }

def build_DT_neighbors(adata, r_eps_real = 200, scale_factor = 0.73):
    """
    Construct an adjacency graph based on Delaunay Triangulation and store it in adata.obsp["dt_connectivities"]

    Parameters:
    - adata (AnnData): AnnData object, 
    - r_eps_real：                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                 
    - scale_factor: 1 spatial coord unit equals to how many µm

    Input:
       AnnData: adata
    """
    assert "spatial" in adata.obsm, "adata.obsm['spatial'] is required."

    coords = adata.obsm["spatial"]
    tri = Delaunay(coords)
    edges = tri.simplices  # shape (n_tri, 3)

    edge_list = set()
    for tri in edges:
        i, j, k = tri
        edge_list.update({(i, j), (j, i), (i, k), (k, i), (j, k), (k, j)})

    edge_array = np.array(list(edge_list))  # shape (n_edge, 2)

    node1 = coords[edge_array[:, 0]]
    node2 = coords[edge_array[:, 1]]
    dist = np.linalg.norm(node1 - node2, axis=1)

    max_r = r_eps_real / scale_factor
    valid = dist <= max_r
    valid_edges = edge_array[valid]
    
    sorted_edges = np.sort(valid_edges, axis=1)
    unique_edges = np.unique(sorted_edges, axis=0)

    n_cells = coords.shape[0]
    row = np.concatenate([unique_edges[:, 0], unique_edges[:, 1]])
    col = np.concatenate([unique_edges[:, 1], unique_edges[:, 0]])
    data = np.ones_like(row, dtype=float)
    W = sp.coo_matrix((data, (row, col)), shape=(n_cells, n_cells)).tocsr()

    deg = np.array(W.sum(axis=1)).flatten()
    has_neighbor = deg > 0
    # print('the has_neighbor is:\n',has_neighbor)
    W[has_neighbor, has_neighbor] = 1.0

    adata.obsp["DT_connectivities"] = W
    # print(f"Stored Delaunay neighbor graph with threshold {max_r} in adata.obsp['DT_connectivities']")

def loop_calculate_LRTF_allscore(adata, ex_mulnetlist, receiver_celltype, diff_LigRecDB_path, cont_LigRecDB_path, OutputDir):

    diff_LigRecDB = pd.read_csv(diff_LigRecDB_path)
    cont_LigRecDB = pd.read_csv(cont_LigRecDB_path)

    wd_model = os.path.join(OutputDir, 'runModel')
    os.makedirs(wd_model, exist_ok=True)
    print(f"Saving model intermediate results to {wd_model}")

    for receiver in receiver_celltype:
        Receiver = receiver
        Sender = None  

        LRTF_allscore = calculate_LRTF_allscore(
            adata=adata,
            mulNetList=ex_mulnetlist,
            diff_LigRecDB=diff_LigRecDB, 
            cont_LigRecDB=cont_LigRecDB,
            Receiver=Receiver,
            Sender=Sender,
        )

        if len(LRTF_allscore['LRs_score']) != 0:
            filename = os.path.join(wd_model, f"LRTF_allscore_TME-{Receiver}.pkl")
            with open(filename, 'wb') as f:
                pickle.dump(LRTF_allscore, f)

    return "Done"

# Define calculate_LRTF_allscore
def calculate_LRTF_allscore(adata, mulNetList, diff_LigRecDB, cont_LigRecDB, Receiver, Sender=None,
                            group=None, far_ct=0.75, close_ct=0.25, downsample=False, pseudo_time=None):
    
    # prepare data
    exprMat = pd.DataFrame(
        adata.layers['Imputate'].T,
        index=adata.var_names,
        columns=adata.obs_names
    )
    annoMat = pd.DataFrame({
        "Barcode": adata.obs_names,
        "Cluster": adata.obs["Cluster"].values
    })
    coords = adata.obsm['spatial']
    distMat = pd.DataFrame(
        squareform(pdist(coords, metric="euclidean")),
        index=adata.obs_names,
        columns=adata.obs_names
    )
    np.fill_diagonal(distMat.values, 1)

    # build_DT_neighbors(adata, mode="weight_sum_2")
    build_DT_neighbors(adata)

    DT_neighbor = adata.obsp["DT_connectivities"]
    
    if Sender is None:
        filtered_nets = {k: v for k, v in mulNetList.items() if k.endswith(f"_{Receiver}")}
        
        mulNet_tab = []
        for mlnet in filtered_nets.values():
            ligrec = pd.DataFrame({'Ligand': mlnet['LigRec']['source'], 'Receptor': mlnet['LigRec']['target']})
            rectf = pd.DataFrame({'Receptor': mlnet['RecTF']['source'], 'TF': mlnet['RecTF']['target']})
            tftg = pd.DataFrame({'TF': mlnet['TFTar']['source'], 'Target': mlnet['TFTar']['target']})
            merged = ligrec.merge(rectf, on='Receptor').merge(tftg, on='TF')[['Ligand', 'Receptor', 'TF', 'Target']]
            mulNet_tab.append(merged.sort_values(by=['Ligand', 'Receptor']).reset_index(drop=True))
        
        mulNet_tab = pd.concat(mulNet_tab, ignore_index=True)
        
        diff_mulNet_tab = mulNet_tab[
                          mulNet_tab['Ligand'].isin(diff_LigRecDB['source']) & mulNet_tab['Receptor'].isin(diff_LigRecDB['target'])
                          ].copy()
        diff_LRTF_allscore = calculate_diff_LRTF_score(exprMat, distMat, annoMat, Receiver,Sender=Sender,mulNet_tab=diff_mulNet_tab,
                                             group=group,far_ct=far_ct,close_ct=close_ct, downsample=downsample, pseudo_time=pseudo_time)

        cont_mulNet_tab = mulNet_tab[
                          mulNet_tab['Ligand'].isin(cont_LigRecDB['source']) & mulNet_tab['Receptor'].isin(cont_LigRecDB['target'])
                          ].copy()
        cont_LRTF_allscore = calculate_cont_LRTF_score(exprMat,DT_neighbor,annoMat,Receiver,mulNet_tab=cont_mulNet_tab,
                                                       group=group,far_ct=far_ct,close_ct=close_ct, downsample=downsample, pseudo_time=pseudo_time)
                
    else:
        cellpair = f"{Sender}-{Receiver}"
        if cellpair not in mulNetList:
            return None
        mulNet_tab = mulNetList[cellpair]
        diff_mulNet_tab = mulNet_tab[
                          mulNet_tab['Ligand'].isin(diff_LigRecDB['source']) & mulNet_tab['Receptor'].isin(diff_LigRecDB['target'])
                          ].copy()
        diff_LRTF_allscore = calculate_diff_LRTF_score(exprMat, distMat, annoMat, Receiver,Sender=Sender,mulNet_tab=diff_mulNet_tab,
                                             group=group,far_ct=far_ct,close_ct=close_ct, downsample=downsample, pseudo_time=pseudo_time)

        cont_mulNet_tab = mulNet_tab[
                          mulNet_tab['Ligand'].isin(cont_LigRecDB['source']) & mulNet_tab['Receptor'].isin(cont_LigRecDB['target'])
                          ].copy()
        cont_LRTF_allscore = calculate_cont_LRTF_score(exprMat,DT_neighbor,annoMat,Receiver,mulNet_tab=cont_mulNet_tab,
                                                       group=group,far_ct=far_ct,close_ct=close_ct, downsample=downsample, pseudo_time=pseudo_time)

    LRs_score_combined = {}

    for tf, df in diff_LRTF_allscore['LRs_score'].items():
        LRs_score_combined[f'diff_{tf}'] = df

    for tf, df in cont_LRTF_allscore['LRs_score'].items():
        LRs_score_combined[f'cont_{tf}'] = df

    TFs_expr_diff = diff_LRTF_allscore['TFs_expr'].add_prefix('diff_')
    TFs_expr_cont = cont_LRTF_allscore['TFs_expr'].add_prefix('cont_')

    TFs_expr_combined = pd.concat([TFs_expr_diff, TFs_expr_cont], axis=1)

    combined_allscore = {
    'LRs_score': LRs_score_combined,
    'TFs_expr': TFs_expr_combined
    }

    return combined_allscore

# Python version of the R function 'calculate_LRTF_score'
def calculate_diff_LRTF_score(exprMat, distMat, annoMat, Receiver,mulNet_tab,Sender=None, 
                              group=None,far_ct=0.75,close_ct=0.25, downsample=False, pseudo_time=None,
                              scale_factor=0.73, cell_diameter_um=10.0, lambda_diff=1.0):
    
    mulNet_tab['LR'] = mulNet_tab['Ligand'] + '_' + mulNet_tab['Receptor']
    LRpairs = mulNet_tab.groupby('TF')['LR'].apply(lambda x: list(set(x))).to_dict()
    TFs = list(LRpairs.keys())
    # for tf in TFs:
    #     print(f"TF: {tf}, #diffusion LR pairs: {len(LRpairs[tf])}")

    Receptors = {tf: [lr.split("_")[1] for lr in LRpairs[tf]] for tf in TFs}
    Ligands = {tf: [lr.split("_")[0] for lr in LRpairs[tf]] for tf in TFs}

    receBars = annoMat[annoMat['Cluster'] == Receiver]['Barcode'].tolist()
    sendBars = exprMat.columns.tolist()

    LigMats = {}
    for tf in TFs:
        ligs = Ligands[tf]
        lig_count = exprMat.loc[ligs,sendBars].values
        LigMats[tf] = pd.DataFrame(lig_count, index=LRpairs[tf], columns= sendBars)

    RecMats = {}
    for tf in TFs:
        recs = Receptors[tf]
        rec_count = exprMat.loc[recs,receBars].values
        RecMats[tf] = pd.DataFrame(rec_count, index=LRpairs[tf], columns=receBars)

    distMat = distMat.loc[sendBars, receBars]

    # --- new diffusion formulation (from new.txt / new.md) ---
    # We treat the observed spatial coordinates as center-to-center distances (in "spatial unit"),
    # then convert to µm using scale_factor, and compute a normalized radius r_hat starting from
    # the cell surface (r_hat >= 1). The diffusion weight is:
    #   w(r_hat) = (1 / r_hat) * exp(-lambda_diff * (r_hat - 1))
    #
    # Note: lambda_diff is currently a scalar hyper-parameter here (phase-1).
    # In a later phase, lambda_diff should be shared by ligand species (same ligand -> same lambda),
    # which requires per-LR (per ligand) weighting instead of a single shared distance matrix.
    r0_um = float(cell_diameter_um) / 2.0
    d_center_um = distMat.values.astype(float) * float(scale_factor)
    r_hat = np.maximum(d_center_um / r0_um - 1.0, 1.0)
    w_diff = (1.0 / r_hat) * np.exp(-float(lambda_diff) * (r_hat - 1.0))
    w_diff = pd.DataFrame(w_diff, index=distMat.index, columns=distMat.columns)
    common = w_diff.index.intersection(w_diff.columns)
    if len(common) > 0:
        w_diff.loc[common, common] = 0.0
    distMat = w_diff

    if pseudo_time is not None:
        if not isinstance(pseudo_time, pd.Series):
            pseudo_time = pd.Series(pseudo_time, index=exprMat.columns)
        send_t = pseudo_time.loc[sendBars].to_numpy()
        rece_t = pseudo_time.loc[receBars].to_numpy()
        time_mask = (send_t[:, None] <= rece_t[None, :]).astype(float)
        
        # 打印伪时间筛选信息
        print(f"   发送细胞数量: {len(sendBars)}, 接收细胞数量: {len(receBars)}")
        print(f"   发送细胞伪时间范围: [{send_t.min():.4f}, {send_t.max():.4f}]")
        print(f"   接收细胞伪时间范围: [{rece_t.min():.4f}, {rece_t.max():.4f}]")
        print(f"   有效连接比例: {time_mask.sum() / time_mask.size:.2%}")
        
        # 生成有数据的细胞的影响关系矩阵（最多显示前20个有数据的细胞）
        print(f"\n    === 有数据的细胞影响关系矩阵（最多显示前10个） ===")
        print("    目标细胞ID\t源细胞数量\t源细胞信息")
        
        displayed_count = 0
        max_display = 10
        
        for j in range(len(receBars)):
            target_cell = receBars[j]
            target_time = rece_t[j]
            
            # 获取影响当前目标细胞的所有源细胞
            valid_senders = []
            for i in range(len(sendBars)):
                if time_mask[i, j] > 0:  # 有效连接
                    sender_cell = sendBars[i]
                    sender_time = send_t[i]
                    valid_senders.append((sender_cell, sender_time))
            
            # 只显示有数据的细胞
            if len(valid_senders) > 0 and displayed_count < max_display:
                print(f"    {target_cell}\t{len(valid_senders)}")
                
                # 输出每个源细胞的详细信息
                for k, (sender_cell, sender_time) in enumerate(valid_senders[:10]):  # 最多显示前10个
                    time_relation = "✓" if sender_time <= target_time else "✗"
                    print(f"      [{k+1}] {sender_cell}: {sender_time:.6f} {time_relation} {target_time:.6f}")
                
                if len(valid_senders) > 10:
                    print(f"      ... 还有{len(valid_senders)-10}个源细胞")
                
                displayed_count += 1
        
        # 统计信息
        total_valid_cells = sum(1 for j in range(len(receBars)) if time_mask[:, j].sum() > 0)
        print(f"\n    统计信息:")
        print(f"    总目标细胞数量: {len(receBars)}")
        print(f"    有数据的细胞数量: {total_valid_cells}")
        print(f"    无数据的细胞数量: {len(receBars) - total_valid_cells}")
        print(f"    数据覆盖率: {total_valid_cells/len(receBars):.2%}")
        
        distMat = distMat * time_mask

    cpMat = None
    if group is not None:
        cpMat = get_cell_pairs(group, distMat, far_ct, close_ct)
    
    LRs_score = {}
    for tf in TFs:
        LigMat = LigMats[tf]
        RecMat = RecMats[tf]
        lr = LRpairs[tf]

        if cpMat is None:
            LR_score = RecMat.values * (LigMat.values @ distMat.values)
            LR_score_df = pd.DataFrame(LR_score.T, columns=lr, index=receBars)
        else:
            rec_cells = cpMat['Receiver'].unique()
            rows = []
            for j in rec_cells:
                senders = cpMat[cpMat['Receiver'] == j]['Sender'].unique()
                if pseudo_time is not None:
                    senders = [s for s in senders if pseudo_time.loc[s] <= pseudo_time.loc[j]]
                if len(senders) == 1:
                    val = RecMat.loc[:, j].values * (LigMat.loc[:, senders].values * distMat.loc[senders, j].values)
                else:
                    val = RecMat.loc[:, j].values * (LigMat.loc[:, senders].values @ distMat.loc[senders, j].values)
                rows.append(val)
            LR_score_df = pd.DataFrame(rows, index=rec_cells, columns=lr)
        LRs_score[tf] = LR_score_df

    if cpMat is None:
        TFs_expr = {tf: exprMat.loc[tf, receBars].values for tf in TFs}
    else:
        TFs_expr = {tf: exprMat.loc[tf, cpMat['Receiver'].unique()].values for tf in TFs}

    if len(receBars) > 500 and downsample:
        np.random.seed(10)  # TODO: 需要自行替换随机种子。
        if cpMat is None:
            keep_cell = np.random.choice(receBars, size=500, replace=False)
        else:
            keep_cell = np.random.choice(cpMat['Receiver'].unique(), size=500, replace=False)

        LRs_score = {tf: df.loc[keep_cell] for tf, df in LRs_score.items()}
        TFs_expr = {tf: expr[keep_cell] for tf, expr in TFs_expr.items()}
        
    # 转换格式
    TFs_expr = pd.DataFrame({tf: exprMat.loc[tf, receBars].values for tf in TFs}, index=receBars)
    return {"LRs_score": LRs_score, "TFs_expr": TFs_expr}

def calculate_cont_LRTF_score(exprMat, DT_neighbor, annoMat, Receiver,mulNet_tab,Sender=None, 
                              group=None,far_ct=0.75,close_ct=0.25, downsample=False, pseudo_time=None):
    
    mulNet_tab['LR'] = mulNet_tab['Ligand'] + '_' + mulNet_tab['Receptor']
    LRpairs = mulNet_tab.groupby('TF')['LR'].apply(lambda x: list(set(x))).to_dict()
    TFs = list(LRpairs.keys())
    # for tf in TFs:
    #     print(f"TF: {tf}, #contact LR pairs: {len(LRpairs[tf])}")
    
    Receptors = {tf: [lr.split("_")[1] for lr in LRpairs[tf]] for tf in TFs}
    Ligands = {tf: [lr.split("_")[0] for lr in LRpairs[tf]] for tf in TFs}
    
    receBars = annoMat[annoMat['Cluster'] == Receiver]['Barcode'].tolist()
    rece_indices = annoMat.index[annoMat['Cluster'] == Receiver]

    LRs_score = {}
    for tf in TFs:
        ligs = Ligands[tf]
        recs = Receptors[tf]
        lr = LRpairs[tf]
        
        rows = []
        for idx_pos, j in enumerate(rece_indices):
            sender_neighbors = DT_neighbor[j].nonzero()[1]
            sendBar = exprMat.columns.values[sender_neighbors]
            receBar = receBars[idx_pos]
            if pseudo_time is not None:
                if not isinstance(pseudo_time, pd.Series):
                    pseudo_time = pd.Series(pseudo_time, index=exprMat.columns)
                sendBar = [s for s in sendBar if pseudo_time.loc[s] < pseudo_time.loc[receBar]]

            # print('the receBars is:',receBars)
            lig_count = exprMat.loc[ligs,sendBar].values
            rec_count = exprMat.loc[recs,receBar].values
            # print('the shape of lig_count is:',lig_count.shape)
            # print('the shape of rec_count is:',rec_count.shape)

            lig_sum = lig_count.sum(axis=1)
            val = rec_count * lig_sum
            rows.append(val)
        LR_score_df = pd.DataFrame(rows, index=receBars, columns=lr)

    LRs_score[tf] = LR_score_df
    TFs_expr = {tf: exprMat.loc[tf, receBars].values for tf in TFs}
    # 转换格式
    TFs_expr = pd.DataFrame({tf: exprMat.loc[tf, receBars].values for tf in TFs}, index=receBars)

    return {"LRs_score": LRs_score, "TFs_expr": TFs_expr}

def build_mulnet_tab_for_receiver(mulNetList, receiver):
    """
    Build a merged multilayer table for a given receiver cluster.

    Returns a DataFrame with columns: Ligand, Receptor, TF, Target.
    """
    filtered_nets = {k: v for k, v in mulNetList.items() if k.endswith(f"_{receiver}")}
    mulNet_tab = []
    for mlnet in filtered_nets.values():
        ligrec = pd.DataFrame({'Ligand': mlnet['LigRec']['source'], 'Receptor': mlnet['LigRec']['target']})
        rectf = pd.DataFrame({'Receptor': mlnet['RecTF']['source'], 'TF': mlnet['RecTF']['target']})
        tftg = pd.DataFrame({'TF': mlnet['TFTar']['source'], 'Target': mlnet['TFTar']['target']})
        merged = ligrec.merge(rectf, on='Receptor').merge(tftg, on='TF')[['Ligand', 'Receptor', 'TF', 'Target']]
        mulNet_tab.append(merged.sort_values(by=['Ligand', 'Receptor']).reset_index(drop=True))
    if not mulNet_tab:
        return pd.DataFrame(columns=['Ligand', 'Receptor', 'TF', 'Target'])
    return pd.concat(mulNet_tab, ignore_index=True)

def build_tflr_score_fn(
    adata,
    mulNetList,
    diff_LigRecDB_path,
    cont_LigRecDB_path,
    receiver_celltypes=None,
    expected_tfs=None,
    expected_lrs=None,
    group=None,
    far_ct=0.75,
    close_ct=0.25,
    downsample=False,
):
    diff_LigRecDB = pd.read_csv(diff_LigRecDB_path)
    cont_LigRecDB = pd.read_csv(cont_LigRecDB_path)

    if receiver_celltypes is None:
        receiver_celltypes = list(pd.Series(adata.obs["Cluster"].unique()).astype(str))

    if expected_tfs is None:
        expected_tfs = list(adata.var_names[adata.var["TFs"].astype(bool)])
    expected_tfs = list(expected_tfs)

    if expected_lrs is None:
        lr_set = set()
        for mlnet in mulNetList.values():
            ligs = mlnet["LigRec"]["source"]
            recs = mlnet["LigRec"]["target"]
            lr_set.update([f"{l}_{r}" for l, r in zip(ligs, recs)])
        expected_lrs = sorted(lr_set)
    expected_lrs = list(expected_lrs)

    tf_index = {tf: i for i, tf in enumerate(expected_tfs)}
    lr_index = {lr: i for i, lr in enumerate(expected_lrs)}
    cell_index = {cell: i for i, cell in enumerate(adata.obs_names)}

    def _tflr_score_fn(fit_t):
        if hasattr(fit_t, "detach"):
            fit_t_np = fit_t.detach().cpu().numpy()
        else:
            fit_t_np = np.asarray(fit_t)
        pseudo_time = pd.Series(fit_t_np, index=adata.obs_names)

        tflr_tensor = np.zeros((adata.n_obs, len(expected_tfs), len(expected_lrs)), dtype=float)

        print(f"=== 动态LR分数计算 ===")
        print(f"接收者细胞类型数量: {len(receiver_celltypes)}")
        print(f"接收者细胞类型: {receiver_celltypes}")
        print(f"当前伪时间范围: [{pseudo_time.min():.6f}, {pseudo_time.max():.6f}]")
        
        for receiver in receiver_celltypes:
            print(f"\n{'='*80}")
            print(f"处理接收者细胞类型: {receiver}")
            print(f"{'='*80}")
            
            mulNet_tab = build_mulnet_tab_for_receiver(mulNetList, receiver)
            if mulNet_tab.empty:
                print(f"  {receiver}: 多层网络为空，跳过")
                continue

            print(f"  {receiver}: 开始计算LR分数...")
            print(f"  多层网络包含 {len(mulNet_tab)} 条记录")
            print(f"  涉及的TF数量: {mulNet_tab['TF'].nunique()}")
            print(f"  涉及的LR对数量: {mulNet_tab['Ligand'].nunique()} x {mulNet_tab['Receptor'].nunique()}")
            
            combined_allscore = calculate_LRTF_allscore(
                adata=adata,
                mulNetList=mulNetList,
                diff_LigRecDB=diff_LigRecDB,
                cont_LigRecDB=cont_LigRecDB,
                Receiver=receiver,
                Sender=None,
                group=group,
                far_ct=far_ct,
                close_ct=close_ct,
                downsample=downsample,
                pseudo_time=pseudo_time,
            )
            if combined_allscore is None:
                continue
            if not combined_allscore.get("LRs_score", {}):
                continue

            tflr_by_cell = get_TFLR_activity(mulNet_tab, combined_allscore)
            for cell_id, df in tflr_by_cell.items():
                if cell_id not in cell_index:
                    continue
                ci = cell_index[cell_id]

                if isinstance(df.index, pd.Index):
                    df = df.copy()
                    df.index = df.index.str.replace("^diff_", "", regex=True)
                    df.index = df.index.str.replace("^cont_", "", regex=True)
                    df = df.groupby(level=0).sum()

                for tf_name in df.index:
                    if tf_name not in tf_index:
                        continue
                    ti = tf_index[tf_name]
                    for lr_name in df.columns:
                        if lr_name not in lr_index:
                            continue
                        li = lr_index[lr_name]
                        tflr_tensor[ci, ti, li] = df.loc[tf_name, lr_name]

        return tflr_tensor

    return _tflr_score_fn



def get_cell_pairs(distMat, group=None, far_ct=0.75, close_ct=0.25):
 
    distMat_long = distMat.reset_index().melt(id_vars='index', var_name='Receiver', value_name='Distance')

    distMat_long['Sender'] = distMat_long['Sender'].astype(str)
    distMat_long['Receiver'] = distMat_long['Receiver'].astype(str)

    if group is None or group == 'all':
        respon_cellpair = distMat_long[['Sender', 'Receiver']]
    elif group == 'close':
        threshold = distMat_long['Distance'].quantile(close_ct)
        respon_cellpair = distMat_long[distMat_long['Distance'] <= threshold][['Sender', 'Receiver']]
    elif group == 'far':
        threshold = distMat_long['Distance'].quantile(far_ct)
        respon_cellpair = distMat_long[distMat_long['Distance'] >= threshold][['Sender', 'Receiver']]
    else:
        raise ValueError("Invalid group. Must be None, 'close', or 'far'.")

    return respon_cellpair

def get_TFLR_activity(mulNet_tab, LRTF_allscore):
    mulNet_tab['LRpair'] = mulNet_tab['Ligand'] + "_" + mulNet_tab['Receptor']
    LRpairs = mulNet_tab['LRpair'].unique()
    TFs = list(LRTF_allscore['LRs_score'].keys())
    cell_ids = LRTF_allscore['LRs_score'][TFs[0]].index

    TFLR_score = {}
    for i in cell_ids:
        tflr_score = pd.DataFrame(0, index=TFs, columns=LRpairs)
        for tf in TFs:
            LR_score = LRTF_allscore['LRs_score'][tf]
            cell_score = LR_score.loc[i]
            intersecting_cols = tflr_score.columns.intersection(LR_score.columns)
            tflr_score.loc[tf, intersecting_cols] = cell_score[intersecting_cols].values
        TFLR_score[i] = tflr_score

    return TFLR_score

def get_TFLR_allactivity(mulNetList, OutputDir):

    TFLR_allscore = {}
    wd_model = os.path.join(OutputDir, 'runModel')
    LRTF_score_files = [f for f in os.listdir(wd_model) if "LRTF" in f]

    for f in LRTF_score_files:
        print('Loading ',f)

        cellpair = re.sub(r"LRTF_allscore_|\.pkl", "", f)
        Receiver = cellpair.split("-")[-1]
        Sender = cellpair.split("-")[0]

        LRTF_allscore = pd.read_pickle(os.path.join(wd_model, f))

        if Sender == "TME":
            mulNet = {k: v for k, v in mulNetList.items() if f"_{Receiver}" in k}
            mulNet_tab = []
            for mlnet in mulNet.values():
                ligrec = pd.DataFrame({'Ligand': mlnet['LigRec']['source'], 'Receptor': mlnet['LigRec']['target']})
                rectf = pd.DataFrame({'Receptor': mlnet['RecTF']['source'], 'TF': mlnet['RecTF']['target']})
                tftg = pd.DataFrame({'TF': mlnet['TFTar']['source'], 'Target': mlnet['TFTar']['target']})
                res = ligrec.merge(rectf, on='Receptor').merge(tftg, on='TF')[['Ligand', 'Receptor', 'TF', 'Target']]
                mulNet_tab.append(res.sort_values(by=['Ligand', 'Receptor']))
            mulNet_tab = pd.concat(mulNet_tab)
            TFLR_score = get_TFLR_activity(mulNet_tab, LRTF_allscore)
        else:
            mulNet = mulNetList[cellpair]
            ligrec = pd.DataFrame({'Ligand': mulNet['LigRec']['source'], 'Receptor': mulNet['LigRec']['target']})
            rectf = pd.DataFrame({'Receptor': mulNet['RecTF']['source'], 'TF': mulNet['RecTF']['target']})
            tftg = pd.DataFrame({'TF': mulNet['TFTar']['source'], 'Target': mulNet['TFTar']['target']})
            mulNet_tab = ligrec.merge(rectf, on='Receptor').merge(tftg, on='TF')[['Ligand', 'Receptor', 'TF', 'Target']]
            mulNet_tab = mulNet_tab.sort_values(by=['Ligand', 'Receptor'])
            TFLR_score = get_TFLR_activity(mulNet_tab, LRTF_allscore)

        if len(LRTF_allscore.get('LRs_score', {})) != 0:
            with open(os.path.join(wd_model, f"TFLR_allscore_{Sender}_{Receiver}.pkl"), "wb") as f_out:
                pd.to_pickle(TFLR_score, f_out)

        TFLR_allscore.update(TFLR_score)

    mulNet_alltab = []
    for mlnet in mulNetList.values():
        ligrec = pd.DataFrame({'Ligand': mlnet['LigRec']['source'], 'Receptor': mlnet['LigRec']['target']})
        rectf = pd.DataFrame({'Receptor': mlnet['RecTF']['source'], 'TF': mlnet['RecTF']['target']})
        tftg = pd.DataFrame({'TF': mlnet['TFTar']['source'], 'Target': mlnet['TFTar']['target']})
        res = ligrec.merge(rectf, on='Receptor').merge(tftg, on='TF')[['Ligand', 'Receptor', 'TF', 'Target']]
        mulNet_alltab.append(res.sort_values(by=['Ligand', 'Receptor']))
    mulNet_alltab = pd.concat(mulNet_alltab)

    TFs = mulNet_alltab['TF'].unique()
    TGs = mulNet_alltab['Target'].unique()
    LRpairs = (mulNet_alltab['Ligand'] + "_" + mulNet_alltab['Receptor']).unique()
    cell_ids = list(TFLR_allscore.keys())

    TFLR_allscore_new = {}
    for i in cell_ids:
        tflr_score = pd.DataFrame(0, index=TFs, columns=LRpairs)
        LR_score = TFLR_allscore[i]
        # 去除前缀定位
        if isinstance(LR_score.index, pd.Index):
            LR_score.index = LR_score.index.str.replace('^diff_', '', regex=True)
            LR_score.index = LR_score.index.str.replace('^cont_', '', regex=True)

        tflr_score.loc[LR_score.index, LR_score.columns] = LR_score
        TFLR_allscore_new[i] = tflr_score

    TFTG_link = mulNet_tab[['TF', 'Target']]
    TFLR_all = {
        'TFLR_allscore': TFLR_allscore_new,
        'LR_links': LRpairs,
        'TFTG_link': TFTG_link
    }

    return TFLR_all

def save_LRscore_and_MLnet(adata, mulNetList, TFLR_all_score, save_path):

    adata.write_h5ad(os.path.join(save_path, 'adata_raw.h5ad'))
    mulNet_tab = []
    for mlnet in mulNetList.values():
        ligrec = pd.DataFrame({'Ligand': mlnet['LigRec']['source'], 'Receptor': mlnet['LigRec']['target']})
        rectf = pd.DataFrame({'Receptor': mlnet['RecTF']['source'], 'TF': mlnet['RecTF']['target']})
        tftg = pd.DataFrame({'TF': mlnet['TFTar']['source'], 'Target': mlnet['TFTar']['target']})

        merged = ligrec.merge(rectf, on='Receptor').merge(tftg, on='TF')
        merged = merged[['Ligand', 'Receptor', 'TF', 'Target']].sort_values(by=['Ligand', 'Receptor'])
        mulNet_tab.append(merged)

    mulNet_tab = pd.concat(mulNet_tab, ignore_index=True)

    LR_link = mulNet_tab[['Ligand', 'Receptor']].rename(columns={'Ligand': 'ligand', 'Receptor': 'receptor'})
    TFTG_link = mulNet_tab[['TF', 'Target']].rename(columns={'Target': 'TG'})

    wd_score = os.path.join(save_path, "TFLR_score")
    os.makedirs(wd_score, exist_ok=True)

    TFLR_allscore = TFLR_all_score['TFLR_allscore']
    cell_ids = list(TFLR_allscore.keys())

    for cell_id in cell_ids:
        score_df = TFLR_allscore[cell_id]
        score_df.to_csv(os.path.join(wd_score, f"{cell_id}_TFLR_score.csv"), index=False)

    LR_link.to_csv(os.path.join(save_path, 'LR_links.csv'), index=False)
    TFTG_link.to_csv(os.path.join(save_path, 'TFTG_links.csv'), index=False)


def _build_delaunay_neighbor_list(coords: np.ndarray, max_r: float):
    # This helper builds the neighbor list used by the contact score.
    # It follows the intended Delaunay + distance-threshold logic, without turning the adjacency into a dense matrix.
    tri = Delaunay(coords)
    simplices = tri.simplices
    edge_set = set()
    for s in simplices:
        i, j, k = s
        edge_set.update({(i, j), (j, i), (i, k), (k, i), (j, k), (k, j)})

    edge_array = np.array(list(edge_set), dtype=int)
    node1 = coords[edge_array[:, 0]]
    node2 = coords[edge_array[:, 1]]
    dist = np.linalg.norm(node1 - node2, axis=1)
    valid = dist <= float(max_r)
    valid_edges = edge_array[valid]

    n_cells = coords.shape[0]
    neighbors = [[] for _ in range(n_cells)]
    for i, j in valid_edges:
        neighbors[i].append(int(j))
    return [np.asarray(n, dtype=int) for n in neighbors]


class TrainableLambdaDiffTFLRScore(torch.nn.Module):
    def __init__(
        self,
        adata: AnnData,
        mulNetList,
        LR_link_file: str,
        diff_LigRecDB_path: str,
        cont_LigRecDB_path: str,
        receiver_celltypes=None,
        expected_tfs=None,
        expected_lrs=None,
        group=None,
        far_ct: float = 0.75,
        close_ct: float = 0.25,
        downsample: bool = False,
        scale_factor: float = 0.73,
        cell_diameter_um: float = 10.0,
        r_eps_real: float = 200.0,
    ):
        super().__init__()

        # This module computes dynamic TFLR scores using torch operations, so that lambda_diff can be trained.
        # - lambda_diff is shared by ligand species (same ligand -> same lambda_diff)
        # - d_lr (LR pair degradation) is handled in the training module (train_CCCvelo.py)
        # - x0 is fixed at 0% of the root cell's steady state and is not trainable
        self.scale_factor = float(scale_factor)
        self.cell_diameter_um = float(cell_diameter_um)
        self.r_eps_real = float(r_eps_real)
        if "iroot" not in adata.uns:
            raise ValueError("adata.uns['iroot'] is required for the root LR initial state")
        self.root_idx = int(adata.uns["iroot"])
        if not 0 <= self.root_idx < adata.n_obs:
            raise ValueError(f"root cell index {self.root_idx} is outside [0, {adata.n_obs})")

        # receiver_celltypes is kept for compatibility with the previous build_tflr_score_fn interface.
        # If provided, we only output non-zero scores for cells whose adata.obs['Cluster'] is in receiver_celltypes.
        if receiver_celltypes is None:
            receiver_mask = torch.ones((adata.n_obs,), dtype=torch.bool)
        else:
            receiver_set = set([str(x) for x in receiver_celltypes])
            clusters = adata.obs["Cluster"].astype(str).to_numpy()
            receiver_mask = torch.tensor([c in receiver_set for c in clusters], dtype=torch.bool)
        self.register_buffer("receiver_mask", receiver_mask)
        self.register_buffer("receiver_mask_float", receiver_mask.float())

        lr_link = pd.read_csv(LR_link_file)
        lr_pairs = (lr_link["ligand"].astype(str) + "_" + lr_link["receptor"].astype(str)).unique().tolist()
        ligands_lr = [lr.split("_")[0] for lr in lr_pairs]
        receptors_lr = [lr.split("_")[1] for lr in lr_pairs]
        self.lr_pairs = lr_pairs
        self.N_LRs = len(lr_pairs)

        diff_db = pd.read_csv(diff_LigRecDB_path)
        cont_db = pd.read_csv(cont_LigRecDB_path)
        diff_pairs = set(zip(diff_db["source"].astype(str), diff_db["target"].astype(str)))
        cont_pairs = set(zip(cont_db["source"].astype(str), cont_db["target"].astype(str)))
        diff_ligand_set = set(diff_db["source"].astype(str).unique().tolist())

        is_diff_lr = []
        for lig, rec in zip(ligands_lr, receptors_lr):
            # LR type definition:
            # 1) If LR pair is explicitly in diff DB -> diffusion type
            # 2) Else if explicitly in contact DB -> contact type
            # 3) Else fallback: treat ligands that appear in diff DB as diffusion type (pragmatic default)
            if (lig, rec) in diff_pairs:
                is_diff_lr.append(True)
            elif (lig, rec) in cont_pairs:
                is_diff_lr.append(False)
            else:
                is_diff_lr.append(lig in diff_ligand_set)

        self.is_diff_lr = torch.tensor(is_diff_lr, dtype=torch.bool)

        unique_ligands = list(dict.fromkeys(ligands_lr))
        unique_receptors = list(dict.fromkeys(receptors_lr))
        self.unique_ligands = unique_ligands
        self.unique_receptors = unique_receptors

        gene_index = {g: i for i, g in enumerate(list(adata.var_names))}
        lig_gene_idx = [gene_index[g] for g in unique_ligands if g in gene_index]
        rec_gene_idx = [gene_index[g] for g in unique_receptors if g in gene_index]

        lig_ok = [g for g in unique_ligands if g in gene_index]
        rec_ok = [g for g in unique_receptors if g in gene_index]
        self.unique_ligands = lig_ok
        self.unique_receptors = rec_ok

        lig_expr = torch.tensor(adata.layers["Imputate"][:, lig_gene_idx], dtype=torch.float32)
        rec_expr = torch.tensor(adata.layers["Imputate"][:, rec_gene_idx], dtype=torch.float32)
        self.register_buffer("lig_expr", lig_expr)
        self.register_buffer("rec_expr", rec_expr)

        ligand_to_idx = {g: i for i, g in enumerate(self.unique_ligands)}
        receptor_to_idx = {g: i for i, g in enumerate(self.unique_receptors)}

        lig_idx_per_lr = [ligand_to_idx.get(g, -1) for g in ligands_lr]
        rec_idx_per_lr = [receptor_to_idx.get(g, -1) for g in receptors_lr]
        self.register_buffer("lig_idx_per_lr", torch.tensor(lig_idx_per_lr, dtype=torch.long))
        self.register_buffer("rec_idx_per_lr", torch.tensor(rec_idx_per_lr, dtype=torch.long))

        valid_lr = (self.lig_idx_per_lr >= 0) & (self.rec_idx_per_lr >= 0)
        self.register_buffer("valid_lr", valid_lr)

        diff_ligands = list(
            dict.fromkeys(
                [
                    lig
                    for lig, flag, ok in zip(ligands_lr, is_diff_lr, valid_lr.tolist())
                    if flag and ok and (lig in ligand_to_idx)
                ]
            )
        )
        self.diff_ligands = diff_ligands
        self.diff_ligand_to_param = {g: i for i, g in enumerate(diff_ligands)}

        lambda_raw = torch.empty((len(diff_ligands),), dtype=torch.float32).uniform_(0, 2)
        self.lambda_diff_raw = torch.nn.Parameter(lambda_raw)

        lr_to_diff_param = []
        for lig, flag, ok in zip(ligands_lr, is_diff_lr, valid_lr.tolist()):
            if flag and ok and (lig in self.diff_ligand_to_param):
                lr_to_diff_param.append(int(self.diff_ligand_to_param[lig]))
            else:
                lr_to_diff_param.append(-1)
        self.register_buffer("lr_to_diff_param", torch.tensor(lr_to_diff_param, dtype=torch.long))

        diff_lig_cols = [ligand_to_idx[g] for g in diff_ligands]
        self.register_buffer("diff_lig_cols", torch.tensor(diff_lig_cols, dtype=torch.long))

        coords = torch.tensor(adata.obsm["spatial"], dtype=torch.float32)
        dist = torch.cdist(coords, coords)
        r0_um = self.cell_diameter_um / 2.0
        dist_um = dist * self.scale_factor
        r_hat = torch.clamp(dist_um / r0_um - 1.0, min=1.0)
        base = 1.0 / r_hat
        delta = r_hat - 1.0
        base.fill_diagonal_(0.0)
        delta.fill_diagonal_(0.0)
        self.register_buffer("base", base)
        self.register_buffer("delta", delta)

        max_r = self.r_eps_real / self.scale_factor
        self._cont_neighbors_np = _build_delaunay_neighbor_list(adata.obsm["spatial"], max_r=max_r)
        self._cont_neighbors_torch = None
        self._cont_neighbors_torch_device = None
        self.diff_lr_chunk_size = 16

        # expected_tfs/expected_lrs are kept for compatibility; current training pipeline expects the full
        # TF/LR dimensions to match adata.obsm['TFLR_signaling_score'] and the model's parameter shapes.
        # If the caller passes custom lists, we assume they are consistent with the model dimensions.
        if expected_tfs is None:
            expected_tfs = list(adata.var_names[adata.var["TFs"].astype(bool)])
        else:
            expected_tfs = list(expected_tfs)
        tf_index = {tf: i for i, tf in enumerate(expected_tfs)}
        lr_index = {lr: i for i, lr in enumerate(self.lr_pairs)}
        tf_lr_mask = torch.zeros((len(expected_tfs), len(self.lr_pairs)), dtype=torch.float32)

        for mlnet in mulNetList.values():
            ligrec = mlnet.get("LigRec")
            rectf = mlnet.get("RecTF")
            if ligrec is None or rectf is None:
                continue
            if ligrec.empty or rectf.empty:
                continue

            rec_to_tfs = defaultdict(list)
            for row in rectf.itertuples(index=False):
                rec_to_tfs[str(row.source)].append(str(row.target))

            for row in ligrec.itertuples(index=False):
                lig = str(row.source)
                rec = str(row.target)
                lr_name = f"{lig}_{rec}"
                if lr_name not in lr_index:
                    continue
                li = lr_index[lr_name]
                for tf in rec_to_tfs.get(rec, []):
                    if tf not in tf_index:
                        continue
                    ti = tf_index[tf]
                    tf_lr_mask[ti, li] = 1.0

        self.register_buffer("tf_lr_mask", tf_lr_mask)

        cont_lr_indices = torch.where((~self.is_diff_lr) & self.valid_lr)[0]
        cont_ligands_used = list(dict.fromkeys([ligands_lr[i] for i in cont_lr_indices.tolist() if ligands_lr[i] in ligand_to_idx]))
        self.cont_ligands_used = cont_ligands_used
        cont_lig_cols = [ligand_to_idx.get(g, -1) for g in cont_ligands_used]
        self.cont_lig_cols = torch.tensor(cont_lig_cols, dtype=torch.long)
        cont_ligpos_per_lr = []
        for idx in cont_lr_indices.tolist():
            lig_name = ligands_lr[idx]
            cont_ligpos_per_lr.append(cont_ligands_used.index(lig_name))
        self.register_buffer("cont_lr_indices", cont_lr_indices)
        self.register_buffer("cont_ligpos_per_lr", torch.tensor(cont_ligpos_per_lr, dtype=torch.long))
        self.register_buffer("cont_recidx_per_lr", self.rec_idx_per_lr[cont_lr_indices])

        diff_lr_indices = torch.where(self.is_diff_lr & self.valid_lr)[0]
        self.register_buffer("diff_lr_indices", diff_lr_indices)
        self.register_buffer("diff_recidx_per_lr", self.rec_idx_per_lr[diff_lr_indices])
        self.register_buffer("diff_param_per_lr", self.lr_to_diff_param[diff_lr_indices])

    def lambda_diff(self):
        lambda_min = 1e-3
        lambda_max = 5.0
        return lambda_min + (lambda_max - lambda_min) * torch.sigmoid(self.lambda_diff_raw)

    def _get_cont_neighbors_torch(self):
        device = self.base.device
        if self._cont_neighbors_torch is None or self._cont_neighbors_torch_device != device:
            self._cont_neighbors_torch = tuple(
                torch.as_tensor(neigh, dtype=torch.long, device=device)
                for neigh in self._cont_neighbors_np
            )
            self._cont_neighbors_torch_device = device
        return self._cont_neighbors_torch

    def solve_x_ode(self, u_pair: torch.Tensor, tau: torch.Tensor, d_lr_values: torch.Tensor, inv_d_values: torch.Tensor) -> torch.Tensor:
        view_shape = [1] * (u_pair.dim() - 1) + [d_lr_values.numel()]
        d_view = d_lr_values.view(*view_shape)
        inv_d_view = inv_d_values.view(*view_shape)
        exponent = (-tau.unsqueeze(-1) * d_view).clamp(min=-20.0, max=0.0)
        exp_term = torch.exp(exponent)
        coef = (1.0 - exp_term) * inv_d_view
        return u_pair * coef

    def compute_lr_components(
        self,
        fit_t: torch.Tensor,
        verbose: bool = False,
        d_lr: torch.Tensor = None,
        eta_lr: torch.Tensor = None,
    ):
        """
        计算动态 LR 信号（简化版，只返回 tflr）。
        - 每个 sender->receiver->LR 的累计作用时间为 min(t_s, t_r)
        - 每条作用满足 dx/dtau = eta_lr * u - d_lr * x
        - 共享 root 初态固定为 root 稳态值的 的 0%

        参数:
            fit_t: 细胞伪时间 [n_cells]
            verbose: 是否输出调试信息
            d_lr: LR对的降解率 [N_LRs]
            eta_lr: 全局LR输入缩放参数，正标量

        返回:
            tflr: TF-LR信号分数 [n_cells, N_TFs, N_LRs]
        """
        fit_t = fit_t.to(self.base.device).float()
        n_cells = fit_t.shape[0]
        epsilon = 1e-12

        if d_lr is not None:
            d_lr_clamped_all = d_lr.clamp(min=epsilon)
        else:
            d_lr_clamped_all = torch.full((self.N_LRs,), epsilon, device=self.base.device, dtype=torch.float32)
        inv_d_all = torch.reciprocal(d_lr_clamped_all)

        t_min_matrix = torch.min(fit_t.unsqueeze(0), fit_t.unsqueeze(1))  # [n_cells, n_cells]

        if verbose:
            print("\n" + "─"*60)
            print("【动态LR分数计算】")
            print("─"*60)
            print(f"  细胞数量: {n_cells}")
            print(f"  伪时间范围: [{fit_t.min().item():.6f}, {fit_t.max().item():.6f}]")
            print(f"  作用时间: min(t_sender, t_receiver)")
            if d_lr is not None:
                print(f"  d_lr 范围: [{d_lr.min().item():.4f}, {d_lr.max().item():.4f}]")
            if eta_lr is not None:
                print(f"  eta_lr: {eta_lr.item():.6f}")
            print("  root稳态初值比例: 0（固定）")

        x_lr = torch.zeros((n_cells, self.N_LRs), device=self.base.device, dtype=torch.float32)
        u_lr = torch.zeros_like(x_lr)

        if self.diff_lr_indices.numel() > 0 and len(self.diff_ligands) > 0:
            lambdas = self.lambda_diff()
            pair_tau = t_min_matrix

            if verbose:
                print(f"\n【扩散型LR计算】")
                print(f"  配体: {len(self.diff_ligands)}, LR对: {self.diff_lr_indices.numel()}")

            for lig_param_idx in range(len(self.diff_ligands)):
                lig_col = int(self.diff_lig_cols[lig_param_idx].item())
                L_vec = self.lig_expr[:, lig_col]  # [n_cells]
                w_spatial = self.base * torch.exp(-lambdas[lig_param_idx] * self.delta)  # [n_cells, n_cells]

                lr_mask = self.diff_param_per_lr == lig_param_idx
                lr_indices = self.diff_lr_indices[lr_mask]
                if lr_indices.numel() == 0:
                    continue
                rec_cols = self.rec_idx_per_lr[lr_indices]
                pair_u_base = w_spatial * L_vec.unsqueeze(0)  # [n_cells, n_cells]

                d_values = d_lr_clamped_all[lr_indices]
                inv_d_values = inv_d_all[lr_indices]
                pair_x = self.solve_x_ode(pair_u_base.unsqueeze(-1), pair_tau, d_values, inv_d_values)
                x_diff = pair_x.sum(dim=1)  # [n_cells, n_lr]
                u_diff = pair_u_base.sum(dim=1).unsqueeze(-1) * self.rec_expr[:, rec_cols]
                x_lr[:, lr_indices] += x_diff * self.rec_expr[:, rec_cols]
                u_lr[:, lr_indices] += u_diff

        if self.cont_lr_indices.numel() > 0 and len(self.cont_ligands_used) > 0:
            cont_lig_cols = self.cont_lig_cols.to(self.base.device)
            cont_neighbors_torch = self._get_cont_neighbors_torch()
            cont_d_lr = d_lr_clamped_all[self.cont_lr_indices]
            cont_inv_d = inv_d_all[self.cont_lr_indices]
            cont_lig_expr_for_lr = self.lig_expr[:, cont_lig_cols][:, self.cont_ligpos_per_lr]
            cont_rec_expr = self.rec_expr[:, self.cont_recidx_per_lr]

            if verbose:
                print(f"\n【接触型LR计算】")
                print(f"  配体: {len(self.cont_ligands_used)}, LR对: {self.cont_lr_indices.numel()}")

            for p in range(n_cells):  # 受体细胞
                senders = cont_neighbors_torch[p]
                if senders.numel() == 0:
                    continue

                t_p = fit_t[p]
                t_senders = fit_t[senders]
                t_min = torch.min(t_senders, t_p)  # [n_senders]
                lig_vals_for_lr = cont_lig_expr_for_lr[senders]  # [n_senders, n_cont_lr]

                pair_x = self.solve_x_ode(lig_vals_for_lr, t_min, cont_d_lr, cont_inv_d)
                cont_u = lig_vals_for_lr.sum(dim=0)
                cont_x = pair_x.sum(dim=0)
                x_lr[p, self.cont_lr_indices] += cont_x * cont_rec_expr[p]
                u_lr[p, self.cont_lr_indices] += cont_u * cont_rec_expr[p]

        if eta_lr is not None:
            eta_lr = eta_lr.to(device=x_lr.device, dtype=x_lr.dtype)
            x_lr = eta_lr * x_lr
            u_lr = eta_lr * u_lr

        x_lr = torch.relu(x_lr)
        u_lr = torch.relu(u_lr)
        receiver_mask = self.receiver_mask_float.unsqueeze(1)
        x_lr = x_lr * receiver_mask
        u_lr = u_lr * receiver_mask

        # Supplement the zero-initial solution with the shared root state
        # x0 = 0 * u_root / d. This inherited state decays along receiver
        # pseudotime while new sender input accumulates.
        root_u_lr = u_lr[self.root_idx]
        x0_lr = 0 * root_u_lr * inv_d_all
        initial_exponent = (
            -fit_t.unsqueeze(1) * d_lr_clamped_all.unsqueeze(0)
        ).clamp(min=-20.0, max=0.0)
        x_lr = x_lr + torch.exp(initial_exponent) * x0_lr.unsqueeze(0)

        dx_dt_lr = u_lr - d_lr_clamped_all.unsqueeze(0) * x_lr

        tflr = self.tf_lr_mask.unsqueeze(0) * x_lr.unsqueeze(1)

        if verbose:
            print(f"\n【LR分数统计】")
            print(f"  x_lr 非零: {(x_lr > 0).sum().item() / x_lr.numel() * 100:.2f}%")
            print(f"  x_lr 范围: [{x_lr.min().item():.4e}, {x_lr.max().item():.4e}]")
            print(f"  tflr 形状: {tflr.shape}")
            print("─"*60 + "\n")

        return {
            "tflr": tflr,
            "x_lr": x_lr,
            "dx_dt_lr": dx_dt_lr,
            "u_lr": u_lr,
        }

    def forward(self, fit_t: torch.Tensor, verbose: bool = False, d_lr: torch.Tensor = None, eta_lr: torch.Tensor = None):
        components = self.compute_lr_components(fit_t, verbose=verbose, d_lr=d_lr, eta_lr=eta_lr)
        return components["tflr"]

