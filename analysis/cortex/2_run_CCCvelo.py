import torch  # Initialize PyTorch before NumPy/Pandas on Windows.
import warnings
import importlib
import psutil
import random
import time
import os
import sys

import numpy as np
import scvelo as scv

warnings.filterwarnings("ignore")
warnings.filterwarnings("ignore", category=RuntimeWarning, module="tkinter")

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
ANALYSIS_DIR = os.path.abspath(os.path.join(SCRIPT_DIR, ".."))
WORKSPACE_DIR = os.path.abspath(os.path.join(SCRIPT_DIR, "..", ".."))
if ANALYSIS_DIR not in sys.path:
    sys.path.insert(0, ANALYSIS_DIR)

from real_data_metrics import save_run_metrics

MODEL_PACKAGE = os.environ.get("CCCVELO_MODEL_PACKAGE", "models")
IMAGES_ONLY = os.environ.get("CCCVELO_IMAGES_ONLY") == "1"
if MODEL_PACKAGE == "models":
    from models.runMLnet import *
    from models.Input_prepare import *
    from models.calculateLRscore import *
    from models.plot_CCCvelo import *
    from models.utils import *
elif MODEL_PACKAGE == "models_dynamic":
    from models_dynamic.runMLnet import *
    from models_dynamic.Input_prepare import *
    from models_dynamic.calculateLRscore import *
    from models_dynamic.plot_CCCvelo import *
    from models_dynamic.utils import *
else:
    raise ValueError("CCCVELO_MODEL_PACKAGE must be 'models' or 'models_dynamic'.")

# setting global name and path

DATA_DIR = os.environ.get(
    "CCCVELO_DATA_DIR",
    os.path.join(WORKSPACE_DIR, "analysis", "cortex", "data", "processed"),
)
RESULTS_DIR = os.environ.get("CCCVELO_RESULTS_DIR", os.path.join(SCRIPT_DIR, "results"))
MLNET_DIR = os.environ.get("CCCVELO_MLNET_DIR", os.path.join(RESULTS_DIR, "mlnet"))
MODEL_DIR = os.path.join(RESULTS_DIR, "trained_model")
TG_PRED_DIR = os.path.join(RESULTS_DIR, "tg_prediction")
LOSS_DIR = os.path.join(RESULTS_DIR, "loss_curves")
VISUALIZE_DIR = os.path.join(RESULTS_DIR, "visualize")
DATABASE_DIR = os.path.join(WORKSPACE_DIR, "resources", "databases")

# create folders
for dir_path in [DATA_DIR, MODEL_DIR, MLNET_DIR, TG_PRED_DIR, LOSS_DIR, VISUALIZE_DIR]:
    os.makedirs(dir_path, exist_ok=True)

# ========== main ==========

def main(
    seed,
    rec_clusters=None,
    hidden_dims=[200, 200, 200],
    batch_size=1500,
    learning_rate=0.001,
    lambda_reg=0.01,
    n_epochs=20
):

    input_dir = DATA_DIR

    print("Loading data...")
    data_files = {
        'count_file': 'raw_expression_mtx.csv',
        'imput_file': 'imputation_expression_mtx.csv',
        'meta_file': 'cell_meta.csv',
        'loca_file': 'cell_location.csv'
    }
    paths = {key: os.path.join(input_dir, fname) for key, fname in data_files.items()}
    adata = ReadData(**paths)

    print("Loading database...")
    TGs_list = load_json(os.path.join(input_dir, "TGs_list.json"))
    Ligs_list = load_json(os.path.join(input_dir, "Ligs_list.json"))
    Recs_list = load_json(os.path.join(input_dir, "Recs_list.json"))
  
    print("Building multilayer network...")
    resMLnet = runMLnet(
        adata=adata,
        LigClus=None,
        RecClus=rec_clusters,
        OutputDir=MLNET_DIR,
        Databases=None,
        RecTF_method="Search",
        TFTG_method="Search",
        TGList=TGs_list,
        LigList=Ligs_list,
        RecList=Recs_list
    )
 
    ex_mulnetlist = {
        name: mlnet
        for receiver, sender_dict in resMLnet["mlnets"].items()
        for name, mlnet in sender_dict.items()
        if not mlnet["LigRec"].empty
    }
    # print(ex_mulnetlist.items())
  
    print("Multilayer network nodes summary:")
    print(summarize_multilayer_network(ex_mulnetlist))
   
    loop_calculate_LRTF_allscore(
        adata=adata,
        ex_mulnetlist=ex_mulnetlist,
        receiver_celltype=rec_clusters,
        diff_LigRecDB_path=os.path.join(DATABASE_DIR, 'diff_LigRecDB.csv'),
        cont_LigRecDB_path=os.path.join(DATABASE_DIR, 'cont_LigRecDB.csv'),
        OutputDir=MLNET_DIR
    )

    TFLR_all_score = get_TFLR_allactivity(
        mulNetList=ex_mulnetlist,
        OutputDir=MLNET_DIR
    )
    
    save_LRscore_and_MLnet(
        adata,
        mulNetList=ex_mulnetlist,
        TFLR_all_score=TFLR_all_score,
        save_path=MLNET_DIR
    )
    
    print("Selecting receiver cells...")
    celltype_ls = adata.obs['Cluster'].to_list()
    ct_index_ls = []
    for name in rec_clusters:
        ct_index_ls.extend(get_index1(celltype_ls, name))

    adata = adata[ct_index_ls, :].copy()
    x_coord = adata.obsm['spatial'][:, 0]
    selected_cells = adata.obs.index[x_coord < 5500]
    adata = adata[selected_cells].copy()
    print(adata)

    link_files = {
        'LR_link_file': 'LR_links.csv',
        'TFTG_link_file': 'TFTG_links.csv',
        'LRTF_score_file': 'TFLR_score/'
    }
    paths = {key: os.path.join(MLNET_DIR, fname) for key, fname in link_files.items()}
    print('Loading link files from:', paths)

    adata = PrepareInputData(adata, **paths)
    adata.uns['Cluster_colors'] = ['#ff7f0e', '#2ca02c', '#1f77b4',  '#d62728']

    torch.save(adata, os.path.join(MLNET_DIR, "pp_adata.pt"))

    adata = root_cell(adata, select_root='UMAP')
    print('Root cell cluster is:', adata.obs['Cluster'][adata.uns['iroot']])

    print("Training spatial velocity model...")

    n_cells = adata.n_obs
    print(f"Number of receiver cells: {n_cells}")

    if n_cells <= 10000:
        print("Training with standard SpatialVelocity (full batch)...")
        
        SpatialVelocity = importlib.import_module(f"{MODEL_PACKAGE}.train_CCCvelo").SpatialVelocity
        plot_gene_dynamic = importlib.import_module(f"{MODEL_PACKAGE}.plot_CCCvelo").plot_gene_dynamic

        data = PrepareData(adata, hidden_dims=hidden_dims)
        model = SpatialVelocity(*data, lr=learning_rate, Lambda=lambda_reg)
        iteration_adam, loss_adam = model.train(200)
    
    else:
        print("Training with batch SpatialVelocity (mini-batch mode)...")

        SpatialVelocity = importlib.import_module(f"{MODEL_PACKAGE}.train_CCCvelo_batchs").SpatialVelocity
        plot_gene_dynamic = importlib.import_module(f"{MODEL_PACKAGE}.plot_CCCvelo_batch").plot_gene_dynamic

        data = PrepareData(adata, hidden_dims=hidden_dims)
        model = SpatialVelocity(*data, lr=learning_rate, Lambda=lambda_reg, batch_size=batch_size)
        iteration_adam, loss_adam = model.train(n_epochs)
   

    if not IMAGES_ONLY:
        adata.write_h5ad(os.path.join(MODEL_DIR, 'adata_pyinput.h5ad'))

    adata_copy = adata[:, adata.var['TGs'].astype(bool)]
    adata_velo = get_raw_velo(adata_copy, model)

    if not IMAGES_ONLY:
        plot_gene_dynamic(adata_velo, model, VISUALIZE_DIR)
    if IMAGES_ONLY:
        torch.save(adata_velo, os.path.join(MODEL_DIR, "CCCvelo.pt"))
    else:
        save_model_and_data(model, adata_velo, MODEL_DIR)

    adata_umap = adata_velo.copy()
    del adata_umap.obsm['X_umap']
    adata_umap.obsm['X_umap'] = adata_velo.obsm['X_umap']

    # print('===============plot umap stream line and calculate velocity_psd without setting root cell=================')
    # plot_velocity_streamline(adata_umap, basis='umap', vkey='velocity', xkey='Imputate', root_key=False, density=2,
    #                          smooth=0.5, cutoff_perc=0, plt_path=VISUALIZE_DIR, save_name='velocity')
    # scv.pl.scatter(adata_umap, basis='umap', color='velocity_pseudotime', color_map='gnuplot',
    #                save=VISUALIZE_DIR + "umap" + '_velocity_psd')
    
    adata_spa = adata_velo.copy()
    if "X_spatial" not in adata_spa.obsm:
        adata_spa.obsm["X_spatial"] = adata_spa.obsm["spatial"]
    scv.tl.velocity_graph(adata_spa, basis="spatial", vkey="velocity", xkey="Imputate", n_jobs=1)
    scv.tl.velocity_embedding(adata_spa, basis="spatial", vkey="velocity")
    scv.tl.velocity_pseudotime(adata_spa)
    save_run_metrics(
        adata_spa,
        "cortex",
        "cccvelo" if MODEL_PACKAGE == "models" else "modify",
        seed,
        RESULTS_DIR,
    )
    if not IMAGES_ONLY:
        plot_velocity_streamline(adata_spa, basis='spatial', vkey='velocity', xkey='Imputate', root_key=False, density=2,
                                 smooth=0.5, cutoff_perc=0, plt_path=VISUALIZE_DIR, save_name='velocity')

    # scv.pl.scatter(adata_spa, basis='spatial', color='fit_t', color_map='gnuplot',save=VISUALIZE_DIR + "spatial" + '_latent_time')

    print("Pipeline finished successfully!")

if __name__ == "__main__": 

    seed = int(os.environ.get("CCCVELO_SEED", 10))  # TODO: 需要自行替换随机种子。

    torch.manual_seed(seed) 
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

    random.seed(seed)  
    np.random.seed(seed)  

    main(
        seed,
        rec_clusters=['Isocortex L6', 'Isocortex L5', 'Isocortex L4', 'Isocortex L23'],
        hidden_dims=[250, 250, 250],
        batch_size=None,
        learning_rate=0.005,
        lambda_reg=0.01,
        n_epochs=200)

