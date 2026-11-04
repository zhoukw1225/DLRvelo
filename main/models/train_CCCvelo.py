import torch  # Initialize PyTorch before NumPy/Pandas on Windows.
torch.cuda.empty_cache()
import torch.nn.functional as F
from collections import OrderedDict
import scanpy as sc
import pandas as pd
# import TFvelo as TFv
import os
import numpy as np
import random
import matplotlib.pyplot as plt
from scipy.spatial import distance_matrix
import warnings
import time
from tqdm import tqdm
from collections import Counter
import scvelo as scv
import typing

# CUDA support
if torch.cuda.is_available():
    device = torch.device('cuda')
    print(f"Using CUDA device: {torch.cuda.get_device_name()}")
else:
    device = torch.device('cpu')
    print("Using CPU device")
warnings.filterwarnings("ignore")

def PrepareData(adata, hidden_dims):
    TFs_expr = torch.tensor(adata.layers['Imputate'][:, adata.var['TFs'].astype(bool)])
    TGs_expr = torch.tensor(adata.layers['Imputate'][:, adata.var['TGs'].astype(bool)])

    TGTF_regulate = torch.tensor(adata.varm['TGTF_regulate'])
    nonzero_idx = torch.nonzero(torch.sum(TGTF_regulate, dim=1)).squeeze()
    TGTF_regulate = TGTF_regulate[nonzero_idx].float()  # torch.Size([539, 114])

    TFLR_allscore = torch.tensor(adata.obsm['TFLR_signaling_score'])

    # adata = root_cell(adata, select_root)
    iroot = torch.tensor(adata.uns['iroot'])
    print('the root cell is:', adata.uns['iroot'])

    N_TGs = TGs_expr.shape[1]
    layers = hidden_dims
    layers.insert(0, N_TGs+1)  # 在第一位插入90
    layers.append(N_TGs)  # 在最后一位追加89
    data = [TGs_expr, TFs_expr, TFLR_allscore, TGTF_regulate, iroot, layers]
    return data

def root_cell(adata, select_root):

    if select_root == 'STAGATE':
        max_cell_for_subsampling = 5000
        if adata.shape[0] < max_cell_for_subsampling:
            sub_adata_x = adata.obsm['X_umap']
            sum_dists = distance_matrix(sub_adata_x, sub_adata_x).sum(axis=1)
            adata.uns['iroot'] = np.argmax(sum_dists)
        else:
            indices = np.arange(adata.shape[0])
            selected_ind = np.random.choice(indices, max_cell_for_subsampling, False)
            sub_adata_x = adata.obsm['X_umap'][selected_ind, :]
            sum_dists = distance_matrix(sub_adata_x, sub_adata_x).sum(axis=1)
            adata.uns['iroot'] = np.argmax(sum_dists)
    elif select_root == 'UMAP':
        adata_copy = adata.copy()

        del adata_copy.obsm['X_umap']
        del adata_copy.uns['neighbors']
        del adata_copy.uns['umap']
        del adata_copy.obsp['distances']
        del adata_copy.obsp['connectivities']

        sc.tl.pca(adata_copy, svd_solver="arpack")
        sc.pp.neighbors(adata_copy)
        # sc.pp.neighbors(adata_copy, n_pcs=50)
        sc.tl.umap(adata_copy)

        max_cell_for_subsampling = 5000
        if adata_copy.shape[0] < max_cell_for_subsampling:
            sub_adata_x = adata_copy.obsm['X_umap']
            sum_dists = distance_matrix(sub_adata_x, sub_adata_x).sum(axis=1)
            adata.uns['iroot'] = np.argmax(sum_dists)
        else:
            indices = np.arange(adata_copy.shape[0])
            selected_ind = np.random.choice(indices, max_cell_for_subsampling, False)
            sub_adata_x = adata_copy.obsm['X_umap'][selected_ind, :]
            sum_dists = distance_matrix(sub_adata_x, sub_adata_x).sum(axis=1)
            adata.uns['iroot'] = np.argmax(sum_dists)
    elif select_root == 'CCC_genes':
        lig = adata.var['ligand'].astype(bool)
        rec = adata.var['receptor'].astype(bool)
        tf = adata.var['TFs'].astype(bool)
        tg = adata.var['TGs'].astype(bool)
        combined_bool = lig | rec | tf | tg
        sub_adata = adata[:, combined_bool]
        sub_adata = np.unique(sub_adata.var_names)
        sub_adata = adata[:, sub_adata]
        max_cell_for_subsampling = 5000
        if sub_adata.shape[0] < max_cell_for_subsampling:
            sub_adata_x = sub_adata.layers['Imputate']
            sum_dists = distance_matrix(sub_adata_x, sub_adata_x).sum(axis=1)
            adata.uns['iroot'] = np.argmax(sum_dists)
        else:
            indices = np.arange(sub_adata.shape[0])
            selected_ind = np.random.choice(indices, max_cell_for_subsampling, False)
            sub_adata_x = sub_adata.layers['Imputate'][selected_ind, :]
            sum_dists = distance_matrix(sub_adata_x, sub_adata_x).sum(axis=1)
            adata.uns['iroot'] = np.argmax(sum_dists)
    elif select_root == "spatial":
        max_cell_for_subsampling = 50000
        if adata.shape[0] < max_cell_for_subsampling:
            sub_adata_x = adata.obsm['spatial']
            sum_dists = distance_matrix(sub_adata_x, sub_adata_x).sum(axis=1)
            adata.uns['iroot'] = np.argmax(sum_dists)
        else:
            indices = np.arange(adata.shape[0])
            selected_ind = np.random.choice(indices, max_cell_for_subsampling, False)
            sub_adata_x = adata.obsm['spatial'][selected_ind, :]
            sum_dists = distance_matrix(sub_adata_x, sub_adata_x).sum(axis=1)
            adata.uns['iroot'] = np.argmax(sum_dists)
    elif type(select_root) == int:
        adata.uns['iroot'] = select_root

    return adata

# +++++++++++++++++++++++++++++++++++++ the deep neural network ++++++++++++++++++++++++++++++++++++++++
class DNN(torch.nn.Module):
    def __init__(self, layers):
        super(DNN, self).__init__()

        # parameters
        self.depth = len(layers) - 1

        # set up layer order dict
        self.activation = torch.nn.Tanh

        layer_list = list()
        for i in range(self.depth - 1):
            layer_list.append(
                ('layer_%d' % i, torch.nn.Linear(layers[i], layers[i + 1]))
            )
            layer_list.append(('activation_%d' % i, self.activation()))

        layer_list.append(
            ('layer_%d' % (self.depth - 1), torch.nn.Linear(layers[-2], layers[-1]))
        )
        layerDict = OrderedDict(layer_list)

        # deploy layers
        self.layers = torch.nn.Sequential(layerDict)
        
        # 初始化权重
        self._init_weights()
    
    def _init_weights(self):
        for module in self.layers:
            if isinstance(module, torch.nn.Linear):
                # Xavier初始化，适用于Tanh激活函数
                torch.nn.init.xavier_uniform_(module.weight)
                if module.bias is not None:
                    torch.nn.init.zeros_(module.bias)

    def forward(self, x):
        out = self.layers(x)
        return out

class SpatialVelocity():
    def __init__(self, TGs_expr, TFs_expr, TFLR_allscore, TGTF_regulate, iroot, layers, lr, Lambda, tflr_score_fn=None):
        # data
        self.TGs_expr = TGs_expr.clone().detach().float().to(device)
        self.TFs_expr = TFs_expr.clone().detach().float().to(device)
        self.TFLR_allscore = TFLR_allscore.clone().detach().float().to(device)
        self.regulate = TGTF_regulate.clone().detach().to(device)  # torch.Size([539, 114])
        self.iroot = iroot.int().to(device)
        self.t = torch.linspace(0, 1, 2000).unsqueeze(1).requires_grad_(True).to(device)
        self.Lambda = Lambda
        self.tflr_score_fn = tflr_score_fn
        self.N_cell = TGs_expr.shape[0]
        self.N_TFs = TFs_expr.shape[1]
        self.N_TGs = TGs_expr.shape[1]
        self.N_LRs = TFLR_allscore.shape[2]

        self.rootcell_exp = self.TGs_expr[self.iroot, :]

        # setting parameters
        # self.V1 = torch.empty((self.N_TFs, self.N_LRs), dtype=torch.float32).uniform_(1, 10).float().requires_grad_(True).to(device)
        # self.K1 = torch.empty((self.N_TFs, self.N_LRs), dtype=torch.float32).uniform_(1, 10).float().requires_grad_(True).to(device)
        # self.V2 = torch.empty((self.N_TGs, self.N_TFs), dtype=torch.float32).uniform_(1, 10).float().requires_grad_(True).to(device)
        # self.K2 = torch.empty((self.N_TGs, self.N_TFs), dtype=torch.float32).uniform_(1, 10).float().requires_grad_(True).to(device)

        # 使用更保守的初始化，防止初始阶段数值过大
        self.V1 = torch.empty((self.N_TFs, self.N_LRs), dtype=torch.float32).uniform_(0.1, 0.5).float().requires_grad_(True).to(device)
        self.K1 = torch.empty((self.N_TFs, self.N_LRs), dtype=torch.float32).uniform_(0.1, 0.5).float().requires_grad_(True).to(device)
        self.V2 = torch.empty((self.N_TGs, self.N_TFs), dtype=torch.float32).uniform_(0.1, 0.5).float().requires_grad_(True).to(device)
        self.K2 = torch.empty((self.N_TGs, self.N_TFs), dtype=torch.float32).uniform_(0.1, 0.5).float().requires_grad_(True).to(device)
        self.gamma = torch.empty((self.N_TGs), dtype=torch.float32).uniform_(0.1, 1.0).float().requires_grad_(True).to(device)
        self.beta = torch.empty((self.N_TFs), dtype=torch.float32).uniform_(0.1, 1.0).float().requires_grad_(True).to(device)

        # --- parameters for x(lrscore) ODE (from new.txt / new.md) ---
        # d_lr: degradation after ligand-receptor binding, shared by LR pair (same LR -> same d_lr).
        # We keep a raw parameter and map it to positive values via softplus.
        self.d_lr_raw = torch.empty((self.N_LRs), dtype=torch.float32).uniform_(0, 2).float().requires_grad_(True).to(device)

        # self.V1 = torch.empty((self.N_TFs, self.N_LRs), dtype=torch.float32).uniform_(-1, 1).float().requires_grad_(True).to(device)
        # self.K1 = torch.empty((self.N_TFs, self.N_LRs), dtype=torch.float32).uniform_(-1, 1).float().requires_grad_(True).to(device)
        # self.V2 = torch.empty((self.N_TGs, self.N_TFs), dtype=torch.float32).uniform_(-1, 1).float().requires_grad_(True).to(device)
        # self.K2 = torch.empty((self.N_TGs, self.N_TFs), dtype=torch.float32).uniform_(-1, 1).float().requires_grad_(True).to(device)

        self.V1 = torch.nn.Parameter(self.V1)
        self.K1 = torch.nn.Parameter(self.K1)
        self.V2 = torch.nn.Parameter(self.V2) 
        self.K2 = torch.nn.Parameter(self.K2) 
        self.gamma = torch.nn.Parameter(self.gamma)
        self.beta = torch.nn.Parameter(self.beta)
        self.raw_eta_lr = torch.nn.Parameter(torch.tensor(0.54132485, dtype=torch.float32, device=device))
        self.d_lr_raw = torch.nn.Parameter(self.d_lr_raw)

        # deep neural networks
        self.dnn = DNN(layers).to(device)
        # self.dnn.register_parameter('V1', self.V1)
        # self.dnn.register_parameter('K1', self.K1)
        # self.dnn.register_parameter('V2', self.V2)
        # self.dnn.register_parameter('K2', self.K2)

        # self.optimizer_Adam = torch.optim.Adam(self.dnn.parameters(), lr=lr)
        
        # self.dnn.register_parameter('gamma', self.gamma)
        # self.dnn.register_parameter('beta', self.beta)

        # If tflr_score_fn is a torch.nn.Module (e.g. TrainableLambdaDiffTFLRScore),
        # we include its parameters in the optimizer so that lambda_diff can be trained.
        if isinstance(self.tflr_score_fn, torch.nn.Module):
            self.tflr_score_fn = self.tflr_score_fn.to(device)
            opt_params = (
                list(self.dnn.parameters())
                + [self.V1, self.K1, self.V2, self.K2, self.gamma, self.beta, self.raw_eta_lr, self.d_lr_raw]
                + list(self.tflr_score_fn.parameters())
            )
        else:
            opt_params = list(self.dnn.parameters()) + [self.V1, self.K1, self.V2, self.K2, self.gamma, self.beta, self.raw_eta_lr, self.d_lr_raw]

        self.optimizer_Adam = torch.optim.Adam(opt_params, lr=lr)

        self.iter = 0

    def eta_lr(self):
        return torch.nn.functional.softplus(self.raw_eta_lr)

    def net_z(self):
        t = self.t
        N_TGs = self.N_TGs
        z0 = self.rootcell_exp.repeat(t.size(0), 1)
        z_and_t = torch.cat([z0, t], dim=1)
        z_dnn = self.dnn(z_and_t)  # dim = 1 :按行并排

        for i in range(N_TGs):
            z_t_pre = torch.autograd.grad(
                z_dnn[:, i], t,
                grad_outputs=torch.ones_like(z_dnn[:, i]),
                retain_graph=True,
                create_graph=True
            )[0]
            if i == 0:
                dz_dt = z_t_pre
            else:
                dz_dt = torch.cat((dz_dt, z_t_pre), 1)
        z_dnn = torch.where(z_dnn > 0, z_dnn, torch.full_like(z_dnn, 0))

        return z_dnn, dz_dt

    def _assign_latenttime_from_z(self, z_dnn, z_obs=None):
        tpoints = self.t
        if z_obs is None:
            z_obs = self.TGs_expr
        loss_cell_to_t = torch.sum((z_dnn.unsqueeze(1) - z_obs.unsqueeze(0)) ** 2, dim=2)  # torch.Size([2000, 2515])  z_dnn.unsqueeze(1) : [T,1,G]   z_obs.unsqueeze(0): [1, C, G] 
        pos = torch.argmin(loss_cell_to_t, dim=0)
        # Anchor the designated root cell at the start of the trajectory.
        # Without this, the root cell frequently jumps to t=1 because the current
        # nearest-point assignment is symmetric and unconstrained.
        pos[self.iroot] = 0

        centered_loss = loss_cell_to_t - loss_cell_to_t.min(dim=0, keepdim=True).values
        loss_scale = torch.quantile(centered_loss.detach(), 0.25, dim=0, keepdim=True).clamp_min(1e-6)
        soft_temperature = float(getattr(self, "latent_time_temperature", 0.2))
        soft_logits = -centered_loss / (loss_scale * max(soft_temperature, 1e-6))
        time_weights = torch.softmax(soft_logits, dim=0)
        root_idx = int(self.iroot.item())
        root_cell_mask = torch.zeros((1, z_obs.shape[0]), device=z_obs.device, dtype=time_weights.dtype)
        root_cell_mask[:, root_idx] = 1.0
        root_time_weights = torch.zeros_like(time_weights)
        root_time_weights[0, root_idx] = 1.0
        time_weights = (time_weights * (1.0 - root_cell_mask) + root_time_weights).detach()

        fit_t = torch.sum(time_weights * tpoints.squeeze().unsqueeze(1), dim=0).detach()
        
        # 添加调试信息
        verbose = getattr(self, 'verbose', False)
        if verbose:
            bin_count = torch.bincount(pos, minlength=tpoints.shape[0])
            unique_bins = int((bin_count > 0).sum().item())
            hard_left_count = int(bin_count[0].item())
            hard_right_count = int(bin_count[-1].item())
            hard_interior_count = int(bin_count[1:-1].sum().item())
            left_count = int((fit_t <= 0.01).sum().item())
            right_count = int((fit_t >= 0.99).sum().item())
            interior_count = self.N_cell - left_count - right_count
            fit_t_quantiles = torch.quantile(
                fit_t.detach(),
                torch.tensor([0.0, 0.25, 0.5, 0.75, 1.0], device=fit_t.device)
            )
            root_pos = int(pos[root_idx].item())
            root_fit_t = float(fit_t[root_idx].item())
            root_loss_curve = loss_cell_to_t[:, root_idx]
            root_top2 = torch.topk(root_loss_curve, k=2, largest=False)
            root_best_loss = float(root_top2.values[0].item())
            root_second_loss = float(root_top2.values[1].item())
            endpoint_diff = (z_dnn[-1] - z_dnn[0]).abs().mean().item()
            adjacent_diff = (z_dnn[1:] - z_dnn[:-1]).abs().mean().item()

            print(f"=== 伪时间分配调试信息 ===")
            print(f"时间点范围: [{tpoints.min().item():.6f}, {tpoints.max().item():.6f}]")
            print(f"DNN输出形状: {z_dnn.shape}")
            print(f"观测值形状: {z_obs.shape}")
            print(f"损失矩阵形状: {loss_cell_to_t.shape}")
            print(f"最小损失位置分布: {torch.bincount(pos).tolist()[:10]}...")
            print(f"分配的伪时间范围: [{fit_t.min().item():.6f}, {fit_t.max().item():.6f}]")
            print(f"hard argmin 使用到的时间点数: {unique_bins}/{tpoints.shape[0]}")
            print(f"hard argmin 边界占比: t=0 {hard_left_count}/{self.N_cell} ({hard_left_count / self.N_cell:.2%}), "
                  f"t=1 {hard_right_count}/{self.N_cell} ({hard_right_count / self.N_cell:.2%}), "
                  f"内部 {hard_interior_count}/{self.N_cell} ({hard_interior_count / self.N_cell:.2%})")
            print(f"soft fit_t 近边界占比: t<=0.01 {left_count}/{self.N_cell} ({left_count / self.N_cell:.2%}), "
                  f"t>=0.99 {right_count}/{self.N_cell} ({right_count / self.N_cell:.2%}), "
                  f"内部 {interior_count}/{self.N_cell} ({interior_count / self.N_cell:.2%})")
            print(f"fit_t 分位数: min={fit_t_quantiles[0].item():.6f}, q25={fit_t_quantiles[1].item():.6f}, "
                  f"median={fit_t_quantiles[2].item():.6f}, q75={fit_t_quantiles[3].item():.6f}, max={fit_t_quantiles[4].item():.6f}")
            print(f"root cell({root_idx}) -> pos={root_pos}, fit_t={root_fit_t:.6f}, "
                  f"best_loss={root_best_loss:.6e}, second_loss={root_second_loss:.6e}, "
                  f"margin={root_second_loss - root_best_loss:.6e}")
            print(f"DNN时间变化: endpoint_mean_abs_diff={endpoint_diff:.6e}, adjacent_mean_abs_diff={adjacent_diff:.6e}")
        
        return pos, fit_t, time_weights

    def assign_latenttime(self):
        z_dnn = self.net_z()[0]
        pos, fit_t, _ = self._assign_latenttime_from_z(z_dnn)
        return pos, fit_t

    def calculate_initial_y0(self):
        # Initialize y0 from the root cell using the same root-based rule as the demo/batch version.
        V1 = self.V1.clamp(min=0, max=5.0)
        K1 = self.K1.clamp(min=1e-6, max=5.0)
        iroot = self.iroot
        TFLR_allscore = self.TFLR_allscore
        TFs_expr = self.TFs_expr

        x0 = TFLR_allscore[iroot, :, :].clamp(min=0, max=10.0)
        Y0 = TFs_expr[iroot, :].clamp(min=0, max=10.0)
        zero_y = torch.zeros(self.N_TFs, self.N_LRs, device=device)
        V1_ = torch.where(x0 > 0, V1, zero_y)
        K1_ = torch.where(x0 > 0, K1, zero_y)
        y0 = torch.sum((V1_ * x0) / (K1_ + x0).clamp_min(1e-6), dim=1) * Y0
        return y0.clamp(min=0, max=10.0)

    def lr_pair_degradation(self):
        # Convert raw d_lr to a bounded, positive degradation rate per LR pair.
        # Bounding prevents numerical spikes in x_ode when d_lr becomes extremely small or extremely large.
        d_lr_min = 1e-3
        d_lr_max = 5.0
        return d_lr_min + (d_lr_max - d_lr_min) * torch.sigmoid(self.d_lr_raw)

    def y_velocity(self, y_ode, tflr_state=None):
        if tflr_state is None:
            tflr_state = self.TFLR_allscore
        V1 = self.V1.detach()
        K1 = self.K1.detach()
        beta = self.beta.detach()
        x_state = tflr_state.clamp(min=0, max=10.0)
        V1_clamped = V1.clamp(min=0, max=5.0)
        K1_clamped = K1.clamp(min=1e-6, max=5.0)
        production_y = torch.sum(
            V1_clamped.unsqueeze(0) * x_state / (K1_clamped.unsqueeze(0) + x_state + 1e-6),
            dim=2,
        )
        production_y = production_y * self.TFs_expr.clamp(min=0, max=10.0)
        beta_clamped = beta.clamp(min=0, max=3.0)
        return production_y - beta_clamped.unsqueeze(0) * y_ode

    def z_velocity_from_y_delta(self, y_delta):
        regulate = self.regulate
        zero_z = torch.zeros_like(self.V2)
        # V2 is signed: positive values activate and negative values repress.
        # Only K2/the denominator must remain positive.
        V2_ = torch.where(regulate == 1, self.V2, zero_z)
        K2_ = torch.where(regulate == 1, self.K2, zero_z).clamp(min=1e-6, max=10.0)
        y_delta_clamped = y_delta.clamp(min=0, max=100.0)
        tmp1 = V2_.unsqueeze(0) * y_delta_clamped.unsqueeze(1)
        tmp2 = (K2_.unsqueeze(0) + y_delta_clamped.unsqueeze(1)).clamp(min=1e-6)
        return torch.sum(tmp1 / tmp2, dim=2)

    def z_velocity(self, z_expression, y_delta):
        production = self.z_velocity_from_y_delta(y_delta)
        gamma = self.gamma.clamp(min=0, max=5.0)
        return production - gamma * z_expression.clamp(min=-1e4, max=1e4)

    def project_kinetic_parameters(self):
        with torch.no_grad():
            self.V1.clamp_(min=0, max=5.0)
            self.K1.clamp_(min=1e-6, max=5.0)
            self.K2.clamp_(min=1e-6, max=10.0)
            self.beta.clamp_(min=0, max=3.0)
            self.gamma.clamp_(min=0, max=5.0)

    def hill_fun(self, y0, cell_i, t_i):  # trapezoidal rule approximation
        V1 = self.V1
        K1 = self.K1
        beta = self.beta
        TFLR_allscore = self.TFLR_allscore
        TFs_expr = self.TFs_expr
        x_i = TFLR_allscore[int(cell_i), :, :]
        Y_i = TFs_expr[int(cell_i), :]
        zero_y = torch.zeros(self.N_TFs, self.N_LRs).to(device)
        V1_ = torch.where(x_i > 0, V1, zero_y)  # torch.Size([88, 63])
        K1_ = torch.where(x_i > 0, K1, zero_y)  # torch.Size([88, 63])
        
        # 对参数进行限制，防止数值爆炸
        V1_clamped = V1_.clamp(min=0, max=5.0)
        K1_clamped = K1_.clamp(min=1e-6, max=5.0)
        x_i_clamped = x_i.clamp(min=0, max=10.0)
        Y_i_clamped = Y_i.clamp(min=0, max=10.0)
        beta_clamped = beta.clamp(min=0, max=3.0)
        y0_clamped = y0.clamp(min=1e-6, max=10.0)
        
        # 加强epsilon保护，避免分母接近0时数值不稳定
        epsilon = 1e-6
        
        # Hill函数计算
        hill_numerator = V1_clamped * x_i_clamped
        hill_denominator = K1_clamped + x_i_clamped + epsilon
        hill_term = hill_numerator / hill_denominator
        
        tmp1 = torch.sum(hill_term, dim=1) * Y_i_clamped
        tmp1 = tmp1.clamp(min=-1e3, max=1e3)  # 限制tmp1范围
        
        # 数值稳定性保护：限制指数范围，防止exp溢出
        # beta*t_i 可能很大，需要限制
        beta_t = (beta_clamped * t_i).clamp(max=5.0)  # exp(5) ~ 148，更保守
        
        # 使用更稳定的计算方式
        exp_beta_t = torch.exp(beta_t)
        tmp2 = tmp1 * exp_beta_t
        tmp2 = tmp2.clamp(min=-1e5, max=1e5)  # 限制tmp2范围
        
        # 梯形法则计算
        neg_beta_t = (-beta_clamped * t_i).clamp(min=-5.0, max=0.0)
        exp_neg_beta_t = torch.exp(neg_beta_t)
        
        # 计算梯形项
        trapezoid_sum = y0_clamped + tmp2
        trapezoid_avg = trapezoid_sum * t_i / 2
        trapezoid_term = trapezoid_avg + y0_clamped
        trapezoid_term = trapezoid_term.clamp(min=-1e5, max=1e5)
        
        y_i = trapezoid_term * exp_neg_beta_t
        y_i = y_i.clamp(min=0, max=100.0)  # 最终输出限制在合理范围
        
        return y_i

    def solve_ym(self, fit_t):
        y0_ = self.calculate_initial_y0()
        N_cell = self.N_cell
        N_TFs = self.N_TFs
        y_ode = torch.zeros((N_cell,N_TFs)).to(device)
        for i in range(N_cell):
            t_i = fit_t[i]
            if t_i.item() == 0:
                y_ode[i] = y0_
            else:
                y_ode[i] = self.hill_fun(y0_,i,t_i)
        return y_ode

    def net_f2(self):
        N_cell = self.N_cell
        V2 = self.V2
        K2 = self.K2
        regulate = self.regulate
        N_TGs = self.N_TGs
        N_TFs = self.N_TFs
        z_dnn, dz_dt = self.net_z()
        _, fit_t, time_weights = self._assign_latenttime_from_z(z_dnn)
        # print('the fit latent time is:\n', fit_t)
        
        # 只在verbose模式下输出详细伪时间信息
        verbose = getattr(self, 'verbose', False)
        
        if verbose:
            print(f"=== 伪时间分配信息 ===")
            print(f"细胞数量: {N_cell}")
            print(f"伪时间范围: [{fit_t.min():.4f}, {fit_t.max():.4f}]")
            print(f"前50个细胞的具体时间戳信息:")
            print("细胞ID\t时间戳")
            for i in range(min(50, N_cell)):
                cell_id = adata.obs_names[i] if hasattr(self, 'adata') else f"cell_{i}"
                print(f"{cell_id}\t{fit_t[i]:.6f}")
            if N_cell > 50:
                print(f"  ... (共{N_cell}个细胞)")

        # 动态LR分数计算
        if self.tflr_score_fn is not None:
            if verbose:
                print(f"\n{'─'*60}")
                print(f"【动态LR分数计算】")
                print(f"{'─'*60}")
                print(f"使用 min(t_sender, t_receiver) 作为每条 sender->receiver 作用的累计时间")

            d_lr = self.lr_pair_degradation()

            if isinstance(self.tflr_score_fn, torch.nn.Module):
                eta_lr = self.eta_lr()
                tflr_score = self.tflr_score_fn(fit_t, verbose=verbose, d_lr=d_lr, eta_lr=eta_lr)
                x_ode = tflr_score.float().to(device)
                self.TFLR_allscore = x_ode
            else:
                tflr_score = self.tflr_score_fn(fit_t)
                if isinstance(tflr_score, np.ndarray):
                    tflr_score = torch.tensor(tflr_score)
                x_ode = tflr_score.float().to(device)
                self.TFLR_allscore = x_ode

            if verbose:
                print(f"\n【x-ODE统计】")
                print(f"  x_ode 范围: [{x_ode.min().item():.4e}, {x_ode.max().item():.4e}]")
                print(f"  x_ode 均值: {x_ode.mean().item():.4e}")
                print(f"  eta_lr 当前值: {eta_lr.item():.6f}")
                print(f"  d_lr 当前值: 均值={d_lr.mean().item():.4f}, 范围=[{d_lr.min().item():.4f}, {d_lr.max().item():.4f}]")
        elif verbose:
            print("使用静态LR分数")

        # calculate ym
        y_ode = self.solve_ym(fit_t)
        
        if verbose:
            print(f"\n【TF活性 y_ode 统计】")
            print(f"  y_ode 范围: [{y_ode.min().item():.4e}, {y_ode.max().item():.4e}]")
            print(f"  y_ode 均值: {y_ode.mean().item():.4e}")
            print(f"  y_ode 非零比例: {(y_ode > 0).sum().item() / y_ode.numel() * 100:.2f}%")

        z_pred_exp = time_weights.transpose(0, 1) @ z_dnn
        dz_dt_pred = time_weights.transpose(0, 1) @ dz_dt
        tmp3 = self.z_velocity_from_y_delta(y_ode)
        dz_dt_ode = self.z_velocity(z_pred_exp, y_ode)
        # 限制ODE预测值的范围
        dz_dt_ode = dz_dt_ode.clamp(min=-1e5, max=1e5)
        
        # 限制DNN导数的范围
        dz_dt_pred_clamped = dz_dt_pred.clamp(min=-1e5, max=1e5)
        
        f = dz_dt_pred_clamped - dz_dt_ode
        # 最终残差限制
        f = f.clamp(min=-1e5, max=1e5)

        if verbose:
            zero_z = torch.zeros(N_TGs, N_TFs).to(device)
            V2_ = torch.where(regulate == 1, V2, zero_z)
            K2_ = torch.where(regulate == 1, K2, zero_z)
            K2_clamped = K2_.clamp(min=1e-6, max=10.0)
            y_ode_clamped = y_ode.clamp(min=0, max=100.0)
            tmp1 = V2_.unsqueeze(0) * y_ode_clamped.unsqueeze(1)
            tmp2 = (K2_clamped.unsqueeze(0) + y_ode_clamped.unsqueeze(1)).clamp(min=1e-6)
            gamma_clamped = self.gamma.clamp(min=0, max=5.0)
            z_pred_clamped = z_pred_exp.clamp(min=-1e4, max=1e4)
            print(f"\n【ODE残差分析】")
            print(f"  dz_dt_pred (DNN导数) 范围: [{dz_dt_pred.min().item():.4e}, {dz_dt_pred.max().item():.4e}]")
            print(f"  dz_dt_ode (ODE预测) 范围: [{dz_dt_ode.min().item():.4e}, {dz_dt_ode.max().item():.4e}]")
            print(f"  残差 f 范围: [{f.min().item():.4e}, {f.max().item():.4e}]")
            print(f"  残差 f 均值: {f.mean().item():.4e}, 标准差: {f.std().item():.4e}")
            print(f"  生产项 tmp3 范围: [{tmp3.min().item():.4e}, {tmp3.max().item():.4e}]")
            print(f"  降解项 gamma*z 范围: [{(gamma_clamped * z_pred_clamped).min().item():.4e}, {(gamma_clamped * z_pred_clamped).max().item():.4e}]")
            
            # 添加详细的中间变量调试信息
            print(f"\n【生产项详细分析】")
            print(f"  V2_signed 范围: [{V2_.min().item():.4e}, {V2_.max().item():.4e}]")
            print(f"  y_ode 范围: [{y_ode.min().item():.4e}, {y_ode.max().item():.4e}]")
            print(f"  y_ode_clamped 范围: [{y_ode_clamped.min().item():.4e}, {y_ode_clamped.max().item():.4e}]")
            print(f"  K2 范围: [{K2_.min().item():.4e}, {K2_.max().item():.4e}]")
            print(f"  K2_clamped 范围: [{K2_clamped.min().item():.4e}, {K2_clamped.max().item():.4e}]")
            print(f"  tmp1 (V2*y_ode) 范围: [{tmp1.min().item():.4e}, {tmp1.max().item():.4e}]")
            print(f"  tmp2 (K2+y_ode) 范围: [{tmp2.min().item():.4e}, {tmp2.max().item():.4e}]")
            
            # 检查是否有异常值
            large_tmp3_mask = tmp3 > 1000
            if large_tmp3_mask.any():
                large_count = large_tmp3_mask.sum().item()
                print(f"  ⚠️ 警告: 有 {large_tmp3_mask.sum().item()} 个生产项值 > 1000")
                print(f"     最大tmp3位置: {torch.where(large_tmp3_mask)}")
                
                # 找出哪个细胞/基因导致的问题
                max_idx = torch.where(tmp3 == tmp3.max())
                if len(max_idx) > 0 and len(max_idx[0]) > 0:
                    max_cell = max_idx[0][0].item() if len(max_idx[0]) > 0 else -1
                    max_gene = max_idx[1][0].item() if len(max_idx) > 1 and len(max_idx[1]) > 0 else -1
                    print(f"     最大tmp3位置: cell={max_cell}, gene={max_gene}")
                    if max_cell >= 0 and max_cell < N_cell:
                        print(f"     该细胞的y_ode: [{y_ode[max_cell].min().item():.4e}, {y_ode[max_cell].max().item():.4e}]")
                        print(f"     该细胞的y_ode_clamped: [{y_ode_clamped[max_cell].min().item():.4e}, {y_ode_clamped[max_cell].max().item():.4e}]")
            
            print(f"\n【表达预测 vs 观测】")
            print(f"  z_pred 范围: [{z_pred_exp.min().item():.4e}, {z_pred_exp.max().item():.4e}]")
            print(f"  TGs_expr 范围: [{self.TGs_expr.min().item():.4e}, {self.TGs_expr.max().item():.4e}]")
            expr_diff = (self.TGs_expr - z_pred_exp).abs()
            print(f"  表达差异均值: {expr_diff.mean().item():.4e}, 最大: {expr_diff.max().item():.4e}")

        return z_pred_exp, f

    def pre_velo(self,y_ode):
        N_cell = self.N_cell
        N_TGs = self.N_TGs
        # y_ode = self.solve_ym(t)
        pre_velo = torch.zeros((N_cell, N_TGs)).to(device)
        for i in range(N_cell):
            y_i = y_ode[i, :]
            ym_ = self.regulate * y_i
            # 加强epsilon保护，避免分母接近0时数值不稳定
            epsilon = 1e-12
            tmp1 = self.V2 * ym_
            tmp2 = (self.K2 + ym_).clamp(min=epsilon) + epsilon
            tmp3 = torch.sum(tmp1 / tmp2, dim=1)
            dz_dt = tmp3 - self.TGs_expr[i, :]
            pre_velo[i, :] = dz_dt
        return pre_velo

    # def train(self, nIter):
    #     print('Training SpatialVelocity model...')
    #     self.dnn.train()
    #     loss_adam = []
    #     iteration_adam = []
    #     a = 0
    #     for epoch in range(nIter):
    #         z_pred, f_pred = self.net_f2()
    #         loss1 = torch.mean((self.TGs_expr - z_pred) ** 2)
    #         loss2 = torch.mean(f_pred ** 2)
    #         # loss = 0.1 * torch.mean((self.TGs_expr - z_pred) ** 2) + self.Lambda * torch.mean(f_pred ** 2) # for cortex and prostate
    #         loss = torch.mean((self.TGs_expr - z_pred) ** 2) + self.Lambda * torch.mean(f_pred ** 2) # for slide-seqv2 trunk
    #         # Backward and optimize
    #         self.optimizer_Adam.zero_grad()
    #         loss.backward()
    #         self.optimizer_Adam.step()
    #         iteration_adam.append(a)
    #         a += 1
    #         loss_adam.append(loss.item())
    #         # print('It: %d, Loss: %.3e' % (epoch, loss.item()))
    #         if epoch % 100 == 0:
    #             print('loss1: %.3e, loss2: %.3e'%(loss1.item(), loss2.item()))
    #             print('It: %d, Loss: %.3e' %(epoch, loss.item()))

    #     return iteration_adam, loss_adam
    import matplotlib.pyplot as plt  # 需导入matplotlib

    def train(self, nIter):
        print('Training SpatialVelocity model...')
        self.dnn.train()
        loss_adam = []  
        loss1_adam = []  
        loss2_adam = []  
        iteration_adam = []
        a = 0

        # ========== 记录初始参数值 ==========
        print("\n" + "="*80)
        print("【初始参数状态】")
        print("="*80)
        
        init_params = {
            'V1': self.V1.data.clone(),
            'K1': self.K1.data.clone(),
            'V2': self.V2.data.clone(),
            'K2': self.K2.data.clone(),
            'beta': self.beta.data.clone(),
            'gamma': self.gamma.data.clone(),
            'eta_lr': self.eta_lr().detach().data.clone(),
            'd_lr': self.lr_pair_degradation().data.clone(),
        }
        
        print(f"  V1 范围: [{init_params['V1'].min():.4f}, {init_params['V1'].max():.4f}], 均值: {init_params['V1'].mean():.4f}")
        print(f"  K1 范围: [{init_params['K1'].min():.4f}, {init_params['K1'].max():.4f}], 均值: {init_params['K1'].mean():.4f}")
        print(f"  V2 范围: [{init_params['V2'].min():.4f}, {init_params['V2'].max():.4f}], 均值: {init_params['V2'].mean():.4f}")
        print(f"  K2 范围: [{init_params['K2'].min():.4f}, {init_params['K2'].max():.4f}], 均值: {init_params['K2'].mean():.4f}")
        print(f"  beta 范围: [{init_params['beta'].min():.4f}, {init_params['beta'].max():.4f}], 均值: {init_params['beta'].mean():.4f}")
        print(f"  gamma 范围: [{init_params['gamma'].min():.4f}, {init_params['gamma'].max():.4f}], 均值: {init_params['gamma'].mean():.4f}")
        print(f"  eta_lr: {init_params['eta_lr'].item():.6f}")
        print(f"  d_lr 范围: [{init_params['d_lr'].min():.4f}, {init_params['d_lr'].max():.4f}], 均值: {init_params['d_lr'].mean():.4f}")
        
        if hasattr(self, 'tflr_score_fn') and isinstance(self.tflr_score_fn, torch.nn.Module) and hasattr(self.tflr_score_fn, 'lambda_diff'):
            init_params['lambda_diff'] = self.tflr_score_fn.lambda_diff().data.clone()
            diff_ligands = getattr(self.tflr_score_fn, 'diff_ligands', [])
            print(f"  lambda_diff 范围: [{init_params['lambda_diff'].min():.4f}, {init_params['lambda_diff'].max():.4f}], 均值: {init_params['lambda_diff'].mean():.4f}")
            print(f"  可训练配体数量: {len(diff_ligands)}")
            if len(diff_ligands) <= 10:
                print(f"  配体列表: {diff_ligands}")
        
        print("="*80 + "\n")

        # 预训练DNN：不要只匹配全局均值/方差，否则很容易学出一条几乎平的轨迹，
        # 后续最近邻时间分配会塌到边界点。
        print("=== 预训练DNN开始 ===")
        
        # 分析实际观测数据的统计特征
        obs_mean = self.TGs_expr.mean().item()
        obs_std = self.TGs_expr.std().item()
        obs_min = self.TGs_expr.min().item()
        obs_max = self.TGs_expr.max().item()
        
        print(f"观测数据统计: 均值={obs_mean:.4f}, 标准差={obs_std:.4f}, 范围=[{obs_min:.4f}, {obs_max:.4f}]")

        root_target = self.rootcell_exp.detach()
        global_target = self.TGs_expr.mean(dim=0).detach()
        terminal_target = torch.quantile(self.TGs_expr.detach(), 0.9, dim=0)
        
        for pre_epoch in range(100):  # 预训练100轮
            self.optimizer_Adam.zero_grad()
            z_dnn, dz_dt = self.net_z()
            
            loss_mean = torch.mean((z_dnn.mean() - obs_mean) ** 2)
            loss_std = torch.mean((z_dnn.std() - obs_std) ** 2)
            # Anchor trajectory endpoints so t=0 resembles the chosen root and
            # t=1 is separated from the start, instead of leaving the curve flat.
            loss_root = torch.mean((z_dnn[0] - root_target) ** 2)
            loss_terminal = torch.mean((z_dnn[-1] - terminal_target) ** 2)
            loss_global = torch.mean((z_dnn.mean(dim=0) - global_target) ** 2)
            # Encourage non-trivial temporal variation while keeping derivatives bounded.
            loss_smooth = torch.mean(dz_dt ** 2) * 0.001
            loss_separation = -0.05 * torch.mean(torch.abs(z_dnn[-1] - z_dnn[0]))
            
            loss_pre = loss_mean + loss_std + loss_global + loss_root + 0.5 * loss_terminal + loss_smooth + loss_separation
            loss_pre.backward()
            self.optimizer_Adam.step()
            self.project_kinetic_parameters()
            
            if pre_epoch % 20 == 0:
                print(f"预训练轮次 [{pre_epoch+1}/100], 总损失: {loss_pre.item():.3e}")
                print(f"  均值损失: {loss_mean.item():.3e}, 方差损失: {loss_std.item():.3e}, 全局损失: {loss_global.item():.3e}")
                print(f"  root损失: {loss_root.item():.3e}, 终点损失: {loss_terminal.item():.3e}, 平滑损失: {loss_smooth.item():.3e}")
                print(f"  DNN输出范围: [{z_dnn.min().item():.6f}, {z_dnn.max().item():.6f}]")
                print(f"  DNN输出均值: {z_dnn.mean().item():.6f}, 标准差: {z_dnn.std().item():.6f}")
                
                time_variation = z_dnn.std(dim=0).mean().item()
                print(f"  时间维度变化: {time_variation:.6f}")
        
        print("=== 预训练DNN完成 ===\n")

        # ========== 主训练循环 ==========
        for epoch in range(nIter):
            verbose = (epoch == 0 or epoch % 10 == 0 or epoch == nIter-1)
            
            if verbose:
                print(f"\n{'='*80}")
                print(f"Epoch [{epoch+1}/{nIter}]")
                print(f"{'='*80}")
            
            self.verbose = verbose
            z_pred, f_pred = self.net_f2()
            loss1 = torch.mean((self.TGs_expr - z_pred) ** 2)
            loss2 = torch.mean(f_pred ** 2)
            
            # 使用固定权重比例：loss1 + 0.01 * loss2
            # 注释掉原有的动态权重计算逻辑
            # self.optimizer_Adam.zero_grad()
            # loss1.backward(retain_graph=True)
            # grad_norm1 = 0.0
            # for param in self.dnn.parameters():
            #     if param.grad is not None:
            #         grad_norm1 += param.grad.norm().item() ** 2
            # grad_norm1 = grad_norm1 ** 0.5
            # 
            # self.optimizer_Adam.zero_grad()
            # loss2.backward(retain_graph=True)
            # grad_norm2 = 0.0
            # for param in self.dnn.parameters():
            #     if param.grad is not None:
            #         grad_norm2 += param.grad.norm().item() ** 2
            # grad_norm2 = grad_norm2 ** 0.5
            # 
            # if grad_norm1 > 0 and grad_norm2 > 0:
            #     lambda_dynamic = grad_norm1 / (grad_norm2 + 1e-8)
            #     lambda_dynamic = max(0.001, min(100.0, lambda_dynamic))
            # else:
            #     lambda_dynamic = self.Lambda
            # 
            # loss = loss1 + lambda_dynamic * loss2
            
            # 使用固定权重，使用传入的Lambda参数
            # 对loss2进行平滑处理，防止剧烈波动
            loss2_clamped = torch.clamp(loss2, max=1e6)  # 限制loss2的最大值
            loss = 0.1 * loss1 + self.Lambda * loss2_clamped
            # loss = loss1 + self.Lambda * loss2_clamped
            
            # 如果loss2过大，打印警告
            if loss2.item() > 1e5 and verbose:
                print(f"\n⚠️ 警告: loss2 过大 ({loss2.item():.3e})，已限制为 {loss2_clamped.item():.3e}")
            
            self.optimizer_Adam.zero_grad()
            loss.backward()
            # 添加梯度裁剪，防止梯度爆炸 - 使用更严格的裁剪
            torch.nn.utils.clip_grad_norm_(self.optimizer_Adam.param_groups[0]['params'], max_norm=0.5)
            self.optimizer_Adam.step()
            self.project_kinetic_parameters()
            
            iteration_adam.append(a)
            loss_adam.append(loss.item())
            loss1_adam.append(loss1.item())
            loss2_adam.append(loss2.item())
            
            # ========== 详细监控输出 ==========
            if verbose:
                print(f"\n【损失信息】")
                print(f"  Loss1 (表达拟合): {loss1.item():.6e}")
                print(f"  Loss2 (ODE残差): {loss2.item():.6e}")
                print(f"  Total Loss: {loss.item():.6e}")
                print(f"  固定权重比例:  0.1 * loss1 + {self.Lambda} * loss2")
                # print(f"  动态权重 λ: {lambda_dynamic:.4f}")
                # print(f"  梯度范数: loss1={grad_norm1:.3e}, loss2={grad_norm2:.3e}")
                
                # 参数变化监控
                print(f"\n【参数变化监控】")
                
                current_eta_lr = self.eta_lr().detach()
                eta_lr_change = (current_eta_lr - init_params['eta_lr']).abs().item()
                print(f"  eta_lr 变化量: {eta_lr_change:.6f} (当前值: {current_eta_lr.item():.6f})")
                
                current_d_lr = self.lr_pair_degradation().data
                d_lr_change = (current_d_lr - init_params['d_lr']).abs().mean().item()
                print(f"  d_lr 变化量: {d_lr_change:.6f} (当前均值: {current_d_lr.mean():.4f}, 范围: [{current_d_lr.min():.4f}, {current_d_lr.max():.4f}])")
                
                if hasattr(self, 'tflr_score_fn') and isinstance(self.tflr_score_fn, torch.nn.Module) and hasattr(self.tflr_score_fn, 'lambda_diff'):
                    current_lambda = self.tflr_score_fn.lambda_diff().data
                    lambda_change = (current_lambda - init_params['lambda_diff']).abs().mean().item()
                    print(f"  lambda_diff 变化量: {lambda_change:.6f} (当前均值: {current_lambda.mean():.4f}, 范围: [{current_lambda.min():.4f}, {current_lambda.max():.4f}])")
                
                V1_change = (self.V1.data - init_params['V1']).abs().mean().item()
                K1_change = (self.K1.data - init_params['K1']).abs().mean().item()
                V2_change = (self.V2.data - init_params['V2']).abs().mean().item()
                K2_change = (self.K2.data - init_params['K2']).abs().mean().item()
                beta_change = (self.beta.data - init_params['beta']).abs().mean().item()
                gamma_change = (self.gamma.data - init_params['gamma']).abs().mean().item()
                
                print(f"  V1 变化量: {V1_change:.6f}, K1 变化量: {K1_change:.6f}")
                print(f"  V2 变化量: {V2_change:.6f}, K2 变化量: {K2_change:.6f}")
                print(f"  beta 变化量: {beta_change:.6f}, gamma 变化量: {gamma_change:.6f}")
            
            a += 1
            
            if epoch % 100 == 0 and epoch > 0:
                print(f'\n--- Checkpoint at epoch {epoch} ---')
                print(f'loss1: {loss1.item():.3e}, loss2: {loss2.item():.3e}')

        plt.figure(figsize=(10, 6))
        plt.plot(iteration_adam, loss_adam, label='Total Loss', color='blue')
        plt.plot(iteration_adam, loss1_adam, label='Loss 1', color='orange')
        plt.plot(iteration_adam, loss2_adam, label='Loss 2', color='green')

        plt.xlabel('Epoch', fontsize=12)
        plt.ylabel('Loss Value', fontsize=12)
        plt.title('Training Loss Curves', fontsize=14)
        plt.legend(fontsize=10)
        plt.grid(alpha=0.3)
        plt.show()  

        return iteration_adam, loss_adam

def get_raw_velo(adata, model):
    V1 = model.V1.detach().clamp(min=0, max=5.0)
    K1 = model.K1.detach().clamp(min=1e-6, max=5.0)
    V2 = model.V2.detach()
    K2 = model.K2.detach().clamp(min=1e-6, max=10.0)
    z_dnn = model.net_z()[0]
    _, fit_t, time_weights = model._assign_latenttime_from_z(z_dnn)
    z_pred_exp = time_weights.transpose(0, 1) @ z_dnn
    dynamic_components = None
    if (
            getattr(model, "tflr_score_fn", None) is not None
            and hasattr(model.tflr_score_fn, "compute_lr_components")
            and hasattr(model, "lr_pair_degradation")):
        d_lr = model.lr_pair_degradation()
        eta_lr = model.eta_lr() if hasattr(model, "eta_lr") else None
        with torch.no_grad():
            dynamic_components = model.tflr_score_fn.compute_lr_components(
                fit_t, verbose=False, d_lr=d_lr, eta_lr=eta_lr
            )
        model.TFLR_allscore = dynamic_components["tflr"].detach()
    y_ode = model.solve_ym(fit_t)
    with torch.no_grad():
        velo_raw = model.z_velocity(z_pred_exp, y_ode)

    velo_norm = (velo_raw - velo_raw.min()) / (velo_raw.max() - velo_raw.min() + 1e-6)

    adata_copy = adata.copy()
    adata_copy.uns["velo_para"] = {}
    adata_copy.uns["velo_para"]['fit_V1'] = V1.detach().cpu().numpy()
    adata_copy.uns["velo_para"]['fit_K1'] = K1.detach().cpu().numpy()
    adata_copy.uns["velo_para"]['fit_V2'] = V2.detach().cpu().numpy()
    adata_copy.uns["velo_para"]['fit_K2'] = K2.detach().cpu().numpy()
    adata_copy.obs['fit_t'] = fit_t.detach().cpu().numpy()
    adata_copy.layers['velo_raw'] = velo_raw.detach().cpu().numpy()
    adata_copy.layers['velo_norm'] = velo_norm.detach().cpu().numpy()
    adata_copy.layers['velocity'] = adata_copy.layers['velo_raw']
    if dynamic_components is not None:
        adata_copy.obsm['state_x'] = dynamic_components['x_lr'].detach().cpu().numpy()
        adata_copy.obsm['velocity_x'] = dynamic_components['dx_dt_lr'].detach().cpu().numpy()
        adata_copy.obsm['input_u_lr'] = dynamic_components['u_lr'].detach().cpu().numpy()
        adata_copy.uns['dynamic_lr'] = {
            'enabled': True,
            'eta_lr': float(model.eta_lr().detach().cpu()),
            'd_lr': model.lr_pair_degradation().detach().cpu().numpy(),
            'source': type(model.tflr_score_fn).__name__,
        }
        if hasattr(model.tflr_score_fn, 'lambda_diff'):
            adata_copy.uns['dynamic_lr']['lambda_diff'] = (
                model.tflr_score_fn.lambda_diff().detach().cpu().numpy()
            )
            adata_copy.uns['dynamic_lr']['lambda_diff_ligands'] = np.asarray(
                getattr(model.tflr_score_fn, 'diff_ligands', []), dtype=str
            )

    return adata_copy


