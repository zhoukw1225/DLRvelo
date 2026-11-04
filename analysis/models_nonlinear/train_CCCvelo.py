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

        self._init_weights()

    def _init_weights(self):
        for module in self.layers:
            if isinstance(module, torch.nn.Linear):
                torch.nn.init.xavier_uniform_(module.weight)
                if module.bias is not None:
                    torch.nn.init.zeros_(module.bias)

    def forward(self, x):
        out = self.layers(x)
        return out

class SpatialVelocity():
    def __init__(self, TGs_expr, TFs_expr, TFLR_allscore, TGTF_regulate, iroot, layers, lr, Lambda, tflr_score_fn=None):
        if tflr_score_fn is not None:
            raise ValueError("models_nonlinear does not accept a dynamic LR scorer")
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

        self.V1 = torch.empty((self.N_TFs, self.N_LRs), dtype=torch.float32).uniform_(0, 1).float().requires_grad_(True).to(device)
        self.K1 = torch.empty((self.N_TFs, self.N_LRs), dtype=torch.float32).uniform_(0, 1).float().requires_grad_(True).to(device)
        self.V2 = torch.empty((self.N_TGs, self.N_TFs), dtype=torch.float32).uniform_(0, 1).float().requires_grad_(True).to(device)
        self.K2 = torch.empty((self.N_TGs, self.N_TFs), dtype=torch.float32).uniform_(0, 1).float().requires_grad_(True).to(device)
        self.gamma = torch.empty((self.N_TGs), dtype=torch.float32).uniform_(0, 2).float().requires_grad_(True).to(device)
        self.beta = torch.empty((self.N_TFs), dtype=torch.float32).uniform_(0, 2).float().requires_grad_(True).to(device)

        # One global learnable Hill exponent shared by every TF-LR edge.  The
        # bounded sigmoid parameterization keeps p strictly positive, contains
        # the original static model at p=1, and contains the former fixed
        # nonlinear model at the upper bound p=2.
        self.hill_p_min = 0.5
        self.hill_p_max = 2.0
        self.hill_eps = 1e-6
        initial_p = 1.0
        initial_fraction = (initial_p - self.hill_p_min) / (self.hill_p_max - self.hill_p_min)
        initial_raw_p = np.log(initial_fraction / (1.0 - initial_fraction))
        self.raw_hill_p = torch.full(
            (),
            float(initial_raw_p),
            dtype=torch.float32,
            device=device,
        )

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
        self.raw_hill_p = torch.nn.Parameter(self.raw_hill_p)
        # deep neural networks
        self.dnn = DNN(layers).to(device)
        # self.dnn.register_parameter('V1', self.V1)
        # self.dnn.register_parameter('K1', self.K1)
        # self.dnn.register_parameter('V2', self.V2)
        # self.dnn.register_parameter('K2', self.K2)

        # self.optimizer_Adam = torch.optim.Adam(self.dnn.parameters(), lr=lr)
        
        # self.dnn.register_parameter('gamma', self.gamma)
        # self.dnn.register_parameter('beta', self.beta)

        opt_params = list(self.dnn.parameters()) + [
            self.V1,
            self.K1,
            self.V2,
            self.K2,
            self.gamma,
            self.beta,
            self.raw_hill_p,
        ]
        self.optimizer_Adam = torch.optim.Adam(opt_params, lr=lr)

        self.iter = 0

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

    def hill_exponent(self):
        """Return the bounded global Hill exponent shared by all TF-LR edges.

        Models saved before the learnable-exponent change do not contain
        ``raw_hill_p``; treating those objects as p=2 preserves their original
        fixed second-order behavior when they are loaded for plotting.
        """
        if not hasattr(self, "raw_hill_p"):
            return torch.tensor(2.0, dtype=self.V1.dtype, device=self.V1.device)
        p_min = float(getattr(self, "hill_p_min", 0.5))
        p_max = float(getattr(self, "hill_p_max", 2.0))
        return p_min + (p_max - p_min) * torch.sigmoid(self.raw_hill_p)

    def _hill_response(self, V, K, x, p=None):
        """Stable generalized Hill response V*x^p/(K^p+x^p)."""
        if p is None:
            p = self.hill_exponent()
        eps = float(getattr(self, "hill_eps", 1e-6))
        x_safe = x.clamp_min(eps)
        k_safe = K.clamp_min(eps)
        log_ratio = p * (torch.log(x_safe) - torch.log(k_safe))
        response = V * torch.sigmoid(log_ratio)
        return torch.where(x > 0, response, torch.zeros_like(response))

    def lr_tf_response_derivative(self, V, K, x):
        """Derivative of the learnable-exponent Hill response with respect to x."""
        eps = float(getattr(self, "hill_eps", 1e-6))
        p = self.hill_exponent().to(device=x.device, dtype=x.dtype)
        x_safe = x.clamp_min(eps)
        k_safe = K.clamp_min(eps)
        fraction = torch.sigmoid(p * (torch.log(x_safe) - torch.log(k_safe)))
        derivative = V * p * fraction * (1.0 - fraction) / x_safe
        return torch.where(x > 0, derivative, torch.zeros_like(derivative))

    def calculate_initial_y0(self):
        V1 = self.V1
        K1 = self.K1
        iroot = self.iroot
        TFLR_allscore = self.TFLR_allscore
        TFs_expr = self.TFs_expr

        x0 = TFLR_allscore[iroot, :, :]
        Y0 = TFs_expr[iroot, :]
        zero_y = torch.zeros(self.N_TFs, self.N_LRs, device=device)
        V1_ = torch.where(x0 > 0, V1, zero_y)
        K1_ = torch.where(x0 > 0, K1, zero_y)
        y0 = torch.sum(self._hill_response(V1_, K1_, x0), dim=1) * Y0
        return y0

    def y_velocity(self, y_ode, tflr_state=None):
        if tflr_state is None:
            tflr_state = self.TFLR_allscore
        V1 = self.V1.detach()
        K1 = self.K1.detach()
        beta = self.beta.detach()
        production_y = torch.sum(
            self._hill_response(
                V1.unsqueeze(0),
                K1.unsqueeze(0),
                tflr_state,
                p=self.hill_exponent().detach(),
            ),
            dim=2,
        )
        production_y = production_y * self.TFs_expr
        return production_y - beta.unsqueeze(0) * y_ode

    def z_velocity_from_y_delta(self, y_delta):
        regulate = self.regulate
        zero_z = torch.zeros_like(self.V2)
        V2_ = torch.where(regulate == 1, self.V2, zero_z)
        K2_ = torch.where(regulate == 1, self.K2, zero_z)
        tmp1 = V2_.unsqueeze(0) * y_delta.unsqueeze(1)
        tmp2 = K2_.unsqueeze(0) + y_delta.unsqueeze(1) + 1e-12
        return torch.sum(tmp1 / tmp2, dim=2)

    def z_velocity(self, z_expression, y_delta):
        production = self.z_velocity_from_y_delta(y_delta)
        return production - self.gamma * z_expression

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
        
        tmp1 = torch.sum(self._hill_response(V1_, K1_, x_i), dim=1) * Y_i
        tmp2 = tmp1 * torch.exp(beta * t_i)
        y_i = (((y0 + tmp2) * t_i) / 2 + y0) * torch.exp(-beta * t_i)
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

        if verbose:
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
        f = dz_dt_pred - dz_dt_ode

        if verbose:
            print(f"\n【ODE残差分析】")
            print(f"  dz_dt_pred (DNN导数) 范围: [{dz_dt_pred.min().item():.4e}, {dz_dt_pred.max().item():.4e}]")
            print(f"  dz_dt_ode (ODE预测) 范围: [{dz_dt_ode.min().item():.4e}, {dz_dt_ode.max().item():.4e}]")
            print(f"  残差 f 范围: [{f.min().item():.4e}, {f.max().item():.4e}]")
            print(f"  残差 f 均值: {f.mean().item():.4e}, 标准差: {f.std().item():.4e}")
            print(f"  生产项 tmp3 范围: [{tmp3.min().item():.4e}, {tmp3.max().item():.4e}]")
            print(f"  降解项 gamma*z 范围: [{(self.gamma * z_pred_exp).min().item():.4e}, {(self.gamma * z_pred_exp).max().item():.4e}]")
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
            tmp1 = self.V2 * ym_
            tmp2 = self.K2 + ym_ + 1e-12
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

        for epoch in range(nIter):
            self.iter = epoch
            z_pred, f_pred = self.net_f2()
            loss1 = torch.mean((self.TGs_expr - z_pred) ** 2)
            loss2 = torch.mean(f_pred ** 2)
            loss = 0.1 * torch.mean((self.TGs_expr - z_pred) ** 2) + self.Lambda * torch.mean(f_pred ** 2) # for cortex and prostate
            # loss = torch.mean((self.TGs_expr - z_pred) ** 2) + self.Lambda * torch.mean(f_pred ** 2) # for slide-seqv2 trunk
            self.optimizer_Adam.zero_grad()
            loss.backward()
            self.optimizer_Adam.step()
            # K is a half-saturation constant and must remain positive when
            # raised to a non-integer exponent.
            with torch.no_grad():
                self.K1.clamp_(min=float(getattr(self, "hill_eps", 1e-6)))
            
            iteration_adam.append(a)
            loss_adam.append(loss.item())
            loss1_adam.append(loss1.item())
            loss2_adam.append(loss2.item())
            a += 1
            
            if epoch % 100 == 0:
                print(f'loss1: {loss1.item():.3e}, loss2: {loss2.item():.3e}')
                print(f'It: {epoch}, Loss: {loss.item():.3e}')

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
    V1 = model.V1.detach()
    K1 = model.K1.detach()
    V2 = model.V2.detach()
    K2 = model.K2.detach()
    z_dnn = model.net_z()[0]
    _, fit_t, time_weights = model._assign_latenttime_from_z(z_dnn)
    z_pred_exp = time_weights.transpose(0, 1) @ z_dnn
    y_ode = model.solve_ym(fit_t)
    with torch.no_grad():
        velo_raw = model.z_velocity(z_pred_exp, y_ode)

    velo_norm = (velo_raw - velo_raw.min()) / (velo_raw.max() - velo_raw.min() + 1e-6)

    adata_copy = adata.copy()
    adata_copy.uns["velo_para"] = {}
    adata_copy.uns["velo_para"]['fit_V1'] = V1.detach().cpu().numpy()
    adata_copy.uns["velo_para"]['fit_K1'] = K1.detach().cpu().numpy()
    adata_copy.uns["velo_para"]['fit_hill_p'] = model.hill_exponent().detach().cpu().numpy()
    adata_copy.uns["velo_para"]['fit_V2'] = V2.detach().cpu().numpy()
    adata_copy.uns["velo_para"]['fit_K2'] = K2.detach().cpu().numpy()
    adata_copy.obs['fit_t'] = fit_t.detach().cpu().numpy()
    adata_copy.layers['velo_raw'] = velo_raw.detach().cpu().numpy()
    adata_copy.layers['velo_norm'] = velo_norm.detach().cpu().numpy()
    adata_copy.layers['velocity'] = adata_copy.layers['velo_raw']
    return adata_copy


