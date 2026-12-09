# DLRvelo

DLRvelo 面向空间转录组数据，结合配体–受体通信、TF–TG 调控与动力学建模，估计 RNA velocity 并分析细胞间通信的动态特征。项目包含主模型示例、模拟实验及真实数据分析代码。

## 项目结构

```text
main/                   主模型、训练示例与机制可视化
analysis/
  simulation/           Fan / Spiral 模拟实验与先验网络扰动
  matlab/               模拟数据生成
  cortex/               Mouse Cortex 分析
  embryo/               EmbryoTrunk 分析
  prostate/             HumanProstate 分析
  models*/              基线及消融模型
resources/              先验数据库与共享 R 函数
requirements.txt        Python 依赖
```

## 依赖

- Python 3.10；依赖见 `requirements.txt`。
- MATLAB：用于生成模拟数据。

Python 依赖可通过 `pip install -r requirements.txt` 安装。GPU 运行需配置兼容的 PyTorch / CUDA 环境。

## 数据准备

项目附带所需先验数据库，原始数据与训练结果需另行准备。主模型预处理输入放在 `main/data/processed/`，包括：

- 表达矩阵：`raw_expression_mtx.csv`、`imputation_expression_mtx.csv`。
- 细胞注释与空间坐标：`cell_meta.csv`、`cell_location.csv`。
- 候选基因列表：`TGs_list.json`、`Ligs_list.json`、`Recs_list.json`。

表达矩阵采用 cell × gene 格式，各输入文件的细胞顺序应保持一致。

## 使用

### 主模型

入口为 `main/run_CCCvelo.ipynb`，包含网络构建、模型训练、速度估计和机制可视化。原始 Cortex 数据可先通过 `main/0_preprocess_data.ipynb` 和 `main/1_select_LRTG.R` 处理。

### 模拟实验

在 `analysis/simulation/` 中运行 MATLAB 的 `generate_Fan_data`、`generate_Spiral_data`，再执行对应的 R 预处理脚本。训练与汇总入口为：

```shell
python analysis/simulation/run_all.py
```

模拟比较包含 static、nonlinear 和 dynamic 三个分支；先验网络扰动入口为 `analysis/simulation/run_network_perturbation.py`。批量运行会覆盖对应数据集的已有模拟结果。

### 真实数据分析

Cortex、EmbryoTrunk 和 HumanProstate 的脚本分别位于 `analysis/cortex/`、`analysis/embryo/` 和 `analysis/prostate/`，按文件编号 `0 → 1 → 2 → 3` 执行。

这些入口默认运行 CCCvelo 基线。完整动态 LR 模型示例使用主 Notebook；仅将 `CCCVELO_MODEL_PACKAGE` 设为 `models_dynamic` 不会自动启用动态 LR 打分。

## 参数与输出

运行前请按数据调整输入位置、接收细胞类型、空间筛选、尺度及训练参数。显式随机种子默认设为 `10`，设置处标有需要自行替换的备注。

主模型结果保存在 `main/results/`；模拟结果保存在 `simulationData/`；真实数据分析结果默认保存在各数据集目录的 `results/`。输出包括训练模型、速度估计、网络分析、评价表格和可视化结果。
