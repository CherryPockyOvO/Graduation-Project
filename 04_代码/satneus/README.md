# SatNeuS：基于神经隐式曲面的光学–单光子雷达跨模态卫星三维重建

本科毕业设计工程。以 **NeuS**（Wang et al., NeurIPS 2021）为骨架，增加了**单光子激光雷达（SPL）瞬态直方图的可微渲染分支**，
用同一个 SDF 同时解释光学图像和单光子计数，从而得到卫星的三维网格。

> 现在只缺你的训练数据。工程自带一个**合成卫星**生成器，可以先跑通全流程（见“快速开始”）。

---

## 1. 方法概述

同一个几何场（SDF 网络 `f(x)`）被两个“渲染器”约束：

**光学分支（NeuS 原样）**
沿像素射线采样点 `x_i`，由 SDF 计算 NeuS 不透明度 `α_i` 和权重 `w_i = T_i α_i`，
颜色 `Ĉ = Σ w_i c(x_i, n_i, v)`，损失 `L_rgb = |Ĉ − C|₁`，外加掩码 BCE 和 Eikonal 正则。

**单光子分支（新增）**
单光子雷达的每个像素记录的是光子到达时间直方图 `h_k`（k 为距离 bin）。在低通量下：

```
λ_k = η · Σ_i  w_i · ρ(x_i) · cosθ_i · P_ik  +  b_v          h_k ~ Poisson(λ_k)
```

- `w_i`：与光学分支**同一套** NeuS 权重（几何共享 → 跨模态融合的关键）
- `ρ(x)`：激光波长下的反射率（新增 `ReflectivityNetwork`）
- `cosθ_i`：单站（收发同置）激光的入射角余弦，由 SDF 法向得到
- `P_ik`：系统冲激响应（高斯 IRF，宽度 σ_irf）落在第 k 个 bin 内的概率（误差函数闭式积分，可微）
- `η`：全局光子预算（可学习），`b_v`：每个视角的背景计数（可学习，按数据自动初始化）

损失为泊松偏差（Poisson deviance，等价于泊松负对数似然）：`L_spl = 2Σ[h log(h/λ) − (h − λ)] / N_photons`。

总损失：`L = L_rgb + λ_mask L_mask + λ_spl L_spl + λ_eik L_eik`

设计要点（可写进论文）：
- 单光子直方图直接进入损失，**不需要先做峰值检测/点云化**，在极少光子、强背景时比“先出点云再融合”更鲁棒；
- 训练时在像素内随机抖动射线（光斑足迹），期望意义下建模边缘处的多回波/混合像素；
- 采样区间宽度并入 IRF 方差（`σ² + Δz²/12`），粗采样时距离直方图依然平滑可导；
- 两种模态只通过共享的 `scale_mat` 和世界坐标系耦合，便于替换任何一种数据源。

## 2. 目录结构

```
exp_runner.py                训练 / 验证 / 提取网格 入口
models/
  fields.py                  SDF 网络、颜色网络（可选逐图外观编码）、反射率网络、方差、传感器参数
  renderer.py                NeuS 体渲染（太空背景，无 NeRF++ 背景网络）
  transient.py               单光子瞬态直方图可微渲染 + 泊松偏差
  dataset.py                 光学数据集 / 单光子直方图数据集 / 光子点云数据集
  mesh.py                    Marching Cubes 网格提取
confs/
  sat_optical.yaml           基线：仅光学（原版 NeuS）
  sat_spl.yaml               消融：仅单光子
  sat_fusion.yaml            融合 v1（λ_spl=0.5，无损失调度、无平滑，作消融对照）
  sat_fusion_v2.yaml         融合 v2（主方法）：损失调度 + 法向平滑 + 可选固定 η / 掩码仅正样本 / 单光子空区约束 / 平滑衰减
tools/
  make_synthetic_satellite.py  生成合成卫星（光学图像+掩码+相机+单光子直方图+真值网格）；--lighting backlit 生成强逆光场景
  simulate_spl.py              从任意网格仿真配对的单光子数据（后续造数据主要用它）
  hist_to_points.py            传统方法：匹配滤波 + 阈值 → 光子点云（对比基线）
  cameras_from_extrinsics.py   由 K/外参（如 VGGT 输出）生成 NeuS 相机文件
  eval_mesh.py                 Chamfer 距离 / 精度 / 完整度 / F-score
  raycast.py                   仿真用的光线求交（装了 embreex 会自动加速）
scripts/
  run_sceneA_10k.sh          场景 A（正常光照）全部实验，1 万步
  run_sceneB_10k.sh          场景 B（强逆光）全部实验，1 万步
data/                        数据（data/README.md 是数据格式说明）
exp/                         训练输出，按场景和实验编号组织：exp/sceneA_normal/A2_optical … exp/sceneB_backlit/B9_…
                             每组含 checkpoints/（只保留最后一个）validations/ meshes/ logs/ recording/
results/                     论文用表格（LaTeX）、指标 metrics.json、对比图
（周志不在本目录，见仓库根目录 06_周志/）
```

主方法（当前最好结果 B7：B6 配置 + 单光子空区约束）对应的命令参数：

```bash
python exp_runner.py --conf confs/sat_fusion_v2.yaml --case <数据名> --set \
    train.end_iter=10000 train.warm_up_end=2500 train.spl_start_iter=1000 train.spl_ramp_iters=4000 \
    spl.eta_init=20 spl.learn_eta=false train.loss_weights.normal_smooth=0.1 train.mask_mode=positive_only \
    train.loss_weights.spl_free_space=1.0
```

`train.mask_mode` 可选 `bce`（完整使用掩码）/ `positive_only`（只信“这里有物体”）/ `none`（不用掩码；没有 mask/ 文件夹时自动切换）。

其他常用开关：
- `train.loss_weights.spl_free_space`：单光子空区（视线）约束权重，>0 时开启；要求每条有回波的光线在第一个回波之前为空。`train.free_space_margin` 为余量（单位：IRF 标准差，另加 1 个 bin）。
- `train.normal_smooth_final` / `train.normal_smooth_decay_start`：法向平滑权重从某一步开始线性衰减到给定值。
- `general.seed`：固定随机种子，用于复现或多种子重复实验。

## 3. 环境（WSL + miniconda）

在 WSL 里：

```bash
cd <仓库路径>/04_代码/satneus
nvidia-smi                      # 先确认 WSL 能看到显卡
bash setup_wsl.sh               # 新建 conda 环境 satneus 并安装依赖
# 或者装进已有环境：bash setup_wsl.sh 你的环境名
conda activate satneus
```

如果你的驱动/CUDA 版本不同，注意 RTX 50 系列（如 5090，sm_120）必须用 `cu128` 的 PyTorch（torch ≥ 2.7），`setup_wsl.sh` 默认已是 cu128。

> 小提示：代码放在 `/mnt/c/...` 下可以直接跑；数据一次性读入内存，所以跨文件系统的 IO 影响不大。
> 若训练很多次，可把整个文件夹复制到 WSL 自己的家目录（如 `~/satneus`）里速度更稳。

## 4. 快速开始（合成卫星）

```bash
# 1) 生成合成数据（48 张 256² 光学图像 + 16 个视角 64² 单光子直方图）
python tools/make_synthetic_satellite.py --out data/toy_sat

# 2) 训练主方法（光学+单光子）
python exp_runner.py --conf confs/sat_fusion_v2.yaml --case toy_sat

# 3) 用最新 checkpoint 提取高分辨率网格（世界坐标）
python exp_runner.py --conf confs/sat_fusion_v2.yaml --case toy_sat --mode validate_mesh --is_continue --mcube_res 512

# 4) 评测
python tools/eval_mesh.py --pred exp/toy_sat/fusion_v2/meshes/<最新>_world.ply --gt data/toy_sat/gt_mesh.ply   # 默认输出目录见配置 general.base_exp_dir

# 一键跑完论文中的两组场景实验（各 1 万步，并行）：
python tools/make_synthetic_satellite.py --out data/toy_sat_backlit --lighting backlit
bash scripts/run_sceneA_10k.sh
bash scripts/run_sceneB_10k.sh
```

训练过程查看：`tensorboard --logdir exp`；每组实验的 `validations/` 中：
- `*_opt_*.png`：渲染图 | 真值图 | 法向图
- `*_spl_*.png`：网络深度 | 直方图峰值深度（传统） | 激光反射率

常用覆盖参数（无需改 yaml）：

```bash
python exp_runner.py --conf confs/sat_fusion_v2.yaml --case toy_sat \
    --set train.end_iter=100000 train.loss_weights.spl=1.0 train.batch_size=1024
```

显存不够：减小 `train.batch_size` / `train.spl_batch_size`，或 `dataset.store_on_gpu=false`。
一块 8–12 GB 显卡用默认配置即可；完整 20 万步大约需要数小时，做实验可先用 5 万步。

## 5. 用你自己的数据

1. 按 `data/README.md` 整理光学图像、掩码和相机（VGGT 的外参可用 `tools/cameras_from_extrinsics.py` 转换）；
2. 单光子数据：
   - 有实测/公开的直方图 → 按格式存成 `spl/hist_XXX.npz` + `meta.json` + `cameras_spl.npz`；
   - 只有网格或 LiDAR 点云 → 先得到网格，再用 `tools/simulate_spl.py --scale_mat_from ...` 仿真配对数据；
3. `python exp_runner.py --conf confs/sat_fusion_v2.yaml --case my_sat`。

真实光学图像中如果每张图的太阳照射方向不同，把 `model.rendering_network.appearance_dim` 设为 8~16，
为每张图学习一个外观编码，避免光照变化被错当成几何。

## 6. 论文实验建议

| 实验 | 做法 |
|---|---|
| 主对比 | 传统点云（`hist_to_points`）、仅光学、仅单光子、点云融合、直方图融合（本文） |
| 光子数 | `simulate_spl.py --signal_photons 1 / 3 / 10 / 30` |
| 信背比 | `--bg_per_bin 0.001 / 0.01 / 0.05` |
| 视角稀疏 | 光学图像张数 8 / 16 / 48；单光子视角 4 / 8 / 16 |
| 损失权重 | `train.loss_weights.spl` = 0.1 / 0.5 / 1 / 2 |
| 指标 | Chamfer、F-score（`eval_mesh.py`），新视角 PSNR，单光子深度误差 |

## 7. 参考

- Wang et al. *NeuS: Learning Neural Implicit Surfaces by Volume Rendering for Multi-view Reconstruction.* NeurIPS 2021.（本工程的渲染器/网络结构沿用其公开实现的设计，MIT License）
- Malik et al. *Transient Neural Radiance Fields for Lidar View Synthesis and 3D Reconstruction.* NeurIPS 2023.（瞬态渲染思路）
- Rapp & Goyal. *A Few Photons Among Many: Unmixing Signal and Noise for Photon-Efficient Active Imaging.* IEEE TCI 2017.（单光子成像背景）
