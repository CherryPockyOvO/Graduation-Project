# 数据格式说明（把你的数据整理成这样即可训练）

每个场景（case）一个文件夹，例如 `data/my_sat/`：

```
data/my_sat/
├── image/            000.png 001.png ...        光学图像（RGB，8/16 bit 均可）
├── mask/             000.png 001.png ...        前景掩码（白=卫星，黑=太空），可选但强烈建议
├── cameras_sphere.npz                            光学相机，NeuS 格式
├── gt_mesh.ply                                   （可选）真值网格，世界坐标，仅用于评测
└── spl/
    ├── meta.json                                 单光子系统参数
    ├── cameras_spl.npz                           单光子“相机”（SPAD 阵列或扫描几何），NeuS 格式
    ├── hist_000.npz hist_001.npz ...             每个视角的光子计数直方图立方体
    └── points.ply                                （可选）光子点云，由 tools/hist_to_points.py 生成
```

## 1. 相机文件（光学与单光子共用同一约定）

`cameras_sphere.npz` / `cameras_spl.npz` 中，第 i 个视角有两个 4×4 矩阵：

| 键 | 含义 |
|---|---|
| `world_mat_i` | `K @ [R|t]`，世界坐标 → 像素（OpenCV 约定：x 右、y 下、z 朝前）。K 补成 4×4 |
| `scale_mat_i` | 把归一化单位球映射到世界坐标：`x_world = scale_mat @ x_norm`，即 `diag(s,s,s,1)` 加平移（球心） |

**关键：光学和单光子必须使用同一个 `scale_mat`，并且两者的位姿在同一个世界坐标系里。**
这就是“跨模态配准”在本工程中的体现。如果你的两种数据来自不同坐标系，先把单光子位姿变换到光学坐标系（或反过来）。

- 已知 K 和外参（例如 VGGT 输出的 `extrinsic`/`intrinsic`）：用 `tools/cameras_from_extrinsics.py` 生成。
- 单光子相机用 `--scale_mat_from data/my_sat/cameras_sphere.npz` 复用光学的 scale_mat。

## 2. 单光子数据

### `spl/meta.json`
```json
{
  "bin_width": 0.02,     // 每个时间 bin 对应的距离（米）= c * Δt / 2，例如 Δt = 133 ps → 0.02 m
  "irf_sigma": 0.03      // 系统冲激响应（激光脉宽+时间抖动）的高斯标准差，同样换算成米
}
```
其它字段（分辨率、视角数等）只做记录，程序不依赖。

### `spl/hist_XXX.npz`
| 键 | 形状 | 含义 |
|---|---|---|
| `hist` | `[H, W, K]` uint16/float | 每个像素在每个距离 bin 的光子计数（多脉冲累计） |
| `t0` | 标量 | 第 0 个 bin **左边沿**对应的距离（米，传感器到目标的单程距离） |

- 像素 (x, y) 的射线方向由 `cameras_spl.npz` 的 K、位姿决定，与光学图像完全一样。
- 扫描式单光子雷达（单像素 + 振镜）也可以用：把扫描网格当作一个“虚拟针孔相机”，每个扫描点就是一个像素。
- 如果你手上只有光子点云（时间戳已转换成 3D 点），可以只放 `points.ply` 并使用 `confs/sat_fusion_points.yaml`。
- 假设低通量、无堆积（pile-up）。若实测数据有明显堆积，先做 Coates 校正再存成 `hist`。

## 3. 没有实测单光子数据时：从三维模型仿真

`tools/simulate_spl.py` 可以从任意网格（CAD 模型、VGGT/COLMAP 重建的网格、公开 LiDAR 点云重建出的网格）
在与光学相同的坐标系下生成配对的单光子直方图：

```bash
python tools/simulate_spl.py --mesh data/my_sat/gt_mesh.ply --out data/my_sat/spl \
    --scale_mat_from data/my_sat/cameras_sphere.npz \
    --n_views 16 --res 64 --distance 60 \
    --bin_width 0.02 --irf_sigma 0.03 --signal_photons 20 --bg_per_bin 0.01
```

可调参数对应论文实验中的“光子数 / 信背比（SBR）/ 分辨率 / 视角数”消融：
- `--signal_photons`：每像素期望信号光子数（低光子：1~5；中：10~50）
- `--bg_per_bin`：每 bin 背景计数（太阳背景+暗计数），SBR ≈ signal_photons / (bg_per_bin × gate_bins)
- `--res`：SPAD 阵列分辨率；`--ss`：每像素子射线数（模拟光斑足迹、边缘混合像素）
- 反射率：默认取网格颜色灰度，或 `--rho 0.5` 常数，或 `--face_rho xxx.npy` 每面反射率
