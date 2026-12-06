# 实验结果汇总（截至 2026-12-06）

- `tables_body.tex`：三张表（场景 A 消融、场景 B 消融、全部指标），论文可直接 `\input`（第 1 周周志 `06_周志/第01周_2026-11-30至12-06/` 中有一份副本）
- `metrics.json`：全部几何指标（Acc/Comp/CD 单位 cm；B6-L_10k…50k 为延长训练；B6_fs / B6_decay / B6_fs_decay 对应 B7 / B8 / B9）
- `figures/`：对比图

训练输出（checkpoint、网格、验证图）体积较大，只保存在本地，未上传仓库。

| 编号 | 方法 | 本地结果文件夹 |
|---|---|---|
| A1 | 传统匹配滤波点云 | data/toy_sat/spl/points.ply（`tools/hist_to_points.py` 生成） |
| A2 | 仅光学（NeuS） | exp/sceneA_normal/A2_optical |
| A3 | 融合 v1 | exp/sceneA_normal/A3_fusion_v1 |
| A4 | 融合 v2（η 可学习） | exp/sceneA_normal/A4_fusion_v2 |
| A5 | 融合 v2 + 固定 η | exp/sceneA_normal/A5_fusion_v2_fixeta |
| B1 | 仅光学，完整掩码 | exp/sceneB_backlit/B1_optical |
| B2 | 仅光学，掩码仅正样本 | exp/sceneB_backlit/B2_optical_posmask |
| B3 | 仅单光子 | exp/sceneB_backlit/B3_spl_only |
| B4 | 融合，平滑 0.02，完整掩码 | exp/sceneB_backlit/B4_fusion_smooth002 |
| B5 | 融合，平滑 0.1，完整掩码 | exp/sceneB_backlit/B5_fusion_smooth01 |
| B6 | 融合，平滑 0.1，掩码仅正样本 | exp/sceneB_backlit/B6_fusion_posmask |
| B6-L | 同 B6，训练 5 万步 | exp/sceneB_backlit/B6L_fusion_posmask_50k |
| B7 | B6 + 单光子空区约束 | exp/sceneB_backlit/B7_fusion_freespace |
| B8 | B6 + 平滑衰减 | exp/sceneB_backlit/B8_fusion_smoothdecay |
| B9 | B6 + 空区约束 + 平滑衰减 | exp/sceneB_backlit/B9_fusion_freespace_smoothdecay |
