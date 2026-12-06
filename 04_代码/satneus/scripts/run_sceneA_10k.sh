#!/usr/bin/env bash
# 场景 A（正常光照）按与场景 B 相同的 1 万步设置运行，6 组并行（尚未运行，计划中）。
# 用法（在 satneus 目录下，先 conda activate satneus）：  bash scripts/run_sceneA_10k.sh
# 输出：exp/sceneA_normal_10k/<编号_方法>/ ；日志：exp/sceneA_normal_10k/logs/
cd "$(dirname "$0")/.."
CASE=toy_sat
OUT=${OUT:-./exp/sceneA_normal_10k}
mkdir -p $OUT/logs
S0="train.end_iter=10000 train.warm_up_end=2500"
S="$S0 train.spl_start_iter=1000 train.spl_ramp_iters=4000"
FIX="spl.eta_init=20 spl.learn_eta=false"
MAIN="$S $FIX train.loss_weights.normal_smooth=0.1 train.mask_mode=positive_only"

run () {  # $1=名字 $2=配置 其余=覆盖参数
  name=$1; conf=$2; shift 2
  nohup python exp_runner.py --conf confs/$conf --case $CASE \
      --set "$@" general.base_exp_dir=$OUT/$name > $OUT/logs/$name.txt 2>&1 &
  echo "started $name (pid $!)"
}

run A2_optical          sat_optical.yaml   $S0
run A3_fusion_v1        sat_fusion.yaml    $S0
run A4_fusion_v2        sat_fusion_v2.yaml $S
run A5_fusion_v2_fixeta sat_fusion_v2.yaml $S $FIX
run A6_fusion_posmask   sat_fusion_v2.yaml $MAIN                                   # 与 B6 同配置
run A7_fusion_freespace sat_fusion_v2.yaml $MAIN train.loss_weights.spl_free_space=1.0   # 与 B7 同配置
wait
echo "all done"
