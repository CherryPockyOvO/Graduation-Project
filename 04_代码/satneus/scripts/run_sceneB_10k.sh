#!/usr/bin/env bash
# 场景 B（强逆光）全部实验，1 万步，并行运行（复现 B1~B9，并附加计划中的 B10：融合不用掩码）。
# 先生成数据：python tools/make_synthetic_satellite.py --out data/toy_sat_backlit --lighting backlit
# 用法（在 satneus 目录下，先 conda activate satneus）：
#   bash scripts/run_sceneB_10k.sh                      # 输出到 exp/sceneB_backlit_rerun/，不覆盖已有结果
#   SEED=1 bash scripts/run_sceneB_10k.sh               # 固定随机种子
cd "$(dirname "$0")/.."
CASE=toy_sat_backlit
OUT=${OUT:-./exp/sceneB_backlit_rerun}
mkdir -p $OUT/logs
S0="train.end_iter=10000 train.warm_up_end=2500"
S="$S0 train.spl_start_iter=1000 train.spl_ramp_iters=4000"
FIX="spl.eta_init=20 spl.learn_eta=false"
MAIN="$S $FIX train.loss_weights.normal_smooth=0.1 train.mask_mode=positive_only"
FS="train.loss_weights.spl_free_space=1.0"
DECAY="train.normal_smooth_final=0.01 train.normal_smooth_decay_start=5000"
SEEDARG=${SEED:+general.seed=$SEED}

run () {  # $1=名字 $2=配置 其余=覆盖参数
  name=$1; conf=$2; shift 2
  nohup python exp_runner.py --conf confs/$conf --case $CASE \
      --set "$@" $SEEDARG general.base_exp_dir=$OUT/$name > $OUT/logs/$name.txt 2>&1 &
  echo "started $name (pid $!)"
}

run B1_optical                      sat_optical.yaml   $S0
run B2_optical_posmask              sat_optical.yaml   $S0 train.mask_mode=positive_only
run B3_spl_only                     sat_spl.yaml       $S0
run B4_fusion_smooth002             sat_fusion_v2.yaml $S $FIX
run B5_fusion_smooth01              sat_fusion_v2.yaml $S $FIX train.loss_weights.normal_smooth=0.1
run B6_fusion_posmask               sat_fusion_v2.yaml $MAIN
run B7_fusion_freespace             sat_fusion_v2.yaml $MAIN $FS
run B8_fusion_smoothdecay           sat_fusion_v2.yaml $MAIN $DECAY
run B9_fusion_freespace_smoothdecay sat_fusion_v2.yaml $MAIN $FS $DECAY
run B10_fusion_freespace_nomask     sat_fusion_v2.yaml $S $FIX train.loss_weights.normal_smooth=0.1 train.mask_mode=none $FS
wait
echo "all done"
