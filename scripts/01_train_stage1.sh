#!/usr/bin/env bash
set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PYTHON="${PYTHON:-python}"
DATA="${DATA:-$HERE/training_data/stage1_qm9/stage1_qm9_downsampled_v2_with_poolA_clean.txt}"
OUT="${OUT:-$HERE/output/stage1_pretrain}"
DRY_RUN="${DRY_RUN:-0}"

# Keep the existence check, directory creation, trainer argument, and final
# verification on the same path. Relative OUT values are anchored to the
# package root, matching src/train/trainer.py's output-path semantics.
case "$OUT" in
  /*) ;;
  *) OUT="$HERE/$OUT" ;;
esac

if [ ! -f "$DATA" ]; then echo "[错误] 找不到数据: $DATA"; exit 1; fi
if [ -e "$OUT/best_model.pt" ]; then
  echo "[提示] $OUT/best_model.pt 已存在（本包已随附 Stage-1 权重）。"
  echo "       复现 Stage-2/3 不需要重训 Stage-1，可直接执行："
  echo "         SOURCE=irc bash scripts/02_finetune.sh --stage 2"
  echo "       若确实要重训 Stage-1，请用 OUT= 指定另一个输出目录，例如："
  echo "         OUT=$HERE/output/stage1_pretrain_rerun bash scripts/01_train_stage1.sh"
  exit 1
fi

CMD=(
  "$PYTHON" src/train/run_stage.py --stage 1
  --data_path "$DATA"
  --model_type transformer
  --embedding_dim 128 --hidden_dim 256 --num_layers 4 --num_heads 4 --max_length 150
# 与 output/stage1_pretrain/ 中的权重一致：跑满 200 轮，关闭早停
  --epochs 200 --patience 0 --batch_size 64
  --learning_rate 5e-4 --weight_decay 1e-3 --l2_lambda 1e-4
  --dropout 0.20 --label_smoothing 0.03 --val_ratio 0.05 --augment 3
  --freeze_backbone_epochs 0
  --seed 42 --num_workers 0 --deterministic --no_mixup
  --training_stage stage1_general_pretrain
  --output_dir "$OUT"
)

echo "== Stage-1 =="
echo "data : $DATA"
echo "out  : $OUT"
echo "cd $HERE && ${CMD[*]}"
[ "$DRY_RUN" = "1" ] && exit 0

mkdir -p "$OUT"
cd "$HERE"
"${CMD[@]}"

if [ ! -f "$OUT/best_model.pt" ]; then
  echo "[错误] 训练结束但未在指定目录找到模型: $OUT/best_model.pt"
  exit 1
fi

echo
echo "完成。产物: $OUT/best_model.pt"
