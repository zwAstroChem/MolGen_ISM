#!/usr/bin/env bash
set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PYTHON="${PYTHON:-python}"
SOURCE="${SOURCE:-irc}"
NUM="${NUM:-1200000}"
# 采样并行批次：只影响吞吐与 RNG 流的交错顺序，不改变每个序列的采样分布。
# 实测 256→1024 吞吐约翻倍；2048 反而变慢。默认 1024。
PB="${PB:-1024}"
# 采样器：fast=向量化实现（逐序列采样分布与默认实现一致，吞吐约 4 倍；随机数交错顺序
# 不同，因此生成的具体分子与默认实现不是逐位相同）；默认=逐行实现。
SAMPLER="${SAMPLER:-fast}"
DRY_RUN="${DRY_RUN:-0}"
FAST_FLAG=""
if [ "$SAMPLER" = "fast" ]; then FAST_FLAG="--fast_sampler"; fi
DEVICE="${DEVICE:-cuda}"

case "$SOURCE" in
  irc)  DATA="$HERE/training_data/stage3_targets/IRC_Detected.txt" ;;
  tmc1) DATA="$HERE/training_data/stage3_targets/TMC_1.txt" ;;
  l483) DATA="$HERE/training_data/stage3_targets/L483.txt" ;;
  *)    echo "[错误] SOURCE 只支持 irc / tmc1 / l483"; exit 1 ;;
esac

CKPT="${CKPT:-$HERE/output/stage3_$SOURCE/best_model.pt}"
OUT_DIR="${OUT_DIR:-$HERE/output/generated_${NUM}_$SOURCE}"
OUT_NAME="${OUT_NAME:-generated_${NUM}_stage2_to_stage3.csv}"
CMP_NAME="${CMP_NAME:-comparison_report_stage2_to_stage3.txt}"

[ -f "$DATA" ] || { echo "[错误] 缺少输入数据: $DATA"; exit 1; }
[ "$DRY_RUN" = "1" ] || [ -f "$CKPT" ] || { echo "[错误] 找不到权重: $CKPT（可用 CKPT= 指定）"; exit 1; }
CMD=(
  "$PYTHON" src/postprocessing/generate_molecules.py
  ${FAST_FLAG:+"$FAST_FLAG"}
  --checkpoint "$CKPT"
  --data_path "$DATA"
  --num_molecules "$NUM"
  --max_attempts 100000000
  --parallel_batch "$PB"
  --temperature 0.95 --top_k 50 --top_p 0.95
  --repetition_penalty 1.25 --frequency_penalty 0.35 --no_repeat_ngram_size 3
  --chunk_size 100000
  --output_dir "$OUT_DIR"
  --output "$OUT_NAME"
  --output_comparison "$CMP_NAME"
  --force_overwrite
  --device "$DEVICE"
)

echo "== 生成 $NUM 次采样事件（1→2→3, source=$SOURCE） =="
echo "ckpt : $CKPT"
echo "data : $DATA"
echo "out  : $OUT_DIR"
echo "cmd  : cd $HERE && ${CMD[*]}"
[ "$DRY_RUN" = "1" ] && exit 0

mkdir -p "$OUT_DIR"
cd "$HERE"
"${CMD[@]}"

echo
echo "完成。分片文件: $OUT_DIR/${OUT_NAME%.csv}_part_0001.csv ..."
