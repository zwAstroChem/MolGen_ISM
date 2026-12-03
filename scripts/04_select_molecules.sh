#!/usr/bin/env bash
# 分子选择：从 03_generate.sh 的生成分片里挑出"覆盖 80% 生成事件"的分子集合与统计。
set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PYTHON="${PYTHON:-python}"
SOURCES="${SOURCES:-irc tmc1 l483}"
NUM="${NUM:-1200000}"          # 生成脚本用的总采样事件数（用于推导分片目录名）
EVENTS="${EVENTS:-1000000}"    # 选择窗口：按生成顺序取前 100 万次采样事件
SEL_DIR="${SEL_DIR:-$HERE/output/selected_molecules}"

cd "$HERE"
for src in $SOURCES; do
  echo "== select molecules: source=$src (events=$EVENTS) =="
  "$PYTHON" src/postprocessing/select_molecules.py \
      --source "$src" \
      --src-dir "$HERE/output/generated_${NUM}_${src}" \
      --out "$SEL_DIR/$src" \
      --num "$NUM" --max-events "$EVENTS"
done

echo
echo "完成。选中的分子: $SEL_DIR/<源>/top80_molecules_smiles.txt"
