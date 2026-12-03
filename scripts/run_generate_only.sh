#!/usr/bin/env bash
# 只做"生成 → 分子选择"，**不训练**：直接加载随包的 Stage-3 权重，
# 每源生成 1,200,000 次采样事件，然后选出覆盖 80% 事件的分子。
#
# 用法（在包根目录执行）：
#   bash scripts/run_generate_only.sh                 三个源依次生成 + 分子选择
#   PARALLEL=1 bash scripts/run_generate_only.sh      三个源并行生成 + 分子选择
#   SOURCES="irc" bash scripts/run_generate_only.sh   只跑指定的源
#   SELECT=0 bash scripts/run_generate_only.sh        只生成，不做分子选择
#   DRY_RUN=1 bash scripts/run_generate_only.sh       只打印将执行的命令
#
# 前置条件：output/stage3_<src>/best_model.pt 已存在（随包提供；若缺失需先训练）。
# 关于 PARALLEL=1：只并行"生成"这一步；三个源各自写入
# output/generated_<NUM>_<src>/ 并各写一份日志到 output/logs/gen_<src>.log。
# 并行与串行结果逐字节相同（生成由 seed 42 + deterministic 决定），只是耗时不同。
set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
SOURCES="${SOURCES:-irc tmc1 l483}"
PARALLEL="${PARALLEL:-0}"
SELECT="${SELECT:-1}"
export PYTHON DRY_RUN

# ---- 前置检查：不训练，因此每个源都必须已有 Stage-3 权重 ----
missing=0
for src in $SOURCES; do
  ckpt="$HERE/output/stage3_$src/best_model.pt"
  if [ ! -f "$ckpt" ]; then
    echo "[错误] 找不到 $ckpt"
    echo "       本脚本只生成、不训练。请先用 scripts/02_finetune.sh 训练该源，"
    echo "       或使用随包提供的 output/stage3_<src>/best_model.pt。"
    missing=1
  fi
done
[ "$missing" = "0" ] || exit 1

echo "本步骤不训练：直接加载 output/stage3_<src>/best_model.pt 生成 1,200,000 次采样事件。"
echo "SOURCES=$SOURCES  PARALLEL=$PARALLEL  SELECT=$SELECT"

# ---------- 生成 1,200,000 次采样事件 ----------
if [ "$PARALLEL" = "1" ]; then
  LOGDIR="$HERE/output/logs"
  mkdir -p "$LOGDIR"
  pids=""
  for src in $SOURCES; do
    SOURCE="$src" bash "$HERE/scripts/03_generate.sh" > "$LOGDIR/gen_${src}.log" 2>&1 &
    pids="$pids $!"
    echo "[并行] 生成 source=$src  pid=$!  日志=$LOGDIR/gen_${src}.log"
  done
  rc=0
  for p in $pids; do
    wait "$p" || rc=1
  done
  if [ "$rc" != "0" ]; then
    echo "[错误] 至少一个源的生成失败；请查看 $LOGDIR/ 下对应日志的末尾。"
    exit 1
  fi
  echo "[并行] 所有源的生成均已完成。"
else
  for src in $SOURCES; do
    echo
    echo "############ generate source=$src ############"
    SOURCE="$src" bash "$HERE/scripts/03_generate.sh"
  done
fi

# ---------- 分子选择（可由 SELECT=0 关闭） ----------
if [ "$SELECT" = "1" ]; then
  SOURCES="$SOURCES" bash "$HERE/scripts/04_select_molecules.sh"
else
  echo "[跳过] 分子选择（SELECT=0）。"
fi

echo
echo "完成。生成分片在 $HERE/output/generated_1200000_<SRC>/，分子选择结果在 $HERE/output/selected_molecules/<SRC>/。"
