#!/usr/bin/env bash
# 主链一键执行：Stage-1（随包已有则跳过）→ 每源 Stage-2/Stage-3 全量重训
#               → 生成 1,200,000 次采样事件 → 分子选择
#
# 用法：
#   bash scripts/run_all.sh                  默认：三个源依次执行
#   PARALLEL=1 bash scripts/run_all.sh       只把"生成"这一步改成三源并行
#   SOURCES="irc" bash scripts/run_all.sh    只跑指定的源
#   DRY_RUN=1 bash scripts/run_all.sh        只打印将执行的命令，不实际运行
#
# 关于 PARALLEL=1：
#   * 只并行"生成"这一步，训练阶段仍逐源串行；
#   * 三个源各自写入 output/generated_<NUM>_<src>/，互不干扰，日志分源存放；
#   * 并行结果与串行**逐字节相同**（生成由 seed 42 + deterministic 决定），
#     区别只在耗时：三源并行约 1 小时，串行约 3 小时；
#   * 三个生成进程会同时占用显存，24 GB 卡（RTX 4090）可同时跑三个。
set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
SOURCES="${SOURCES:-irc tmc1 l483}"
PARALLEL="${PARALLEL:-0}"
export PYTHON DRY_RUN

# Stage-1 权重已随包提供，复现主链无需重训；缺失时才训练。
if [ -f "$HERE/output/stage1_pretrain/best_model.pt" ]; then
  echo "[跳过] Stage-1：使用随包提供的 output/stage1_pretrain/best_model.pt"
  echo "        如需重训，请先移走该文件，或用 OUT= 指定新目录单独运行 01_train_stage1.sh"
else
  bash "$HERE/scripts/01_train_stage1.sh"
fi

# ---------- Stage-2 / Stage-3 全量重训（逐源串行） ----------
for src in $SOURCES; do
  echo
  echo "############ source=$src ############"
  SOURCE="$src" bash "$HERE/scripts/02_finetune.sh" --stage 2
  SOURCE="$src" bash "$HERE/scripts/02_finetune.sh" --stage 3
done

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

# ---------- 分子选择 ----------
bash "$HERE/scripts/04_select_molecules.sh"

echo
echo "全部完成。产物在 $HERE/output/ 下（stage1_pretrain/、stage2_<SRC>/、stage3_<SRC>/、generated_<NUM>_<SRC>/、selected_molecules/<SRC>/）。"
