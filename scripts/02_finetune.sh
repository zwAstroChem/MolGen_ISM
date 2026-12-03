#!/usr/bin/env bash
set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
TRAIN_PY=""
PYTHON="${PYTHON:-python}"
SOURCE="${SOURCE:-irc}"
DEVICE="${DEVICE:-cuda}"
DRY_RUN="${DRY_RUN:-0}"

STAGE=""; DATA=""; INIT=""; OUT=""
EPOCHS=""; LR=""; DROPOUT=""; LS=""; AUGMENT=""
FREEZE_EPOCHS=""; FROZEN_LR_SCALE="0.5"
VAL_RATIO=""; VAL_AUGMENT=""; WEIGHT_DECAY="5e-4"; L2="1e-4"; GRAD_ACCUM="1"
UNFREEZE_EPOCHS="1"; UNFREEZE_LR_SCALE="0.5"
SEED="42"

while [[ $# -gt 0 ]]; do
  case "$1" in
    --stage) STAGE="$2"; shift 2 ;;
    --data) DATA="$2"; shift 2 ;;
    --init) INIT="$2"; shift 2 ;;
    --out) OUT="$2"; shift 2 ;;
    --epochs) EPOCHS="$2"; shift 2 ;;
    --lr) LR="$2"; shift 2 ;;
    --dropout) DROPOUT="$2"; shift 2 ;;
    --ls) LS="$2"; shift 2 ;;
    --augment) AUGMENT="$2"; shift 2 ;;
    --freeze-epochs) FREEZE_EPOCHS="$2"; shift 2 ;;
    --frozen-lr-scale) FROZEN_LR_SCALE="$2"; shift 2 ;;
    --val-ratio) VAL_RATIO="$2"; shift 2 ;;
    --val-augment) VAL_AUGMENT="$2"; shift 2 ;;
    --seed) SEED="$2"; shift 2 ;;
    --dry-run) DRY_RUN="1"; shift ;;
    *) echo "[错误] 未知参数: $1"; exit 1 ;;
  esac
done

case "$SOURCE" in
  irc|tmc1|l483) ;;
  *) echo "[错误] SOURCE 只支持 irc / tmc1 / l483"; exit 1 ;;
esac

case "$STAGE" in
  2)
    STAGE_NAME="stage2_astro_domain_adapt"
    TRAIN_PY="${TRAIN_PY:-$HERE/src/train/run_stage.py}"
    case "$SOURCE" in
      irc)  DEFAULTS_DATA="$HERE/training_data/stage2_astro/all_detected_noIRC.txt";  DEFAULTS_EPOCHS=40 ;;
      tmc1) DEFAULTS_DATA="$HERE/training_data/stage2_astro/all_detected_noTMC.txt";  DEFAULTS_EPOCHS=40 ;;
      l483) DEFAULTS_DATA="$HERE/training_data/stage2_astro/all_detected_noL483.txt"; DEFAULTS_EPOCHS=40 ;;
    esac
    DEFAULTS_INIT="$HERE/output/stage1_pretrain/best_model.pt"
    DEFAULTS_OUT="$HERE/output/stage2_$SOURCE"
    # 默认超参为最终选定值（5 折交叉验证选出，三个源一致），与 output/stage2_<src>/ 对应
    DEFAULTS_LR="4e-5"; DEFAULTS_DROPOUT="0.10"; DEFAULTS_LS="0.03"; DEFAULTS_AUGMENT="3"
    DEFAULTS_FREEZE="2"; DEFAULTS_VAL_RATIO="0.20"; DEFAULTS_VAL_AUGMENT="1"
    ;;
  3)
    TRAIN_PY="${TRAIN_PY:-$HERE/src/train/run_stage.py}"
    case "$SOURCE" in
      irc)  DEFAULTS_DATA="$HERE/training_data/stage3_targets/IRC_Detected.txt"; DEFAULTS_EPOCHS=80; STAGE_NAME="stage3_irc_finetune" ;;
      tmc1) DEFAULTS_DATA="$HERE/training_data/stage3_targets/TMC_1.txt";        DEFAULTS_EPOCHS=80; STAGE_NAME="stage3_tmc_finetune" ;;
      l483) DEFAULTS_DATA="$HERE/training_data/stage3_targets/L483.txt";        DEFAULTS_EPOCHS=80; STAGE_NAME="stage3_l483_finetune" ;;
    esac
    DEFAULTS_INIT="$HERE/output/stage2_$SOURCE/best_model.pt"
    DEFAULTS_OUT="$HERE/output/stage3_$SOURCE"
    # 默认超参为最终选定值（5 折交叉验证选出，三个源一致），与 output/stage3_<src>/ 对应
    DEFAULTS_LR="5e-5"; DEFAULTS_DROPOUT="0.12"; DEFAULTS_LS="0.05"; DEFAULTS_AUGMENT="2"
    DEFAULTS_FREEZE="5"; DEFAULTS_VAL_RATIO="0.15"; DEFAULTS_VAL_AUGMENT="5"
    ;;
  *) echo "[错误] --stage 只支持 2 / 3（必填）"; exit 1 ;;
esac

DATA="${DATA:-$DEFAULTS_DATA}"
INIT="${INIT:-$DEFAULTS_INIT}"
OUT="${OUT:-$DEFAULTS_OUT}"
EPOCHS="${EPOCHS:-$DEFAULTS_EPOCHS}"
LR="${LR:-$DEFAULTS_LR}"
DROPOUT="${DROPOUT:-$DEFAULTS_DROPOUT}"
LS="${LS:-$DEFAULTS_LS}"
AUGMENT="${AUGMENT:-$DEFAULTS_AUGMENT}"
FREEZE_EPOCHS="${FREEZE_EPOCHS:-$DEFAULTS_FREEZE}"
VAL_RATIO="${VAL_RATIO:-$DEFAULTS_VAL_RATIO}"
VAL_AUGMENT="${VAL_AUGMENT:-${DEFAULTS_VAL_AUGMENT:-1}}"

# Resolve relative outputs against the package root before creating or
# checking anything. This matches src/train/trainer.py's output-path rules.
case "$OUT" in
  /*) ;;
  *) OUT="$HERE/$OUT" ;;
esac

for f in "$DATA" "$TRAIN_PY"; do
  [ -f "$f" ] || { echo "[错误] 文件不存在: $f"; exit 1; }
done
[ "$DRY_RUN" = "1" ] || [ -f "$INIT" ] || { echo "[错误] 文件不存在: $INIT"; exit 1; }

CMD=(
  "$PYTHON" "$TRAIN_PY"
  --stage "$STAGE"
  --source "$SOURCE"
  --data_path "$DATA"
  --init_checkpoint "$INIT"
  --reuse_vocab_from_checkpoint
  --training_stage "$STAGE_NAME"
  --output_dir "$OUT"
  --model_type transformer --embedding_dim 128 --hidden_dim 256
  --num_layers 4 --num_heads 4 --max_length 150
  --seed "$SEED" --deterministic --num_workers 0 --device "$DEVICE" --no_mixup
  --l2_lambda "$L2" --grad_accum_steps "$GRAD_ACCUM"
  --freeze_embeddings
  --unfreeze_transition_epochs "$UNFREEZE_EPOCHS"
  --unfreeze_transition_lr_scale "$UNFREEZE_LR_SCALE"
  --unfreeze_exp_avg_sq_init 1.0
  --full_data --patience 0
  --epochs "$EPOCHS" --batch_size 4 --learning_rate "$LR"
  --weight_decay "$WEIGHT_DECAY" --dropout "$DROPOUT"
  --label_smoothing "$LS" --augment "$AUGMENT" --val_ratio "$VAL_RATIO"
  --val_augment "$VAL_AUGMENT"
  --freeze_backbone_epochs "$FREEZE_EPOCHS" --frozen_phase_lr_scale "$FROZEN_LR_SCALE"
)

echo "== 最终全量重训 Stage-${STAGE} source=${SOURCE} =="
echo "data : $DATA"
echo "init : $INIT"
echo "out  : $OUT"
echo "epochs=$EPOCHS lr=$LR dropout=$DROPOUT ls=$LS augment=$AUGMENT freeze_epochs=$FREEZE_EPOCHS val_augment=$VAL_AUGMENT"
echo "cmd  : cd $HERE && ${CMD[*]}"
[ "$DRY_RUN" = "1" ] && exit 0

mkdir -p "$OUT"
cd "$HERE"
"${CMD[@]}"

if [ ! -f "$OUT/best_model.pt" ]; then
  echo "[错误] 训练结束但未在指定目录找到模型: $OUT/best_model.pt"
  exit 1
fi

echo
echo "完成。部署权重: $OUT/best_model.pt（生成脚本 03_generate.sh 加载的就是它）"
