#!/usr/bin/env bash
set -euo pipefail

echo "[env] python=$(which python)"
python -c "import torch; print('[torch]', torch.__version__, 'cuda=', torch.version.cuda, 'cuda_available=', torch.cuda.is_available())"

OUTPUT_DIR="${OUTPUT_DIR:-/workspace}"
INPUT_DIR="${INPUT_DIR:-/workspace/theye_layout_data}"
OUTPUT_CSV="${OUTPUT_CSV:-${OUTPUT_DIR}/gnn_training_data.csv}"
MODEL_OUT="${MODEL_OUT:-${OUTPUT_DIR}/models/gnn_layout_model.pt}"
EPOCHS="${EPOCHS:-200}"
BATCH_SIZE="${BATCH_SIZE:-512}"
LR="${LR:-0.001}"
MAX_PAIRS="${MAX_PAIRS:-30}"

mkdir -p "$(dirname "$OUTPUT_CSV")" "$(dirname "$MODEL_OUT")"

# run training (no exec)
python train_pipeline.py \
  --input "$INPUT_DIR" \
  --output "$OUTPUT_CSV" \
  --model-out "$MODEL_OUT" \
  --max-pairs "$MAX_PAIRS" \
  --epochs "$EPOCHS" \
  --batch-size "$BATCH_SIZE" \
  --lr "$LR"
