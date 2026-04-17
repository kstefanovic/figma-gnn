#!/bin/bash
# Example commands for running the training pipeline

# Basic full pipeline
python train_pipeline.py \
    --input layout_data \
    --output gnn_training_data.csv \
    --model-out models/gnn_layout_model.pt \
    --epochs 200 \
    --batch-size 512 \
    --lr 0.001

# Full pipeline with all options
python train_pipeline.py \
    --input layout_data \
    --output gnn_training_data.csv \
    --model-out models/gnn_layout_model.pt \
    --epochs 200 \
    --batch-size 512 \
    --lr 0.001 \
    --all-pairs \
    --min-children 1 \
    --patience 30 \
    --lr-patience 10 \
    --grad-clip 1.0 \
    --weight-decay 1e-5

# Skip data prep (use existing CSV)
python train_pipeline.py \
    --skip-data-prep \
    --train-csv gnn_training_data.csv \
    --model-out models/gnn_layout_model.pt \
    --epochs 200 \
    --batch-size 512

# Resume from checkpoint
python train_pipeline.py \
    --skip-data-prep \
    --train-csv gnn_training_data.csv \
    --model-out models/gnn_layout_model.pt \
    --resume-from models/gnn_layout_model.checkpoint.pt \
    --epochs 200
