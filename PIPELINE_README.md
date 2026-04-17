# Training Pipeline Guide

This guide explains how to use the unified training pipeline (`train_pipeline.py`) that combines data preparation and model training into a single command.

## Overview

The `train_pipeline.py` script runs two steps sequentially:
1. **Data Preparation**: Generates training CSV from JSON layout files
2. **Model Training**: Trains the GNN model on the generated data

During data preparation, frames are de-duplicated by `(template_id, frame_width, frame_height)`
before pair generation to reduce repeated same-size banners in a template.

This is designed for automated execution in:
- RunPod serverless functions
- GitHub Actions workflows
- Cron jobs
- CI/CD pipelines

## Basic Usage

### Full Pipeline (Data Prep + Training)

```bash
python train_pipeline.py \
    --input layout_data \
    --output gnn_training_data.csv \
    --model-out models/gnn_layout_model.pt \
    --epochs 200 \
    --batch-size 512 \
    --lr 0.001
```

### Skip Data Preparation (Use Existing CSV)

If you already have a training CSV and only want to train:

```bash
python train_pipeline.py \
    --skip-data-prep \
    --train-csv gnn_training_data.csv \
    --model-out models/gnn_layout_model.pt \
    --epochs 200 \
    --batch-size 512
```

## All Arguments

### Data Preparation Arguments

| Argument | Default | Description |
|----------|---------|-------------|
| `--input` | `layout_data` | Input directory with JSON layout files |
| `--output` | `gnn_training_data.csv` | Output CSV path for training data |
| `--min-children` | `1` | Minimum direct children per frame |
| `--max-pairs` | `30` | Max pairs per source (-1 = all) |
| `--seed` | `42` | Random seed |
| `--all-pairs` | `False` | Generate all possible ordered pairs |
| `--require-same-template` | `True` | Only pair frames with same templateId |
| `--no-require-same-template` | - | Allow pairing across different templates |
| `--require-same-children-count` | `True` | Only pair frames with same number of children |
| `--no-require-same-children-count` | - | Allow pairing frames with different children counts |

### Training Arguments

| Argument | Default | Description |
|----------|---------|-------------|
| `--skip-data-prep` | `False` | Skip data preparation step |
| `--train-csv` | - | Training CSV path (required if `--skip-data-prep`) |
| `--model-out` | `models/gnn_layout_model.pt` | Path to save trained model |
| `--epochs` | `100` | Number of epochs |
| `--batch-size` | `2048` | Batch size |
| `--lr` | `0.001` | Learning rate |
| `--val-split` | `0.2` | Validation split (0–1) |
| `--weight-decay` | `1e-5` | L2 weight decay |
| `--grad-clip` | `1.0` | Gradient clipping (0 = off) |
| `--patience` | `20` | Early stopping patience (epochs) |
| `--lr-patience` | `10` | LR scheduler patience |
| `--lr-factor` | `0.5` | LR reduction factor |
| `--min-lr` | `1e-6` | Minimum learning rate |
| `--resume-from` | `None` | Path to checkpoint to resume from |

## RunPod Serverless Example

### handler.py

```python
import os
import subprocess
import sys

def handler(event):
    """
    RunPod serverless handler for training pipeline.
    
    Expected environment variables:
    - INPUT_DIR: Path to JSON data directory (default: layout_data)
    - OUTPUT_CSV: Output CSV path (default: gnn_training_data.csv)
    - MODEL_OUT: Model output path (default: models/gnn_layout_model.pt)
    - EPOCHS: Number of epochs (default: 200)
    - BATCH_SIZE: Batch size (default: 512)
    """
    
    input_dir = os.getenv("INPUT_DIR", "layout_data")
    output_csv = os.getenv("OUTPUT_CSV", "gnn_training_data.csv")
    model_out = os.getenv("MODEL_OUT", "models/gnn_layout_model.pt")
    epochs = int(os.getenv("EPOCHS", "200"))
    batch_size = int(os.getenv("BATCH_SIZE", "512"))
    
    # Build command
    cmd = [
        sys.executable, "train_pipeline.py",
        "--input", input_dir,
        "--output", output_csv,
        "--model-out", model_out,
        "--epochs", str(epochs),
        "--batch-size", str(batch_size),
        "--all-pairs",
        "--min-children", "1"
    ]
    
    # Run pipeline
    result = subprocess.run(cmd, capture_output=True, text=True)
    
    if result.returncode != 0:
        return {
            "status": "error",
            "error": result.stderr,
            "stdout": result.stdout
        }
    
    return {
        "status": "success",
        "stdout": result.stdout,
        "model_path": model_out
    }
```

### Dockerfile for RunPod

```dockerfile
FROM runpod/pytorch:2.1.0-py3.10-cuda11.8.0-devel

WORKDIR /app

# Install dependencies
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Copy code
COPY . .

# Set entrypoint
ENTRYPOINT ["python", "handler.py"]
```

## GitHub Actions Example

### .github/workflows/train.yml

```yaml
name: Train GNN Model

on:
  schedule:
    # Run daily at 2 AM UTC
    - cron: '0 2 * * *'
  workflow_dispatch:  # Allow manual trigger

jobs:
  train:
    runs-on: [self-hosted, gpu]  # Or use a GPU runner
    
    steps:
      - uses: actions/checkout@v3
      
      - name: Set up Python
        uses: actions/setup-python@v4
        with:
          python-version: '3.10'
      
      - name: Install dependencies
        run: |
          pip install -r requirements.txt
      
      - name: Run training pipeline
        run: |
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
      
      - name: Upload model artifact
        uses: actions/upload-artifact@v3
        with:
          name: gnn-model
          path: models/gnn_layout_model.pt
          retention-days: 30
      
      - name: Upload training data
        uses: actions/upload-artifact@v3
        with:
          name: training-data
          path: gnn_training_data.csv
          retention-days: 7
```

## Cron Job Example

### crontab entry

```bash
# Run training pipeline daily at 2 AM
0 2 * * * cd /path/to/gnn-layout-train && /usr/bin/python3 train_pipeline.py --input layout_data --output gnn_training_data.csv --model-out models/gnn_layout_model.pt --epochs 200 --batch-size 512 --all-pairs >> /var/log/gnn_training.log 2>&1
```

## Troubleshooting

If no graphs are created, verify CSV has valid frame pairs with matching children.
Check `--min-children` and template/children filters.

## Error Handling

The pipeline script:
- Exits with code 0 on success
- Exits with code 1 on failure
- Provides detailed error messages
- Stops at the first failure (doesn't run training if data prep fails)

## Output

The pipeline produces:
1. **Training CSV** – from JSON files (unless `--skip-data-prep`)
2. **Trained model** – saved to `--model-out`
3. **Checkpoint** – `{model_out}.checkpoint.pt` for resuming

## Resuming Training

To resume from a checkpoint:

```bash
python train_pipeline.py \
    --skip-data-prep \
    --train-csv gnn_training_data.csv \
    --model-out models/gnn_layout_model.pt \
    --resume-from models/gnn_layout_model.checkpoint.pt \
    --epochs 200
```

## Tips for Serverless/CI Environments

1. Use `--skip-data-prep` when data is static
2. Tune `--batch-size` for GPU memory
3. Increase `--patience` for large datasets
4. Monitor logs for early stopping
5. Use `--resume-from` for long runs
6. Pass config via env vars in serverless
