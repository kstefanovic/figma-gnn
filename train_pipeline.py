#!/usr/bin/env python3
"""
Unified training pipeline that runs data preparation and training sequentially.
Designed for RunPod serverless and automated execution (GitHub Actions, cron jobs).
"""
import sys
import argparse
from pathlib import Path
from datetime import datetime, timezone
import os
import requests

# Import functions from existing modules
from make_training_data import (
    load_json_files,
    create_training_pairs,
    extract_direct_children,
    dedup_frames,
)
from gnn_models import train_gnn

class Tee:
    def __init__(self, *files):
        self.files = files

    def write(self, data):
        for f in self.files:
            f.write(data)
            f.flush()

    def flush(self):
        for f in self.files:
            f.flush()


# Global variables for logging (will be initialized in main())
train_logger = None
event_log_file = None
train_log_file = None


def run_data_prep(args):
    """Run data preparation step."""
    print("=" * 80)
    print("STEP 1: DATA PREPARATION")
    print("=" * 80)
    train_logger.write("STEP 1: DATA PREPARATION\n")
    
    import json
    import random
    import numpy as np
    import pandas as pd
    
    # Set random seeds
    random.seed(args.seed)
    np.random.seed(args.seed)
    
    # Load all JSON files from directory
    input_path = Path(args.input)
    if not input_path.exists():
        raise FileNotFoundError(f"Input path not found: {input_path}")
    
    if input_path.is_file():
        # If it's a file, treat it as a single JSON file (backward compatibility)
        print(f"[INFO] Loading single JSON file: {input_path}")
        with open(input_path, "r", encoding="utf-8") as f:
            content = f.read().strip()
            try:
                json_list = json.loads(content)
                if not isinstance(json_list, list):
                    raise ValueError("Input must be a JSON array")
            except json.JSONDecodeError as e:
                raise ValueError(f"Error parsing JSON file: {e}")
    elif input_path.is_dir():
        # If it's a directory, load all JSON files
        json_list = load_json_files(input_path)
    else:
        raise ValueError(f"Input path must be a file or directory: {input_path}")
    
    n_frames_raw = len(json_list)
    print(f"\n[INFO] Total frames loaded: {n_frames_raw}")
    train_logger.write(f"\n[INFO] Total frames loaded: {n_frames_raw}")

    json_list = dedup_frames(json_list)
    n_frames = len(json_list)
    removed_frames = n_frames_raw - n_frames
    print(f"[INFO] De-dup removed {removed_frames} frames")
    train_logger.write(f"[INFO] Frames after de-dup: {n_frames}")
    
    # Determine max_pairs
    if args.all_pairs or args.max_pairs == -1:
        max_pairs = n_frames - 1  # All possible pairs (excluding self)
        print(f"[INFO] Generating ALL ordered pairs: {n_frames} × {n_frames - 1} = {n_frames * (n_frames - 1)} possible pairs")
    else:
        max_pairs = args.max_pairs
        max_possible = n_frames * (n_frames - 1)
        print(f"[INFO] Generating up to {n_frames} × {max_pairs} = {n_frames * max_pairs} pairs (max possible: {max_possible})")
    
    # Generate training pairs
    df = create_training_pairs(
        json_list,
        min_children=args.min_children,
        max_pairs_per_element=max_pairs,
        require_same_template=args.require_same_template,
        require_same_children_count=args.require_same_children_count
    )
    
    print(f"\n[INFO] Generated {len(df)} training rows")
    train_logger.write(f"\n[INFO] Generated {len(df)} training rows")
    if len(df) == 0:
        raise ValueError("No training data generated! Check your filters and data.")
    
    print(f"[INFO] Unique source frames: {df['src_frame_id'].nunique()}")
    print(f"[INFO] Unique target frames: {df['tgt_frame_id'].nunique()}")
    
    # Count unique graph pairs
    unique_pairs = df.groupby(['src_frame_id', 'tgt_frame_id']).ngroups
    print(f"[INFO] Unique graph pairs: {unique_pairs}")
    
    # Show template statistics
    if 'template_id' in df.columns:
        template_stats = df.groupby('template_id').agg({
            'src_frame_id': 'nunique',
            'tgt_frame_id': 'nunique',
        }).rename(columns={'src_frame_id': 'src_frames', 'tgt_frame_id': 'tgt_frames'})
        print(f"\n[INFO] Pairs by template:")
        for template_id, row in template_stats.iterrows():
            template_df = df[df['template_id'] == template_id]
            template_pairs = template_df.groupby(['src_frame_id', 'tgt_frame_id']).ngroups
            print(f"  Template '{template_id}': {template_pairs} pairs ({row['src_frames']} src, {row['tgt_frames']} tgt frames)")
    
    # Calculate statistics
    avg_widgets_per_pair = len(df) / unique_pairs if unique_pairs > 0 else 0
    print(f"\n[INFO] Average widgets per graph pair: {avg_widgets_per_pair:.2f}")
    
    # Show pair coverage (within constraints)
    if args.require_same_template and args.require_same_children_count:
        # Count frames per (template, children_count) group
        from collections import defaultdict
        frames_per_group = defaultdict(int)
        for frame in json_list:
            children = extract_direct_children(frame)
            num_children = len(children)
            if num_children >= args.min_children:
                template_id = frame.get("templateId") or frame.get("template_id") or "default"
                key = (template_id, num_children)
                frames_per_group[key] += 1
        
        max_possible = sum(n * (n - 1) for n in frames_per_group.values() if n > 1)
        if max_possible > 0:
            print(f"[INFO] Pair coverage (within same template & children count): {unique_pairs}/{max_possible} ({unique_pairs/max_possible*100:.1f}%)")
        else:
            print("[INFO] No valid pairs possible with current constraints")
    else:
        # All possible pairs
        max_possible = n_frames * (n_frames - 1)
        coverage = (unique_pairs / max_possible * 100) if max_possible > 0 else 0
        print(f"[INFO] Pair coverage: {unique_pairs}/{max_possible} ({coverage:.1f}%)")
    
    # Save to CSV
    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(output_path, index=False)
    print(f"[OK] Saved training data to {output_path}")
    train_logger.write(f"[OK] Saved training data to {output_path}\n")
    
    return str(output_path)


def run_training(args, train_csv_path=None, train_json_path=None):
    """Run training step."""
    sep = "=" * 80
    print(f"\n{sep}")
    print("STEP 2: MODEL TRAINING")
    print(sep)

    train_logger.write(f"\n{sep}\n")
    train_logger.write("STEP 2: MODEL TRAINING\n")
    train_logger.write(f"{sep}\n")

    train_gnn(
        train_csv=train_csv_path,
        train_json=train_json_path,
        model_save_path=args.model_out,
        epochs=args.epochs,
        batch_size=args.batch_size,
        lr=args.lr,
        val_split=args.val_split,
        weight_decay=args.weight_decay,
        grad_clip=args.grad_clip,
        patience=args.patience,
        lr_patience=args.lr_patience,
        lr_factor=args.lr_factor,
        min_lr=args.min_lr,
        resume_from=args.resume_from,
        split_seed=getattr(args, "seed", 42),
    )



pod_id = os.getenv("RUNPOD_POD_ID")
api_key = os.getenv("RUNPOD_API_KEY")

def stop_pod(exit_code: int = 0):
    """
    Cleanly shutdown the container/pod.
    Closes log files and triggers system shutdown to prevent restart loops.
    """
    global event_log_file, train_log_file
    global pod_id, api_key

    
    train_logger.write("\n[INFO] Training finished. Stopping pod...")

    
    if not pod_id or not api_key:
        train_logger.write("POD_ID or API_KEY missing, skipping stop")
        return

    # Basic auth check: GET pod info to see if API key has access and to capture response
    info_url = f"https://rest.runpod.io/v1/pods/{pod_id}"
    headers = {"Authorization": f"Bearer {api_key}"}
    try:
        info_resp = requests.get(info_url, headers=headers, timeout=10)
        if info_resp.status_code != 200:
            train_logger.write(f"RunPod API GET pod returned {info_resp.status_code}: {info_resp.text}")
            return
        else:
            train_logger.write("RunPod API GET pod OK; proceeding to stop")
    except requests.RequestException as e:
        train_logger.write(f"RunPod API GET pod failed: {e}")
        return

    stop_url = f"https://rest.runpod.io/v1/pods/{pod_id}/stop"
    try:
        resp = requests.post(stop_url, headers=headers, timeout=30)
        if resp.status_code == 200:
            train_logger.write(f"Requested pod stop: {resp.status_code}")
        else:
            train_logger.write(f"Pod stop failed: {resp.status_code} {resp.text}")
    except requests.RequestException as e:
        train_logger.write(f"Pod stop request failed: {e}")

    try:
        if event_log_file:
            event_log_file.write("\n[INFO] Training finished. Shutting down pod...\n")
            event_log_file.flush()
            event_log_file.close()
    except Exception:
        pass
    
    try:
        if train_log_file:
            train_log_file.close()
    except Exception:
        pass

    # Flush stdout/stderr
    try:
        sys.stdout.flush()
        sys.stderr.flush()
    except Exception:
        pass



def main():
    global train_logger, event_log_file, train_log_file
    
    # Initialize logging
    log_path = Path("/workspace/logs/events.log")
    log_path.parent.mkdir(parents=True, exist_ok=True)
    event_log_file = open(log_path, "a")
    train_logger = Tee(event_log_file)

    print("RUNPOD_POD_ID:", pod_id)
    ts_str = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S")
    train_logger.write(f"\nTraining started --- {ts_str}\n")

    ts = datetime.now(timezone.utc).strftime("%Y%m%d%H%M%S")
    train_log_path = Path(f"/workspace/logs/train_{ts}.log")
    train_log_path.parent.mkdir(parents=True, exist_ok=True)
    train_log_file = open(train_log_path, "a")
    sys.stdout = Tee(sys.stdout, train_log_file)
    sys.stderr = Tee(sys.stderr, train_log_file)
    
    parser = argparse.ArgumentParser(
        description="Unified training pipeline: data preparation + model training",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Basic usage with defaults
  python train_pipeline.py --input layout_data --model-out models/gnn_layout_model.pt

  # Full pipeline with custom options
  python train_pipeline.py \\
    --input layout_data \\
    --output gnn_training_data.csv \\
    --model-out models/gnn_layout_model.pt \\
    --max-pairs 30 \\
    --epochs 200 \\
    --batch-size 512 \\
    --lr 0.001 \\
    --all-pairs \\
    --min-children 1

  # Skip data prep (use existing CSV)
  python train_pipeline.py \\
    --skip-data-prep \\
    --train-csv gnn_training_data.csv \\
    --model-out models/gnn_layout_model.pt \\
    --epochs 200
        """
    )
    
    # Data preparation arguments
    data_group = parser.add_argument_group("Data Preparation Options")
    data_group.add_argument(
        "--input",
        default="layout_data",
        help="Path to directory containing JSON files",
    )
    data_group.add_argument(
        "--output",
        default="gnn_training_data.csv",
        help="Output CSV path",
    )
    data_group.add_argument(
        "--min-children",
        type=int,
        default=1,
        help="Minimum children per frame",
    )
    data_group.add_argument(
        "--max-pairs",
        type=int,
        default=30,
        help="Max pairs per source element (-1 for all)",
    )
    data_group.add_argument("--seed", type=int, default=42, help="Random seed (default: 42)")
    data_group.add_argument("--all-pairs", action="store_true", help="Generate all possible ordered pairs")
    data_group.add_argument("--require-same-template", action="store_true", default=True, help="Only pair frames with same templateId (default: True)")
    data_group.add_argument("--no-require-same-template", dest="require_same_template", action="store_false", help="Allow pairing across different templates")
    data_group.add_argument("--require-same-children-count", action="store_true", default=True, help="Only pair frames with same number of children (default: True)")
    data_group.add_argument("--no-require-same-children-count", dest="require_same_children_count", action="store_false", help="Allow pairing frames with different children counts")
    
    # Training arguments
    train_group = parser.add_argument_group("Training Options")
    train_group.add_argument(
        "--skip-data-prep",
        action="store_true",
        help="Skip data preparation (use existing CSV)",
    )
    train_group.add_argument(
        "--train-csv",
        help="Training CSV path (required if --skip-data-prep)",
    )
    train_group.add_argument(
        "--train-json",
        help="Dataset_bg_gnn_dataset.json path (background slots); skips data preparation",
    )
    train_group.add_argument(
        "--model-out",
        default="models/gnn_layout_model.pt",
        help="Model output path",
    )
    train_group.add_argument(
        "--epochs",
        type=int,
        default=100,
        help="Number of training epochs",
    )
    train_group.add_argument(
        "--batch-size",
        type=int,
        default=2048,
        help="Training batch size",
    )
    train_group.add_argument(
        "--lr",
        type=float,
        default=0.001,
        help="Learning rate",
    )
    train_group.add_argument(
        "--val-split",
        type=float,
        default=0.2,
        help="Validation split ratio",
    )
    train_group.add_argument(
        "--weight-decay",
        type=float,
        default=1e-5,
        help="Weight decay (L2 regularization)",
    )
    train_group.add_argument(
        "--grad-clip",
        type=float,
        default=1.0,
        help="Gradient clipping (0 to disable)",
    )
    train_group.add_argument(
        "--patience",
        type=int,
        default=20,
        help="Early stopping patience",
    )
    train_group.add_argument(
        "--lr-patience",
        type=int,
        default=10,
        help="LR scheduler patience",
    )
    train_group.add_argument(
        "--lr-factor",
        type=float,
        default=0.5,
        help="LR reduction factor",
    )
    train_group.add_argument(
        "--min-lr",
        type=float,
        default=1e-6,
        help="Minimum learning rate",
    )
    train_group.add_argument(
        "--resume-from",
        type=str,
        default=None,
        help="Checkpoint path to resume from",
    )
    
    # Companion (Set Transformer) training arguments
    comp_group = parser.add_argument_group("Companion Model Options")
    comp_group.add_argument(
        "--train-companion",
        action="store_true",
        help="Train Set Transformer companion after GNN",
    )
    comp_group.add_argument(
        "--companion-model-out",
        default="models/layout_transformer_companion.pt",
        help="Companion model output path",
    )
    comp_group.add_argument(
        "--companion-epochs",
        type=int,
        default=150,
        help="Companion training epochs",
    )
    comp_group.add_argument(
        "--companion-batch-size",
        type=int,
        default=64,
        help="Companion batch size",
    )
    comp_group.add_argument(
        "--companion-lr",
        type=float,
        default=1e-3,
        help="Companion learning rate",
    )
    comp_group.add_argument(
        "--companion-patience",
        type=int,
        default=20,
        help="Companion early stopping patience",
    )
    comp_group.add_argument(
        "--companion-lr-patience",
        type=int,
        default=8,
        help="Companion LR scheduler patience",
    )

    args = parser.parse_args()

    if args.train_json and args.train_csv:
        parser.error("Use only one of --train-json or --train-csv")
    if args.train_json and not args.skip_data_prep:
        print("[INFO] --train-json set: skipping Figma CSV data preparation")

    # Validate arguments
    train_csv_path = None
    train_json_path = None
    if args.train_json:
        train_json_path = args.train_json
        if not Path(train_json_path).exists():
            raise FileNotFoundError(f"Training JSON not found: {train_json_path}")
        print(f"[INFO] Training from background-slot JSON: {train_json_path}")
    elif args.skip_data_prep:
        if not args.train_csv:
            parser.error("--train-csv is required when --skip-data-prep is used (unless --train-json)")
        train_csv_path = args.train_csv
        if not Path(train_csv_path).exists():
            raise FileNotFoundError(f"Training CSV not found: {train_csv_path}")
        print(f"[INFO] Skipping data preparation, using existing CSV: {train_csv_path}")
    else:
        try:
            train_csv_path = run_data_prep(args)
        except Exception as e:
            print(f"\n[ERROR] Data preparation failed: {e}", file=sys.stderr)
            sys.exit(1)
    
    # Run training
    exit_code = 0
    try:
        run_training(args, train_csv_path=train_csv_path, train_json_path=train_json_path)
        print("\n" + "=" * 80)
        print("[SUCCESS] GNN training completed successfully!")
        print("=" * 80)
        train_logger.write("\n" + "=" * 80)
        train_logger.write("[SUCCESS] GNN training completed successfully!")
        train_logger.write("=" * 80)

        # Step 3 (optional): Train companion model
        if args.train_companion:
            if train_json_path:
                raise ValueError(
                    "Companion training expects legacy CSV graphs from prepare_graph_data. "
                    "Omit --train-companion when using --train-json, or train the companion separately on CSV data."
                )
            print("\n" + "=" * 80)
            print("STEP 3: COMPANION MODEL TRAINING")
            print("=" * 80)
            train_logger.write("\n" + "=" * 80)
            train_logger.write("STEP 3: COMPANION MODEL TRAINING")
            train_logger.write("=" * 80)

            from train_transformer_companion import train_companion

            WORKSPACE_ROOT = Path("/workspace")
            gnn_path = str(WORKSPACE_ROOT / args.model_out)

            train_companion(
                train_csv=train_csv_path,
                gnn_model_path=gnn_path,
                model_save_path=args.companion_model_out,
                epochs=args.companion_epochs,
                batch_size=args.companion_batch_size,
                lr=args.companion_lr,
                val_split=args.val_split,
                weight_decay=args.weight_decay,
                grad_clip=args.grad_clip,
                patience=args.companion_patience,
                lr_patience=args.companion_lr_patience,
                lr_factor=args.lr_factor,
                min_lr=args.min_lr,
                seed=args.seed,
            )

            print("\n" + "=" * 80)
            print("[SUCCESS] Companion training completed successfully!")
            print("=" * 80)
            train_logger.write("\n[SUCCESS] Companion training completed!")

        print("\n" + "=" * 80)
        print("[SUCCESS] Full training pipeline completed!")
        print("=" * 80)
        train_logger.write("\n[SUCCESS] Full training pipeline completed!")

    except Exception as e:
        exit_code = 1
        print(f"\n[ERROR] Training failed: {e}", file=sys.stderr)
        train_logger.write(f"\n[ERROR] Training failed: {e}")
        import traceback
        traceback.print_exc()
    finally:
        stop_pod(exit_code=exit_code)


if __name__ == "__main__":
    main()
    
