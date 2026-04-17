#!/usr/bin/env python3
"""
Train the Set Transformer companion model that refines GNN layout predictions.

Takes the same CSV used for GNN training + a trained GNN checkpoint.
For each graph sample the frozen GNN produces y_gnn; the companion learns
the residual delta = y_true - y_gnn so that y_gnn + delta ≈ y_true.
"""
import argparse
import random
import time
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from tqdm import tqdm

from gnn_models import LayoutGNN, prepare_graph_data
from layout_transformer_companion import (
    LayoutSetTransformer,
    init_companion_weights,
    masked_smooth_l1_loss,
    masked_mae,
    masked_mse,
)


# ---------------------------------------------------------------------------
# Reproducibility
# ---------------------------------------------------------------------------


def set_seeds(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


# ---------------------------------------------------------------------------
# Companion sample generation
# ---------------------------------------------------------------------------


def generate_companion_samples(
    graphs: list,
    gnn_model: LayoutGNN,
    device: str,
) -> List[Dict]:
    """Run frozen GNN on every graph and build companion training samples.

    Each sample contains:
        x       : [N, 12]  – concat(normalised base features, gnn_pred)
        y_delta : [N, 4]   – y_true − y_gnn
        y_gnn   : [N, 4]   – raw GNN prediction (kept for validation metrics)
        y_true  : [N, 4]   – ground-truth target
        num_nodes: int
    """
    gnn_model.eval()
    samples: List[Dict] = []

    for data in graphs:
        x_base = data.x.to(device)          # [N, 8] normalised
        edge_index = data.edge_index.to(device)
        y_true = data.y                      # [N, 4] (cpu)

        with torch.no_grad():
            y_gnn = gnn_model(x_base, edge_index).cpu()  # [N, 4]

        y_delta = y_true - y_gnn  # [N, 4]
        x_comp = torch.cat([data.x, y_gnn], dim=-1)  # [N, 12]

        samples.append({
            "x": x_comp,
            "y_delta": y_delta,
            "y_gnn": y_gnn,
            "y_true": y_true,
            "num_nodes": data.num_nodes,
        })

    return samples


# ---------------------------------------------------------------------------
# Dataset & collation
# ---------------------------------------------------------------------------


class CompanionDataset(Dataset):
    def __init__(self, samples: List[Dict]):
        self.samples = samples

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        return self.samples[idx]


def companion_collate_fn(batch: List[Dict]) -> Dict[str, torch.Tensor]:
    """Pad variable-length samples to max N in the batch.

    Returns:
        x       : [B, N_max, 12]
        y_delta : [B, N_max, 4]
        y_gnn   : [B, N_max, 4]
        y_true  : [B, N_max, 4]
        mask    : [B, N_max]  True where padded
    """
    max_n = max(s["num_nodes"] for s in batch)
    B = len(batch)

    x = torch.zeros(B, max_n, batch[0]["x"].size(-1))
    y_delta = torch.zeros(B, max_n, 4)
    y_gnn = torch.zeros(B, max_n, 4)
    y_true = torch.zeros(B, max_n, 4)
    mask = torch.ones(B, max_n, dtype=torch.bool)  # True = padded

    for i, s in enumerate(batch):
        n = s["num_nodes"]
        x[i, :n] = s["x"]
        y_delta[i, :n] = s["y_delta"]
        y_gnn[i, :n] = s["y_gnn"]
        y_true[i, :n] = s["y_true"]
        mask[i, :n] = False

    return {"x": x, "y_delta": y_delta, "y_gnn": y_gnn, "y_true": y_true, "mask": mask}


# ---------------------------------------------------------------------------
# Core training (callable from train_pipeline or CLI)
# ---------------------------------------------------------------------------


def train_companion(
    train_csv: str,
    gnn_model_path: str,
    model_save_path: str,
    epochs: int = 150,
    batch_size: int = 64,
    lr: float = 1e-3,
    val_split: float = 0.2,
    weight_decay: float = 1e-5,
    grad_clip: float = 1.0,
    patience: int = 20,
    lr_patience: int = 8,
    lr_factor: float = 0.5,
    min_lr: float = 1e-6,
    seed: int = 42,
    device: str = None,
    beta: float = 0.1,
) -> None:
    """Train the Set Transformer companion on residuals from a frozen GNN."""

    set_seeds(seed)

    if device is None:
        device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"[INFO] Device: {device}")

    # ------------------------------------------------------------------
    # 1. Load frozen GNN
    # ------------------------------------------------------------------
    print(f"[INFO] Loading GNN checkpoint: {gnn_model_path}")
    gnn_ckpt = torch.load(gnn_model_path, map_location=device)
    gnn_config = gnn_ckpt["model_config"]
    gnn_model = LayoutGNN(**gnn_config).to(device)
    gnn_model.load_state_dict(gnn_ckpt["model_state_dict"])
    gnn_model.eval()
    for p in gnn_model.parameters():
        p.requires_grad = False
    print(f"[INFO] GNN loaded and frozen (config: {gnn_config})")

    # ------------------------------------------------------------------
    # 2. Prepare graph data (same CSV + normalisation as GNN training)
    # ------------------------------------------------------------------
    df = pd.read_csv(train_csv)
    print(f"[INFO] Loaded {len(df)} rows from {train_csv}")

    graphs, feature_stats = prepare_graph_data(df, normalize_features=True)
    print(f"[INFO] Built {len(graphs)} graph samples")

    if len(graphs) == 0:
        raise ValueError("No graphs produced from CSV – check data.")

    # ------------------------------------------------------------------
    # 3. Generate companion samples
    # ------------------------------------------------------------------
    print("[INFO] Generating companion samples (frozen GNN forward pass)...")
    samples = generate_companion_samples(graphs, gnn_model, device)
    print(f"[INFO] Generated {len(samples)} companion samples")

    # ------------------------------------------------------------------
    # 4. Train / val split (sample-level, shuffled)
    # ------------------------------------------------------------------
    indices = list(range(len(samples)))
    random.shuffle(indices)
    split = int(len(indices) * (1 - val_split))
    train_samples = [samples[i] for i in indices[:split]]
    val_samples = [samples[i] for i in indices[split:]]
    print(f"[INFO] Train: {len(train_samples)}, Val: {len(val_samples)}")

    train_loader = DataLoader(
        CompanionDataset(train_samples),
        batch_size=batch_size,
        shuffle=True,
        collate_fn=companion_collate_fn,
        drop_last=False,
    )
    val_loader = DataLoader(
        CompanionDataset(val_samples),
        batch_size=batch_size,
        shuffle=False,
        collate_fn=companion_collate_fn,
        drop_last=False,
    )

    # ------------------------------------------------------------------
    # 5. Compute GNN-only baseline on val set (for later comparison)
    # ------------------------------------------------------------------
    _baseline_mse_sum = 0.0
    _baseline_mae_sum = 0.0
    _baseline_count = 0
    for batch in val_loader:
        m = batch["mask"]
        _baseline_mse_sum += masked_mse(batch["y_gnn"], batch["y_true"], m).item() * (~m).sum().item()
        _baseline_mae_sum += masked_mae(batch["y_gnn"], batch["y_true"], m).item() * (~m).sum().item()
        _baseline_count += (~m).sum().item()
    gnn_baseline_mse = _baseline_mse_sum / max(_baseline_count, 1)
    gnn_baseline_mae = _baseline_mae_sum / max(_baseline_count, 1)
    print(f"[INFO] GNN-only baseline on val  =>  MSE: {gnn_baseline_mse:.6f}  MAE: {gnn_baseline_mae:.6f}")

    # ------------------------------------------------------------------
    # 6. Build companion model
    # ------------------------------------------------------------------
    model_cfg = dict(
        input_dim=12,
        hidden_dim=256,
        num_layers=4,
        num_heads=8,
        ff_mult=4,
        output_dim=4,
        dropout=0.05,
    )
    model = LayoutSetTransformer(**model_cfg).to(device)
    init_companion_weights(model)

    optimizer = torch.optim.AdamW(
        model.parameters(), lr=lr, weight_decay=weight_decay, betas=(0.9, 0.999)
    )
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="min", factor=lr_factor, patience=lr_patience, min_lr=min_lr
    )

    # ------------------------------------------------------------------
    # 7. Training loop
    # ------------------------------------------------------------------
    best_val_loss = float("inf")
    patience_counter = 0

    save_path = Path(model_save_path)
    save_path.parent.mkdir(parents=True, exist_ok=True)

    epoch_pbar = tqdm(range(epochs), desc="Companion training", unit="epoch")

    for epoch in epoch_pbar:
        # --- train ---
        model.train()
        train_loss_sum = 0.0
        train_batches = 0

        for batch in train_loader:
            x = batch["x"].to(device)
            yd = batch["y_delta"].to(device)
            m = batch["mask"].to(device)

            pred = model(x, src_key_padding_mask=m)
            loss = masked_smooth_l1_loss(pred, yd, m, beta=beta)

            optimizer.zero_grad()
            loss.backward()
            if grad_clip > 0:
                nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
            optimizer.step()

            train_loss_sum += loss.item()
            train_batches += 1

        avg_train_loss = train_loss_sum / max(train_batches, 1)

        # --- validation ---
        model.eval()
        val_loss_sum = 0.0
        val_mse_sum = 0.0
        val_mae_sum = 0.0
        hybrid_mse_sum = 0.0
        hybrid_mae_sum = 0.0
        val_batches = 0
        val_valid_count = 0

        with torch.no_grad():
            for batch in val_loader:
                x = batch["x"].to(device)
                yd = batch["y_delta"].to(device)
                m = batch["mask"].to(device)
                y_gnn = batch["y_gnn"].to(device)
                y_true = batch["y_true"].to(device)

                pred_delta = model(x, src_key_padding_mask=m)
                loss = masked_smooth_l1_loss(pred_delta, yd, m, beta=beta)

                val_loss_sum += loss.item()
                val_batches += 1

                n_valid = (~m).sum().item()
                val_valid_count += n_valid
                val_mse_sum += masked_mse(pred_delta, yd, m).item() * n_valid
                val_mae_sum += masked_mae(pred_delta, yd, m).item() * n_valid

                y_hybrid = y_gnn + pred_delta
                hybrid_mse_sum += masked_mse(y_hybrid, y_true, m).item() * n_valid
                hybrid_mae_sum += masked_mae(y_hybrid, y_true, m).item() * n_valid

        avg_val_loss = val_loss_sum / max(val_batches, 1)
        avg_val_mse = val_mse_sum / max(val_valid_count, 1)
        avg_val_mae = val_mae_sum / max(val_valid_count, 1)
        avg_hybrid_mse = hybrid_mse_sum / max(val_valid_count, 1)
        avg_hybrid_mae = hybrid_mae_sum / max(val_valid_count, 1)

        current_lr = optimizer.param_groups[0]["lr"]
        scheduler.step(avg_val_loss)

        epoch_pbar.set_postfix(
            trn=f"{avg_train_loss:.6f}",
            val=f"{avg_val_loss:.6f}",
            best=f"{best_val_loss:.6f}",
            lr=f"{current_lr:.1e}",
        )

        # --- checkpoint ---
        if avg_val_loss < best_val_loss:
            improvement = best_val_loss - avg_val_loss
            best_val_loss = avg_val_loss
            patience_counter = 0

            ckpt = {
                "model_state_dict": model.state_dict(),
                "model_config": model_cfg,
                "optimizer_state_dict": optimizer.state_dict(),
                "scheduler_state_dict": scheduler.state_dict(),
                "epoch": epoch,
                "best_val_loss": best_val_loss,
                "patience_counter": patience_counter,
                "gnn_model_path": str(gnn_model_path),
                "loss_type": "smooth_l1",
                "beta": beta,
            }
            torch.save(ckpt, str(save_path))
            epoch_pbar.write(
                f"  -> Saved best (val_loss: {best_val_loss:.6f}, Δ: {improvement:.6f})"
            )
        else:
            patience_counter += 1
            if patience_counter >= patience:
                epoch_pbar.write(
                    f"\n[INFO] Early stopping after {patience} epochs without improvement"
                )
                break

        if (epoch + 1) % 10 == 0:
            epoch_pbar.write(
                f"Epoch {epoch+1}: train={avg_train_loss:.6f}  val={avg_val_loss:.6f}  "
                f"delta_MSE={avg_val_mse:.6f}  delta_MAE={avg_val_mae:.6f}  "
                f"hybrid_MSE={avg_hybrid_mse:.6f}  hybrid_MAE={avg_hybrid_mae:.6f}  "
                f"LR={current_lr:.2e}  patience={patience_counter}/{patience}"
            )

    epoch_pbar.close()

    # ------------------------------------------------------------------
    # 8. Final summary
    # ------------------------------------------------------------------
    print(f"\n{'=' * 70}")
    print(f"Training complete.  Best val loss: {best_val_loss:.6f}")
    print(f"Model saved to: {save_path}")
    print(f"\nGNN-only baseline (val)  =>  MSE: {gnn_baseline_mse:.6f}  MAE: {gnn_baseline_mae:.6f}")
    print(f"Hybrid final     (val)  =>  MSE: {avg_hybrid_mse:.6f}  MAE: {avg_hybrid_mae:.6f}")
    mse_change = (avg_hybrid_mse - gnn_baseline_mse) / max(gnn_baseline_mse, 1e-12) * 100
    mae_change = (avg_hybrid_mae - gnn_baseline_mae) / max(gnn_baseline_mae, 1e-12) * 100
    print(f"Relative change          =>  MSE: {mse_change:+.2f}%  MAE: {mae_change:+.2f}%")
    print(f"{'=' * 70}")


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(
        description="Train Set Transformer companion (residual refiner for GNN)"
    )
    parser.add_argument("--train-csv", required=True, help="Training CSV (same as GNN training)")
    parser.add_argument("--gnn-model", required=True, help="Trained GNN checkpoint (.pt)")
    parser.add_argument("--model-out", default="models/layout_transformer_companion.pt",
                        help="Output path for companion checkpoint")
    parser.add_argument("--epochs", type=int, default=150)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--val-split", type=float, default=0.2)
    parser.add_argument("--weight-decay", type=float, default=1e-5)
    parser.add_argument("--grad-clip", type=float, default=1.0)
    parser.add_argument("--patience", type=int, default=20)
    parser.add_argument("--lr-patience", type=int, default=8)
    parser.add_argument("--lr-factor", type=float, default=0.5)
    parser.add_argument("--min-lr", type=float, default=1e-6)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", type=str, default=None)
    parser.add_argument("--beta", type=float, default=0.1,
                        help="Beta for smooth-L1 loss")

    args = parser.parse_args()

    train_companion(
        train_csv=args.train_csv,
        gnn_model_path=args.gnn_model,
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
        seed=args.seed,
        device=args.device,
        beta=args.beta,
    )


if __name__ == "__main__":
    main()
