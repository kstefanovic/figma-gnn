"""
GNN model for layout rearrangement.

Predicts new widget positions and sizes from graph structure.

Supports:
- Legacy CSV rows (matched Figma children per frame pair).
- Background-slot dataset JSON (`Dataset_bg_gnn_dataset.json`): four nodes per graph
  (slots 5, 8, 9, 10), global canvas / resize cues broadcast to each node.
"""
import json
import random
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import GATConv, global_mean_pool
from torch_geometric.data import Data, Batch
import numpy as np
import pandas as pd
from pathlib import Path
from typing import List, Dict, Tuple, Any, Optional, Union
from tqdm import tqdm


NUM_BG_SLOT_NODES = 4  # layers 5, 8, 9, 10 in dataset order


def resolve_model_save_path(model_save_path: str) -> Path:
    """Use /workspace when present (RunPod); otherwise project-relative path."""
    raw = Path(model_save_path)
    if raw.is_absolute():
        raw.parent.mkdir(parents=True, exist_ok=True)
        return raw
    workspace = Path("/workspace")
    if workspace.is_dir():
        out = workspace / model_save_path
    else:
        out = Path.cwd() / model_save_path
    out.parent.mkdir(parents=True, exist_ok=True)
    return out


def load_bg_gnn_pairs(json_path: Union[str, Path]) -> Tuple[List[dict], List[str], List[str]]:
    """Load background-slot GNN dataset produced by the layout pipeline.

    Returns:
        pairs: list of dicts with keys source_canvas_id, target_canvas_id, input, output
        input_schema: ordered input field names (flat vector per pair)
        output_schema: ordered output field names (flat vector per pair)
    """
    path = Path(json_path)
    with open(path, "r", encoding="utf-8") as f:
        root = json.load(f)
    schema = root.get("schema") or {}
    inp = list(schema.get("input") or [])
    out = list(schema.get("output") or [])
    pairs = root.get("pairs") or []
    if not pairs:
        raise ValueError(f"No pairs in {path}")
    if len(inp) < 2 + NUM_BG_SLOT_NODES * 4 + 2:
        raise ValueError(
            f"Unexpected input schema length {len(inp)}; expected at least "
            f"{2 + NUM_BG_SLOT_NODES * 4 + 2} for bg-slot format."
        )
    if len(out) != NUM_BG_SLOT_NODES * 4:
        raise ValueError(
            f"Unexpected output schema length {len(out)}; expected {NUM_BG_SLOT_NODES * 4}."
        )
    return pairs, inp, out


def pair_flat_vectors_to_graph(
    input_vec: List[float],
    output_vec: List[float],
    pair_id: str,
    normalize_features: bool = False,
    feature_stats: Optional[Dict[str, float]] = None,
) -> Data:
    """One pair -> one PyG Data graph with four slot nodes.

    Node features (8): x, y, w, h (source-normalized slot box), log_w_src, log_h_src,
    w_frm_target_ratio, h_frm_target_ratio.

    Node labels (4): target-normalized x, y, w, h for that slot.
    """
    iv = np.asarray(input_vec, dtype=np.float64)
    ov = np.asarray(output_vec, dtype=np.float64)
    if iv.size != 2 + NUM_BG_SLOT_NODES * 4 + 2:
        raise ValueError(
            f"pair {pair_id}: expected input dim {2 + NUM_BG_SLOT_NODES * 4 + 2}, got {iv.size}"
        )
    if ov.size != NUM_BG_SLOT_NODES * 4:
        raise ValueError(
            f"pair {pair_id}: expected output dim {NUM_BG_SLOT_NODES * 4}, got {ov.size}"
        )

    log_w = float(iv[0])
    log_h = float(iv[1])
    w_rat = float(iv[-2])
    h_rat = float(iv[-1])
    slots = iv[2:-2].reshape(NUM_BG_SLOT_NODES, 4)
    labels = ov.reshape(NUM_BG_SLOT_NODES, 4)

    feats = np.zeros((NUM_BG_SLOT_NODES, 8), dtype=np.float32)
    for i in range(NUM_BG_SLOT_NODES):
        feats[i, 0:4] = slots[i].astype(np.float32)
        feats[i, 4] = log_w
        feats[i, 5] = log_h
        feats[i, 6] = w_rat
        feats[i, 7] = h_rat

    if normalize_features and feature_stats:
        for j in range(feats.shape[1]):
            mean = feature_stats.get(f"feat_{j}_mean", 0.0)
            std = feature_stats.get(f"feat_{j}_std", 1.0)
            if std > 1e-8:
                feats[:, j] = (feats[:, j] - mean) / std

    positions = slots[:, 0:2].astype(np.float64)
    edge_index, _ = build_spatial_graph(positions, k=min(5, NUM_BG_SLOT_NODES - 1))

    return Data(
        x=torch.tensor(feats, dtype=torch.float32),
        edge_index=edge_index,
        y=torch.tensor(labels, dtype=torch.float32),
        num_nodes=NUM_BG_SLOT_NODES,
    )


def prepare_bg_slot_graph_data(
    json_path: Union[str, Path],
    normalize_features: bool = True,
    split_seed: int = 42,
) -> Tuple[List[Data], Dict[str, float]]:
    """Build all graphs from Dataset_bg_gnn_dataset.json."""
    pairs, _inp_schema, _out_schema = load_bg_gnn_pairs(json_path)

    pair_triples: List[Tuple[List[float], List[float], str]] = []
    for p in pairs:
        sid = str(p.get("source_canvas_id", ""))
        tid = str(p.get("target_canvas_id", ""))
        pair_triples.append((p["input"], p["output"], f"{sid}->{tid}"))

    graphs_unnorm = [
        pair_flat_vectors_to_graph(inp, out, pid, normalize_features=False)
        for inp, out, pid in pair_triples
    ]

    feature_stats: Dict[str, float] = {}
    if normalize_features:
        stacked = torch.cat([g.x for g in graphs_unnorm], dim=0).numpy()
        for j in range(stacked.shape[1]):
            col_vals = stacked[:, j]
            feature_stats[f"feat_{j}_mean"] = float(np.mean(col_vals))
            feature_stats[f"feat_{j}_std"] = float(np.std(col_vals)) + 1e-8

    if normalize_features:
        graphs = [
            pair_flat_vectors_to_graph(inp, out, pid, True, feature_stats)
            for inp, out, pid in pair_triples
        ]
    else:
        graphs = graphs_unnorm

    rng = random.Random(split_seed)
    rng.shuffle(graphs)
    return graphs, feature_stats



class LayoutGNN(nn.Module):
    """Graph Neural Network for layout prediction.
    
    Each widget is a node. Edges connect spatially nearby widgets.
    Predicts new normalized position (x, y) and size (w, h) for each widget.
    
    Note: Normalized coordinates can be negative or > 1 (when children extend
    outside parent bounds), so outputs are unconstrained real values.
    """
    
    def __init__(
        self,
        input_dim: int = 8,  # w, h, w_target, h_target, w_i, h_i, x_i, y_i
        hidden_dim: int = 256,
        num_layers: int = 4,
        num_heads: int = 5,
        output_dim: int = 4,  # x_i_target, y_i_target, w_i_target, h_i_target
    ):
        super().__init__()
        
        self.input_dim = input_dim
        self.hidden_dim = hidden_dim
        self.output_dim = output_dim
        self.num_layers = num_layers
        self.num_heads = num_heads
        
        # Input projection with LayerNorm for better training stability
        self.input_proj = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.LeakyReLU(negative_slope=0.05, inplace=True)
        )
        
        # GAT layers with residual connections
        self.gat_layers = nn.ModuleList()
        self.layer_norms = nn.ModuleList()
        self.residual_projs = nn.ModuleList()
        
        for i in range(num_layers):
            in_dim = hidden_dim if i == 0 else hidden_dim * num_heads
            out_dim = hidden_dim * num_heads
            self.gat_layers.append(
                GATConv(in_dim, hidden_dim, heads=num_heads, concat=True, dropout=0.05)
            )
            self.layer_norms.append(nn.LayerNorm(out_dim))
            
            # Residual connection projection for dimension matching
            if i > 0:
                self.residual_projs.append(None)  # No projection needed when dims match
            else:
                # Project from hidden_dim to hidden_dim * num_heads for first layer
                self.residual_projs.append(nn.Linear(hidden_dim, out_dim))
        
        # Output projection (no activation: outputs can be any real value)
        self.output_proj = nn.Sequential(
            nn.Linear(hidden_dim * num_heads, hidden_dim * 2),
            nn.LayerNorm(hidden_dim * 2),
            nn.LeakyReLU(negative_slope=0.05, inplace=True),
            nn.Dropout(0.05),
            nn.Linear(hidden_dim * 2, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.LeakyReLU(negative_slope=0.05, inplace=True),
            nn.Dropout(0.05),
            nn.Linear(hidden_dim, output_dim)
            # No activation - outputs can be any real value
        )
    
    def forward(self, x: torch.Tensor, edge_index: torch.Tensor) -> torch.Tensor:
        """Forward pass.
        
        Args:
            x: Node features [num_nodes, input_dim]
            edge_index: Edge indices [2, num_edges]
        
        Returns:
            Predictions [num_nodes, output_dim]
        """
        # Project input with normalization
        x = self.input_proj(x)
        
        # Apply GAT layers with residual connections
        for i, (gat_layer, layer_norm, residual_proj) in enumerate(
            zip(self.gat_layers, self.layer_norms, self.residual_projs)
        ):
            # Store residual before transformation
            residual = x
            
            # GAT convolution
            x = gat_layer(x, edge_index)
            x = layer_norm(x)
            
            # Add residual connection
            if residual_proj is not None:
                # First layer: project residual to match output dimension
                residual = residual_proj(residual)
            
            # Add residual if dimensions match
            if residual.shape == x.shape:
                x = x + residual
            
            x = F.relu(x)
            x = F.dropout(x, p=0.05, training=self.training)
        
        # Output projection - no activation/clamping needed
        # Outputs are unconstrained to handle negative coordinates and values > 1
        out = self.output_proj(x)
        return out


def build_spatial_graph(
    positions: np.ndarray,
    k: int = 5
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Build k-nearest neighbor graph from widget positions.
    
    Args:
        positions: Array of shape [n, 2] with (x_norm, y_norm) positions
        k: Number of nearest neighbors
    
    Returns:
        edge_index: [2, num_edges] tensor
        edge_attr: [num_edges, edge_dim] tensor (optional, not used here)
    """
    n = len(positions)
    if n == 0:
        return torch.empty((2, 0), dtype=torch.long), torch.empty((0,))
    
    if n == 1:
        # Self-loop for single node
        return torch.tensor([[0], [0]], dtype=torch.long), torch.empty((0,))
    
    # Compute pairwise distances
    positions_tensor = torch.from_numpy(positions).float()
    dists = torch.cdist(positions_tensor, positions_tensor)
    
    # Get k nearest neighbors (including self)
    k_actual = min(k + 1, n)  # +1 because we include self
    _, indices = torch.topk(dists, k_actual, dim=1, largest=False)
    
    # Build edge list
    edges = []
    for i in range(n):
        for j in indices[i]:
            if i != j:  # Exclude self-loops
                edges.append([i, j])
    
    if len(edges) == 0:
        # Fallback: fully connected
        edges = [[i, j] for i in range(n) for j in range(n) if i != j]
    
    edge_index = torch.tensor(edges, dtype=torch.long).t().contiguous()
    return edge_index, torch.empty((0,))


def prepare_graph_data(
    df: pd.DataFrame,
    frame_id: str = None,
    normalize_features: bool = True
) -> Tuple[List[Data], Dict[str, float]]:
    """Prepare PyTorch Geometric Data objects from DataFrame.
    
    Groups by frame pair and creates one graph per pair.
    
    Returns:
        graphs: List of Data objects
        feature_stats: Dictionary with mean and std for normalization
    """
    graphs = []
    
    if frame_id:
        df_grouped = df[df['src_frame_id'] == frame_id].groupby(['src_frame_id', 'tgt_frame_id'])
    else:
        df_grouped = df.groupby(['src_frame_id', 'tgt_frame_id'])
    
    # Compute normalization statistics (global over full dataframe)
    feature_stats = {}
    feature_cols = ['w', 'h', 'w_target', 'h_target', 'w_i', 'h_i', 'x_i', 'y_i']
    if normalize_features:
        for col in feature_cols:
            mean_val = float(df[col].mean())
            std_val = float(df[col].std()) + 1e-8  # Avoid division by zero
            feature_stats[f'{col}_mean'] = mean_val
            feature_stats[f'{col}_std'] = std_val

    for (src_id, tgt_id), group_df in df_grouped:
        n = len(group_df)
        if n == 0:
            continue

        # Node features: [w, h, w_target, h_target, w_i, h_i, x_i, y_i]
        features = group_df[feature_cols].values.copy()

        if normalize_features:
            for i, col in enumerate(feature_cols):
                mean = feature_stats[f'{col}_mean']
                std = feature_stats[f'{col}_std']
                features[:, i] = (features[:, i] - mean) / std

        node_features = torch.tensor(features, dtype=torch.float32)

        # Labels: [x_i_target, y_i_target, w_i_target, h_i_target]
        labels = torch.tensor(
            group_df[['x_i_target', 'y_i_target', 'w_i_target', 'h_i_target']].values,
            dtype=torch.float32
        )

        # Build graph from positions
        positions = group_df[['x_i', 'y_i']].values
        edge_index, _ = build_spatial_graph(positions, k=min(5, n - 1))

        data = Data(
            x=node_features,
            edge_index=edge_index,
            y=labels,
            num_nodes=n
        )
        graphs.append(data)

    return graphs, feature_stats


def _model_config_dict(model: "LayoutGNN") -> Dict[str, Any]:
    return {
        "input_dim": model.input_dim,
        "hidden_dim": model.hidden_dim,
        "num_layers": model.num_layers,
        "num_heads": model.num_heads,
        "output_dim": model.output_dim,
    }


def train_gnn(
    train_csv: Optional[str] = None,
    train_json: Optional[str] = None,
    model_save_path: str = "models/gnn_layout_model.pt",
    epochs: int = 100,
    batch_size: int = 512,
    lr: float = 0.001,
    val_split: float = 0.2,
    device: str = None,
    weight_decay: float = 1e-5,
    grad_clip: float = 1.0,
    patience: int = 20,
    lr_patience: int = 10,
    lr_factor: float = 0.5,
    min_lr: float = 1e-6,
    resume_from: str = None,
    split_seed: int = 42,
):
    """Train GNN on legacy CSV (Figma children) or background-slot JSON dataset.

    Specify exactly one of ``train_csv`` or ``train_json``.

    Args:
        train_csv: Path to training CSV (legacy pipeline).
        train_json: Path to ``Dataset_bg_gnn_dataset.json`` (four slot nodes per pair).
        model_save_path: Relative or absolute path for the best checkpoint.
        split_seed: Shuffles bg-slot graphs deterministically before train/val split.
    """
    if device is None:
        device = "cuda" if torch.cuda.is_available() else "cpu"

    use_csv = train_csv is not None and str(train_csv).strip() != ""
    use_json = train_json is not None and str(train_json).strip() != ""
    if use_csv == use_json:
        raise ValueError("Specify exactly one of train_csv or train_json (not both, not neither).")

    print(f"[INFO] Using device: {device}")

    model_path = resolve_model_save_path(model_save_path)
    model_save_path = str(model_path)

    if use_json:
        print(f"[INFO] Loading background-slot dataset: {train_json}")
        graphs, feature_stats = prepare_bg_slot_graph_data(
            train_json, normalize_features=True, split_seed=split_seed
        )
        dataset_type = "bg_slots"
        print(f"[INFO] Dataset type: {dataset_type} ({NUM_BG_SLOT_NODES} nodes per graph)")
    else:
        df = pd.read_csv(train_csv)
        print(f"[INFO] Loaded {len(df)} training rows (CSV)")
        graphs, feature_stats = prepare_graph_data(df, normalize_features=True)
        dataset_type = "figma_children"

    num_graphs = len(graphs)
    print(f"[INFO] Created {num_graphs} graphs")
    print("[INFO] Feature normalization: enabled")
    print("[INFO] Feature stats will be saved with model for inference")
    if num_graphs == 0:
        raise ValueError("No graphs created from training data. Check input path and filters.")

    split_idx = int(len(graphs) * (1 - val_split))
    train_graphs = graphs[:split_idx]
    val_graphs = graphs[split_idx:]

    print(f"[INFO] Train graphs: {len(train_graphs)}, Val graphs: {len(val_graphs)}")
    
    # Check if resuming from checkpoint
    start_epoch = 0
    best_val_loss = float('inf')
    patience_counter = 0
    
    if resume_from and Path(resume_from).exists():
        print(f"[INFO] Resuming training from checkpoint: {resume_from}")
        checkpoint = torch.load(resume_from, map_location=device)
        
        # Create model with saved config
        model_config = checkpoint.get(
            "model_config",
            {
                "input_dim": 8,
                "hidden_dim": 256,
                "num_layers": 4,
                "num_heads": 5,
                "output_dim": 4,
            },
        )
        model = LayoutGNN(**model_config).to(device)
        model.load_state_dict(checkpoint['model_state_dict'])
        
        # Restore training state
        start_epoch = checkpoint.get('epoch', 0) + 1
        best_val_loss = checkpoint.get('best_val_loss', float('inf'))
        patience_counter = checkpoint.get('patience_counter', 0)
        
        # Create optimizer and scheduler
        optimizer = torch.optim.AdamW(
            model.parameters(),
            lr=checkpoint.get('current_lr', lr),
            weight_decay=weight_decay,
            betas=(0.9, 0.999)
        )
        optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        
        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
            optimizer, mode='min', factor=lr_factor, patience=lr_patience,
            min_lr=min_lr
        )
        if 'scheduler_state_dict' in checkpoint:
            scheduler.load_state_dict(checkpoint['scheduler_state_dict'])
        
        print(f"[INFO] Resumed from epoch {start_epoch}, best_val_loss: {best_val_loss:.6f}")
    else:
        # Create new model
        model = LayoutGNN(
            input_dim=8,
            hidden_dim=256,
            num_layers=4,
            num_heads=5,
            output_dim=4
        ).to(device)
        
        # Weight initialization for stable training
        def init_weights(m):
            if isinstance(m, nn.Linear):
                torch.nn.init.kaiming_uniform_(m.weight, mode='fan_in', nonlinearity='relu')
                if m.bias is not None:
                    torch.nn.init.zeros_(m.bias)
            elif isinstance(m, nn.LayerNorm):
                torch.nn.init.constant_(m.bias, 0.0)
                torch.nn.init.constant_(m.weight, 1.0)
        
        model.apply(init_weights)
        
        # AdamW with weight decay for better generalization
        optimizer = torch.optim.AdamW(
            model.parameters(),
            lr=lr,
            weight_decay=weight_decay,
            betas=(0.9, 0.999)
        )
        
        # Learning rate scheduler
        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
            optimizer, mode='min', factor=lr_factor, patience=lr_patience,
            min_lr=min_lr
        )
    
    # MSE works well when features are normalized
    criterion = nn.MSELoss()
    
    # Training loop
    epoch_pbar = tqdm(
        range(start_epoch, epochs),
        desc="Training",
        unit="epoch",
        initial=start_epoch,
        total=epochs,
    )
    
    for epoch in epoch_pbar:
        model.train()
        train_loss = 0.0
        train_batches = 0
        
        # Shuffle training graphs for better generalization
        import random
        random.shuffle(train_graphs)
        
        # Progress bar for training batches
        train_pbar = tqdm(
            range(0, len(train_graphs), batch_size),
            desc=f"Epoch {epoch+1}/{epochs} [Train]",
            leave=False,
            unit="batch"
        )
        
        for i in train_pbar:
            batch_graphs = train_graphs[i:i+batch_size]
            
            # Batch graphs
            batch = Batch.from_data_list(batch_graphs).to(device)
            
            # Forward
            pred = model(batch.x, batch.edge_index)
            
            # Loss
            loss = criterion(pred, batch.y)
            
            # Backward
            optimizer.zero_grad()
            loss.backward()
            
            # Gradient clipping
            if grad_clip > 0:
                torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
            
            optimizer.step()
            
            train_loss += loss.item()
            train_batches += 1
            
            # Update progress bar with running average
            avg_so_far = train_loss / train_batches
            train_pbar.set_postfix({
                'loss': f'{loss.item():.6f}',
                'avg': f'{avg_so_far:.6f}'
            })
        
        avg_train_loss = train_loss / max(train_batches, 1)
        
        # Validation
        model.eval()
        val_loss = 0.0
        val_batches = 0
        
        # Progress bar for validation batches
        val_pbar = tqdm(
            range(0, len(val_graphs), batch_size),
            desc=f"Epoch {epoch+1}/{epochs} [Val]",
            leave=False,
            unit="batch"
        )
        
        with torch.no_grad():
            for i in val_pbar:
                batch_graphs = val_graphs[i:i+batch_size]
                batch = Batch.from_data_list(batch_graphs).to(device)
                
                pred = model(batch.x, batch.edge_index)
                loss = criterion(pred, batch.y)
                
                val_loss += loss.item()
                val_batches += 1
                
                avg_val_so_far = val_loss / val_batches
                val_pbar.set_postfix({
                    'loss': f'{loss.item():.6f}',
                    'avg': f'{avg_val_so_far:.6f}'
                })
        
        avg_val_loss = val_loss / max(val_batches, 1)
        
        # Update learning rate
        scheduler.step(avg_val_loss)
        current_lr = optimizer.param_groups[0]['lr']
        
        # Update epoch progress bar
        epoch_pbar.set_postfix({
            'train_loss': f'{avg_train_loss:.6f}',
            'val_loss': f'{avg_val_loss:.6f}',
            'best': f'{best_val_loss:.6f}',
            'lr': f'{current_lr:.2e}'
        })
        
        # Save best model
        improved = False
        if avg_val_loss < best_val_loss:
            improvement = best_val_loss - avg_val_loss
            best_val_loss = avg_val_loss
            patience_counter = 0
            improved = True
            
            checkpoint_data = {
                "model_state_dict": model.state_dict(),
                "model_config": _model_config_dict(model),
                "optimizer_state_dict": optimizer.state_dict(),
                "scheduler_state_dict": scheduler.state_dict(),
                "best_val_loss": best_val_loss,
                "current_lr": optimizer.param_groups[0]["lr"],
                "epoch": epoch,
                "patience_counter": patience_counter,
                "feature_stats": feature_stats,
                "dataset_type": dataset_type,
            }
            torch.save(checkpoint_data, model_save_path)
            
            # Save resume checkpoint
            checkpoint_path = str(Path(model_save_path).with_suffix('.checkpoint.pt'))
            torch.save(checkpoint_data, checkpoint_path)
            epoch_pbar.write(
                f"  -> Saved best (val={best_val_loss:.6f}, delta={improvement:.6f})"
            )
        else:
            patience_counter += 1
            if patience_counter >= patience:
                epoch_pbar.write(f"\n[INFO] Early stopping triggered after {patience} epochs without improvement")
                break
        
        # Log every 10 epochs
        if (epoch + 1) % 10 == 0:
            epoch_pbar.write(
                f"Epoch {epoch+1}: Train={avg_train_loss:.6f}, Val={avg_val_loss:.6f}, "
                f"LR={current_lr:.2e}, Patience={patience_counter}/{patience}"
            )
    
    epoch_pbar.close()
    print(f"\n[OK] Training complete. Best val loss: {best_val_loss:.6f}")
    print(f"[OK] Model saved to {model_save_path}")
    print(f"[INFO] Final learning rate: {optimizer.param_groups[0]['lr']:.2e}")
    print(f"[INFO] Total epochs run: {epoch + 1}")


def transform_sub_children(
    sub_child: dict,
    parent_orig: tuple,
    parent_new: tuple,
    preserve_other_props: bool = True
) -> dict:
    """Transform sub-child widget based on parent's transformation.
    
    Transforms position, dimensions, and recursively transforms all nested children.
    Also scales font sizes and other size-dependent properties proportionally.
    
    For visual elements (images, vectors, shapes), preserves aspect ratio using uniform scaling.
    For layout containers (frames, groups), uses proportional scaling.
    
    Args:
        sub_child: Sub-child widget JSON from original layout
        parent_orig: Original parent widget bounds (x, y, w, h)
        parent_new: New parent widget bounds (x, y, w, h)
        preserve_other_props: Whether to preserve other properties (opacity, etc.)
    
    Returns:
        Transformed sub-child with new bounds and scaled properties
    """
    def safe_bounds(node):
        b = node.get("bounds") or {}
        return (
            float(b.get("x", 0.0)),
            float(b.get("y", 0.0)),
            float(b.get("width", 0.0)),
            float(b.get("height", 0.0)),
        )
    
    # Determine element type for appropriate scaling strategy
    node_type = sub_child.get("type", "").lower()
    
    # Visual elements that should preserve aspect ratio
    is_visual_element = node_type in [
        "image", "vector", "rectangle", "ellipse", "star", 
        "boolean operation", "line", "polygon", "path"
    ]
    
    # Text elements should scale proportionally (width and height independently)
    # to fit their containers properly
    is_text_element = node_type == "text"
    
    # Layout containers: frames always scale proportionally
    # Groups can contain visual elements, but the group itself scales proportionally
    # and visual elements inside will be handled recursively
    is_layout_container = node_type in ["frame", "group", "component", "instance"]
    
    # Get original sub-child bounds
    sub_x_orig, sub_y_orig, sub_w_orig, sub_h_orig = safe_bounds(sub_child)
    
    # Calculate relative position and size within original parent
    parent_x_orig, parent_y_orig, parent_w_orig, parent_h_orig = parent_orig
    parent_x_new, parent_y_new, parent_w_new, parent_h_new = parent_new
    
    # Calculate scale factors
    scale_x = parent_w_new / parent_w_orig if parent_w_orig > 0 else 1.0
    scale_y = parent_h_new / parent_h_orig if parent_h_orig > 0 else 1.0
    scale_avg = (scale_x + scale_y) / 2.0  # Arithmetic mean for font sizes
    scale_geom = (scale_x * scale_y) ** 0.5  # Geometric mean for visual elements (better for aspect ratio)
    
    # Relative position and size (normalized to parent)
    rel_x = sub_x_orig - parent_x_orig
    rel_y = sub_y_orig - parent_y_orig
    rel_x_norm = rel_x / parent_w_orig if parent_w_orig > 0 else 0
    rel_y_norm = rel_y / parent_h_orig if parent_h_orig > 0 else 0
    rel_w_norm = sub_w_orig / parent_w_orig if parent_w_orig > 0 else 0
    rel_h_norm = sub_h_orig / parent_h_orig if parent_h_orig > 0 else 0
    
    # Apply transformation to new parent
    # Strategy:
    # 1. Visual elements (images, vectors, shapes) that are direct children of the root frame:
    #    preserve aspect ratio using uniform scaling
    # 2. Visual elements inside layout containers (frames, groups): scale proportionally
    #    to maintain layout consistency within the container
    # 3. Text elements: scale proportionally (width/height independently) to fit container
    # 4. Layout containers (frames, groups): scale proportionally to maintain relative layout
    
    # Check if parent is the root frame (has no parent or parent is the source frame)
    # For now, we'll use proportional scaling for all elements inside containers to maintain layout
    # Only preserve aspect ratio for top-level visual elements if needed
    
    # Use proportional scaling for all elements to maintain relative layout
    # This ensures sub-children align correctly within their parents
    sub_x_new = parent_x_new + rel_x_norm * parent_w_new
    sub_y_new = parent_y_new + rel_y_norm * parent_h_new
    sub_w_new = rel_w_norm * parent_w_new
    sub_h_new = rel_h_norm * parent_h_new
    
    # Create transformed sub-child (deep copy to avoid modifying original)
    import copy
    transformed = copy.deepcopy(sub_child)
    
    # Update bounds - CRITICAL: ensure bounds dict exists and is properly updated
    # Store absolute coordinates (frame-relative) - the import plugin will convert to parent-relative
    # The import plugin expects absolute coordinates and converts them: figmaNode.x = bounds.x - parentOrigin.x
    if "bounds" not in transformed:
        transformed["bounds"] = {}
    # Store absolute coordinates (frame-relative), not parent-relative
    # The import plugin handles the conversion to parent-relative coordinates
    transformed["bounds"]["x"] = float(sub_x_new)
    transformed["bounds"]["y"] = float(sub_y_new)
    transformed["bounds"]["width"] = float(sub_w_new)
    transformed["bounds"]["height"] = float(sub_h_new)
    
    # Preserve all other properties from original (visibility, opacity, characters, etc.)
    # These are already copied in deepcopy, but explicitly ensure they're preserved
    
    # Scale font size if present (for text nodes)
    # Use geometric mean for text font sizes to better match proportional scaling
    # when parent scales non-uniformly
    if "fontSize" in transformed:
        # For text that scales proportionally, use geometric mean to maintain readability
        # while accounting for non-uniform parent scaling
        text_scale = scale_geom if abs(scale_x - scale_y) > 0.1 else scale_avg
        transformed["fontSize"] = float(transformed["fontSize"]) * text_scale
    
    # Scale line height if present
    if "lineHeight" in transformed:
        if isinstance(transformed["lineHeight"], (int, float)):
            text_scale = scale_geom if abs(scale_x - scale_y) > 0.1 else scale_avg
            transformed["lineHeight"] = float(transformed["lineHeight"]) * text_scale
    
    # Scale letter spacing if present
    if "letterSpacing" in transformed:
        if isinstance(transformed["letterSpacing"], (int, float)):
            text_scale = scale_geom if abs(scale_x - scale_y) > 0.1 else scale_avg
            transformed["letterSpacing"] = float(transformed["letterSpacing"]) * text_scale
    
    # Scale padding if present
    if "padding" in transformed and isinstance(transformed["padding"], dict):
        for key in ["top", "right", "bottom", "left"]:
            if key in transformed["padding"]:
                if isinstance(transformed["padding"][key], (int, float)):
                    if key in ["top", "bottom"]:
                        transformed["padding"][key] = float(transformed["padding"][key]) * scale_y
                    else:  # left, right
                        transformed["padding"][key] = float(transformed["padding"][key]) * scale_x
    
    # Scale item spacing if present
    if "itemSpacing" in transformed:
        if isinstance(transformed["itemSpacing"], (int, float)):
            # Item spacing typically scales with average
            transformed["itemSpacing"] = float(transformed["itemSpacing"]) * scale_avg
    
    # Recursively transform sub-children if they exist
    # Always create a new children list (don't reuse existing)
    if "children" in sub_child and isinstance(sub_child["children"], list):
        transformed["children"] = []
        
        for grandchild in sub_child["children"]:
            if grandchild.get("visible", True):
                # Recursively transform grandchildren
                # Use the transformed sub-child as the new parent
                transformed_grandchild = transform_sub_children(
                    grandchild,
                    (sub_x_orig, sub_y_orig, sub_w_orig, sub_h_orig),  # Original parent (this sub-child)
                    (sub_x_new, sub_y_new, sub_w_new, sub_h_new),      # New parent (transformed sub-child)
                    preserve_other_props
                )
                transformed["children"].append(transformed_grandchild)
    elif "children" in transformed:
        # Remove children if they exist but shouldn't (sub_child had no children)
        del transformed["children"]
    
    return transformed


def predict_layout_gnn(
    model_path: str,
    source_json: dict,
    target_w: float,
    target_h: float,
    device: str = None
) -> List[Dict[str, Any]]:
    """Predict new layout using trained GNN.
    
    First predicts 1st generation children, then recursively transforms sub-children
    based on relative positions/dimensions in original parent widgets.
    
    Args:
        model_path: Path to trained model
        source_json: Source frame JSON
        target_w: Target width
        target_h: Target height
        device: Device to use
    
    Returns:
        List of predictions with new positions and sizes, including transformed sub-children
    """
    if device is None:
        device = 'cuda' if torch.cuda.is_available() else 'cpu'
    
    # Load model
    checkpoint = torch.load(model_path, map_location=device)
    config = checkpoint['model_config']
    
    model = LayoutGNN(**config).to(device)
    model.load_state_dict(checkpoint['model_state_dict'])
    model.eval()
    
    # Extract source frame info
    def safe_bounds(node):
        b = node.get("bounds") or {}
        return (
            float(b.get("x", 0.0)),
            float(b.get("y", 0.0)),
            float(b.get("width", 0.0)),
            float(b.get("height", 0.0)),
        )
    
    src_x, src_y, src_w, src_h = safe_bounds(source_json)
    
    if src_w <= 0 or src_h <= 0:
        raise ValueError("Invalid source frame dimensions")
    
    # Extract direct children (1st generation only)
    # Sort by name to ensure consistent, deterministic ordering
    # This makes inference permutation-invariant (same results regardless of JSON order)
    children_data = []
    for child in source_json.get("children", []):
        if not child.get("visible", True):
            continue
        
        child_x, child_y, child_w, child_h = safe_bounds(child)
        if child_w <= 0 or child_h <= 0:
            continue
        
        rel_x = child_x - src_x
        rel_y = child_y - src_y
        
        x_norm = rel_x / src_w
        y_norm = rel_y / src_h
        w_norm = child_w / src_w
        h_norm = child_h / src_h
        
        children_data.append({
            "id": child.get("id", ""),
            "name": child.get("name", ""),
            "type": child.get("type", ""),
            "x_norm": x_norm,
            "y_norm": y_norm,
            "w_norm": w_norm,
            "h_norm": h_norm,
            "raw_child": child  # Keep original for sub-child transformation
        })
    
    if len(children_data) == 0:
        return []
    
    # Sort children by name for consistent, deterministic ordering
    # This ensures the same graph structure and prediction mapping regardless of input order
    children_data.sort(key=lambda c: c.get("name", ""))
    
    # Prepare node features
    n = len(children_data)
    node_features = []
    positions = []
    
    for child_data in children_data:
        # Features: [w, h, w_target, h_target, w_i, h_i, x_i, y_i]
        features = [
            src_w,
            src_h,
            target_w,
            target_h,
            child_data["w_norm"],
            child_data["h_norm"],
            child_data["x_norm"],
            child_data["y_norm"]
        ]
        node_features.append(features)
        positions.append([child_data["x_norm"], child_data["y_norm"]])
    
    node_features = np.array(node_features, dtype=np.float32)
    
    # CRITICAL: Normalize features using the same stats as training
    # This was missing and caused the model to receive unnormalized features,
    # leading to poor predictions (all widgets getting similar positions)
    if 'feature_stats' in checkpoint:
        feature_stats = checkpoint['feature_stats']
        feature_cols = ['w', 'h', 'w_target', 'h_target', 'w_i', 'h_i', 'x_i', 'y_i']
        for i, col in enumerate(feature_cols):
            mean = feature_stats.get(f'{col}_mean', 0.0)
            std = feature_stats.get(f'{col}_std', 1.0)
            if std > 1e-8:  # Avoid division by zero
                node_features[:, i] = (node_features[:, i] - mean) / std
    else:
        # Fallback: warn if feature stats are missing (old model)
        import warnings
        warnings.warn(
            "Model checkpoint missing 'feature_stats'. Features will not be normalized. "
            "This may cause poor predictions. Please retrain the model to include feature stats.",
            UserWarning
        )
    
    node_features = torch.tensor(node_features, dtype=torch.float32).to(device)
    positions = np.array(positions)
    
    # Build graph
    edge_index, _ = build_spatial_graph(positions, k=min(5, n-1))
    edge_index = edge_index.to(device)
    
    # Predict
    with torch.no_grad():
        predictions = model(node_features, edge_index)
        predictions = predictions.cpu().numpy()
    
    # Convert to output format and transform sub-children
    results = []
    for i, child_data in enumerate(children_data):
        x_norm_new, y_norm_new, w_norm_new, h_norm_new = predictions[i]
        
        # Convert to pixels
        x_new = x_norm_new * target_w
        y_new = y_norm_new * target_h
        w_new = w_norm_new * target_w
        h_new = h_norm_new * target_h
        
        # Get original parent bounds (these are frame-relative coordinates)
        original_child = child_data["raw_child"]
        orig_x, orig_y, orig_w, orig_h = safe_bounds(original_child)
        
        # Transform sub-children if they exist
        # Note: x_new, y_new are already frame-relative (normalized then converted to pixels)
        # orig_x, orig_y are also frame-relative
        transformed_children = []
        if "children" in original_child and isinstance(original_child["children"], list):
            for sub_child in original_child["children"]:
                if sub_child.get("visible", True):
                    # Transform based on parent's transformation
                    # Both original and new bounds are frame-relative
                    transformed_sub = transform_sub_children(
                        sub_child,
                        (orig_x, orig_y, orig_w, orig_h),  # Original parent bounds (frame-relative)
                        (x_new, y_new, w_new, h_new)       # New parent bounds (frame-relative)
                    )
                    transformed_children.append(transformed_sub)
        
        result = {
            "id": child_data["id"],
            "name": child_data.get("name", ""),
            "type": child_data["type"],
            "x": float(x_new),
            "y": float(y_new),
            "w": float(w_new),
            "h": float(h_new),
            "x_norm": float(x_norm_new),
            "y_norm": float(y_norm_new),
            "w_norm": float(w_norm_new),
            "h_norm": float(h_norm_new),
        }
        
        # Add transformed sub-children if any
        if transformed_children:
            result["children"] = transformed_children
        
        results.append(result)
    
    # Results are already sorted by name (same order as children_data)
    # This ensures consistent output regardless of input JSON order
    # The GNN predictions are permutation-invariant (same graph = same predictions),
    # but sorting by name ensures deterministic mapping back to children
    return results


def predict_bg_slots_gnn(
    model_path: str,
    input_vec: List[float],
    device: Optional[str] = None,
) -> np.ndarray:
    """Run inference for a background-slot checkpoint (one pair, flat ``input`` vector).

    Returns an array of shape ``(4, 4)`` with rows ordered as slots 5, 8, 9, 10 and columns
    ``(x, y, w, h)`` in target-canvas normalization (same as dataset ``output`` layout).
    """
    if device is None:
        device = "cuda" if torch.cuda.is_available() else "cpu"
    checkpoint = torch.load(model_path, map_location=device)
    if checkpoint.get("dataset_type") != "bg_slots":
        raise ValueError(
            "Checkpoint is not a bg_slots model (dataset_type missing or differs). "
            "Use predict_layout_gnn for figma_children checkpoints."
        )
    config = checkpoint["model_config"]
    model = LayoutGNN(**config).to(device)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()
    feature_stats = checkpoint.get("feature_stats") or {}

    g = pair_flat_vectors_to_graph(
        input_vec,
        [0.0] * (NUM_BG_SLOT_NODES * 4),
        pair_id="inference",
        normalize_features=bool(feature_stats),
        feature_stats=feature_stats if feature_stats else None,
    )
    x = g.x.to(device)
    edge_index = g.edge_index.to(device)
    with torch.no_grad():
        pred = model(x, edge_index).cpu().numpy()
    return pred.reshape(NUM_BG_SLOT_NODES, 4)


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Train GNN model")
    src = parser.add_mutually_exclusive_group(required=True)
    src.add_argument("--train-csv", help="Training CSV path (legacy Figma-child graphs)")
    src.add_argument(
        "--train-json",
        help="Dataset_bg_gnn_dataset.json path (four bg slot nodes per pair)",
    )
    parser.add_argument(
        "--model-out",
        default="models/gnn_layout_model.pt",
        help="Model output path",
    )
    parser.add_argument("--epochs", type=int, default=100, help="Epochs")
    parser.add_argument("--batch-size", type=int, default=2048, help="Batch size")
    parser.add_argument("--lr", type=float, default=0.001, help="Learning rate")
    parser.add_argument("--val-split", type=float, default=0.2, help="Val split")
    parser.add_argument("--split-seed", type=int, default=42, help="Shuffle seed (bg JSON)")
    parser.add_argument("--weight-decay", type=float, default=1e-5, help="Weight decay")
    parser.add_argument("--grad-clip", type=float, default=1.0, help="Grad clip (0=off)")
    parser.add_argument("--patience", type=int, default=20, help="Early stop patience")
    parser.add_argument("--lr-patience", type=int, default=10, help="LR patience")
    parser.add_argument("--lr-factor", type=float, default=0.5, help="LR factor")
    parser.add_argument("--min-lr", type=float, default=1e-6, help="Min LR")
    parser.add_argument("--resume-from", type=str, default=None, help="Resume checkpoint")

    args = parser.parse_args()

    train_gnn(
        train_csv=args.train_csv,
        train_json=args.train_json,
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
        split_seed=args.split_seed,
    )