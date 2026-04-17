"""
Set Transformer companion for residual refinement of GNN layout predictions.

Learns per-widget residuals: final = gnn_pred + delta.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional


class LayoutSetTransformer(nn.Module):
    """Transformer that refines GNN predictions via residual correction.

    Input: [B, N, 12] = base features (8) + GNN pred (4)
    Output: [B, N, 4] = residual [dx, dy, dw, dh]
    """

    def __init__(
        self,
        input_dim: int = 12,
        hidden_dim: int = 256,
        num_layers: int = 4,
        num_heads: int = 8,
        ff_mult: int = 4,
        output_dim: int = 4,
        dropout: float = 0.05,
    ):
        super().__init__()
        self.input_dim = input_dim
        self.hidden_dim = hidden_dim
        self.num_layers = num_layers
        self.num_heads = num_heads
        self.ff_mult = ff_mult
        self.output_dim = output_dim
        self.dropout = dropout

        self.input_proj = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.LeakyReLU(negative_slope=0.05, inplace=True),
        )

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=hidden_dim,
            nhead=num_heads,
            dim_feedforward=hidden_dim * ff_mult,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)

        self.output_head = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.LeakyReLU(negative_slope=0.05, inplace=True),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, output_dim),
        )

    def forward(
        self,
        x: torch.Tensor,
        src_key_padding_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """
        Args:
            x: [B, N, input_dim] widget features (base + GNN pred).
            src_key_padding_mask: [B, N] boolean, True for padded positions.

        Returns:
            [B, N, output_dim] residual corrections.
        """
        h = self.input_proj(x)
        h = self.encoder(h, src_key_padding_mask=src_key_padding_mask)
        return self.output_head(h)


def init_companion_weights(model: nn.Module) -> None:
    """Kaiming init for Linear layers, ones/zeros for LayerNorm."""
    for m in model.modules():
        if isinstance(m, nn.Linear):
            nn.init.kaiming_uniform_(m.weight, mode="fan_in", nonlinearity="leaky_relu")
            if m.bias is not None:
                nn.init.zeros_(m.bias)
        elif isinstance(m, nn.LayerNorm):
            nn.init.ones_(m.weight)
            nn.init.zeros_(m.bias)


# ---------------------------------------------------------------------------
# Loss and metric helpers
# ---------------------------------------------------------------------------


def masked_smooth_l1_loss(
    pred: torch.Tensor,
    target: torch.Tensor,
    mask: torch.Tensor,
    beta: float = 0.1,
) -> torch.Tensor:
    """Smooth-L1 loss ignoring padded positions.

    Args:
        pred:   [B, N, 4]
        target: [B, N, 4]
        mask:   [B, N]  True where padded (to be ignored).
        beta:   threshold for smooth-L1.

    Returns:
        Scalar loss averaged over valid elements.
    """
    valid = ~mask  # [B, N]
    n_valid = valid.sum()
    if n_valid == 0:
        return pred.sum() * 0.0

    valid_3d = valid.unsqueeze(-1).expand_as(pred)  # [B, N, 4]
    loss = F.smooth_l1_loss(pred, target, reduction="none", beta=beta)  # [B, N, 4]
    return (loss * valid_3d).sum() / (n_valid * pred.size(-1))


def masked_mse(
    pred: torch.Tensor,
    target: torch.Tensor,
    mask: torch.Tensor,
) -> torch.Tensor:
    """MSE over valid (non-padded) positions."""
    valid = ~mask
    n_valid = valid.sum()
    if n_valid == 0:
        return pred.sum() * 0.0
    valid_3d = valid.unsqueeze(-1).expand_as(pred)
    sq = (pred - target) ** 2
    return (sq * valid_3d).sum() / (n_valid * pred.size(-1))


def masked_mae(
    pred: torch.Tensor,
    target: torch.Tensor,
    mask: torch.Tensor,
) -> torch.Tensor:
    """MAE over valid (non-padded) positions."""
    valid = ~mask
    n_valid = valid.sum()
    if n_valid == 0:
        return pred.sum() * 0.0
    valid_3d = valid.unsqueeze(-1).expand_as(pred)
    ae = (pred - target).abs()
    return (ae * valid_3d).sum() / (n_valid * pred.size(-1))
