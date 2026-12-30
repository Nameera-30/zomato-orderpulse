"""Day 7: OrderPulseNet, a multi-input, two-head network (PRD 5.8)."""
from __future__ import annotations

import torch
from torch import nn

from orderpulse.features.prepare import CAT_COLS

EMB_DIMS = {"restaurant_id": 24, "zone_id": 12, "rider_id": 16}


def emb_dim(name: str, cardinality: int) -> int:
    """Embedding size: fixed for big IDs, else min(50, (k + 1) // 2)."""
    return EMB_DIMS.get(name, min(50, (cardinality + 1) // 2))


class OrderPulseNet(nn.Module):
    """Entity embeddings + dense features + note embedding -> shared trunk -> 2 heads.

    Index 0 of every embedding is 'unknown' (padding_idx=0, stays at zeros), so IDs
    never seen in training do not crash inference.
    """

    def __init__(self, cardinality: dict[str, int], n_dense: int, text_dim: int = 384,
                 use_text: bool = True, dropout1: float = 0.3, dropout2: float = 0.2) -> None:
        super().__init__()
        self.embeds = nn.ModuleList(
            nn.Embedding(cardinality[c], emb_dim(c, cardinality[c]), padding_idx=0)
            for c in CAT_COLS
        )
        self.dense_bn = nn.BatchNorm1d(n_dense)
        self.text_proj = nn.Linear(text_dim, 32) if use_text else None
        in_dim = (sum(e.embedding_dim for e in self.embeds) + n_dense
                  + (32 if use_text else 0))
        self.trunk = nn.Sequential(
            nn.Linear(in_dim, 256), nn.BatchNorm1d(256), nn.ReLU(), nn.Dropout(dropout1),
            nn.Linear(256, 128), nn.BatchNorm1d(128), nn.ReLU(), nn.Dropout(dropout2),
        )
        self.head_reg = nn.Linear(128, 1)
        self.head_cls = nn.Linear(128, 1)

    def forward(self, batch: dict[str, torch.Tensor]) -> tuple[torch.Tensor, torch.Tensor]:
        """Return (delay_min [B], breach_logit [B])."""
        cat = batch["cat"]
        parts = [emb(cat[:, i]) for i, emb in enumerate(self.embeds)]
        parts.append(self.dense_bn(batch["dense"]))
        if self.text_proj is not None:
            parts.append(self.text_proj(batch["text"]))
        h = self.trunk(torch.cat(parts, dim=1))
        return self.head_reg(h).squeeze(-1), self.head_cls(h).squeeze(-1)