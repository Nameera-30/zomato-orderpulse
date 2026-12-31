"""Batch prediction helper shared by experiments, calibration and the API."""
from __future__ import annotations

import numpy as np
import torch
from torch import nn

from orderpulse.models.dataset import OrderDataset, make_loader


@torch.no_grad()
def predict_arrays(model: nn.Module, ds: OrderDataset,
                   batch_size: int = 2048) -> dict[str, np.ndarray]:
    """Run the model over a dataset; return delay, logit and both labels as arrays."""
    model.eval()
    device = next(model.parameters()).device
    out: dict[str, list[np.ndarray]] = {"delay": [], "logit": [], "y_reg": [], "y_cls": []}
    for batch in make_loader(ds, batch_size, shuffle=False):
        batch = {k: v.to(device) for k, v in batch.items()}
        delay, logit = model(batch)
        out["delay"].append(delay.cpu().numpy())
        out["logit"].append(logit.cpu().numpy())
        out["y_reg"].append(batch["y_reg"].cpu().numpy())
        out["y_cls"].append(batch["y_cls"].cpu().numpy())
    return {k: np.concatenate(v) for k, v in out.items()}