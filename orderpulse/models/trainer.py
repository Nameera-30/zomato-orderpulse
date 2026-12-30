"""Day 8: Trainer with AdamW, LR scheduling, clipping, early stopping, checkpointing."""
from __future__ import annotations

import random
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import average_precision_score, f1_score, mean_absolute_error
from torch import nn

from orderpulse.models.baselines import best_threshold
from orderpulse.models.dataset import OrderDataset, load_encoders, load_table, make_loader
from orderpulse.models.network import OrderPulseNet

try:
    from torch.utils.tensorboard import SummaryWriter
except Exception:  # TensorBoard is optional
    SummaryWriter = None  # type: ignore[assignment,misc]


@dataclass
class TrainConfig:
    """All knobs for one training run (logged to reports/experiments.csv)."""

    run_name: str = "run1"
    epochs: int = 40
    batch_size: int = 512
    lr: float = 1e-3
    weight_decay: float = 1e-4
    huber_delta: float = 5.0
    lambda_reg: float = 1.0
    lambda_cls: float = 5.0
    patience: int = 5
    grad_clip: float = 1.0
    scheduler: str = "plateau"  # "plateau" or "onecycle"
    num_workers: int = 0
    use_text: bool = True
    seed: int = 42


def set_seed(seed: int) -> None:
    """Seed Python, NumPy and PyTorch for reproducible runs."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


class EarlyStopping:
    """Stop when validation loss has not improved for `patience` epochs."""

    def __init__(self, patience: int, min_delta: float = 1e-4) -> None:
        self.patience, self.min_delta = patience, min_delta
        self.best, self.bad = float("inf"), 0

    def step(self, value: float) -> bool:
        """Record a value; return True if it is a new best."""
        if value < self.best - self.min_delta:
            self.best, self.bad = value, 0
            return True
        self.bad += 1
        return False

    @property
    def should_stop(self) -> bool:
        return self.bad >= self.patience


class Checkpointer:
    """Keep the best model weights on disk."""

    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)

    def save(self, model: nn.Module) -> None:
        torch.save(model.state_dict(), self.path)

    def load(self, model: nn.Module) -> None:
        model.load_state_dict(torch.load(self.path, map_location="cpu", weights_only=True))


def evaluate_arrays(y_reg: np.ndarray, p_reg: np.ndarray,
                    y_cls: np.ndarray, p_cls: np.ndarray) -> dict[str, float]:
    """MAE, RMSE, PR-AUC and F1 at the best-F1 threshold."""
    thr = best_threshold(y_cls, p_cls)
    return {
        "MAE": float(mean_absolute_error(y_reg, p_reg)),
        "RMSE": float(np.sqrt(np.mean((y_reg - p_reg) ** 2))),
        "PR_AUC": float(average_precision_score(y_cls, p_cls)),
        "F1": float(f1_score(y_cls, p_cls >= thr)),
        "threshold": thr,
    }


class Trainer:
    """Train OrderPulseNet on the train split, early-stop on the val split."""

    def __init__(self, cfg: TrainConfig, train_ds: OrderDataset, val_ds: OrderDataset,
                 enc: dict[str, Any]) -> None:
        set_seed(cfg.seed)
        self.cfg = cfg
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.model = OrderPulseNet(
            enc["cardinality"], len(enc["dense_cols"]), use_text=cfg.use_text
        ).to(self.device)

        n_pos = float(train_ds.y_cls.sum())
        self.pos_weight = (len(train_ds) - n_pos) / max(n_pos, 1.0)  # w+ = N_neg / N_pos
        self.reg_loss = nn.HuberLoss(delta=cfg.huber_delta)
        self.cls_loss = nn.BCEWithLogitsLoss(
            pos_weight=torch.tensor([self.pos_weight], device=self.device))

        self.train_loader = make_loader(train_ds, cfg.batch_size, True, cfg.num_workers)
        self.val_loader = make_loader(val_ds, cfg.batch_size, False, cfg.num_workers)
        self.opt = torch.optim.AdamW(self.model.parameters(), lr=cfg.lr,
                                     weight_decay=cfg.weight_decay)
        if cfg.scheduler == "onecycle":
            self.sched: Any = torch.optim.lr_scheduler.OneCycleLR(
                self.opt, max_lr=cfg.lr * 3, epochs=cfg.epochs,
                steps_per_epoch=len(self.train_loader))
        else:
            self.sched = torch.optim.lr_scheduler.ReduceLROnPlateau(
                self.opt, factor=0.5, patience=2)

    def _epoch(self, loader: Any, train: bool) -> dict[str, Any]:
        c = self.cfg
        self.model.train(train)
        reg_sum = cls_sum = 0.0
        n = 0
        out: dict[str, list[np.ndarray]] = {"pr": [], "pp": [], "yr": [], "yc": []}
        with torch.enable_grad() if train else torch.no_grad():
            for batch in loader:
                batch = {k: v.to(self.device, non_blocking=True) for k, v in batch.items()}
                delay, logit = self.model(batch)
                l_reg = self.reg_loss(delay, batch["y_reg"])
                l_cls = self.cls_loss(logit, batch["y_cls"])
                if train:
                    loss = c.lambda_reg * l_reg + c.lambda_cls * l_cls
                    self.opt.zero_grad(set_to_none=True)
                    loss.backward()
                    nn.utils.clip_grad_norm_(self.model.parameters(), c.grad_clip)
                    self.opt.step()
                    if c.scheduler == "onecycle":
                        self.sched.step()
                else:
                    out["pr"].append(delay.cpu().numpy())
                    out["pp"].append(torch.sigmoid(logit).cpu().numpy())
                    out["yr"].append(batch["y_reg"].cpu().numpy())
                    out["yc"].append(batch["y_cls"].cpu().numpy())
                bs = len(delay)
                reg_sum += l_reg.item() * bs
                cls_sum += l_cls.item() * bs
                n += bs
        result: dict[str, Any] = {"reg": reg_sum / n, "cls": cls_sum / n}
        if not train:
            result["metrics"] = evaluate_arrays(
                np.concatenate(out["yr"]), np.concatenate(out["pr"]),
                np.concatenate(out["yc"]).astype(int), np.concatenate(out["pp"]))
        return result

    def fit(self) -> dict[str, Any]:
        """Train with early stopping; restore and return the best epoch's metrics."""
        c = self.cfg
        writer = SummaryWriter(f"runs/{c.run_name}") if SummaryWriter else None
        ckpt = Checkpointer(f"artifacts/models/_tmp/{c.run_name}.pt")
        stopper = EarlyStopping(c.patience)
        best: dict[str, Any] = {}
        for epoch in range(1, c.epochs + 1):
            tr = self._epoch(self.train_loader, train=True)
            va = self._epoch(self.val_loader, train=False)
            val_total = c.lambda_reg * va["reg"] + c.lambda_cls * va["cls"]
            if c.scheduler == "plateau":
                self.sched.step(val_total)
            if stopper.step(val_total):
                ckpt.save(self.model)
                best = {**va["metrics"], "best_epoch": epoch, "val_loss": val_total}
            m = va["metrics"]
            lr_now = self.opt.param_groups[0]["lr"]
            print(f"ep {epoch:2d} | train reg {tr['reg']:.3f} cls {tr['cls']:.3f} | "
                  f"val reg {va['reg']:.3f} cls {va['cls']:.3f} | MAE {m['MAE']:.3f} "
                  f"PR-AUC {m['PR_AUC']:.3f} F1 {m['F1']:.3f} | lr {lr_now:.1e}")
            if writer:
                writer.add_scalars("loss/reg", {"train": tr["reg"], "val": va["reg"]}, epoch)
                writer.add_scalars("loss/cls", {"train": tr["cls"], "val": va["cls"]}, epoch)
                writer.add_scalar("val/MAE", m["MAE"], epoch)
                writer.add_scalar("val/PR_AUC", m["PR_AUC"], epoch)
            if stopper.should_stop:
                print(f"early stop at epoch {epoch}")
                break
        ckpt.load(self.model)
        if writer:
            writer.close()
        return best


def main() -> None:
    """Train one run with the default config and log it to reports/experiments.csv."""
    cfg = TrainConfig()
    enc = load_encoders()
    table = load_table()
    train_ds = OrderDataset("train", enc, table)
    val_ds = OrderDataset("val", enc, table)
    print(f"train {len(train_ds)} | val {len(val_ds)} | device cpu/gpu auto")
    trainer = Trainer(cfg, train_ds, val_ds, enc)
    print(f"pos_weight (N_neg/N_pos) = {trainer.pos_weight:.2f}")
    best = trainer.fit()
    print("\nBEST (validation):", {k: round(v, 4) for k, v in best.items()})

    path = Path("reports/experiments.csv")
    path.parent.mkdir(exist_ok=True)
    row = {**asdict(cfg), **{f"val_{k}": v for k, v in best.items()}}
    pd.DataFrame([row]).to_csv(path, mode="a", header=not path.exists(), index=False)


if __name__ == "__main__":
    main()