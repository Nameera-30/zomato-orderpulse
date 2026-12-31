"""Day 10: file-based model registry: artifacts/models/v{n}/ plus a 'promoted' pointer."""
from __future__ import annotations

import json
import pickle
import re
from pathlib import Path
from typing import Any

import torch
from torch import nn

from orderpulse.models.network import OrderPulseNet


class ModelRegistry:
    """Save, promote and load versioned models."""

    def __init__(self, root: str | Path = "artifacts/models") -> None:
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)

    def versions(self) -> list[int]:
        found = []
        for p in self.root.iterdir():
            m = re.fullmatch(r"v(\d+)", p.name)
            if p.is_dir() and m:
                found.append(int(m.group(1)))
        return sorted(found)

    def save(self, model: nn.Module, config: dict[str, Any], metrics: dict[str, Any],
             calibration: dict[str, Any], encoders: dict[str, Any]) -> str:
        """Write model.pt, config/metrics/calibration JSON and encoders.pkl to a new version."""
        version = f"v{(self.versions() or [0])[-1] + 1}"
        d = self.root / version
        d.mkdir()
        torch.save(model.state_dict(), d / "model.pt")
        for name, obj in (("config.json", config), ("metrics.json", metrics),
                          ("calibration.json", calibration)):
            (d / name).write_text(json.dumps(obj, indent=1), encoding="utf-8")
        with open(d / "encoders.pkl", "wb") as f:
            pickle.dump(encoders, f)
        return version

    def promote(self, version: str) -> None:
        if not (self.root / version).is_dir():
            raise FileNotFoundError(version)
        (self.root / "promoted.json").write_text(
            json.dumps({"version": version}), encoding="utf-8")

    def promoted(self) -> str | None:
        p = self.root / "promoted.json"
        return json.loads(p.read_text(encoding="utf-8"))["version"] if p.exists() else None

    def load(self, version: str | None = None
             ) -> tuple[nn.Module, dict[str, Any], dict[str, Any], dict[str, Any]]:
        """Return (model in eval mode, config, calibration, encoders)."""
        version = version or self.promoted()
        if version is None:
            raise FileNotFoundError("no promoted model yet")
        d = self.root / version
        config = json.loads((d / "config.json").read_text(encoding="utf-8"))
        calibration = json.loads((d / "calibration.json").read_text(encoding="utf-8"))
        with open(d / "encoders.pkl", "rb") as f:
            enc = pickle.load(f)
        model = OrderPulseNet(enc["cardinality"], len(enc["dense_cols"]),
                              use_text=config["use_text"])
        model.load_state_dict(torch.load(d / "model.pt", map_location="cpu", weights_only=True))
        model.eval()
        return model, config, calibration, enc