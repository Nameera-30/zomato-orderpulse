"""Day 10: train final model -> calibrate -> cost threshold -> test once -> register."""
from __future__ import annotations

import argparse
import json
from dataclasses import asdict
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, f1_score

from orderpulse.models.baselines import best_threshold
from orderpulse.models.calibration import TemperatureScaler, ece, plot_reliability, sigmoid
from orderpulse.models.dataset import OrderDataset, load_encoders, load_table
from orderpulse.models.experiments import set_pos_weight
from orderpulse.models.inference import predict_arrays
from orderpulse.models.registry import ModelRegistry
from orderpulse.models.threshold import best_tau, plot_cost, savings_table
from orderpulse.models.trainer import TrainConfig, Trainer

FIG = Path("reports/figures")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--delta", type=float, default=5.0)
    ap.add_argument("--pos-mult", type=float, default=1.0)
    ap.add_argument("--lambda-cls", type=float, default=5.0)
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--no-text", action="store_true")
    a = ap.parse_args()

    enc, table = load_encoders(), load_table()
    ds = {k: OrderDataset(k, enc, table) for k in ("train", "val", "test")}
    df = {k: table[table["split"] == k].reset_index(drop=True) for k in ("val", "test")}
    cfg = TrainConfig(run_name="final", epochs=a.epochs, huber_delta=a.delta,
                      lambda_cls=a.lambda_cls, use_text=not a.no_text)
    trainer = Trainer(cfg, ds["train"], ds["val"], enc)
    w = set_pos_weight(trainer, a.pos_mult)
    print(f"training final model | delta={a.delta} pos_weight={w:.2f} lambda_cls={a.lambda_cls}")
    best = trainer.fit()
    model = trainer.model

    val, test = predict_arrays(model, ds["val"]), predict_arrays(model, ds["test"])
    yv, yt = val["y_cls"].astype(int), test["y_cls"].astype(int)

    # 1) Calibration, fitted on validation only
    p_raw_v, p_raw_t = sigmoid(val["logit"]), sigmoid(test["logit"])
    cands = {"T only": TemperatureScaler().fit(val["logit"], yv),
             "T + bias": TemperatureScaler(with_bias=True).fit(val["logit"], yv)}
    ece_val = {k: ece(yv, s.transform(val["logit"])) for k, s in cands.items()}
    name = "T only" if ece_val["T only"] <= 0.05 else "T + bias"
    scaler = cands[name]
    pv, pt = scaler.transform(val["logit"]), scaler.transform(test["logit"])
    print(f"ECE val: raw {ece(yv, p_raw_v):.4f} | T only {ece_val['T only']:.4f} "
          f"| T+bias {ece_val['T + bias']:.4f} -> using '{name}' (T={scaler.T:.3f}, b={scaler.b:.3f})")

    # 2) Cost-based threshold (validation), savings (test)
    tau = best_tau(yv, pv)
    sav = savings_table(yv, pv, yt, pt)
    thr_f1 = best_threshold(yv, pv)

    # 3) Test metrics (the one and only look at the test split)
    err = test["delay"] - test["y_reg"]
    metrics = {
        "MAE": float(np.abs(err).mean()), "RMSE": float(np.sqrt((err ** 2).mean())),
        "PR_AUC": float(average_precision_score(yt, test["logit"])),
        "F1_at_cost_tau": float(f1_score(yt, pt >= tau)),
        "F1_at_best_F1_thr": float(f1_score(yt, pt >= thr_f1)),
        "tau_star": tau, "ECE_raw": ece(yt, p_raw_t), "ECE_calibrated": ece(yt, pt),
        "best_epoch": int(best["best_epoch"]), "val_MAE": float(best["MAE"]),
        "savings": sav.to_dict("records"),
    }

    # 4) Error by slice
    ae = pd.DataFrame({"abs_err": np.abs(err),
                       "weather": df["test"]["weather"].astype(str).to_numpy(),
                       "festival": df["test"]["is_festival"].astype(bool).to_numpy()})
    by_w = ae.groupby("weather")["abs_err"].agg(["mean", "count"]).round(3)
    by_f = ae.groupby("festival")["abs_err"].agg(["mean", "count"]).round(3)
    print("\nTest MAE by weather:\n" + by_w.to_string())
    print("\nTest MAE by festival:\n" + by_f.to_string())
    Path("reports").mkdir(exist_ok=True)
    pd.concat([by_w.assign(slice="weather"), by_f.assign(slice="festival")]
              ).to_csv("reports/slice_errors.csv")

    # 5) Figures
    plot_reliability(yt, {"Before scaling": p_raw_t, f"After ({name})": pt},
                     FIG / "reliability.png")
    plot_cost(yv, pv, tau, FIG / "cost_curve.png")

    # 6) Register and promote
    reg = ModelRegistry()
    version = reg.save(
        model,
        {**asdict(cfg), "pos_weight": w, "n_dense": len(enc["dense_cols"])},
        metrics,
        {"method": name, "T": scaler.T, "bias": scaler.b, "tau_star": tau,
         "ece_val": ece_val},
        enc,
    )
    reg.promote(version)
    print(f"\nsaved + promoted {version}")

    # 7) Gate-check summary
    try:
        with open("reports/baselines.json", encoding="utf-8") as f:
            base = min(r["MAE"] for r in json.load(f).values())
        gain = 1 - metrics["MAE"] / base
    except FileNotFoundError:
        base, gain = float("nan"), float("nan")
    checks = [
        ("MAE <= 4.0", metrics["MAE"], metrics["MAE"] <= 4.0),
        ("RMSE <= 6.0", metrics["RMSE"], metrics["RMSE"] <= 6.0),
        ("PR-AUC >= 0.70", metrics["PR_AUC"], metrics["PR_AUC"] >= 0.70),
        ("F1 >= 0.65 (at cost tau*)", metrics["F1_at_cost_tau"], metrics["F1_at_cost_tau"] >= 0.65),
        ("ECE <= 0.05 (calibrated)", metrics["ECE_calibrated"], metrics["ECE_calibrated"] <= 0.05),
        (f"MAE >= 8% below best baseline ({base:.2f})", gain, gain >= 0.08),
    ]
    print("\nGATE-CHECK (test set)")
    for label, value, ok in checks:
        print(f"  {'PASS' if ok else 'FAIL'}  {label:42s} {value:.3f}")
    print(f"\nF1 at best-F1 threshold (for reference): {metrics['F1_at_best_F1_thr']:.3f}")
    print("\nSavings per 1,000 orders (tau* chosen on val, measured on test):")
    print(sav.round(2).to_string(index=False))


if __name__ == "__main__":
    main()