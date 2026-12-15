"""Trains the pre-trip road risk model and writes the artifact used by the app.

Usage:  python scripts/train_pre_trip_risk_model.py --train-csv path/to/train.csv

What it does (same decisions as notebooks/training/train_pre_trip_risk_model.ipynb):
  * drops `id` and the leaky `num_reported_accidents`, removes duplicates BEFORE splitting (70/15/15);
  * engineered features from road_guardian.modules.pre_trip_risk.feature_engineering;
  * gradient boosting with MONOTONIC constraints: risk can never decrease when curvature, speed, darkness or
    bad weather increase (domain knowledge; it also keeps the what-if charts sensible);
  * writes pre_trip_risk_model.joblib, pre_trip_risk_model.meta.json (scikit-learn version, metrics) and
    pre_trip_risk_training_results.json.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.metrics import f1_score, mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from road_guardian.modules.pre_trip_risk.feature_engineering import engineer_pre_trip_features  # noqa: E402

# Features that can only INCREASE risk when they increase (all derive from curvature, speed, darkness, weather).
MONOTONIC_INCREASING = {
    "curvature", "speed_limit", "high_speed", "night", "dim", "foggy", "rainy", "bad_weather",
    "curv_sq", "curv_x_night", "curv_x_highspeed", "curv_x_badweather",
    "night_x_highspeed", "night_x_badweather", "highspeed_x_badweather", "n_risk_flags",
}


def metrics(y_true, y_pred) -> dict:
    y_pred = np.clip(y_pred, 0, 1)
    return {"MAE": float(mean_absolute_error(y_true, y_pred)),
            "RMSE": float(np.sqrt(mean_squared_error(y_true, y_pred))), "R2": float(r2_score(y_true, y_pred))}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--train-csv", required=True, type=Path)
    parser.add_argument("--output-dir", default=ROOT / "models" / "pre_trip_risk", type=Path)
    parser.add_argument("--seed", default=42, type=int)
    parser.add_argument("--no-monotonic", action="store_true", help="train without the monotonic constraints (comparison only)")
    args = parser.parse_args()

    raw = pd.read_csv(args.train_csv).drop(columns=["id", "num_reported_accidents"], errors="ignore")
    before = len(raw)
    raw = raw.drop_duplicates().reset_index(drop=True)
    print(f"rows: {before} -> {len(raw)} after removing duplicates")
    target = raw.pop("accident_risk").to_numpy()
    features = engineer_pre_trip_features(raw)
    columns = list(features.columns)

    idx = np.arange(len(features))
    train_idx, rest = train_test_split(idx, test_size=0.30, random_state=args.seed)
    val_idx, test_idx = train_test_split(rest, test_size=0.50, random_state=args.seed)
    constraints = None if args.no_monotonic else [1 if c in MONOTONIC_INCREASING else 0 for c in columns]

    def make_model() -> HistGradientBoostingRegressor:
        return HistGradientBoostingRegressor(
            learning_rate=0.05, max_iter=1500, max_leaf_nodes=31, min_samples_leaf=100, l2_regularization=5.0,
            early_stopping=True, validation_fraction=0.1, n_iter_no_change=40, random_state=args.seed,
            monotonic_cst=constraints)

    started = time.time()
    model = make_model().fit(features.iloc[train_idx], target[train_idx])
    val_metrics = metrics(target[val_idx], model.predict(features.iloc[val_idx]))
    print(f"validation: {val_metrics} ({time.time() - started:.0f}s, {model.n_iter_} iterations)")

    fit_idx = np.concatenate([train_idx, val_idx])  # final model: train + validation, test untouched until now
    final = make_model().fit(features.iloc[fit_idx], target[fit_idx])
    test_pred = np.clip(final.predict(features.iloc[test_idx]), 0, 1)
    test_metrics = metrics(target[test_idx], test_pred)
    low, high = np.quantile(target[fit_idx], [1 / 3, 2 / 3])
    to_level = lambda v: np.digitize(v, [low, high])
    y_level, p_level = to_level(target[test_idx]), to_level(test_pred)
    classification = {"accuracy": float((y_level == p_level).mean()), "macro_f1": float(f1_score(y_level, p_level, average="macro"))}
    print(f"TEST: {test_metrics} | 3-level: {classification}")

    # sanity check: the what-if curves must not decrease
    base = features.iloc[test_idx[:2000]].copy()
    sweep = []
    for value in np.linspace(0, 1, 11):
        probe = base.copy()
        probe["curvature"] = value
        probe["curv_sq"] = value ** 2
        probe["curv_x_night"] = value * probe["night"]
        probe["curv_x_highspeed"] = value * probe["high_speed"]
        probe["curv_x_badweather"] = value * probe["bad_weather"]
        sweep.append(float(np.clip(final.predict(probe), 0, 1).mean()))
    monotonic_ok = all(b >= a - 1e-9 for a, b in zip(sweep, sweep[1:]))
    print("average risk as curvature goes 0 -> 1:", [round(v, 3) for v in sweep], "| non-decreasing:", monotonic_ok)

    args.output_dir.mkdir(parents=True, exist_ok=True)
    bundle = {"models": [final], "features": columns, "uses_history": False,
              "risk_thresholds": [float(low), float(high)], "risk_labels": ["Low", "Medium", "High"],
              "note": "Use road_guardian.modules.pre_trip_risk.risk_model.GradientBoostingPreTripRiskModel."}
    model_path = args.output_dir / "pre_trip_risk_model.joblib"
    joblib.dump(bundle, model_path, compress=("xz", 3))
    results = {"scikit_learn_version": sklearn.__version__, "monotonic_constraints": constraints is not None,
               "validation": val_metrics, "test": test_metrics, "test_three_level": classification,
               "curvature_sweep_non_decreasing": monotonic_ok, "rows_after_dedup": int(len(features)), "features": columns}
    (args.output_dir / "pre_trip_risk_model.meta.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
    (args.output_dir / "pre_trip_risk_training_results.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"saved {model_path} ({model_path.stat().st_size // 1024} KB)")


if __name__ == "__main__":
    main()
