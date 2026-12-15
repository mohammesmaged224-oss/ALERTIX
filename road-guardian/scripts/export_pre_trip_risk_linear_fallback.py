"""Fits the small linear fallback of the pre-trip risk model and writes it as JSON.

Usage:  python scripts/export_pre_trip_risk_linear_fallback.py --train-csv path/to/train.csv
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.metrics import r2_score
from sklearn.model_selection import train_test_split

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from road_guardian.modules.pre_trip_risk.feature_engineering import engineer_pre_trip_features  # noqa: E402

DEFAULT_OUTPUT = Path(__file__).resolve().parents[1] / "models" / "pre_trip_risk" / "pre_trip_risk_linear_fallback.json"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train-csv", required=True, type=Path)
    parser.add_argument("--output", default=DEFAULT_OUTPUT, type=Path)
    args = parser.parse_args()

    data = pd.read_csv(args.train_csv).drop(columns=["id", "num_reported_accidents"], errors="ignore")
    data = data.drop_duplicates().reset_index(drop=True)
    target = data.pop("accident_risk").to_numpy()
    features = engineer_pre_trip_features(data)

    x_train, x_test, y_train, y_test = train_test_split(features, target, test_size=0.2, random_state=42)
    model = LinearRegression().fit(x_train, y_train)
    held_out_r2 = float(r2_score(y_test, np.clip(model.predict(x_test), 0, 1)))

    final = LinearRegression().fit(features, target)
    low, high = np.quantile(target, [1 / 3, 2 / 3])
    spec = {
        "description": "Linear fallback of the pre-trip road risk model (trained on Kaggle Playground S5E10, synthetic data).",
        "feature_names": list(features.columns),
        "coefficients": [float(c) for c in final.coef_],
        "intercept": float(final.intercept_),
        "risk_thresholds": [float(low), float(high)],
        "risk_labels": ["Low", "Medium", "High"],
        "held_out_r2": round(held_out_r2, 4),
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(spec, indent=2), encoding="utf-8")
    print(f"Saved {args.output} (held-out R2 = {held_out_r2:.4f})")


if __name__ == "__main__":
    main()
