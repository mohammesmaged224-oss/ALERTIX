"""Pre-trip road risk: probability-like risk (0..1) of an accident for given road conditions.

Two interchangeable backends share the same interface:
  * GradientBoostingPreTripRiskModel : the trained model (scikit-learn HistGradientBoosting ensemble).
  * LinearPreTripRiskModel           : a tiny linear model stored as JSON. It needs no scikit-learn
                                       and is used automatically if the main model cannot be loaded
                                       (for example because of a scikit-learn version mismatch).

Training data: Kaggle Playground Series S5E10 (synthetic). See docs/model_cards/pre_trip_risk_model.md.
"""

from __future__ import annotations

import json
import logging
from dataclasses import replace
from pathlib import Path
from typing import List, Optional, Sequence, Tuple

import numpy as np

from ...data_contracts import InputSource, PreTripRiskPrediction, RoadConditions
from ...settings import Settings
from .feature_engineering import engineer_pre_trip_features, road_conditions_to_dataframe

LOGGER = logging.getLogger(__name__)
DEFAULT_RISK_LABELS = ("Low", "Medium", "High")


def _label_for(risk: float, thresholds: Sequence[float], labels: Sequence[str]) -> str:
    return labels[int(np.digitize(risk, list(thresholds)))]


class GradientBoostingPreTripRiskModel:
    source = InputSource.TRAINED_MODEL

    def __init__(self, bundle: dict, model_name: str = "gradient_boosting_ensemble") -> None:
        for key in ("models", "features", "risk_thresholds"):
            if key not in bundle:
                raise ValueError(f"Model bundle is missing '{key}'")
        self._models = bundle["models"]
        self._features: List[str] = list(bundle["features"])
        self._thresholds: Tuple[float, ...] = tuple(bundle["risk_thresholds"])
        self._labels: Tuple[str, ...] = tuple(bundle.get("risk_labels", DEFAULT_RISK_LABELS))
        self.model_name = model_name

    @classmethod
    def load(cls, path: Path) -> "GradientBoostingPreTripRiskModel":
        import joblib

        return cls(joblib.load(path))

    def predict_many(self, conditions: Sequence[RoadConditions]) -> List[PreTripRiskPrediction]:
        frame = engineer_pre_trip_features(road_conditions_to_dataframe(conditions))[self._features]
        risks = np.clip(np.mean([m.predict(frame) for m in self._models], axis=0), 0.0, 1.0)
        return [
            PreTripRiskPrediction(float(r), _label_for(r, self._thresholds, self._labels), self.source, self.model_name)
            for r in risks
        ]

    def predict(self, conditions: RoadConditions) -> PreTripRiskPrediction:
        return self.predict_many([conditions])[0]


class LinearPreTripRiskModel:
    source = InputSource.LINEAR_FALLBACK

    def __init__(self, spec: dict, model_name: str = "linear_fallback") -> None:
        self._features: List[str] = list(spec["feature_names"])
        self._coefficients = np.asarray(spec["coefficients"], dtype=float)
        self._intercept = float(spec["intercept"])
        self._thresholds: Tuple[float, ...] = tuple(spec["risk_thresholds"])
        self._labels: Tuple[str, ...] = tuple(spec.get("risk_labels", DEFAULT_RISK_LABELS))
        self.model_name = model_name

    @classmethod
    def load(cls, path: Path) -> "LinearPreTripRiskModel":
        with open(path, "r", encoding="utf-8") as handle:
            return cls(json.load(handle))

    def predict_many(self, conditions: Sequence[RoadConditions]) -> List[PreTripRiskPrediction]:
        frame = engineer_pre_trip_features(road_conditions_to_dataframe(conditions))[self._features]
        risks = np.clip(frame.to_numpy(dtype=float) @ self._coefficients + self._intercept, 0.0, 1.0)
        return [
            PreTripRiskPrediction(float(r), _label_for(r, self._thresholds, self._labels), self.source, self.model_name)
            for r in risks
        ]

    def predict(self, conditions: RoadConditions) -> PreTripRiskPrediction:
        return self.predict_many([conditions])[0]


def _version_note(model_path: Path) -> str:
    """Compares the scikit-learn version recorded next to the model with the installed one."""
    meta_path = model_path.with_suffix(".meta.json")
    if not meta_path.exists():
        return ""
    try:
        import sklearn

        trained = json.loads(meta_path.read_text(encoding="utf-8")).get("scikit_learn_version", "")
        if trained and trained.split(".")[:2] != sklearn.__version__.split(".")[:2]:
            return f" [trained with scikit-learn {trained}, installed {sklearn.__version__}: retrain with scripts/train_pre_trip_risk_model.py if results look wrong]"
    except Exception:  # noqa: BLE001 - the note is informational only
        return ""
    return ""


def load_best_available_pre_trip_risk_model(settings: Settings) -> Tuple[Optional[object], str]:
    """Try the gradient-boosting model first, then the linear fallback. Returns (model, status message)."""
    smoke_test_conditions = RoadConditions()
    attempts = (
        ("pre_trip_risk_gradient_boosting", GradientBoostingPreTripRiskModel),
        ("pre_trip_risk_linear_fallback", LinearPreTripRiskModel),
    )
    problems: List[str] = []
    for artifact_key, model_class in attempts:
        path = settings.artifact_path(artifact_key)
        if not path.exists():
            problems.append(f"{path.name}: file not found")
            continue
        try:
            model = model_class.load(path)
            model.predict(smoke_test_conditions)  # fail now, not in the middle of a demo
            message = f"Loaded {model.model_name} from {path.name}" + (_version_note(path) if model_class is GradientBoostingPreTripRiskModel else "")
            if problems:
                message += f" (fallback; earlier problems: {'; '.join(problems)})"
            return model, message
        except Exception as error:  # noqa: BLE001 - any load/predict failure triggers the fallback
            LOGGER.warning("Could not use %s: %s", path.name, error)
            problems.append(f"{path.name}: {type(error).__name__}")
    return None, "No pre-trip risk model available: " + "; ".join(problems)


def sensitivity_curve(model, base: RoadConditions, field_name: str, values: Sequence) -> List[float]:
    """Risk when one field varies and everything else stays fixed (used for the what-if charts)."""
    variants = [replace(base, **{field_name: value}) for value in values]
    return [p.risk for p in model.predict_many(variants)]
