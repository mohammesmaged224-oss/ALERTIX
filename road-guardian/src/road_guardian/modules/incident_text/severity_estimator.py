"""Traffic-impact severity (1 = minor ... 4 = road closed) estimated from an incident description.

Note: in the US Accidents dataset, `Severity` measures the impact of the incident on traffic,
not injuries or damage. See docs/model_cards/incident_text_severity_model.md.

Artifact contract (a joblib dict written by the NLP training notebook):
    vectorizer : fitted TfidfVectorizer
    clf        : fitted scikit-learn classifier (LogisticRegression recommended)
    offsets    : per-class score offsets tuned on validation data
    classes    : array like [1, 2, 3, 4]
    score_kind : "log_proba" or "decision"
"""

from __future__ import annotations

from pathlib import Path
from typing import List, Sequence

import numpy as np

from ...data_contracts import IncidentTextAnalysis, InputSource
from .text_cleaning import clean_incident_description


class TrafficImpactSeverityEstimator:
    def __init__(self, artifact: dict) -> None:
        for key in ("vectorizer", "clf", "offsets", "classes"):
            if key not in artifact:
                raise ValueError(f"Severity model artifact is missing '{key}'")
        self._vectorizer = artifact["vectorizer"]
        self._classifier = artifact["clf"]
        self._offsets = np.asarray(artifact["offsets"], dtype=float)
        self._classes = [int(c) for c in artifact["classes"]]
        self._score_kind = artifact.get("score_kind", "log_proba")
        self.model_name = artifact.get("model_name", "tfidf_linear_severity_model")

    @classmethod
    def load(cls, path: Path) -> "TrafficImpactSeverityEstimator":
        import joblib

        return cls(joblib.load(path))

    def _scores(self, matrix) -> np.ndarray:
        if self._score_kind == "log_proba":
            return np.log(self._classifier.predict_proba(matrix) + 1e-12)
        return self._classifier.decision_function(matrix)

    def predict_many(self, descriptions: Sequence[str]) -> List[IncidentTextAnalysis]:
        cleaned = [clean_incident_description(text) for text in descriptions]
        scores = self._scores(self._vectorizer.transform(cleaned)) + self._offsets
        exp = np.exp(scores - scores.max(axis=1, keepdims=True))
        probabilities = exp / exp.sum(axis=1, keepdims=True)
        results = []
        for row, probs in zip(scores, probabilities):
            results.append(IncidentTextAnalysis(
                severity_probabilities={c: float(p) for c, p in zip(self._classes, probs)},
                predicted_severity=self._classes[int(row.argmax())],
                source=InputSource.TRAINED_MODEL,
            ))
        return results

    def predict(self, description: str) -> IncidentTextAnalysis:
        return self.predict_many([description])[0]
