import tempfile
from dataclasses import replace
from pathlib import Path

import joblib
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression

from road_guardian.data_contracts import RiskLevel
from road_guardian.modules.incident_text.incident_report_writer import IncidentReportWriter
from road_guardian.modules.incident_text.severity_estimator import TrafficImpactSeverityEstimator
from road_guardian.modules.incident_text.text_cleaning import clean_incident_description
from road_guardian.modules.pre_trip_risk.risk_model import (
    LinearPreTripRiskModel, load_best_available_pre_trip_risk_model, sensitivity_curve,
)
from road_guardian.settings import load_settings
from helpers import CALM, RISKY, context, default_engine, signals


def _model():
    model, message = load_best_available_pre_trip_risk_model(load_settings())
    assert model is not None, message
    return model


def test_pre_trip_model_loads_and_ranks_a_risky_road_above_a_calm_one():
    model = _model()
    assert model.predict(RISKY).risk > model.predict(CALM).risk + 0.3
    assert len(model.predict_many([CALM, RISKY])) == 2


def test_pre_trip_risk_never_decreases_when_curvature_or_speed_increase():
    model = _model()
    bases = [CALM, RISKY, replace(CALM, weather="foggy", lighting="night"), replace(RISKY, road_type="rural", speed_limit=45),
             replace(CALM, road_type="highway", lighting="dim", weather="rainy")]
    for base in bases:
        curve = sensitivity_curve(model, base, "curvature", [i / 10 for i in range(11)])
        assert all(b >= a - 1e-9 for a, b in zip(curve, curve[1:])), f"curvature curve decreases for {base}: {curve}"
        speed = sensitivity_curve(model, base, "speed_limit", [25, 35, 45, 60, 70])
        assert all(b >= a - 1e-9 for a, b in zip(speed, speed[1:])), f"speed curve decreases for {base}: {speed}"


def test_pre_trip_risk_is_higher_in_the_dark_and_in_bad_weather():
    model = _model()
    assert model.predict(replace(CALM, lighting="night")).risk > model.predict(CALM).risk
    assert model.predict(replace(CALM, weather="rainy")).risk > model.predict(CALM).risk


def test_linear_fallback_works_on_its_own():
    settings = load_settings()
    model = LinearPreTripRiskModel.load(settings.artifact_path("pre_trip_risk_linear_fallback"))
    assert model.predict(RISKY).risk > model.predict(CALM).risk
    assert 0 <= model.predict(CALM).risk <= 1


def test_text_cleaning_keeps_route_tokens_and_drops_noise():
    assert clean_incident_description("Crash on I-95 N at Exit 12!! (5th Ave)") == "crash on iroute n at exit ave"


def _tiny_severity_artifact():
    texts = ["minor delay shoulder", "right lane blocked", "two lanes blocked traffic", "road closed all lanes blocked"] * 20
    labels = [1, 2, 3, 4] * 20
    vectorizer = TfidfVectorizer().fit(texts)
    classifier = LogisticRegression(max_iter=500).fit(vectorizer.transform(texts), labels)
    return {"vectorizer": vectorizer, "clf": classifier, "offsets": [0, 0, 0, 0], "classes": [1, 2, 3, 4], "score_kind": "log_proba"}


def test_severity_estimator_returns_valid_probabilities_and_survives_save_and_load():
    with tempfile.TemporaryDirectory() as folder:
        path = Path(folder) / "severity.joblib"
        joblib.dump(_tiny_severity_artifact(), path)
        estimator = TrafficImpactSeverityEstimator.load(path)
        result = estimator.predict("Road closed, all lanes blocked")
        assert abs(sum(result.severity_probabilities.values()) - 1.0) < 1e-6
        assert result.predicted_severity == 4
        assert result.probability_of_high_impact > 0.5


def test_report_is_bilingual_and_mentions_road_time_and_score():
    decision = default_engine().decide(signals(pre_trip=0.4, collision=0.95), [0.9, 0.95])
    report = IncidentReportWriter().write(decision, context(), RISKY)
    assert decision.level == RiskLevel.CRASH
    assert "Test Road" in report.text_ar and "12:00" in report.text_ar and "Risk Score" in report.text_ar
    assert "collision" in report.text_en and report.fields["severity"] == "High"
