"""Shared builders for the tests."""

from __future__ import annotations

from datetime import datetime
from pathlib import Path

from road_guardian.data_contracts import (
    DashcamAnalysis, DrivingBehaviorSignal, FusionSignals, IncidentContext, InputSource,
    PreTripRiskPrediction, RoadConditions,
)
from road_guardian.fusion.risk_fusion_engine import RiskFusionEngine
from road_guardian.settings import Settings, load_settings


def default_engine() -> RiskFusionEngine:
    return RiskFusionEngine(load_settings().fusion)


def signals(pre_trip=None, collision=None, behavior=None, behavior_confidence=0.0, text=None) -> FusionSignals:
    dashcam = None if collision is None else DashcamAnalysis(collision, InputSource.SCENARIO_SCRIPT)
    driving = None if behavior is None else DrivingBehaviorSignal(behavior, behavior_confidence, InputSource.SCENARIO_SCRIPT)
    pre = None if pre_trip is None else PreTripRiskPrediction(pre_trip, "x", InputSource.TRAINED_MODEL)
    return FusionSignals(pre, dashcam, driving, text)


def context(vehicle="VEH-T", when=None) -> IncidentContext:
    return IncidentContext(road_name="Test Road", road_name_en="Test Road", timestamp=when or datetime(2026, 12, 4, 12, 0, 0), vehicle_id=vehicle)


def settings_with_outboxes(outbox: Path, log_path: Path = None) -> Settings:
    """The default settings, but writing e-mails (and the incident log) to the given temporary locations."""
    base = load_settings()
    response = base.emergency_response
    new_response = response.__class__(response.notification_cooldown_seconds, response.recipients, Path(outbox),
                                      Path(log_path) if log_path else response.incident_log_path.parent / "test_log.sqlite3")
    return Settings(base.artifacts, base.fusion, base.driving_behavior_rules, new_response, base.user_interface)


CALM = RoadConditions(road_type="urban", curvature=0.1, speed_limit=35, lighting="daylight", weather="clear")
RISKY = RoadConditions(road_type="highway", curvature=0.85, speed_limit=70, lighting="night", weather="rainy", time_of_day="evening")
