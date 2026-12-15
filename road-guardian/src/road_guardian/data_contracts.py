"""Data contracts shared by every module of the Road Guardian pipeline.

Each pipeline stage consumes and produces the plain dataclasses defined here,
so modules can be developed, tested and replaced independently.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime
from enum import Enum
from typing import Dict, List, Optional, Tuple

ROAD_TYPES: Tuple[str, ...] = ("highway", "rural", "urban")
LIGHTING_CONDITIONS: Tuple[str, ...] = ("daylight", "dim", "night")
WEATHER_CONDITIONS: Tuple[str, ...] = ("clear", "rainy", "foggy")
TIMES_OF_DAY: Tuple[str, ...] = ("morning", "afternoon", "evening")
SPEED_LIMITS: Tuple[int, ...] = (25, 35, 45, 60, 70)  # dataset units (the dataset does not state km/h or mph)
KNOWN_DRIVING_BEHAVIORS: Tuple[str, ...] = (
    "none", "tailgating", "lane_departure", "harsh_braking", "drowsy_driving",
)


class RiskLevel(str, Enum):
    NORMAL = "normal"
    WARNING = "warning"
    DANGER = "danger"
    CRASH = "crash"

    @property
    def severity_rank(self) -> int:
        return {"normal": 0, "warning": 1, "danger": 2, "crash": 3}[self.value]


class InputSource(str, Enum):
    """Where a signal came from. Shown in the UI so nothing is presented as more real than it is."""

    TRAINED_MODEL = "trained_model"
    LINEAR_FALLBACK = "linear_fallback"
    MEASUREMENT_RULES = "measurement_rules"  # computed by explicit rules from vehicle measurements
    SCENARIO_SCRIPT = "scenario_script"


class ResponseAction(str, Enum):
    DISPLAY_RISK_SCORE = "display_risk_score"
    ALERT_DRIVER_SOFT = "alert_driver_soft"
    ALERT_DRIVER_STRONG = "alert_driver_strong"
    GENERATE_INCIDENT_REPORT = "generate_incident_report"
    NOTIFY_EMERGENCY_AND_INSURANCE = "notify_emergency_and_insurance"


def _require_choice(name: str, value: str, allowed: Tuple) -> None:
    if value not in allowed:
        raise ValueError(f"{name}={value!r} is not valid. Allowed values: {allowed}")


def _require_probability(name: str, value: float) -> None:
    if not 0.0 <= float(value) <= 1.0:
        raise ValueError(f"{name} must be between 0 and 1, got {value}")


# --------------------------------------------------------------------------- inputs
@dataclass(frozen=True)
class RoadConditions:
    """Static and environmental conditions of the road segment (input of the pre-trip risk model)."""

    road_type: str = "urban"
    num_lanes: int = 2
    curvature: float = 0.3
    speed_limit: int = 45  # dataset units; see SPEED_LIMITS
    lighting: str = "daylight"
    weather: str = "clear"
    time_of_day: str = "morning"
    road_signs_present: bool = True
    public_road: bool = True
    holiday: bool = False
    school_season: bool = False

    def __post_init__(self) -> None:
        _require_choice("road_type", self.road_type, ROAD_TYPES)
        _require_choice("lighting", self.lighting, LIGHTING_CONDITIONS)
        _require_choice("weather", self.weather, WEATHER_CONDITIONS)
        _require_choice("time_of_day", self.time_of_day, TIMES_OF_DAY)
        _require_probability("curvature", self.curvature)
        if not 1 <= int(self.num_lanes) <= 4:
            raise ValueError("num_lanes must be between 1 and 4")
        if int(self.speed_limit) <= 0:
            raise ValueError("speed_limit must be positive")


@dataclass(frozen=True)
class VehicleMeasurements:
    """Measurements a real vehicle can provide (radar / OBD-II / lane-keeping camera)."""

    speed_kmh: float
    gap_to_vehicle_ahead_m: Optional[float] = None  # None = no vehicle ahead / not measured
    lane_offset_m: float = 0.0  # distance from the lane center (sign ignored)
    deceleration_mps2: float = 0.0  # positive when braking

    def __post_init__(self) -> None:
        if self.speed_kmh < 0:
            raise ValueError("speed_kmh cannot be negative")
        if self.gap_to_vehicle_ahead_m is not None and self.gap_to_vehicle_ahead_m <= 0:
            raise ValueError("gap_to_vehicle_ahead_m must be positive when provided")


@dataclass(frozen=True)
class IncidentContext:
    """Who/where/when metadata used for the incident report and the emergency notification."""

    road_name: str = "Unknown road"
    road_name_en: Optional[str] = None  # used in the English report when available
    timestamp: datetime = field(default_factory=datetime.now)
    vehicle_id: str = "VEHICLE-001"
    latitude: Optional[float] = None
    longitude: Optional[float] = None


# --------------------------------------------------------------------------- module outputs
@dataclass(frozen=True)
class PreTripRiskPrediction:
    """Output of the pre-trip risk model: accident risk of the road conditions, between 0 and 1."""

    risk: float
    risk_label: str  # Low / Medium / High: relative to the training data (terciles), not an absolute scale
    source: InputSource
    model_name: str = ""

    def __post_init__(self) -> None:
        _require_probability("risk", self.risk)


@dataclass(frozen=True)
class DrivingBehaviorSignal:
    label: str = "none"
    confidence: float = 0.0
    source: InputSource = InputSource.MEASUREMENT_RULES
    metric: str = ""  # which measurement raised it: "headway_s", "lane_offset_m" or "deceleration_mps2"
    metric_value: float = 0.0

    def __post_init__(self) -> None:
        _require_choice("behavior label", self.label, KNOWN_DRIVING_BEHAVIORS)
        _require_probability("behavior confidence", self.confidence)


@dataclass(frozen=True)
class DashcamAnalysis:
    """Output of the dashcam stage: collision probability of ONE frame."""

    collision_probability: float
    source: InputSource = InputSource.TRAINED_MODEL

    def __post_init__(self) -> None:
        _require_probability("collision_probability", self.collision_probability)


@dataclass(frozen=True)
class IncidentTextAnalysis:
    """Output of the incident-text stage: traffic-impact severity (1 to 4) estimated from a description."""

    severity_probabilities: Dict[int, float]
    predicted_severity: int
    source: InputSource = InputSource.TRAINED_MODEL

    @property
    def probability_of_high_impact(self) -> float:
        """P(severity >= 3): the incident blocks or closes lanes."""
        return float(sum(p for sev, p in self.severity_probabilities.items() if sev >= 3))


# --------------------------------------------------------------------------- fusion
@dataclass(frozen=True)
class FusionSignals:
    """Everything the fusion engine may use. Every signal is optional: missing ones are reported, not guessed."""

    pre_trip_risk: Optional[PreTripRiskPrediction] = None
    dashcam: Optional[DashcamAnalysis] = None
    driving_behavior: Optional[DrivingBehaviorSignal] = None
    incident_text: Optional[IncidentTextAnalysis] = None


@dataclass(frozen=True)
class SourceContribution:
    """How much one signal moves the final score (leave-one-out, in score points)."""

    source_key: str
    component_value: float  # the 0..1 danger value this source feeds into the fusion
    score_points: float  # score(all sources) - score(all sources except this one)
    available: bool = True


@dataclass(frozen=True)
class FusionDecision:
    risk_score: float  # 0..100
    level: RiskLevel
    crash_confirmed: bool
    crash_suspected: bool
    actions: Tuple[ResponseAction, ...]
    contributions: Tuple[SourceContribution, ...]
    missing_sources: Tuple[str, ...]
    crash_override_points: float = 0.0  # points added by the crash-confirmation rule on top of the weighted sources
    crash_confirmation_detail: str = ""
    crash_confirmation_rule: str = "none"
    crash_confirmation_votes: int = 0
    crash_confirmation_window: int = 0
    crash_confirmation_newest: float = 0.0

    @property
    def top_contribution(self) -> Optional[SourceContribution]:
        available = [c for c in self.contributions if c.available and c.score_points > 0]
        return max(available, key=lambda c: c.score_points) if available else None


# --------------------------------------------------------------------------- response
@dataclass(frozen=True)
class IncidentReport:
    text_ar: str
    text_en: str
    fields: Dict[str, str]


@dataclass(frozen=True)
class EmergencyNotification:
    channel: str
    recipients: Tuple[str, ...]
    subject: str
    body: str
    payload: Dict[str, object]
    status: str  # SIMULATED_SENT, or FAILED (<reason>)
    created_at: datetime
    stored_at: Optional[str] = None

    @property
    def delivered(self) -> bool:
        return not self.status.startswith("FAILED")


@dataclass
class PipelineResult:
    road_conditions: Optional[RoadConditions]
    pre_trip_risk: Optional[PreTripRiskPrediction]
    dashcam: Optional[DashcamAnalysis]
    driving_behavior: Optional[DrivingBehaviorSignal]
    incident_text: Optional[IncidentTextAnalysis]
    decision: FusionDecision
    report: Optional[IncidentReport] = None
    notification: Optional[EmergencyNotification] = None
    notes: List[str] = field(default_factory=list)
