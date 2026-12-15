"""Loads and validates configs/default.yaml into typed settings objects."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Mapping, Optional, Tuple

import yaml

from .data_contracts import KNOWN_DRIVING_BEHAVIORS, ResponseAction, RiskLevel

# The project root is the repository folder. Set ROAD_GUARDIAN_HOME if the package is installed elsewhere.
PROJECT_ROOT = Path(os.environ.get("ROAD_GUARDIAN_HOME", Path(__file__).resolve().parents[2]))
DEFAULT_SETTINGS_PATH = PROJECT_ROOT / "configs" / "default.yaml"


class SettingsError(ValueError):
    """Raised when the YAML configuration is missing a value or contains an invalid one."""


@dataclass(frozen=True)
class CrashConfirmationSettings:
    probability_threshold: float
    window_size: int
    frames_required: int
    single_frame_threshold: Optional[float]  # None = a crash is NEVER confirmed by one frame alone
    minimum_crash_score: float


@dataclass(frozen=True)
class DrivingBehaviorRuleSettings:
    tailgating_headway_safe_s: float
    tailgating_headway_critical_s: float
    tailgating_minimum_speed_kmh: float
    lane_offset_safe_m: float
    lane_offset_critical_m: float
    harsh_braking_safe_mps2: float
    harsh_braking_critical_mps2: float


@dataclass(frozen=True)
class FusionSettings:
    road_context_weight: float
    collision_vision_noise_floor: float
    collision_vision_weight: float
    reported_incident_text_weight: float
    driving_behavior_weights: Mapping[str, float]
    warning_threshold: float
    danger_threshold: float
    crash_confirmation: CrashConfirmationSettings
    actions_by_level: Mapping[RiskLevel, Tuple[ResponseAction, ...]]


@dataclass(frozen=True)
class EmergencyResponseSettings:
    notification_cooldown_seconds: int
    recipients: Mapping[str, str]
    outbox_directory: Path
    incident_log_path: Path


@dataclass(frozen=True)
class UserInterfaceSettings:
    default_language: str
    risk_level_labels: Mapping[str, Mapping[str, str]]
    driver_messages: Mapping[str, Mapping[str, str]]


@dataclass(frozen=True)
class Settings:
    artifacts: Mapping[str, Path]
    fusion: FusionSettings
    driving_behavior_rules: DrivingBehaviorRuleSettings
    emergency_response: EmergencyResponseSettings
    user_interface: UserInterfaceSettings

    def artifact_path(self, key: str) -> Path:
        return self.artifacts[key]


def _resolve(path_text: str) -> Path:
    path = Path(path_text)
    return path if path.is_absolute() else PROJECT_ROOT / path


def _need(mapping: Mapping, key: str, where: str):
    if mapping is None or key not in mapping:
        raise SettingsError(f"Missing '{key}' in section '{where}' of the configuration file")
    return mapping[key]


def _probability(value, name: str) -> float:
    value = float(value)
    if not 0.0 <= value <= 1.0:
        raise SettingsError(f"{name} must be between 0 and 1, got {value}")
    return value


def _ordered_pair(low, high, name: str) -> Tuple[float, float]:
    low, high = float(low), float(high)
    if not low < high:
        raise SettingsError(f"{name}: the 'safe' value must be smaller than the 'critical' value ({low} vs {high})")
    return low, high


def load_settings(path: Path = DEFAULT_SETTINGS_PATH) -> Settings:
    with open(path, "r", encoding="utf-8") as handle:
        raw = yaml.safe_load(handle)

    artifacts = {k: _resolve(v) for k, v in _need(raw, "artifacts", "root").items()}

    fusion_raw = _need(raw, "fusion", "root")
    behavior_weights: Dict[str, float] = {
        str(k): _probability(v, f"driving_behavior_weights.{k}")
        for k, v in _need(fusion_raw, "driving_behavior_weights", "fusion").items()
    }
    unknown = set(behavior_weights) - set(KNOWN_DRIVING_BEHAVIORS)
    if unknown:
        raise SettingsError(f"Unknown driving behaviors in configuration: {sorted(unknown)}")

    thresholds = _need(fusion_raw, "level_thresholds", "fusion")
    warning = float(_need(thresholds, "warning", "level_thresholds"))
    danger = float(_need(thresholds, "danger", "level_thresholds"))
    if not 0 < warning < danger < 100:
        raise SettingsError("level_thresholds must satisfy 0 < warning < danger < 100")

    crash_raw = _need(fusion_raw, "crash_confirmation", "fusion")
    single = crash_raw.get("single_frame_threshold")
    crash = CrashConfirmationSettings(
        probability_threshold=_probability(_need(crash_raw, "probability_threshold", "crash_confirmation"), "probability_threshold"),
        window_size=int(_need(crash_raw, "window_size", "crash_confirmation")),
        frames_required=int(_need(crash_raw, "frames_required", "crash_confirmation")),
        single_frame_threshold=None if single is None else _probability(single, "single_frame_threshold"),
        minimum_crash_score=float(_need(crash_raw, "minimum_crash_score", "crash_confirmation")),
    )
    if not 1 <= crash.frames_required <= crash.window_size:
        raise SettingsError("crash_confirmation.frames_required must be between 1 and window_size")

    actions = {}
    for level_name, action_names in _need(fusion_raw, "actions_by_level", "fusion").items():
        try:
            actions[RiskLevel(level_name)] = tuple(ResponseAction(a) for a in action_names)
        except ValueError as error:
            raise SettingsError(f"Invalid level/action in actions_by_level: {error}") from error
    missing_levels = set(RiskLevel) - set(actions)
    if missing_levels:
        raise SettingsError(f"actions_by_level is missing levels: {sorted(l.value for l in missing_levels)}")

    fusion = FusionSettings(
        road_context_weight=_probability(_need(fusion_raw, "road_context_weight", "fusion"), "road_context_weight"),
        collision_vision_noise_floor=_probability(_need(fusion_raw, "collision_vision_noise_floor", "fusion"), "collision_vision_noise_floor"),
        collision_vision_weight=_probability(_need(fusion_raw, "collision_vision_weight", "fusion"), "collision_vision_weight"),
        reported_incident_text_weight=_probability(_need(fusion_raw, "reported_incident_text_weight", "fusion"), "reported_incident_text_weight"),
        driving_behavior_weights=behavior_weights,
        warning_threshold=warning,
        danger_threshold=danger,
        crash_confirmation=crash,
        actions_by_level=actions,
    )

    rules_raw = _need(raw, "driving_behavior_rules", "root")
    head_safe, head_critical = _need(rules_raw, "tailgating_headway_safe_s", "driving_behavior_rules"), _need(rules_raw, "tailgating_headway_critical_s", "driving_behavior_rules")
    if not float(head_critical) < float(head_safe):
        raise SettingsError("tailgating: critical headway must be smaller than the safe headway")
    lane_safe, lane_critical = _ordered_pair(_need(rules_raw, "lane_offset_safe_m", "driving_behavior_rules"), _need(rules_raw, "lane_offset_critical_m", "driving_behavior_rules"), "lane offset")
    brake_safe, brake_critical = _ordered_pair(_need(rules_raw, "harsh_braking_safe_mps2", "driving_behavior_rules"), _need(rules_raw, "harsh_braking_critical_mps2", "driving_behavior_rules"), "harsh braking")
    rules = DrivingBehaviorRuleSettings(
        tailgating_headway_safe_s=float(head_safe), tailgating_headway_critical_s=float(head_critical),
        tailgating_minimum_speed_kmh=float(_need(rules_raw, "tailgating_minimum_speed_kmh", "driving_behavior_rules")),
        lane_offset_safe_m=lane_safe, lane_offset_critical_m=lane_critical,
        harsh_braking_safe_mps2=brake_safe, harsh_braking_critical_mps2=brake_critical,
    )

    response_raw = _need(raw, "emergency_response", "root")
    emergency = EmergencyResponseSettings(
        notification_cooldown_seconds=int(_need(response_raw, "notification_cooldown_seconds", "emergency_response")),
        recipients=dict(_need(response_raw, "recipients", "emergency_response")),
        outbox_directory=_resolve(_need(response_raw, "outbox_directory", "emergency_response")),
        incident_log_path=_resolve(_need(response_raw, "incident_log_path", "emergency_response")),
    )

    ui_raw = _need(raw, "user_interface", "root")
    ui = UserInterfaceSettings(
        default_language=str(_need(ui_raw, "default_language", "user_interface")),
        risk_level_labels=_need(ui_raw, "risk_level_labels", "user_interface"),
        driver_messages=_need(ui_raw, "driver_messages", "user_interface"),
    )
    return Settings(artifacts=artifacts, fusion=fusion, driving_behavior_rules=rules, emergency_response=emergency, user_interface=ui)
