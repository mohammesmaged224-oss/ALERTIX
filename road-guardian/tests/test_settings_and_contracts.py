import tempfile
from pathlib import Path

import yaml

from road_guardian.data_contracts import DashcamAnalysis, DrivingBehaviorSignal, RoadConditions
from road_guardian.settings import DEFAULT_SETTINGS_PATH, SettingsError, load_settings


def _raises(callable_, error):
    try:
        callable_()
    except error:
        return True
    return False


def test_invalid_road_conditions_are_rejected():
    assert _raises(lambda: RoadConditions(weather="snowy"), ValueError)
    assert _raises(lambda: RoadConditions(curvature=1.5), ValueError)
    assert _raises(lambda: RoadConditions(num_lanes=9), ValueError)


def test_invalid_probabilities_and_behaviors_are_rejected():
    assert _raises(lambda: DashcamAnalysis(collision_probability=1.2), ValueError)
    assert _raises(lambda: DrivingBehaviorSignal(label="speeding_ghost"), ValueError)


def test_default_settings_load_and_are_consistent():
    settings = load_settings()
    assert settings.fusion.warning_threshold < settings.fusion.danger_threshold
    assert len(settings.fusion.actions_by_level) == 4


def test_bad_threshold_order_is_rejected_with_a_clear_error():
    raw = yaml.safe_load(DEFAULT_SETTINGS_PATH.read_text(encoding="utf-8"))
    raw["fusion"]["level_thresholds"] = {"warning": 70, "danger": 40}
    with tempfile.TemporaryDirectory() as folder:
        path = Path(folder) / "bad.yaml"
        path.write_text(yaml.safe_dump(raw), encoding="utf-8")
        assert _raises(lambda: load_settings(path), SettingsError)


def test_default_settings_never_confirm_a_crash_from_one_frame():
    assert load_settings().fusion.crash_confirmation.single_frame_threshold is None


def test_inconsistent_behavior_rules_are_rejected():
    raw = yaml.safe_load(DEFAULT_SETTINGS_PATH.read_text(encoding="utf-8"))
    raw["driving_behavior_rules"]["lane_offset_safe_m"] = 2.0  # safe must be smaller than critical
    with tempfile.TemporaryDirectory() as folder:
        path = Path(folder) / "bad.yaml"
        path.write_text(yaml.safe_dump(raw), encoding="utf-8")
        assert _raises(lambda: load_settings(path), SettingsError)
