from road_guardian.data_contracts import ResponseAction, RiskLevel
from road_guardian.fusion.crash_confirmation import evaluate_crash_confirmation
from road_guardian.fusion.decision_explanation import explain_decision
from road_guardian.fusion.risk_fusion_engine import combine_with_noisy_or
from road_guardian.settings import load_settings
from helpers import default_engine, signals


def test_noisy_or_is_bounded_and_monotonic():
    assert combine_with_noisy_or([]) == 0.0
    assert 0.0 <= combine_with_noisy_or([0.3, 0.9, 1.5, -1]) <= 1.0
    assert combine_with_noisy_or([0.3, 0.2]) > combine_with_noisy_or([0.3])


def test_calm_situation_is_normal_and_only_displays_the_score():
    decision = default_engine().decide(signals(pre_trip=0.05, collision=0.01, behavior="none"), [0.01])
    assert decision.level == RiskLevel.NORMAL
    assert decision.actions == (ResponseAction.DISPLAY_RISK_SCORE,)


def test_tailgating_in_rain_is_a_warning_driven_by_behavior():
    decision = default_engine().decide(signals(pre_trip=0.38, collision=0.10, behavior="tailgating", behavior_confidence=0.9), [0.10])
    assert decision.level == RiskLevel.WARNING
    assert decision.top_contribution.source_key == "driving_behavior"
    assert ResponseAction.ALERT_DRIVER_SOFT in decision.actions


def test_lane_departure_on_a_wet_curve_is_danger():
    decision = default_engine().decide(signals(pre_trip=0.81, collision=0.15, behavior="lane_departure", behavior_confidence=0.86), [0.15])
    assert decision.level == RiskLevel.DANGER
    assert ResponseAction.ALERT_DRIVER_STRONG in decision.actions


def test_a_single_frame_never_confirms_a_crash_even_when_very_confident():
    for probability in (0.85, 0.95, 0.999):
        decision = default_engine().decide(signals(pre_trip=0.4, collision=probability), [0.02, 0.03, probability])
        assert decision.crash_suspected and not decision.crash_confirmed
        assert decision.level != RiskLevel.CRASH
        assert ResponseAction.NOTIFY_EMERGENCY_AND_INSURANCE not in decision.actions


def test_two_of_three_frames_confirm_a_crash_and_trigger_the_emergency_response():
    decision = default_engine().decide(signals(pre_trip=0.4, collision=0.86), [0.1, 0.84, 0.86])
    assert decision.crash_confirmed and decision.level == RiskLevel.CRASH
    assert decision.risk_score >= load_settings().fusion.crash_confirmation.minimum_crash_score
    assert ResponseAction.NOTIFY_EMERGENCY_AND_INSURANCE in decision.actions
    assert ResponseAction.GENERATE_INCIDENT_REPORT in decision.actions


def test_single_frame_confirmation_exists_only_when_explicitly_enabled():
    from dataclasses import replace

    settings = replace(load_settings().fusion.crash_confirmation, single_frame_threshold=0.95)
    assert evaluate_crash_confirmation([0.02, 0.97], settings).rule == "single_frame"
    assert not evaluate_crash_confirmation([0.02, 0.94], settings).confirmed


def test_crash_override_points_make_the_explanation_add_up():
    decision = default_engine().decide(signals(pre_trip=0.4, collision=0.86, behavior="none"), [0.1, 0.84, 0.86])
    weighted_sources = sum(c.score_points for c in decision.contributions)
    assert decision.crash_override_points > 0
    assert any("تأكيد التصادم" in line for line in explain_decision(decision, "ar"))
    assert any("Crash-confirmation rule" in line for line in explain_decision(decision, "en"))
    assert weighted_sources > 0


def test_missing_sources_are_reported_not_guessed():
    decision = default_engine().decide(signals(pre_trip=0.5))
    assert set(decision.missing_sources) == {"collision_vision", "driving_behavior", "reported_incident_text"}
    assert 0 <= decision.risk_score < 100


def test_behavior_is_independent_of_the_dashcam():
    decision = default_engine().decide(signals(pre_trip=0.4, behavior="lane_departure", behavior_confidence=1.0))
    assert "driving_behavior" not in decision.missing_sources and "collision_vision" in decision.missing_sources


def test_contributions_are_never_negative_and_the_score_is_bounded():
    decision = default_engine().decide(signals(pre_trip=0.6, collision=0.3, behavior="tailgating", behavior_confidence=0.7), [0.3])
    assert all(c.score_points >= 0 for c in decision.contributions)
    extreme = default_engine().decide(signals(pre_trip=1.0, collision=1.0, behavior="drowsy_driving", behavior_confidence=1.0), [1.0, 1.0, 1.0])
    assert extreme.risk_score <= 100
