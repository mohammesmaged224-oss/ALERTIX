"""Risk fusion: combines the modules into one explainable Risk Score (0..100) and a response level.

Design
------
1. Every available source is converted into a "danger component" between 0 and 1:
     road_context            = road_context_weight * pre_trip_risk
     collision_vision        = collision_vision_weight * rescaled(frame collision probability)
     driving_behavior        = behavior_weight[label] * behavior_confidence
     reported_incident_text  = reported_incident_text_weight * P(traffic impact severity >= 3)
2. Components are combined with a noisy-OR:  score = 100 * (1 - prod(1 - component)).
   One strong source can raise the alarm alone, several moderate sources add up, and the score
   never exceeds 100.
3. A crash is confirmed only by the temporal rule in crash_confirmation.py. Once confirmed, the level
   is CRASH and the score is at least `minimum_crash_score`; the points added by this rule are reported
   separately (`crash_override_points`) so the explanation always adds up.
4. Missing sources are reported (never guessed), so the system degrades gracefully.
5. Every decision carries leave-one-out contributions: "how many score points did each source add?".

There is no joint dataset of the modalities, so the weights are expert-set configuration values
(configs/default.yaml), not learned. See docs/fusion_design.md.
"""

from __future__ import annotations

from typing import Dict, List, Optional, Sequence

from ..data_contracts import FusionDecision, FusionSignals, RiskLevel, SourceContribution
from ..settings import FusionSettings
from .crash_confirmation import evaluate_crash_confirmation

SOURCE_KEYS = ("road_context", "collision_vision", "driving_behavior", "reported_incident_text")


def combine_with_noisy_or(components: Sequence[float]) -> float:
    survival = 1.0
    for value in components:
        survival *= 1.0 - min(max(value, 0.0), 1.0)
    return 1.0 - survival


class RiskFusionEngine:
    def __init__(self, settings: FusionSettings) -> None:
        self._settings = settings

    def _danger_components(self, signals: FusionSignals) -> Dict[str, Optional[float]]:
        s = self._settings
        components: Dict[str, Optional[float]] = {key: None for key in SOURCE_KEYS}

        if signals.pre_trip_risk is not None:
            components["road_context"] = s.road_context_weight * signals.pre_trip_risk.risk

        if signals.dashcam is not None:
            floor = s.collision_vision_noise_floor
            rescaled = max(0.0, (signals.dashcam.collision_probability - floor) / (1.0 - floor))
            components["collision_vision"] = s.collision_vision_weight * rescaled

        if signals.driving_behavior is not None:
            behavior = signals.driving_behavior
            components["driving_behavior"] = s.driving_behavior_weights.get(behavior.label, 0.0) * behavior.confidence

        if signals.incident_text is not None:
            components["reported_incident_text"] = (
                s.reported_incident_text_weight * signals.incident_text.probability_of_high_impact
            )
        return components

    def decide(
        self, signals: FusionSignals, recent_collision_probabilities: Sequence[float] = ()
    ) -> FusionDecision:
        s = self._settings
        components = self._danger_components(signals)
        available = {k: v for k, v in components.items() if v is not None}
        base_score = 100.0 * combine_with_noisy_or(list(available.values()))

        contributions: List[SourceContribution] = []
        for key in SOURCE_KEYS:
            if key not in available:
                contributions.append(SourceContribution(key, 0.0, 0.0, available=False))
                continue
            others = [v for k, v in available.items() if k != key]
            points = base_score - 100.0 * combine_with_noisy_or(others)
            contributions.append(SourceContribution(key, available[key], points, available=True))

        confirmation = evaluate_crash_confirmation([], s.crash_confirmation)
        if signals.dashcam is not None:
            history = list(recent_collision_probabilities) or [signals.dashcam.collision_probability]
            confirmation = evaluate_crash_confirmation(history, s.crash_confirmation)
        crash_confirmed, crash_suspected = confirmation.confirmed, confirmation.suspected

        score = base_score
        if crash_confirmed:
            cc = s.crash_confirmation
            newest = signals.dashcam.collision_probability
            scale = min(1.0, max(0.0, (newest - cc.probability_threshold) / (1.0 - cc.probability_threshold)))
            score = max(score, cc.minimum_crash_score + (100.0 - cc.minimum_crash_score) * scale)
            level = RiskLevel.CRASH
        elif score >= s.danger_threshold:
            level = RiskLevel.DANGER
        elif score >= s.warning_threshold:
            level = RiskLevel.WARNING
        else:
            level = RiskLevel.NORMAL

        final_score = min(score, 100.0)
        missing = tuple(k for k in SOURCE_KEYS if k not in available)
        return FusionDecision(
            risk_score=round(final_score, 1),
            level=level,
            crash_confirmed=crash_confirmed,
            crash_suspected=crash_suspected,
            actions=s.actions_by_level[level],
            contributions=tuple(contributions),
            missing_sources=missing,
            crash_override_points=round(max(0.0, final_score - base_score), 1),
            crash_confirmation_detail=confirmation.detail,
            crash_confirmation_rule=confirmation.rule,
            crash_confirmation_votes=confirmation.votes,
            crash_confirmation_window=confirmation.window,
            crash_confirmation_newest=confirmation.newest,
        )
