"""Driving-behavior detection from vehicle MEASUREMENTS, using explicit and documented rules.

This is NOT a trained model. A real vehicle provides the inputs (radar for the gap, OBD-II for speed and braking,
a lane-keeping camera for the lane offset); here they come from sliders or demo scenarios. The thresholds live in
configs/default.yaml (driving_behavior_rules). Each rule maps a measurement linearly from "safe" (confidence 0)
to "critical" (confidence 1):

  tailgating      time headway = gap / speed        safe >= 1.5 s   critical <= 0.5 s
  lane_departure  |offset from lane center|         safe <= 0.5 m   critical >= 1.2 m
  harsh_braking   deceleration                      safe <= 3 m/s2  critical >= 6 m/s2
"""

from __future__ import annotations

from typing import Optional, Tuple

from ...data_contracts import DrivingBehaviorSignal, InputSource, VehicleMeasurements
from ...settings import DrivingBehaviorRuleSettings


def _ramp(value: float, safe: float, critical: float) -> float:
    """0 at `safe`, 1 at `critical`, linear in between; works whether critical is above or below safe."""
    if safe == critical:
        return 0.0
    fraction = (value - safe) / (critical - safe)
    return min(1.0, max(0.0, fraction))


def time_headway_seconds(measurements: VehicleMeasurements) -> Optional[float]:
    if measurements.gap_to_vehicle_ahead_m is None or measurements.speed_kmh <= 0:
        return None
    return measurements.gap_to_vehicle_ahead_m / (measurements.speed_kmh / 3.6)


class MeasurementBehaviorDetector:
    def __init__(self, rules: DrivingBehaviorRuleSettings) -> None:
        self._rules = rules

    def evaluate_all(self, measurements: VehicleMeasurements) -> Tuple[Tuple[str, float, str, float], ...]:
        """(label, confidence, metric name, metric value) of every rule, so the UI can show why a behavior was or was not raised."""
        r = self._rules
        results = []

        headway = time_headway_seconds(measurements)
        if headway is not None and measurements.speed_kmh >= r.tailgating_minimum_speed_kmh:
            confidence = _ramp(headway, r.tailgating_headway_safe_s, r.tailgating_headway_critical_s)
            results.append(("tailgating", confidence, "headway_s", headway))
        else:
            results.append(("tailgating", 0.0, "headway_s", float("nan") if headway is None else headway))

        offset = abs(measurements.lane_offset_m)
        results.append(("lane_departure", _ramp(offset, r.lane_offset_safe_m, r.lane_offset_critical_m), "lane_offset_m", offset))

        decel = measurements.deceleration_mps2
        results.append(("harsh_braking", _ramp(decel, r.harsh_braking_safe_mps2, r.harsh_braking_critical_mps2), "deceleration_mps2", decel))
        return tuple(results)

    def detect(self, measurements: VehicleMeasurements) -> DrivingBehaviorSignal:
        """The strongest behavior, or 'none'. Ties are resolved in the order: lane_departure, harsh_braking, tailgating."""
        priority = {"lane_departure": 0, "harsh_braking": 1, "tailgating": 2}
        label, confidence, metric, value = max(self.evaluate_all(measurements), key=lambda item: (round(item[1], 6), -priority[item[0]]))
        if confidence <= 0.0:
            return DrivingBehaviorSignal("none", 0.0, InputSource.MEASUREMENT_RULES)
        return DrivingBehaviorSignal(label, round(confidence, 3), InputSource.MEASUREMENT_RULES, metric, float(value))
