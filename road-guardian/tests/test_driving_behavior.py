from road_guardian.data_contracts import InputSource, VehicleMeasurements
from road_guardian.modules.driving_behavior.measurement_behavior_detector import (
    MeasurementBehaviorDetector, time_headway_seconds,
)
from road_guardian.settings import load_settings


def detector():
    return MeasurementBehaviorDetector(load_settings().driving_behavior_rules)


def test_safe_driving_raises_nothing():
    signal = detector().detect(VehicleMeasurements(speed_kmh=40, gap_to_vehicle_ahead_m=40, lane_offset_m=0.1, deceleration_mps2=0.5))
    assert signal.label == "none" and signal.confidence == 0.0
    assert signal.source == InputSource.MEASUREMENT_RULES


def test_time_headway_is_gap_divided_by_speed():
    assert abs(time_headway_seconds(VehicleMeasurements(speed_kmh=90, gap_to_vehicle_ahead_m=15)) - 0.6) < 1e-9
    assert time_headway_seconds(VehicleMeasurements(speed_kmh=90)) is None


def test_tailgating_confidence_grows_as_the_time_gap_shrinks():
    confidences = []
    for gap in (40, 30, 20, 15, 8):  # at 90 km/h (25 m/s): 1.6 s ... 0.32 s
        confidences.append(detector().detect(VehicleMeasurements(speed_kmh=90, gap_to_vehicle_ahead_m=gap)).confidence)
    assert confidences == sorted(confidences) and confidences[0] == 0.0 and confidences[-1] == 1.0


def test_demo_numbers_give_the_documented_confidences():
    tail = detector().detect(VehicleMeasurements(speed_kmh=90, gap_to_vehicle_ahead_m=15))
    lane = detector().detect(VehicleMeasurements(speed_kmh=100, gap_to_vehicle_ahead_m=60, lane_offset_m=1.1))
    assert (tail.label, tail.confidence) == ("tailgating", 0.9)
    assert lane.label == "lane_departure" and abs(lane.confidence - 0.857) < 0.001


def test_slow_traffic_is_not_tailgating():
    assert detector().detect(VehicleMeasurements(speed_kmh=10, gap_to_vehicle_ahead_m=2)).label == "none"


def test_harsh_braking_and_lane_offset_sign():
    assert detector().detect(VehicleMeasurements(speed_kmh=50, deceleration_mps2=7.0)).label == "harsh_braking"
    assert detector().detect(VehicleMeasurements(speed_kmh=60, lane_offset_m=-1.3)).label == "lane_departure"


def test_the_strongest_behavior_wins():
    signal = detector().detect(VehicleMeasurements(speed_kmh=90, gap_to_vehicle_ahead_m=15, lane_offset_m=0.6))
    assert signal.label == "tailgating"


def test_invalid_measurements_are_rejected():
    for build in (lambda: VehicleMeasurements(speed_kmh=-1), lambda: VehicleMeasurements(speed_kmh=50, gap_to_vehicle_ahead_m=0)):
        try:
            build()
        except ValueError:
            continue
        raise AssertionError("invalid measurement accepted")
