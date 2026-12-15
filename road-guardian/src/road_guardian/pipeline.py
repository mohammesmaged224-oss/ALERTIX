"""End-to-end pipeline: modules -> fusion -> report -> emergency notification -> incident log."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence

from .data_contracts import (
    DashcamAnalysis, DrivingBehaviorSignal, FusionSignals, IncidentContext, IncidentTextAnalysis, PipelineResult,
    PreTripRiskPrediction, ResponseAction, RoadConditions, VehicleMeasurements,
)
from .emergency_response.incident_log import IncidentLog
from .emergency_response.incident_notifier import IncidentNotifier
from .fusion.risk_fusion_engine import RiskFusionEngine
from .modules.driving_behavior.measurement_behavior_detector import MeasurementBehaviorDetector
from .modules.incident_text.incident_report_writer import IncidentReportWriter

MAX_HISTORY_PER_VEHICLE = 50


@dataclass
class FrameInput:
    """One moment in time for one vehicle. Real inputs (image, description, measurements) are processed by the
    loaded models/rules; precomputed analyses are used for scripted demo scenarios and for tests."""

    context: IncidentContext
    conditions: Optional[RoadConditions] = None
    dashcam_image: Optional[object] = None  # PIL.Image
    precomputed_dashcam: Optional[DashcamAnalysis] = None
    measurements: Optional[VehicleMeasurements] = None
    precomputed_behavior: Optional[DrivingBehaviorSignal] = None
    incident_description: Optional[str] = None
    precomputed_incident_text: Optional[IncidentTextAnalysis] = None
    origin: str = "live"  # "live", "scenario" or "video" (stored in the incident log)


class RoadGuardianPipeline:
    def __init__(
        self,
        fusion_engine: RiskFusionEngine,
        report_writer: IncidentReportWriter,
        notifier: Optional[IncidentNotifier] = None,
        pre_trip_risk_model=None,
        collision_classifier=None,
        severity_estimator=None,
        behavior_detector: Optional[MeasurementBehaviorDetector] = None,
        incident_log: Optional[IncidentLog] = None,
    ) -> None:
        self._fusion = fusion_engine
        self._report_writer = report_writer
        self._notifier = notifier
        self._pre_trip_model = pre_trip_risk_model
        self._collision_classifier = collision_classifier
        self._severity_estimator = severity_estimator
        self._behavior_detector = behavior_detector
        self._incident_log = incident_log
        self._collision_history: Dict[str, List[float]] = {}  # recent frames of EACH vehicle

    def reset(self) -> None:
        """Start a new trip: forget the recent frames and the notification cooldown."""
        self._collision_history.clear()
        if self._notifier is not None:
            self._notifier.reset()

    # ------------------------------------------------------------------ stages
    def _pre_trip_stage(self, frame: FrameInput, notes: List[str]) -> Optional[PreTripRiskPrediction]:
        if frame.conditions is None:
            return None
        if self._pre_trip_model is None:
            notes.append("Pre-trip risk model is not loaded.")
            return None
        return self._pre_trip_model.predict(frame.conditions)

    def _dashcam_stage(self, frame: FrameInput, notes: List[str]) -> Optional[DashcamAnalysis]:
        if frame.precomputed_dashcam is not None:
            return frame.precomputed_dashcam
        if frame.dashcam_image is None:
            return None
        if self._collision_classifier is None:
            notes.append("Dashcam collision classifier is not loaded.")
            return None
        return self._collision_classifier.analyze(frame.dashcam_image)

    def _behavior_stage(self, frame: FrameInput, notes: List[str]) -> Optional[DrivingBehaviorSignal]:
        if frame.precomputed_behavior is not None:
            return frame.precomputed_behavior
        if frame.measurements is None:
            return None
        if self._behavior_detector is None:
            notes.append("Driving-behavior detector is not configured.")
            return None
        return self._behavior_detector.detect(frame.measurements)

    def _incident_text_stage(self, frame: FrameInput, notes: List[str]) -> Optional[IncidentTextAnalysis]:
        if frame.incident_description and self._severity_estimator is not None:
            return self._severity_estimator.predict(frame.incident_description)
        if frame.precomputed_incident_text is not None:
            return frame.precomputed_incident_text
        if frame.incident_description:
            notes.append("Incident text severity model is not loaded.")
        return None

    # ------------------------------------------------------------------ public API
    def analyze_frame(self, frame: FrameInput) -> PipelineResult:
        notes: List[str] = []
        pre_trip = self._pre_trip_stage(frame, notes)
        dashcam = self._dashcam_stage(frame, notes)
        behavior = self._behavior_stage(frame, notes)
        incident_text = self._incident_text_stage(frame, notes)

        history = self._collision_history.setdefault(frame.context.vehicle_id, [])
        if dashcam is not None:
            history.append(dashcam.collision_probability)
            del history[:-MAX_HISTORY_PER_VEHICLE]
        decision = self._fusion.decide(
            FusionSignals(pre_trip_risk=pre_trip, dashcam=dashcam, driving_behavior=behavior, incident_text=incident_text),
            history,
        )

        report = notification = None
        if ResponseAction.GENERATE_INCIDENT_REPORT in decision.actions:
            report = self._report_writer.write(decision, frame.context, frame.conditions, dashcam, incident_text)
        if ResponseAction.NOTIFY_EMERGENCY_AND_INSURANCE in decision.actions and report and self._notifier:
            notification = self._notifier.notify(decision, report, frame.context)
            if notification is not None and not notification.delivered:
                notes.append(f"Emergency notification failed: {notification.status}")

        result = PipelineResult(frame.conditions, pre_trip, dashcam, behavior, incident_text, decision, report, notification, notes)
        if self._incident_log is not None:
            self._incident_log.record(result, frame.context, frame.origin)
        return result

    def analyze_sequence(self, frames: Sequence[FrameInput]) -> List[PipelineResult]:
        self.reset()
        return [self.analyze_frame(frame) for frame in frames]
