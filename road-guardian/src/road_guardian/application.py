"""Assembles the pipeline from configuration, loading every model that is available.

A missing model never crashes the app: it is reported in `ModuleStatus` and its signal is simply absent.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Optional

from .emergency_response.incident_log import IncidentLog
from .emergency_response.incident_notifier import IncidentNotifier, InMemoryEmailChannel, SimulatedEmailChannel
from .fusion.risk_fusion_engine import RiskFusionEngine
from .modules.driving_behavior.measurement_behavior_detector import MeasurementBehaviorDetector
from .modules.incident_text.incident_report_writer import IncidentReportWriter
from .modules.incident_text.severity_estimator import TrafficImpactSeverityEstimator
from .modules.pre_trip_risk.risk_model import load_best_available_pre_trip_risk_model
from .pipeline import RoadGuardianPipeline
from .settings import Settings, load_settings

LOGGER = logging.getLogger(__name__)


@dataclass(frozen=True)
class ModuleStatus:
    pre_trip_risk: str
    pre_trip_risk_loaded: bool
    dashcam_collision: str
    dashcam_collision_loaded: bool
    incident_text: str
    incident_text_loaded: bool


@dataclass
class Application:
    settings: Settings
    pipeline: RoadGuardianPipeline
    pre_trip_risk_model: Optional[object]
    collision_classifier: Optional[object]
    severity_estimator: Optional[object]
    incident_log: Optional[IncidentLog]
    status: ModuleStatus

    def new_pipeline(self, write_notification_files: bool = True, record_incidents: bool = True) -> RoadGuardianPipeline:
        """A fresh pipeline sharing the loaded models. Use one per user session (pipelines keep recent-frame state).

        write_notification_files=False keeps the simulated e-mails in memory (interactive screens must not fill the disk).
        record_incidents=False keeps the run out of the incident log."""
        return _assemble_pipeline(
            self.settings, self.pre_trip_risk_model, self.collision_classifier, self.severity_estimator,
            self.incident_log if record_incidents else None, write_notification_files,
        )


def _assemble_pipeline(settings: Settings, pre_trip_model, classifier, estimator, incident_log, write_notification_files: bool) -> RoadGuardianPipeline:
    channel = SimulatedEmailChannel(settings.emergency_response.outbox_directory) if write_notification_files else InMemoryEmailChannel()
    notifier = IncidentNotifier(
        channel=channel,
        recipients=settings.emergency_response.recipients,
        cooldown_seconds=settings.emergency_response.notification_cooldown_seconds,
    )
    return RoadGuardianPipeline(
        fusion_engine=RiskFusionEngine(settings.fusion),
        report_writer=IncidentReportWriter(),
        notifier=notifier,
        pre_trip_risk_model=pre_trip_model,
        collision_classifier=classifier,
        severity_estimator=estimator,
        behavior_detector=MeasurementBehaviorDetector(settings.driving_behavior_rules),
        incident_log=incident_log,
    )


def build_application(settings: Optional[Settings] = None) -> Application:
    settings = settings or load_settings()

    pre_trip_model, pre_trip_message = load_best_available_pre_trip_risk_model(settings)

    classifier, classifier_message = None, ""
    classifier_path = settings.artifact_path("dashcam_collision_classifier")
    if classifier_path.exists():
        try:
            from .modules.dashcam_vision.collision_classifier import DashcamCollisionClassifier

            classifier = DashcamCollisionClassifier.load(classifier_path)
            classifier_message = f"Loaded {classifier.model_name}"
        except Exception as error:  # noqa: BLE001
            classifier_message = f"Could not load {classifier_path.name}: {type(error).__name__}: {error}"
    else:
        classifier_message = f"Checkpoint not found: {classifier_path.name}"

    estimator, estimator_message = None, ""
    severity_path = settings.artifact_path("incident_text_severity_model")
    if severity_path.exists():
        try:
            estimator = TrafficImpactSeverityEstimator.load(severity_path)
            estimator_message = f"Loaded {estimator.model_name}"
        except Exception as error:  # noqa: BLE001
            estimator_message = f"Could not load {severity_path.name}: {type(error).__name__}: {error}"
    else:
        estimator_message = f"Model file not found: {severity_path.name}"

    incident_log: Optional[IncidentLog] = None
    try:
        incident_log = IncidentLog(settings.emergency_response.incident_log_path)
    except OSError as error:
        LOGGER.warning("Incident log disabled: %s", error)

    pipeline = _assemble_pipeline(settings, pre_trip_model, classifier, estimator, incident_log, True)
    status = ModuleStatus(
        pre_trip_risk=pre_trip_message, pre_trip_risk_loaded=pre_trip_model is not None,
        dashcam_collision=classifier_message, dashcam_collision_loaded=classifier is not None,
        incident_text=estimator_message, incident_text_loaded=estimator is not None,
    )
    return Application(settings, pipeline, pre_trip_model, classifier, estimator, incident_log, status)
