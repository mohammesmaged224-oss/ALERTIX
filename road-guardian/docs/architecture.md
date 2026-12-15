# Architecture

## Data flow

```mermaid
flowchart TB
  subgraph Inputs
    C[RoadConditions]; F[Dashcam frame]; M[VehicleMeasurements]; T[Incident description]
  end
  subgraph Modules
    ML[pre_trip_risk<br/>monotonic gradient boosting / linear fallback]
    CV[dashcam_vision<br/>CNN collision classifier]
    BR[driving_behavior<br/>explicit rules]
    NLP[incident_text<br/>TF-IDF + LogReg severity]
  end
  C --> ML --> S[FusionSignals]
  F --> CV --> S
  M --> BR --> S
  T --> NLP --> S
  S --> FUS[RiskFusionEngine]
  H[recent collision probabilities<br/>per vehicle] --> FUS
  FUS --> D[FusionDecision: score, level, actions, contributions, crash-rule points]
  D -->|crash level| REP[IncidentReportWriter]
  REP --> NOT[IncidentNotifier -> channel]
  D -->|danger / crash| LOG[(IncidentLog, SQLite)]
```

## Contracts

Every stage speaks the dataclasses in `src/road_guardian/data_contracts.py`
(`RoadConditions`, `VehicleMeasurements`, `PreTripRiskPrediction`, `DashcamAnalysis`, `DrivingBehaviorSignal`, `IncidentTextAnalysis`,
`FusionSignals`, `FusionDecision`, `IncidentReport`, `EmergencyNotification`, `PipelineResult`).
A module can be replaced by anything that returns the same object.

## Design decisions

* **Graceful degradation.** A missing model removes its signal; the fusion reports `missing_sources` and still decides.
* **Provenance on every signal.** `InputSource` (`trained_model`, `linear_fallback`, `measurement_rules`, `scenario_script`) is shown in the UI, so scripted inputs are never presented as model outputs.
* **A crash is never confirmed from one frame.** It needs 2 of the last 3 frames above 0.80 (configurable; a single-frame shortcut exists only if `single_frame_threshold` is set, and it is `null` by default).
* **History per vehicle.** Recent frames and the notification cooldown are kept per `vehicle_id`.
* **Safety path never depends on delivery.** A failing notification channel yields a `FAILED` notification and a note; the decision, report and log are unaffected, and delivery is retried on the next frame.
* **Behavior comes from measurements, not images.** The CV model only answers "is this frame a collision?".
* **Configuration, not constants.** All weights, thresholds, rules, actions and messages live in `configs/default.yaml`; `settings.py` validates them.
* **Replaceable response channel.** `NotificationChannel` is a small protocol; `SimulatedEmailChannel` writes to `outputs/emergency_outbox/`, `InMemoryEmailChannel` keeps everything in memory (used by interactive screens). A real API channel needs one new class.
* **Per-session pipelines.** `Application.new_pipeline()` gives each user a pipeline with its own frame history and cooldown.
* **Operator feedback loop.** `IncidentLog` stores Danger/Crash events once and lets the operator mark them as false alarms: the data needed to calibrate thresholds later.
