"""Demo scenarios: scripted situations replayed through the real pipeline."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timedelta
from pathlib import Path
from typing import Dict, List, Optional

import yaml

from .data_contracts import (
    DashcamAnalysis, IncidentContext, IncidentTextAnalysis, InputSource, RoadConditions, VehicleMeasurements,
)
from .pipeline import FrameInput
from .settings import PROJECT_ROOT

DEFAULT_SCENARIOS_PATH = PROJECT_ROOT / "configs" / "demo_scenarios.yaml"


@dataclass(frozen=True)
class DemoScenario:
    scenario_id: str
    title: Dict[str, str]
    description: Dict[str, str]
    road_conditions: RoadConditions
    road_name: str
    vehicle_id: str
    frames: List[FrameInput]
    frame_offsets_seconds: List[int]


def load_demo_scenarios(path: Path = DEFAULT_SCENARIOS_PATH) -> List[DemoScenario]:
    with open(path, "r", encoding="utf-8") as handle:
        raw = yaml.safe_load(handle)

    scenarios: List[DemoScenario] = []
    for item in raw["scenarios"]:
        conditions = RoadConditions(**item["road_conditions"])
        start = datetime.fromisoformat(item["context"]["start"])
        frames: List[FrameInput] = []
        offsets: List[int] = []
        for frame in item["frames"]:
            moment = start + timedelta(seconds=int(frame["seconds"]))
            context = IncidentContext(
                road_name=item["context"]["road_name"], road_name_en=item["context"].get("road_name_en"),
                timestamp=moment, vehicle_id=item["context"]["vehicle_id"],
            )
            measurements = None
            if "measurements" in frame:
                m = frame["measurements"]
                measurements = VehicleMeasurements(
                    speed_kmh=float(m["speed_kmh"]),
                    gap_to_vehicle_ahead_m=None if m.get("gap_m") is None else float(m["gap_m"]),
                    lane_offset_m=float(m.get("lane_offset_m", 0.0)),
                    deceleration_mps2=float(m.get("deceleration_mps2", 0.0)),
                )
            scripted_text: Optional[IncidentTextAnalysis] = None
            if "scripted_severity_probabilities" in frame:
                probabilities = {int(k): float(v) for k, v in frame["scripted_severity_probabilities"].items()}
                scripted_text = IncidentTextAnalysis(
                    severity_probabilities=probabilities,
                    predicted_severity=max(probabilities, key=probabilities.get),
                    source=InputSource.SCENARIO_SCRIPT,
                )
            frames.append(FrameInput(
                context=context, conditions=conditions,
                precomputed_dashcam=DashcamAnalysis(float(frame["collision_probability"]), InputSource.SCENARIO_SCRIPT),
                measurements=measurements,
                incident_description=frame.get("incident_description"), precomputed_incident_text=scripted_text,
                origin="scenario",
            ))
            offsets.append(int(frame["seconds"]))
        scenarios.append(DemoScenario(
            scenario_id=item["id"], title=item["title"], description=item["description"],
            road_conditions=conditions, road_name=item["context"]["road_name"],
            vehicle_id=item["context"]["vehicle_id"], frames=frames, frame_offsets_seconds=offsets,
        ))
    return scenarios
