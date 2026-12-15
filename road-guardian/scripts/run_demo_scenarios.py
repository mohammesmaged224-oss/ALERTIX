"""Replays every demo scenario through the real pipeline and prints the decision of each frame.

Usage:  python scripts/run_demo_scenarios.py
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from road_guardian.application import build_application  # noqa: E402
from road_guardian.scenarios import load_demo_scenarios  # noqa: E402


def main() -> None:
    application = build_application()
    print("Module status:")
    print(f"  pre-trip risk : {application.status.pre_trip_risk}")
    print(f"  dashcam CV    : {application.status.dashcam_collision}")
    print(f"  incident text : {application.status.incident_text}\n")

    for scenario in load_demo_scenarios():
        print(f"== {scenario.scenario_id} ({scenario.title['en']})")
        results = application.new_pipeline().analyze_sequence(scenario.frames)
        for offset, result in zip(scenario.frame_offsets_seconds, results):
            decision, dashcam = result.decision, result.dashcam
            print(f"  t={offset:>2}s  road_risk={result.pre_trip_risk.risk:.2f}  collision_p={dashcam.collision_probability:.2f}  "
                  f"-> score={decision.risk_score:5.1f}  level={decision.level.value:<7}  "
                  f"{'CRASH CONFIRMED ' if decision.crash_confirmed else ''}{'(suspected) ' if decision.crash_suspected else ''}"
                  f"{'-> notification stored: ' + result.notification.stored_at if result.notification else ''}")
        print()


if __name__ == "__main__":
    main()
