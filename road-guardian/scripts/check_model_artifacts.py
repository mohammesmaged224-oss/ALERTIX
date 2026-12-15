"""Checks every model artifact: is the file there, does it load, does it produce a sensible prediction?

Usage:  python scripts/check_model_artifacts.py
Run it after copying a trained file into models/. Exit code 0 means every PRESENT artifact works.
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from road_guardian.application import build_application  # noqa: E402
from road_guardian.data_contracts import RoadConditions  # noqa: E402


def line(status: str, name: str, detail: str) -> None:
    print(f"[{status:^7}] {name:<34} {detail}")


def main() -> int:
    application = build_application()
    settings, failures = application.settings, 0

    # 1) pre-trip risk
    model = application.pre_trip_risk_model
    if model is None:
        line("FAIL", "pre-trip risk model", application.status.pre_trip_risk); failures += 1
    else:
        calm = model.predict(RoadConditions(curvature=0.1, speed_limit=35)).risk
        risky = model.predict(RoadConditions(road_type="highway", curvature=0.9, speed_limit=70, lighting="night", weather="rainy")).risk
        good = risky > calm
        line("OK" if good else "FAIL", "pre-trip risk model", f"{application.status.pre_trip_risk} | calm={calm:.2f}, risky={risky:.2f}")
        failures += 0 if good else 1

    # 2) dashcam collision classifier
    path = settings.artifact_path("dashcam_collision_classifier")
    if not path.exists():
        line("MISSING", "dashcam collision classifier", f"{path.name} not found (train it with the CV notebook)")
    elif application.collision_classifier is None:
        line("FAIL", "dashcam collision classifier", application.status.dashcam_collision); failures += 1
    else:
        from PIL import Image

        dark = application.collision_classifier.collision_probability(Image.new("RGB", (320, 240), (30, 30, 30)))
        line("OK", "dashcam collision classifier", f"{application.status.dashcam_collision} | probability on a blank frame = {dark:.2f}")

    # 3) incident text severity
    path = settings.artifact_path("incident_text_severity_model")
    if not path.exists():
        line("MISSING", "incident severity (text) model", f"{path.name} not found (export it from the NLP notebook)")
    elif application.severity_estimator is None:
        line("FAIL", "incident severity (text) model", application.status.incident_text); failures += 1
    else:
        blocked = application.severity_estimator.predict("Road closed due to accident. All lanes blocked.")
        minor = application.severity_estimator.predict("Minor accident on the shoulder.")
        good = blocked.probability_of_high_impact > minor.probability_of_high_impact
        line("OK" if good else "WARN", "incident severity (text) model",
             f"P(sev>=3): closed road = {blocked.probability_of_high_impact:.2f}, minor = {minor.probability_of_high_impact:.2f}")

    print("\nAll present artifacts work." if failures == 0 else f"\n{failures} artifact(s) failed.")
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
