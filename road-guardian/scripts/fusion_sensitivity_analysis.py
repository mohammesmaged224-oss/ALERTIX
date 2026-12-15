"""Fusion sensitivity analysis: what happens if one source is removed, or a weight is changed?

There is no joint dataset to measure fusion accuracy, so we test its behavior instead:
  1. Source ablation: final decision of every demo scenario with each source removed.
  2. Weight robustness: do the four scenarios keep their levels when the weights move by +-50%?
Writes reports/fusion_sensitivity.json and reports/fusion_sensitivity.png.

Usage:  python scripts/fusion_sensitivity_analysis.py
"""

from __future__ import annotations

import json
import sys
from dataclasses import replace
from pathlib import Path

try:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt  # noqa: E402
except ImportError:  # pragma: no cover
    raise SystemExit("This script needs matplotlib: pip install -r requirements-dev.txt")

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from road_guardian.application import build_application  # noqa: E402
from road_guardian.data_contracts import FusionSignals  # noqa: E402
from road_guardian.fusion.risk_fusion_engine import RiskFusionEngine  # noqa: E402
from road_guardian.scenarios import load_demo_scenarios  # noqa: E402

REPORTS = ROOT / "reports"


def final_signals(result):
    return FusionSignals(result.pre_trip_risk, result.dashcam, result.driving_behavior, result.incident_text)


def without(signals: FusionSignals, source: str) -> FusionSignals:
    if source == "road_context":
        return replace(signals, pre_trip_risk=None)
    if source == "reported_incident_text":
        return replace(signals, incident_text=None)
    if source == "collision_vision":
        return replace(signals, dashcam=None)
    if source == "driving_behavior":
        return replace(signals, driving_behavior=None)
    return signals


def main() -> None:
    application = build_application()
    settings = application.settings  # the incident log is not written by this script
    scenarios = load_demo_scenarios()
    finals = {}
    for scenario in scenarios:
        results = application.new_pipeline(write_notification_files=False, record_incidents=False).analyze_sequence(scenario.frames)
        finals[scenario.scenario_id] = (final_signals(results[-1]), [r.dashcam.collision_probability for r in results])

    engine = RiskFusionEngine(settings.fusion)
    sources = ["road_context", "collision_vision", "driving_behavior", "reported_incident_text"]
    ablation = {}
    for scenario_id, (signals, history) in finals.items():
        row = {"all_sources": engine.decide(signals, history)}
        for source in sources:
            # removing the collision classifier also removes its recent-frame history
            history_variant = [0.0] * len(history) if source == "collision_vision" else history
            row[f"without_{source}"] = engine.decide(without(signals, source), history_variant)
        ablation[scenario_id] = {k: {"score": d.risk_score, "level": d.level.value} for k, d in row.items()}

    robustness = []
    expected = {sid: ablation[sid]["all_sources"]["level"] for sid in finals}
    for name, factor in (("-50%", 0.5), ("-25%", 0.75), ("baseline", 1.0), ("+25%", 1.25), ("+50%", 1.5)):
        f = settings.fusion
        scaled = replace(
            f,
            road_context_weight=min(1.0, f.road_context_weight * factor),
            reported_incident_text_weight=min(1.0, f.reported_incident_text_weight * factor),
            driving_behavior_weights={k: min(1.0, v * factor) for k, v in f.driving_behavior_weights.items()},
        )
        scaled_engine = RiskFusionEngine(scaled)
        levels = {sid: scaled_engine.decide(sig, hist).level.value for sid, (sig, hist) in finals.items()}
        robustness.append({"weights_scaled": name, "levels": levels, "same_levels_as_baseline": levels == expected})

    REPORTS.mkdir(exist_ok=True)
    (REPORTS / "fusion_sensitivity.json").write_text(json.dumps({"ablation": ablation, "weight_robustness": robustness}, indent=2), encoding="utf-8")

    labels = ["all"] + [s.replace("_", "\n") for s in sources]
    figure, axes = plt.subplots(1, len(finals), figsize=(15, 3.6), sharey=True)
    colors = {"normal": "#22c55e", "warning": "#f59e0b", "danger": "#f97316", "crash": "#ef4444"}
    for axis, (scenario_id, row) in zip(axes, ablation.items()):
        keys = ["all_sources"] + [f"without_{s}" for s in sources]
        scores = [row[k]["score"] for k in keys]
        axis.bar(range(len(keys)), scores, color=[colors[row[k]["level"]] for k in keys])
        axis.set_xticks(range(len(keys)))
        axis.set_xticklabels(["all"] + [f"-{s.split('_')[0]}" for s in sources], rotation=35, fontsize=8)
        axis.set_title(scenario_id.replace("_", " "), fontsize=9)
        axis.axhline(settings.fusion.warning_threshold, ls="--", c="gray", lw=.7)
        axis.axhline(settings.fusion.danger_threshold, ls="--", c="gray", lw=.7)
        axis.set_ylim(0, 100)
    axes[0].set_ylabel("risk score")
    figure.suptitle("Fusion source ablation (bar color = resulting level)", fontsize=11)
    figure.tight_layout()
    figure.savefig(REPORTS / "fusion_sensitivity.png", dpi=140)

    print("Source ablation (score / level):")
    for scenario_id, row in ablation.items():
        print(f"  {scenario_id}: " + " | ".join(f"{k.replace('without_', '-')}={v['score']:.0f}/{v['level']}" for k, v in row.items()))
    print("\nWeight robustness:")
    for item in robustness:
        print(f"  weights {item['weights_scaled']:>8}: same levels as baseline = {item['same_levels_as_baseline']}  {item['levels']}")


if __name__ == "__main__":
    main()
