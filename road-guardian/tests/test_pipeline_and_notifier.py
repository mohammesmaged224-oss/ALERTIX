import tempfile
from datetime import datetime, timedelta
from pathlib import Path

from road_guardian.application import build_application
from road_guardian.data_contracts import DashcamAnalysis, RiskLevel
from road_guardian.emergency_response.incident_notifier import IncidentNotifier, SimulatedEmailChannel
from road_guardian.modules.incident_text.incident_report_writer import IncidentReportWriter
from road_guardian.pipeline import FrameInput, RoadGuardianPipeline
from road_guardian.scenarios import load_demo_scenarios
from road_guardian.settings import load_settings
from helpers import RISKY, context, default_engine, settings_with_outboxes, signals


def _application(folder):
    return build_application(settings_with_outboxes(Path(folder) / "outbox", Path(folder) / "log.sqlite3"))


def _frame(probability, vehicle="VEH-T", seconds=0):
    when = datetime(2026, 12, 4, 12, 0, 0) + timedelta(seconds=seconds)
    return FrameInput(context=context(vehicle=vehicle, when=when), conditions=RISKY, precomputed_dashcam=DashcamAnalysis(probability))


def test_there_are_four_demo_scenarios():
    assert [s.scenario_id for s in load_demo_scenarios()] == [
        "calm_road", "tailgating_in_rain", "lane_departure_at_night", "crash_on_desert_road"]


def test_scenarios_produce_the_expected_levels_and_behaviors_come_from_measurements():
    with tempfile.TemporaryDirectory() as folder:
        application = _application(folder)
        final = {}
        for scenario in load_demo_scenarios():
            results = application.new_pipeline().analyze_sequence(scenario.frames)
            final[scenario.scenario_id] = (results[-1].decision.level, results[min(1, len(results) - 1)].driving_behavior.label)
        assert [level for level, _ in final.values()] == [RiskLevel.NORMAL, RiskLevel.WARNING, RiskLevel.DANGER, RiskLevel.CRASH]
        assert final["tailgating_in_rain"][1] == "tailgating" and final["lane_departure_at_night"][1] == "lane_departure"


def test_crash_scenario_confirms_late_and_notifies_exactly_once():
    with tempfile.TemporaryDirectory() as folder:
        application = _application(folder)
        scenario = [s for s in load_demo_scenarios() if s.scenario_id == "crash_on_desert_road"][0]
        results = application.new_pipeline().analyze_sequence(scenario.frames)
        first_crash = next(i for i, r in enumerate(results) if r.decision.level == RiskLevel.CRASH)
        assert results[first_crash - 1].decision.crash_suspected
        assert sum(1 for r in results if r.notification) == 1
        assert len(list((Path(folder) / "outbox").glob("*.json"))) == 1


def test_one_confident_frame_never_notifies_the_emergency_service():
    with tempfile.TemporaryDirectory() as folder:
        application = _application(folder)
        result = application.new_pipeline().analyze_frame(_frame(0.999))
        assert result.decision.level != RiskLevel.CRASH and result.notification is None
        assert not list((Path(folder) / "outbox").glob("*"))


def test_frame_history_is_kept_per_vehicle():
    with tempfile.TemporaryDirectory() as folder:
        pipeline = _application(folder).new_pipeline()
        pipeline.analyze_frame(_frame(0.85, vehicle="A"))
        second_vehicle = pipeline.analyze_frame(_frame(0.85, vehicle="B"))
        assert not second_vehicle.decision.crash_confirmed  # vehicle B has only ONE frame so far
        same_vehicle = pipeline.analyze_frame(_frame(0.86, vehicle="A", seconds=2))
        assert same_vehicle.decision.crash_confirmed


def test_a_failing_notification_channel_never_breaks_the_decision():
    with tempfile.TemporaryDirectory() as folder:
        blocker = Path(folder) / "not_a_directory"
        blocker.write_text("this file blocks the outbox path", encoding="utf-8")
        settings = settings_with_outboxes(blocker / "outbox", Path(folder) / "log.sqlite3")
        pipeline = build_application(settings).new_pipeline()
        results = [pipeline.analyze_frame(_frame(p, seconds=i * 2)) for i, p in enumerate((0.85, 0.9))]
        assert results[-1].decision.level == RiskLevel.CRASH
        assert results[-1].notification is not None and not results[-1].notification.delivered
        assert any("failed" in note for note in results[-1].notes)


def test_interactive_pipelines_keep_the_e_mails_in_memory():
    with tempfile.TemporaryDirectory() as folder:
        application = _application(folder)
        pipeline = application.new_pipeline(write_notification_files=False, record_incidents=False)
        results = [pipeline.analyze_frame(_frame(p, seconds=i * 2)) for i, p in enumerate((0.85, 0.9))]
        assert results[-1].notification.status == "SIMULATED_SENT" and results[-1].notification.stored_at is None
        assert not (Path(folder) / "outbox").exists() or not list((Path(folder) / "outbox").glob("*"))


def test_pipeline_degrades_gracefully_without_any_model():
    pipeline = RoadGuardianPipeline(default_engine(), IncidentReportWriter())
    result = pipeline.analyze_frame(FrameInput(context=context(), conditions=RISKY))
    assert result.decision.level == RiskLevel.NORMAL
    assert any("not loaded" in note for note in result.notes)
    assert "collision_vision" in result.decision.missing_sources


def test_notifier_cooldown_blocks_repeats_then_allows_a_new_incident_later():
    with tempfile.TemporaryDirectory() as folder:
        settings = load_settings()
        notifier = IncidentNotifier(SimulatedEmailChannel(Path(folder)), settings.emergency_response.recipients, cooldown_seconds=300)
        decision = default_engine().decide(signals(pre_trip=0.4, collision=0.95), [0.9, 0.95])
        writer = IncidentReportWriter()
        start = datetime(2026, 12, 4, 12, 0, 0)
        report = writer.write(decision, context(when=start), RISKY)
        assert notifier.notify(decision, report, context(when=start)) is not None
        assert notifier.notify(decision, report, context(when=start + timedelta(seconds=60))) is None
        assert notifier.notify(decision, report, context(when=start + timedelta(seconds=400))) is not None
        assert notifier.notify(decision, report, context(vehicle="OTHER", when=start)) is not None
