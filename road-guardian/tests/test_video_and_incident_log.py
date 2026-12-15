import tempfile
from datetime import datetime
from pathlib import Path

from road_guardian.application import build_application
from road_guardian.data_contracts import DashcamAnalysis, InputSource, RiskLevel
from road_guardian.scenarios import load_demo_scenarios
from road_guardian.video_analysis import SampledFrame, analyze_video_frames, extract_frames
from helpers import RISKY, settings_with_outboxes


class BrightnessClassifier:
    """Stand-in for the CNN: the brighter the frame, the higher the 'collision probability'."""

    def analyze(self, image):
        import numpy as np

        return DashcamAnalysis(float(np.asarray(image).mean() / 255.0), InputSource.TRAINED_MODEL)


def _write_video(path, brightness_per_second, fps=10):
    import cv2
    import numpy as np

    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"MJPG"), fps, (64, 48))
    if not writer.isOpened():
        return False
    for level in brightness_per_second:
        for _ in range(fps):
            writer.write(np.full((48, 64, 3), level, dtype=np.uint8))
    writer.release()
    return True


def test_video_frames_are_sampled_once_per_second():
    with tempfile.TemporaryDirectory() as folder:
        path = Path(folder) / "clip.avi"
        if not _write_video(path, [10, 10, 10, 10]):
            return  # this OpenCV build cannot write test videos: nothing to test here
        frames = extract_frames(path.read_bytes(), every_seconds=1.0, suffix=".avi")
        assert len(frames) == 4 and [round(f.second) for f in frames] == [0, 1, 2, 3]


def test_a_video_goes_through_the_real_pipeline_and_confirms_the_crash_over_time():
    with tempfile.TemporaryDirectory() as folder:
        application = build_application(settings_with_outboxes(Path(folder) / "outbox", Path(folder) / "log.sqlite3"))
        pipeline = application.new_pipeline()
        pipeline._collision_classifier = BrightnessClassifier()  # the CNN is not available in the test environment
        from PIL import Image

        brightness = [20, 25, 30, 40, 215, 230, 240, 245]  # dark road, then a bright flash
        frames = [SampledFrame(float(i), Image.new("RGB", (32, 32), (v, v, v))) for i, v in enumerate(brightness)]
        results, seconds = analyze_video_frames(pipeline, frames, RISKY, start_time=datetime(2026, 12, 4, 18, 0, 0))
        levels = [r.decision.level for r in results]
        assert levels[3] != RiskLevel.CRASH and levels[-1] == RiskLevel.CRASH
        assert sum(1 for r in results if r.notification) == 1 and seconds == list(map(float, range(8)))


def test_incident_log_stores_danger_and_crash_once_and_keeps_operator_feedback():
    with tempfile.TemporaryDirectory() as folder:
        application = build_application(settings_with_outboxes(Path(folder) / "outbox", Path(folder) / "log.sqlite3"))
        scenario = [s for s in load_demo_scenarios() if s.scenario_id == "crash_on_desert_road"][0]
        for _ in range(2):  # replaying the same scenario must not duplicate events
            application.new_pipeline().analyze_sequence(scenario.frames)
        events = application.incident_log.recent()
        assert {e["level"] for e in events} == {"danger", "crash"} and all(e["origin"] == "scenario" for e in events)
        assert len(events) == len({(e["vehicle_id"], e["event_time"], e["level"]) for e in events})

        crash = [e for e in events if e["level"] == "crash"][0]
        application.incident_log.set_feedback(crash["id"], "false_alarm")
        summary = application.incident_log.summary()
        assert summary["false_alarms"] == 1 and summary["total"] == len(events)
        try:
            application.incident_log.set_feedback(crash["id"], "maybe")
        except ValueError:
            return
        raise AssertionError("invalid feedback accepted")


def test_normal_and_warning_decisions_are_not_logged():
    with tempfile.TemporaryDirectory() as folder:
        application = build_application(settings_with_outboxes(Path(folder) / "outbox", Path(folder) / "log.sqlite3"))
        for scenario in load_demo_scenarios()[:2]:
            application.new_pipeline().analyze_sequence(scenario.frames)
        assert application.incident_log.recent() == []
