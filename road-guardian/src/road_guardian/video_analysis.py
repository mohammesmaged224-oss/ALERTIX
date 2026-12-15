"""Dashcam video analysis: sample frames, classify each one, then let the fusion layer confirm the crash over time.

Needs OpenCV (pip install opencv-python-headless) and a loaded dashcam collision classifier.
"""

from __future__ import annotations

import os
import tempfile
from dataclasses import dataclass
from datetime import datetime, timedelta
from typing import Callable, List, Optional, Sequence, Tuple

from .data_contracts import IncidentContext, RoadConditions
from .pipeline import FrameInput, RoadGuardianPipeline


@dataclass(frozen=True)
class SampledFrame:
    second: float
    image: object  # PIL.Image


def extract_frames(video_bytes: bytes, every_seconds: float = 1.0, max_frames: int = 120, suffix: str = ".mp4") -> List[SampledFrame]:
    """Returns one frame every `every_seconds` (at most `max_frames`)."""
    import cv2
    from PIL import Image

    handle, path = tempfile.mkstemp(suffix=suffix)
    try:
        with os.fdopen(handle, "wb") as file:
            file.write(video_bytes)
        capture = cv2.VideoCapture(path)
        if not capture.isOpened():
            raise ValueError("The video could not be opened (unsupported codec or a corrupted file).")
        fps = capture.get(cv2.CAP_PROP_FPS) or 25.0
        step = max(1, int(round(fps * every_seconds)))
        frames: List[SampledFrame] = []
        index = 0
        while len(frames) < max_frames:
            ok, bgr = capture.read()
            if not ok:
                break
            if index % step == 0:
                frames.append(SampledFrame(index / fps, Image.fromarray(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))))
            index += 1
        capture.release()
    finally:
        os.remove(path)
    if not frames:
        raise ValueError("No frames could be read from the video.")
    return frames


def analyze_video_frames(
    pipeline: RoadGuardianPipeline,
    frames: Sequence[SampledFrame],
    conditions: Optional[RoadConditions],
    road_name: str = "Dashcam video",
    vehicle_id: str = "VIDEO-001",
    start_time: Optional[datetime] = None,
    progress: Optional[Callable[[float], None]] = None,
) -> Tuple[List, List[float]]:
    """Runs every frame through the pipeline (real classifier). Returns (results, seconds of each frame)."""
    start = start_time or datetime.now().replace(microsecond=0)
    pipeline.reset()
    results = []
    for number, frame in enumerate(frames):
        context = IncidentContext(road_name=road_name, road_name_en=road_name, timestamp=start + timedelta(seconds=frame.second), vehicle_id=vehicle_id)
        results.append(pipeline.analyze_frame(FrameInput(context=context, conditions=conditions, dashcam_image=frame.image, origin="video")))
        if progress is not None:
            progress((number + 1) / len(frames))
    return results, [f.second for f in frames]
