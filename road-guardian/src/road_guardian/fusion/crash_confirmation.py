"""Temporal confirmation of a crash: a single noisy frame must never trigger an emergency response."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Sequence

from ..settings import CrashConfirmationSettings


@dataclass(frozen=True)
class CrashConfirmation:
    confirmed: bool
    suspected: bool
    rule: str  # "multi_frame", "single_frame" (only if enabled in the configuration), "waiting" or "none"
    votes: int = 0
    window: int = 0
    newest: float = 0.0
    probability_threshold: float = 0.0
    single_frame_threshold: Optional[float] = None

    @property
    def detail(self) -> str:
        """English description (used in logs, payloads and the report)."""
        if self.rule == "single_frame":
            return f"newest frame at {self.newest:.2f} is above the single-frame threshold {self.single_frame_threshold:.2f}"
        if self.rule == "multi_frame":
            return f"{self.votes} of the last {self.window} frames are above {self.probability_threshold:.2f}"
        if self.rule == "waiting":
            return f"{self.votes} of the last {self.window} frames above threshold; waiting for another confirming frame"
        return ""


def evaluate_crash_confirmation(
    recent_collision_probabilities: Sequence[float], settings: CrashConfirmationSettings
) -> CrashConfirmation:
    """A crash is confirmed when at least `frames_required` of the last `window_size` frames are above
    `probability_threshold`. A single frame alone confirms only if `single_frame_threshold` is configured
    (it is null by default). The crash is only *suspected* when the newest frame is above the threshold
    but the voting rule is not met yet."""
    if not recent_collision_probabilities:
        return CrashConfirmation(False, False, "none")
    window = list(recent_collision_probabilities)[-settings.window_size:]
    newest = window[-1]
    votes = sum(1 for p in window if p >= settings.probability_threshold)
    common = dict(votes=votes, window=len(window), newest=newest,
                  probability_threshold=settings.probability_threshold, single_frame_threshold=settings.single_frame_threshold)
    if votes >= settings.frames_required:
        return CrashConfirmation(True, False, "multi_frame", **common)
    if settings.single_frame_threshold is not None and newest >= settings.single_frame_threshold:
        return CrashConfirmation(True, False, "single_frame", **common)
    if newest >= settings.probability_threshold:
        return CrashConfirmation(False, True, "waiting", **common)
    return CrashConfirmation(False, False, "none", **common)
