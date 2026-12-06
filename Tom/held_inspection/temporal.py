"""Stabilize paired scores from consecutive views of the same held brick."""

from collections.abc import Sequence
from dataclasses import dataclass

from .dataset import ROLES


@dataclass(frozen=True)
class Verdict:
    """Display state, explanation and signed score relative to the alert cutoff."""

    state: str
    text: str
    score: float | None


def decision(margins: Sequence, delta: float | None) -> tuple[str, str]:
    """Describe the instantaneous two-camera decision."""
    missing = [c for c, v in zip(ROLES, margins, strict=True) if v is None]
    if delta is None:
        if len(missing) == len(ROLES):
            return "no_target", "No held brick detected"
        return "incomplete", f"Need {missing[0]} view"
    if delta >= 0:
        roles = [c for c, v in zip(ROLES, margins, strict=True) if v is not None and v >= 0]
        return "alert", "Anomaly - " + " + ".join(roles)
    return "clear", "Both views clear"


class VideoScore:
    """Average fused evidence by elapsed source time and confirm changes of sign."""

    HALF_LIFE_S = 0.7
    CONFIRM_S = 0.35
    MAX_GAP_S = 1.5

    def __init__(self) -> None:
        self.reset()

    def reset(self) -> None:
        """Discard evidence on source, target or synchronization loss."""
        self.average: float | None = None
        self.last_time: float | None = None
        self.color: str | None = None
        self.alert = False
        self.pending_since: float | None = None
        self.alert_text = "Anomaly"
        self.current: Verdict | None = None

    def update(self, seconds: float, margins: Sequence, delta: float | None, brick: str | None) -> Verdict:
        """Update once per fresh pair. A single available view can never clear a brick."""
        known_color = None if brick == "Uncertain" else brick
        color_changed = known_color is not None and self.color is not None and known_color != self.color
        time_gap = self.last_time is not None and not 0 <= seconds - self.last_time <= self.MAX_GAP_S
        if color_changed or time_gap or all(m is None for m in margins):
            self.reset()
        if known_color:
            self.color = known_color

        state, text = decision(margins, delta)
        if delta is None:
            self.pending_since = None
            self.current = Verdict(state, text, None)
            return self.current

        if self.last_time is None or self.average is None:
            self.average = delta
            self.alert = delta >= 0
        else:
            weight = 1 - 2 ** (-(seconds - self.last_time) / self.HALF_LIFE_S)
            self.average += weight * (delta - self.average)
            if (self.average >= 0) == self.alert:
                self.pending_since = None
            elif self.pending_since is None:
                self.pending_since = seconds
            elif seconds - self.pending_since >= self.CONFIRM_S:
                self.alert = self.average >= 0
                self.pending_since = None
        self.last_time = seconds
        if state == "alert":
            self.alert_text = text
        if self.alert:
            state, text = "alert", self.alert_text if delta >= 0 else self.alert_text + " (recent)"
        elif any(m is None for m in margins):
            state, text = decision(margins, None)
        else:
            state, text = "clear", "Both views clear"
        self.current = Verdict(state, text, self.average)
        return self.current
