"""Bounds shared by the stress runner, CLI, and local workers."""

from dataclasses import dataclass


MAX_STRESS_DEPTH = 8
MAX_SCOUT_SLOTS = 9


@dataclass(frozen=True)
class StressLimits:
    seconds: int = 480
    retries: int = 1
    width: int = 4

    def __post_init__(self):
        if not (30 <= self.seconds <= 1200 and 0 <= self.retries <= 2 and 1 <= self.width <= 6):
            raise ValueError("Stress bounds: 30..1200 seconds, 0..2 retries, and 1..6 ideas per level")
