from dataclasses import dataclass, field
from collections import deque
from typing import Tuple
import time


@dataclass
class TrackedObject:

    track_id: int

    class_name: str

    confidence: float

    bbox: Tuple[int, int, int, int]

    center: Tuple[int, int]

    first_seen: float = field(default_factory=time.time)

    last_seen: float = field(default_factory=time.time)

    age: float = 0.0

    lost_frames: int = 0

    history: deque = field(default_factory=lambda: deque(maxlen=30))

    velocity: Tuple[float, float] = (0.0, 0.0)

    distance: float | None = None

    relative_speed: float = 0.0

    ttc: float | None = None

    risk_score: float = 0.0

    def update(
        self,
        bbox,
        center,
        confidence,
    ):

        now = time.time()

        dt = now - self.last_seen

        if dt > 0 and len(self.history) > 0:

            previous = self.history[-1]

            dx = center[0] - previous[0]

            dy = center[1] - previous[1]

            self.velocity = (
                dx / dt,
                dy / dt,
            )

        self.history.append(center)

        self.bbox = bbox

        self.center = center

        self.confidence = confidence

        self.last_seen = now

        self.age = now - self.first_seen

        self.lost_frames = 0

    def mark_missing(self):

        self.lost_frames += 1