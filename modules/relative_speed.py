from dataclasses import dataclass
import time


@dataclass
class SpeedResult:
    object_id: int
    distance: float
    relative_speed: float
    approaching: bool


class RelativeSpeedEstimator:

    def __init__(self):
        self.history = {}

    def update(self, object_id: int, distance: float):

        now = time.time()

        if object_id not in self.history:
            self.history[object_id] = (distance, now)

            return SpeedResult(
                object_id=object_id,
                distance=distance,
                relative_speed=0.0,
                approaching=False,
            )

        previous_distance, previous_time = self.history[object_id]

        dt = now - previous_time

        if dt <= 0:
            dt = 1e-6

        speed = (previous_distance - distance) / dt

        self.history[object_id] = (distance, now)

        return SpeedResult(
            object_id=object_id,
            distance=distance,
            relative_speed=speed,
            approaching=speed > 0,
        )