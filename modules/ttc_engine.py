from dataclasses import dataclass
import math


@dataclass
class TTCResult:
    distance: float
    speed: float
    ttc: float
    risk: str


class TTCEngine:

    def __init__(self):
        self.safe_ttc = 6.0
        self.warning_ttc = 3.0
        self.danger_ttc = 1.5

    def calculate(self, distance, relative_speed):

        # Object moving away or stationary
        if relative_speed <= 0:

            return TTCResult(
                distance=distance,
                speed=relative_speed,
                ttc=math.inf,
                risk="SAFE"
            )

        ttc = distance / relative_speed

        if ttc > self.safe_ttc:
            risk = "SAFE"

        elif ttc > self.warning_ttc:
            risk = "WARNING"

        elif ttc > self.danger_ttc:
            risk = "DANGER"

        else:
            risk = "EMERGENCY"

        return TTCResult(
            distance=distance,
            speed=relative_speed,
            ttc=ttc,
            risk=risk
        )