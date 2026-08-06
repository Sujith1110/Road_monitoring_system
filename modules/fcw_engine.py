from dataclasses import dataclass



@dataclass
class FCWResult:
    warning: bool
    level: str
    color: tuple
    message: str
    ttc: float
    risk: str


class ForwardCollisionWarning:

    def __init__(self):
        self.safe_ttc = 6.0
        self.warning_ttc = 3.0
        self.danger_ttc = 1.5

    def evaluate(self, ttc=float("inf"), risk="SAFE"):

        # No collision possible
        if ttc == float("inf"):
            return FCWResult(
                warning=False,
                level="SAFE",
                color=(0, 255, 0),
                message="Road Clear",
                ttc=ttc,
                risk="SAFE"
            )

        # Determine risk automatically from TTC if needed
        if risk == "SAFE":

            if ttc <= self.danger_ttc:
                risk = "EMERGENCY"

            elif ttc <= self.warning_ttc:
                risk = "DANGER"

            elif ttc <= self.safe_ttc:
                risk = "WARNING"

            else:
                risk = "SAFE"

        if risk == "SAFE":
            return FCWResult(
                warning=False,
                level="SAFE",
                color=(0,255,0),
                message="Safe Distance",
                ttc=ttc,
                risk=risk
            )

        elif risk == "WARNING":
            return FCWResult(
                warning=True,
                level="WARNING",
                color=(0,255,255),
                message="Vehicle Ahead",
                ttc=ttc,
                risk=risk
            )

        elif risk == "DANGER":
            return FCWResult(
                warning=True,
                level="DANGER",
                color=(0,165,255),
                message="Collision Risk",
                ttc=ttc,
                risk=risk
            )

        else:
            return FCWResult(
                warning=True,
                level="EMERGENCY",
                color=(0,0,255),
                message="BRAKE IMMEDIATELY!",
                ttc=ttc,
                risk="EMERGENCY"
            )

    def as_dict(self, result: FCWResult):
        return {
            "warning": result.warning,
            "level": result.level,
            "color": result.color,
            "message": result.message,
            "ttc": result.ttc,
            "risk": result.risk
        }