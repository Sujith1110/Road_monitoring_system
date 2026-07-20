from dataclasses import dataclass


@dataclass
class FCWResult:
    warning: bool
    level: str
    color: tuple
    message: str


class ForwardCollisionWarning:

    def __init__(self):
        self.safe_ttc = 6.0
        self.warning_ttc = 3.0
        self.danger_ttc = 1.5

    def evaluate(self, ttc, risk):

        if ttc == float("inf"):
            return FCWResult(
                warning=False,
                level="SAFE",
                color=(0,255,0),
                message="Road Clear"
            )

        if risk == "SAFE":
            return FCWResult(
                warning=False,
                level="SAFE",
                color=(0,255,0),
                message="Safe Distance"
            )

        if risk == "WARNING":
            return FCWResult(
                warning=True,
                level="WARNING",
                color=(0,255,255),
                message="Vehicle Ahead"
            )

        if risk == "DANGER":
            return FCWResult(
                warning=True,
                level="DANGER",
                color=(0,165,255),
                message="Collision Risk"
            )

        return FCWResult(
            warning=True,
            level="EMERGENCY",
            color=(0,0,255),
            message="BRAKE IMMEDIATELY!"
        )