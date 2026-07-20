import time
from collections import deque


class DriverStateEngine:
    """
    Temporal driver-state analysis engine.

    Converts raw EAR and MAR measurements into meaningful
    driver states such as blinking, sustained eye closure,
    drowsiness and yawning.
    """

    def __init__(
        self,
        ear_threshold=0.24,
        mar_threshold=0.50,
        blink_min_duration=0.08,
        eye_closed_warning_duration=0.50,
        drowsy_duration=1.50,
        critical_duration=3.00,
        yawn_duration=1.20,
    ):
        self.ear_threshold = ear_threshold
        self.mar_threshold = mar_threshold

        self.blink_min_duration = blink_min_duration
        self.eye_closed_warning_duration = (
            eye_closed_warning_duration
        )
        self.drowsy_duration = drowsy_duration
        self.critical_duration = critical_duration
        self.yawn_duration = yawn_duration

        self.eye_closed_start = None
        self.mouth_open_start = None

        self.previous_eye_closed = False
        self.previous_mouth_open = False

        self.blink_count = 0
        self.yawn_count = 0

        self.ear_history = deque(maxlen=5)
        self.mar_history = deque(maxlen=5)

    def _smooth(self, history, value):
        history.append(float(value))

        return sum(history) / len(history)

    def update(self, ear, mar, timestamp=None):
        """
        Process one frame of EAR and MAR measurements.

        Returns a dictionary containing the current
        driver state and temporal measurements.
        """

        if timestamp is None:
            timestamp = time.monotonic()

        smooth_ear = self._smooth(
            self.ear_history,
            ear,
        )

        smooth_mar = self._smooth(
            self.mar_history,
            mar,
        )

        eye_closed = (
            smooth_ear < self.ear_threshold
        )

        mouth_open = (
            smooth_mar > self.mar_threshold
        )

        eye_closed_duration = 0.0
        mouth_open_duration = 0.0

        blink_detected = False
        yawn_detected = False

        if eye_closed:
            if self.eye_closed_start is None:
                self.eye_closed_start = timestamp

            eye_closed_duration = (
                timestamp - self.eye_closed_start
            )

        else:
            if self.eye_closed_start is not None:
                closure_duration = (
                    timestamp - self.eye_closed_start
                )

                if (
                    self.blink_min_duration
                    <= closure_duration
                    < self.eye_closed_warning_duration
                ):
                    self.blink_count += 1
                    blink_detected = True

            self.eye_closed_start = None

        if mouth_open:
            if self.mouth_open_start is None:
                self.mouth_open_start = timestamp

            mouth_open_duration = (
                timestamp - self.mouth_open_start
            )

        else:
            if self.mouth_open_start is not None:
                open_duration = (
                    timestamp - self.mouth_open_start
                )

                if open_duration >= self.yawn_duration:
                    self.yawn_count += 1
                    yawn_detected = True

            self.mouth_open_start = None

        state = "ATTENTIVE"
        risk_level = "LOW"

        if (
            eye_closed_duration
            >= self.critical_duration
        ):
            state = "CRITICAL DROWSINESS"
            risk_level = "CRITICAL"

        elif (
            eye_closed_duration
            >= self.drowsy_duration
        ):
            state = "DROWSY"
            risk_level = "HIGH"

        elif (
            eye_closed_duration
            >= self.eye_closed_warning_duration
        ):
            state = "EYES CLOSED"
            risk_level = "MEDIUM"

        elif (
            mouth_open_duration
            >= self.yawn_duration
        ):
            state = "YAWNING"
            risk_level = "MEDIUM"

        elif blink_detected:
            state = "BLINK"
            risk_level = "LOW"

        elif yawn_detected:
            state = "YAWN COMPLETED"
            risk_level = "LOW"

        self.previous_eye_closed = eye_closed
        self.previous_mouth_open = mouth_open

        return {
            "state": state,
            "risk_level": risk_level,
            "ear": round(ear, 3),
            "smooth_ear": round(smooth_ear, 3),
            "mar": round(mar, 3),
            "smooth_mar": round(smooth_mar, 3),
            "eye_closed": eye_closed,
            "eye_closed_duration": round(
                eye_closed_duration,
                2,
            ),
            "mouth_open": mouth_open,
            "mouth_open_duration": round(
                mouth_open_duration,
                2,
            ),
            "blink_detected": blink_detected,
            "blink_count": self.blink_count,
            "yawn_detected": yawn_detected,
            "yawn_count": self.yawn_count,
        }