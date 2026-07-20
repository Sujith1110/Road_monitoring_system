"""
Phone Usage Detector
────────────────────────────────────────────────────────────────────
Responsibilities:
  • Detect cell phones using YOLO
  • Preserve raw phone detections
  • Apply temporal persistence
  • Distinguish PHONE_NOT_DETECTED and PHONE_PRESENT

Future stages:
  • Driver-zone relevance
  • Hand proximity
  • Face proximity
  • Head-pose fusion
  • PHONE_USAGE confidence scoring
"""

import time
from collections import deque
from pathlib import Path

from ultralytics import YOLO


class PhoneUsageDetector:
    """
    YOLO-based phone perception module.

    Important:
    A detected phone is NOT automatically classified
    as active phone usage.
    """

    PHONE_CLASS_NAME = "cell phone"

    def __init__(
        self,
        model_path,
        confidence_threshold=0.45,
        persistence_seconds=1.0,
        history_size=30,
        device=0,
    ):
        self.model_path = Path(model_path)

        self.confidence_threshold = (
            confidence_threshold
        )

        self.persistence_seconds = (
            persistence_seconds
        )

        self.device = device

        if not self.model_path.exists():
            raise FileNotFoundError(
                f"YOLO model not found: "
                f"{self.model_path}"
            )

        print(
            "[PhoneUsageDetector] "
            "Loading YOLO model..."
        )

        self.model = YOLO(
            str(self.model_path)
        )

        print(
            "[PhoneUsageDetector] "
            "YOLO model loaded."
        )

        self.detection_history = deque(
            maxlen=history_size
        )

        self.phone_first_seen = None

        self.last_phone_seen = None

    def process(self, frame):
        """
        Process one frame.

        Returns structured phone perception results.
        """

        now = time.monotonic()

        detections = []

        results = self.model.predict(
            source=frame,
            conf=self.confidence_threshold,
            device=self.device,
            verbose=False,
        )

        for result in results:

            if result.boxes is None:
                continue

            for box in result.boxes:

                class_id = int(
                    box.cls[0].item()
                )

                confidence = float(
                    box.conf[0].item()
                )

                class_name = self.model.names[
                    class_id
                ]

                if (
                    class_name
                    != self.PHONE_CLASS_NAME
                ):
                    continue

                x1, y1, x2, y2 = map(
                    int,
                    box.xyxy[0].tolist(),
                )

                detections.append(
                    {
                        "class_id": class_id,
                        "class_name": class_name,
                        "confidence": confidence,
                        "bbox": (
                            x1,
                            y1,
                            x2,
                            y2,
                        ),
                    }
                )

        phone_detected = len(detections) > 0

        self.detection_history.append(
            phone_detected
        )

        if phone_detected:

            if self.phone_first_seen is None:
                self.phone_first_seen = now

            self.last_phone_seen = now

            phone_duration = (
                now - self.phone_first_seen
            )

        else:

            phone_duration = 0.0

            self.phone_first_seen = None

        phone_persistent = (
            phone_detected
            and phone_duration
            >= self.persistence_seconds
        )

        if phone_persistent:
            phone_state = "PHONE_PRESENT"

        elif phone_detected:
            phone_state = "PHONE_DETECTED"

        else:
            phone_state = "PHONE_NOT_DETECTED"

        max_confidence = max(
            (
                detection["confidence"]
                for detection in detections
            ),
            default=0.0,
        )

        return {
            "phone_state": phone_state,
            "phone_detected": phone_detected,
            "phone_persistent": phone_persistent,
            "phone_duration": round(
                phone_duration,
                3,
            ),
            "phone_confidence": round(
                max_confidence,
                3,
            ),
            "phone_count": len(detections),
            "detections": detections,

            # Deliberately False at this stage.
            # Detection alone does not prove usage.
            "phone_usage": False,
        }