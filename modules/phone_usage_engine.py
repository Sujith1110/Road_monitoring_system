"""
Phone Usage Decision Engine
────────────────────────────────────────────────────────────────────
Responsibilities:
    • Convert raw phone perception into driver phone-usage evidence
    • Stabilize intermittent YOLO detections
    • Maintain short temporal evidence history
    • Calculate an explainable phone usage risk score
    • Produce a final phone usage decision for downstream risk fusion

Architecture:
    PhoneUsageDetector
            ↓
    PhoneUsageEngine
            ↓
    Driver / Road Risk Fusion
            ↓
    Intelligent Decision Engine
            ↓
    Alert System

Important:
    Phone detection does NOT automatically mean phone usage.
"""

import time
from collections import deque
from typing import Optional


class PhoneUsageEngine:
    """
    Temporal decision engine for driver phone-usage inference.

    This engine separates raw YOLO phone perception from
    the final safety decision.

    Expected phone perception input example:

        {
            "phone_detected": True,
            "persistent": True,
            "duration": 1.25,
            "confidence": 0.91,
            "phone_count": 1,
        }

    Optional contextual evidence:

        phone_in_driver_zone
        phone_near_face
        looking_down
        distracted
    """

    STATE_NO_PHONE = "NO_PHONE"
    STATE_PHONE_VISIBLE = "PHONE_VISIBLE"
    STATE_POSSIBLE_USAGE = "POSSIBLE_PHONE_USAGE"
    STATE_PHONE_USAGE = "PHONE_USAGE"

    def __init__(
        self,
        history_size: int = 12,
        detection_threshold: float = 0.45,
        possible_usage_threshold: float = 0.45,
        usage_threshold: float = 0.68,
        minimum_usage_duration: float = 0.8,
        lost_frame_tolerance: int = 4,
    ):
        self.history_size = max(
            3,
            int(history_size),
        )

        self.detection_threshold = float(
            detection_threshold
        )

        self.possible_usage_threshold = float(
            possible_usage_threshold
        )

        self.usage_threshold = float(
            usage_threshold
        )

        self.minimum_usage_duration = float(
            minimum_usage_duration
        )

        self.lost_frame_tolerance = max(
            0,
            int(lost_frame_tolerance),
        )

        self._detection_history = deque(
            maxlen=self.history_size
        )

        self._confidence_history = deque(
            maxlen=self.history_size
        )

        self._last_seen_time: Optional[float] = None

        self._usage_start_time: Optional[float] = None

        self._lost_frames = 0

        self._last_state = self.STATE_NO_PHONE

    def update(
        self,
        phone_results: dict,
        *,
        phone_in_driver_zone: bool = False,
        phone_near_face: bool = False,
        looking_down: bool = False,
        distracted: bool = False,
        now: Optional[float] = None,
    ) -> dict:
        """
        Update the phone usage decision engine.

        Returns a normalized decision dictionary suitable for
        Driver–Road Risk Fusion and AlertSystem integration.
        """

        if now is None:
            now = time.time()

        # ─────────────────────────────────────────────
        # Raw perception extraction
        # ─────────────────────────────────────────────

        raw_detected = bool(
            phone_results.get(
                "phone_detected",
                phone_results.get(
                    "detected",
                    False,
                ),
            )
        )

        confidence = self._safe_float(
            phone_results.get(
                "confidence",
                0.0,
            )
        )

        persistent = bool(
            phone_results.get(
                "persistent",
                phone_results.get(
                    "phone_persistent",
                    False,
                ),
            )
        )

        detector_duration = self._safe_float(
            phone_results.get(
                "duration",
                phone_results.get(
                    "phone_duration",
                    0.0,
                ),
            )
        )

        # ─────────────────────────────────────────────
        # Validate YOLO detection
        # ─────────────────────────────────────────────

        valid_detection = (
            raw_detected
            and confidence >= self.detection_threshold
        )

        if valid_detection:
            self._lost_frames = 0
            self._last_seen_time = now

        else:
            self._lost_frames += 1

        # Short-term detection persistence.
        #
        # YOLO may lose an object for one or more frames because
        # of blur, occlusion, hand movement, or lighting changes.
        # Do not immediately remove phone evidence.
        stable_detected = (
            valid_detection
            or (
                self._last_seen_time is not None
                and self._lost_frames
                <= self.lost_frame_tolerance
            )
        )

        # ─────────────────────────────────────────────
        # Temporal history
        # ─────────────────────────────────────────────

        self._detection_history.append(
            1.0 if valid_detection else 0.0
        )

        self._confidence_history.append(
            confidence if valid_detection else 0.0
        )

        detection_ratio = self._mean(
            self._detection_history
        )

        mean_confidence = self._mean(
            self._confidence_history
        )

        # ─────────────────────────────────────────────
        # Evidence-based usage score
        # ─────────────────────────────────────────────

        usage_score, evidence = self._calculate_score(
            stable_detected=stable_detected,
            detection_ratio=detection_ratio,
            mean_confidence=mean_confidence,
            persistent=persistent,
            detector_duration=detector_duration,
            phone_in_driver_zone=phone_in_driver_zone,
            phone_near_face=phone_near_face,
            looking_down=looking_down,
            distracted=distracted,
        )

        # ─────────────────────────────────────────────
        # Candidate phone usage
        # ─────────────────────────────────────────────

        candidate_usage = (
            stable_detected
            and usage_score >= self.usage_threshold
        )

        # The decision engine owns the confirmation timer.
        #
        # Raw detector duration is evidence only.
        # It must never directly force PHONE_USAGE.
        if candidate_usage:
            if self._usage_start_time is None:
                self._usage_start_time = now

        else:
            self._usage_start_time = None

        usage_duration = 0.0

        if self._usage_start_time is not None:
            usage_duration = max(
                0.0,
                now - self._usage_start_time,
            )

        # ─────────────────────────────────────────────
        # Hardened temporal confirmation
        # ─────────────────────────────────────────────

        confirmed_usage = (
            candidate_usage
            and usage_duration
            >= self.minimum_usage_duration
        )

        # ─────────────────────────────────────────────
        # State decision
        # ─────────────────────────────────────────────

        if confirmed_usage:
            state = self.STATE_PHONE_USAGE

        elif (
            stable_detected
            and usage_score
            >= self.possible_usage_threshold
        ):
            state = self.STATE_POSSIBLE_USAGE

        elif stable_detected:
            state = self.STATE_PHONE_VISIBLE

        else:
            state = self.STATE_NO_PHONE

        phone_usage = (
            state == self.STATE_PHONE_USAGE
        )

        # ─────────────────────────────────────────────
        # State transition tracking
        # ─────────────────────────────────────────────

        previous_state = self._last_state

        state_changed = (
            state != previous_state
        )

        if state_changed:
            print(
                "[PHONE USAGE ENGINE] "
                f"{previous_state} -> {state}"
            )

        self._last_state = state

        # ─────────────────────────────────────────────
        # Normalized engine result
        # ─────────────────────────────────────────────

        return {
            "state": state,
            "phone_usage": phone_usage,
            "phone_detected": stable_detected,
            "raw_phone_detected": raw_detected,
            "detection_ratio": round(
                detection_ratio,
                3,
            ),
            "confidence": round(
                confidence,
                3,
            ),
            "mean_confidence": round(
                mean_confidence,
                3,
            ),
            "usage_score": round(
                usage_score,
                3,
            ),
            "usage_duration": round(
                usage_duration,
                3,
            ),
            "detector_duration": round(
                detector_duration,
                3,
            ),
            "lost_frames": self._lost_frames,
            "state_changed": state_changed,
            "previous_state": previous_state,
            "evidence": evidence,
        }

    def reset(self):
        """
        Reset all temporal phone-usage state.
        """

        self._detection_history.clear()

        self._confidence_history.clear()

        self._last_seen_time = None

        self._usage_start_time = None

        self._lost_frames = 0

        self._last_state = self.STATE_NO_PHONE

    @staticmethod
    def _calculate_score(
        *,
        stable_detected: bool,
        detection_ratio: float,
        mean_confidence: float,
        persistent: bool,
        detector_duration: float,
        phone_in_driver_zone: bool,
        phone_near_face: bool,
        looking_down: bool,
        distracted: bool,
    ):
        """
        Calculate an explainable evidence-based usage score.

        This value is a deterministic safety evidence score.

        It is NOT a statistical probability.
        """

        if not stable_detected:
            return 0.0, {
                "phone_visible": False,
                "persistent": False,
                "driver_zone": False,
                "near_face": False,
                "looking_down": False,
                "distracted": False,
            }

        evidence = {
            "phone_visible": True,
            "persistent": bool(
                persistent
            ),
            "driver_zone": bool(
                phone_in_driver_zone
            ),
            "near_face": bool(
                phone_near_face
            ),
            "looking_down": bool(
                looking_down
            ),
            "distracted": bool(
                distracted
            ),
        }

        score = 0.0

        # ─────────────────────────────────────────────
        # Raw phone perception evidence
        # ─────────────────────────────────────────────

        score += min(
            max(
                mean_confidence,
                0.0,
            ),
            1.0,
        ) * 0.15

        score += min(
            max(
                detection_ratio,
                0.0,
            ),
            1.0,
        ) * 0.15

        # ─────────────────────────────────────────────
        # Temporal perception evidence
        # ─────────────────────────────────────────────

        if persistent:
            score += 0.15

        if detector_duration >= 0.8:
            score += 0.05

        # ─────────────────────────────────────────────
        # Driver-phone spatial evidence
        # ─────────────────────────────────────────────

        if phone_in_driver_zone:
            score += 0.20

        if phone_near_face:
            score += 0.15

        # ─────────────────────────────────────────────
        # Driver attention evidence
        # ─────────────────────────────────────────────

        if looking_down:
            score += 0.10

        if distracted:
            score += 0.05

        return (
            min(
                score,
                1.0,
            ),
            evidence,
        )

    @staticmethod
    def _safe_float(value) -> float:
        """
        Safely convert an input value to float.
        """

        try:
            return float(value)

        except (
            TypeError,
            ValueError,
        ):
            return 0.0

    @staticmethod
    def _mean(values) -> float:
        """
        Calculate mean value safely.
        """

        if not values:
            return 0.0

        return sum(values) / len(values)