"""
Driver–Phone Spatial Intelligence
────────────────────────────────────────────────────────────────────
Responsibilities:
    • Analyze phone position relative to the detected driver face
    • Determine whether a phone is inside the driver's interaction zone
    • Detect phone proximity to the driver's face
    • Estimate coarse downward-attention evidence
    • Reject spatially irrelevant phone detections
    • Produce normalized spatial evidence for PhoneUsageEngine

Architecture:
    YOLO Phone Detection
            +
    MediaPipe Face Geometry
            ↓
    PhoneSpatialAnalyzer
            ↓
    PhoneUsageEngine
            ↓
    Driver–Road Risk Fusion
"""


import math
from typing import Optional, Sequence


class PhoneSpatialAnalyzer:
    """
    Analyze spatial relationships between a driver's face
    and detected phone bounding boxes.

    Bounding box format:

        (x1, y1, x2, y2)

    Face landmarks are expected as normalized MediaPipe
    landmarks with x, y and optional z attributes.
    """

    POSITION_UNKNOWN = "UNKNOWN"
    POSITION_LEFT = "LEFT"
    POSITION_RIGHT = "RIGHT"
    POSITION_CENTER = "CENTER"
    POSITION_LOWER_LEFT = "LOWER_LEFT"
    POSITION_LOWER_RIGHT = "LOWER_RIGHT"
    POSITION_LOWER_CENTER = "LOWER_CENTER"
    POSITION_UPPER_LEFT = "UPPER_LEFT"
    POSITION_UPPER_RIGHT = "UPPER_RIGHT"
    POSITION_UPPER_CENTER = "UPPER_CENTER"

    # MediaPipe Face Mesh indices
    NOSE_TIP = 1
    CHIN = 152
    FOREHEAD = 10

    LEFT_FACE = 234
    RIGHT_FACE = 454

    LEFT_EYE_OUTER = 33
    RIGHT_EYE_OUTER = 263

    def __init__(
        self,
        near_face_threshold: float = 1.35,
        driver_zone_horizontal_scale: float = 1.75,
        driver_zone_upper_scale: float = 0.80,
        driver_zone_lower_scale: float = 3.20,
        looking_down_threshold: float = 0.12,
    ):
        self.near_face_threshold = float(
            near_face_threshold
        )

        self.driver_zone_horizontal_scale = float(
            driver_zone_horizontal_scale
        )

        self.driver_zone_upper_scale = float(
            driver_zone_upper_scale
        )

        self.driver_zone_lower_scale = float(
            driver_zone_lower_scale
        )

        self.looking_down_threshold = float(
            looking_down_threshold
        )

    def analyze(
        self,
        phone_boxes: Sequence,
        face_landmarks,
        frame_width: int,
        frame_height: int,
    ) -> dict:
        """
        Analyze phone-to-driver spatial relationships.

        The phone closest to the driver's face is selected as
        the primary candidate.

        Returns normalized spatial evidence.
        """

        default_result = self._default_result()

        if (
            not phone_boxes
            or face_landmarks is None
            or frame_width <= 0
            or frame_height <= 0
        ):
            return default_result

        face_geometry = self._get_face_geometry(
            face_landmarks,
            frame_width,
            frame_height,
        )

        if face_geometry is None:
            return default_result

        face_center = face_geometry["center"]
        face_width = face_geometry["width"]
        face_height = face_geometry["height"]

        phone_candidates = []

        for phone_box in phone_boxes:
            box = self._normalize_box(
                phone_box
            )

            if box is None:
                continue

            phone_center = self._box_center(
                box
            )

            pixel_distance = self._distance(
                face_center,
                phone_center,
            )

            face_scale = max(
                face_width,
                face_height,
                1.0,
            )

            normalized_distance = (
                pixel_distance / face_scale
            )

            horizontal_offset = (
                phone_center[0] - face_center[0]
            ) / max(
                face_width,
                1.0,
            )

            vertical_offset = (
                phone_center[1] - face_center[1]
            ) / max(
                face_height,
                1.0,
            )

            phone_candidates.append(
                {
                    "box": box,
                    "center": phone_center,
                    "pixel_distance": pixel_distance,
                    "normalized_distance": normalized_distance,
                    "horizontal_offset": horizontal_offset,
                    "vertical_offset": vertical_offset,
                }
            )

        if not phone_candidates:
            return default_result

        best_phone = min(
            phone_candidates,
            key=lambda candidate: (
                candidate["normalized_distance"]
            ),
        )

        phone_box = best_phone["box"]
        phone_center = best_phone["center"]

        normalized_distance = best_phone[
            "normalized_distance"
        ]

        horizontal_offset = best_phone[
            "horizontal_offset"
        ]

        vertical_offset = best_phone[
            "vertical_offset"
        ]

        horizontal_zone_match = (
            abs(horizontal_offset)
            <= self.driver_zone_horizontal_scale
        )

        vertical_zone_match = (
            vertical_offset
            >= -self.driver_zone_upper_scale
            and
            vertical_offset
            <= self.driver_zone_lower_scale
        )

        phone_in_driver_zone = (
            horizontal_zone_match
            and vertical_zone_match
        )

        phone_near_face = (
            normalized_distance
            <= self.near_face_threshold
        )

        phone_position = self._classify_position(
            horizontal_offset,
            vertical_offset,
        )

        looking_down = self._estimate_looking_down(
            face_landmarks
        )

        phone_below_face = (
            vertical_offset > 0.35
        )

        phone_attention_relevant = (
            phone_in_driver_zone
            and (
                phone_near_face
                or phone_below_face
            )
        )

        distracted = (
            looking_down
            and phone_attention_relevant
        )

        spatial_score = self._calculate_spatial_score(
            phone_in_driver_zone=phone_in_driver_zone,
            phone_near_face=phone_near_face,
            looking_down=looking_down,
            phone_below_face=phone_below_face,
            normalized_distance=normalized_distance,
        )

        return {
            "phone_in_driver_zone": bool(
                phone_in_driver_zone
            ),
            "phone_near_face": bool(
                phone_near_face
            ),
            "looking_down": bool(
                looking_down
            ),
            "distracted": bool(
                distracted
            ),
            "phone_below_face": bool(
                phone_below_face
            ),
            "phone_attention_relevant": bool(
                phone_attention_relevant
            ),
            "phone_face_distance": round(
                normalized_distance,
                3,
            ),
            "horizontal_offset": round(
                horizontal_offset,
                3,
            ),
            "vertical_offset": round(
                vertical_offset,
                3,
            ),
            "spatial_score": round(
                spatial_score,
                3,
            ),
            "phone_position": phone_position,
            "selected_phone_box": phone_box,
            "face_box": face_geometry["box"],
            "face_center": face_center,
            "phone_center": phone_center,
        }

    def _get_face_geometry(
        self,
        landmarks,
        frame_width: int,
        frame_height: int,
    ) -> Optional[dict]:
        """
        Calculate stable face geometry from MediaPipe
        Face Mesh landmarks.
        """

        try:
            left = self._landmark_point(
                landmarks,
                self.LEFT_FACE,
                frame_width,
                frame_height,
            )

            right = self._landmark_point(
                landmarks,
                self.RIGHT_FACE,
                frame_width,
                frame_height,
            )

            forehead = self._landmark_point(
                landmarks,
                self.FOREHEAD,
                frame_width,
                frame_height,
            )

            chin = self._landmark_point(
                landmarks,
                self.CHIN,
                frame_width,
                frame_height,
            )

        except (
            IndexError,
            TypeError,
            AttributeError,
        ):
            return None

        x1 = min(
            left[0],
            right[0],
        )

        x2 = max(
            left[0],
            right[0],
        )

        y1 = min(
            forehead[1],
            chin[1],
        )

        y2 = max(
            forehead[1],
            chin[1],
        )

        face_width = max(
            x2 - x1,
            1.0,
        )

        face_height = max(
            y2 - y1,
            1.0,
        )

        center = (
            (x1 + x2) / 2.0,
            (y1 + y2) / 2.0,
        )

        return {
            "box": (
                int(x1),
                int(y1),
                int(x2),
                int(y2),
            ),
            "center": center,
            "width": float(
                face_width
            ),
            "height": float(
                face_height
            ),
        }

    def _estimate_looking_down(
        self,
        landmarks,
    ) -> bool:
        """
        Estimate coarse downward-attention evidence.

        This is not treated as an exact gaze measurement.
        A dedicated head-pose engine should replace or
        supplement this evidence later.
        """

        try:
            nose = landmarks[
                self.NOSE_TIP
            ]

            forehead = landmarks[
                self.FOREHEAD
            ]

            chin = landmarks[
                self.CHIN
            ]

        except (
            IndexError,
            TypeError,
            AttributeError,
        ):
            return False

        face_height = abs(
            chin.y - forehead.y
        )

        if face_height <= 1e-6:
            return False

        nose_relative_position = (
            nose.y - forehead.y
        ) / face_height

        downward_boundary = (
            0.50
            + self.looking_down_threshold
        )

        return (
            nose_relative_position
            >= downward_boundary
        )

    def _calculate_spatial_score(
        self,
        phone_in_driver_zone: bool,
        phone_near_face: bool,
        looking_down: bool,
        phone_below_face: bool,
        normalized_distance: float,
    ) -> float:
        """
        Calculate normalized phone spatial relevance.

        This score measures whether the detected phone is
        spatially relevant to the driver.

        It does not independently prove phone usage.
        """

        score = 0.0

        if phone_in_driver_zone:
            score += 0.35

        if phone_near_face:
            score += 0.30

        if phone_below_face:
            score += 0.10

        if looking_down:
            score += 0.20

        if normalized_distance <= 0.75:
            score += 0.05

        return min(
            score,
            1.0,
        )

    def _classify_position(
        self,
        horizontal_offset: float,
        vertical_offset: float,
    ) -> str:
        """
        Classify phone position relative to the driver's face.
        """

        if horizontal_offset < -0.45:
            horizontal = "LEFT"

        elif horizontal_offset > 0.45:
            horizontal = "RIGHT"

        else:
            horizontal = "CENTER"

        if vertical_offset > 0.55:
            vertical = "LOWER"

        elif vertical_offset < -0.55:
            vertical = "UPPER"

        else:
            vertical = ""

        if vertical:
            return (
                f"{vertical}_{horizontal}"
            )

        return horizontal

    @staticmethod
    def _normalize_box(
        box,
    ) -> Optional[tuple]:
        """
        Convert supported bounding-box representations to:

            (x1, y1, x2, y2)
        """

        try:
            if isinstance(
                box,
                dict,
            ):
                if "bbox" in box:
                    box = box["bbox"]

                elif "box" in box:
                    box = box["box"]

                else:
                    box = (
                        box.get("x1"),
                        box.get("y1"),
                        box.get("x2"),
                        box.get("y2"),
                    )

            if len(box) < 4:
                return None

            x1 = float(
                box[0]
            )

            y1 = float(
                box[1]
            )

            x2 = float(
                box[2]
            )

            y2 = float(
                box[3]
            )

            if (
                x2 <= x1
                or y2 <= y1
            ):
                return None

            return (
                int(x1),
                int(y1),
                int(x2),
                int(y2),
            )

        except (
            TypeError,
            ValueError,
            IndexError,
        ):
            return None

    @staticmethod
    def _box_center(
        box,
    ) -> tuple:
        """
        Return bounding-box center.
        """

        x1, y1, x2, y2 = box

        return (
            (x1 + x2) / 2.0,
            (y1 + y2) / 2.0,
        )

    @staticmethod
    def _distance(
        point_a,
        point_b,
    ) -> float:
        """
        Euclidean pixel distance.
        """

        return math.hypot(
            point_a[0] - point_b[0],
            point_a[1] - point_b[1],
        )

    @staticmethod
    def _landmark_point(
        landmarks,
        index: int,
        frame_width: int,
        frame_height: int,
    ) -> tuple:
        """
        Convert normalized MediaPipe coordinates to
        frame pixel coordinates.
        """

        landmark = landmarks[index]

        return (
            landmark.x * frame_width,
            landmark.y * frame_height,
        )

    @staticmethod
    def _default_result() -> dict:
        """
        Return safe empty spatial evidence.
        """

        return {
            "phone_in_driver_zone": False,
            "phone_near_face": False,
            "looking_down": False,
            "distracted": False,
            "phone_below_face": False,
            "phone_attention_relevant": False,
            "phone_face_distance": None,
            "horizontal_offset": None,
            "vertical_offset": None,
            "spatial_score": 0.0,
            "phone_position": (
                PhoneSpatialAnalyzer.POSITION_UNKNOWN
            ),
            "selected_phone_box": None,
            "face_box": None,
            "face_center": None,
            "phone_center": None,
        }