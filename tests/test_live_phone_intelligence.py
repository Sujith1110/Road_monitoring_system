"""
Live Phone Intelligence Fusion Diagnostic
────────────────────────────────────────────────────────────────────
Pipeline:

    Camera
        ↓
    YOLO Phone Perception
        ↓
    MediaPipe Face Mesh
        ↓
    Phone Spatial Analyzer
        ↓
    Phone Usage Engine
        ↓
    Behaviour State Decision

Purpose:
    Validate the complete live phone intelligence pipeline before
    integration into DriverMonitor and AlertSystem.

Important:
    Phone detection alone does NOT mean phone usage.
"""

import sys
import time
from pathlib import Path


# ─────────────────────────────────────────────
# Project path
# ─────────────────────────────────────────────

PROJECT_ROOT = Path(__file__).resolve().parent.parent

sys.path.insert(
    0,
    str(PROJECT_ROOT),
)


# ─────────────────────────────────────────────
# Imports
# ─────────────────────────────────────────────

import cv2
import mediapipe as mp

from modules.phone_usage_detector import PhoneUsageDetector
from modules.phone_spatial_analyzer import PhoneSpatialAnalyzer
from modules.phone_usage_engine import PhoneUsageEngine


# ─────────────────────────────────────────────
# Configuration
# ─────────────────────────────────────────────

CAMERA_INDEX = 0

FRAME_WIDTH = 640
FRAME_HEIGHT = 480

MODEL_PATH = PROJECT_ROOT / "yolo11n.pt"


# ─────────────────────────────────────────────
# UI helpers
# ─────────────────────────────────────────────

def get_state_color(state):
    if state == "PHONE_USAGE":
        return (0, 0, 255)

    if state == "POSSIBLE_PHONE_USAGE":
        return (0, 165, 255)

    if state == "PHONE_VISIBLE":
        return (0, 255, 255)

    return (0, 255, 0)


def draw_box(
    frame,
    box,
    color,
    label,
):
    if box is None:
        return

    try:
        x1, y1, x2, y2 = [
            int(value)
            for value in box
        ]

    except (
        TypeError,
        ValueError,
    ):
        return

    cv2.rectangle(
        frame,
        (x1, y1),
        (x2, y2),
        color,
        2,
    )

    cv2.putText(
        frame,
        label,
        (
            x1,
            max(
                25,
                y1 - 10,
            ),
        ),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.55,
        color,
        2,
    )


def draw_text(
    frame,
    text,
    y,
    color=(255, 255, 255),
    scale=0.55,
):
    cv2.putText(
        frame,
        text,
        (20, y),
        cv2.FONT_HERSHEY_SIMPLEX,
        scale,
        color,
        2,
    )


# ─────────────────────────────────────────────
# Detector contract adapter
# ─────────────────────────────────────────────

def get_phone_detected(phone_result):
    return bool(
        phone_result.get(
            "phone_detected",
            False,
        )
    )


def get_phone_confidence(phone_result):
    try:
        return float(
            phone_result.get(
                "phone_confidence",
                0.0,
            )
        )

    except (
        TypeError,
        ValueError,
    ):
        return 0.0


def get_phone_persistent(phone_result):
    return bool(
        phone_result.get(
            "phone_persistent",
            False,
        )
    )


def get_phone_duration(phone_result):
    try:
        return float(
            phone_result.get(
                "phone_duration",
                0.0,
            )
        )

    except (
        TypeError,
        ValueError,
    ):
        return 0.0


def get_phone_count(phone_result):
    try:
        return int(
            phone_result.get(
                "phone_count",
                0,
            )
        )

    except (
        TypeError,
        ValueError,
    ):
        return 0


def get_yolo_latency(phone_result):
    possible_keys = (
        "yolo_latency_ms",
        "latency_ms",
        "inference_ms",
        "inference_time_ms",
    )

    for key in possible_keys:
        if key not in phone_result:
            continue

        try:
            return float(
                phone_result[key]
            )

        except (
            TypeError,
            ValueError,
        ):
            continue

    return 0.0


def normalize_detection_box(detection):
    if detection is None:
        return None

    try:
        if isinstance(
            detection,
            dict,
        ):
            if "bbox" in detection:
                detection = detection[
                    "bbox"
                ]

            elif "box" in detection:
                detection = detection[
                    "box"
                ]

            elif "xyxy" in detection:
                detection = detection[
                    "xyxy"
                ]

            elif all(
                key in detection
                for key in (
                    "x1",
                    "y1",
                    "x2",
                    "y2",
                )
            ):
                detection = (
                    detection["x1"],
                    detection["y1"],
                    detection["x2"],
                    detection["y2"],
                )

            else:
                return None

        if len(detection) < 4:
            return None

        x1 = float(
            detection[0]
        )

        y1 = float(
            detection[1]
        )

        x2 = float(
            detection[2]
        )

        y2 = float(
            detection[3]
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


def get_phone_boxes(phone_result):
    raw_detections = phone_result.get(
        "detections",
        [],
    )

    if not raw_detections:
        return []

    phone_boxes = []

    for detection in raw_detections:
        box = normalize_detection_box(
            detection
        )

        if box is not None:
            phone_boxes.append(
                box
            )

    return phone_boxes


# ─────────────────────────────────────────────
# Main diagnostic
# ─────────────────────────────────────────────

def main():
    print()
    print(
        "=" * 68
    )
    print(
        "LIVE PHONE INTELLIGENCE DIAGNOSTIC STARTED"
    )
    print(
        "=" * 68
    )

    # ─────────────────────────────────────────
    # Validate model
    # ─────────────────────────────────────────

    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            f"YOLO model not found: {MODEL_PATH}"
        )

    print(
        f"YOLO MODEL: {MODEL_PATH}"
    )

    # ─────────────────────────────────────────
    # Initialize modules
    # ─────────────────────────────────────────

    detector = PhoneUsageDetector(
        model_path=str(
            MODEL_PATH
        )
    )

    spatial_analyzer = PhoneSpatialAnalyzer()

    usage_engine = PhoneUsageEngine()

    # ─────────────────────────────────────────
    # Camera
    # ─────────────────────────────────────────

    camera = cv2.VideoCapture(
        CAMERA_INDEX,
        cv2.CAP_DSHOW,
    )

    if not camera.isOpened():
        print(
            f"ERROR: Camera {CAMERA_INDEX} "
            "could not be opened."
        )

        return

    camera.set(
        cv2.CAP_PROP_FRAME_WIDTH,
        FRAME_WIDTH,
    )

    camera.set(
        cv2.CAP_PROP_FRAME_HEIGHT,
        FRAME_HEIGHT,
    )

    # ─────────────────────────────────────────
    # MediaPipe
    # ─────────────────────────────────────────

    face_mesh_module = (
        mp.solutions.face_mesh
    )

    previous_time = time.perf_counter()

    printed_detector_contract = False

    previous_usage_state = None

    with face_mesh_module.FaceMesh(
        static_image_mode=False,
        max_num_faces=1,
        refine_landmarks=True,
        min_detection_confidence=0.5,
        min_tracking_confidence=0.5,
    ) as face_mesh:

        print()
        print(
            "Live phone intelligence pipeline running."
        )

        print()
        print(
            "TEST PROCEDURE:"
        )

        print(
            "  1. No phone."
        )

        print(
            "  2. Show phone away from face."
        )

        print(
            "  3. Hold phone near face."
        )

        print(
            "  4. Hold phone below face and look down."
        )

        print()
        print(
            "Press Q to exit."
        )
        print()

        while True:
            success, frame = camera.read()

            if not success:
                print(
                    "ERROR: Camera frame read failed."
                )

                break

            frame = cv2.flip(
                frame,
                1,
            )

            frame_height, frame_width = (
                frame.shape[:2]
            )

            # ─────────────────────────────────
            # Face perception
            # ─────────────────────────────────

            rgb_frame = cv2.cvtColor(
                frame,
                cv2.COLOR_BGR2RGB,
            )

            rgb_frame.flags.writeable = False

            face_results = face_mesh.process(
                rgb_frame
            )

            rgb_frame.flags.writeable = True

            face_landmarks = None

            if face_results.multi_face_landmarks:
                face_landmarks = (
                    face_results
                    .multi_face_landmarks[0]
                    .landmark
                )

            # ─────────────────────────────────
            # Phone perception
            # ─────────────────────────────────

            detector_start = time.perf_counter()

            phone_result = detector.process(
                frame
            )

            detector_end = time.perf_counter()

            measured_yolo_latency = (
                detector_end - detector_start
            ) * 1000.0

            if not isinstance(
                phone_result,
                dict,
            ):
                raise TypeError(
                    "PhoneUsageDetector.process() "
                    "must return a dictionary."
                )

            if not printed_detector_contract:
                print(
                    "[LIVE FUSION] "
                    "PhoneUsageDetector result keys:"
                )

                print(
                    sorted(
                        phone_result.keys()
                    )
                )

                printed_detector_contract = True

            # ─────────────────────────────────
            # Exact detector contract
            # ─────────────────────────────────

            phone_detected = get_phone_detected(
                phone_result
            )

            phone_confidence = (
                get_phone_confidence(
                    phone_result
                )
            )

            phone_persistent = (
                get_phone_persistent(
                    phone_result
                )
            )

            phone_duration = get_phone_duration(
                phone_result
            )

            phone_count = get_phone_count(
                phone_result
            )

            phone_boxes = get_phone_boxes(
                phone_result
            )

            detector_latency = get_yolo_latency(
                phone_result
            )

            if detector_latency <= 0.0:
                detector_latency = (
                    measured_yolo_latency
                )

            # ─────────────────────────────────
            # Spatial intelligence
            # ─────────────────────────────────

            spatial_result = (
                spatial_analyzer.analyze(
                    phone_boxes=phone_boxes,
                    face_landmarks=face_landmarks,
                    frame_width=frame_width,
                    frame_height=frame_height,
                )
            )

            # ─────────────────────────────────
            # Usage engine input contract
            # ─────────────────────────────────

            normalized_phone_result = {
                "phone_detected": phone_detected,
                "raw_detected": phone_detected,
                "phone_persistent": phone_persistent,
                "persistent": phone_persistent,
                "phone_confidence": phone_confidence,
                "confidence": phone_confidence,
                "phone_duration": phone_duration,
                "duration": phone_duration,
                "phone_count": phone_count,
            }

            # ─────────────────────────────────
            # Phone behaviour intelligence
            # ─────────────────────────────────

            usage_result = usage_engine.update(
                normalized_phone_result,
                phone_in_driver_zone=(
                    spatial_result.get(
                        "phone_in_driver_zone",
                        False,
                    )
                ),
                phone_near_face=(
                    spatial_result.get(
                        "phone_near_face",
                        False,
                    )
                ),
                looking_down=(
                    spatial_result.get(
                        "looking_down",
                        False,
                    )
                ),
                distracted=(
                    spatial_result.get(
                        "distracted",
                        False,
                    )
                ),
            )

            # ─────────────────────────────────
            # State transition logging
            # ─────────────────────────────────

            state = usage_result.get(
                "state",
                "NO_PHONE",
            )

            if state != previous_usage_state:
                print(
                    "[LIVE PHONE INTELLIGENCE] "
                    f"{previous_usage_state} -> {state}"
                )

                print(
                    "  phone_detected    : "
                    f"{phone_detected}"
                )

                print(
                    "  confidence        : "
                    f"{phone_confidence:.3f}"
                )

                print(
                    "  persistent        : "
                    f"{phone_persistent}"
                )

                print(
                    "  driver_zone       : "
                    f"{spatial_result.get('phone_in_driver_zone', False)}"
                )

                print(
                    "  near_face         : "
                    f"{spatial_result.get('phone_near_face', False)}"
                )

                print(
                    "  looking_down      : "
                    f"{spatial_result.get('looking_down', False)}"
                )

                print(
                    "  distracted        : "
                    f"{spatial_result.get('distracted', False)}"
                )

                print(
                    "  usage_score       : "
                    f"{usage_result.get('usage_score', 0.0):.3f}"
                )

                previous_usage_state = state

            # ─────────────────────────────────
            # FPS
            # ─────────────────────────────────

            current_time = time.perf_counter()

            delta = (
                current_time - previous_time
            )

            previous_time = current_time

            fps = (
                1.0 / delta
                if delta > 0.0
                else 0.0
            )

            # ─────────────────────────────────
            # UI state
            # ─────────────────────────────────

            state_color = get_state_color(
                state
            )

            selected_phone_box = (
                spatial_result.get(
                    "selected_phone_box"
                )
            )

            face_box = spatial_result.get(
                "face_box"
            )

            # ─────────────────────────────────
            # Boxes
            # ─────────────────────────────────

            draw_box(
                frame,
                selected_phone_box,
                (0, 0, 255),
                "PHONE",
            )

            draw_box(
                frame,
                face_box,
                (255, 255, 0),
                "DRIVER FACE",
            )

            # ─────────────────────────────────
            # Diagnostic overlay
            # ─────────────────────────────────

            draw_text(
                frame,
                f"STATE: {state}",
                30,
                state_color,
                0.70,
            )

            draw_text(
                frame,
                (
                    "PHONE USAGE: "
                    f"{usage_result.get('phone_usage', False)}"
                ),
                58,
                state_color,
            )

            draw_text(
                frame,
                (
                    "DETECTED: "
                    f"{phone_detected}"
                ),
                86,
            )

            draw_text(
                frame,
                (
                    "PHONE BOXES: "
                    f"{len(phone_boxes)}"
                ),
                114,
            )

            draw_text(
                frame,
                (
                    "PERSISTENT: "
                    f"{phone_persistent}"
                ),
                142,
            )

            draw_text(
                frame,
                (
                    "CONFIDENCE: "
                    f"{phone_confidence:.3f}"
                ),
                170,
            )

            draw_text(
                frame,
                (
                    "DRIVER ZONE: "
                    f"{spatial_result.get('phone_in_driver_zone', False)}"
                ),
                198,
            )

            draw_text(
                frame,
                (
                    "NEAR FACE: "
                    f"{spatial_result.get('phone_near_face', False)}"
                ),
                226,
            )

            draw_text(
                frame,
                (
                    "LOOKING DOWN: "
                    f"{spatial_result.get('looking_down', False)}"
                ),
                254,
            )

            draw_text(
                frame,
                (
                    "DISTRACTED: "
                    f"{spatial_result.get('distracted', False)}"
                ),
                282,
            )

            draw_text(
                frame,
                (
                    "SPATIAL SCORE: "
                    f"{spatial_result.get('spatial_score', 0.0):.3f}"
                ),
                310,
            )

            draw_text(
                frame,
                (
                    "USAGE SCORE: "
                    f"{usage_result.get('usage_score', 0.0):.3f}"
                ),
                338,
            )

            draw_text(
                frame,
                (
                    "USAGE TIME: "
                    f"{usage_result.get('usage_duration', 0.0):.2f}s"
                ),
                366,
            )

            draw_text(
                frame,
                (
                    "POSITION: "
                    f"{spatial_result.get('phone_position', 'UNKNOWN')}"
                ),
                394,
            )

            draw_text(
                frame,
                (
                    "YOLO LATENCY: "
                    f"{detector_latency:.1f} ms"
                ),
                422,
                (255, 255, 0),
            )

            draw_text(
                frame,
                (
                    "PIPELINE FPS: "
                    f"{fps:.1f}"
                ),
                450,
                (255, 255, 0),
            )

            cv2.putText(
                frame,
                "Q = Exit",
                (
                    frame_width - 90,
                    frame_height - 12,
                ),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                (255, 255, 255),
                1,
            )

            # ─────────────────────────────────
            # Display
            # ─────────────────────────────────

            cv2.imshow(
                "Live Phone Intelligence",
                frame,
            )

            if (
                cv2.waitKey(1) & 0xFF
                == ord("q")
            ):
                break

    # ─────────────────────────────────────────
    # Cleanup
    # ─────────────────────────────────────────

    camera.release()

    cv2.destroyAllWindows()

    print()
    print(
        "Live phone intelligence diagnostic stopped."
    )

    print(
        "=" * 68
    )


if __name__ == "__main__":
    main()