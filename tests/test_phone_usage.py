import sys
import time
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

import cv2

from modules.phone_usage_detector import PhoneUsageDetector


CAMERA_INDEX = 0

MODEL_PATH = PROJECT_ROOT / "yolo11n.pt"

CAMERA_WIDTH = 640
CAMERA_HEIGHT = 480


def get_state_color(phone_state):
    if phone_state == "PHONE_PRESENT":
        return (0, 0, 255)

    if phone_state == "PHONE_DETECTED":
        return (0, 255, 255)

    return (0, 255, 0)


def draw_phone_detections(frame, detections):
    for detection in detections:
        x1, y1, x2, y2 = detection["bbox"]

        confidence = detection["confidence"]

        cv2.rectangle(
            frame,
            (x1, y1),
            (x2, y2),
            (0, 0, 255),
            3,
        )

        label = (
            f"PHONE "
            f"{confidence:.2f}"
        )

        cv2.putText(
            frame,
            label,
            (
                x1,
                max(y1 - 10, 25),
            ),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (0, 0, 255),
            2,
        )


def main():
    print(
        "Starting live phone perception test..."
    )

    detector = PhoneUsageDetector(
        model_path=MODEL_PATH,
        confidence_threshold=0.45,
        persistence_seconds=1.0,
        history_size=30,
        device=0,
    )

    camera = cv2.VideoCapture(
        CAMERA_INDEX,
        cv2.CAP_DSHOW,
    )

    if not camera.isOpened():
        print(
            f"ERROR: Camera {CAMERA_INDEX} "
            f"could not be opened."
        )
        return

    camera.set(
        cv2.CAP_PROP_FRAME_WIDTH,
        CAMERA_WIDTH,
    )

    camera.set(
        cv2.CAP_PROP_FRAME_HEIGHT,
        CAMERA_HEIGHT,
    )

    print(
        "Live phone perception test running."
    )

    print(
        "Press Q to exit."
    )

    previous_state = None

    frame_count = 0

    start_time = time.monotonic()

    display_fps = 0.0

    while True:
        success, frame = camera.read()

        if not success:
            print(
                "ERROR: Camera frame read failed."
            )
            break

        frame_count += 1

        frame = cv2.flip(
            frame,
            1,
        )

        inference_start = time.perf_counter()

        phone = detector.process(
            frame
        )

        inference_latency_ms = (
            time.perf_counter()
            - inference_start
        ) * 1000.0

        elapsed = (
            time.monotonic()
            - start_time
        )

        if elapsed >= 1.0:
            display_fps = (
                frame_count / elapsed
            )

            frame_count = 0

            start_time = time.monotonic()

        phone_state = phone[
            "phone_state"
        ]

        if phone_state != previous_state:
            print(
                "[PHONE STATE] "
                f"{previous_state} "
                f"-> {phone_state}"
            )

            previous_state = phone_state

        draw_phone_detections(
            frame,
            phone["detections"],
        )

        state_color = get_state_color(
            phone_state
        )

        cv2.putText(
            frame,
            f"STATE: {phone_state}",
            (20, 40),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.75,
            state_color,
            2,
        )

        cv2.putText(
            frame,
            (
                f"DETECTED: "
                f"{phone['phone_detected']}"
            ),
            (20, 75),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.65,
            (255, 255, 255),
            2,
        )

        cv2.putText(
            frame,
            (
                f"PERSISTENT: "
                f"{phone['phone_persistent']}"
            ),
            (20, 105),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.65,
            (255, 255, 255),
            2,
        )

        cv2.putText(
            frame,
            (
                f"DURATION: "
                f"{phone['phone_duration']:.2f}s"
            ),
            (20, 135),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.65,
            (255, 255, 255),
            2,
        )

        cv2.putText(
            frame,
            (
                f"CONFIDENCE: "
                f"{phone['phone_confidence']:.2f}"
            ),
            (20, 165),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.65,
            (255, 255, 255),
            2,
        )

        cv2.putText(
            frame,
            (
                f"PHONE COUNT: "
                f"{phone['phone_count']}"
            ),
            (20, 195),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.65,
            (255, 255, 255),
            2,
        )

        cv2.putText(
            frame,
            (
                f"YOLO LATENCY: "
                f"{inference_latency_ms:.1f} ms"
            ),
            (20, 225),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.60,
            (255, 255, 0),
            2,
        )

        cv2.putText(
            frame,
            (
                f"PROCESSING FPS: "
                f"{display_fps:.1f}"
            ),
            (20, 255),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.60,
            (255, 255, 0),
            2,
        )

        cv2.putText(
            frame,
            "RAW PHONE PERCEPTION TEST",
            (20, 420),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.65,
            (255, 255, 255),
            2,
        )

        cv2.putText(
            frame,
            "Detection does NOT equal phone usage",
            (20, 450),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            (255, 255, 255),
            1,
        )

        cv2.imshow(
            "Phone Perception Test",
            frame,
        )

        if (
            cv2.waitKey(1) & 0xFF
            == ord("q")
        ):
            break

    camera.release()

    cv2.destroyAllWindows()

    print(
        "Live phone perception test stopped."
    )


if __name__ == "__main__":
    main()