import sys
import time
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

import cv2
import mediapipe as mp
import numpy as np

from modules.driver_state_engine import DriverStateEngine
from modules.alert_system import AlertSystem


CAMERA_INDEX = 0

LEFT_EYE = [362, 385, 387, 263, 373, 380]
RIGHT_EYE = [33, 160, 158, 133, 153, 144]
MOUTH = [78, 13, 308, 14]


def distance(point_a, point_b):
    return np.linalg.norm(
        np.array(point_a, dtype=np.float32)
        - np.array(point_b, dtype=np.float32)
    )


def get_point(landmarks, index, width, height):
    landmark = landmarks[index]

    return (
        int(landmark.x * width),
        int(landmark.y * height),
    )


def calculate_ear(eye_points):
    vertical_1 = distance(
        eye_points[1],
        eye_points[5],
    )

    vertical_2 = distance(
        eye_points[2],
        eye_points[4],
    )

    horizontal = distance(
        eye_points[0],
        eye_points[3],
    )

    if horizontal == 0:
        return 0.0

    return (
        vertical_1 + vertical_2
    ) / (2.0 * horizontal)


def calculate_mar(mouth_points):
    horizontal = distance(
        mouth_points[0],
        mouth_points[2],
    )

    vertical = distance(
        mouth_points[1],
        mouth_points[3],
    )

    if horizontal == 0:
        return 0.0

    return vertical / horizontal


def draw_points(frame, points):
    for point in points:
        cv2.circle(
            frame,
            point,
            3,
            (0, 255, 255),
            -1,
        )


def get_state_color(risk_level):
    if risk_level == "CRITICAL":
        return (0, 0, 255)

    if risk_level == "HIGH":
        return (0, 0, 255)

    if risk_level == "MEDIUM":
        return (0, 165, 255)

    return (0, 255, 0)


def get_alert_color(severity):
    if severity == "CRITICAL":
        return (0, 0, 255)

    if severity == "HIGH":
        return (0, 100, 255)

    if severity == "MEDIUM":
        return (0, 255, 255)

    return (0, 255, 0)


def main():
    print("Starting live driver state + alert system test...")

    engine = DriverStateEngine(
        ear_threshold=0.24,
        mar_threshold=0.50,
    )

    alert_system = AlertSystem()

    latest_alert = None
    latest_alert_time = 0.0

    camera = cv2.VideoCapture(
        CAMERA_INDEX,
        cv2.CAP_DSHOW,
    )

    if not camera.isOpened():
        print(
            f"ERROR: Camera {CAMERA_INDEX} could not be opened."
        )
        return

    camera.set(
        cv2.CAP_PROP_FRAME_WIDTH,
        640,
    )

    camera.set(
        cv2.CAP_PROP_FRAME_HEIGHT,
        480,
    )

    face_mesh_module = mp.solutions.face_mesh

    with face_mesh_module.FaceMesh(
        static_image_mode=False,
        max_num_faces=1,
        refine_landmarks=True,
        min_detection_confidence=0.5,
        min_tracking_confidence=0.5,
    ) as face_mesh:

        print("Live driver state + alert test running.")
        print("Press Q to exit.")

        while True:
            success, frame = camera.read()

            if not success:
                print("ERROR: Camera frame read failed.")
                break

            frame = cv2.flip(frame, 1)

            height, width = frame.shape[:2]

            rgb_frame = cv2.cvtColor(
                frame,
                cv2.COLOR_BGR2RGB,
            )

            rgb_frame.flags.writeable = False

            results = face_mesh.process(
                rgb_frame
            )

            rgb_frame.flags.writeable = True

            if results.multi_face_landmarks:
                landmarks = (
                    results
                    .multi_face_landmarks[0]
                    .landmark
                )

                left_eye_points = [
                    get_point(
                        landmarks,
                        index,
                        width,
                        height,
                    )
                    for index in LEFT_EYE
                ]

                right_eye_points = [
                    get_point(
                        landmarks,
                        index,
                        width,
                        height,
                    )
                    for index in RIGHT_EYE
                ]

                mouth_points = [
                    get_point(
                        landmarks,
                        index,
                        width,
                        height,
                    )
                    for index in MOUTH
                ]

                left_ear = calculate_ear(
                    left_eye_points
                )

                right_ear = calculate_ear(
                    right_eye_points
                )

                average_ear = (
                    left_ear + right_ear
                ) / 2.0

                mar = calculate_mar(
                    mouth_points
                )

                # ─────────────────────────────────
                # Driver state engine
                # ─────────────────────────────────

                driver = engine.update(
                    average_ear,
                    mar,
                )

                # ─────────────────────────────────
                # Alert system integration
                # ─────────────────────────────────

                alerts = alert_system.evaluate(
                    driver,
                    {},
                )

                for alert in alerts:
                    latest_alert = alert
                    latest_alert_time = time.time()

                    print(
                        f"[LIVE ALERT] "
                        f"{alert['severity']} | "
                        f"{alert['type']} | "
                        f"{alert['message']}"
                    )

                # ─────────────────────────────────
                # Draw facial metric points
                # ─────────────────────────────────

                draw_points(
                    frame,
                    left_eye_points,
                )

                draw_points(
                    frame,
                    right_eye_points,
                )

                draw_points(
                    frame,
                    mouth_points,
                )

                state_color = get_state_color(
                    driver["risk_level"]
                )

                # ─────────────────────────────────
                # Driver state display
                # ─────────────────────────────────

                cv2.putText(
                    frame,
                    f"STATE: {driver['state']}",
                    (20, 40),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.8,
                    state_color,
                    2,
                )

                cv2.putText(
                    frame,
                    f"RISK: {driver['risk_level']}",
                    (20, 75),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.7,
                    state_color,
                    2,
                )

                cv2.putText(
                    frame,
                    (
                        f"EAR: {driver['ear']:.3f} "
                        f"| SMOOTH: "
                        f"{driver['smooth_ear']:.3f}"
                    ),
                    (20, 110),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.6,
                    (255, 255, 0),
                    2,
                )

                cv2.putText(
                    frame,
                    (
                        f"EYE CLOSED: "
                        f"{driver['eye_closed_duration']:.2f}s"
                    ),
                    (20, 140),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.6,
                    (255, 255, 255),
                    2,
                )

                cv2.putText(
                    frame,
                    (
                        f"MAR: {driver['mar']:.3f} "
                        f"| SMOOTH: "
                        f"{driver['smooth_mar']:.3f}"
                    ),
                    (20, 170),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.6,
                    (255, 255, 0),
                    2,
                )

                cv2.putText(
                    frame,
                    (
                        f"MOUTH OPEN: "
                        f"{driver['mouth_open_duration']:.2f}s"
                    ),
                    (20, 200),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.6,
                    (255, 255, 255),
                    2,
                )

                cv2.putText(
                    frame,
                    f"BLINKS: {driver['blink_count']}",
                    (20, 230),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.6,
                    (255, 255, 255),
                    2,
                )

                cv2.putText(
                    frame,
                    f"YAWNS: {driver['yawn_count']}",
                    (20, 260),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.6,
                    (255, 255, 255),
                    2,
                )

            else:
                cv2.putText(
                    frame,
                    "NO FACE DETECTED",
                    (20, 40),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.8,
                    (0, 0, 255),
                    2,
                )

            # ─────────────────────────────────────
            # Live alert banner
            # ─────────────────────────────────────

            if (
                latest_alert is not None
                and time.time() - latest_alert_time < 3.0
            ):
                severity = latest_alert["severity"]

                alert_color = get_alert_color(
                    severity
                )

                frame_height, frame_width = (
                    frame.shape[:2]
                )

                box_top = frame_height - 70
                box_bottom = frame_height - 10

                alert_text = (
                    f"ALERT: "
                    f"{latest_alert['type']} "
                    f"[{severity}]"
                )

                cv2.rectangle(
                    frame,
                    (10, box_top),
                    (
                        frame_width - 10,
                        box_bottom,
                    ),
                    alert_color,
                    -1,
                )

                cv2.putText(
                    frame,
                    alert_text,
                    (
                        20,
                        box_top + 38,
                    ),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.7,
                    (0, 0, 0),
                    2,
                )

            cv2.putText(
                frame,
                "Live Driver State Test | Q = Exit",
                (20, 390),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.55,
                (255, 255, 255),
                1,
            )

            cv2.imshow(
                "Live Driver State + Alert Test",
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
        "Live driver state + alert test stopped."
    )


if __name__ == "__main__":
    main()