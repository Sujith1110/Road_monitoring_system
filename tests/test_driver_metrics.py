import cv2
import mediapipe as mp
import numpy as np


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


def main():
    print("Starting driver metrics diagnostic...")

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

        print("Driver metrics test running.")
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
                face = (
                    results
                    .multi_face_landmarks[0]
                    .landmark
                )

                left_eye_points = [
                    get_point(
                        face,
                        index,
                        width,
                        height,
                    )
                    for index in LEFT_EYE
                ]

                right_eye_points = [
                    get_point(
                        face,
                        index,
                        width,
                        height,
                    )
                    for index in RIGHT_EYE
                ]

                mouth_points = [
                    get_point(
                        face,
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

                cv2.putText(
                    frame,
                    f"LEFT EAR: {left_ear:.3f}",
                    (20, 40),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.7,
                    (0, 255, 0),
                    2,
                )

                cv2.putText(
                    frame,
                    f"RIGHT EAR: {right_ear:.3f}",
                    (20, 70),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.7,
                    (0, 255, 0),
                    2,
                )

                cv2.putText(
                    frame,
                    f"AVG EAR: {average_ear:.3f}",
                    (20, 100),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.7,
                    (0, 255, 255),
                    2,
                )

                cv2.putText(
                    frame,
                    f"MAR: {mar:.3f}",
                    (20, 130),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.7,
                    (255, 255, 0),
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

            cv2.putText(
                frame,
                "Driver Metrics Diagnostic | Q = Exit",
                (20, 460),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.55,
                (255, 255, 255),
                1,
            )

            cv2.imshow(
                "Driver Metrics Diagnostic",
                frame,
            )

            if (
                cv2.waitKey(1) & 0xFF
                == ord("q")
            ):
                break

    camera.release()
    cv2.destroyAllWindows()

    print("Driver metrics diagnostic stopped.")


if __name__ == "__main__":
    main()