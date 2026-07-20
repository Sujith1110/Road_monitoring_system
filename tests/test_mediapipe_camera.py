import cv2
import mediapipe as mp


CAMERA_INDEX = 0


def main():
    print("Starting MediaPipe camera test...")

    face_mesh_module = mp.solutions.face_mesh
    drawing_utils = mp.solutions.drawing_utils
    drawing_styles = mp.solutions.drawing_styles

    camera = cv2.VideoCapture(CAMERA_INDEX, cv2.CAP_DSHOW)

    if not camera.isOpened():
        print(f"ERROR: Camera {CAMERA_INDEX} could not be opened.")
        return

    camera.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    camera.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

    print(f"Camera {CAMERA_INDEX} opened successfully.")
    print("Look directly at the camera.")
    print("Press Q to close the test.")

    with face_mesh_module.FaceMesh(
        static_image_mode=False,
        max_num_faces=1,
        refine_landmarks=True,
        min_detection_confidence=0.5,
        min_tracking_confidence=0.5,
    ) as face_mesh:

        while True:
            success, frame = camera.read()

            if not success:
                print("ERROR: Failed to read camera frame.")
                break

            frame = cv2.flip(frame, 1)

            rgb_frame = cv2.cvtColor(
                frame,
                cv2.COLOR_BGR2RGB,
            )

            rgb_frame.flags.writeable = False
            results = face_mesh.process(rgb_frame)
            rgb_frame.flags.writeable = True

            face_detected = False

            if results.multi_face_landmarks:
                face_detected = True

                for face_landmarks in results.multi_face_landmarks:
                    drawing_utils.draw_landmarks(
                        image=frame,
                        landmark_list=face_landmarks,
                        connections=face_mesh_module.FACEMESH_TESSELATION,
                        landmark_drawing_spec=None,
                        connection_drawing_spec=(
                            drawing_styles
                            .get_default_face_mesh_tesselation_style()
                        ),
                    )

                    drawing_utils.draw_landmarks(
                        image=frame,
                        landmark_list=face_landmarks,
                        connections=face_mesh_module.FACEMESH_CONTOURS,
                        landmark_drawing_spec=None,
                        connection_drawing_spec=(
                            drawing_styles
                            .get_default_face_mesh_contours_style()
                        ),
                    )

                    drawing_utils.draw_landmarks(
                        image=frame,
                        landmark_list=face_landmarks,
                        connections=face_mesh_module.FACEMESH_IRISES,
                        landmark_drawing_spec=None,
                        connection_drawing_spec=(
                            drawing_styles
                            .get_default_face_mesh_iris_connections_style()
                        ),
                    )

            status = (
                "FACE DETECTED"
                if face_detected
                else "NO FACE DETECTED"
            )

            cv2.putText(
                frame,
                status,
                (20, 40),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.8,
                (0, 255, 0) if face_detected else (0, 0, 255),
                2,
            )

            cv2.putText(
                frame,
                "MediaPipe Face Mesh Test | Press Q to exit",
                (20, 460),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.55,
                (255, 255, 255),
                1,
            )

            cv2.imshow(
                "Driver Camera - MediaPipe Test",
                frame,
            )

            if cv2.waitKey(1) & 0xFF == ord("q"):
                break

    camera.release()
    cv2.destroyAllWindows()

    print("MediaPipe camera test stopped.")


if __name__ == "__main__":
    main()