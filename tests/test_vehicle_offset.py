import cv2
import numpy as np

from modules.perspective_transform import PerspectiveTransform
from modules.lane_tracker import LaneTracker
from modules.lane_curvature import LaneCurvature
from modules.vehicle_offset import VehicleOffset


camera = cv2.VideoCapture(0)

perspective = PerspectiveTransform()
tracker = LaneTracker()
curvature = LaneCurvature()
offset = VehicleOffset()

while True:

    ret, frame = camera.read()

    if not ret:
        break

    bird = perspective.warp(frame)["warped"]

    lane = tracker.track(bird)

    curve = curvature.calculate(
        lane["left_fit"],
        lane["right_fit"],
        lane["ploty"]
    )

    vehicle = offset.calculate(
        lane["left_fitx"],
        lane["right_fitx"],
        bird.shape[1]
    )

    display = lane["out_img"].copy()

    # -----------------------------
    # Road Direction
    # -----------------------------
    cv2.putText(
        display,
        f"Road : {curve['road_direction']}",
        (20, 40),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.8,
        (0, 255, 0),
        2
    )

    # -----------------------------
    # Vehicle Offset
    # -----------------------------
    if vehicle["offset_meters"] is None:
        offset_text = "Offset : N/A"
    else:
        offset_text = f"Offset : {vehicle['offset_meters']:.2f} m"

    cv2.putText(
        display,
        offset_text,
        (20, 80),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.8,
        (255, 255, 0),
        2
    )

    # -----------------------------
    # Direction
    # -----------------------------
    cv2.putText(
        display,
        f"Direction : {vehicle['direction']}",
        (20, 120),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.8,
        (0, 0, 255),
        2
    )

    cv2.imshow("Vehicle Offset", display)

    # -----------------------------
    # Histogram
    # -----------------------------
    hist = lane["histogram"].copy().astype(np.float32)

    hist = cv2.normalize(
        hist,
        None,
        0,
        300,
        cv2.NORM_MINMAX
    )

    hist_img = np.zeros((300, len(hist), 3), dtype=np.uint8)

    for x, y in enumerate(hist.astype(int)):
        cv2.line(
            hist_img,
            (x, 299),
            (x, 299 - y),
            (0, 255, 0),
            1
        )

    cv2.imshow("Histogram", hist_img)

    key = cv2.waitKey(1) & 0xFF

    if key == ord("q"):
        break

camera.release()
cv2.destroyAllWindows()