import cv2
import numpy as np

from modules.perspective_transform import PerspectiveTransform
from modules.lane_tracker import LaneTracker
from modules.lane_curvature import LaneCurvature
from modules.vehicle_offset import VehicleOffset
from modules.lane_departure_engine import LaneDepartureEngine

camera = cv2.VideoCapture(0)

perspective = PerspectiveTransform()
tracker = LaneTracker()
curvature = LaneCurvature()
offset = VehicleOffset()
departure = LaneDepartureEngine()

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

    result = departure.evaluate(vehicle, curve)

    display = lane["out_img"].copy()

    # Road
    cv2.putText(
        display,
        f"Road : {curve['road_direction']}",
        (20,40),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.8,
        (0,255,0),
        2
    )

    # Offset
    if vehicle["offset_meters"] is None:
        text = "Offset : N/A"
    else:
        text = f"Offset : {vehicle['offset_meters']:.2f} m"

    cv2.putText(
        display,
        text,
        (20,80),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.8,
        (255,255,0),
        2
    )

    # Lane Status
    color = (0,255,0)

    if result["state"] == "WARNING":
        color = (0,255,255)

    elif result["state"] == "DEPARTURE":
        color = (0,0,255)

    cv2.putText(
        display,
        result["state"],
        (20,120),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.9,
        color,
        2
    )

    cv2.putText(
        display,
        result["message"],
        (20,160),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.7,
        color,
        2
    )

    cv2.imshow("Lane Departure Engine", display)

    hist = lane["histogram"].copy().astype(np.float32)
    hist = cv2.normalize(hist, None, 0, 300, cv2.NORM_MINMAX)

    hist_img = np.zeros((300, len(hist), 3), dtype=np.uint8)

    for x, y in enumerate(hist.astype(int)):
        cv2.line(
            hist_img,
            (x,299),
            (x,299-y),
            (0,255,0),
            1
        )

    cv2.imshow("Histogram", hist_img)

    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

camera.release()
cv2.destroyAllWindows()