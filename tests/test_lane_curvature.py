import cv2
import matplotlib.pyplot as plt

from modules.perspective_transform import PerspectiveTransform
from modules.lane_tracker import LaneTracker
from modules.lane_curvature import LaneCurvature

camera = cv2.VideoCapture(0)

perspective = PerspectiveTransform()
tracker = LaneTracker()
curvature = LaneCurvature()

plt.ion()

while True:

    ret, frame = camera.read()

    if not ret:
        break

    bird = perspective.warp(frame)["warped"]

    lane = tracker.track(bird)

    result = curvature.calculate(
        lane["left_fit"],
        lane["right_fit"],
        lane["ploty"]
    )

    display = lane["out_img"].copy()

    cv2.putText(
        display,
        f"Left Radius : {result['left_radius']:.1f} m"
        if result["left_radius"] else "Left Radius : N/A",
        (20, 40),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.7,
        (0,255,0),
        2
    )

    cv2.putText(
        display,
        f"Right Radius : {result['right_radius']:.1f} m"
        if result["right_radius"] else "Right Radius : N/A",
        (20, 70),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.7,
        (0,255,0),
        2
    )

    cv2.putText(
        display,
        f"Road : {result['road_direction']}",
        (20,110),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.8,
        (0,0,255),
        2
    )

    cv2.imshow("Lane Curvature", display)

    plt.clf()
    plt.title("Histogram")
    plt.plot(lane["histogram"])
    plt.pause(0.001)

    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

camera.release()
cv2.destroyAllWindows()