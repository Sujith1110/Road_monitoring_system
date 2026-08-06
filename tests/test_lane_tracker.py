import os
import sys
import cv2
import matplotlib.pyplot as plt

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, ROOT)

from modules.perspective_transform import PerspectiveTransform
from modules.lane_tracker import LaneTracker

camera = cv2.VideoCapture(0)

perspective = PerspectiveTransform()
tracker = LaneTracker()

plt.ion()

while True:

    ret, frame = camera.read()

    if not ret:
        break

    # Perspective Transform
    bird_result = perspective.warp(frame)
    bird = bird_result["warped"]

    # Lane Tracker
    result = tracker.track(bird)

    cv2.imshow("Original", frame)
    cv2.imshow("Bird Eye", bird)
    cv2.imshow("Sliding Window + Polynomial", result["out_img"])

    plt.clf()
    plt.title("Histogram")
    plt.plot(result["histogram"])
    plt.pause(0.001)

    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

camera.release()
cv2.destroyAllWindows()
plt.close()