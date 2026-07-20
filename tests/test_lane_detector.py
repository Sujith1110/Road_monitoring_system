import os
import sys
import cv2

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, ROOT)

from modules.lane_detector import LaneDetector


camera = cv2.VideoCapture(0)

detector = LaneDetector()

while True:

    ret, frame = camera.read()

    if not ret:
        break

    result = detector.detect(frame)

    cv2.imshow("Original", frame)
    cv2.imshow("Edges", result["edges"])
    cv2.imshow("ROI", result["roi"])
    cv2.imshow("Lane Detection", result["frame"])

    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

camera.release()
cv2.destroyAllWindows()