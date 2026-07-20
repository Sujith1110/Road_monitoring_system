import os
import sys
import cv2

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, ROOT)

from modules.perspective_transform import PerspectiveTransform

camera = cv2.VideoCapture(0)

transform = PerspectiveTransform()

while True:

    ret, frame = camera.read()

    if not ret:
        break

    result = transform.warp(frame)

    cv2.imshow("Original", frame)
    cv2.imshow("Bird Eye View", result["warped"])

    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

camera.release()
cv2.destroyAllWindows()