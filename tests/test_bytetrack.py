import os
import sys

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, ROOT)

import cv2

from ultralytics import YOLO

from modules.bytetrack_engine import ByteTrackEngine


model = YOLO("yolo11n.pt")

tracker = ByteTrackEngine()

camera = cv2.VideoCapture(0)

while True:

    ret, frame = camera.read()

    if not ret:
        break

    results = model(frame, verbose=False)[0]

    tracked = tracker.update(results)

    for obj in tracked:

        x1, y1, x2, y2 = obj["bbox"]

        cv2.rectangle(
            frame,
            (x1, y1),
            (x2, y2),
            (0,255,0),
            2
        )

        cv2.putText(

            frame,

            f'ID {obj["id"]}',

            (x1,y1-10),

            cv2.FONT_HERSHEY_SIMPLEX,

            0.7,

            (0,255,0),

            2

        )

    cv2.imshow("ByteTrack Test", frame)

    if cv2.waitKey(1)==ord("q"):
        break

camera.release()

cv2.destroyAllWindows()