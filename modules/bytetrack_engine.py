"""
ByteTrack Engine
----------------
Wraps the Supervision ByteTrack implementation.

Output:
[
    {
        "id":1,
        "class":"car",
        "confidence":0.91,
        "bbox":[x1,y1,x2,y2]
    }
]
"""

from ultralytics import YOLO
import supervision as sv
import numpy as np


class ByteTrackEngine:

    def __init__(self):

        self.tracker = sv.ByteTrack()

    def update(self, results):

        detections = sv.Detections.from_ultralytics(results)

        tracked = self.tracker.update_with_detections(detections)

        output = []

        for i in range(len(tracked.xyxy)):

            bbox = tracked.xyxy[i]

            confidence = float(tracked.confidence[i])

            class_id = int(tracked.class_id[i])

            track_id = int(tracked.tracker_id[i])

            output.append({

                "id": track_id,

                "bbox": bbox.astype(int).tolist(),

                "confidence": confidence,

                "class_id": class_id

            })

        return output