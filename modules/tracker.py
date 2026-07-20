from typing import Dict, List

from modules.object_tracker import TrackedObject


class TrackerManager:

    def __init__(self):

        self.objects: Dict[int, TrackedObject] = {}

    def update(self, detections: List[dict]):

        active_ids = set()

        for det in detections:

            track_id = int(det["track_id"])

            bbox = tuple(det["bbox"])

            center = tuple(det["center"])

            confidence = float(det["confidence"])

            class_name = det["class_name"]

            active_ids.add(track_id)

            if track_id not in self.objects:

                obj = TrackedObject(
                    track_id=track_id,
                    class_name=class_name,
                    confidence=confidence,
                    bbox=bbox,
                    center=center,
                )

                obj.history.append(center)

                self.objects[track_id] = obj

            else:

                self.objects[track_id].update(
                    bbox,
                    center,
                    confidence,
                )

        remove_ids = []

        for track_id, obj in self.objects.items():

            if track_id not in active_ids:

                obj.mark_missing()

            if obj.lost_frames > 30:

                remove_ids.append(track_id)

        for track_id in remove_ids:

            del self.objects[track_id]

        return list(self.objects.values())