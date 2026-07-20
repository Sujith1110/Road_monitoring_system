import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from modules.tracker import TrackerManager


def print_object(obj):

    print(f"ID           : {obj.track_id}")
    print(f"CLASS        : {obj.class_name}")
    print(f"CONFIDENCE   : {obj.confidence:.2f}")
    print(f"CENTER       : {obj.center}")
    print(f"VELOCITY     : {obj.velocity}")
    print(f"AGE          : {obj.age:.2f}s")
    print(f"HISTORY SIZE : {len(obj.history)}")
    print(f"LOST FRAMES  : {obj.lost_frames}")
    print("-" * 50)


def main():

    print("=" * 60)
    print("TRACKER MANAGER DIAGNOSTIC STARTED")
    print("=" * 60)

    tracker = TrackerManager()

    frame1 = [
        {
            "track_id": 1,
            "class_name": "car",
            "confidence": 0.95,
            "bbox": (100, 100, 200, 200),
            "center": (150, 150),
        },
        {
            "track_id": 2,
            "class_name": "person",
            "confidence": 0.91,
            "bbox": (300, 120, 360, 260),
            "center": (330, 190),
        },
    ]

    print("\nFRAME 1")
    objects = tracker.update(frame1)

    for obj in objects:
        print_object(obj)

    frame2 = [
        {
            "track_id": 1,
            "class_name": "car",
            "confidence": 0.94,
            "bbox": (110, 100, 210, 200),
            "center": (160, 150),
        },
        {
            "track_id": 2,
            "class_name": "person",
            "confidence": 0.92,
            "bbox": (305, 125, 365, 265),
            "center": (335, 195),
        },
    ]

    print("\nFRAME 2")
    objects = tracker.update(frame2)

    for obj in objects:
        print_object(obj)

    frame3 = [
        {
            "track_id": 1,
            "class_name": "car",
            "confidence": 0.96,
            "bbox": (120, 100, 220, 200),
            "center": (170, 150),
        }
    ]

    print("\nFRAME 3")
    objects = tracker.update(frame3)

    for obj in objects:
        print_object(obj)

    print("=" * 60)
    print("TRACKER MANAGER DIAGNOSTIC COMPLETE")
    print("=" * 60)


if __name__ == "__main__":
    main()