import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from modules.phone_usage_engine import PhoneUsageEngine


def print_result(title, result):
    print()
    print("=" * 72)
    print(f"TEST: {title}")
    print("=" * 72)

    print(f"STATE             : {result['state']}")
    print(f"PHONE USAGE       : {result['phone_usage']}")
    print(f"PHONE DETECTED    : {result['phone_detected']}")
    print(f"RAW DETECTED      : {result['raw_phone_detected']}")
    print(f"DETECTION RATIO   : {result['detection_ratio']}")
    print(f"CONFIDENCE        : {result['confidence']}")
    print(f"MEAN CONFIDENCE   : {result['mean_confidence']}")
    print(f"USAGE SCORE       : {result['usage_score']}")
    print(f"USAGE DURATION    : {result['usage_duration']}")
    print(f"LOST FRAMES       : {result['lost_frames']}")
    print(f"EVIDENCE          : {result['evidence']}")


def run_frames(
    engine,
    phone_results,
    frame_count,
    *,
    start_time,
    frame_interval=0.2,
    **context,
):
    result = None

    for frame_index in range(frame_count):
        current_time = (
            start_time
            + frame_index * frame_interval
        )

        result = engine.update(
            phone_results,
            now=current_time,
            **context,
        )

    return result


def main():
    print()
    print("PHONE USAGE ENGINE DIAGNOSTIC STARTED")

    engine = PhoneUsageEngine()

    # TEST 1
    result = engine.update(
        {
            "detected": False,
            "confidence": 0.0,
            "persistent": False,
            "duration": 0.0,
        },
        now=100.0,
    )

    print_result(
        "NO PHONE",
        result,
    )

    # TEST 2
    engine.reset()

    result = run_frames(
        engine,
        {
            "detected": True,
            "confidence": 0.93,
            "persistent": True,
            "duration": 1.5,
        },
        8,
        start_time=200.0,
    )

    print_result(
        "PHONE VISIBLE ONLY",
        result,
    )

    # TEST 3
    engine.reset()

    result = run_frames(
        engine,
        {
            "detected": True,
            "confidence": 0.93,
            "persistent": True,
            "duration": 2.0,
        },
        8,
        start_time=300.0,
        phone_in_driver_zone=True,
        looking_down=True,
        distracted=True,
    )

    print_result(
        "DRIVER USING PHONE",
        result,
    )

    # TEST 4
    engine.reset()

    result = run_frames(
        engine,
        {
            "detected": True,
            "confidence": 0.90,
            "persistent": True,
            "duration": 2.0,
        },
        8,
        start_time=400.0,
        phone_in_driver_zone=True,
        phone_near_face=True,
    )

    print_result(
        "PHONE NEAR FACE",
        result,
    )

    # TEST 5
    engine.reset()

    frames = [
        True,
        True,
        False,
        True,
        False,
        True,
        True,
        True,
    ]

    result = None

    for index, detected in enumerate(frames):
        result = engine.update(
            {
                "detected": detected,
                "confidence": (
                    0.91 if detected else 0.0
                ),
                "persistent": True,
                "duration": 1.8,
            },
            phone_in_driver_zone=True,
            looking_down=True,
            now=500.0 + index * 0.2,
        )

    print_result(
        "INTERMITTENT YOLO DETECTION",
        result,
    )

    print()
    print("=" * 72)
    print("PHONE USAGE ENGINE DIAGNOSTIC COMPLETE")
    print("=" * 72)


if __name__ == "__main__":
    main()