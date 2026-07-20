"""
Phone Spatial Analyzer Diagnostic
────────────────────────────────────────────────────────────────────
Tests the Driver–Phone Spatial Intelligence layer independently.

This diagnostic verifies:
    • No-phone safe fallback
    • Phone inside driver interaction zone
    • Phone near face
    • Phone far from driver
    • Multiple-phone nearest selection
    • Phone position classification
    • Downward-attention evidence

No camera or YOLO model is required.
"""


import sys
from pathlib import Path
from dataclasses import dataclass


PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))


from modules.phone_spatial_analyzer import PhoneSpatialAnalyzer


FRAME_WIDTH = 640
FRAME_HEIGHT = 480


@dataclass
class MockLandmark:
    x: float = 0.0
    y: float = 0.0
    z: float = 0.0


def create_face_landmarks(
    looking_down: bool = False,
):
    """
    Create synthetic MediaPipe-like face landmarks.

    The important landmark indices are populated with
    controlled geometry for deterministic testing.
    """

    landmarks = [
        MockLandmark(
            x=0.50,
            y=0.40,
            z=0.0,
        )
        for _ in range(478)
    ]

    # Left and right face boundaries
    landmarks[234] = MockLandmark(
        x=0.40,
        y=0.42,
    )

    landmarks[454] = MockLandmark(
        x=0.60,
        y=0.42,
    )

    # Forehead
    landmarks[10] = MockLandmark(
        x=0.50,
        y=0.25,
    )

    # Chin
    landmarks[152] = MockLandmark(
        x=0.50,
        y=0.60,
    )

    # Nose tip
    if looking_down:
        landmarks[1] = MockLandmark(
            x=0.50,
            y=0.48,
        )

    else:
        landmarks[1] = MockLandmark(
            x=0.50,
            y=0.42,
        )

    # Eye boundaries
    landmarks[33] = MockLandmark(
        x=0.44,
        y=0.37,
    )

    landmarks[263] = MockLandmark(
        x=0.56,
        y=0.37,
    )

    return landmarks


def print_result(
    test_name: str,
    result: dict,
):
    print()
    print("=" * 76)
    print(
        f"TEST: {test_name}"
    )
    print("=" * 76)

    print(
        "DRIVER ZONE       :",
        result["phone_in_driver_zone"],
    )

    print(
        "NEAR FACE         :",
        result["phone_near_face"],
    )

    print(
        "LOOKING DOWN      :",
        result["looking_down"],
    )

    print(
        "DISTRACTED        :",
        result["distracted"],
    )

    print(
        "FACE DISTANCE     :",
        result["phone_face_distance"],
    )

    print(
        "HORIZONTAL OFFSET :",
        result["horizontal_offset"],
    )

    print(
        "VERTICAL OFFSET   :",
        result["vertical_offset"],
    )

    print(
        "PHONE POSITION    :",
        result["phone_position"],
    )

    print(
        "SELECTED BOX      :",
        result["selected_phone_box"],
    )

    print(
        "FACE BOX          :",
        result["face_box"],
    )


def run_test(
    analyzer,
    test_name,
    phone_boxes,
    landmarks,
):
    result = analyzer.analyze(
        phone_boxes=phone_boxes,
        face_landmarks=landmarks,
        frame_width=FRAME_WIDTH,
        frame_height=FRAME_HEIGHT,
    )

    print_result(
        test_name,
        result,
    )

    return result


def main():
    print()
    print("=" * 76)
    print(
        "PHONE SPATIAL ANALYZER DIAGNOSTIC STARTED"
    )
    print("=" * 76)

    analyzer = PhoneSpatialAnalyzer()

    normal_face = create_face_landmarks(
        looking_down=False
    )

    downward_face = create_face_landmarks(
        looking_down=True
    )

    # ─────────────────────────────────────────────
    # TEST 1 — No phone
    # ─────────────────────────────────────────────

    result = run_test(
        analyzer=analyzer,
        test_name="NO PHONE",
        phone_boxes=[],
        landmarks=normal_face,
    )

    assert (
        result["phone_in_driver_zone"]
        is False
    )

    assert (
        result["phone_near_face"]
        is False
    )

    assert (
        result["phone_position"]
        == "UNKNOWN"
    )

    # ─────────────────────────────────────────────
    # TEST 2 — Phone below face in driver zone
    # ─────────────────────────────────────────────

    result = run_test(
        analyzer=analyzer,
        test_name="PHONE IN DRIVER ZONE",
        phone_boxes=[
            (
                350,
                300,
                430,
                420,
            )
        ],
        landmarks=normal_face,
    )

    assert (
        result["phone_in_driver_zone"]
        is True
    )

    assert (
        result["phone_position"]
        in (
            "LOWER_RIGHT",
            "RIGHT",
        )
    )

    # ─────────────────────────────────────────────
    # TEST 3 — Phone near face
    # ─────────────────────────────────────────────

    result = run_test(
        analyzer=analyzer,
        test_name="PHONE NEAR FACE",
        phone_boxes=[
            (
                340,
                190,
                400,
                280,
            )
        ],
        landmarks=normal_face,
    )

    assert (
        result["phone_near_face"]
        is True
    )

    assert (
        result["phone_in_driver_zone"]
        is True
    )

    # ─────────────────────────────────────────────
    # TEST 4 — Phone far from driver
    # ─────────────────────────────────────────────

    result = run_test(
        analyzer=analyzer,
        test_name="PHONE FAR FROM DRIVER",
        phone_boxes=[
            (
                10,
                300,
                70,
                420,
            )
        ],
        landmarks=normal_face,
    )

    assert (
        result["phone_near_face"]
        is False
    )

    assert (
        result["phone_in_driver_zone"]
        is False
    )

    # ─────────────────────────────────────────────
    # TEST 5 — Looking down with phone
    # ─────────────────────────────────────────────

    result = run_test(
        analyzer=analyzer,
        test_name="LOOKING DOWN AT PHONE",
        phone_boxes=[
            (
                350,
                300,
                430,
                420,
            )
        ],
        landmarks=downward_face,
    )

    assert (
        result["looking_down"]
        is True
    )

    assert (
        result["phone_in_driver_zone"]
        is True
    )

    assert (
        result["distracted"]
        is True
    )

    # ─────────────────────────────────────────────
    # TEST 6 — Multiple phones
    # ─────────────────────────────────────────────

    result = run_test(
        analyzer=analyzer,
        test_name="MULTIPLE PHONES - NEAREST SELECTION",
        phone_boxes=[
            (
                10,
                300,
                70,
                420,
            ),
            (
                340,
                190,
                400,
                280,
            ),
        ],
        landmarks=normal_face,
    )

    assert (
        result["selected_phone_box"]
        == (
            340,
            190,
            400,
            280,
        )
    )

    assert (
        result["phone_near_face"]
        is True
    )

    # ─────────────────────────────────────────────
    # TEST 7 — Dictionary box support
    # ─────────────────────────────────────────────

    result = run_test(
        analyzer=analyzer,
        test_name="DICTIONARY PHONE BOX",
        phone_boxes=[
            {
                "bbox": (
                    350,
                    300,
                    430,
                    420,
                )
            }
        ],
        landmarks=normal_face,
    )

    assert (
        result["phone_in_driver_zone"]
        is True
    )

    print()
    print("=" * 76)
    print(
        "PHONE SPATIAL ANALYZER DIAGNOSTIC COMPLETE"
    )
    print("=" * 76)
    print()


if __name__ == "__main__":
    main()