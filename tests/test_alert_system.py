import sys
import time
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from modules.alert_system import AlertSystem


def print_alerts(test_name, alerts):
    print("\n" + "=" * 70)
    print(f"TEST: {test_name}")
    print("=" * 70)

    if not alerts:
        print("NO ALERT GENERATED")
        return

    for alert in alerts:
        print(f"TYPE     : {alert['type']}")
        print(f"SEVERITY : {alert['severity']}")
        print(f"MESSAGE  : {alert['message']}")
        print(f"ALERT ID : {alert['alert_id']}")


def run_test(
    alert_system,
    test_name,
    driver_results=None,
    road_results=None,
):
    driver_results = driver_results or {}
    road_results = road_results or {}

    alerts = alert_system.evaluate(
        driver_results,
        road_results,
    )

    print_alerts(
        test_name,
        alerts,
    )


def main():
    print("\nALERT SYSTEM DIAGNOSTIC STARTED")

    alert_system = AlertSystem()

    # Test 1: Attentive driver
    run_test(
        alert_system,
        "ATTENTIVE DRIVER",
        {
            "state": "ATTENTIVE",
            "yawn_detected": False,
        },
    )

    # Test 2: Eyes closed
    run_test(
        alert_system,
        "EYES CLOSED",
        {
            "state": "EYES CLOSED",
            "yawn_detected": False,
        },
    )

    # Test 3: Drowsiness
    run_test(
        alert_system,
        "DROWSY DRIVER",
        {
            "state": "DROWSY",
            "yawn_detected": False,
        },
    )

    # Test 4: Fatigue
    run_test(
        alert_system,
        "FATIGUED DRIVER",
        {
            "state": "FATIGUED",
            "yawn_detected": False,
        },
    )

    # Test 5: Sleeping
    run_test(
        alert_system,
        "SLEEPING DRIVER",
        {
            "state": "SLEEPING",
            "yawn_detected": False,
        },
    )

    # Test 6: Yawning
    run_test(
        alert_system,
        "YAWNING",
        {
            "state": "ATTENTIVE",
            "yawn_detected": True,
        },
    )

    # Test 7: Phone usage
    run_test(
        alert_system,
        "PHONE USAGE",
        {
            "state": "ATTENTIVE",
            "phone_usage": True,
        },
    )

    # Test 8: Driver distraction
    run_test(
        alert_system,
        "DRIVER DISTRACTION",
        {
            "state": "ATTENTIVE",
            "distracted": True,
        },
    )

    # Test 9: Lane deviation
    run_test(
        alert_system,
        "LANE DEVIATION",
        {
            "state": "ATTENTIVE",
        },
        {
            "lane_deviation": True,
        },
    )

    # Test 10: Over speed
    run_test(
        alert_system,
        "OVER SPEED",
        {
            "state": "ATTENTIVE",
        },
        {
            "over_speed": True,
        },
    )

    # Test 11: Pedestrian detection
    run_test(
        alert_system,
        "PEDESTRIAN DETECTION",
        {
            "state": "ATTENTIVE",
        },
        {
            "pedestrians_detected": [
                {"id": 1},
                {"id": 2},
            ],
        },
    )

    print("\n" + "=" * 70)
    print("ALERT SYSTEM DIAGNOSTIC COMPLETE")
    print("=" * 70)

    # Allow daemon escalation messages to remain optional.
    # We intentionally do not wait for emergency SMS timers.


if __name__ == "__main__":
    main()