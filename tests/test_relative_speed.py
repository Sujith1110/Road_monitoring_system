import os
import sys
import time

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, ROOT)

from modules.relative_speed import RelativeSpeedEstimator

engine = RelativeSpeedEstimator()

distances = [
    20,
    19,
    18,
    17,
    16,
    15,
    14
]

print("=" * 60)
print("RELATIVE SPEED TEST")
print("=" * 60)

for d in distances:

    result = engine.update(1, d)

    print()

    print("Distance :", round(result.distance, 2), "m")
    print("Speed    :", round(result.relative_speed, 2), "m/s")
    print("Approach :", result.approaching)

    time.sleep(0.5)