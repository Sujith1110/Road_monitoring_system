import os
import sys

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, ROOT)

from modules.ttc_engine import TTCEngine

engine = TTCEngine()

tests = [

    (30, 2),
    (15, 3),
    (8, 4),
    (2, 5),
    (20, -2),
]

print("=" * 60)
print("TIME TO COLLISION TEST")
print("=" * 60)

for distance, speed in tests:

    result = engine.calculate(distance, speed)

    print()

    print("Distance :", result.distance, "m")
    print("Speed    :", result.speed, "m/s")

    if result.ttc == float("inf"):
        print("TTC      : Infinite")
    else:
        print("TTC      :", round(result.ttc, 2), "sec")

    print("Risk     :", result.risk)