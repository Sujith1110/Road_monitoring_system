import os
import sys

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, ROOT)

from modules.fcw_engine import ForwardCollisionWarning

engine = ForwardCollisionWarning()

tests = [

    (15, "SAFE"),
    (4.5, "WARNING"),
    (2.2, "DANGER"),
    (0.8, "EMERGENCY"),
    (float("inf"), "SAFE"),

]

print("="*60)
print("FORWARD COLLISION WARNING TEST")
print("="*60)

for ttc, risk in tests:

    result = engine.evaluate(ttc, risk)

    print()

    print("TTC      :", ttc)
    print("Risk     :", risk)
    print("Warning  :", result.warning)
    print("Level    :", result.level)
    print("Message  :", result.message)
    print("Color    :", result.color)