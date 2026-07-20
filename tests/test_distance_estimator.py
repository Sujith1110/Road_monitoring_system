import os
import sys

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, ROOT)

from modules.distance_estimator import DistanceEstimator

engine = DistanceEstimator()

tests = [

    ("car",(100,100,250,400)),

    ("car",(100,100,250,250)),

    ("person",(100,100,200,500)),

    ("truck",(100,100,300,500))

]

print("="*60)

print("DISTANCE ESTIMATOR TEST")

print("="*60)

for cls,bbox in tests:

    result = engine.estimate(cls,bbox)

    print()

    print(cls.upper())

    print("BBox :",bbox)

    print("Height :",result.bbox_height)

    print("Distance :",result.distance,"m")