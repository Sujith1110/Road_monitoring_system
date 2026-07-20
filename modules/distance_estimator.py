"""
Distance Estimator
------------------
Estimate object distance from bounding-box height.

Formula

Distance =
(real_height * focal_length)
/ bbox_height

Units
------
Distance : meters
"""

from dataclasses import dataclass


@dataclass
class DistanceResult:

    distance: float

    object_height: float

    bbox_height: int


class DistanceEstimator:

    def __init__(self):

        # Pixel focal length.
        # Later we will calibrate using your webcam.

        self.focal_length = 850

        self.object_heights = {

            "person":1.70,

            "car":1.50,

            "truck":3.20,

            "bus":3.40,

            "motorcycle":1.20,

            "bicycle":1.10

        }

    def estimate(self, class_name, bbox):

        x1,y1,x2,y2 = bbox

        bbox_height = max(1, y2-y1)

        real_height = self.object_heights.get(class_name,1.5)

        distance = (

            real_height *

            self.focal_length

        ) / bbox_height

        return DistanceResult(

            distance=round(distance,2),

            object_height=real_height,

            bbox_height=bbox_height

        )