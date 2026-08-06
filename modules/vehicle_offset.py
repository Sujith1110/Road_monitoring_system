import numpy as np


class VehicleOffset:

    def __init__(self):
        # Standard lane width (meters)
        self.lane_width_m = 3.7

    def calculate(self, left_fitx, right_fitx, image_width):

        result = {
            "lane_center": None,
            "vehicle_center": image_width / 2,
            "offset_pixels": None,
            "offset_meters": None,
            "direction": "Unknown"
        }

        # Need both lanes
        if left_fitx is None or right_fitx is None:
            return result

        # Bottom of the image
        left_x = left_fitx[-1]
        right_x = right_fitx[-1]

        lane_width_pixels = right_x - left_x

        if lane_width_pixels <= 0:
            return result

        lane_center = (left_x + right_x) / 2
        vehicle_center = image_width / 2

        offset_pixels = vehicle_center - lane_center

        xm_per_pix = self.lane_width_m / lane_width_pixels

        offset_meters = offset_pixels * xm_per_pix

        if abs(offset_meters) < 0.05:
            direction = "Center"

        elif offset_meters > 0:
            direction = "Right"

        else:
            direction = "Left"

        result = {
            "lane_center": lane_center,
            "vehicle_center": vehicle_center,
            "offset_pixels": offset_pixels,
            "offset_meters": abs(offset_meters),
            "direction": direction
        }

        return result