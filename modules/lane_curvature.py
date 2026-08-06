import numpy as np


class LaneCurvature:
    """
    Calculates the radius of curvature of the detected lane lines.
    """

    def __init__(self):
        # Pixel-to-meter conversion factors
        self.ym_per_pix = 30 / 720      # meters per pixel (vertical)
        self.xm_per_pix = 3.7 / 700     # meters per pixel (horizontal)

    def calculate(self, left_fit, right_fit, ploty):

        left_radius = None
        right_radius = None
        average_radius = None
        road_direction = "Unknown"

        if ploty is None:
            return {
                "left_radius": None,
                "right_radius": None,
                "average_radius": None,
                "road_direction": "Unknown"
            }

        y_eval = np.max(ploty)

        # -----------------------------
        # Left Lane Curvature
        # -----------------------------
        if left_fit is not None:

            A = left_fit[0] * self.xm_per_pix / (self.ym_per_pix ** 2)
            B = left_fit[1] * self.xm_per_pix / self.ym_per_pix

            left_radius = (
                (1 + (2 * A * y_eval * self.ym_per_pix + B) ** 2) ** 1.5
            ) / max(abs(2 * A), 1e-6)

        # -----------------------------
        # Right Lane Curvature
        # -----------------------------
        if right_fit is not None:

            A = right_fit[0] * self.xm_per_pix / (self.ym_per_pix ** 2)
            B = right_fit[1] * self.xm_per_pix / self.ym_per_pix

            right_radius = (
                (1 + (2 * A * y_eval * self.ym_per_pix + B) ** 2) ** 1.5
            ) / max(abs(2 * A), 1e-6)

        # -----------------------------
        # Average Curvature
        # -----------------------------
        values = []

        if left_radius is not None:
            values.append(left_radius)

        if right_radius is not None:
            values.append(right_radius)

        if len(values) > 0:
            average_radius = sum(values) / len(values)

        # -----------------------------
        # Road Direction
        # -----------------------------
        if left_fit is not None and right_fit is not None:

            curvature = (left_fit[0] + right_fit[0]) / 2

            if curvature > 0.0002:
                road_direction = "Right Curve"

            elif curvature < -0.0002:
                road_direction = "Left Curve"

            else:
                road_direction = "Straight"

        return {
            "left_radius": left_radius,
            "right_radius": right_radius,
            "average_radius": average_radius,
            "road_direction": road_direction
        }