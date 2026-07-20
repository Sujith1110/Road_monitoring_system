import cv2
import numpy as np


class PerspectiveTransform:

    def __init__(self):
        pass

    def warp(self, frame):

        h, w = frame.shape[:2]

        # Source points (camera view)
        src = np.float32([
            [w * 0.25, h * 0.65],
            [w * 0.75, h * 0.65],
            [w * 0.95, h],
            [w * 0.05, h]
        ])

        # Destination points (bird's-eye view)
        dst = np.float32([
            [0, 0],
            [w, 0],
            [w, h],
            [0, h]
        ])

        matrix = cv2.getPerspectiveTransform(src, dst)

        warped = cv2.warpPerspective(
            frame,
            matrix,
            (w, h)
        )

        return {
            "warped": warped,
            "matrix": matrix,
            "src": src,
            "dst": dst
        }