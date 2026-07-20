import cv2
import numpy as np


class LaneDetector:

    def __init__(self):
        pass

    def detect(self, frame):
        """
        Detect lane markings using Canny + Hough Transform.
        """

        output = frame.copy()

        # -----------------------------
        # Grayscale
        # -----------------------------
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

        # -----------------------------
        # Blur
        # -----------------------------
        blur = cv2.GaussianBlur(gray, (5, 5), 0)

        # -----------------------------
        # Edge Detection
        # -----------------------------
        edges = cv2.Canny(blur, 50, 150)

        # -----------------------------
        # Region Of Interest
        # -----------------------------
        height, width = edges.shape

        mask = np.zeros_like(edges)

        polygon = np.array(
            [[
                (0, height),
                (width, height),
                (width, int(height * 0.60)),
                (0, int(height * 0.60))
            ]],
            np.int32
        )

        cv2.fillPoly(mask, polygon, 255)

        roi = cv2.bitwise_and(edges, mask)

        # -----------------------------
        # Hough Transform
        # -----------------------------
        lines = cv2.HoughLinesP(
            roi,
            rho=1,
            theta=np.pi / 180,
            threshold=40,
            minLineLength=40,
            maxLineGap=50
        )

        # -----------------------------
        # Draw Lines
        # -----------------------------
        if lines is not None:

            lines = np.array(lines).reshape(-1, 4)

            for x1, y1, x2, y2 in lines:

                cv2.line(
                    output,
                    (int(x1), int(y1)),
                    (int(x2), int(y2)),
                    (0, 255, 0),
                    3
                )

        return {
            "frame": output,
            "edges": edges,
            "roi": roi,
            "lines": lines
        }