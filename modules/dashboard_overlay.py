import cv2


class DashboardOverlay:

    def __init__(self):

        self.font = cv2.FONT_HERSHEY_SIMPLEX
        self.scale = 0.7
        self.thickness = 2

    def draw(
        self,
        frame,
        driver_state,
        phone_state,
        fcw_state,
        lane_state,
        road_direction,
        offset,
        adas_state
    ):

        display = frame.copy()

        # Background panel
        cv2.rectangle(
            display,
            (10, 10),
            (420, 300),
            (30, 30, 30),
            -1
        )

        cv2.rectangle(
            display,
            (10, 10),
            (420, 300),
            (0, 255, 255),
            2
        )

        y = 40

        def draw_line(text, color=(255, 255, 255)):
            nonlocal y

            cv2.putText(
                display,
                text,
                (25, y),
                self.font,
                self.scale,
                color,
                self.thickness
            )

            y += 35

        draw_line(f"Driver : {driver_state}")
        draw_line(f"Phone  : {phone_state}")
        draw_line(f"FCW    : {fcw_state}")
        draw_line(f"Lane   : {lane_state}")
        draw_line(f"Road   : {road_direction}")

        if offset is None:
            draw_line("Offset : N/A")
        else:
            draw_line(f"Offset : {offset:.2f} m")

        # ADAS state color
        color = (0, 255, 0)

        if adas_state == "CAUTION":
            color = (0, 255, 255)

        elif adas_state == "WARNING":
            color = (0, 165, 255)

        elif adas_state == "EMERGENCY":
            color = (0, 0, 255)

        cv2.putText(
            display,
            f"ADAS : {adas_state}",
            (25, 275),
            self.font,
            1,
            color,
            3
        )

        return display