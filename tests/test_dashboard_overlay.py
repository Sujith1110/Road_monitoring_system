import cv2

from modules.dashboard_overlay import DashboardOverlay

overlay = DashboardOverlay()

camera = cv2.VideoCapture(0)

while True:

    ret, frame = camera.read()

    if not ret:
        break

    frame = overlay.draw(
        frame,
        driver_state="NORMAL",
        phone_state="NO_PHONE",
        fcw_state="SAFE",
        lane_state="SAFE",
        road_direction="STRAIGHT",
        offset=0.12,
        adas_state="NORMAL"
    )

    cv2.imshow("ADAS Dashboard", frame)

    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

camera.release()
cv2.destroyAllWindows()