import cv2

for i in range(6):
    print(f"\nTesting camera {i}...")

    cap = cv2.VideoCapture(i, cv2.CAP_DSHOW)

    if not cap.isOpened():
        print("Not opened")
        continue

    print("Opened")

    ret, frame = cap.read()
    print("Read:", ret)

    if ret:
        cv2.imshow(f"Camera {i}", frame)
        cv2.waitKey(2000)
        cv2.destroyAllWindows()

    cap.release()

print("\nFinished.")