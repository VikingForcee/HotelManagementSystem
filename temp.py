import cv2

camera_index = 2  # Iriun Webcam
cap = cv2.VideoCapture(camera_index, cv2.CAP_DSHOW)

if not cap.isOpened():
    print("❌ Could not open Iriun Webcam")
else:
    print("✅ Iriun Webcam opened successfully")

    while True:
        ret, frame = cap.read()
        if not ret:
            print("⚠️ Failed to grab frame")
            break

        cv2.imshow("Iriun Webcam Feed", frame)

        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

cap.release()
cv2.destroyAllWindows()
