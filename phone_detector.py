from ultralytics import YOLO
import cv2
import os
import time
import datetime
import winsound  # ✅ Windows beep

# Create folders if not exist
os.makedirs("detected_frames", exist_ok=True)
os.makedirs("cropped_phones", exist_ok=True)

# Load YOLOv8 model (can be custom if trained)
model = YOLO("yolov8n.pt")
print("Class labels in model:", model.names)

# Start webcam
cap = cv2.VideoCapture(0)

while True:
    ret, frame = cap.read()
    if not ret:
        break

    # Run YOLO detection
    results = model(frame)
    phone_detected = False

    for r in results:
        for box in r.boxes:
            cls_id = int(box.cls[0])
            conf = float(box.conf[0])
            label = model.names[cls_id]
            print("Detected:", label, f"Confidence: {conf:.2f}")

            # Check for cell phone detection
            if "cell" in label.lower() and conf > 0.5:
                phone_detected = True

                # ✅ Play beep (Windows only)
                winsound.Beep(1000, 200)

                # ✅ Log detection
                now = datetime.datetime.now().strftime("%Y-%m-%d %H-%M-%S")
                with open("detection_log.txt", "a") as log:
                    log.write(f"{now} | Detected: {label} | Confidence: {conf:.2f}\n")

                # ✅ Crop phone region and save
                x1, y1, x2, y2 = map(int, box.xyxy[0])
                h, w, _ = frame.shape
                x1 = max(0, min(x1, w))
                x2 = max(0, min(x2, w))
                y1 = max(0, min(y1, h))
                y2 = max(0, min(y2, h))
                cropped = frame[y1:y2, x1:x2]

                crop_path = f"cropped_phones/cropped_{now}.jpg"
                cv2.imwrite(crop_path, cropped)

    # ✅ Save full frame if phone detected
    if phone_detected:
        frame_filename = f"detected_frames/frame_{int(time.time())}.jpg"
        cv2.imwrite(frame_filename, frame)

    # ✅ Display with bounding boxes
    annotated_frame = results[0].plot()
    cv2.imshow("YOLOv8 Detection", annotated_frame)

    # Press Q to exit
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

# Cleanup
cap.release()
cv2.destroyAllWindows()
