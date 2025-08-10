# Install dependencies (uncomment if running for the first time)
# pip install ultralytics opencv-python

from ultralytics import YOLO
import cv2
import time

# Load YOLOv8 pretrained model (COCO dataset: detects 80 common classes)
model = YOLO("yolov8n.pt")  # n = nano (fastest), can use yolov8s.pt, yolov8m.pt for better accuracy

# Open webcam (use 0 for default cam or replace with CCTV/IP stream URL)
cap = cv2.VideoCapture(0)

# Set camera resolution (optional)
cap.set(3, 1280)
cap.set(4, 720)

# Start video loop
prev_time = 0
while True:
    ret, frame = cap.read()
    if not ret:
        break

    # Run YOLO detection
    results = model(frame)

    # Draw results on frame
    annotated_frame = results[0].plot()

    # Calculate FPS
    curr_time = time.time()
    fps = 1 / (curr_time - prev_time) if prev_time != 0 else 0
    prev_time = curr_time

    # Count detected objects
    num_objects = len(results[0].boxes)

    # Display FPS and object count
    cv2.putText(annotated_frame, f"FPS: {int(fps)}", (20, 40),
                cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
    cv2.putText(annotated_frame, f"Objects: {num_objects}", (20, 80),
                cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)

    # Show video
    cv2.imshow("Real-time Surveillance", annotated_frame)

    # Press 'q' to quit
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
