# Phone Detection using YOLOv8

This project detects mobile phones in a webcam feed using the YOLOv8 model.

## Features
- Real-time mobile phone detection
- Alerts with sound when a phone is detected
- Crops and saves detected phones
- Saves full frames with detections
- Detection log with timestamps and confidence

## Folder Structure
- `phone_detector.py`: Main Python script
- `yolov8n.pt`: YOLOv8 model file
- `cropped_phones/`: Saved cropped phone images
- `detected_frames/`: Full frames with phone detections
- `detection_log.txt`: Log file with detection details

## How to Run
1. Install requirements:
2. Run the script:

## Requirements
- Python 3.x
- Webcam connected
- YOLOv8 model weights (downloaded or trained)
