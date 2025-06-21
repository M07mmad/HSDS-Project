from ultralytics import YOLO
import cv2
import os
from datetime import datetime
from PIL import Image, ImageTk

# GUI elements for video display and status label
video_label = None
fall_label = None
running = False
cap = None

def start(gui_video_label=None, gui_result_label=None):
    """
    Start fall detection by initializing the YOLO model and webcam.
    """
    global video_label, fall_label, running, cap

    # Link the GUI elements
    video_label = gui_video_label
    fall_label = gui_result_label
    running = True

    # Load YOLOv8 model
    model_path = os.path.join(os.path.dirname(__file__), "yolov8n.engine")
    model = YOLO(model_path)

    # Prepare directory to save fall snapshots
    fall_dir = os.path.join(os.path.dirname(__file__), "fall_images")
    os.makedirs(fall_dir, exist_ok=True)

    # Start webcam capture
    cap = cv2.VideoCapture(0)
    for _ in range(10):  # Warm up the camera
        cap.read()

    # Begin updating video frames
    update_frame(model, fall_dir)

def update_frame(model, fall_dir):
    """
    Continuously capture frames, apply fall detection,
    update GUI with the results and show the video.
    """
    global video_label, fall_label, running, cap

    if not running or cap is None:
        return

    ret, frame = cap.read()
    if not ret:
        return

    fall_detected = False

    # Run YOLO model on the current frame
    results = model(frame)[0]
    for box in results.boxes:
        cls_id = int(box.cls[0])
        label = model.names[cls_id]
        x1, y1, x2, y2 = map(int, box.xyxy[0])
        width = x2 - x1
        height = y2 - y1
        aspect_ratio = width / height
        box_area = width * height
        frame_area = frame.shape[0] * frame.shape[1]
        box_area_ratio = box_area / frame_area
        center_y = (y1 + y2) / 2

        # Skip large or distant objects
        if width > frame.shape[1] * 0.6 or height > frame.shape[0] * 0.8:
            continue
        if center_y < frame.shape[0] * 0.35:
            continue

        # Check fall conditions based on bounding box geometry
        if label == "person" and 0.01 < box_area_ratio < 0.5 and y2 > frame.shape[0] * 0.6:
            if (aspect_ratio > 1.2) or (aspect_ratio > 0.8 and box_area_ratio > 0.08):
                cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 0, 255), 2)
                cv2.putText(frame, "⚠️ Fall Detected!", (x1, y2 + 30),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 2)
                fall_detected = True

                # Save snapshot with timestamp
                timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
                filename = os.path.join(fall_dir, f"fall_{timestamp}.jpg")
                cv2.imwrite(filename, frame)

    # Update the fall detection label in the GUI
    if fall_label:
        fall_label.config(text="Fall: Detected!" if fall_detected else "Fall: Normal")

    # Convert frame for Tkinter display
    img = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    img = Image.fromarray(img)
    imgtk = ImageTk.PhotoImage(image=img)

    video_label.imgtk = imgtk
    video_label.config(image=imgtk)

    # Schedule next frame update
    video_label.after(30, lambda: update_frame(model, fall_dir))

def stop():
    """
    Stop the fall detection process and release the camera.
    """
    global running, cap
    running = False
    if cap and cap.isOpened():
        cap.release()
