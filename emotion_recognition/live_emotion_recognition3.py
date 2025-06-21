import cv2
import os
from datetime import datetime
import torch
import numpy as np
from PIL import Image, ImageTk
from ultralytics import YOLO
from emotiefflib.facial_analysis import EmotiEffLibRecognizer

# Global GUI state
video_label = None
emotion_label = None
running = False
cap = None

# Emotion classifier
def classify_emotion(emotion):
    normal_emotions = {"happiness", "neutral"}
    return "Normal" if emotion.lower() in normal_emotions else "Abnormal"

def start(gui_video_label=None, gui_result_label=None):
    global video_label, emotion_label, running, cap

    video_label = gui_video_label
    emotion_label = gui_result_label
    running = True

    # Initialize webcam
    cap = cv2.VideoCapture(0)
    for _ in range(10):
        cap.read()

    # Initialize models
    device = "cuda" if torch.cuda.is_available() else "cpu"
    recognizer = EmotiEffLibRecognizer(engine="onnx", model_name="enet_b0_8_va_mtl", device=device)
    model_path = os.path.join(os.path.dirname(__file__), "yolov8n-face.pt")
    face_model = YOLO(model_path)

    output_dir = "emotion_snapshots"
    os.makedirs(output_dir, exist_ok=True)

    update_frame(face_model, recognizer, output_dir)

def update_frame(face_model, recognizer, output_dir):
    global video_label, emotion_label, running, cap

    if not running or cap is None:
        return

    ret, frame = cap.read()
    if not ret:
        return

    original_frame = frame.copy()

    # Detect faces with YOLOv8
    results = face_model.predict(source=frame, imgsz=320, conf=0.5, device=0 if torch.cuda.is_available() else "cpu", verbose=False)
    faces = []
    boxes = []
    for result in results:
        for box in result.boxes.xyxy.cpu().numpy():
            x1, y1, x2, y2 = map(int, box)
            face = frame[y1:y2, x1:x2]
            if face.size > 0:
                faces.append(face)
                boxes.append((x1, y1, x2, y2))

    # Emotion classification
    if faces:
        emotions, _ = recognizer.predict_emotions(faces)
        for (x1, y1, x2, y2), emotion in zip(boxes, emotions):
            binary_emotion = classify_emotion(emotion)
            cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0) if binary_emotion == "Normal" else (0, 0, 255), 2)
            cv2.putText(frame, binary_emotion, (x1, y1 - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.8,
                        (255, 255, 0), 2)
            if emotion_label:
                emotion_label.config(text=f"Emotion: {binary_emotion}")
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            cv2.imwrite(os.path.join(output_dir, f"emotion_{timestamp}.jpg"), original_frame)

    # Show frame in GUI
    img_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    img_pil = Image.fromarray(img_rgb)
    imgtk = ImageTk.PhotoImage(image=img_pil)
    video_label.imgtk = imgtk
    video_label.config(image=imgtk)

    video_label.after(30, lambda: update_frame(face_model, recognizer, output_dir))

def stop():
    global running, cap
    running = False
    if cap and cap.isOpened():
        cap.release()
