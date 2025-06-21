import sys
import os

# Add current directory to system path for module imports
sys.path.append(os.path.dirname(__file__))

import cv2
import torch
import numpy as np
from datetime import datetime
from facenet_pytorch import MTCNN
from emotiefflib.facial_analysis import EmotiEffLibRecognizer
from PIL import Image, ImageTk

# Global variables to link video feed and GUI label
video_label = None
emotion_label = None
running = False
cap = None

def start(gui_video_label=None, gui_result_label=None):
    """
    Start the live emotion recognition from webcam.
    Initializes models and starts capturing frames.
    """
    global video_label, emotion_label, running, cap

    # Link GUI components
    video_label = gui_video_label
    emotion_label = gui_result_label
    running = True

    # Select device (GPU if available)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model_name = "enet_b0_8_va_mtl"
    engine = "onnx"

    # Initialize emotion recognizer and face detector
    recognizer = EmotiEffLibRecognizer(engine=engine, model_name=model_name, device=device)
    #mtcnn = MTCNN(keep_all=True, device=device)
    mtcnn = MTCNN(keep_all=True, device=device, thresholds=[0.8, 0.9, 0.9], image_size=160) # Fix From GPT


    # Create output directory to save snapshots
    output_dir = "emotion_snapshots"
    os.makedirs(output_dir, exist_ok=True)

    # Start webcam
    cap = cv2.VideoCapture(0)
    for _ in range(10):  # Warm up camera
        cap.read()

    # Start recursive frame update
    update_frame(mtcnn, recognizer, output_dir)

def update_frame(mtcnn, recognizer, output_dir):
    """
    Continuously read frames from webcam, detect faces and emotions,
    then update the GUI label with the processed frame.
    """
    global video_label, emotion_label, running, cap

    if not running or cap is None:
        return

    ret, frame = cap.read()
    if not ret:
        return

    original_frame = frame.copy()
    img_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    boxes, _ = mtcnn.detect(img_rgb)

    # Detect faces and predict emotions
    if boxes is not None:
        faces = []
        for box in boxes:
            x1, y1, x2, y2 = map(int, box)
            face = frame[y1:y2, x1:x2]
            faces.append(face)

        if faces:
            emotions, _ = recognizer.predict_emotions(faces)
            for face, emotion, box in zip(faces, emotions, boxes):
                x1, y1, x2, y2 = map(int, box)
                cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
                cv2.putText(frame, emotion, (x1, y1 - 10),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 0), 2)

                # Update emotion result on GUI
                if emotion_label:
                    emotion_label.config(text=f"Emotion: {emotion}")

                # Save snapshot with timestamp
                timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
                filename = os.path.join(output_dir, f"emotion_{timestamp}.jpg")
                cv2.imwrite(filename, original_frame)

    # Convert frame to format usable by Tkinter
    img = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    img = Image.fromarray(img)
    imgtk = ImageTk.PhotoImage(image=img)

    # Display image in the Tkinter label
    video_label.imgtk = imgtk
    video_label.config(image=imgtk)

    # Schedule next update
    #video_label.after(30, lambda: update_frame(mtcnn, recognizer, output_dir))
    video_label.after(100, lambda: update_frame(mtcnn, recognizer, output_dir))  # ~10 FPS (FIX FROM GPT)


def stop():
    """
    Stop the webcam feed and release resources.
    """
    global running, cap
    running = False
    if cap and cap.isOpened():
        cap.release()
