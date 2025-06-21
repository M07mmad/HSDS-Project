import cv2
import os
from PIL import Image, ImageTk
import mediapipe as mp

# Global variables for GUI components and state control
video_label = None
fatigue_label = None
running = False
cap = None

# Initialize MediaPipe pose estimation tools
mp_pose = mp.solutions.pose
pose_model = mp_pose.Pose()
mp_draw = mp.solutions.drawing_utils

def start(gui_video_label=None, gui_result_label=None):
    """
    Start capturing video and begin fatigue analysis using pose landmarks.
    """
    global video_label, fatigue_label, running, cap

    # Connect GUI elements
    video_label = gui_video_label
    fatigue_label = gui_result_label
    running = True

    # Start webcam
    cap = cv2.VideoCapture(0)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
    for _ in range(10):  # Warm up the camera
        cap.read()

    # Start processing frames
    update_frame()

def update_frame():
    """
    Continuously process video frames, estimate body pose,
    analyze posture for fatigue, and update GUI display.
    """
    global running, cap, video_label, fatigue_label

    if not running or cap is None:
        return

    ret, frame = cap.read()
    if not ret:
        return

    # Convert to RGB for MediaPipe
    rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    results = pose_model.process(rgb_frame)

    if results.pose_landmarks:
        # Draw pose landmarks on the frame
        mp_draw.draw_landmarks(frame, results.pose_landmarks, mp_pose.POSE_CONNECTIONS)

        # Extract shoulder and hip keypoints
        left_sh = results.pose_landmarks.landmark[mp_pose.PoseLandmark.LEFT_SHOULDER]
        right_sh = results.pose_landmarks.landmark[mp_pose.PoseLandmark.RIGHT_SHOULDER]
        left_hip = results.pose_landmarks.landmark[mp_pose.PoseLandmark.LEFT_HIP]
        right_hip = results.pose_landmarks.landmark[mp_pose.PoseLandmark.RIGHT_HIP]

        # Calculate midpoints
        mid_sh_x = (left_sh.x + right_sh.x) / 2
        mid_sh_y = (left_sh.y + right_sh.y) / 2
        mid_hip_x = (left_hip.x + right_hip.x) / 2
        mid_hip_y = (left_hip.y + right_hip.y) / 2

        # Calculate lean ratio as a simple fatigue indicator
        lean_ratio = abs(mid_sh_x - mid_hip_x) / (abs(mid_sh_y - mid_hip_y) + 1e-6)

        # Classify fatigue level based on lean ratio
        if lean_ratio > 0.2:
            fatigue_text = "Fatigue Level: High"
        elif lean_ratio > 0.12:
            fatigue_text = "Fatigue Level: Moderate"
        else:
            fatigue_text = "Fatigue Level: Normal"

        # Update fatigue label in GUI
        if fatigue_label:
            fatigue_label.config(text=fatigue_text)

    # Convert frame to ImageTk format and update GUI label
    img = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    img = Image.fromarray(img)
    imgtk = ImageTk.PhotoImage(image=img)

    video_label.imgtk = imgtk
    video_label.config(image=imgtk)

    # Schedule the next frame update
    video_label.after(30, update_frame)

def stop():
    """
    Stop the fatigue detection and release the webcam resource.
    """
    global running, cap
    running = False
    if cap and cap.isOpened():
        cap.release()
