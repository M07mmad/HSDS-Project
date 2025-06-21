import tkinter as tk
from tkinter import ttk
from live_emotion_recognition2 import start, stop

root = tk.Tk()
root.title("Emotion Recognition Test")
root.geometry("800x600")

# Video display label
video_label = tk.Label(root, bg="black")
video_label.pack(expand=True, fill="both", padx=10, pady=10)

# Status label
emotion_label = tk.Label(root, text="Emotion: Not Started", font=("Helvetica", 16))
emotion_label.pack(pady=10)

# Control buttons
btn_frame = tk.Frame(root)
btn_frame.pack(pady=10)

tk.Button(btn_frame, text="START", command=lambda: start(video_label, emotion_label)).pack(side="left", padx=5)
tk.Button(btn_frame, text="STOP", command=stop).pack(side="left", padx=5)

root.mainloop()