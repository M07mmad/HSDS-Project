import tkinter as tk
from tkinter import ttk
from PIL import Image, ImageTk
import fall_classifier_vid as fall  # this is your core fall detection logic

# Create main window
root = tk.Tk()
root.title("Fall Detection")
root.geometry("800x600")
root.configure(bg="black")

# Title label
title_label = ttk.Label(root, text="Fall Detection System", font=("Helvetica", 20), foreground="white", background="black")
title_label.pack(pady=20)

# Video frame
video_label = ttk.Label(root)
video_label.pack()

# Fall result label
result_label = ttk.Label(root, text="Status: Waiting", font=("Helvetica", 16), foreground="cyan", background="black")
result_label.pack(pady=10)

# Control button functions
def start_detection():
    fall.start(gui_video_label=video_label, gui_result_label=result_label)

def stop_detection():
    fall.stop()

# Buttons
button_frame = ttk.Frame(root)
button_frame.pack(pady=20)

start_button = ttk.Button(button_frame, text="Start", command=start_detection)
start_button.grid(row=0, column=0, padx=10)

stop_button = ttk.Button(button_frame, text="Stop", command=stop_detection)
stop_button.grid(row=0, column=1, padx=10)

# Start GUI loop
root.mainloop()
