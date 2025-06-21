import tkinter as tk
import live_fatigue_detect_lowres as lfd

def start_detection():
    lfd.start(gui_video_label=video_label, gui_result_label=result_label)

def stop_detection():
    lfd.stop()
    result_label.config(text="Detection Stopped")
    video_label.config(image="")

# GUI Setup
root = tk.Tk()
root.title("Live Fatigue Detection")
root.geometry("800x600")

video_label = tk.Label(root)
video_label.pack(pady=10)

result_label = tk.Label(root, text="Press Start to begin", font=("Arial", 16))
result_label.pack(pady=10)

start_button = tk.Button(root, text="Start Detection", command=start_detection)
start_button.pack(side=tk.LEFT, padx=20, pady=20)

stop_button = tk.Button(root, text="Stop Detection", command=stop_detection)
stop_button.pack(side=tk.RIGHT, padx=20, pady=20)

root.mainloop()
