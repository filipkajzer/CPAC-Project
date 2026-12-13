"""
Hand-controlled wavetable demo (Python only, no SuperCollider).

Closed hand -> sine wave, open hand -> square wave.

Needs wavetable.py in the same folder.
Install:  pip install mediapipe opencv-python sounddevice numpy

Two processes, so that Tkinter and OpenCV/MediaPipe never share one process
(that combination crashes on many macOS setups):
  - main process:    wavetable.py GUI + audio (Tkinter, sounddevice)
  - tracker process: webcam + MediaPipe + OpenCV preview window

Keys (click the camera window first):
    c = calibrate "closed" (hold a fist, press c)
    o = calibrate "open"   (hold an open hand, press o)
    q = quit
"""
import multiprocessing as mp
import os
import time
import urllib.request

MODEL_URL = (
    "https://storage.googleapis.com/mediapipe-models/hand_landmarker/"
    "hand_landmarker/float16/1/hand_landmarker.task"
)
MODEL_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "hand_landmarker.task")

PREVIEW_WIDTH = 480
FINGERTIPS = (8, 12, 16, 20)  # index, middle, ring, pinky tips
CONNECTIONS = [
    (0, 1), (1, 2), (2, 3), (3, 4), (0, 5), (5, 6), (6, 7), (7, 8),
    (5, 9), (9, 10), (10, 11), (11, 12), (9, 13), (13, 14), (14, 15),
    (15, 16), (13, 17), (17, 18), (18, 19), (19, 20), (0, 17),
]


# ---------------------------------------------------------------- tracker process
def tracker_process(shared_value, stop_event):
    # heavy imports live here so the main (Tkinter) process never loads them
    import cv2
    import numpy as np
    import mediapipe as mpipe

    if hasattr(mpipe, "solutions"):  # MediaPipe < 0.10.30
        hands = mpipe.solutions.hands.Hands(
            max_num_hands=1, min_detection_confidence=0.6, min_tracking_confidence=0.5
        )

        def detect(rgb):
            res = hands.process(rgb)
            if res.multi_hand_landmarks:
                return [(p.x, p.y) for p in res.multi_hand_landmarks[0].landmark]
            return None
    else:  # MediaPipe Tasks API (0.10.30+)
        from mediapipe.tasks import python as mp_python
        from mediapipe.tasks.python import vision

        if not os.path.isfile(MODEL_PATH):
            print("Downloading hand_landmarker.task ...")
            urllib.request.urlretrieve(MODEL_URL, MODEL_PATH)
        landmarker = vision.HandLandmarker.create_from_options(
            vision.HandLandmarkerOptions(
                base_options=mp_python.BaseOptions(model_asset_path=MODEL_PATH),
                num_hands=1,
                running_mode=vision.RunningMode.VIDEO,
            )
        )

        def detect(rgb):
            img = mpipe.Image(image_format=mpipe.ImageFormat.SRGB, data=rgb)
            res = landmarker.detect_for_video(img, int(time.monotonic() * 1000))
            if res.hand_landmarks:
                return [(p.x, p.y) for p in res.hand_landmarks[0]]
            return None

    def openness_ratio(landmarks, w, h):
        # mean fingertip-to-wrist distance / palm size: small for a fist, large for an open hand
        pts = np.array([(x * w, y * h) for x, y in landmarks])
        wrist = pts[0]
        palm = np.linalg.norm(pts[9] - wrist) + 1e-6
        tips = np.mean([np.linalg.norm(pts[i] - wrist) for i in FINGERTIPS])
        return float(tips / palm)

    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("Could not open the webcam")
        stop_event.set()
        return

    closed_ratio, open_ratio = 1.0, 1.8  # rough defaults, refine with c / o
    last_ratio, value = 1.0, 0.0
    note = "c = closed   o = open   q = quit"

    while not stop_event.is_set():
        ok, frame = cap.read()
        if not ok:
            continue
        frame = cv2.flip(frame, 1)
        h0, w0 = frame.shape[:2]
        frame = cv2.resize(frame, (PREVIEW_WIDTH, int(h0 * PREVIEW_WIDTH / w0)))
        h, w = frame.shape[:2]

        landmarks = detect(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
        if landmarks is not None:
            last_ratio = openness_ratio(landmarks, w, h)
            span = max(open_ratio - closed_ratio, 1e-3)
            target = float(np.clip((last_ratio - closed_ratio) / span, 0.0, 1.0))
            value += 0.4 * (target - value)
            shared_value.value = value

            px = [(int(x * w), int(y * h)) for x, y in landmarks]
            for a, b in CONNECTIONS:
                cv2.line(frame, px[a], px[b], (110, 231, 183), 1)
            for p in px:
                cv2.circle(frame, p, 3, (0, 0, 255), -1)

        cv2.putText(frame, f"{'square' if value > 0.5 else 'sine'}  {value:.2f}",
                    (8, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
        cv2.putText(frame, note, (8, h - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (200, 200, 200), 1)
        cv2.imshow("Hand tracker", frame)

        key = cv2.waitKey(1) & 0xFF
        if key == ord("q"):
            stop_event.set()
        elif key == ord("c"):
            closed_ratio = last_ratio
            note = f"closed={closed_ratio:.2f}  open={open_ratio:.2f}"
        elif key == ord("o"):
            open_ratio = last_ratio
            note = f"closed={closed_ratio:.2f}  open={open_ratio:.2f}"
        if open_ratio - closed_ratio < 0.2:
            note = "calibration too close: redo c and o"

    cap.release()
    cv2.destroyAllWindows()


# ---------------------------------------------------------------- main process (GUI + audio)
def main():
    import tkinter as tk
    from wavetable import RealtimeWavetableApp

    shared_value = mp.Value("d", 0.0)
    stop_event = mp.Event()
    proc = mp.Process(target=tracker_process, args=(shared_value, stop_event), daemon=True)

    root = tk.Tk()
    app = RealtimeWavetableApp(root)

    def poll():
        if stop_event.is_set():
            close()
            return
        app.knob._set_value(shared_value.value)  # moves the knob and the synth morph
        root.after(20, poll)

    def close():
        stop_event.set()
        proc.join(timeout=2)
        app._on_close()

    root.protocol("WM_DELETE_WINDOW", close)
    proc.start()
    poll()
    root.mainloop()


if __name__ == "__main__":
    mp.set_start_method("spawn", force=True)
    main()
