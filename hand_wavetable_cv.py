"""
Hand + voice controlled wavetable demo, NO mediapipe (OpenCV only, like Lab 4).

  Hand openness   -> waveform  (closed = sine, open = square)
  Hand left/right -> pitch
  Voice brightness-> waveform  (round "boba/ooo" = sine, sharp "kiki/eee" = square)

Who steers the SHAPE is chosen with the "m" key (works in both windows):
  auto  : the hand has priority; when no hand is in the box, the voice steers
  hand  : only the hand steers the shape
  voice : only the voice steers the shape (the hand still controls the pitch)
When the chosen source is silent / absent, the last shape is kept.

Needs wavetable.py in the same folder.
Install:  pip install opencv-python sounddevice numpy python-osc

How the hand is read: background subtraction inside the green box, take the largest
blob, and measure how much of its convex hull it fills ("solidity").
How the voice is read: the spectral centroid (the "centre of mass" of the spectrum,
i.e. how bright the sound is) of the microphone signal, mapped on a log scale.
USE HEADPHONES, otherwise the microphone hears the synth itself.

Two processes (Tkinter and OpenCV windows never share a process, which avoids
crashes on macOS):
  - main process:    wavetable.py GUI + audio + microphone analysis
  - tracker process: webcam + OpenCV windows

Keys in the "Hand tracker" window:
    b = re-capture background (box must be EMPTY, no hand, no arm)
    c = calibrate "closed" (hold a fist in the box, press c)
    o = calibrate "open"   (hold an open, spread hand in the box, press o)
    m = switch mode: auto / hand / voice
    q = quit
Keys in the Tk (wavetable) window:
    m = switch mode
    l = voice calibration, LOW : say "boba" (or "ooo"), then press l
    h = voice calibration, HIGH: say "kiki" (or "eee"), then press h
    [ / ] = lower / raise the microphone gate (ignore sounds quieter than this)
"""
import multiprocessing as mp
import time

# Optional: send the morph value (0 = sine, 1 = square) and pitch to Processing over OSC.
# pip install python-osc
try:
    from pythonosc import udp_client
except ImportError:
    udp_client = None
OSC_IP, OSC_PORT = "127.0.0.1", 12000

# Pitch range in Hz (same as the slider in wavetable.py). Hand on the left = low, right = high.
PITCH_MIN, PITCH_MAX = 80.0, 880.0

# Region of interest (x1, y1, x2, y2) on a frame resized to width 640
ROI = (330, 40, 620, 330)
MIN_AREA = 2500       # ignore blobs smaller than this (noise)
THRESHOLD = 25        # background difference threshold
BG_FRAMES = 30        # frames used to learn the background at start / on 'b'

MODES = ["auto", "hand", "voice"]
HAND_TIMEOUT = 0.5    # seconds without a valid hand blob before the hand counts as "absent"

# Voice
VOICE_SR = 44100
VOICE_BLOCK = 1024        # about 23 ms per analysis block
VOICE_LO_HZ = 700.0       # centroid at or below this -> sine   (recalibrate with the l key)
VOICE_HI_HZ = 3000.0      # centroid at or above this -> square (recalibrate with the h key)
VOICE_GATE = 0.015        # RMS level below which the microphone is ignored
VOICE_HOLD = 0.3          # seconds the voice counts as "present" after the last loud block


class VoiceMorph:
    """Reads the microphone and turns the spectral centroid into a 0..1 morph value."""

    def __init__(self, open_stream=True):
        import numpy as np

        self.np = np
        self.lo_hz = VOICE_LO_HZ
        self.hi_hz = VOICE_HI_HZ
        self.gate = VOICE_GATE
        self.centroid = 0.0       # smoothed centroid of the last voiced sound, Hz
        self.rms = 0.0
        self.last_voiced = 0.0
        self.window = np.hanning(VOICE_BLOCK)
        self.freqs = np.fft.rfftfreq(VOICE_BLOCK, 1.0 / VOICE_SR)
        self.band = (self.freqs >= 100.0) & (self.freqs <= 8000.0)
        self.stream = None
        if open_stream:
            try:
                import sounddevice as sd

                self.stream = sd.InputStream(
                    samplerate=VOICE_SR, channels=1, dtype="float32",
                    blocksize=VOICE_BLOCK, callback=self._callback,
                )
                self.stream.start()
            except Exception as e:  # no mic, or permission denied
                print("Voice control disabled, could not open the microphone:", e)
                self.stream = None

    def _callback(self, indata, frames, time_info, status):
        np = self.np
        x = indata[:, 0].astype(np.float64)
        self.rms = float(np.sqrt(np.mean(x * x)))
        if self.rms < self.gate or len(x) != VOICE_BLOCK:
            return
        s = np.abs(np.fft.rfft(x * self.window))[self.band]
        total = float(s.sum())
        if total < 1e-9:
            return
        c = float((self.freqs[self.band] * s).sum() / total)
        self.centroid = c if self.centroid <= 0 else self.centroid + 0.3 * (c - self.centroid)
        self.last_voiced = time.time()

    def voiced(self):
        return time.time() - self.last_voiced < VOICE_HOLD

    def morph(self):
        if self.centroid <= 0:
            return 0.0
        np = self.np
        lo, hi = np.log(self.lo_hz), np.log(self.hi_hz)
        return float(np.clip((np.log(self.centroid) - lo) / (hi - lo), 0.0, 1.0))

    def calibrate_low(self):
        if self.centroid > 0:
            self.lo_hz = self.centroid
            self.hi_hz = max(self.hi_hz, self.lo_hz * 1.3)

    def calibrate_high(self):
        if self.centroid > 0:
            self.hi_hz = self.centroid
            self.lo_hz = min(self.lo_hz, self.hi_hz / 1.3)

    def change_gate(self, factor):
        self.gate = min(max(self.gate * factor, 0.002), 0.5)

    def close(self):
        if self.stream is not None:
            try:
                self.stream.stop()
                self.stream.close()
            except Exception:
                pass


def tracker_process(shared_value, shared_pitch, last_hand, shared_mode, stop_event):
    import cv2
    import numpy as np

    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("Could not open the webcam")
        stop_event.set()
        return

    x1, y1, x2, y2 = ROI
    bg = None
    bg_count = 0
    closed_m, open_m = 0.10, 0.30   # openness = 1 - solidity; rough defaults
    last_m, value = 0.10, 0.0
    pitch_val = 0.5
    note = "keep the box empty while the background is learned..."

    while not stop_event.is_set():
        ok, frame = cap.read()
        if not ok:
            continue
        frame = cv2.flip(frame, 1)
        scale = 640.0 / frame.shape[1]
        frame = cv2.resize(frame, (640, int(frame.shape[0] * scale)))

        roi = frame[y1:y2, x1:x2]
        gray = cv2.GaussianBlur(cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY), (7, 7), 0)

        mask_view = np.zeros_like(gray)
        if bg is None or bg_count < BG_FRAMES:
            if bg is None:
                bg = gray.astype("float")
            else:
                cv2.accumulateWeighted(gray, bg, 0.5)
            bg_count += 1
            if bg_count == BG_FRAMES:
                note = "c = closed  o = open  b = background  m = mode  q = quit"
        else:
            diff = cv2.absdiff(bg.astype("uint8"), gray)
            mask = cv2.threshold(diff, THRESHOLD, 255, cv2.THRESH_BINARY)[1]
            mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
            mask_view = mask
            cnts, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            if cnts:
                c = max(cnts, key=cv2.contourArea)
                area = cv2.contourArea(c)
                if area > MIN_AREA:
                    hull = cv2.convexHull(c)
                    hull_area = cv2.contourArea(hull) + 1e-6
                    last_m = float(1.0 - area / hull_area)  # 0 = solid fist, bigger = spread fingers
                    span = max(open_m - closed_m, 1e-3)
                    target = float(np.clip((last_m - closed_m) / span, 0.0, 1.0))
                    value += 0.3 * (target - value)
                    shared_value.value = value
                    last_hand.value = time.time()   # tells the main process a hand is present

                    # horizontal position of the hand's centre -> pitch (0 = left, 1 = right)
                    M = cv2.moments(c)
                    if M["m00"] > 0:
                        cx = M["m10"] / M["m00"] / (x2 - x1)          # 0..1 inside the box
                        tx = float(np.clip((cx - 0.2) / 0.6, 0.0, 1.0))  # ignore the outer 20% each side
                        pitch_val += 0.3 * (tx - pitch_val)
                        shared_pitch.value = pitch_val
                    cv2.drawContours(frame, [c + (x1, y1)], -1, (0, 0, 255), 2)
                    cv2.drawContours(frame, [hull + (x1, y1)], -1, (110, 231, 183), 1)
            # no valid hand: the last value is kept

        cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
        mode_name = MODES[int(shared_mode.value) % len(MODES)]
        cv2.putText(frame, f"hand {value:.2f}  pitch {pitch_val:.2f}  mode: {mode_name}",
                    (10, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (255, 255, 255), 2)
        cv2.putText(frame, note, (10, frame.shape[0] - 12), cv2.FONT_HERSHEY_SIMPLEX,
                    0.5, (220, 220, 220), 1)
        cv2.imshow("Hand tracker", frame)
        cv2.imshow("Mask", mask_view)

        key = cv2.waitKey(1) & 0xFF
        if key == ord("q"):
            stop_event.set()
        elif key == ord("m"):
            shared_mode.value = (int(shared_mode.value) + 1) % len(MODES)
        elif key == ord("b"):
            bg, bg_count = None, 0
            note = "keep the box empty while the background is learned..."
        elif key == ord("c"):
            closed_m = last_m
            note = f"closed={closed_m:.2f}  open={open_m:.2f}"
        elif key == ord("o"):
            open_m = last_m
            note = f"closed={closed_m:.2f}  open={open_m:.2f}"
        if open_m - closed_m < 0.05 and bg_count >= BG_FRAMES:
            note = "calibration too close: redo c (fist) and o (open hand)"

    cap.release()
    cv2.destroyAllWindows()


def main():
    import tkinter as tk
    from wavetable import RealtimeWavetableApp

    shared_value = mp.Value("d", 0.0)    # morph from the hand
    shared_pitch = mp.Value("d", 0.5)
    last_hand = mp.Value("d", 0.0)       # time of the last valid hand detection
    shared_mode = mp.Value("i", 0)       # index into MODES
    stop_event = mp.Event()
    osc_client = udp_client.SimpleUDPClient(OSC_IP, OSC_PORT) if udp_client else None
    if osc_client is None:
        print("python-osc not installed: no OSC output (pip install python-osc)")
    proc = mp.Process(
        target=tracker_process,
        args=(shared_value, shared_pitch, last_hand, shared_mode, stop_event),
        daemon=True,
    )

    root = tk.Tk()
    app = RealtimeWavetableApp(root)
    voice = VoiceMorph()

    status = tk.Label(root, text="", bg="#141720", fg="#9ca3af", font=("Helvetica", 9), justify=tk.LEFT)
    status.pack(pady=(0, 2))
    tk.Label(
        root, text="m = mode   l = voice low   h = voice high   [ ] = mic gate",
        bg="#141720", fg="#6b7280", font=("Helvetica", 8),
    ).pack(pady=(0, 10))

    root.bind("<KeyPress-m>", lambda e: setattr(shared_mode, "value", (shared_mode.value + 1) % len(MODES)))
    root.bind("<KeyPress-l>", lambda e: voice.calibrate_low())
    root.bind("<KeyPress-h>", lambda e: voice.calibrate_high())
    root.bind("<KeyPress-bracketleft>", lambda e: voice.change_gate(1 / 1.3))
    root.bind("<KeyPress-bracketright>", lambda e: voice.change_gate(1.3))

    state = {"morph": 0.0, "source": "idle"}

    def poll():
        if stop_event.is_set():
            close()
            return

        mode = MODES[int(shared_mode.value) % len(MODES)]
        hand_on = time.time() - last_hand.value < HAND_TIMEOUT
        voice_on = voice.stream is not None and voice.voiced()

        use_hand = hand_on and mode in ("auto", "hand")
        use_voice = voice_on and (mode == "voice" or (mode == "auto" and not hand_on))
        if use_hand:
            state["morph"], state["source"] = float(shared_value.value), "hand"
        elif use_voice:
            state["morph"], state["source"] = voice.morph(), "voice"
        else:
            state["source"] = "idle (last shape kept)"
        app.knob._set_value(state["morph"])

        # pitch: exponential mapping so equal hand moves give equal musical steps
        p = float(shared_pitch.value)
        app.freq_slider.set(PITCH_MIN * (PITCH_MAX / PITCH_MIN) ** p)  # moves the slider and the synth

        if osc_client is not None:
            osc_client.send_message("/morph", float(state["morph"]))
            osc_client.send_message("/pitch", p)

        status.config(
            text=f"mode: {mode}   steering: {state['source']}\n"
                 f"voice {voice.centroid:5.0f} Hz  (low {voice.lo_hz:.0f} / high {voice.hi_hz:.0f})   "
                 f"level {voice.rms:.3f}  gate {voice.gate:.3f}"
        )
        root.after(20, poll)

    def close():
        stop_event.set()
        voice.close()
        proc.join(timeout=2)
        app._on_close()

    root.protocol("WM_DELETE_WINDOW", close)
    proc.start()
    poll()
    root.mainloop()


if __name__ == "__main__":
    mp.set_start_method("spawn", force=True)
    main()
