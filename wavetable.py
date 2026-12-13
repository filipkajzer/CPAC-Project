import math
import threading
import tkinter as tk
import numpy as np
import sounddevice as sd


SAMPLE_RATE = 44100
TABLE_SIZE = 2048
NUM_FRAMES = 32


def build_sine_to_square_table(
    num_frames: int = NUM_FRAMES, table_size: int = TABLE_SIZE
) -> np.ndarray:
    """Create frames morphing from pure sine (0.0) to odd-harmonic square-like wave (1.0)."""
    phase = np.linspace(0.0, 2.0 * np.pi, table_size, endpoint=False)
    max_odd = 63
    frames = np.zeros((num_frames, table_size), dtype=np.float64)

    for f_idx in range(num_frames):
        morph = f_idx / max(1, num_frames - 1)
        wave_frame = np.sin(phase)

        for h in range(3, max_odd + 1, 2):
            wave_frame += morph * (1.0 / h) * np.sin(h * phase)

        peak = np.max(np.abs(wave_frame))
        if peak > 1e-9:
            wave_frame /= peak
        frames[f_idx] = wave_frame

    return frames


def sample_wavetable_frame(
    frames: np.ndarray, morph_norm: float, display_points: int = 256
) -> np.ndarray:
    """Interpolate a single cycle of length display_points at morph_norm in [0.0, 1.0]."""
    num_frames, table_size = frames.shape
    t_norm = np.linspace(0.0, 1.0, display_points, endpoint=False)
    t_idx = t_norm * table_size
    t0 = np.floor(t_idx).astype(np.int64) % table_size
    t1 = (t0 + 1) % table_size
    t_frac = t_idx - np.floor(t_idx)

    m_pos = float(np.clip(morph_norm, 0.0, 1.0)) * (num_frames - 1)
    f0 = int(min(math.floor(m_pos), num_frames - 1))
    f1 = int(min(f0 + 1, num_frames - 1))
    f_frac = m_pos - f0

    s00 = frames[f0, t0]
    s01 = frames[f0, t1]
    s10 = frames[f1, t0]
    s11 = frames[f1, t1]

    wave0 = s00 + t_frac * (s01 - s00)
    wave1 = s10 + t_frac * (s11 - s10)
    return wave0 + f_frac * (wave1 - wave0)


class WaveVisualizer(tk.Canvas):
    """Real-time oscilloscope view of the active morphed single-cycle waveform."""

    def __init__(self, parent, width: int = 380, height: int = 160, **kwargs):
        super().__init__(
            parent,
            width=width,
            height=height,
            bg="#0e1118",
            highlightthickness=1,
            highlightbackground="#262d3d",
            **kwargs,
        )
        self.w = width
        self.h = height
        self.pad_x = 12
        self.pad_y = 18

    def render_wave(self, wave_samples: np.ndarray, morph_val: float) -> None:
        self.delete("all")
        mid_y = self.h * 0.5
        amp_scale = (self.h * 0.5) - self.pad_y

        # Center zero-crossing axis and subtle reference lines
        self.create_line(self.pad_x, mid_y, self.w - self.pad_x, mid_y, fill="#242b3b", width=1)
        self.create_line(
            self.pad_x,
            mid_y - amp_scale,
            self.w - self.pad_x,
            mid_y - amp_scale,
            fill="#191e2b",
            dash=(3, 3),
        )
        self.create_line(
            self.pad_x,
            mid_y + amp_scale,
            self.w - self.pad_x,
            mid_y + amp_scale,
            fill="#191e2b",
            dash=(3, 3),
        )

        # Build polyline coordinates for one full cycle
        n = len(wave_samples)
        if n < 2:
            return

        span_x = self.w - 2 * self.pad_x
        coords: list[float] = []
        for i in range(n):
            x = self.pad_x + (i / (n - 1)) * span_x
            y = mid_y - float(wave_samples[i]) * amp_scale
            coords.extend((x, y))

        # Shift trace color from cyan-green (sine) toward amber-coral (square)
        r = int(round(110 + morph_val * 141))
        g = int(round(231 - morph_val * 70))
        b = int(round(183 - morph_val * 111))
        stroke_hex = f"#{r:02x}{g:02x}{b:02x}"

        self.create_line(coords, fill=stroke_hex, width=2.5, smooth=False)
        self.create_text(
            self.w - self.pad_x,
            10,
            text="1 CYCLE WAVEFORM",
            anchor="e",
            fill="#6b7280",
            font=("Helvetica", 8, "bold"),
        )


class RotaryKnob(tk.Canvas):
    """Draggable rotary knob widget mapped to [0.0, 1.0]."""

    def __init__(self, parent, value: float = 0.0, on_change=None, size: int = 140, **kwargs):
        super().__init__(parent, width=size, height=size + 28, highlightthickness=0, **kwargs)
        self.size = size
        self.cx = size / 2.0
        self.cy = size / 2.0 + 6.0
        self.radius = size * 0.36
        self.value = float(np.clip(value, 0.0, 1.0))
        self.on_change = on_change
        self._drag_start_y = 0
        self._drag_start_val = self.value

        self.bind("<ButtonPress-1>", self._on_press)
        self.bind("<B1-Motion>", self._on_drag)
        self.bind("<MouseWheel>", self._on_scroll)
        self._redraw()

    def _value_to_angle(self, val: float) -> float:
        start_deg = 225.0
        end_deg = -45.0
        return math.radians(start_deg + val * (end_deg - start_deg))

    def _redraw(self) -> None:
        self.delete("all")
        r = self.radius

        self.create_oval(
            self.cx - r,
            self.cy - r,
            self.cx + r,
            self.cy + r,
            fill="#242936",
            outline="#49536b",
            width=2,
        )

        ang = self._value_to_angle(self.value)
        px = self.cx + (r - 6) * math.cos(ang)
        py = self.cy - (r - 6) * math.sin(ang)
        self.create_line(self.cx, self.cy, px, py, fill="#6ee7b7", width=3, capstyle=tk.ROUND)

        pct = int(round(self.value * 100))
        self.create_text(
            self.cx,
            self.size + 14,
            text=f"Sine {100 - pct}%  /  Square {pct}%",
            fill="#e5e7eb",
            font=("Helvetica", 11, "bold"),
        )

    def _set_value(self, new_val: float) -> None:
        clamped = float(np.clip(new_val, 0.0, 1.0))
        if abs(clamped - self.value) > 1e-6:
            self.value = clamped
            self._redraw()
            if self.on_change is not None:
                self.on_change(self.value)

    def _on_press(self, event) -> None:
        self._drag_start_y = event.y
        self._drag_start_val = self.value

    def _on_drag(self, event) -> None:
        delta_y = self._drag_start_y - event.y
        self._set_value(self._drag_start_val + delta_y / 140.0)

    def _on_scroll(self, event) -> None:
        step = 0.03 if event.delta > 0 else -0.03
        self._set_value(self.value + step)


class RealtimeWavetableApp:
    def __init__(self, root: tk.Tk):
        self.root = root
        self.root.title("Real-Time Wavetable: Sine -> Square")
        self.root.configure(bg="#141720")

        self.frames = build_sine_to_square_table()
        self.lock = threading.Lock()
        self.target_morph = 0.0
        self.smoothed_morph = 0.0
        self.freq_hz = 220.0
        self.gain = 0.25
        self.active = True
        self.phase = 0.0

        tk.Label(
            root,
            text="WAVETABLE MORPH",
            bg="#141720",
            fg="#9ca3af",
            font=("Helvetica", 10, "bold"),
        ).pack(pady=(16, 2))

        self.visualizer = WaveVisualizer(root, width=380, height=160)
        self.visualizer.pack(padx=24, pady=(6, 10))

        self.knob = RotaryKnob(root, value=0.0, on_change=self._on_knob_change, bg="#141720")
        self.knob.pack(padx=28, pady=4)

        freq_frame = tk.Frame(root, bg="#141720")
        freq_frame.pack(pady=(6, 16))
        tk.Label(
            freq_frame,
            text="Pitch (Hz):",
            bg="#141720",
            fg="#d1d5db",
            font=("Helvetica", 10),
        ).pack(side=tk.LEFT, padx=(0, 6))
        self.freq_slider = tk.Scale(
            freq_frame,
            from_=80,
            to=880,
            orient=tk.HORIZONTAL,
            bg="#141720",
            fg="#e5e7eb",
            highlightthickness=0,
            troughcolor="#242936",
            command=self._on_freq_change,
        )
        self.freq_slider.set(220)
        self.freq_slider.pack(side=tk.LEFT)

        self.stream = sd.OutputStream(
            samplerate=SAMPLE_RATE,
            channels=1,
            dtype="float32",
            blocksize=256,
            callback=self._audio_callback,
        )
        self.stream.start()
        self.root.protocol("WM_DELETE_WINDOW", self._on_close)
        self._schedule_viz_tick()

    def _on_knob_change(self, val: float) -> None:
        with self.lock:
            self.target_morph = val

    def _on_freq_change(self, val_str: str) -> None:
        with self.lock:
            self.freq_hz = float(val_str)

    def _schedule_viz_tick(self) -> None:
        if not self.active:
            return
        with self.lock:
            current_m = self.smoothed_morph
        wave_slice = sample_wavetable_frame(self.frames, current_m, display_points=256)
        self.visualizer.render_wave(wave_slice, current_m)
        self.root.after(16, self._schedule_viz_tick)

    def _audio_callback(self, outdata: np.ndarray, frames_count: int, time_info, status) -> None:
        with self.lock:
            target = self.target_morph
            freq = self.freq_hz
            gain = self.gain
            playing = self.active

        if not playing:
            outdata.fill(0.0)
            return

        alpha = 1.0 - math.exp(-1.0 / (0.015 * SAMPLE_RATE))
        morph_arr = np.empty(frames_count, dtype=np.float64)
        m = self.smoothed_morph
        for i in range(frames_count):
            m += alpha * (target - m)
            morph_arr[i] = m

        with self.lock:
            self.smoothed_morph = m

        phase_inc = freq / SAMPLE_RATE
        phases = (self.phase + np.arange(frames_count, dtype=np.float64) * phase_inc) % 1.0
        self.phase = float((self.phase + frames_count * phase_inc) % 1.0)

        t_idx = phases * TABLE_SIZE
        t0 = np.floor(t_idx).astype(np.int64) % TABLE_SIZE
        t1 = (t0 + 1) % TABLE_SIZE
        t_frac = t_idx - np.floor(t_idx)

        m_pos = np.clip(morph_arr * (NUM_FRAMES - 1), 0.0, NUM_FRAMES - 1.0 - 1e-9)
        f0 = np.floor(m_pos).astype(np.int64)
        f1 = np.minimum(f0 + 1, NUM_FRAMES - 1)
        f_frac = m_pos - f0

        s00 = self.frames[f0, t0]
        s01 = self.frames[f0, t1]
        s10 = self.frames[f1, t0]
        s11 = self.frames[f1, t1]

        frame0 = s00 + t_frac * (s01 - s00)
        frame1 = s10 + t_frac * (s11 - s10)
        samples = (frame0 + f_frac * (frame1 - frame0)) * gain

        outdata[:, 0] = samples.astype(np.float32)

    def _on_close(self) -> None:
        with self.lock:
            self.active = False
        self.stream.stop()
        self.stream.close()
        self.root.destroy()


def main() -> None:
    root = tk.Tk()
    app = RealtimeWavetableApp(root)
    root.mainloop()


if __name__ == "__main__":
    main()