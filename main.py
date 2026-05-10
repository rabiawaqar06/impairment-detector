import os
import threading
import time
import tkinter as tk
import tkinter.font as tkfont
from tkinter import ttk
from typing import Callable, List, Optional, Tuple

import cv2
import joblib
import numpy as np
from PIL import Image, ImageTk

from audio_module import AudioRiskModel, record_audio
from face_module import FaceMonitor
from train_audio_model import train_and_save
ACCENT = "#6366F1"  # Indigo-600
BG = "#020617"      # Slate-950
TEXT = "#F8FAFC"    # Slate-50

# UI helper colors
SURFACE = "#0F172A"   # Slate-900
SURFACE_2 = "#1E293B"  # Slate-800
MUTED = "#94A3B8"     # Slate-400
SUCCESS = "#10B981"   # Emerald-500
WARNING = "#F59E0B"   # Amber-500
DANGER = "#EF4444"    # Red-500


MODEL_PATH = "models/audio_classifier.joblib"
SCALER_PATH = "models/scaler.joblib"
META_PATH = "models/audio_meta.joblib"


def _platform_font_candidates() -> List[str]:
    return [
        "Segoe UI",
        "Inter",
        "SF Pro Text",
        "Helvetica Neue",
        "Ubuntu",
        "DejaVu Sans",
        "Helvetica",
        "Arial",
    ]


def _pick_font(root: tk.Tk) -> str:
    families = set(tkfont.families(root))
    for f in _platform_font_candidates():
        if f in families:
            return f
    return "TkDefaultFont"


def _hex_to_rgb(h: str) -> Tuple[int, int, int]:
    h = h.lstrip("#")
    return int(h[0:2], 16), int(h[2:4], 16), int(h[4:6], 16)


def _rgb_to_hex(rgb: Tuple[int, int, int]) -> str:
    return "#{:02x}{:02x}{:02x}".format(*rgb)


def _blend(a: str, b: str, t: float) -> str:
    ar, ag, ab = _hex_to_rgb(a)
    br, bg, bb = _hex_to_rgb(b)
    t = max(0.0, min(1.0, float(t)))
    return _rgb_to_hex(
        (
            int(ar + (br - ar) * t),
            int(ag + (bg - ag) * t),
            int(ab + (bb - ab) * t),
        )
    )


class App(tk.Tk):
    def __init__(self) -> None:
        super().__init__()
        self.title("Behavioral Analysis System — Multi-Sensor AI Prototype")
        self.configure(bg=BG)
        self.geometry("980x640")
        self.minsize(980, 640)

        style = ttk.Style(self)
        try:
            style.theme_use("clam")
        except Exception:
            pass

        self.ui_font = _pick_font(self)
        self.font_h1 = (self.ui_font, 24, "bold")
        self.font_h2 = (self.ui_font, 16, "bold")
        self.font_body = (self.ui_font, 12)
        self.font_body_bold = (self.ui_font, 12, "bold")
        self.font_mono = ("DejaVu Sans Mono", 11)

        style.configure("TFrame", background=BG)
        style.configure("Surface.TFrame", background=SURFACE)
        style.configure("Surface2.TFrame", background=SURFACE_2)

        style.configure("TLabel", background=BG,
                        foreground=TEXT, font=self.font_body)
        style.configure("Muted.TLabel", background=BG,
                        foreground=MUTED, font=self.font_body)
        style.configure("H1.TLabel", background=BG,
                        foreground=TEXT, font=self.font_h1)
        style.configure("H2.TLabel", background=BG,
                        foreground=TEXT, font=self.font_h2)

        style.configure("Card.TLabel", background=SURFACE,
                        foreground=TEXT, font=self.font_body)
        style.configure("CardMuted.TLabel", background=SURFACE,
                        foreground=MUTED, font=self.font_body)
        style.configure("CardTitle.TLabel", background=SURFACE,
                        foreground=TEXT, font=self.font_h2)

        style.configure("TButton", padding=10)
        style.configure(
            "Primary.TButton",
            background=ACCENT,
            foreground="white",
            padding=(20, 12),
            font=self.font_body_bold,
            borderwidth=0,
        )
        style.map(
            "Primary.TButton",
            background=[("active", _blend(ACCENT, "#FFFFFF", 0.15)),
                        ("disabled", SURFACE_2)],
            foreground=[("disabled", MUTED)],
        )

        style.configure(
            "Secondary.TButton",
            background=SURFACE_2,
            foreground=TEXT,
            padding=(20, 12),
            font=self.font_body,
            borderwidth=0,
        )
        style.map("Secondary.TButton", background=[
                  ("active", _blend(SURFACE_2, "#FFFFFF", 0.1))])

        style.configure(
            "Risk.Horizontal.TProgressbar",
            troughcolor=SURFACE_2,
            background=ACCENT,
            thickness=12,
            bordercolor=SURFACE_2,
            lightcolor=ACCENT,
            darkcolor=ACCENT,
        )

        self.container = ttk.Frame(self)
        self.container.pack(fill="both", expand=True)

        self.face_monitor = FaceMonitor()
        self.face_monitor.start()

        self.frames = {}
        for F in (WelcomeScreen, QuestionScreen, ProcessingScreen, ResultScreen):
            frame = F(parent=self.container, app=self)
            self.frames[F.__name__] = frame
            frame.grid(row=0, column=0, sticky="nsew")
        self.container.grid_rowconfigure(0, weight=1)
        self.container.grid_columnconfigure(0, weight=1)

        self.audio_model: Optional[AudioRiskModel] = None
        self.model_ready = False

        self.questions = [
            "1) Please describe your day in one minute.",
            "2) Tell a short story about a recent event.",
            "3) Count backwards from 100 by 7s.",
            "4) Describe how you feel right now.",
        ]

        self.recordings: List[np.ndarray] = []
        self.face_windows: List[object] = []

        self.show("WelcomeScreen")
        self.after(150, self._start_training_thread)

    def show(self, name: str) -> None:
        frame = self.frames[name]
        frame.tkraise()
        frame.on_show()

    def _start_training_thread(self) -> None:
        t = threading.Thread(target=self._auto_train_and_verify, daemon=True)
        t.start()

    def _set_status(self, msg: str) -> None:
        welcome: WelcomeScreen = self.frames["WelcomeScreen"]
        self.after(0, lambda: welcome.set_status(msg))

    def _enable_start(self, enabled: bool) -> None:
        welcome: WelcomeScreen = self.frames["WelcomeScreen"]
        self.after(0, lambda: welcome.set_start_enabled(enabled))

    def _auto_train_and_verify(self) -> None:
        ensure_dir("models")
        self._set_status("Scanning dataset...")

        def progress(msg: str) -> None:
            self._set_status(msg)

        def _load_models() -> None:
            self.audio_model = AudioRiskModel(
                MODEL_PATH, SCALER_PATH, META_PATH)

        def _trained_files_exist() -> bool:
            return os.path.exists(MODEL_PATH) and os.path.exists(SCALER_PATH)

        def _delete_models() -> None:
            for p in (MODEL_PATH, SCALER_PATH, META_PATH):
                if os.path.exists(p):
                    try:
                        os.remove(p)
                    except Exception:
                        pass

        need_train = not _trained_files_exist()
        if need_train:
            self._set_status("Training model...")
            train_and_save(progress=progress)

        self._set_status("Loading model...")
        try:
            _load_models()
        except Exception:
            _delete_models()
            self._set_status("Training model...")
            train_and_save(progress=progress)
            _load_models()

        self._set_status("Verifying pipeline...")
        ok = False
        try:
            ok = verify_pipeline(MODEL_PATH, SCALER_PATH)
        except Exception:
            ok = False

        if not ok:
            self._set_status("Verification failed. Retraining...")
            _delete_models()
            train_and_save(progress=progress)
            self._set_status("Re-verifying pipeline...")
            ok = verify_pipeline(MODEL_PATH, SCALER_PATH)

        self.model_ready = bool(ok)
        if self.model_ready:
            self._set_status("Ready")
            self._enable_start(True)
        else:
            self._set_status("FAIL — retraining required (see terminal)")
            self._enable_start(False)

    def start_session(self) -> None:
        if not self.model_ready:
            return
        self.recordings = []
        self.face_windows = []
        qs: QuestionScreen = self.frames["QuestionScreen"]
        qs.reset()
        self.show("QuestionScreen")

    def end_app(self) -> None:
        try:
            self.face_monitor.stop()
        except Exception:
            pass
        self.destroy()


class WelcomeScreen(ttk.Frame):
    def __init__(self, parent: tk.Widget, app: App) -> None:
        super().__init__(parent)
        self.app = app

        outer = ttk.Frame(self)
        outer.pack(fill="both", expand=True)
        outer.columnconfigure(0, weight=1)
        outer.rowconfigure(0, weight=1)

        card = ttk.Frame(outer, style="Surface.TFrame")
        card.grid(row=0, column=0, sticky="n", padx=24, pady=40)

        title = ttk.Label(
            card, text="Behavioral Analysis System", style="CardTitle.TLabel")
        subtitle = ttk.Label(
            card, text="Multi‑Sensor AI Prototype (educational demo)", style="CardMuted.TLabel"
        )
        title.pack(padx=28, pady=(26, 6))
        subtitle.pack(padx=28, pady=(0, 14))

        self.status_var = tk.StringVar(value="Starting...")
        self.status = ttk.Label(
            card, textvariable=self.status_var, style="CardMuted.TLabel")
        self.status.pack(padx=28, pady=(0, 18))

        self.start_btn = ttk.Button(
            card, text="Start session", style="Primary.TButton", command=self.app.start_session
        )
        self.start_btn.state(["disabled"])
        self.start_btn.pack(padx=28, pady=(0, 10), fill="x")

        exit_btn = ttk.Button(
            card, text="Exit", style="Secondary.TButton", command=self.app.end_app)
        exit_btn.pack(padx=28, pady=(0, 24), fill="x")

    def on_show(self) -> None:
        return

    def set_status(self, msg: str) -> None:
        self.status_var.set(msg)

    def set_start_enabled(self, enabled: bool) -> None:
        if enabled:
            self.start_btn.state(["!disabled"])
        else:
            self.start_btn.state(["disabled"])


class QuestionScreen(ttk.Frame):
    def __init__(self, parent: tk.Widget, app: App) -> None:
        super().__init__(parent)
        self.app = app
        self.q_idx = 0

        self.header = ttk.Label(self, text="Session", style="H2.TLabel")
        self.header.pack(pady=(20, 8))

        self.question_var = tk.StringVar(value="")
        self.question_lbl = ttk.Label(
            self, textvariable=self.question_var, style="TLabel", wraplength=920)
        self.question_lbl.pack(pady=(0, 12))

        mid = ttk.Frame(self)
        mid.pack(fill="both", expand=True, padx=20, pady=10)
        mid.columnconfigure(0, weight=1)
        mid.columnconfigure(1, weight=1)

        left = ttk.Frame(mid)
        left.grid(row=0, column=0, sticky="nsew", padx=(0, 12))
        right = ttk.Frame(mid)
        right.grid(row=0, column=1, sticky="nsew", padx=(12, 0))

        webcam_card = ttk.Frame(left, style="Surface.TFrame")
        webcam_card.pack(fill="both", expand=True)
        self.webcam_canvas = tk.Label(
            webcam_card,
            bg=SURFACE,
            fg=TEXT,
            text="Webcam starting…",
            bd=0,
            highlightthickness=1,
            highlightbackground=SURFACE_2,
        )
        self.webcam_canvas.pack(fill="both", expand=True, padx=10, pady=10)

        self.emotion_var = tk.StringVar(value="Emotion: unknown")
        right_card = ttk.Frame(right, style="Surface.TFrame")
        right_card.pack(fill="both", expand=True)

        self.emotion_lbl = ttk.Label(
            right_card, textvariable=self.emotion_var, style="CardMuted.TLabel")
        self.emotion_lbl.pack(padx=16, pady=(14, 8), anchor="w")

        self.countdown_var = tk.StringVar(value="")
        self.countdown_lbl = ttk.Label(
            right_card,
            textvariable=self.countdown_var,
            background=SURFACE,
            foreground=TEXT,
            font=(self.app.ui_font, 34, "bold"),
        )
        self.countdown_lbl.pack(padx=16, pady=(10, 6), anchor="w")

        self.rec_var = tk.StringVar(value="")
        self.rec_lbl = ttk.Label(
            right_card, textvariable=self.rec_var, style="Card.TLabel")
        self.rec_lbl.pack(padx=16, pady=(0, 10), anchor="w")

        ttk.Label(right_card, text="Recording progress", style="CardMuted.TLabel").pack(
            padx=16, pady=(6, 4), anchor="w"
        )
        self.progress = ttk.Progressbar(
            right_card, mode="determinate", maximum=100, style="Risk.Horizontal.TProgressbar"
        )
        self.progress.pack(fill="x", padx=16, pady=(0, 14))

        btn_row = ttk.Frame(right_card, style="Surface.TFrame")
        btn_row.pack(fill="x", padx=16, pady=(0, 14))
        self.next_btn = ttk.Button(
            btn_row, text="Begin", style="Primary.TButton", command=self._begin_question_thread
        )
        self.next_btn.pack(side="left", fill="x", expand=True)

        self.cancel_btn = ttk.Button(
            right_card,
            text="Back to welcome",
            style="Secondary.TButton",
            command=lambda: self.app.show("WelcomeScreen"),
        )
        self.cancel_btn.pack(fill="x", padx=16, pady=(0, 16))

        self._poll_webcam()

    def on_show(self) -> None:
        self._update_question_text()

    def reset(self) -> None:
        self.q_idx = 0
        self.progress["value"] = 0
        self.countdown_var.set("")
        self.rec_var.set("")
        self.next_btn.configure(text="Begin")
        self._update_question_text()

    def _update_question_text(self) -> None:
        if self.q_idx < len(self.app.questions):
            self.question_var.set(self.app.questions[self.q_idx])
            self.header.configure(
                text=f"Question {self.q_idx + 1} of {len(self.app.questions)}")
        else:
            self.question_var.set("")

    def _poll_webcam(self) -> None:
        frame = self.app.face_monitor.get_latest_frame_bgr()
        emotion = self.app.face_monitor.get_latest_emotion()
        self.emotion_var.set(f"Emotion: {emotion}")

        if not self.app.face_monitor.webcam_available():
            self.webcam_canvas.configure(
                text="Webcam unavailable.\nContinuing without video.", image="")
        elif frame is not None:
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            rgb = cv2.resize(rgb, (440, 330))
            img = Image.fromarray(rgb)
            imgtk = ImageTk.PhotoImage(image=img)
            self.webcam_canvas.imgtk = imgtk
            self.webcam_canvas.configure(image=imgtk, text="")
        self.after(100, self._poll_webcam)

    def _begin_question_thread(self) -> None:
        self.next_btn.state(["disabled"])
        t = threading.Thread(target=self._run_one_question, daemon=True)
        t.start()

    def _run_one_question(self) -> None:
        for i in range(3, 0, -1):
            self.app.after(0, lambda v=i: self.countdown_var.set(str(v)))
            time.sleep(1.0)
        self.app.after(0, lambda: self.countdown_var.set(""))

        self.app.face_monitor.begin_window()

        duration = 7.0
        start = time.monotonic()

        def _set_rec_label(on: bool) -> None:
            self.rec_var.set("● REC" if on else "")

        self.app.after(0, lambda: _set_rec_label(True))

        audio, sr = record_audio(duration_s=duration)
        elapsed = time.monotonic() - start
        if elapsed < duration:
            time.sleep(duration - elapsed)

        self.app.after(0, lambda: _set_rec_label(False))
        win = self.app.face_monitor.end_window()

        self.app.recordings.append(audio)
        self.app.face_windows.append(win)

        self.app.after(0, lambda: self.progress.configure(
            value=((self.q_idx + 1) / 4.0) * 100.0))

        self.q_idx += 1
        if self.q_idx >= 4:
            self.app.after(0, lambda: self.app.show("ProcessingScreen"))
        else:
            self.app.after(0, self._update_question_text)
            self.app.after(0, lambda: self.next_btn.state(["!disabled"]))
            self.app.after(0, lambda: self.next_btn.configure(text="Next"))


class ProcessingScreen(ttk.Frame):
    def __init__(self, parent: tk.Widget, app: App) -> None:
        super().__init__(parent)
        self.app = app

        title = ttk.Label(self, text="Processing", style="H1.TLabel")
        title.pack(pady=(24, 10))

        self.step_var = tk.StringVar(value="[1/3] Analyzing voice patterns...")
        self.step_lbl = ttk.Label(
            self, textvariable=self.step_var, style="Muted.TLabel")
        self.step_lbl.pack(pady=(0, 14))

        self.details = tk.Text(
            self,
            height=14,
            bg=SURFACE,
            fg=TEXT,
            insertbackground=TEXT,
            relief="flat",
            highlightthickness=1,
            highlightbackground=SURFACE_2,
            font=self.app.font_mono,
        )
        self.details.pack(fill="both", expand=True, padx=24, pady=(0, 18))
        self.details.configure(state="disabled")

        self.progress = ttk.Progressbar(self, mode="indeterminate")
        self.progress.pack(fill="x", padx=24, pady=(0, 24))

    def on_show(self) -> None:
        self.progress.start(12)
        t = threading.Thread(target=self._process, daemon=True)
        t.start()

    def _append(self, msg: str) -> None:
        def _do() -> None:
            self.details.configure(state="normal")
            self.details.insert("end", msg + "\n")
            self.details.see("end")
            self.details.configure(state="disabled")

        self.app.after(0, _do)

    def _process(self) -> None:
        self.app.after(0, lambda: self.step_var.set(
            "[1/3] Analyzing voice patterns..."))
        if self.app.audio_model is None:
            self.app.audio_model = AudioRiskModel(
                MODEL_PATH, SCALER_PATH, META_PATH)
        voice_res = self.app.audio_model.predict_session(self.app.recordings)
        for i, p in enumerate(voice_res.per_response_probs):
            self._append(f"[audio] Response {i+1} risk probability: {p:.2%}")

        self.app.after(0, lambda: self.step_var.set(
            "[2/3] Analyzing facial behavior..."))
        windows = tuple(self.app.face_windows)
        face_res = self.app.face_monitor.aggregate_windows(windows)
        self._append(f"[face] Dominant emotion: {face_res.dominant_emotion}")
        self._append(
            f"[face] Emotion risk ratio: {face_res.emotion_risk_ratio:.2%}")
        self._append(f"[face] Blink score: {face_res.blink_score:.2f}")
        self._append(f"[face] Gaze score: {face_res.gaze_score:.2f}")

        self.app.after(0, lambda: self.step_var.set(
            "[3/3] Fusing sensor signals..."))
        final_flag = fuse_flags(voice_res.voice_flag, face_res.face_flag)
        conf = combined_confidence(
            voice_res.max_prob, face_res.emotion_risk_ratio)

        result: ResultScreen = self.app.frames["ResultScreen"]
        self.app.after(
            0,
            lambda: result.set_result(
                final_flag=final_flag,
                voice_res=voice_res,
                face_res=face_res,
                confidence=conf,
            ),
        )
        self.app.after(0, lambda: self.progress.stop())
        self.app.after(0, lambda: self.app.show("ResultScreen"))


class ResultScreen(ttk.Frame):
    def __init__(self, parent: tk.Widget, app: App) -> None:
        super().__init__(parent)
        self.app = app

        self.title_var = tk.StringVar(value="")
        self.title = ttk.Label(
            self, textvariable=self.title_var, style="H1.TLabel")
        self.title.pack(pady=(22, 8))

        self.sub_var = tk.StringVar(value="")
        self.sub = ttk.Label(
            self, textvariable=self.sub_var, style="Muted.TLabel")
        self.sub.pack(pady=(0, 10))

        score_card = ttk.Frame(self, style="Surface.TFrame")
        score_card.pack(fill="x", padx=24, pady=(0, 12))
        score_card.columnconfigure(0, weight=1)

        self.voice_bar = ttk.Progressbar(
            score_card, maximum=100, style="Risk.Horizontal.TProgressbar")
        self.face_bar = ttk.Progressbar(
            score_card, maximum=100, style="Risk.Horizontal.TProgressbar")
        self.fuse_bar = ttk.Progressbar(
            score_card, maximum=100, style="Risk.Horizontal.TProgressbar")

        ttk.Label(score_card, text="Voice risk (max)", style="CardMuted.TLabel").grid(
            row=0, column=0, sticky="w", padx=14, pady=(14, 6)
        )
        self.voice_bar.grid(row=1, column=0, sticky="ew",
                            padx=14, pady=(0, 10))

        ttk.Label(score_card, text="Face risk (ratio)", style="CardMuted.TLabel").grid(
            row=2, column=0, sticky="w", padx=14, pady=(0, 6)
        )
        self.face_bar.grid(row=3, column=0, sticky="ew", padx=14, pady=(0, 10))

        ttk.Label(score_card, text="Combined confidence", style="CardMuted.TLabel").grid(
            row=4, column=0, sticky="w", padx=14, pady=(0, 6)
        )
        self.fuse_bar.grid(row=5, column=0, sticky="ew", padx=14, pady=(0, 14))

        self.details = tk.Text(
            self,
            height=12,
            bg=SURFACE,
            fg=TEXT,
            insertbackground=TEXT,
            relief="flat",
            highlightthickness=1,
            highlightbackground=SURFACE_2,
            font=self.app.font_mono,
        )
        self.details.pack(fill="both", expand=True, padx=24, pady=(0, 18))
        self.details.configure(state="disabled")

        btns = ttk.Frame(self)
        btns.pack(pady=(0, 22))

        new_btn = ttk.Button(btns, text="New session",
                             style="Primary.TButton", command=self.app.start_session)
        new_btn.grid(row=0, column=0, padx=10)
        exit_btn = ttk.Button(
            btns, text="Exit", style="Secondary.TButton", command=self.app.end_app)
        exit_btn.grid(row=0, column=1, padx=10)

    def on_show(self) -> None:
        return

    def _set_details(self, lines: List[str]) -> None:
        self.details.configure(state="normal")
        self.details.delete("1.0", "end")
        self.details.insert("end", "\n".join(lines) + "\n")
        self.details.configure(state="disabled")

    def set_result(self, final_flag: int, voice_res, face_res, confidence: float) -> None:
        if final_flag == 0:
            self.title_var.set("SYSTEM: CLEAR")
            self.title.configure(foreground=SUCCESS)
        else:
            self.title_var.set("SYSTEM: AT RISK")
            self.title.configure(foreground=DANGER)

        self.sub_var.set(
            f"FUSION ANALYSIS COMPLETE  •  CONFIDENCE: {confidence:.2%}")
        self.voice_bar["value"] = float(voice_res.max_prob) * 100.0
        self.face_bar["value"] = float(face_res.emotion_risk_ratio) * 100.0
        self.fuse_bar["value"] = float(confidence) * 100.0

        lines = []
        lines.append("VOICE")
        lines.append(f"  flag: {voice_res.voice_flag}")
        lines.append(f"  max risk probability: {voice_res.max_prob:.2%}")
        lines.append(f"  classifier: {voice_res.classifier_name}")
        lines.append("")
        lines.append("FACE")
        lines.append(f"  flag: {face_res.face_flag}")
        lines.append(f"  dominant emotion: {face_res.dominant_emotion}")
        lines.append(f"  risk ratio: {face_res.emotion_risk_ratio:.2%}")
        lines.append(f"  blink score: {face_res.blink_score:.2f}")
        lines.append(f"  gaze score: {face_res.gaze_score:.2f}")
        self._set_details(lines)


def main() -> None:
    app = App()
    app.mainloop()


if __name__ == "__main__":
    main()
