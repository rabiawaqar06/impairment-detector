import threading
from collections import Counter, deque
from dataclasses import dataclass
from typing import Deque, Dict, Optional, Tuple

import cv2
import numpy as np

from utils import FACE_RISK_THRESHOLD, FaceInferenceResult, monotonic_time


RISK_EMOTIONS = {"sad", "angry", "fearful", "disgust"}


@dataclass
class _WindowAgg:
    total_samples: int = 0
    risk_samples: int = 0
    emotion_counts: Optional[Counter] = None
    blink_count: int = 0
    gaze_values: Optional[list] = None

    def __post_init__(self) -> None:
        if self.emotion_counts is None:
            self.emotion_counts = Counter()
        if self.gaze_values is None:
            self.gaze_values = []


class FaceMonitor:
    """
    CPU-friendly webcam monitor:
    - Captures frames continuously in a daemon thread.
    - Runs DeepFace emotion analysis throttled (default ~1.2Hz).
    - Tracks simple blink events using Haar eye cascade presence transitions.
    - Tracks gaze instability using optical flow on the eye region ROI.

    All methods are thread-safe; GUI should poll get_latest_frame_bgr().
    """

    def __init__(self, camera_index: int = 0, analyze_every_s: float = 0.8) -> None:
        self.camera_index = camera_index
        self.analyze_every_s = float(analyze_every_s)

        self._cap: Optional[cv2.VideoCapture] = None
        self._thread: Optional[threading.Thread] = None
        self._stop = threading.Event()

        self._lock = threading.Lock()
        self._latest_frame_bgr: Optional[np.ndarray] = None
        self._latest_emotion: str = "unknown"
        self._webcam_ok = False
        self._last_analyze_t = 0.0

        self._face_cascade = cv2.CascadeClassifier(
            cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
        )
        self._eye_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_eye.xml")

        self._eyes_present = True
        self._eyes_missing_frames = 0
        self._eye_roi_prev_gray: Optional[np.ndarray] = None

        self._active_window = False
        self._win = _WindowAgg()

        self._recent_gaze: Deque[float] = deque(maxlen=60)

    def start(self) -> None:
        if self._thread and self._thread.is_alive():
            return
        self._stop.clear()
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()
        if self._thread:
            self._thread.join(timeout=1.0)
        if self._cap is not None:
            try:
                self._cap.release()
            except Exception:
                pass

    def webcam_available(self) -> bool:
        with self._lock:
            return bool(self._webcam_ok)

    def get_latest_frame_bgr(self) -> Optional[np.ndarray]:
        with self._lock:
            if self._latest_frame_bgr is None:
                return None
            return self._latest_frame_bgr.copy()

    def get_latest_emotion(self) -> str:
        with self._lock:
            return str(self._latest_emotion)

    def begin_window(self) -> None:
        with self._lock:
            self._active_window = True
            self._win = _WindowAgg()

    def end_window(self) -> _WindowAgg:
        with self._lock:
            self._active_window = False
            return self._win

    def aggregate_windows(
        self, windows: Tuple[_WindowAgg, ...]
    ) -> FaceInferenceResult:
        total = 0
        risk = 0
        counts = Counter()
        blinks = 0
        gaze_vals: list = []

        for w in windows:
            total += int(w.total_samples)
            risk += int(w.risk_samples)
            counts.update(w.emotion_counts or {})
            blinks += int(w.blink_count)
            if w.gaze_values:
                gaze_vals.extend(list(w.gaze_values))

        dominant = "unknown"
        if counts:
            dominant = counts.most_common(1)[0][0]

        emotion_ratio = float(risk / total) if total > 0 else 0.0

        duration_s = float(total) * self.analyze_every_s if total > 0 else 0.0
        blink_rate = (blinks / (duration_s / 60.0)) if duration_s > 1e-6 else 0.0
        blink_score = self._blink_rate_to_score(blink_rate)

        gaze_mean = float(np.mean(gaze_vals)) if gaze_vals else 0.0
        gaze_score = self._gaze_instability_to_score(gaze_mean)

        combined = 0.7 * emotion_ratio + 0.2 * blink_score + 0.1 * gaze_score
        face_flag = 1 if combined >= FACE_RISK_THRESHOLD else 0

        return FaceInferenceResult(
            dominant_emotion=dominant,
            emotion_risk_ratio=float(emotion_ratio),
            blink_score=float(blink_score),
            gaze_score=float(gaze_score),
            face_flag=int(face_flag),
        )

    def _blink_rate_to_score(self, blink_rate_per_min: float) -> float:
        """
        Normal blink rate ~15-20/min. Impaired signal: <8 or >30.
        Map to 0..1 risk score.
        """
        br = float(blink_rate_per_min)
        if br <= 0:
            return 0.0
        if br < 8.0:
            return float(min(1.0, (8.0 - br) / 8.0))
        if br > 30.0:
            return float(min(1.0, (br - 30.0) / 30.0))
        return 0.0

    def _gaze_instability_to_score(self, mean_flow_mag: float) -> float:
        """
        Optical flow magnitude heuristic. Typical stable eyes yield low magnitudes.
        """
        m = float(mean_flow_mag)
        lo, hi = 0.3, 2.0
        if m <= lo:
            return 0.0
        if m >= hi:
            return 1.0
        return float((m - lo) / (hi - lo))

    def _run(self) -> None:
        try:
            cap = cv2.VideoCapture(self.camera_index)
            cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
            cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
            self._cap = cap
        except Exception:
            self._cap = None

        with self._lock:
            self._webcam_ok = bool(self._cap is not None and self._cap.isOpened())

        while not self._stop.is_set():
            if self._cap is None or not self._cap.isOpened():
                with self._lock:
                    self._webcam_ok = False
                cv2.waitKey(30)
                continue

            ok, frame = self._cap.read()
            if not ok or frame is None:
                with self._lock:
                    self._webcam_ok = False
                cv2.waitKey(30)
                continue

            with self._lock:
                self._webcam_ok = True
                self._latest_frame_bgr = frame

            self._update_blink_and_gaze(frame)
            self._maybe_analyze_emotion(frame)

            cv2.waitKey(1)

    def _update_blink_and_gaze(self, frame_bgr: np.ndarray) -> None:
        gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)
        faces = self._face_cascade.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=5)
        if len(faces) == 0:
            self._eye_roi_prev_gray = None
            self._eyes_present = True
            self._eyes_missing_frames = 0
            return

        x, y, w, h = faces[0]
        face_gray = gray[y : y + h, x : x + w]
        eyes = self._eye_cascade.detectMultiScale(face_gray, scaleFactor=1.1, minNeighbors=5)
        eyes_present = len(eyes) > 0

        if eyes_present:
            ex, ey, ew, eh = eyes[0]
            eye_roi = face_gray[ey : ey + eh, ex : ex + ew]
        else:
            eye_roi = None

        if self._eyes_present and (not eyes_present):
            self._eyes_missing_frames += 1
        elif (not self._eyes_present) and eyes_present:
            if 1 <= self._eyes_missing_frames <= 6:
                with self._lock:
                    if self._active_window:
                        self._win.blink_count += 1
            self._eyes_missing_frames = 0
        else:
            if eyes_present:
                self._eyes_missing_frames = 0

        self._eyes_present = eyes_present

        if eye_roi is not None:
            eye_roi = cv2.GaussianBlur(eye_roi, (5, 5), 0)
            if self._eye_roi_prev_gray is not None and self._eye_roi_prev_gray.shape == eye_roi.shape:
                flow = cv2.calcOpticalFlowFarneback(
                    self._eye_roi_prev_gray,
                    eye_roi,
                    None,
                    0.5,
                    3,
                    15,
                    3,
                    5,
                    1.2,
                    0,
                )
                mag = np.sqrt(flow[..., 0] ** 2 + flow[..., 1] ** 2)
                val = float(np.mean(mag))
                self._recent_gaze.append(val)
                with self._lock:
                    if self._active_window:
                        self._win.gaze_values.append(val)
            self._eye_roi_prev_gray = eye_roi
        else:
            self._eye_roi_prev_gray = None

    def _maybe_analyze_emotion(self, frame_bgr: np.ndarray) -> None:
        now = monotonic_time()
        if (now - self._last_analyze_t) < self.analyze_every_s:
            return
        self._last_analyze_t = now

        try:
            from deepface import DeepFace

            rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
            result = DeepFace.analyze(
                img_path=rgb,
                actions=["emotion"],
                detector_backend="opencv",
                enforce_detection=False,
                silent=True,
            )

            if isinstance(result, list) and result:
                result = result[0]
            emotion = "unknown"
            if isinstance(result, dict):
                dom = result.get("dominant_emotion")
                if isinstance(dom, str) and dom:
                    emotion = dom.lower()
            with self._lock:
                self._latest_emotion = emotion
                if self._active_window:
                    self._win.total_samples += 1
                    self._win.emotion_counts[emotion] += 1
                    if emotion in RISK_EMOTIONS:
                        self._win.risk_samples += 1
        except Exception:
            return

