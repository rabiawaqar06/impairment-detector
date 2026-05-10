import glob
import os
import time
from dataclasses import dataclass
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np


ACCENT = "#4F8CFF"  # professional blue accent (no teal)
BG = "#0B0F17"      # slightly deeper, cleaner dark background
TEXT = "#E6EDF3"

# UI helper colors (used by Tkinter screens)
SURFACE = "#0F172A"
SURFACE_2 = "#111C33"
MUTED = "#93A4B8"
SUCCESS = "#22C55E"
WARNING = "#F59E0B"
DANGER = "#F97316"


EMOTION_CODE_TO_NAME: Dict[str, str] = {
    "01": "neutral",
    "02": "calm",
    "03": "happy",
    "04": "sad",
    "05": "angry",
    "06": "fearful",
    "07": "disgust",
    "08": "surprised",
}

# Binary labels for educational "impairment risk" demo
EMOTION_CODE_TO_RISK: Dict[str, int] = {
    "01": 0,  # neutral
    "02": 0,  # calm
    "03": 0,  # happy
    "04": 1,  # sad
    "05": 1,  # angry
    "06": 1,  # fearful
    "07": 1,  # disgust
    "08": 0,  # surprised
}

VOICE_RISK_THRESHOLD = 0.65
FACE_RISK_THRESHOLD = 0.55

DEFAULT_SR = 22050


def find_ravdess_root() -> str:
    """
    Auto-discover the RAVDESS root directory relative to this project.

    Supports two common layouts:
    - <root>/Audio_Speech_Actor_01 .. Audio_Speech_Actor_24
    - <root>/Actor_01 .. Actor_24 (often inside Audio_Speech_Actors_01-24/)

    Returns:
        Absolute path to the directory that contains the actor folders.
    """
    base = os.path.dirname(os.path.abspath(__file__))

    def _has(pattern: str, p: str) -> Optional[str]:
        matches = glob.glob(os.path.join(p, pattern))
        if matches:
            return p
        return None

    # Try direct subfolders first (user-specified layout)
    for pat in ("Audio_Speech_Actor_*", "Actor_*"):
        hit = _has(pat, base)
        if hit:
            return hit

    # Try one level deep
    for pat in ("Audio_Speech_Actor_*", "Actor_*"):
        hits = glob.glob(os.path.join(base, "*", pat))
        if hits:
            return os.path.dirname(hits[0])

    # Try two levels deep
    for pat in ("Audio_Speech_Actor_*", "Actor_*"):
        hits = glob.glob(os.path.join(base, "**", pat), recursive=True)
        if hits:
            return os.path.dirname(hits[0])

    raise FileNotFoundError(
        "RAVDESS dataset not found. Expected folders named Audio_Speech_Actor_XX "
        "or Actor_XX under the project directory."
    )


def list_ravdess_actor_dirs(ravdess_root: Optional[str] = None) -> List[str]:
    root = ravdess_root or find_ravdess_root()

    actor_dirs = glob.glob(os.path.join(root, "Audio_Speech_Actor_*"))
    if not actor_dirs:
        actor_dirs = glob.glob(os.path.join(root, "Actor_*"))

    actor_dirs = [d for d in actor_dirs if os.path.isdir(d)]
    actor_dirs.sort()
    if not actor_dirs:
        raise FileNotFoundError(
            f"No actor folders found under {root}. Expected Audio_Speech_Actor_XX or Actor_XX."
        )
    return actor_dirs


def iter_ravdess_wavs(ravdess_root: Optional[str] = None) -> Iterable[str]:
    for actor_dir in list_ravdess_actor_dirs(ravdess_root):
        for wav in glob.glob(os.path.join(actor_dir, "*.wav")):
            yield wav


def parse_emotion_code_from_filename(wav_path: str) -> str:
    """
    RAVDESS filenames look like: 03-01-EM-01-01-01-01.wav
    where EM is the 3rd dash-separated segment.
    """
    name = os.path.basename(wav_path)
    stem, _ = os.path.splitext(name)
    parts = stem.split("-")
    if len(parts) < 3:
        raise ValueError(f"Unexpected RAVDESS filename: {name}")
    code = parts[2]
    if code not in EMOTION_CODE_TO_NAME:
        raise ValueError(f"Unknown emotion code '{code}' in filename: {name}")
    return code


def wav_to_risk_label(wav_path: str) -> int:
    code = parse_emotion_code_from_filename(wav_path)
    return EMOTION_CODE_TO_RISK[code]


def extract_features(audio: np.ndarray, sr: int = DEFAULT_SR) -> np.ndarray:
    """
    Single source of truth feature extractor used by BOTH training and inference.

    Byte-for-byte identical logic must be imported everywhere.
    """
    import librosa

    audio = np.asarray(audio, dtype=np.float32)
    if audio.ndim != 1:
        audio = np.mean(audio, axis=-1).astype(np.float32)

    # Defensive normalization (keeps features stable across devices)
    peak = float(np.max(np.abs(audio))) if audio.size else 0.0
    if peak > 0:
        audio = audio / peak

    features: List[float] = []

    # 1. MFCCs — 40 coefficients, mean + std + delta mean
    mfccs = librosa.feature.mfcc(y=audio, sr=sr, n_mfcc=40)
    delta_mfccs = librosa.feature.delta(mfccs)
    features.extend(np.mean(mfccs, axis=1).tolist())  # 40
    features.extend(np.std(mfccs, axis=1).tolist())  # 40
    features.extend(np.mean(delta_mfccs, axis=1).tolist())  # 40

    # 2. Chroma features — captures pitch class energy
    chroma = librosa.feature.chroma_stft(y=audio, sr=sr)
    features.extend(np.mean(chroma, axis=1).tolist())  # 12
    features.extend(np.std(chroma, axis=1).tolist())  # 12

    # 3. Mel spectrogram — captures timbre
    mel = librosa.feature.melspectrogram(y=audio, sr=sr, n_mels=64)
    mel_db = librosa.power_to_db(mel, ref=np.max)
    features.extend(np.mean(mel_db, axis=1).tolist())  # 64

    # 4. Spectral features
    features.append(
        float(np.mean(librosa.feature.spectral_centroid(y=audio, sr=sr))))
    features.append(
        float(np.mean(librosa.feature.spectral_bandwidth(y=audio, sr=sr))))
    features.append(
        float(np.mean(librosa.feature.spectral_rolloff(y=audio, sr=sr))))
    features.append(
        float(np.mean(librosa.feature.spectral_contrast(y=audio, sr=sr))))

    # 5. Prosodic features
    rms = librosa.feature.rms(y=audio)
    features.append(float(np.mean(rms)))
    features.append(float(np.std(rms)))
    features.append(
        float(np.mean(librosa.feature.zero_crossing_rate(y=audio))))

    # 6. Pitch (F0)
    try:
        f0, voiced_flag, _ = librosa.pyin(audio, fmin=50, fmax=400, sr=sr)
        voiced_flag = np.asarray(voiced_flag, dtype=np.float32)
        if np.any(voiced_flag == 1):
            f0_clean = np.asarray(f0, dtype=np.float32)[voiced_flag == 1]
        else:
            f0_clean = np.asarray([0.0], dtype=np.float32)
        features.append(float(np.mean(f0_clean)) if f0_clean.size else 0.0)
        features.append(float(np.std(f0_clean)) if f0_clean.size else 0.0)
        features.append(float(np.sum(voiced_flag)) /
                        float(max(len(voiced_flag), 1)))
    except Exception:
        # Robust fallback if pyin fails (can happen on silence)
        features.extend([0.0, 0.0, 0.0])

    return np.asarray(features, dtype=np.float32)


def fuse_flags(voice_flag: int, face_flag: int) -> int:
    return int((voice_flag == 1) or (face_flag == 1))


def combined_confidence(voice_risk_prob: float, face_risk_ratio: float) -> float:
    return float(max(voice_risk_prob, face_risk_ratio))


def ensure_dir(path: str) -> None:
    os.makedirs(path, exist_ok=True)


def verify_pipeline(
    model_path: str = "models/audio_classifier.joblib",
    scaler_path: str = "models/scaler.joblib",
) -> bool:
    import joblib

    model = joblib.load(model_path)
    scaler = joblib.load(scaler_path)

    n = int(getattr(model, "n_features_in_", 0))
    if n <= 0:
        raise ValueError("Loaded model does not expose n_features_in_.")

    risky = np.ones((1, n), dtype=np.float32) * 4.0
    risky_scaled = scaler.transform(risky)
    pred = int(model.predict(risky_scaled)[0])
    prob = float(model.predict_proba(risky_scaled)[0][1])

    print(f"[verify] Synthetic risk vector → pred={pred}, prob={prob:.2%}")
    if pred == 1:
        print("[verify] ✅ PASS — model responds to high-risk features correctly")
        return True
    print("[verify] ❌ FAIL — model is biased toward SAFE, check class_weight and rerun training")
    return False


@dataclass(frozen=True)
class VoiceInferenceResult:
    per_response_probs: List[float]
    max_prob: float
    voice_flag: int
    classifier_name: str


@dataclass(frozen=True)
class FaceInferenceResult:
    dominant_emotion: str
    emotion_risk_ratio: float
    blink_score: float
    gaze_score: float
    face_flag: int


def monotonic_time() -> float:
    return time.monotonic()
