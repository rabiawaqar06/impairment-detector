import os
from typing import List, Optional, Tuple

import joblib
import numpy as np

from utils import DEFAULT_SR, VOICE_RISK_THRESHOLD, VoiceInferenceResult, extract_features


def record_audio(duration_s: float = 7.0, sr: int = DEFAULT_SR) -> Tuple[np.ndarray, int]:
    """
    Records mono audio using sounddevice on CPU.
    Returns (audio, sr). If recording fails, returns (empty_audio, sr).
    """
    try:
        import sounddevice as sd

        n = int(duration_s * sr)
        audio = sd.rec(frames=n, samplerate=sr, channels=1, dtype="float32")
        sd.wait()
        audio = np.asarray(audio).reshape(-1).astype(np.float32)
        return audio, sr
    except Exception as e:
        print(f"[audio] Mic unavailable or recording failed: {e}")
        return np.zeros((int(duration_s * sr),), dtype=np.float32), sr


class AudioRiskModel:
    def __init__(
        self,
        model_path: str = "models/audio_classifier.joblib",
        scaler_path: str = "models/scaler.joblib",
        meta_path: str = "models/audio_meta.joblib",
    ) -> None:
        self.model_path = model_path
        self.scaler_path = scaler_path
        self.meta_path = meta_path

        self.model = joblib.load(model_path)
        self.scaler = joblib.load(scaler_path)
        self.classifier_name = "unknown"
        if os.path.exists(meta_path):
            try:
                meta = joblib.load(meta_path)
                self.classifier_name = str(meta.get("winner", "unknown"))
            except Exception:
                self.classifier_name = "unknown"

    def predict_risk_prob(self, audio: np.ndarray, sr: int = DEFAULT_SR) -> float:
        feats = extract_features(audio, sr=sr).reshape(1, -1)
        feats_s = self.scaler.transform(feats)
        prob = float(self.model.predict_proba(feats_s)[0][1])
        return prob

    def predict_session(self, recordings: List[np.ndarray], sr: int = DEFAULT_SR) -> VoiceInferenceResult:
        all_probs: List[float] = []
        for i, audio in enumerate(recordings):
            prob = self.predict_risk_prob(audio, sr=sr)
            all_probs.append(prob)
            print(f"[audio] Response {i+1} risk probability: {prob:.2%}")

        max_prob = float(max(all_probs)) if all_probs else 0.0
        voice_flag = 1 if max_prob >= VOICE_RISK_THRESHOLD else 0
        return VoiceInferenceResult(
            per_response_probs=all_probs,
            max_prob=max_prob,
            voice_flag=voice_flag,
            classifier_name=self.classifier_name,
        )

