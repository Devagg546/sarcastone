"""Hand-crafted speech prosody features (pitch, energy, rate, pauses, timbre)."""
from __future__ import annotations

import numpy as np
import librosa

SR = 16000
HOP = 256
FRAME = 1024

FEATURE_NAMES: list[str] = (
    ["dur", "f0_mean", "f0_std", "f0_min", "f0_max", "f0_range", "f0_slope", "voiced_frac",
     "rms_mean", "rms_std", "rms_max", "rms_dyn",
     "speech_ratio", "n_pauses", "pause_mean", "pause_max", "speech_rate",
     "cent_mean", "cent_std", "zcr_mean"]
    + [f"mfcc{i}_mean" for i in range(13)]
    + [f"mfcc{i}_std" for i in range(13)]
)


def _safe(fn, default=0.0):
    try:
        v = float(fn())
        return v if np.isfinite(v) else default
    except Exception:
        return default


def extract_prosody(path: str, sr: int = SR) -> np.ndarray:
    """Return a fixed-length prosody vector for one utterance (len == len(FEATURE_NAMES))."""
    y, _ = librosa.load(path, sr=sr, mono=True)
    if y.size < FRAME * 2:  # too short / empty -> pad
        y = np.pad(y, (0, FRAME * 2 - y.size))
    dur = y.size / sr

    # --- pitch (pyin) ---
    f0, voiced, _ = librosa.pyin(y, fmin=65, fmax=500, sr=sr, frame_length=FRAME, hop_length=HOP)
    f0v = f0[~np.isnan(f0)]
    if f0v.size >= 3:
        # semitone-normalised so speaker register matters less
        st = 12 * np.log2(f0v / 100.0)
        slope = np.polyfit(np.arange(st.size) * HOP / sr, st, 1)[0]
        f0_feats = [st.mean(), st.std(), st.min(), st.max(), st.max() - st.min(), slope]
    else:
        f0_feats = [0.0] * 6
    voiced_frac = float(np.mean(voiced)) if voiced.size else 0.0

    # --- energy ---
    rms = librosa.feature.rms(y=y, frame_length=FRAME, hop_length=HOP)[0]
    rms_db = librosa.amplitude_to_db(rms + 1e-8)
    rms_feats = [rms_db.mean(), rms_db.std(), rms_db.max(), rms_db.max() - np.percentile(rms_db, 10)]

    # --- pauses / rate ---
    intervals = librosa.effects.split(y, top_db=30, frame_length=FRAME, hop_length=HOP)
    speech_len = sum(e - s for s, e in intervals) / sr if len(intervals) else 0.0
    gaps = [(intervals[i + 1][0] - intervals[i][1]) / sr for i in range(len(intervals) - 1)]
    gaps = [g for g in gaps if g > 0.15]  # count only perceptible pauses
    onsets = librosa.onset.onset_detect(y=y, sr=sr, hop_length=HOP)
    rate = len(onsets) / max(speech_len, 1e-3)
    pause_feats = [speech_len / dur, len(gaps), np.mean(gaps) if gaps else 0.0,
                   max(gaps) if gaps else 0.0, rate]

    # --- timbre ---
    cent = librosa.feature.spectral_centroid(y=y, sr=sr, hop_length=HOP)[0]
    zcr = librosa.feature.zero_crossing_rate(y, frame_length=FRAME, hop_length=HOP)[0]
    mfcc = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=13, hop_length=HOP)

    vec = ([dur] + f0_feats + [voiced_frac] + rms_feats + pause_feats
           + [cent.mean(), cent.std(), zcr.mean()]
           + list(mfcc.mean(axis=1)) + list(mfcc.std(axis=1)))
    out = np.array([v if np.isfinite(v) else 0.0 for v in vec], dtype=np.float32)
    assert out.size == len(FEATURE_NAMES)
    return out
