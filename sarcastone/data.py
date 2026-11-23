"""Dataset handling. Everything is normalised to a manifest CSV:

    id, text, context, speaker, show, label, audio_path
"""
from __future__ import annotations

import json
import subprocess
from pathlib import Path

import numpy as np
import pandas as pd

MUSTARD_URL = "https://raw.githubusercontent.com/soujanyaporia/MUStARD/master/data/sarcasm_data.json"


def build_manifest_from_mustard(json_path: str, audio_dir: str, out_csv: str) -> pd.DataFrame:
    """Turn MUStARD's sarcasm_data.json + a folder of per-utterance wavs into a manifest."""
    with open(json_path) as f:
        raw = json.load(f)
    rows, missing = [], 0
    for uid, r in raw.items():
        wav = Path(audio_dir) / f"{uid}.wav"
        if not wav.exists():
            missing += 1
            continue
        rows.append(dict(id=uid, text=r["utterance"], context=" ".join(r.get("context", [])),
                         speaker=r["speaker"], show=r["show"], label=int(bool(r["sarcasm"])),
                         audio_path=str(wav)))
    if missing:
        print(f"[warn] {missing} utterances had no wav in {audio_dir} and were skipped")
    df = pd.DataFrame(rows)
    df.to_csv(out_csv, index=False)
    print(f"manifest: {len(df)} rows, {df.label.mean():.1%} sarcastic -> {out_csv}")
    return df


def extract_audio(video_dir: str, audio_dir: str, sr: int = 16000) -> None:
    """Convert MUStARD clips (<id>_u.mp4 = the target utterance) to mono 16 kHz wav."""
    Path(audio_dir).mkdir(parents=True, exist_ok=True)
    vids = sorted(Path(video_dir).glob("*.mp4"))
    if not vids:
        raise FileNotFoundError(f"no .mp4 files in {video_dir}")
    for v in vids:
        out = Path(audio_dir) / f"{v.stem}.wav"
        if out.exists():
            continue
        subprocess.run(["ffmpeg", "-loglevel", "error", "-y", "-i", str(v), "-vn", "-ac", "1",
                        "-ar", str(sr), str(out)], check=True)
    print(f"extracted {len(vids)} wavs -> {audio_dir}")


def load_manifest(path: str) -> pd.DataFrame:
    df = pd.read_csv(path)
    df["context"] = df["context"].fillna("")
    df["text"] = df["text"].fillna("")
    return df


def speaker_folds(df: pd.DataFrame, n_splits: int = 5, seed: int = 0):
    """Stratified K-fold, optionally grouped by speaker is NOT done by default: MUStARD has
    few speakers, so we use stratified folds (the paper's protocol) and expose a speaker-
    independent variant via `grouped_folds`."""
    from sklearn.model_selection import StratifiedKFold
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    yield from skf.split(df, df["label"])


def grouped_folds(df: pd.DataFrame, n_splits: int = 5):
    """Speaker-independent folds (harder, more honest generalisation estimate)."""
    from sklearn.model_selection import StratifiedGroupKFold
    sgkf = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=0)
    yield from sgkf.split(df, df["label"], groups=df["speaker"])
