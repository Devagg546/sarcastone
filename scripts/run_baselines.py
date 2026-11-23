"""Text-only vs speech-only vs multimodal comparison with classical models (CPU).

  python scripts/run_baselines.py --manifest data/mustard/manifest.csv
  python scripts/run_baselines.py --manifest data/mustard/manifest.csv --grouped   # speaker-independent
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from joblib import Parallel, delayed

from sarcastone.baselines import cross_validate
from sarcastone.data import grouped_folds, load_manifest, speaker_folds
from sarcastone.prosody import extract_prosody

ap = argparse.ArgumentParser()
ap.add_argument("--manifest", required=True)
ap.add_argument("--folds", type=int, default=5)
ap.add_argument("--grouped", action="store_true", help="speaker-independent folds")
ap.add_argument("--use_context", action="store_true", help="prepend dialogue context to text")
ap.add_argument("--out", default="results")
ap.add_argument("--jobs", type=int, default=-1)
a = ap.parse_args()

df = load_manifest(a.manifest)
cache = Path(a.manifest).with_suffix(".prosody.npy")
if cache.exists():
    P = np.load(cache)
else:
    print("extracting prosody for", len(df), "utterances ...")
    P = np.stack(Parallel(n_jobs=a.jobs)(delayed(extract_prosody)(p) for p in df["audio_path"]))
    np.save(cache, P)

folds = list((grouped_folds if a.grouped else speaker_folds)(df, a.folds))
res = cross_validate(df, P, folds, ["text", "speech", "fusion_concat", "fusion_mismatch"], a.use_context)

summary = res.groupby("variant")[["acc", "precision", "recall", "f1"]].agg(["mean", "std"]).round(3)
print(summary.to_string())
Path(a.out).mkdir(exist_ok=True)
tag = ("grouped" if a.grouped else "stratified") + ("_ctx" if a.use_context else "")
res.to_csv(f"{a.out}/baselines_{tag}_folds.csv", index=False)
summary.to_csv(f"{a.out}/baselines_{tag}_summary.csv")
