"""RoBERTa (+ prosody) experiments. Needs torch + transformers; use a GPU (e.g. Colab).

  python scripts/run_deep.py --manifest data/mustard/manifest.csv --modes text speech fusion
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from sarcastone.data import grouped_folds, load_manifest, speaker_folds
from sarcastone.deep import train_eval
from sarcastone.prosody import extract_prosody

ap = argparse.ArgumentParser()
ap.add_argument("--manifest", required=True)
ap.add_argument("--modes", nargs="+", default=["text", "speech", "fusion"])
ap.add_argument("--text_model", default="roberta-base")
ap.add_argument("--folds", type=int, default=5)
ap.add_argument("--epochs", type=int, default=8)
ap.add_argument("--grouped", action="store_true")
ap.add_argument("--use_context", action="store_true")
ap.add_argument("--out", default="results")
a = ap.parse_args()

from transformers import AutoTokenizer
tok = AutoTokenizer.from_pretrained(a.text_model)

df = load_manifest(a.manifest)
cache = Path(a.manifest).with_suffix(".prosody.npy")
P = np.load(cache) if cache.exists() else np.stack([extract_prosody(p) for p in df["audio_path"]])
np.save(cache, P)

texts = ((df["context"] + " " + df["text"]) if a.use_context else df["text"]).tolist()
y = df["label"].values
rows = []
for k, (tri, tei) in enumerate((grouped_folds if a.grouped else speaker_folds)(df, a.folds)):
    for m in a.modes:
        r = train_eval(m, [texts[i] for i in tri], P[tri], y[tri], [texts[i] for i in tei], P[tei], y[tei],
                       tok, model_kwargs=dict(text_model=a.text_model), epochs=a.epochs)
        rows.append(dict(fold=k, mode=m, **r))
        print(rows[-1])
res = pd.DataFrame(rows)
print(res.groupby("mode")[["acc", "precision", "recall", "f1"]].agg(["mean", "std"]).round(3).to_string())
Path(a.out).mkdir(exist_ok=True)
res.to_csv(f"{a.out}/deep_{'grouped' if a.grouped else 'stratified'}.csv", index=False)
