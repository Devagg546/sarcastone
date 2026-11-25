"""Quick demo: train text-only and fusion models, then show their predictions on clips they never saw.

  python scripts/demo.py --manifest data/mustard/manifest.csv            # 8 random held-out clips
  python scripts/demo.py --manifest data/mustard/manifest.csv --id 1_60  # one specific clip
  python scripts/demo.py --manifest data/mustard/manifest.csv --play     # also play each clip (macOS)
"""
import argparse
import subprocess
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupShuffleSplit

from sarcastone.baselines import build_features, sentiment
from sarcastone.data import load_manifest
from sarcastone.prosody import extract_prosody

ap = argparse.ArgumentParser()
ap.add_argument("--manifest", required=True)
ap.add_argument("--id", help="show this clip id only")
ap.add_argument("--n", type=int, default=8)
ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--play", action="store_true", help="play the audio of each clip (macOS afplay)")
a = ap.parse_args()

df = load_manifest(a.manifest)
cache = Path(a.manifest).with_suffix(".prosody.npy")
P = np.load(cache) if cache.exists() else np.stack([extract_prosody(p) for p in df["audio_path"]])
y = df["label"].values

# hold out whole speakers so the demo clips come from people the model never heard
if a.id:
    if a.id not in set(df["id"]):
        raise SystemExit(f"no clip with id {a.id}")
    te = np.where(df["id"] == a.id)[0]
    tr = np.where(df["speaker"] != df["speaker"].iloc[te[0]])[0]
else:
    tr, te = next(GroupShuffleSplit(1, test_size=0.2, random_state=a.seed).split(df, y, df["speaker"]))

probs = {}
for v in ("text", "fusion_concat"):
    Xtr, Xte = build_features(v, df.iloc[tr], df.iloc[te], P[tr], P[te])
    clf = LogisticRegression(max_iter=2000, class_weight="balanced").fit(Xtr, y[tr])
    probs[v] = clf.predict_proba(Xte)[:, 1]

rng = np.random.default_rng(a.seed)
pick = range(len(te)) if a.id else rng.choice(len(te), size=min(a.n, len(te)), replace=False)
comp = sentiment(df["text"].iloc[te])[:, 3]
hits = {"text": 0, "fusion_concat": 0}
for k in pick:
    i = te[k]
    r = df.iloc[i]
    truth = "SARCASTIC" if y[i] else "sincere"
    print(f"\n[{r['id']}] {r['speaker']} ({r['show']}):  \"{r['text']}\"")
    print(f"  true label: {truth}   |   word sentiment (VADER): {comp[k]:+.2f}")
    for v, name in (("text", "Text only    "), ("fusion_concat", "Text + speech")):
        p = probs[v][k]
        ok = (p >= 0.5) == bool(y[i])
        hits[v] += ok
        print(f"  {name}: {p:5.1%} sarcastic  ->  {'correct' if ok else 'WRONG'}")
    if a.play:
        subprocess.run(["afplay", r["audio_path"]])
n = len(list(pick)) if a.id else min(a.n, len(te))
print(f"\nOn these {n} clips: text only {hits['text']}/{n} correct, text + speech {hits['fusion_concat']}/{n} correct.")
