"""Confound checks and prosody ablations.

  A) per-show results + a 'show-only' baseline (is speech just detecting which TV show a clip is from?)
  B) leave-one-show-out: train on 3 shows, test on the 4th (cross-show generalisation)
  C) prosody feature-group ablation (pitch / energy / tempo / timbre), speech-only and fusion

  python scripts/run_extra.py --manifest data/mustard/manifest.csv [--use_context] [--seeds 3]
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score
from sklearn.model_selection import LeaveOneGroupOut, StratifiedGroupKFold, StratifiedKFold
from sklearn.preprocessing import OneHotEncoder

from sarcastone.baselines import build_features, metrics
from sarcastone.prosody import FEATURE_NAMES, extract_prosody
from sarcastone.data import load_manifest

ap = argparse.ArgumentParser()
ap.add_argument("--manifest", required=True)
ap.add_argument("--seeds", type=int, default=3)
ap.add_argument("--folds", type=int, default=5)
ap.add_argument("--use_context", action="store_true")
ap.add_argument("--out", default="results")
a = ap.parse_args()

df = load_manifest(a.manifest)
cache = Path(a.manifest).with_suffix(".prosody.npy")
if cache.exists():
    P = np.load(cache)
else:
    P = np.stack(Parallel(n_jobs=-1)(delayed(extract_prosody)(p) for p in df["audio_path"]))
    np.save(cache, P)
y = df["label"].values
VARS = ["text", "speech", "fusion_concat", "fusion_mismatch"]
Path(a.out).mkdir(exist_ok=True)


def fit_pred(v, tri, tei, Psub=None):
    Pm = P if Psub is None else Psub
    Xtr, Xte = build_features(v, df.iloc[tri], df.iloc[tei], Pm[tri], Pm[tei], a.use_context)
    clf = LogisticRegression(C=1.0, max_iter=2000, class_weight="balanced").fit(Xtr, y[tri])
    return clf.predict(Xte)


# ---------------- A) per-show + show-only baseline ----------------
print("shows:", df["show"].value_counts().to_dict())
print("sarcasm rate by show:", df.groupby("show")["label"].mean().round(3).to_dict())


def oof_strat(seed):
    oof = {v: np.zeros(len(df), int) for v in VARS}
    show_oof = np.zeros(len(df), int)
    for tri, tei in StratifiedKFold(a.folds, shuffle=True, random_state=seed).split(df, y):
        for v in VARS:
            oof[v][tei] = fit_pred(v, tri, tei)
        enc = OneHotEncoder(handle_unknown="ignore").fit(df[["show"]].iloc[tri])
        clf = LogisticRegression(class_weight="balanced").fit(enc.transform(df[["show"]].iloc[tri]), y[tri])
        show_oof[tei] = clf.predict(enc.transform(df[["show"]].iloc[tei]))
    return oof, show_oof


outs = Parallel(n_jobs=-1)(delayed(oof_strat)(s) for s in range(a.seeds))
rows = []
for show, idx in df.groupby("show").indices.items():
    r = dict(show=show, n=len(idx), sarcasm_rate=round(y[idx].mean(), 2))
    for v in VARS:
        r[v] = round(np.mean([f1_score(y[idx], o[v][idx], zero_division=0) for o, _ in outs]), 3)
    r["show_only"] = round(np.mean([f1_score(y[idx], so[idx], zero_division=0) for _, so in outs]), 3)
    rows.append(r)
per_show = pd.DataFrame(rows)
overall_show_only = np.mean([f1_score(y, so, zero_division=0) for _, so in outs])
print(f"\n=== A) per-show F1 (stratified OOF, {a.seeds} seeds) ===")
print(per_show.to_string(index=False))
print(f"show-only baseline overall F1 = {overall_show_only:.3f}  (compare with speech-only; "
      f"if close, speech may be detecting the show)")
per_show.to_csv(f"{a.out}/extra_per_show.csv", index=False)

# ---------------- B) leave-one-show-out ----------------
if df["show"].nunique() >= 3:
    rows = []
    for tri, tei in LeaveOneGroupOut().split(df, y, groups=df["show"]):
        show = df["show"].iloc[tei[0]]
        for v in VARS:
            rows.append(dict(held_out=show, variant=v, **metrics(y[tei], fit_pred(v, tri, tei))))
    lo = pd.DataFrame(rows)
    piv = lo.pivot(index="held_out", columns="variant", values="f1")[VARS].round(3)
    piv.loc["MEAN"] = piv.mean().round(3)
    print("\n=== B) leave-one-show-out F1 ===")
    print(piv.to_string())
    piv.to_csv(f"{a.out}/extra_leave_one_show_out.csv")

# ---------------- C) prosody feature-group ablation ----------------
groups = {
    "pitch": [i for i, n in enumerate(FEATURE_NAMES) if n.startswith("f0_") or n == "voiced_frac"],
    "energy": [i for i, n in enumerate(FEATURE_NAMES) if n.startswith("rms_")],
    "tempo": [i for i, n in enumerate(FEATURE_NAMES) if n in
              ("dur", "speech_ratio", "n_pauses", "pause_mean", "pause_max", "speech_rate")],
    "timbre": [i for i, n in enumerate(FEATURE_NAMES) if n.startswith(("cent", "zcr", "mfcc"))],
}
assert sum(len(v) for v in groups.values()) == len(FEATURE_NAMES)
configs = {"all": list(range(len(FEATURE_NAMES)))}
for g, idx in groups.items():
    configs[f"only_{g}"] = idx
    configs[f"no_{g}"] = [i for i in range(len(FEATURE_NAMES)) if i not in idx]


def run_cfg(name, cols, seed, kind):
    f1s = []
    sp = StratifiedGroupKFold(a.folds, shuffle=True, random_state=seed).split(df, y, groups=df["speaker"])
    for tri, tei in sp:
        f1s.append(f1_score(y[tei], fit_pred(kind, tri, tei, P[:, cols]), zero_division=0))
    return name, kind, np.mean(f1s)


jobs = [(n, c, s, k) for n, c in configs.items() for s in range(a.seeds) for k in ("speech", "fusion_concat")]
res = Parallel(n_jobs=-1)(delayed(run_cfg)(*j) for j in jobs)
ab = pd.DataFrame(res, columns=["config", "kind", "f1"]).groupby(["config", "kind"]).f1.agg(["mean", "std"]).round(3)
ab = ab.unstack("kind")
print("\n=== C) prosody ablation, speaker-independent F1 (mean/std over seeds) ===")
print(ab.to_string())
ab.to_csv(f"{a.out}/extra_ablation.csv")
