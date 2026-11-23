"""Multi-seed evaluation, paired significance tests and the text/tone MISMATCH subset analysis.

  python scripts/run_analysis.py --manifest data/mustard/manifest.csv
  python scripts/run_analysis.py --manifest data/mustard/manifest.csv --use_context --seeds 10

Outputs (in results/): analysis_<scheme>_summary.csv, analysis_<scheme>_tests.csv,
analysis_<scheme>_mismatch.csv, and everything is printed.
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from scipy.stats import wilcoxon
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedGroupKFold, StratifiedKFold

from sarcastone.baselines import build_features, metrics, sentiment
from sarcastone.data import load_manifest
from sarcastone.prosody import extract_prosody

VARIANTS = ["text", "speech", "fusion_concat", "fusion_mismatch"]
PAIRS = [("fusion_concat", "text"), ("fusion_mismatch", "text"), ("speech", "text"),
         ("fusion_concat", "speech"), ("fusion_mismatch", "speech"), ("fusion_mismatch", "fusion_concat")]

ap = argparse.ArgumentParser()
ap.add_argument("--manifest", required=True)
ap.add_argument("--seeds", type=int, default=5)
ap.add_argument("--folds", type=int, default=5)
ap.add_argument("--use_context", action="store_true")
ap.add_argument("--pos_thresh", type=float, default=0.3, help="VADER compound above this = 'positive wording'")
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
compound = sentiment(df["text"])[:, 3]
pos_text = compound > a.pos_thresh            # literal wording is positive
mismatch = pos_text & (y == 1)                # positive words but sarcastic = tone must carry it
print(f"n={len(df)}  positive-wording={pos_text.sum()}  mismatch (pos wording & sarcastic)={mismatch.sum()}")


def folds_for(scheme, seed):
    if scheme == "stratified":
        return StratifiedKFold(a.folds, shuffle=True, random_state=seed).split(df, y)
    return StratifiedGroupKFold(a.folds, shuffle=True, random_state=seed).split(df, y, groups=df["speaker"])


def one(scheme, seed):
    rows, oof = [], {v: np.zeros(len(df), int) for v in VARIANTS}
    for k, (tri, tei) in enumerate(folds_for(scheme, seed)):
        tr, te = df.iloc[tri], df.iloc[tei]
        for v in VARIANTS:
            Xtr, Xte = build_features(v, tr, te, P[tri], P[tei], a.use_context)
            clf = LogisticRegression(C=1.0, max_iter=2000, class_weight="balanced").fit(Xtr, y[tri])
            pred = clf.predict(Xte)
            oof[v][tei] = pred
            rows.append(dict(scheme=scheme, seed=seed, fold=k, variant=v, **metrics(y[tei], pred)))
    return rows, oof


for scheme in ["stratified", "grouped"]:
    out = Parallel(n_jobs=-1)(delayed(one)(scheme, s) for s in range(a.seeds))
    res = pd.DataFrame([r for rows, _ in out for r in rows])

    # --- summary: mean over folds, then mean/std over seeds ---
    per_seed = res.groupby(["variant", "seed"])[["acc", "precision", "recall", "f1"]].mean().reset_index()
    summ = per_seed.groupby("variant")[["acc", "precision", "recall", "f1"]].agg(["mean", "std"]).round(3)
    summ = summ.loc[VARIANTS]
    print(f"\n=== {scheme} folds, {a.seeds} seeds x {a.folds} folds"
          f"{' (with context)' if a.use_context else ''} ===")
    print(summ.to_string())

    # --- paired tests on fold-level F1 (seed x fold). Folds overlap across seeds, so p-values are
    #     optimistic: treat them as indicative, and rely on effect size + consistency across seeds. ---
    piv = res.pivot_table(index=["seed", "fold"], columns="variant", values="f1")
    trows = []
    for A, B in PAIRS:
        d = (piv[A] - piv[B]).values
        try:
            p = wilcoxon(d).pvalue
        except ValueError:
            p = 1.0
        seed_d = (per_seed[per_seed.variant == A].set_index("seed").f1
                  - per_seed[per_seed.variant == B].set_index("seed").f1)
        trows.append(dict(comparison=f"{A} - {B}", mean_f1_diff=round(d.mean(), 3),
                          seeds_A_wins=f"{(seed_d > 0).sum()}/{len(seed_d)}", wilcoxon_p=round(p, 4)))
    tests = pd.DataFrame(trows)
    print("\nPaired comparisons (F1):")
    print(tests.to_string(index=False))

    # --- mismatch subset: pooled out-of-fold predictions, averaged over seeds ---
    mrows = []
    for v in VARIANTS:
        rec, acc_pos = [], []
        for _, oof in out:
            rec.append((oof[v][mismatch] == 1).mean())              # recall on 'positive words, sarcastic'
            acc_pos.append((oof[v][pos_text] == y[pos_text]).mean())  # accuracy on all positive-wording items
        mrows.append(dict(variant=v, mismatch_recall=round(np.mean(rec), 3),
                          acc_on_positive_wording=round(np.mean(acc_pos), 3)))
    mm = pd.DataFrame(mrows)
    print(f"\nMismatch subset (n={mismatch.sum()} sarcastic with positive wording; "
          f"{pos_text.sum()} positive-wording total):")
    print(mm.to_string(index=False))

    Path(a.out).mkdir(exist_ok=True)
    tag = scheme + ("_ctx" if a.use_context else "")
    summ.to_csv(f"{a.out}/analysis_{tag}_summary.csv")
    tests.to_csv(f"{a.out}/analysis_{tag}_tests.csv", index=False)
    mm.to_csv(f"{a.out}/analysis_{tag}_mismatch.csv", index=False)
