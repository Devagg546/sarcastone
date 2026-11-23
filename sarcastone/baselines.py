"""Classical (CPU-friendly) text-only / speech-only / multimodal comparison.

Variants
  text            TF-IDF (word+char) + VADER sentiment -> logistic regression
  speech          prosody vector -> logistic regression
  fusion_concat   [text feats | prosody] -> logistic regression
  fusion_mismatch fusion_concat + explicit text-sentiment x prosody interaction features
                  (operationalises the project's "text/speech mismatch" hypothesis)
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, precision_recall_fscore_support
from sklearn.preprocessing import StandardScaler

from .prosody import FEATURE_NAMES

try:
    from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer
    _VADER = SentimentIntensityAnalyzer()
except Exception:  # pragma: no cover
    _VADER = None

# prosodic cues used for mismatch interactions (arousal-ish: pitch, loudness, rate, pausing)
MISMATCH_COLS = ["f0_mean", "f0_std", "f0_range", "rms_mean", "rms_dyn", "speech_rate", "pause_mean"]
MISMATCH_IDX = [FEATURE_NAMES.index(c) for c in MISMATCH_COLS]


def sentiment(texts) -> np.ndarray:
    """VADER [neg, neu, pos, compound] per utterance."""
    if _VADER is None:
        raise RuntimeError("pip install vaderSentiment")
    out = []
    for t in texts:
        s = _VADER.polarity_scores(t)
        out.append([s["neg"], s["neu"], s["pos"], s["compound"]])
    return np.array(out, dtype=np.float32)


def _text_block(train_txt, test_txt):
    w = TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True)
    c = TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 4), min_df=3, sublinear_tf=True)
    Xtr = sparse.hstack([w.fit_transform(train_txt), c.fit_transform(train_txt)]).tocsr()
    Xte = sparse.hstack([w.transform(test_txt), c.transform(test_txt)]).tocsr()
    return Xtr, Xte


def build_features(variant: str, tr: pd.DataFrame, te: pd.DataFrame,
                   P_tr: np.ndarray, P_te: np.ndarray, use_context: bool = False):
    txt = (lambda d: (d["context"] + " " + d["text"]) if use_context else d["text"])
    blocks_tr, blocks_te = [], []

    if variant in ("text", "fusion_concat", "fusion_mismatch"):
        Ttr, Tte = _text_block(txt(tr), txt(te))
        Str, Ste = sentiment(tr["text"]), sentiment(te["text"])
        blocks_tr += [Ttr, sparse.csr_matrix(Str)]
        blocks_te += [Tte, sparse.csr_matrix(Ste)]

    if variant in ("speech", "fusion_concat", "fusion_mismatch"):
        sc = StandardScaler().fit(P_tr)
        Ztr, Zte = sc.transform(P_tr), sc.transform(P_te)
        blocks_tr.append(sparse.csr_matrix(Ztr))
        blocks_te.append(sparse.csr_matrix(Zte))

        if variant == "fusion_mismatch":
            ctr, cte = Str[:, 3:4], Ste[:, 3:4]          # VADER compound
            Itr = ctr * Ztr[:, MISMATCH_IDX]
            Ite = cte * Zte[:, MISMATCH_IDX]
            # signed disagreement between literal sentiment and (z-scored) vocal arousal
            arousal_tr = Ztr[:, MISMATCH_IDX[:5]].mean(1, keepdims=True)
            arousal_te = Zte[:, MISMATCH_IDX[:5]].mean(1, keepdims=True)
            blocks_tr += [sparse.csr_matrix(Itr), sparse.csr_matrix(ctr - arousal_tr)]
            blocks_te += [sparse.csr_matrix(Ite), sparse.csr_matrix(cte - arousal_te)]

    return sparse.hstack(blocks_tr).tocsr(), sparse.hstack(blocks_te).tocsr()


def metrics(y, p) -> dict:
    pr, rc, f1, _ = precision_recall_fscore_support(y, p, average="binary", zero_division=0)
    return dict(acc=accuracy_score(y, p), precision=pr, recall=rc, f1=f1)


def cross_validate(df: pd.DataFrame, P: np.ndarray, folds, variants, use_context=False, C=1.0):
    """Return per-fold metrics for each variant."""
    rows = []
    y = df["label"].values
    for k, (tri, tei) in enumerate(folds):
        tr, te = df.iloc[tri], df.iloc[tei]
        for v in variants:
            Xtr, Xte = build_features(v, tr, te, P[tri], P[tei], use_context)
            clf = LogisticRegression(C=C, max_iter=2000, class_weight="balanced")
            clf.fit(Xtr, y[tri])
            rows.append(dict(fold=k, variant=v, **metrics(y[tei], clf.predict(Xte))))
    return pd.DataFrame(rows)
