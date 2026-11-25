"""Offline smoke test: builds its own tiny synthetic dataset, extracts prosody, and runs the
classical baselines plus all three neural modes with a tiny random-init BERT (no downloads)."""
import subprocess
import sys
from pathlib import Path

import numpy as np
import torch
from transformers import BertConfig, BertModel

from sarcastone import deep
from sarcastone.baselines import cross_validate
from sarcastone.data import load_manifest, speaker_folds
from sarcastone.prosody import FEATURE_NAMES, extract_prosody

ROOT = Path(__file__).resolve().parents[1]


class FakeTok:
    def __call__(self, text, truncation, max_length, padding, return_tensors):
        ids = [hash(w) % 500 + 1 for w in text.lower().split()][:max_length]
        mask = [1] * len(ids) + [0] * (max_length - len(ids))
        ids = ids + [0] * (max_length - len(ids))
        return {"input_ids": torch.tensor([ids]), "attention_mask": torch.tensor([mask])}


def _make_data(tmp_path, n=40):
    out = tmp_path / "syn"
    subprocess.run([sys.executable, str(ROOT / "scripts" / "make_synthetic.py"), "--n", str(n), "--out", str(out)],
                   check=True, capture_output=True)
    df = load_manifest(str(out / "manifest.csv"))
    P = np.stack([extract_prosody(p) for p in df["audio_path"]])
    return df, P


def test_pipeline(tmp_path):
    df, P = _make_data(tmp_path)
    assert P.shape == (len(df), len(FEATURE_NAMES))

    res = cross_validate(df, P, list(speaker_folds(df, 3)), ["text", "speech", "fusion_concat", "fusion_mismatch"])
    assert set(res["variant"]) == {"text", "speech", "fusion_concat", "fusion_mismatch"}
    assert res["f1"].between(0, 1).all()

    y = df.label.values
    txt = df.text.tolist()
    tr, te = np.arange(0, 30), np.arange(30, 40)
    orig = deep.SarcasmNet
    try:
        for mode in ["text", "speech", "fusion"]:
            enc = BertModel(BertConfig(vocab_size=600, hidden_size=32, num_hidden_layers=1,
                                       num_attention_heads=2, intermediate_size=64))
            deep.SarcasmNet = lambda m, n, **kw: orig(m, n, text_encoder=enc, hidden=32)
            r = deep.train_eval(mode, [txt[i] for i in tr], P[tr], y[tr], [txt[i] for i in te], P[te], y[te],
                                FakeTok(), epochs=1, device="cpu")
            assert 0 <= r["f1"] <= 1
    finally:
        deep.SarcasmNet = orig
