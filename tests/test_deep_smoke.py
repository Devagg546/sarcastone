"""Offline smoke test of the neural models using a tiny random-init BERT (no downloads)."""
import numpy as np, torch
from transformers import BertConfig, BertModel
from sarcastone import deep
from sarcastone.data import load_manifest
from sarcastone.prosody import extract_prosody


class FakeTok:
    def __call__(self, text, truncation, max_length, padding, return_tensors):
        ids = [hash(w) % 500 + 1 for w in text.lower().split()][:max_length]
        mask = [1] * len(ids) + [0] * (max_length - len(ids))
        ids = ids + [0] * (max_length - len(ids))
        return {"input_ids": torch.tensor([ids]), "attention_mask": torch.tensor([mask])}


def test_modes_run():
    df = load_manifest("data/synthetic/manifest.csv")
    P = np.load("data/synthetic/manifest.prosody.npy")
    y = df.label.values; txt = df.text.tolist()
    tr, te = np.arange(0, 150), np.arange(150, 200)
    orig = deep.SarcasmNet
    for mode in ["text", "speech", "fusion"]:
        enc = BertModel(BertConfig(vocab_size=600, hidden_size=32, num_hidden_layers=1,
                                   num_attention_heads=2, intermediate_size=64))
        deep.SarcasmNet = lambda m, n, **kw: orig(m, n, text_encoder=enc, hidden=32)
        r = deep.train_eval(mode, [txt[i] for i in tr], P[tr], y[tr], [txt[i] for i in te], P[te], y[te],
                            FakeTok(), epochs=3, device="cpu")
        print(mode, r); assert 0 <= r["f1"] <= 1
    deep.SarcasmNet = orig
