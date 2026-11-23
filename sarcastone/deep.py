"""Neural models: transformer text encoder + prosody MLP with gated fusion.

mode = "text"   : encoder -> classifier
mode = "speech" : prosody MLP -> classifier
mode = "fusion" : gated fusion of both (gate lets the model weigh the acoustic channel
                  per-utterance, which is where text/tone disagreement can be exploited)
Run on a GPU (Colab is fine) for the real experiments; see scripts/run_deep.py.
"""
from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset


class SarcasmNet(nn.Module):
    def __init__(self, mode: str, n_prosody: int, text_model: str = "roberta-base",
                 hidden: int = 256, dropout: float = 0.3, text_encoder: nn.Module | None = None):
        super().__init__()
        self.mode = mode
        d_text = 0
        if mode in ("text", "fusion"):
            if text_encoder is None:
                from transformers import AutoModel
                text_encoder = AutoModel.from_pretrained(text_model)
            self.encoder = text_encoder
            d_text = self.encoder.config.hidden_size
            self.text_proj = nn.Sequential(nn.Dropout(dropout), nn.Linear(d_text, hidden), nn.GELU())
        if mode in ("speech", "fusion"):
            self.audio_mlp = nn.Sequential(
                nn.Linear(n_prosody, hidden), nn.GELU(), nn.Dropout(dropout),
                nn.Linear(hidden, hidden), nn.GELU())
        if mode == "fusion":
            self.gate = nn.Sequential(nn.Linear(2 * hidden, hidden), nn.Sigmoid())
            # explicit interaction branch: elementwise product captures agreement/mismatch
            self.cls_in = 3 * hidden
        else:
            self.cls_in = hidden
        self.head = nn.Sequential(nn.Dropout(dropout), nn.Linear(self.cls_in, 2))

    def forward(self, input_ids=None, attention_mask=None, prosody=None):
        if self.mode == "text":
            h = self._text(input_ids, attention_mask)
        elif self.mode == "speech":
            h = self.audio_mlp(prosody)
        else:
            t = self._text(input_ids, attention_mask)
            a = self.audio_mlp(prosody)
            g = self.gate(torch.cat([t, a], -1))
            h = torch.cat([t, g * a, t * a], -1)
        return self.head(h)

    def _text(self, ids, mask):
        out = self.encoder(input_ids=ids, attention_mask=mask).last_hidden_state[:, 0]
        return self.text_proj(out)


class _DS(Dataset):
    def __init__(self, texts, prosody, labels, tok, max_len=64):
        self.texts, self.p, self.y, self.tok, self.max_len = texts, prosody, labels, tok, max_len

    def __len__(self):
        return len(self.y)

    def __getitem__(self, i):
        enc = self.tok(self.texts[i], truncation=True, max_length=self.max_len,
                       padding="max_length", return_tensors="pt")
        return dict(input_ids=enc["input_ids"][0], attention_mask=enc["attention_mask"][0],
                    prosody=torch.tensor(self.p[i], dtype=torch.float32),
                    y=torch.tensor(self.y[i], dtype=torch.long))


def train_eval(mode, tr_txt, tr_p, tr_y, te_txt, te_p, te_y, tok, model_kwargs=None,
               epochs=8, lr=2e-5, bs=16, device=None, seed=0):
    from sklearn.metrics import accuracy_score, precision_recall_fscore_support
    from sklearn.preprocessing import StandardScaler
    torch.manual_seed(seed)
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    sc = StandardScaler().fit(tr_p)
    tr_p, te_p = sc.transform(tr_p), sc.transform(te_p)
    model = SarcasmNet(mode, tr_p.shape[1], **(model_kwargs or {})).to(device)
    # higher LR for freshly-initialised heads, small LR for the pretrained encoder
    enc = [p for n, p in model.named_parameters() if n.startswith("encoder.")]
    rest = [p for n, p in model.named_parameters() if not n.startswith("encoder.")]
    opt = torch.optim.AdamW([{"params": enc, "lr": lr}, {"params": rest, "lr": 1e-3}], weight_decay=0.01)
    w = torch.tensor(len(tr_y) / (2 * np.bincount(tr_y)), dtype=torch.float32, device=device)
    lossf = nn.CrossEntropyLoss(weight=w)
    dl = DataLoader(_DS(tr_txt, tr_p, tr_y, tok), batch_size=bs, shuffle=True)
    te_dl = DataLoader(_DS(te_txt, te_p, te_y, tok), batch_size=64)

    def predict():
        model.eval()
        preds = []
        with torch.no_grad():
            for b in te_dl:
                lo = model(b["input_ids"].to(device), b["attention_mask"].to(device),
                           b["prosody"].to(device))
                preds.append(lo.argmax(-1).cpu())
        return torch.cat(preds).numpy()

    for ep in range(epochs):
        model.train()
        for b in dl:
            opt.zero_grad()
            lo = model(b["input_ids"].to(device), b["attention_mask"].to(device), b["prosody"].to(device))
            lossf(lo, b["y"].to(device)).backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
    p = predict()  # fixed epoch budget; no test-set checkpoint selection
    pr, rc, f1, _ = precision_recall_fscore_support(te_y, p, average="binary", zero_division=0)
    return dict(acc=accuracy_score(te_y, p), precision=pr, recall=rc, f1=f1)
