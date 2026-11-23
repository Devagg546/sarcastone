"""Generate a SYNTHETIC toy dataset (pure tones + templated text) in the manifest format.

Only for smoke-testing the pipeline without the real MUStARD audio. Results on this data
mean nothing scientifically. Sarcastic samples = positive words + 'irritated' acoustics
(lower pitch, louder, slower); sincere samples = positive/negative words + matching acoustics.
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import soundfile as sf

POS = ["That's just great", "Wonderful, another meeting", "Oh fantastic", "I love waiting in line",
       "What a brilliant idea", "Perfect, just perfect", "Thanks so much for nothing", "Great job"]
SINC_POS = ["That's really great", "I love this song", "What a brilliant idea, thank you",
            "Wonderful news today", "Great job on the demo", "Perfect, thanks a lot"]
NEG = ["This is terrible", "I hate waiting in line", "That was awful", "I am so tired of this"]

rng = np.random.default_rng(0)
SR = 16000


def synth(f0, loud, rate, dur=2.0, pauses=0):
    t = np.arange(int(SR * dur)) / SR
    vib = 1 + 0.05 * np.sin(2 * np.pi * rate * t)
    y = np.sin(2 * np.pi * f0 * vib * np.cumsum(np.ones_like(t)) / SR * 1.0 * 1)
    y = np.sin(2 * np.pi * np.cumsum(f0 * vib) / SR) * loud
    y += 0.3 * np.sin(2 * np.pi * 2 * np.cumsum(f0 * vib) / SR) * loud
    env = 0.5 * (1 + np.sin(2 * np.pi * rate * t))
    y *= env
    for _ in range(pauses):
        s = rng.integers(0, len(y) - SR // 4)
        y[s:s + SR // 4] = 0
    return (y + 0.005 * rng.standard_normal(len(y))).astype(np.float32)


def main(n, out):
    out = Path(out)
    (out / "wav").mkdir(parents=True, exist_ok=True)
    rows = []
    for i in range(n):
        sarc = i % 2 == 0
        if sarc:
            text, f0, loud, rate, p = rng.choice(POS), rng.normal(110, 15), rng.normal(.5, .08), rng.normal(2.5, .5), 2
        else:
            if rng.random() < .5:
                text, f0, loud, rate, p = rng.choice(SINC_POS), rng.normal(190, 25), rng.normal(.3, .08), rng.normal(4.5, .6), 0
            else:
                text, f0, loud, rate, p = rng.choice(NEG), rng.normal(130, 20), rng.normal(.45, .08), rng.normal(3.5, .6), 1
        wav = out / "wav" / f"s{i}.wav"
        sf.write(wav, synth(max(f0, 70), max(loud, .05), max(rate, 1), pauses=p), SR)
        rows.append(dict(id=f"s{i}", text=text, context="", speaker=f"spk{i % 6}", show="SYN",
                         label=int(sarc), audio_path=str(wav)))
    pd.DataFrame(rows).to_csv(out / "manifest.csv", index=False)
    print("wrote", out / "manifest.csv")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=200)
    ap.add_argument("--out", default="data/synthetic")
    a = ap.parse_args()
    main(a.n, a.out)
