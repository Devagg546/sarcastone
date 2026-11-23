# SarcasTone: Multimodal Sarcasm Detection Using Text and Speech Prosody

Detect sarcasm in spoken utterances by combining *what* is said (text) with *how* it is said
(pitch, energy, speaking rate, pauses, timbre), with emphasis on **text-sentiment vs. vocal-tone mismatch**.

**Research question:** How effectively does combining text and prosody improve sarcasm detection
when the speaker's tone contradicts the literal meaning?

## Layout
```
sarcastone/prosody.py    librosa prosody features (pyin F0 in semitones, RMS dB, pauses, rate, MFCC)
sarcastone/data.py       MUStARD -> manifest.csv, audio extraction, stratified / speaker-independent folds
sarcastone/baselines.py  classical text / speech / fusion / fusion+mismatch (logistic regression)
sarcastone/deep.py       RoBERTa + prosody-MLP gated fusion (text / speech / fusion modes)
scripts/                 prepare_mustard, run_baselines, run_deep, make_synthetic
tests/                   offline smoke test of the neural path
```

## Quick start
```bash
pip install -r requirements.txt
export PYTHONPATH=.

# 0) sanity check without real data (synthetic; scores are meaningless)
python scripts/make_synthetic.py && python scripts/run_baselines.py --manifest data/synthetic/manifest.csv

# 1) real data: MUStARD (Castro et al., ACL 2019)
#    download mmsd_raw_data.zip from https://github.com/soujanyaporia/MUStARD (Drive link in README),
#    unzip, then:
python scripts/prepare_mustard.py --videos path/to/utterances_final

# 2) CPU baselines: text-only vs speech-only vs multimodal
python scripts/run_baselines.py --manifest data/mustard/manifest.csv
python scripts/run_baselines.py --manifest data/mustard/manifest.csv --grouped        # speaker-independent
python scripts/run_baselines.py --manifest data/mustard/manifest.csv --use_context    # + dialogue context

# 3) neural models (GPU recommended, e.g. Colab)
python scripts/run_deep.py --manifest data/mustard/manifest.csv --modes text speech fusion
```

## Experimental design
| Variant | Input |
|---|---|
| text | TF-IDF + VADER (baseline) / RoBERTa (deep) |
| speech | 59-d prosody vector |
| fusion_concat | text + prosody |
| fusion_mismatch | + VADER-sentiment x prosody interactions and a sentiment-minus-arousal disagreement feature |

Metrics: accuracy, precision, recall, F1 (sarcastic class), mean +/- std over 5 folds.
Report both stratified and speaker-independent splits, and slice results on the
"positive words, negative tone" subset (VADER compound > 0.3 and sarcastic) to answer the RQ directly.

## Suggested next steps
1. Run baselines on MUStARD; record the table.
2. Run deep models; add multiple seeds.
3. Ablate prosody groups (pitch / energy / rate+pause / MFCC); add wav2vec2/HuBERT embeddings as an acoustic upgrade.
4. Error analysis + mismatch-subset analysis; write IEEE paper and slides.

Note: MUStARD is ~690 utterances, so expect high variance. Use repeated CV and report std.
