# SarcasTone: Multimodal Sarcasm Detection Using Text and Speech Prosody

**Team:** Dev Aggarwal (S24CSEU0832), Raunak Jha (S24CSEU1136), Avanish Rajauria (S24CSEU0116),
Shivendra Singh (S24CSEU1129), Anirudh Singh (S24CSEU1152). B.Tech CSE, Bennett University.
CSET346 Natural Language Processing, PID-02. Supervisor: Dr. Saurabh Kumar Srivastava

| Deliverable | File |
|---|---|
| Research paper (IEEE style) | [docs/SarcasTone_Paper.pdf](docs/SarcasTone_Paper.pdf) · [Word](docs/SarcasTone_Paper.docx) |
| Presentation | [docs/SarcasTone_Slides.pptx](docs/SarcasTone_Slides.pptx) |
| Code | this repository |

Detect sarcasm in spoken utterances by combining *what* is said (text) with *how* it is said
(pitch, energy, speaking rate, pauses, timbre).

**Research question:** How effectively does combining text and prosody improve sarcasm detection
when the speaker's tone contradicts the literal meaning?

## Key results (MUStARD, 690 clips)

F1 on the sarcastic class, linear models, mean over 5 seeds of 5-fold cross-validation.

| Variant | Stratified | Speaker-independent |
|---|---|---|
| Text only | 0.627 | 0.555 |
| Speech (prosody) only | 0.691 | 0.611 |
| Text + speech (fusion) | 0.694 | 0.605 |
| Fusion + mismatch features | 0.690 | 0.609 |

- Adding prosody to text improves F1 by about 5–7 points, in every seed (p < 0.01).
- The gain is not explained by which TV show a clip comes from (show-only baseline F1 = 0.48).
- Explicit text-sentiment × prosody mismatch features add no significant gain, and prosody does not
  help more on sarcastic utterances with positive wording.
- Loudness (energy) features carry most of the acoustic signal.
- Fine-tuned RoBERTa models were unstable on this small dataset and did not beat the linear models.

Full details, significance tests, confound checks and ablations are in the paper.

## Layout
```
sarcastone/prosody.py    librosa prosody features (46-d: pitch, energy, tempo, timbre)
sarcastone/data.py       MUStARD -> manifest.csv, audio extraction, stratified / speaker-independent folds
sarcastone/baselines.py  text / speech / fusion / fusion+mismatch (logistic regression)
sarcastone/deep.py       RoBERTa + prosody-MLP gated fusion (text / speech / fusion modes)
scripts/                 prepare_mustard, run_baselines, run_analysis, run_extra, run_deep, demo, make_synthetic
colab_deep.ipynb         runs the neural experiments on a Colab GPU
tests/                   self-contained smoke test of the whole pipeline
docs/                    paper and slides
```

## Reproduce
```bash
python3 -m venv .venv && source .venv/bin/activate      # Windows: .\.venv\Scripts\Activate.ps1
pip install -r requirements.txt && pip install -e .
python -m pytest -q tests                               # smoke test, ~1.5 min

# data: download mmsd_raw_data.zip (link in https://github.com/soujanyaporia/MUStARD), unzip into data/mustard/
python scripts/prepare_mustard.py --videos data/mustard/utterances_final

python scripts/run_baselines.py --manifest data/mustard/manifest.csv [--grouped] [--use_context]
python scripts/run_analysis.py  --manifest data/mustard/manifest.csv [--use_context --seeds 10]
python scripts/run_extra.py     --manifest data/mustard/manifest.csv
python scripts/demo.py          --manifest data/mustard/manifest.csv --id 1_70 --play
# neural models: open colab_deep.ipynb in Google Colab with a T4 GPU
```

Dataset: S. Castro et al., "Towards Multimodal Sarcasm Detection (An Obviously Perfect Paper)", ACL 2019.
