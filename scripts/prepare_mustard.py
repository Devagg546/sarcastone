"""Prepare MUStARD: download annotations, extract wavs from the clips, write manifest.

1. Download `mmsd_raw_data.zip` from the MUStARD README (Google Drive link) and unzip it,
   so that you have a folder of  <id>_u.mp4  clips (e.g. data/mustard/utterances_final/).
2. python scripts/prepare_mustard.py --videos data/mustard/utterances_final
"""
import argparse
import urllib.request
from pathlib import Path

from sarcastone.data import MUSTARD_URL, build_manifest_from_mustard, extract_audio

ap = argparse.ArgumentParser()
ap.add_argument("--videos", required=True, help="folder with <id>_u.mp4 clips")
ap.add_argument("--root", default="data/mustard")
a = ap.parse_args()

root = Path(a.root)
root.mkdir(parents=True, exist_ok=True)
js = root / "sarcasm_data.json"
if not js.exists():
    urllib.request.urlretrieve(MUSTARD_URL, js)
extract_audio(a.videos, str(root / "wav"))
build_manifest_from_mustard(str(js), str(root / "wav"), str(root / "manifest.csv"))
