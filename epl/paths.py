"""Paths are relative to this repository, independent of the working directory."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
RAW = DATA / "raw"
PROCESSED = DATA / "processed"
FEATURES = DATA / "features"
RESULTS = ROOT / "results"
AUDIT = RESULTS / "audit"
WEB = ROOT / "web"


def prepare_outputs():
    for folder in (PROCESSED, FEATURES, AUDIT, WEB, *(RESULTS / v for v in ("v1", "v2", "v3", "v3a", "v3b"))):
        folder.mkdir(parents=True, exist_ok=True)
