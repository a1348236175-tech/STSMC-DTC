"""Identify the simulation road input before drawing any samples."""
import hashlib
from pathlib import Path

DATA = Path(__file__).resolve().parents[2] / "redata"
RAW = DATA / "wuhan_drive_network.graphml"
CROP = DATA / "road_network.json"
RAW_SHA = "7ea405d6be043218285978787d3e06fdbf4750bb359a8d34fc5df3599fccbe96"
CROP_SHA = "bf62dadcc0e8bed580ebecd18ee2e7fcde69cdea55e7dc48c02da57b0c2dae1b"


def choose():
    selected = None
    for path, expected in ((RAW, RAW_SHA), (CROP, CROP_SHA)):
        if not path.exists():
            continue
        with path.open("rb") as stream:
            actual = hashlib.file_digest(stream, "sha256").hexdigest()
        if actual != expected:
            raise ValueError(f"SHA-256 mismatch for {path.name}: {actual}; see redata/README.md")
        selected = path, actual
    if selected is None:
        raise FileNotFoundError("Missing redata/road_network.json or redata/wuhan_drive_network.graphml. See redata/README.md.")
    return selected
