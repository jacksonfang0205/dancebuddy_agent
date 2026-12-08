"""Paths and defaults."""

import os
import sys
from pathlib import Path

PKG = Path(__file__).resolve().parent
ROOT = PKG.parent
REPO = ROOT.parent  # the dancebuddy repo root
BLENDER_DIR = PKG / "blender"
PY = os.environ.get("DANCEBUDDY_PY", sys.executable)  # a Python with bpy, mediapipe, opencv, scipy, httpx
POSE_MODEL = Path(os.environ.get("DANCEBUDDY_POSE_MODEL", REPO / "assets" / "pose_landmarker_full.task"))
ENV_FILE = Path(os.environ.get("DANCEBUDDY_ENV", REPO / ".env"))
MODEL = os.environ.get("DANCEBUDDY_MODEL", "anthropic/claude-fable-5.2")
RUNS = ROOT / "runs"
