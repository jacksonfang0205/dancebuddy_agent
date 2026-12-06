"""Perception as tools: the music-only beat tracker, a composed (no dancer) run, and the tools offered."""

import subprocess

import numpy as np
import pytest

from dancebuddy.agent.tools.perception import music


def test_beats_on_a_click_track(tmp_path):
    sr, bpm, secs = music.SR, 120.0, 8.0
    y = np.zeros(int(sr * secs), np.float32)
    for t in np.arange(0.25, secs, 60 / bpm):
        i = int(t * sr)
        y[i:i + 400] += np.random.default_rng(0).normal(0, 0.5, 400).astype(np.float32)
    raw = tmp_path / "clicks.f32"
    raw.write_bytes(y.tobytes())
    wav = tmp_path / "clicks.wav"
    if subprocess.run(["ffmpeg", "-v", "error", "-f", "f32le", "-ar", str(sr), "-ac", "1", "-i", str(raw), str(wav)]
                      ).returncode != 0:
        pytest.skip("no ffmpeg")
    res = music.detect_beats(wav)
    assert abs(res["bpm"] - bpm) < 6
    gaps = np.diff(res["beats_s"])
    assert abs(np.median(gaps) - 0.5) < 0.03


def test_new_dance_has_no_dancer(tmp_path, monkeypatch):
    from dancebuddy.agent.tools.dance import compose
    monkeypatch.setattr(compose, "ROOT", tmp_path)
    res = compose.new_dance({"name": "free", "bpm": 120, "seconds": 6})
    assert res["beats"] >= 10 and res["accents"] >= 2
    score = __import__("json").loads((tmp_path / "runs" / "free" / "dance_score.json").read_text())
    assert score["mode"] == "compose" and all(a >= 9 for a in score["accents"])


def test_director_offers_the_perception_tools():
    from dancebuddy.agent.session import AgentSession
    from dancebuddy.agent.tools import build_tools
    names = {s["function"]["name"] for s in build_tools(AgentSession()).specs()}
    assert {"detect_pose", "detect_beats", "describe_segment", "new_dance"} <= names
    assert "perceive_dance" not in names
