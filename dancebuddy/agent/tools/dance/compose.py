"""A dance with no dancer: new_dance makes a run the agent composes itself (no pose, no copy).

The run looks like a perceived one, so open_dance and the dance tools work on it, but the "dancer" stands still:
the copy adds nothing and every motion comes from the plan (layers, moves, emphasis, groove). The beats come from
music when there is some (detect_beats wrote runs/NAME/music.json, or a song is given here), else from a tempo.
Accents are the music's strong beats (or the downbeats), so the accent check asks the dance to hit the music.
"""

from __future__ import annotations

import json
import re
from pathlib import Path

import numpy as np

from dancebuddy.sandbox import ROOT

FPS = 30.0


def standing_keypoints(n: int, fps: float = FPS) -> dict:
    from dancebuddy.evaluation.synth import REST
    world = np.zeros((n, 33, 3))
    for j, p in REST.items():
        world[:, j] = p
    image = world.copy()
    image[..., 0] = 0.5 + world[..., 0] * 0.68
    image[..., 1] = 0.52 + world[..., 1] * 0.38
    return {"world": world, "image": image, "visibility": np.ones((n, 33)), "fps": fps}


def compose_score(n: int, fps: float, beats: list[int], accents: list[int], source: str, bpm: float,
                  music: str | None, unit_beats: int = 8) -> dict:
    from dancebuddy.agent.tools.perception.signals import compute_signals, signal_stats
    cuts = [0] + [max(0, b - 2) for b in beats[unit_beats::unit_beats] if b < n - fps] + [n]
    cuts = sorted(set(cuts))
    units = []
    for i, (s, e) in enumerate(zip(cuts[:-1], cuts[1:])):
        e -= 1
        units.append({"id": i, "start": int(s), "end": int(e), "start_s": round(s / fps, 2), "end_s": round(e / fps, 2),
                      "accents": [a for a in accents if s <= a <= e], "beats": [b for b in beats if s <= b <= e],
                      "label": "free (no dancer)", "dominant_regions": [], "region_share": {},
                      "features": {"beats": len([b for b in beats if s <= b <= e])}})
    kp = standing_keypoints(n, fps)
    sig = compute_signals(kp)
    return {"source": source, "mode": "compose", "music": music, "bpm": bpm, "fps": fps, "n_frames": n,
            "duration_s": round(n / fps, 2), "beats": beats, "accents": accents, "units": units,
            "signals": {k: [0.0] * n for k in sig}, "signal_stats": signal_stats(sig),
            "motion_energy": [1.0] * n}


NEW_DANCE_SPEC = {
    "type": "function", "function": {
        "name": "new_dance",
        "description": "Start a dance with no dancer to copy, for you to compose: writes runs/NAME as a run that "
                       "open_dance can open, with the character standing still on a beat grid. The beats come from "
                       "the music (runs/NAME/music.json from detect_beats, or `music`, a song or a video's sound) or "
                       "from `bpm` when there is no music. Accents = the music's strong beats (or every downbeat "
                       "without music). Units are 8 beats long.",
        "parameters": {"type": "object", "properties": {
            "name": {"type": "string", "description": "short run name"},
            "music": {"type": "string", "description": "audio or video file whose sound to dance to (optional)"},
            "bpm": {"type": "number", "description": "tempo without music (default 110)"},
            "seconds": {"type": "number", "description": "length (default: the music's, else 10 s; at most 30)"}},
            "required": ["name"]}}}


def new_dance(a: dict) -> dict:
    from dancebuddy.agent.tools.perception import music as music_mod
    from dancebuddy.agent.tools.workspace import rel, resolve
    name = re.sub(r"[^A-Za-z0-9_-]", "", a["name"]) or "free"
    run = ROOT / "runs" / name
    if (run / "dance_score.json").exists():
        old = json.loads((run / "dance_score.json").read_text())
        if old.get("mode") != "compose":
            return {"error": f"runs/{name} holds a perceived dancer; pick another name"}
    mus = None
    if a.get("music"):
        src = resolve(a["music"])
        if not src.exists():
            return {"error": f"no file at {src}"}
        try:
            mus = music_mod.detect_beats(src, a.get("seconds"))
        except RuntimeError as e:
            return {"error": str(e)}
        music_mod.save(mus, run)
    elif (run / "music.json").exists():
        mus = json.loads((run / "music.json").read_text())
    seconds = float(a.get("seconds") or (mus["duration_s"] if mus else 10.0))
    seconds = min(seconds, 30.0)
    n = int(round(seconds * FPS))
    if mus:
        bpm = float(mus["bpm"])
        beats = [int(round(t * FPS)) for t in mus["beats_s"] if t * FPS < n]
        accents = [int(round(t * FPS)) for t in mus["strong_beats_s"] if t * FPS < n]
        if len(accents) < 2:
            accents = [int(round(t * FPS)) for t in mus["downbeats_s"] if t * FPS < n]
        source = mus["source"]
    else:
        bpm = float(a.get("bpm") or 110.0)
        period = 60.0 / bpm
        beats = [int(round(t * FPS)) for t in np.arange(0.5, seconds, period)]
        accents = beats[::4]
        source = ""
    accents = [x for x in accents if x >= 0.3 * FPS]  # nothing can hit a beat in the first moment
    run.mkdir(parents=True, exist_ok=True)
    kp = standing_keypoints(n)
    np.savez_compressed(run / "keypoints.npz", **{k: v for k, v in kp.items()})
    score = compose_score(n, FPS, beats, accents, source, bpm, source or None)
    (run / "dance_score.json").write_text(json.dumps(score, indent=1))
    (run / "source.txt").write_text(source)
    return {"run": rel(run), "mode": "compose (no dancer: every motion comes from your plan)", "bpm": round(bpm, 1),
            "duration_s": score["duration_s"], "beats": len(beats), "accents": len(accents),
            "units": len(score["units"]), "music": source or None,
            "next": f"open_dance(run='{rel(run)}', character=...)"}
