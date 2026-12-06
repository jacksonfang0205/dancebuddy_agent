"""Perception tools. The agent picks which ones a request needs; none of them runs by itself.

  detect_pose      MediaPipe pose on a dance video -> keypoints, a dance score (kinematic beats, accents, move
                   units: beats.py) and the dancer's signals (signals.py), in runs/NAME. Needed to copy a dancer.
  detect_beats     the music only (music.py): tempo, beats, downbeats, strong beats from a song or a video's sound,
                   in runs/NAME/music.json. No pose.
  describe_segment a vision model looks at a few frames of a video between two times and says what happens there
                   (spins, floor work, a move MediaPipe may get wrong, a person hidden or out of the picture).
"""

from __future__ import annotations

import re
import time

from dancebuddy import llm
from dancebuddy.sandbox import ROOT

SPECS = {
    "detect_pose": llm.tool_spec(
        "detect_pose", "Track a dancer's body in a video (MediaPipe pose), then find the dance's kinematic beats, "
        "accents, move units and the dancer's signals, written to runs/NAME (about 1 s per second of video). Needed "
        "only to COPY a dancer's moves. Returns what it found.",
        {"type": "object", "properties": {"video": {"type": "string"},
                                          "name": {"type": "string", "description": "short run name, e.g. dance2"},
                                          "max_seconds": {"type": "number"}}, "required": ["video", "name"]}),
    "detect_beats": llm.tool_spec(
        "detect_beats", "Find the music's tempo, beats, downbeats and strong beats from sound alone (a song, or the "
        "sound track of a video; no pose), plus loudness per 2 s. Written to runs/NAME/music.json, which new_dance "
        "uses. Under a second.",
        {"type": "object", "properties": {"source": {"type": "string", "description": "audio or video file"},
                                          "name": {"type": "string", "description": "short run name"},
                                          "max_seconds": {"type": "number"}}, "required": ["source", "name"]}),
    "describe_segment": llm.tool_spec(
        "describe_segment", "A vision model looks at up to 6 frames of a video between start_s and end_s and "
        "describes what the person does (or answers `question`). Use it where numbers are not enough: to know what a "
        "dance is like before choosing, or where pose tracking may be wrong (turns, floor work, the person hidden). "
        "About 10 s and a few cents.",
        {"type": "object", "properties": {"video": {"type": "string"}, "start_s": {"type": "number"},
                                          "end_s": {"type": "number"},
                                          "frames": {"type": "integer", "description": "2-6, default 4"},
                                          "question": {"type": "string"}},
         "required": ["video", "start_s", "end_s"]}),
}


def _name(a: dict, default: str) -> str:
    return re.sub(r"[^A-Za-z0-9_-]", "", a.get("name") or "") or default


def detect_pose(a: dict) -> dict:
    from dancebuddy.agent.tools.perception.video import perceive
    from dancebuddy.agent.tools.workspace import resolve
    video = resolve(a["video"])
    if not video.exists():
        return {"error": f"no video at {video}"}
    name = _name(a, "dance")
    run = ROOT / "runs" / name
    src = run / "source.txt"
    if (run / "dance_score.json").exists() and src.exists() and src.read_text().strip() != str(video.resolve()):
        return {"error": f"runs/{name} already holds another video ({src.read_text().strip()}); pick another name"}
    t0 = time.time()
    score = perceive(video, run, a.get("max_seconds"))
    src.write_text(str(video.resolve()))
    return {"run": f"runs/{name}", "seconds": round(time.time() - t0, 1), "duration_s": score["duration_s"],
            "beats": len(score["beats"]), "accents": len(score["accents"]), "units": len(score["units"])}


def detect_beats(a: dict) -> dict:
    from dancebuddy.agent.tools.perception import music
    from dancebuddy.agent.tools.workspace import rel, resolve
    src = resolve(a["source"])
    if not src.exists():
        return {"error": f"no file at {src}"}
    try:
        res = music.detect_beats(src, a.get("max_seconds"))
    except RuntimeError as e:
        return {"error": str(e)}
    p = music.save(res, ROOT / "runs" / _name(a, src.stem))
    return {"saved": rel(p), "duration_s": res["duration_s"], "bpm": res["bpm"], "beats": len(res["beats_s"]),
            "first_beats_s": res["beats_s"][:8], "downbeats_s": res["downbeats_s"],
            "strong_beats_s": res["strong_beats_s"], "loudness_per_2s": res["loudness_per_2s"]}


DESCRIBE = """These are {k} frames of a video, from {a:.1f} s to {b:.1f} s (times in the labels), in order.
{question}
Answer in at most 6 short sentences, concretely (which arm, which way, how big, on which frame)."""


def describe_segment(a: dict, model: str | None = None) -> dict:
    import cv2
    import numpy as np
    from dancebuddy.agent.tools.workspace import resolve
    video = resolve(a["video"])
    if not video.exists():
        return {"error": f"no video at {video}"}
    s, e = float(a["start_s"]), float(a["end_s"])
    if e <= s:
        return {"error": "end_s must be after start_s"}
    k = int(min(6, max(2, a.get("frames") or 4)))
    cap = cv2.VideoCapture(str(video))
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    cells = []
    for t in np.linspace(s, e, k):
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(t * fps))
        ok, im = cap.read()
        if not ok:
            continue
        h = 360
        im = cv2.resize(im, (int(im.shape[1] * h / im.shape[0]), h), interpolation=cv2.INTER_AREA)
        cv2.putText(im, f"{t:.2f}s", (6, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 230), 2, cv2.LINE_AA)
        cells.append(im)
    cap.release()
    if not cells:
        return {"error": f"could not read frames between {s} and {e} s"}
    out = ROOT / ".cache" / "describe"
    out.mkdir(parents=True, exist_ok=True)
    path = out / f"{video.stem}_{s:.1f}_{e:.1f}.png"
    cv2.imwrite(str(path), np.hstack(cells))
    q = a.get("question") or "Describe the dance moves: arms, body, legs, turns, jumps, and anything hard to see."
    msg = [{"role": "user", "content": [{"type": "text", "text": DESCRIBE.format(k=len(cells), a=s, b=e, question=q)},
                                        llm.image_block(path)]}]
    resp = llm.call(msg, model=model, max_tokens=800)
    return {"description": resp["text"], "frames_image": str(path.relative_to(ROOT)),
            "cost_usd": float((resp.get("usage") or {}).get("cost") or 0.0)}
