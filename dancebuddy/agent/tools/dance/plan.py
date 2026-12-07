"""The agent's plan for copying a dancer onto a character: the decisions, not the keyframes.

The copy itself (retarget.py, legs.py) is deterministic. The plain copy (no plan, or every knob at its default)
moves only what the character has: its arms follow the dancer's arms and its body the dancer's torso. Everything
the character cannot copy is the plan's decision: whether and how each leg event is translated, the squats, the
slide across the floor, the groove on the beat, the body following the arms, the head moved onto the upper body.
The plan sets these per move unit, and which accents get an extra emphasis move.

  units[]     body (x dancer's torso turn/tilt/lean), arms (x how far the arms move from their rest pose),
              groove (x beat wiggle), head (x the dancer's head nods and tilts moved onto the upper body),
              travel (x the slide across the floor), squat (x the dancer's squats and rises as squash and
              stretch), follow (x the body leaning after the higher arm)
  legs[]      leg events to translate (index from get_leg_events), each at a size and optionally styled (put on an
              accent, wind-up, time in the air, landing, held or snapped kick); events not listed are not shown

rule_plan() is the hand-written pipeline as a fixed plan: every leg event translated, groove, squats, travel and
follow at full size in every unit. It is a baseline, not a starting point for the agent.
  emphasis[]  an extra move on an accent frame: squash, hop, nod, tilt_left, tilt_right, twist
  moves       the agent's own moves, as lines of code (moves.py): a pose for an arm or the body at a time
  layers[]    motions that are not in the dance, over a time window: spin, bounce, sway, still, freeze
              (for requests such as "keep spinning" or "just bounce to the beat")
"""

from __future__ import annotations

import numpy as np

from dancebuddy.agent.tools.perception.beats import smooth

KNOBS = {  # name: (default, min, max, meaning)
    "body": (1.0, 0.0, 1.6, "x the dancer's torso turn / side tilt / lean (still softly limited by the character)"),
    "arms": (1.0, 0.5, 1.4, "x how far the arms move away from their rest pose (>1 exaggerates)"),
    "groove": (0.0, 0.0, 2.0, "x the beat-synced wiggle of the soft body (0 = none)"),
    "head": (0.0, 0.0, 1.5, "x the dancer's head nods and tilts, moved onto the upper body (the character has no neck)"),
    "travel": (0.0, 0.0, 1.5, "x how far the character slides across when the dancer moves across the floor"),
    "squat": (0.0, 0.0, 1.6, "x the dancer's squats and rises (hip height), shown as squash and stretch of the body"),
    "follow": (0.0, 0.0, 1.5, "x the body leaning toward the higher arm a moment later (arms lead, body follows)"),
}
RULE_KNOBS = {"body": 1.0, "arms": 1.0, "groove": 1.0, "head": 0.0, "travel": 1.0, "squat": 1.0, "follow": 1.0}
EMPHASIS_MOVES = {  # move: (what it does, full size)
    "squash": ("the body squashes on the accent", 0.15),
    "hop": ("a small hop landing on the accent (body heights)", 0.12),
    "nod": ("the upper body nods forward on the accent (deg)", 20.0),
    "tilt_left": ("the body tilts to the character's left on the accent (deg)", 15.0),
    "tilt_right": ("the body tilts to the character's right on the accent (deg)", 15.0),
    "twist": ("the body twists on the accent (deg)", 25.0),
}

LAYERS = {  # type: (what it does, default size, size unit)
    "spin": ("the whole body keeps turning round; rate = turns per second (default 0.5); ends facing the camera",
             None, None),
    "bounce": ("the body hops up between beats and lands on each beat", 0.06, "body heights"),
    "sway": ("the body rocks side to side, one side per beat", 12.0, "deg"),
    "still": ("the copy is switched off: the body stays upright, the arms rest as modelled; other layers still play", None, None),
    "freeze": ("the character holds the pose it has at the start of the window", None, None),
}
LAYER_SCHEMA = {"type": "object", "properties": {
    "type": {"type": "string", "enum": list(LAYERS)},
    "start_s": {"type": "number", "minimum": 0}, "end_s": {"type": "number", "minimum": 0},
    "rate": {"type": "number", "minimum": 0.1, "maximum": 3.0, "description": "spin: turns per second"},
    "direction": {"type": "string", "enum": ["left", "right"], "description": "spin: which way (default left)"},
    "size": {"type": "number", "minimum": 0.0, "description": "bounce: body heights (default 0.06, at most 0.2); "
             "sway: degrees (default 12, at most 25)"}},
    "required": ["type", "start_s", "end_s"]}

PLAN_SCHEMA = {
    "type": "object",
    "properties": {
        "units": {"type": "array", "items": {
            "type": "object",
            "properties": {
                "unit_id": {"type": "integer"},
                "intent": {"type": "string", "description": "one sentence: what the dancer does here and how the character shows it"},
                **{k: {"type": "number", "minimum": v[1], "maximum": v[2], "description": v[3]} for k, v in KNOBS.items()},
            },
            "required": ["unit_id", "intent"]}},
        "legs": {"type": "array", "items": {
            "type": "object",
            "properties": {
                "index": {"type": "integer", "description": "leg event index from get_leg_events"},
                "skip": {"type": "boolean", "description": "not shown (same as leaving the event out)"},
                "size": {"type": "number", "minimum": 0.3, "maximum": 1.6,
                         "description": "x the event's standard translation (default 1)"},
                "hit": {"type": "integer", "description": "frame (an accent) to put the key moment on: a jump's "
                        "landing, a kick's full lean, a step's bob (moved at most 0.25 s)"},
                "windup": {"type": "number", "minimum": 0.0, "maximum": 2.0,
                           "description": "jump: x the wind-up squash before take-off (0 none, default 1)"},
                "hang": {"type": "number", "minimum": 0.6, "maximum": 1.6,
                         "description": "jump: x the time in the air (default 1)"},
                "landing": {"type": "string", "enum": ["soft", "heavy", "bounce"],
                            "description": "jump: soft (default: squash, small rebound), heavy (deeper, held, no "
                                           "rebound), bounce (a second small hop)"},
                "kick": {"type": "string", "enum": ["held", "snap"],
                         "description": "kick: held (default: eased in, held while the leg is out) or snap (a quick "
                                        "lean at the peak and back)"},
            },
            "required": ["index"]}},
        "emphasis": {"type": "array", "items": {
            "type": "object",
            "properties": {
                "frame": {"type": "integer", "description": "accent frame (from get_dance_score)"},
                "move": {"type": "string", "enum": list(EMPHASIS_MOVES)},
                "size": {"type": "number", "minimum": 0.1, "maximum": 1.0, "description": "fraction of the move's full size"},
            },
            "required": ["frame", "move"]}},
        "moves": {"type": "string", "description": "the agent's own moves: lines of arm(...), body(...), hit(...) "
                  "calls (see get_plan_format); they take over from the copy around their times"},
        "layers": {"type": "array", "items": LAYER_SCHEMA,
                   "description": "motions that are not in the dance (see get_plan_format)"},
        "summary": {"type": "string"},
    },
    "required": ["units"],
}


def default_plan(score: dict) -> dict:
    return {"units": [{"unit_id": u["id"], "intent": "plain copy", **{k: v[0] for k, v in KNOBS.items()}}
                      for u in score["units"]], "legs": [], "emphasis": []}


def rule_plan(score: dict, n_events: int) -> dict:
    """The hand-written pipeline as a fixed plan: the same rules in every unit, every leg event translated."""
    return {"units": [{"unit_id": u["id"], "intent": "rules", **RULE_KNOBS} for u in score["units"]],
            "legs": [{"index": i} for i in range(n_events)], "emphasis": []}


def knob_curves(plan: dict | None, score: dict | None, n: int, fps: float) -> dict[str, np.ndarray]:
    """Per-frame value of each knob; units blend into each other over ~0.15 s."""
    out = {k: np.full(n, v[0], float) for k, v in KNOBS.items()}
    if not plan or not score:
        return out
    by_id = {u["unit_id"]: u for u in plan.get("units", [])}
    for u in score["units"]:
        p = by_id.get(u["id"], {})
        s, e = max(0, u["start"]), min(n, u["end"] + 1)
        for k, (d, lo, hi, _) in KNOBS.items():
            out[k][s:e] = float(np.clip(p.get(k, d), lo, hi))
    sig = max(1.0, 0.15 * fps / 2)
    return {k: smooth(v, sig) for k, v in out.items()}


def leg_overrides(plan: dict | None) -> dict[int, dict]:
    if not plan:
        return {}
    out = {}
    for x in plan.get("legs", []):
        ov = {"skip": bool(x.get("skip", False)), "size": float(np.clip(x.get("size", 1.0), 0.3, 1.6))}
        if x.get("hit") is not None:
            ov["hit"] = int(x["hit"])
        if x.get("windup") is not None:
            ov["windup"] = float(np.clip(x["windup"], 0.0, 2.0))
        if x.get("hang") is not None:
            ov["hang"] = float(np.clip(x["hang"], 0.6, 1.6))
        if x.get("landing") in ("soft", "heavy", "bounce"):
            ov["landing"] = x["landing"]
        if x.get("kick") in ("held", "snap"):
            ov["kick"] = x["kick"]
        out[int(x["index"])] = ov
    return out


def emphasis_curves(plan: dict | None, n: int, fps: float, height: float) -> dict[str, np.ndarray]:
    """Extra accent moves: quick attack landing on the accent frame, then a release."""
    out = {k: np.zeros(n) for k in ("squash", "lift", "nod", "tilt", "twist")}
    if not plan:
        return out
    t = np.arange(n)
    attack, release = max(1.0, 0.08 * fps), max(2.0, 0.25 * fps)
    for em in plan.get("emphasis", []):
        f, move = int(em["frame"]), em["move"]
        if move not in EMPHASIS_MOVES or not 0 <= f < n:
            continue
        size = float(np.clip(em.get("size", 0.6), 0.1, 1.0)) * EMPHASIS_MOVES[move][1]
        env = np.where(t <= f, np.exp(-0.5 * ((t - f) / attack) ** 2), np.exp(-(t - f) / release))
        if move == "squash":
            out["squash"] += size * env
        elif move == "hop":  # in the air before the accent, landing on it
            out["lift"] += size * np.where(t <= f, np.exp(-0.5 * ((t - (f - attack * 1.5)) / attack) ** 2), 0)
        elif move == "nod":
            out["nod"] += size * env
        elif move == "tilt_left":
            out["tilt"] += size * env
        elif move == "tilt_right":
            out["tilt"] -= size * env
        elif move == "twist":
            out["twist"] += size * env
    return out


def _window(n: int, fps: float, s: float, e: float, ramp: float = 0.25) -> np.ndarray:
    x = np.arange(n) / fps
    w = np.clip(np.minimum((x - s) / ramp + 1, (e - x) / ramp + 1), 0, 1)  # full inside [s, e], ramps outside
    return w * w * (3 - 2 * w)


def layer_curves(plan: dict | None, n: int, fps: float, beats: list[int] | None = None) -> dict:
    """Per frame: added turn (deg), lift (body heights), tilt (deg), squash; `still` (0..1, the copy switched off);
    freeze windows as (start, end) frames."""
    z = np.zeros(n)
    out = {"turn": z.copy(), "lift": z.copy(), "tilt": z.copy(), "squash": z.copy(), "still": z.copy(),
           "freeze": []}
    layers = (plan or {}).get("layers") or []
    if not layers:
        return out
    if beats and len(beats) >= 2:
        b = sorted(int(x) for x in beats)
        period = float(np.median(np.diff(b)))
        xs = np.r_[b[0] - period * 50, b, b[-1] + period * 50]
        phase = np.interp(np.arange(n), xs, np.r_[-50, np.arange(len(b)), len(b) - 1 + 50])
    else:
        phase = np.arange(n) / (0.5 * fps)  # 120 bpm
    for ly in layers:
        s, e = float(ly["start_s"]), float(ly["end_s"])
        if e <= s:
            continue
        kind = ly["type"]
        if kind == "spin":
            speed = _window(n, fps, s, e, 0.3)
            rate = float(np.clip(ly.get("rate", 0.5), 0.1, 3.0))
            angle = np.cumsum(speed) / fps * rate * 360.0
            total = angle[-1]
            if total > 1e-6:  # end facing the camera: a whole number of turns
                angle *= max(1, round(total / 360.0)) * 360.0 / total
            out["turn"] += (-1.0 if ly.get("direction") == "right" else 1.0) * angle
        elif kind == "bounce":
            w = _window(n, fps, s, e, 0.15)
            size = float(np.clip(ly.get("size", LAYERS["bounce"][1]), 0.0, 0.2))
            frac = phase % 1.0
            out["lift"] += w * size * np.sin(np.pi * frac)
            out["squash"] += w * 0.6 * np.exp(-0.5 * (np.minimum(frac, 1 - frac) / 0.08) ** 2) * min(0.15, size * 1.5)
        elif kind == "sway":
            w = _window(n, fps, s, e, 0.3)
            size = float(np.clip(ly.get("size", LAYERS["sway"][1]), 0.0, 25.0))
            out["tilt"] += w * size * np.sin(np.pi * phase)
        elif kind == "still":
            out["still"] = np.maximum(out["still"], _window(n, fps, s, e, 0.3))
        elif kind == "freeze":
            a, b2 = int(round(s * fps)), int(round(e * fps))
            if 0 <= a < n:
                out["freeze"].append((a, min(n - 1, b2)))
    return out


def apply_freeze(channels: dict, windows: list, fps: float) -> None:
    """Hold every channel at its value at the start of each window (blending out over ~0.2 s), in place."""
    if not windows:
        return
    first = next(iter(channels.values()))
    n = len(first)
    ramp = max(1, int(round(0.2 * fps)))
    for a, b in windows:
        w = np.zeros(n)
        w[a:b + 1] = 1.0
        tail = np.arange(1, ramp + 1)
        idx = b + tail
        ok = idx < n
        w[idx[ok]] = 1.0 - tail[ok] / (ramp + 1)
        for name, vals in channels.items():
            arr = np.asarray(vals, float)
            held = arr[a]
            arr = arr.reshape(n, -1)
            held = np.reshape(held, (1, -1))
            if name.endswith(".quat"):  # q and -q are the same turn: blend along the short way
                held = np.where((arr @ held.T) < 0, -held, held)
            arr = (1 - w[:, None]) * arr + w[:, None] * held
            if name.endswith(".quat"):
                arr /= np.linalg.norm(arr, axis=1, keepdims=True)
            arr = arr.reshape(np.shape(vals))
            channels[name] = np.round(arr, 5).tolist()
