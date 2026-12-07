"""Fast tests: no model calls, no Blender. Run with `uv run pytest`."""

import json
from pathlib import Path

import pytest

from dancebuddy import llm
from dancebuddy.agent.tools.perception.video import build_dance_score, load_keypoints
from dancebuddy.evaluation.baselines.planner import agent
from dancebuddy.evaluation.baselines.planner.checks import metrics, run_checks
from dancebuddy.evaluation.baselines.planner.primitives import compile_plan
from dancebuddy.evaluation.baselines.pose_copy import pose_copy
from dancebuddy.evaluation.synth import make

ROOT = Path(__file__).resolve().parent.parent
CARD = {"name": "capsule", "root_bone": "root",
        "bones": [{"name": n} for n in ("root", "lower", "upper", "top")],
        "limits": {"lean": 35, "twist": 45, "sway": 35, "lift": 0.35, "squash": 0.35}}
PLAN = json.loads((ROOT / "dancebuddy" / "evaluation" / "baselines" / "planner" / "examples" / "handwritten_plan_synth.json").read_text())


@pytest.fixture(scope="module")
def synth(tmp_path_factory):
    d = make(tmp_path_factory.mktemp("synth"))
    kp = load_keypoints(d / "keypoints.npz")
    return kp, build_dance_score(kp)


def test_accents_match_the_synthetic_beats(synth):
    _, score = synth
    truth = [round((0.5 + i * 60 / 110) * 30) for i in range(22)]
    hits = sum(any(abs(a - t) <= 3 for a in score["accents"]) for t in truth)
    assert hits / len(truth) >= 0.75
    assert len(score["units"]) == 6


def test_handwritten_plan_passes_checks(synth):
    _, score = synth
    res = run_checks(compile_plan(PLAN, score, CARD), score, CARD)
    assert res["passed"], res["checks"]


def test_pose_copy_loses_arm_sections(synth):
    kp, score = synth
    m = metrics(pose_copy(kp, CARD), score, CARD)
    assert m["idle_units"] >= 2 and m["accent_recall"] < 0.5


def test_limit_violation_is_reported(synth):
    _, score = synth
    bad = json.loads(json.dumps(PLAN))
    bad["units"][0]["primitives"][0]["amplitude"] = 80
    res = run_checks(compile_plan(bad, score, CARD), score, CARD)
    assert not res["checks"]["limits"]["passed"]


def test_agent_revises_after_failed_check(synth, tmp_path, monkeypatch):
    _, score = synth
    bad = json.loads(json.dumps(PLAN))
    bad["units"][0]["primitives"][0]["amplitude"] = 80
    script = iter([
        {"text": "", "tool_calls": [{"id": "a", "name": "get_dance_score", "arguments": {}}]},
        {"text": "", "tool_calls": [{"id": "b", "name": "submit_plan", "arguments": bad}]},
        {"text": "", "tool_calls": [{"id": "c", "name": "submit_plan", "arguments": PLAN}]},
        {"text": "done", "tool_calls": []},
    ])
    monkeypatch.setattr(llm, "call", lambda *a, **k: next(script))
    summary = agent.run_agent(score, CARD, tmp_path)
    assert summary["attempts"] == 2 and summary["passed"] and summary["best_attempt"] == 2


def test_cut_out_finds_the_character_on_a_plain_background(tmp_path):
    from dancebuddy.agent.tools.character.puppet import cut_out
    info = cut_out(ROOT / "assets" / "sample_character.png", tmp_path / "char")
    filled = sum(map(sum, info["grid"])) / (info["rows"] * info["cols"])
    assert 0.5 < filled < 0.95 and info["height_px"] > info["width_px"]


def test_follow_tracks_the_dancer_signal(synth):
    import numpy as np
    from dancebuddy.agent.tools.perception.signals import normalized

    _, score = synth
    unit = score["units"][2]  # torso-twist section
    plan = {"units": [{"unit_id": 2, "intent": "copy the twist", "primitives": [
        {"primitive": "follow", "signal": "torso_twist", "channel": "twist", "bones": ["upper"], "amplitude": 30}]}]}
    curve = np.array(compile_plan(plan, score, CARD)["channels"]["upper.twist"])
    s, e = unit["start"] + 5, unit["end"] - 5
    target = normalized(score, "torso_twist")[s:e]
    assert np.corrcoef(curve[s:e], target)[0, 1] > 0.95
    assert abs(curve[:unit["start"] - 10]).max() < 1e-6  # nothing outside the unit (beyond the fade)


def test_follow_needs_a_valid_signal(synth):
    _, score = synth
    for p in ({"primitive": "follow", "channel": "twist", "bones": ["upper"], "amplitude": 20},
              {"primitive": "follow", "signal": "no_such", "channel": "twist", "bones": ["upper"], "amplitude": 20}):
        with pytest.raises(ValueError):
            compile_plan({"units": [{"unit_id": 0, "intent": "x", "primitives": [p]}]}, score, CARD)


def test_get_dance_signals_tool(synth, tmp_path, monkeypatch):
    _, score = synth
    seen = {}
    script = iter([
        {"text": "", "tool_calls": [{"id": "a", "name": "get_dance_signals", "arguments": {}}]},
        {"text": "", "tool_calls": [{"id": "b", "name": "submit_plan", "arguments": PLAN}]},
        {"text": "done", "tool_calls": []},
    ])

    def fake_call(messages, *a, **k):
        tool_msgs = [m for m in messages if m.get("role") == "tool"]
        if tool_msgs and "signals" not in seen:
            seen["signals"] = json.loads(tool_msgs[0]["content"])
        return next(script)

    monkeypatch.setattr(llm, "call", fake_call)
    agent.run_agent(score, CARD, tmp_path)
    reply = seen["signals"]
    assert "torso_twist" in reply["signals"] and len(reply["units"]) == len(score["units"])
    assert "torso_twist" in reply["units"][2]["most_active_signals"]


def test_pixel_metric_finds_hits_in_rendered_frames(synth):
    import numpy as np
    from dancebuddy.evaluation.metrics.pixels import motion_from_frames, pixel_metrics

    _, score = synth
    n, acc = score["n_frames"], score["accents"]
    # a square that darts to the other side before each accent and stops dead on it (ease-out move)
    pos, side, prev = np.zeros(n), 0.0, 0
    for a in acc:
        start = max(prev, a - 6)
        pos[prev:start] = side
        new = 50.0 - side
        t = np.linspace(0, 1, a - start + 1)
        pos[start:a + 1] = side + (new - side) * (1 - (1 - t) ** 2)
        side, prev = new, a + 1
    pos[prev:] = side
    frames = []
    for i in range(n):
        img = np.full((90, 160, 3), 255, np.uint8)
        img[30:60, 40 + int(pos[i]):70 + int(pos[i])] = 0
        frames.append(img)
    good = pixel_metrics(motion_from_frames(frames), score)
    still = pixel_metrics(motion_from_frames([frames[0]] * n), score)
    assert good["px_accent_recall"] >= 0.6
    assert still["px_accent_recall"] == 0 and still["px_hits"] == 0


def test_follow_plan_keeps_hits_in_other_units(synth):
    # continuous follow motion in units 2-3 must not hide the hops of units 4-5
    _, score = synth
    plan = json.loads((ROOT / "dancebuddy" / "evaluation" / "baselines" / "planner" / "examples" / "handwritten_plan_synth_follow.json").read_text())
    res = run_checks(compile_plan(plan, score, CARD), score, CARD)
    assert res["passed"], res["checks"]
    assert not [u for u in res["units"] if u["unit_id"] in (4, 5)]


def test_unit_report_names_the_failing_units(synth):
    kp, score = synth
    res = run_checks(pose_copy(kp, CARD), score, CARD)
    bad = {u["unit_id"] for u in res["units"]}
    assert bad and all(u["problems"] for u in res["units"])
    assert bad <= {u["id"] for u in score["units"]}


def test_copy_raises_the_arm_the_dancer_raises(synth):
    import numpy as np
    from scipy.spatial.transform import Rotation as Rot

    from dancebuddy.agent.tools.perception.video import L_EL, L_SH, L_WR
    from dancebuddy.agent.tools.dance.retarget import retarget

    kp, _ = synth
    kp = {**kp, "world": kp["world"].copy(), "image": kp["image"].copy()}
    w, im = kp["world"], kp["image"]
    half = len(w) // 2
    for i in range(len(w)):  # y points down in both: first half arm hanging, second half arm straight up
        d = 1 if i < half else -1
        w[i, L_EL] = w[i, L_SH] + [0, 0.28 * d, 0]
        w[i, L_WR] = w[i, L_SH] + [0, 0.55 * d, 0]
        im[i, L_EL] = im[i, L_SH] + [0, 0.12 * d, 0]
        im[i, L_WR] = im[i, L_SH] + [0, 0.24 * d, 0]
    rig = json.loads((ROOT / "assets" / "plush_soft_rig.json").read_text())
    curves = retarget(kp, rig)
    assert all(len(v) == curves["n_frames"] for v in curves["channels"].values())
    q = np.array(curves["channels"]["arm_L_1.quat"])
    assert np.allclose(np.linalg.norm(q, axis=1), 1, atol=1e-3)
    mat = {b["name"]: Rot.from_matrix(np.array(b["matrix"])) for b in rig["bones"]}
    rot = Rot.from_quat(q[:, [1, 2, 3, 0]])
    if "arm_L_0.quat" in curves["channels"]:  # the shoulder takes part of the turn: compose it
        q0 = np.array(curves["channels"]["arm_L_0.quat"])
        sh = mat["arm_L_0"] * Rot.from_quat(q0[:, [1, 2, 3, 0]]) * mat["arm_L_0"].inv()
    else:
        sh = Rot.identity(len(q))
    direction = (sh * mat["arm_L_1"] * rot).apply([0, 1, 0])  # bone axis in armature space
    down, up = direction[half // 2], direction[half + half // 2]
    # hanging (along the side of the egg, as in the model: straight down would go through its belly) vs raised
    assert down[2] < -0.65 and up[2] > 0.5
    assert up[1] < 0  # raised arm stays in front of the hair


def test_legs_become_hops_leans_and_squash(synth):
    import numpy as np
    from dancebuddy.agent.tools.dance.legs import translate
    from dancebuddy.agent.tools.perception.signals import compute_signals

    kp, _ = synth
    n = len(kp["world"])
    sig = {k: np.zeros(n) for k in ("floor_lift_L", "floor_lift_R")}
    sig["floor_lift_L"][40:50] = sig["floor_lift_R"][40:50] = 0.5   # a jump
    sig["floor_lift_R"][100:115] = np.r_[np.linspace(0.05, 0.5, 8), np.linspace(0.5, 0.05, 7)]  # a right kick
    sig["floor_lift_L"][200:204] = 0.12                              # a left step
    signals = {**compute_signals(kp), **sig}
    none = translate(kp, signals)                               # the plain copy: no event is shown
    assert not none["lift"].any() and not none["tilt"].any()
    out = translate(kp, signals, {i: {} for i in range(len(none["events"]))})  # every event, standard size
    kinds = [(e["type"], e["side"]) for e in out["events"]]
    assert ("jump", None) in kinds and ("kick", "R") in kinds and ("step", "L") in kinds
    assert out["lift"][40:50].max() > 0.08                      # a visible hop
    assert out["squash"][51:60].max() > 0.05                    # squash on landing
    assert out["tilt"][100:115].max() > 8                       # lean away from the right leg (toward its left)
    assert out["tilt"][103:113].min() > 0.8 * out["tilt"].max()  # held while the leg is out, not a brief bump
    assert out["lean_shift"][100:115].max() > 0.03              # sliding that way
    up = int(np.argmax(out["lift"][30:50] > 0.01)) + 30
    assert out["lift"][40:50].argmax() + 40 - up > 49 - out["lift"][40:50].argmax() - 40  # rises slower than it falls


def test_default_copy_plan_is_the_plain_copy(synth):
    import numpy as np
    from dancebuddy.agent.tools.dance.plan import default_plan
    from dancebuddy.agent.tools.dance.retarget import retarget

    kp, score = synth
    rig = json.loads((ROOT / "assets" / "plush_soft_rig.json").read_text())
    a = retarget(kp, rig, beats=score["beats"], score=score)["channels"]
    b = retarget(kp, rig, beats=score["beats"], score=score, plan=default_plan(score))["channels"]
    assert all(np.allclose(a[k], b[k]) for k in a)


def test_plain_copy_moves_only_arms_and_torso_and_rules_add_the_rest(synth):
    import numpy as np
    from dancebuddy.agent.tools.dance.plan import rule_plan
    from dancebuddy.agent.tools.dance.retarget import retarget

    kp, score = synth
    rig = json.loads((ROOT / "assets" / "plush_soft_rig.json").read_text())
    plain = retarget(kp, rig, beats=score["beats"], score=score)
    assert not np.any(plain["channels"]["root.squash"])          # no groove pulse, squats or leg squash
    assert not np.any(np.asarray(plain["channels"]["root.loc"])[:, 0])  # no slide across
    rules = retarget(kp, rig, beats=score["beats"], score=score,
                     plan=rule_plan(score, len(plain["leg_events"])))
    assert np.abs(np.asarray(rules["channels"]["root.squash"])).max() > 0.01


def test_agent_revises_and_keeps_the_best(synth, tmp_path, monkeypatch):
    from dancebuddy.agent.session import plan_dance as run_agent
    from dancebuddy.agent.tools.dance.plan import default_plan

    kp, score = synth
    rig = json.loads((ROOT / "assets" / "plush_soft_rig.json").read_text())
    spec = json.loads((ROOT / "assets" / "plush_motion_spec.json").read_text())
    first = default_plan(score)
    second = json.loads(json.dumps(first))
    second["units"][0]["head"] = 1.0
    second["emphasis"] = [{"frame": score["accents"][0], "move": "squash", "size": 0.8}]
    seen = []
    script = iter([
        {"text": "", "tool_calls": [{"id": "a", "name": "get_dance_score", "arguments": {}},
                                    {"id": "b", "name": "get_leg_events", "arguments": {}}]},
        {"text": "", "tool_calls": [{"id": "c", "name": "submit_plan", "arguments": first}]},
        {"text": "", "tool_calls": [{"id": "d", "name": "submit_plan", "arguments": second}]},
        {"text": "done", "tool_calls": []},
    ])

    def fake(messages, *a, **k):
        seen.append(messages[-1])
        return next(script)

    monkeypatch.setattr(llm, "call", fake)
    summary = run_agent(kp, score, rig, spec, tmp_path)
    assert summary["attempts"] == 2
    report = json.loads(seen[2]["content"])          # what the model saw after its first plan
    assert "checks" in report and "units" in report
    assert (tmp_path / "curves.json").exists() and (tmp_path / "plan.json").exists()


def test_hands_ball_up_for_raised_bent_arms():
    """Motion spec: fists for raised, bent arms; open hands when the arm hangs, reaches out or lies across."""
    import numpy as np
    from dancebuddy.agent.tools.dance.retarget import elbow_amount, fist_amount
    out, up, down, across = map(np.array, ((1.0, 0, 0), (0, 0, 1.0), (0, 0, -1.0), (-1.0, 0, 0)))
    assert fist_amount(out, up) > 0.95                 # upper arm out, forearm up: a soft elbow and a fist
    assert elbow_amount(out, up) == 1.0
    assert fist_amount(down, down) == 0.0              # hanging
    assert fist_amount(out, out) == 0.0                # reaching out
    assert fist_amount(out, across) == 0.0             # across the chest
    assert 0.4 < fist_amount(up, up) < 0.8             # straight up: partly closed
    assert elbow_amount(out, (0.95, 0, 0.3)) == 0.0    # a small bend stays one curve


def test_soft_arm_is_a_round_arc_that_keeps_its_length():
    """An arm bends as one circular arc (no crease) and its arc keeps the arm's length."""
    import numpy as np
    from scipy.spatial.transform import Rotation as Rot
    from dancebuddy.agent.tools.dance.retarget import arm_centre_line, arm_pose
    M = {"arm_L_1": np.eye(3), "arm_L_1__head": [0.0, 0.0, 0.0], "arm_L_1__tail": [0.0, 0.5, 0.0]}
    info = {}
    q, curve, chord = arm_pose(M, "arm_L_1", np.array([1.0, 0, 0]), np.array([0, 0, 1.0]), 1, info=info)
    assert info["theta"] > 1.0 and 0.6 < chord < 1.0
    pts = arm_centre_line(np.zeros(3), info, np.linspace(0, 1, 200))
    assert abs(np.linalg.norm(np.diff(pts, axis=0), axis=1).sum() - 0.5) < 0.005
    seg = np.diff(pts, axis=0)
    turn = np.degrees(np.arccos(np.clip((seg[1:] * seg[:-1]).sum(1) / np.linalg.norm(seg[1:], axis=1)
                                        / np.linalg.norm(seg[:-1], axis=1), -1, 1)))
    assert turn.max() - turn.min() < 0.2          # the same curvature all along
    assert abs(np.linalg.norm(pts[-1]) - 0.5 * chord) < 1e-3
    assert Rot.from_quat(np.r_[q[1:], q[:1]]).magnitude() > 0.1


def test_inspect_picks_a_units_key_frames():
    from dancebuddy.agent.tools.dance.inspect import pick_frames
    score = {"units": [{"id": 0, "start": 0, "end": 40, "accents": [10], "beats": [5, 15, 25, 35]},
                       {"id": 1, "start": 41, "end": 90, "accents": [60, 70], "beats": [45, 55, 65, 75, 85]}]}
    f = pick_frames(score, 91, unit_id=1)
    assert f[0] == 41 and f[-1] == 90 and 60 in f and 70 in f and len(f) <= 8
    assert pick_frames(score, 91, frames=[5, 200, 5, 3]) == [3, 5]


def test_moves_parse_safely_and_take_over_the_arm():
    import numpy as np
    from dancebuddy.agent.tools.dance.moves import MoveError, curves, parse
    for bad in ("import os", "open('x')", "arm('L', 1.0, raise_=__import__('os'))", "arm('L', 1.0, pose='fly')",
                "arm('X', 1.0, raise_=90)"):
        with pytest.raises(MoveError):
            parse(bad)
    mv = parse('arm("both", 1.0, pose="overhead", hold=0.2)  # hands up\nbody(2.0, tilt=-10)\nhit(1.0, "squash")')
    c = curves(mv, 90, 30.0)
    w = c["arm"]["L"]["w"]
    assert w[30] == 1.0 and w[0] == 0.0 and w[80] == 0.0       # in at 1 s, back to the copy later
    assert c["arm"]["L"]["u"][30][2] > 0.9                      # overhead: straight up
    assert c["arm"]["L"]["fist"][30] == 1.0
    assert abs(c["body"]["tilt"][60] + 10) < 1e-6 and c["emphasis"][0]["frame"] == 30


def test_a_move_turns_the_arm_smoothly():
    import numpy as np
    from dancebuddy.agent.tools.dance.moves import curves, parse
    from dancebuddy.agent.tools.dance.retarget import turn_toward
    c = curves(parse('arm("L", 1.0, pose="overhead", attack=0.05, release=0.05)'), 90, 30.0)
    w = c["arm"]["L"]["w"]
    assert np.abs(np.diff(w)).max() < 0.2                       # too-short blends are lengthened
    down, up = np.array([0.0, 0.0, -1.0]), np.array([0.0, 0.0, 1.0])
    path = [turn_toward(down, up, x) for x in np.linspace(0, 1, 11)]
    steps = [np.degrees(np.arccos(np.clip(a @ b, -1, 1))) for a, b in zip(path[:-1], path[1:])]
    assert max(steps) < 19 and path[5][1] < -0.9                # even steps, round the front of the body


def test_command_line_options():
    import subprocess
    import sys

    def help_of(*args):
        return subprocess.run([sys.executable, "-m", *args, "--help"], capture_output=True, text=True, cwd=ROOT).stdout

    out = help_of("dancebuddy", "agent")
    assert all(o in out for o in ("--attempts", "--looks", "--no-looks", "--no-geometry", "--no-moves"))
    out = help_of("dancebuddy")
    assert all(c in out for c in ("check", "perceive", "agent", "replay", "render", "compose", "demo", "character"))
    assert all(c in help_of("dancebuddy", "character") for c in ("model", "rig", "capsule", "puppet", "card"))
    out = help_of("dancebuddy.evaluation")
    assert all(c in out for c in ("prepare", "run", "metrics", "render", "apply", "export"))
    assert all(s in help_of("dancebuddy.evaluation", "run") for s in ("pose_copy", "plain_copy", "planner", "agent_no_looks"))


def test_metrics_are_the_same_for_every_system():
    """The evaluation metrics read only the measured motion and the dance: a character that stops on every accent
    scores full accent recall whatever system made it."""
    import numpy as np
    from dancebuddy.evaluation import metrics as M
    fps, n = 30.0, 300
    accents = list(range(30, 280, 30))
    t = np.arange(n)
    energy = np.ones(n)
    for a in accents:
        energy[max(0, a - 6):a] = 3.0      # fast, then a stop on the accent
        energy[a:a + 4] = 0.05
    measure = {"every": 1, "rows": [{"frame": int(i), "energy": float(e)} for i, e in zip(t, energy)]}
    score = {"n_frames": n, "fps": fps, "accents": accents, "beats": accents, "motion_energy": energy.tolist()}
    r = M.rhythm(measure, score)
    assert r["accent_recall"] >= 0.8 and r["beat_precision"] >= 0.8 and r["motion_corr"] > 0.9


def test_head_moves_are_measured_from_the_dancers_resting_head(synth):
    import numpy as np
    from dancebuddy.agent.tools.dance.plan import default_plan
    from dancebuddy.agent.tools.dance.retarget import retarget
    from dancebuddy.agent.tools.perception.signals import compute_signals

    kp, score = synth
    rig = json.loads((ROOT / "assets" / "plush_soft_rig.json").read_text())
    n = len(kp["world"])
    signals = {**compute_signals(kp), "head_nod": np.full(n, 25.0), "head_tilt": np.full(n, 15.0)}
    plan = default_plan(score)
    for u in plan["units"]:
        u["head"] = 1.0
    still = retarget(kp, rig, signals=signals, beats=score["beats"], score=score, plan=plan)["channels"]
    plain = retarget(kp, rig, signals=signals, beats=score["beats"], score=score)["channels"]
    # a head held at one angle the whole time is the dancer's resting pose: nothing to show
    assert np.allclose(still["body_upper.quat"], plain["body_upper.quat"], atol=1e-4)
    assert np.allclose(still["root.quat"], plain["root.quat"], atol=1e-4)


def test_a_head_tilt_bends_the_upper_body_and_never_turns_the_lean_round(synth):
    import numpy as np
    from dancebuddy.agent.tools.dance.plan import default_plan
    from dancebuddy.agent.tools.dance.retarget import retarget
    from dancebuddy.agent.tools.perception.signals import compute_signals

    kp, score = synth
    rig = json.loads((ROOT / "assets" / "plush_soft_rig.json").read_text())
    n = len(kp["world"])
    tilt = np.zeros(n)
    tilt[n // 2:] = -60.0                         # the head tilted hard against the body's lean
    signals = {**compute_signals(kp), "head_tilt": tilt}
    plan = default_plan(score)
    for u in plan["units"]:
        u["head"] = 1.0
    head = retarget(kp, rig, signals=signals, beats=score["beats"], score=score, plan=plan)["channels"]
    plain = retarget(kp, rig, signals=signals, beats=score["beats"], score=score)["channels"]
    assert np.allclose(head["root.quat"], plain["root.quat"], atol=1e-4)   # the whole body leans as the dancer does
    assert not np.allclose(head["body_upper.quat"], plain["body_upper.quat"], atol=1e-3)  # the upper body shows it


def test_leg_events_can_be_styled_for_the_music(synth):
    import numpy as np
    from dancebuddy.agent.tools.dance.legs import translate
    from dancebuddy.agent.tools.perception.signals import compute_signals

    kp, _ = synth
    n = len(kp["world"])
    sig = {k: np.zeros(n) for k in ("floor_lift_L", "floor_lift_R")}
    sig["floor_lift_L"][40:50] = sig["floor_lift_R"][40:50] = 0.5   # a jump, landing at frame 50
    sig["floor_lift_R"][100:115] = np.r_[np.linspace(0.05, 0.5, 8), np.linspace(0.5, 0.05, 7)]  # a right kick
    signals = {**compute_signals(kp), **sig}
    std = translate(kp, signals, {0: {}, 1: {}})
    land = lambda out: 30 + int(np.argmax(out["squash"][30:80]))
    hit = translate(kp, signals, {0: {"hit": 54}, 1: {}})
    assert land(hit) - land(std) == 4                             # the landing moves onto the accent
    flat = translate(kp, signals, {0: {"windup": 0}, 1: {}})
    assert flat["squash"][25:38].max() < std["squash"][25:38].max()  # no crouch before take-off
    heavy = translate(kp, signals, {0: {"landing": "heavy"}, 1: {}})
    assert heavy["squash"][50:62].max() > std["squash"][50:62].max()
    bounce = translate(kp, signals, {0: {"landing": "bounce"}, 1: {}})
    assert bounce["lift"][53:65].max() > std["lift"][53:65].max() + 0.01  # a second small hop
    snap = translate(kp, signals, {0: {}, 1: {"kick": "snap"}})
    assert (np.abs(snap["tilt"]) > 5).sum() < (np.abs(std["tilt"]) > 5).sum() / 2
