"""Run the agent's transfer module in a subprocess and turn its output into curves.json.

  python harness.py CODE_DIR DANCER_DIR CHAR_DIR OUT_CURVES

The module defines transfer(dancer, rig) -> {channel: per-frame values}. Channels: <bone>.quat [w,x,y,z],
<bone>.loc [x,y,z], <bone>.scale [x,y,z]. Values are validated here; quaternions are normalised and made
sign-continuous.
"""

import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent


def load_dancer(d):
    d = Path(d)
    pose = np.load(d / "pose.npz")
    sig = np.load(d / "signals.npz")
    summ = json.loads((d / "dancer.json").read_text())
    LANDMARKS = summ["landmarks"]
    return {"world": pose["world"].copy(), "image": pose["image"].copy(), "visibility": pose["visibility"].copy(),
            "fps": float(pose["fps"]), "n_frames": int(len(pose["world"])), "landmarks": LANDMARKS,
            "index": {n: i for i, n in enumerate(LANDMARKS)},
            "beat_times": list(summ["music"]["beats_s"]), "beat_strength": list(summ["music"].get("strength", [])),
            "signals": {k: sig[k].copy() for k in sig.files}, "aspect": summ["width"] / summ["height"]}


def load_rig(c):
    c = Path(c)
    rig = json.loads((c / "rig.json").read_text())
    info = json.loads((c / "character.json").read_text())
    mesh = json.loads((c / "mesh.json").read_text()) if (c / "mesh.json").exists() else {"bones": []}
    out = {"bones": {}, "order": [b["name"] for b in rig["bones"]], "armature_scale": rig["armature_scale"],
           "height": info["height_m"], "bbox_min": np.array(info["bbox_min"]), "bbox_max": np.array(info["bbox_max"]),
           "mesh": {m["bone"]: m for m in mesh["bones"]}}
    for b in rig["bones"]:
        out["bones"][b["name"]] = {"parent": b["parent"], "children": b["children"], "deform": b["deform"],
                                   "head": np.array(b["head"]), "tail": np.array(b["tail"]), "length": b["length"],
                                   "rest_rotation": np.array(b["rest_rotation"])}
    return out


def main():
    code_dir, dancer_dir, char_dir, out = sys.argv[1:5]
    sys.path.insert(0, str(HERE))
    sys.path.insert(0, code_dir)
    import kin  # noqa: F401  (importable by the module)
    from transfer import transfer
    dancer = load_dancer(dancer_dir)
    rig = load_rig(char_dir)
    n = dancer["n_frames"]
    ch = transfer(dancer, rig)
    if not isinstance(ch, dict) or not ch:
        raise ValueError("transfer() must return a non-empty dict of channels")
    res = {}
    for k, v in ch.items():
        if "." not in k:
            raise ValueError(f"channel {k!r}: expected <bone>.quat / .loc / .scale")
        bone, c = k.rsplit(".", 1)
        if bone not in rig["bones"]:
            raise ValueError(f"channel {k!r}: no bone named {bone!r}")
        if c not in ("quat", "loc", "scale"):
            raise ValueError(f"channel {k!r}: unknown channel type {c!r}")
        a = np.asarray(v, float)
        want = (n, 4) if c == "quat" else (n, 3)
        if a.shape != want:
            raise ValueError(f"{k}: shape {a.shape}, expected {want}")
        if not np.isfinite(a).all():
            raise ValueError(f"{k}: NaN or inf values")
        if c == "quat":
            a = a / np.linalg.norm(a, axis=1, keepdims=True)
            a = kin.make_continuous(a)
        res[k] = np.round(a, 5).tolist()
    Path(out).write_text(json.dumps({"fps": dancer["fps"], "n_frames": n, "channels": res}))
    print("ok", len(res), "channels:", ", ".join(sorted(res)))


if __name__ == "__main__":
    main()
