"""The agent's tools. Each returns (text, [image paths]). All of them are generic machine work: rendering,
measuring, running code, checking geometry. None of them knows anything about a particular character."""

from __future__ import annotations

import json
import shutil
import subprocess
import time
from pathlib import Path

import cv2
import numpy as np

from . import dancer as dz
from . import kin
from .config import BLENDER_DIR, PKG, PY

MAX_VERSIONS = 5
VIEW_NAMES = ["front", "three_quarter", "side", "back", "other_side", "top"]


def blender(script, *args, timeout=1800, log=None):
    t = time.time()
    r = subprocess.run([PY, str(BLENDER_DIR / script), "--", *map(str, args)], capture_output=True, text=True,
                       timeout=timeout)
    if log is not None:
        log.write(f"$ {script} {' '.join(map(str, args))}\n{r.stdout[-4000:]}\n{r.stderr[-4000:]}\n")
        log.flush()
    if r.returncode != 0:
        err = "\n".join(l for l in (r.stdout + r.stderr).splitlines() if "Error" in l or "Traceback" in l
                        or l.startswith("  ") or "SystemExit" in l)
        raise RuntimeError(f"{script} failed: {err[-2500:] or (r.stdout + r.stderr)[-2500:]}")
    return r.stdout, time.time() - t


def compact(o, nd=3):
    if isinstance(o, float):
        return round(o, nd)
    if isinstance(o, list):
        return [compact(x, nd) for x in o]
    if isinstance(o, dict):
        return {k: compact(v, nd) for k, v in o.items()}
    return o


class Workspace:
    def __init__(self, video: Path, character: Path, run_dir: Path):
        self.video, self.character, self.dir = Path(video), Path(character), Path(run_dir)
        self.char_dir = self.dir / "character"
        self.dancer_dir = self.dir.parent / "dancer"
        self.dir.mkdir(parents=True, exist_ok=True)
        self.log = open(self.dir / "machine.log", "a")
        self.versions: dict[int, dict] = {}
        self.attempts = 0
        self.final = None
        self.dancer = dz.perceive(self.video, self.dancer_dir)
        self.fps = self.dancer["summary"]["fps"]
        self.n = self.dancer["summary"]["n_frames"]
        self.prepare(0.0)

    # ------------------------------------------------------------ character
    def prepare(self, yaw):
        if self.char_dir.exists():
            shutil.rmtree(self.char_dir)
        self.char_dir.mkdir(parents=True)
        blender("prepare.py", "--src", self.character, "--out", self.char_dir, "--yaw", yaw, log=self.log)
        self.info = json.loads((self.char_dir / "character.json").read_text())
        if self.info["armature"]:
            blender("rig_info.py", "--char", self.char_dir, log=self.log)

    def char_summary(self):
        i = self.info
        return (f"Character file: {self.character.name}. Prepared: stands on z=0, centred on x=y=0, turned by "
                f"{i['yaw_deg']} deg. Height {i['height_m']} m, bounding box {i['bbox_min']} .. {i['bbox_max']}. "
                f"{i['vertices']} vertices. Armature: "
                + (f"yes, {i['bones']} bones." if i["armature"] else "NONE (you must propose a skeleton with "
                   "build_skeleton before anything can move)."))

    def render_views(self, views=None, bones=False, version=None, frame_s=None):
        views = [v for v in (views or ["front", "three_quarter", "side", "back"]) if v in VIEW_NAMES][:6]
        tag = f"v{version}_{frame_s}" if version else "rest"
        out = self.dir / "views" / tag
        args = ["--char", self.char_dir, "--out", out, "--views", ",".join(views)]
        if bones and self.info["armature"]:
            args.append("--bones")
        if version:
            v = self.versions.get(int(version))
            if not v:
                return f"no version {version}", []
            f = int(round(float(frame_s or 0) * self.fps))
            args += ["--pose", v["curves"], "--frame", min(f, self.n - 1)]
        blender("views.py", *args, log=self.log)
        paths = [out / f"{v}{'_bones' if bones and self.info['armature'] else ''}.png" for v in views]
        return (f"Rendered {', '.join(views)}" + (" with bones drawn and labelled" if bones else "") +
                (f" (version {version} at {frame_s} s)" if version else " (rest pose)") +
                ". Orthographic cameras; grid lines and rulers in metres; world axes drawn at the origin on the "
                "floor (+X red, +Y green, +Z blue)."), paths

    def get_rig(self):
        if not self.info["armature"]:
            return "No armature. Propose one with build_skeleton.", []
        rig = json.loads((self.char_dir / "rig.json").read_text())
        lines = [f"armature object {rig['armature_object']}, world scale {rig['armature_scale']}. "
                 "Per bone: name | parent | deform | head | tail | length | rest_rotation rows (columns = local "
                 "X, Y, Z axes in world; local Y = head->tail)"]
        for b in rig["bones"]:
            lines.append(f"{b['name']} | {b['parent']} | {b['deform']} | {compact(b['head'])} | {compact(b['tail'])} | "
                         f"{round(b['length'], 3)} | {compact(b['rest_rotation'])}")
        return "\n".join(lines), []

    def measure_mesh(self):
        p = self.char_dir / "mesh.json"
        if not p.exists():
            return "No armature, so no per-bone regions yet.", []
        m = json.loads(p.read_text())
        lines = [f"Measured on a decimated copy ({m['vertices_measured']} vertices); unweighted share "
                 f"{m['unweighted_share']}. Per deform bone: share of vertices it drives most | centroid | bbox min | "
                 "bbox max | extent along bone from head (m) | radius median, p90 (m) | regions it touches"]
        for b in m["bones"]:
            if not b.get("centroid"):
                lines.append(f"{b['bone']} | 0 (drives no vertex most; may still carry weight or move children)")
                continue
            lines.append(f"{b['bone']} | {b['share']} | {compact(b['centroid'])} | {compact(b['bbox_min'])} | "
                         f"{compact(b['bbox_max'])} | {compact(b['extent_along_bone'])} | {b['radius_median']}, "
                         f"{b['radius_p90']} | {', '.join(b['touches'])}")
        return "\n".join(lines), []

    def set_facing(self, yaw_deg):
        self.prepare(float(yaw_deg))
        t, imgs = self.render_views(["front", "side"])
        return f"Character turned by {yaw_deg} deg about Z (from the file's original orientation). " + \
            self.char_summary() + " " + t, imgs

    def build_skeleton(self, bones):
        if not isinstance(bones, list) or not bones:
            return "bones must be a non-empty list", []
        p = self.char_dir / "proposed_bones.json"
        p.write_text(json.dumps(bones, indent=1))
        try:
            out, dt = blender("build_rig.py", "--char", self.char_dir, "--bones", p, log=self.log)
        except RuntimeError as e:
            return str(e), []
        self.info = json.loads((self.char_dir / "character.json").read_text())
        blender("rig_info.py", "--char", self.char_dir, log=self.log)
        b = json.loads((self.char_dir / "build_rig.json").read_text())
        t, imgs = self.render_views(["front", "side"], bones=True)
        m, _ = self.measure_mesh()
        return (f"Armature built ({len(bones)} bones), skinned by {b['method']}; weighted vertex share "
                f"{b['weighted_vertex_share']}. {t}\n\n{m}"), imgs

    # ------------------------------------------------------------ dancer
    def look_at_dancer(self, times):
        times = [float(t) for t in times][:8]
        out = self.dir / "dancer_looks" / f"{'_'.join(f'{t:.2f}' for t in times)}.jpg"
        out.parent.mkdir(exist_ok=True)
        dz.dancer_sheet(self.video, times, self.fps, out, height=420)
        return f"Dancer video frames at {times} s.", [out]

    def dancer_table(self, start_s=0.0, end_s=None, step_s=0.2, joints=None):
        joints = [j for j in (joints or []) if j in dz.J] or None
        return dz.table(self.dancer, float(step_s), joints, float(start_s), end_s if end_s is None else float(end_s)), []

    # ------------------------------------------------------------ transfer
    def write_transfer(self, code, notes=""):
        self.attempts += 1
        ok_versions = len(self.versions)
        if ok_versions >= MAX_VERSIONS:
            return (f"Version limit reached ({MAX_VERSIONS} working versions). Pick one with finish."), []
        k = ok_versions + 1
        d = self.dir / "versions" / f"v{k}"
        if d.exists():
            shutil.rmtree(d)
        d.mkdir(parents=True)
        (d / "transfer.py").write_text(code)
        (d / "notes.md").write_text(notes or "")
        try:
            r = subprocess.run([PY, str(PKG / "harness.py"), str(d), str(self.dancer_dir), str(self.char_dir),
                                str(d / "curves.json")], capture_output=True, text=True, timeout=300)
        except subprocess.TimeoutExpired:
            shutil.rmtree(d)
            return "The module ran for more than 300 s and was stopped. Not saved as a version.", []
        if r.returncode != 0:
            fail = self.dir / "versions" / f"failed_{self.attempts}"
            if fail.exists():
                shutil.rmtree(fail)
            d.rename(fail)
            (fail / "error.txt").write_text(r.stdout + r.stderr)
            return f"Running the module failed (not saved as a version):\n{(r.stdout + r.stderr)[-3000:]}", []
        self.versions[k] = {"dir": d, "curves": d / "curves.json", "notes": notes}
        report = self.check(k)
        (d / "checks.txt").write_text(report)
        left = MAX_VERSIONS - len(self.versions)
        return (f"Version {k} saved ({r.stdout.strip()[-400:]}). {left} more version(s) allowed.\n\n{report}"), []

    def curve_checks(self, curves):
        ch, fps = curves["channels"], curves["fps"]
        lines = []
        for k, v in sorted(ch.items()):
            a = np.asarray(v)
            if k.endswith(".quat"):
                q = kin.normalize(a)
                step = np.degrees(2 * np.arccos(np.clip(np.abs(np.sum(q[1:] * q[:-1], 1)), 0, 1)))
                ang = np.degrees(2 * np.arccos(np.clip(np.abs(q[:, 0]), 0, 1)))
                big = np.where(step > 20)[0]
                s = (f"{k}: angle from rest max {ang.max():.0f} deg (median {np.median(ang):.0f}); largest change "
                     f"between frames {step.max():.0f} deg at {np.argmax(step) / fps:.2f} s")
                if len(big):
                    s += f"; {len(big)} frame steps > 20 deg (first at {', '.join(f'{b / fps:.2f}' for b in big[:6])} s)"
                lines.append(s)
            else:
                step = np.linalg.norm(np.diff(a, axis=0), axis=1)
                lines.append(f"{k}: min {compact(a.min(0).tolist())} max {compact(a.max(0).tolist())}; largest "
                             f"change between frames {step.max():.3f} at {np.argmax(step) / fps:.2f} s")
        return lines

    def check(self, k):
        v = self.versions[k]
        curves = json.loads(Path(v["curves"]).read_text())
        lines = ["Curve checks:"] + ["  " + s for s in self.curve_checks(curves)]
        cf = list(range(0, self.n, max(1, self.n // 36)))
        out = v["dir"] / "geometry.json"
        try:
            blender("animate.py", "--char", self.char_dir, "--curves", v["curves"], "--checks", out,
                    "--check-frames", ",".join(map(str, cf)), "--size", "270x480", log=self.log)
        except RuntimeError as e:
            return "\n".join(lines) + f"\nGeometry checks failed: {e}"
        g = json.loads(out.read_text())
        rows = g["frames"]
        fps = self.fps
        oof = [r for r in rows if r["out_of_frame_share"] > 0]
        lines.append(f"Geometry checks on {len(rows)} frames (every {cf[1] - cf[0] if len(cf) > 1 else 1} frames), "
                     f"fixed front camera framed from the rest bounding box:")
        if oof:
            worst = max(oof, key=lambda r: r["out_of_frame_max"])
            lines.append(f"  out of frame in {len(oof)} checked frames; worst {worst['frame'] / fps:.2f} s "
                         f"({worst['out_of_frame_share']:.1%} of vertices, up to {worst['out_of_frame_max']:.2f} "
                         "image heights outside)")
        else:
            lines.append("  stays inside the camera frame in all checked frames")
        lz = np.array([r["lowest_z_rel"] for r in rows])
        lines.append(f"  lowest vertex height above the floor (in character heights): min {lz.min():+.3f} at "
                     f"{rows[int(lz.argmin())]['frame'] / fps:.2f} s, max {lz.max():+.3f} at "
                     f"{rows[int(lz.argmax())]['frame'] / fps:.2f} s, median {np.median(lz):+.3f} "
                     "(negative = below the floor, positive = off the ground)")
        pairs = {}
        for r in rows:
            for pair, (depth, cnt) in r["sinking"].items():
                p = pairs.setdefault(pair, {"depth": 0, "frames": 0, "at": 0})
                p["frames"] += 1
                if depth > p["depth"]:
                    p["depth"], p["at"] = depth, r["frame"]
        sig = sorted(((k2, p) for k2, p in pairs.items() if p["depth"] > 0.01), key=lambda x: -x[1]["depth"])
        if sig:
            lines.append("  one region sinking into another (deeper than 1% of height, not already so at rest):")
            for k2, p in sig[:8]:
                lines.append(f"    {k2}: deepest {p['depth']:.3f} heights at {p['at'] / fps:.2f} s, in "
                             f"{p['frames']}/{len(rows)} checked frames")
        else:
            lines.append("  no region sinks into another by more than 1% of the height")
        return "\n".join(lines)

    def preview(self, version, times, view="front"):
        v = self.versions.get(int(version))
        if not v:
            return f"no version {version}; versions: {sorted(self.versions)}", []
        times = [float(t) for t in times][:6]
        frames = [min(self.n - 1, max(0, int(round(t * self.fps)))) for t in times]
        view = view if view in ("front", "side", "three_quarter", "back") else "front"
        out = v["dir"] / f"preview_{view}"
        blender("animate.py", "--char", self.char_dir, "--curves", v["curves"], "--frames",
                ",".join(map(str, frames)), "--out", out, "--size", "270x480", "--view", view, "--samples", 8,
                log=self.log)
        top, bot = [], []
        for t, f in zip(times, frames):
            top.append(dz.label(cv2.resize(dz.frame_at(self.video, f, 480), (270, 480)), f"dancer {t:.2f}s"))
            bot.append(dz.label(cv2.imread(str(out / f"frame_{f + 1:04d}.png")), f"v{version} {view}"))
        sheet = v["dir"] / f"preview_{view}_{'_'.join(map(str, frames))}.jpg"
        cv2.imwrite(str(sheet), np.vstack([np.hstack(top), np.hstack(bot)]), [cv2.IMWRITE_JPEG_QUALITY, 85])
        return (f"Version {version}: top row the dancer, bottom row the character (fixed {view} dance camera), "
                f"at {times} s."), [sheet]

    def finish(self, version, reason=""):
        if int(version) not in self.versions:
            return f"no version {version}; versions: {sorted(self.versions)}", []
        self.final = {"version": int(version), "reason": reason}
        return f"Version {version} chosen.", []
