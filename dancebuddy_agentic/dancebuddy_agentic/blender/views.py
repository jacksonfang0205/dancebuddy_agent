"""Render the prepared character at rest from several directions with orthographic cameras and a measuring overlay
(grid in metres, world axes), optionally with the armature's bones drawn and labelled on top.

  python views.py -- --char DIR --out DIR [--views front,three_quarter,side,back] [--bones] [--size 640]
                     [--pose CURVES --frame F]

View names: front (camera on -Y looking toward +Y), back (camera on +Y), side (camera on +X looking toward -X),
other_side (camera on -X), three_quarter (between front and side), top (camera above).
"""

import argparse
import json
import os
import sys

import bpy
import numpy as np
from mathutils import Vector
from PIL import Image, ImageDraw, ImageFont

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import (aim, apply_channels, args_after_dashes, bbox, bone_rest_world, open_prepared, project,  # noqa
                    setup_render, setup_stage)

VIEWS = {"front": 0, "three_quarter": 45, "side": 90, "back": 180, "other_side": -90, "top": None}
COLORS = ["#e6194b", "#3cb44b", "#4363d8", "#f58231", "#911eb4", "#42d4f4", "#f032e6", "#9a6324", "#800000",
          "#469990", "#000075", "#808000"]


def nice_step(extent):
    raw = extent / 8
    for s in (0.01, 0.02, 0.025, 0.05, 0.1, 0.2, 0.25, 0.5, 1, 2, 5):
        if s >= raw:
            return s
    return 10


def font(size):
    for p in ("/System/Library/Fonts/Supplemental/Arial.ttf", "/System/Library/Fonts/Helvetica.ttc",
              "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"):
        if os.path.exists(p):
            return ImageFont.truetype(p, size)
    return ImageFont.load_default()


def grid_lines(view, lo, hi, step):
    """3D segments of the measuring grid for one view, with a label for each line."""
    pad = 0.35 * max(hi - lo)
    a, b = lo - pad, hi + pad
    c = (lo + hi) / 2
    ticks = lambda i: np.arange(np.floor(a[i] / step) * step, b[i] + 1e-9, step)  # noqa: E731
    segs = []
    if view in ("front", "back"):
        y = c[1]
        segs += [((x, y, a[2]), (x, y, b[2]), f"x={x:+.2f}") for x in ticks(0)]
        segs += [((a[0], y, z), (b[0], y, z), f"z={z:.2f}") for z in ticks(2)]
    elif view in ("side", "other_side"):
        x = c[0]
        segs += [((x, y, a[2]), (x, y, b[2]), f"y={y:+.2f}") for y in ticks(1)]
        segs += [((x, a[1], z), (x, b[1], z), f"z={z:.2f}") for z in ticks(2)]
    elif view == "top":
        z = lo[2]
        segs += [((x, a[1], z), (x, b[1], z), f"x={x:+.2f}") for x in ticks(0)]
        segs += [((a[0], y, z), (b[0], y, z), f"y={y:+.2f}") for y in ticks(1)]
    else:  # oblique: floor grid and a vertical ruler at the origin
        z = lo[2]
        segs += [((x, a[1], z), (x, b[1], z), f"x={x:+.2f}") for x in ticks(0)]
        segs += [((a[0], y, z), (b[0], y, z), f"y={y:+.2f}") for y in ticks(1)]
        segs += [((0, 0, z0), (0, 0, z0), f"z={z0:.2f}") for z0 in ticks(2) if z0 >= lo[2] - 1e-9]
    return segs


def draw_overlay(png, cam, view, lo, hi, rig, bones, title):
    img = Image.open(png).convert("RGB")
    d = ImageDraw.Draw(img, "RGBA")
    W, H = img.size
    f, fs = font(max(11, W // 52)), font(max(10, W // 60))
    step = nice_step(float(max(hi - lo)))
    for p0, p1, lab in grid_lines(view, lo, hi, step):
        q = project(cam, [p0, p1])
        if np.allclose(p0, p1):  # ruler tick
            x, y = q[0][:2]
            d.line([(x - 6, y), (x + 6, y)], fill=(0, 0, 0, 200), width=2)
            d.text((x + 8, y - 7), lab, fill=(0, 0, 0, 230), font=fs)
            continue
        d.line([tuple(q[0][:2]), tuple(q[1][:2])], fill=(60, 60, 60, 70), width=1)
        horiz = abs(q[1][0] - q[0][0]) > abs(q[1][1] - q[0][1])
        x, y = (q[0][0] + 2, q[0][1] - 14) if horiz else (q[1][0] + 2, q[1][1] + 2)
        x, y = min(max(x, 2), W - 60), min(max(y, 2), H - 14)
        d.text((x, y), lab, fill=(30, 30, 30, 200), font=fs)
    o = np.array([0.0, 0.0, lo[2]])
    L = 0.22 * float(hi[2] - lo[2])
    for k, (col, name) in enumerate((((220, 0, 0), "+X"), ((0, 150, 0), "+Y"), ((0, 0, 230), "+Z"))):
        e = o.copy()
        e[k] += L
        q = project(cam, [o, e])
        if np.hypot(*(q[1][:2] - q[0][:2])) < 4:
            continue
        d.line([tuple(q[0][:2]), tuple(q[1][:2])], fill=col + (255,), width=3)
        d.text((q[1][0] + 3, q[1][1] - 6), name, fill=col + (255,), font=f)
    if rig is not None and bones:
        for i, b in enumerate(rig.data.bones):
            mw = rig.matrix_world
            pb = rig.pose.bones[b.name]
            h, t = mw @ pb.head, mw @ pb.tail
            q = project(cam, [h, t])
            col = COLORS[i % len(COLORS)]
            d.line([tuple(q[0][:2]), tuple(q[1][:2])], fill=col, width=3)
            d.ellipse([q[0][0] - 4, q[0][1] - 4, q[0][0] + 4, q[0][1] + 4], outline=col, width=2)
            m = (q[0][:2] + q[1][:2]) / 2
            d.text((m[0] + 4, m[1] - 6), b.name, fill=col, font=fs, stroke_width=2, stroke_fill="white")
    d.rectangle([0, 0, W, f.size + 8], fill=(255, 255, 255, 200))
    d.text((6, 3), title, fill=(0, 0, 0), font=f)
    img.save(png)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--char", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--views", default="front,three_quarter,side,back")
    p.add_argument("--bones", action="store_true")
    p.add_argument("--size", type=int, default=640)
    p.add_argument("--pose", default="")
    p.add_argument("--frame", type=int, default=0)
    a = p.parse_args(args_after_dashes(sys.argv))
    os.makedirs(a.out, exist_ok=True)
    info, rig, meshes, proxy = open_prepared(a.char)
    if a.pose and rig is not None:
        with open(a.pose) as f:
            apply_channels(rig, json.load(f)["channels"], a.frame)
    lo, hi = bbox(meshes)
    cam = setup_stage(lo, hi, floor=False)
    setup_render(a.size, a.size, "eevee", samples=8)
    cam.data.type = "ORTHO"
    size = float(max(hi - lo))
    cam.data.ortho_scale = size * 1.45
    cam.data.clip_end = size * 50
    c = (lo + hi) / 2
    out = []
    for v in a.views.split(","):
        v = v.strip()
        if v not in VIEWS:
            raise SystemExit(f"unknown view {v}; choose from {list(VIEWS)}")
        if v == "top":
            cam.location = Vector((c[0], c[1], hi[2] + size * 3))
            cam.rotation_mode = "XYZ"
            cam.rotation_euler = (0, 0, 0)
            desc = "top: camera above looking down, +Y up in the image"
        else:
            aim(cam, c, VIEWS[v], size * 3, elevation=size * 1.4 if v == "three_quarter" else 0.0)
            desc = {"front": "front: camera on -Y looking toward +Y", "back": "back: camera on +Y looking toward -Y",
                    "side": "side: camera on +X looking toward -X",
                    "other_side": "other_side: camera on -X looking toward +X",
                    "three_quarter": "three_quarter: camera at -Y,+X (45 deg), from above"}[v]
        bpy.context.view_layer.update()
        path = os.path.join(os.path.abspath(a.out), f"{v}{'_bones' if a.bones else ''}.png")
        bpy.context.scene.render.filepath = path
        bpy.ops.render.render(write_still=True)
        draw_overlay(path, cam, v, lo, hi, rig, a.bones, desc + " | metres, Z up")
        out.append(path)
    print(json.dumps(out))


if __name__ == "__main__":
    main()
