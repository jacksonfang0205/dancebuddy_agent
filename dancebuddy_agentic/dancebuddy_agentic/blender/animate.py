"""Apply a curves.json to a prepared character; render frames and/or measure generic geometric checks.

  python animate.py -- --char DIR --curves C [--frames 0,30,60 | --all] [--out DIR] [--size 540x960]
                       [--view front|side|three_quarter] [--checks OUT.json --check-frames 0,4,8,...]

Camera: fixed, computed from the character's rest bounding box (dance_camera in common.py).
Checks, per checked frame (on the decimated skinned copy of the mesh):
  frame      share of vertices outside the camera image and how far outside (in image heights)
  ground     lowest vertex height above the floor (rest floor z = 0), in metres and character heights
  sinking    vertices of one bone's region that lie inside another region's surface (closest-point test against
             that region's triangles, not counting vertices already inside at rest), deepest depth per pair
"""

import argparse
import json
import os
import sys

import bpy
import numpy as np
from mathutils import Vector
from mathutils.bvhtree import BVHTree

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import (aim, apply_channels, args_after_dashes, bbox, dance_camera, deform_bones, dominant_bone,  # noqa
                    mesh_world_points, open_prepared, project, setup_render, setup_stage)


def parse():
    p = argparse.ArgumentParser()
    p.add_argument("--char", required=True)
    p.add_argument("--curves", required=True)
    p.add_argument("--frames", default="")
    p.add_argument("--all", action="store_true")
    p.add_argument("--out", default="")
    p.add_argument("--size", default="540x960")
    p.add_argument("--view", default="front")
    p.add_argument("--samples", type=int, default=16)
    p.add_argument("--checks", default="")
    p.add_argument("--check-frames", default="")
    return p.parse_args(args_after_dashes(sys.argv))


class Checker:
    def __init__(self, rig, proxy, cam, H):
        self.rig, self.proxy, self.cam, self.H = rig, proxy, cam, H
        names = [b.name for b in deform_bones(rig)]
        self.names = names
        idx, _ = dominant_bone(proxy, names)
        self.idx = idx
        self.faces = [list(p.vertices) for p in proxy.data.polygons]
        fidx = np.array([np.bincount(idx[f][idx[f] >= 0], minlength=len(names)).argmax() if (idx[f] >= 0).any()
                         else -1 for f in self.faces])
        self.part_faces = {k: [self.faces[i] for i in np.where(fidx == k)[0]] for k in range(len(names))}
        rng = np.random.default_rng(0)
        n = len(idx)
        self.sample = np.sort(rng.choice(n, size=min(n, 4000), replace=False))
        self.parts = [k for k in range(len(names)) if len(self.part_faces[k]) >= 4]
        # faces at (or two rings from) the edge of each region: their normals do not tell inside from outside
        self.edge = {}
        for k in self.parts:
            own = set(v for f in self.part_faces[k] for v in f)
            other = set(v for j, fs in self.part_faces.items() if j != k for f in fs for v in f)
            ring = own & other
            for _ in range(2):
                ring = ring | {v for f in self.part_faces[k] if ring.intersection(f) for v in f}
            self.edge[k] = np.array([bool(ring.intersection(f)) for f in self.part_faces[k]])
        self.rest_inside = None

    def points(self):
        dg = bpy.context.evaluated_depsgraph_get()
        ob = self.proxy.evaluated_get(dg)
        me = ob.to_mesh()
        co = np.empty(len(me.vertices) * 3)
        me.vertices.foreach_get("co", co)
        ob.to_mesh_clear()
        mw = np.array(ob.matrix_world)
        return co.reshape(-1, 3) @ mw[:3, :3].T + mw[:3, 3]

    def inside(self, co):
        """{(part_a, part_b): (depths array, vertex ids)} for sampled vertices of part a inside part b."""
        res = {}
        s = self.sample
        verts = co.tolist()
        for kb in self.parts:
            fb = self.part_faces[kb]
            vids = sorted({v for f in fb for v in f})
            lo, hi = co[vids].min(0), co[vids].max(0)
            cand = s[(self.idx[s] != kb) & (self.idx[s] >= 0) & (co[s] >= lo).all(1) & (co[s] <= hi).all(1)]
            if len(cand) == 0:
                continue
            tree = BVHTree.FromPolygons(verts, fb, all_triangles=False)
            for v in cand:
                p = Vector(co[v])
                loc, nrm, fi, dist = tree.find_nearest(p)
                if loc is None or dist < 1e-6 or self.edge[kb][fi] or dist > self.max_depth.get(kb, 1e9):
                    continue
                if (p - loc).normalized().dot(nrm) < -0.3:
                    res.setdefault((int(self.idx[v]), kb), []).append((dist, int(v)))
        return res

    def rest(self):
        co = self.points()
        # a vertex cannot be deeper inside a region than about half that region's thickness
        self.max_depth = {}
        for k in self.parts:
            vids = sorted({v for f in self.part_faces[k] for v in f})
            ev = np.linalg.eigvalsh(np.cov(co[vids].T)) if len(vids) > 3 else np.zeros(3)
            self.max_depth[k] = 2.0 * float(np.sqrt(max(ev[0], 0)))
        self.rest_inside = {k: {v for _, v in vals} for k, vals in self.inside(co).items()}

    def frame(self, f):
        co = self.points()
        out = {"frame": f}
        q = project(self.cam, co[self.sample])
        W, Hh = bpy.context.scene.render.resolution_x, bpy.context.scene.render.resolution_y
        over = np.maximum.reduce([-q[:, 0], q[:, 0] - W, -q[:, 1], q[:, 1] - Hh, np.zeros(len(q))])
        out["out_of_frame_share"] = round(float((over > 0).mean()), 4)
        out["out_of_frame_max"] = round(float(over.max() / Hh), 4)
        z = co[:, 2].min()
        out["lowest_z_m"] = round(float(z), 4)
        out["lowest_z_rel"] = round(float(z / self.H), 4)
        pairs = {}
        for (ka, kb), vals in self.inside(co).items():
            base = self.rest_inside.get((ka, kb), set())
            d = [dist for dist, v in vals if v not in base]
            if d:
                pairs[f"{self.names[ka]} in {self.names[kb]}"] = (round(float(max(d) / self.H), 4), len(d))
        out["sinking"] = pairs
        return out


def main():
    a = parse()
    info, rig, meshes, proxy = open_prepared(a.char)
    with open(a.curves) as f:
        curves = json.load(f)
    ch, n = curves["channels"], int(curves["n_frames"])
    lo, hi = np.array(info["bbox_min"]), np.array(info["bbox_max"])
    H = float(hi[2] - lo[2])
    w, h = map(int, a.size.split("x"))
    cam = setup_stage(lo, hi)
    setup_render(w, h, "eevee", samples=a.samples)
    dist = dance_camera(cam, lo, hi, w, h)
    if a.view != "front":
        target = Vector(((lo[0] + hi[0]) / 2, 0, lo[2] + 0.5 * H))
        aim(cam, target, {"side": 90, "three_quarter": 45, "back": 180}[a.view], dist, elevation=0.1 * H)

    frames = list(range(n)) if a.all else [int(x) for x in a.frames.split(",") if x.strip()]
    if a.out:
        os.makedirs(a.out, exist_ok=True)
    for f in frames:
        apply_channels(rig, ch, f)
        bpy.context.scene.render.filepath = os.path.join(os.path.abspath(a.out), f"frame_{f + 1:04d}.png")
        bpy.ops.render.render(write_still=True)

    if a.checks:
        if a.view != "front":
            dance_camera(cam, lo, hi, w, h)
        if rig is None or proxy is None:
            raise SystemExit("no rig")
        chk = Checker(rig, proxy, cam, H)
        apply_channels(rig, {}, 0)
        chk.rest()
        cf = [int(x) for x in a.check_frames.split(",") if x.strip()] or list(range(0, n, max(1, n // 40)))
        rows = []
        for f in cf:
            apply_channels(rig, ch, f)
            rows.append(chk.frame(f))
        with open(a.checks, "w") as fh:
            json.dump({"height_m": H, "frames": rows}, fh)
    print("done")


if __name__ == "__main__":
    main()
