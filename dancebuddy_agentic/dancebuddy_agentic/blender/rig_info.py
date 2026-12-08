"""Raw armature and per-bone mesh measurements of a prepared character.

  python rig_info.py -- --char DIR      -> DIR/rig.json, DIR/mesh.json

rig.json : per bone: name, parent, children, deform, head/tail (world, m), length, rest_rotation (3x3, world; its
           columns are the bone's local X, Y, Z axes; local Y runs head -> tail), plus the armature object's world
           matrix and scale.
mesh.json: per deform bone, from the vertex weights (of a decimated copy of the mesh): share of vertices it drives
           most, their centroid and bounding box (world), extent along the bone axis (from its head, m), radius
           (median distance of those vertices from the bone segment) and the bones whose regions touch it.
"""

import argparse
import json
import os
import sys

import bpy
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import args_after_dashes, bone_rest_world, dominant_bone, open_prepared  # noqa: E402


def r(x, k=4):
    return [round(float(v), k) for v in np.asarray(x).ravel()]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--char", required=True)
    a = p.parse_args(args_after_dashes(sys.argv))
    info, rig, meshes, proxy = open_prepared(a.char)
    if rig is None:
        raise SystemExit("character has no armature yet")
    sc = rig.matrix_world.to_scale()
    bones = []
    for b in rig.data.bones:
        m = bone_rest_world(rig, b)
        R = np.array(m.to_3x3().normalized())
        h, t = rig.matrix_world @ b.head_local, rig.matrix_world @ b.tail_local
        bones.append({"name": b.name, "parent": b.parent.name if b.parent else None,
                      "children": [c.name for c in b.children], "deform": b.use_deform,
                      "head": r(h), "tail": r(t), "length": round(float((t - h).length), 4),
                      "rest_rotation": [r(row) for row in R]})
    rig_json = {"armature_object": rig.name, "armature_world_matrix": [r(row) for row in np.array(rig.matrix_world)],
                "armature_scale": r(sc), "bones": bones}
    with open(os.path.join(a.char, "rig.json"), "w") as f:
        json.dump(rig_json, f, indent=1)

    names = [b.name for b in rig.data.bones if b.use_deform]
    idx, wt = dominant_bone(proxy, names)
    co = np.empty(len(proxy.data.vertices) * 3)
    proxy.data.vertices.foreach_get("co", co)
    mw = np.array(proxy.matrix_world)
    co = co.reshape(-1, 3) @ mw[:3, :3].T + mw[:3, 3]
    ed = np.empty(len(proxy.data.edges) * 2, int)
    proxy.data.edges.foreach_get("vertices", ed)
    ed = ed.reshape(-1, 2)
    pair = idx[ed]
    pair = pair[(pair[:, 0] != pair[:, 1]) & (pair >= 0).all(1)]
    touch = {}
    for x, y in pair:
        touch.setdefault(int(x), set()).add(int(y))
        touch.setdefault(int(y), set()).add(int(x))
    out = {"vertices_measured": int(len(co)), "unweighted_share": round(float((idx < 0).mean()), 4), "bones": []}
    for k, name in enumerate(names):
        sel = co[idx == k]
        b = rig.data.bones[name]
        h = np.array(rig.matrix_world @ b.head_local)
        t = np.array(rig.matrix_world @ b.tail_local)
        e = {"bone": name, "share": round(float((idx == k).mean()), 4)}
        if len(sel):
            ax = t - h
            L = np.linalg.norm(ax) + 1e-9
            u = ax / L
            s = (sel - h) @ u
            closest = h + np.clip(s, 0, L)[:, None] * u
            dist = np.linalg.norm(sel - closest, axis=1)
            e.update({"centroid": r(sel.mean(0)), "bbox_min": r(sel.min(0)), "bbox_max": r(sel.max(0)),
                      "extent_along_bone": [round(float(np.percentile(s, 2)), 4), round(float(np.percentile(s, 98)), 4)],
                      "radius_median": round(float(np.median(dist)), 4),
                      "radius_p90": round(float(np.percentile(dist, 90)), 4),
                      "touches": sorted(names[j] for j in touch.get(k, ()))})
        out["bones"].append(e)
    with open(os.path.join(a.char, "mesh.json"), "w") as f:
        json.dump(out, f, indent=1)
    print("ok")


if __name__ == "__main__":
    main()
