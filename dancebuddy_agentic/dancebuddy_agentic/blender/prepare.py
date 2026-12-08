"""Load any character file (.blend/.glb/.gltf/.fbx/.obj), keep the character (an armature and the meshes it deforms,
or all solid meshes if there is no armature), turn it by --yaw, stand it on z=0 centred on x=y=0, and save
OUT/prepared.blend + OUT/character.json. Also makes a decimated copy of the skinned mesh (__proxy, never rendered)
for the geometric checks.

  python prepare.py -- --src CHARACTER --out DIR [--yaw DEG]
"""

import argparse
import json
import math
import os
import sys

import bpy
import numpy as np
from mathutils import Matrix

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import args_after_dashes, bbox, open_any  # noqa: E402

PROXY_FACES = 40000


def skinned_meshes(rig):
    out = []
    for o in bpy.data.objects:
        if o.type != "MESH":
            continue
        if any(m.type == "ARMATURE" and m.object == rig for m in o.modifiers):
            out.append(o)
    return out


def pick_character():
    arms = [o for o in bpy.data.objects if o.type == "ARMATURE"]
    best, meshes = None, []
    for a in arms:
        m = skinned_meshes(a)
        if sum(len(o.data.vertices) for o in m) > sum(len(o.data.vertices) for o in meshes):
            best, meshes = a, m
    if best is None:
        meshes = []
        for o in bpy.data.objects:
            if o.type != "MESH" or len(o.data.vertices) < 8:
                continue
            d = sorted(o.dimensions)
            if d[0] < 0.01 * d[2]:  # flat plane (a floor or a backdrop)
                continue
            meshes.append(o)
    return best, meshes


def top_level(objs):
    s = set(objs)
    out = []
    for o in objs:
        p = o
        while p.parent is not None and p.parent in s:
            p = p.parent
        if p not in out:
            out.append(p)
    return out


def make_proxy(rig, meshes):
    """Joined, decimated copy of the skinned meshes with their vertex groups and an armature modifier."""
    for o in list(bpy.data.objects):
        if o.name.startswith("__proxy"):
            bpy.data.objects.remove(o, do_unlink=True)
    copies = []
    for o in meshes:
        c = o.copy()
        c.data = o.data.copy()
        bpy.context.scene.collection.objects.link(c)
        for m in list(c.modifiers):
            c.modifiers.remove(m)
        if c.data.shape_keys:
            c.shape_key_clear()
        c.parent = None
        c.matrix_world = o.matrix_world.copy()
        copies.append(c)
    bpy.ops.object.select_all(action="DESELECT")
    for c in copies:
        c.select_set(True)
    bpy.context.view_layer.objects.active = copies[0]
    if len(copies) > 1:
        bpy.ops.object.join()
    p = bpy.context.view_layer.objects.active
    p.name = "__proxy"
    bpy.ops.object.transform_apply(location=True, rotation=True, scale=True)
    faces = len(p.data.polygons)
    if faces > PROXY_FACES:
        d = p.modifiers.new("dec", "DECIMATE")
        d.ratio = PROXY_FACES / faces
        bpy.ops.object.modifier_apply(modifier="dec")
    p.parent = rig
    p.matrix_parent_inverse = rig.matrix_world.inverted()
    m = p.modifiers.new("Armature", "ARMATURE")
    m.object = rig
    p.hide_render = True
    p.hide_set(True)
    return p


def save(out, rig, meshes, proxy, yaw, src):
    lo, hi = bbox(meshes, evaluated=True)
    info = {"source": os.path.abspath(src), "yaw_deg": yaw, "armature": rig.name if rig else None,
            "meshes": [m.name for m in meshes], "proxy": proxy.name if proxy else None,
            "bbox_min": [round(float(x), 4) for x in lo], "bbox_max": [round(float(x), 4) for x in hi],
            "height_m": round(float(hi[2] - lo[2]), 4),
            "vertices": int(sum(len(m.data.vertices) for m in meshes)),
            "bones": len(rig.data.bones) if rig else 0}
    bpy.ops.wm.save_as_mainfile(filepath=os.path.join(os.path.abspath(out), "prepared.blend"))
    with open(os.path.join(out, "character.json"), "w") as f:
        json.dump(info, f, indent=1)
    print(json.dumps(info))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--src", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--yaw", type=float, default=0.0)
    a = p.parse_args(args_after_dashes(sys.argv))
    os.makedirs(a.out, exist_ok=True)
    open_any(a.src)
    rig, meshes = pick_character()
    if not meshes:
        raise SystemExit("no mesh found in the character file")
    keep = set(meshes) | ({rig} if rig else set())
    # parents of kept objects (e.g. glTF root empties) stay so transforms are unchanged
    for o in list(keep):
        q = o.parent
        while q is not None:
            keep.add(q)
            q = q.parent
    for o in list(bpy.data.objects):
        if o not in keep:
            bpy.data.objects.remove(o, do_unlink=True)
    for o in meshes:
        o.hide_render = False
        o.hide_set(False)
    tops = top_level(list(keep))
    bpy.context.view_layer.update()
    lo, hi = bbox(meshes)
    c = (lo + hi) / 2
    R = Matrix.Translation((c[0], c[1], 0)) @ Matrix.Rotation(math.radians(a.yaw), 4, "Z") @ \
        Matrix.Translation((-c[0], -c[1], 0))
    for o in tops:
        o.matrix_world = R @ o.matrix_world
    bpy.context.view_layer.update()
    lo, hi = bbox(meshes)
    T = Matrix.Translation((-(lo[0] + hi[0]) / 2, -(lo[1] + hi[1]) / 2, -lo[2]))
    for o in tops:
        o.matrix_world = T @ o.matrix_world
    bpy.context.view_layer.update()
    proxy = make_proxy(rig, meshes) if rig else None
    save(a.out, rig, meshes, proxy, a.yaw, a.src)


if __name__ == "__main__":
    main()
