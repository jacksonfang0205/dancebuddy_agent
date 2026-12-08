"""Build an armature from a skeleton the agent proposed and skin the character to it with automatic weights.

  python build_rig.py -- --char DIR --bones bones.json

bones.json: [{"name": str, "parent": str|null, "head": [x,y,z], "tail": [x,y,z]}, ...] in world metres (the prepared
character stands on z=0, centred on x=y=0). The weights are computed by Blender's heat weighting on a voxel-remeshed (closed, watertight) copy of the mesh, scaled up
(heat weighting fails on small objects), falling back to envelope weights if heat weighting leaves vertices unweighted,
and transferred to the original mesh by nearest-surface interpolation.
"""

import argparse
import json
import os
import sys

import bpy
import numpy as np
from mathutils import Matrix, Vector

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import args_after_dashes, open_prepared  # noqa: E402
from prepare import make_proxy, save  # noqa: E402

def select_only(objs, active):
    bpy.ops.object.select_all(action="DESELECT")
    for o in objs:
        o.hide_set(False)
        o.select_set(True)
    bpy.context.view_layer.objects.active = active


def weighted_share(o, names):
    gi = {g.index for g in o.vertex_groups if g.name in names}
    ok = sum(1 for v in o.data.vertices if any(g.group in gi and g.weight > 1e-4 for g in v.groups))
    return ok / max(1, len(o.data.vertices))


def fill_nearest(o, rig, names):
    """Give each unweighted vertex full weight to the bone whose segment is closest."""
    segs = []
    for n in names:
        b = rig.data.bones[n]
        segs.append((np.array(rig.matrix_world @ b.head_local), np.array(rig.matrix_world @ b.tail_local)))
    groups = {g.name: g for g in o.vertex_groups}
    for n in names:
        if n not in groups:
            groups[n] = o.vertex_groups.new(name=n)
    gi = {groups[n].index for n in names}
    mw = np.array(o.matrix_world)
    for v in o.data.vertices:
        if any(g.group in gi and g.weight > 1e-4 for g in v.groups):
            continue
        p = mw[:3, :3] @ np.array(v.co) + mw[:3, 3]
        best, bd = None, 1e18
        for n, (h, t) in zip(names, segs):
            ax = t - h
            s = np.clip(np.dot(p - h, ax) / (np.dot(ax, ax) + 1e-12), 0, 1)
            d = np.linalg.norm(p - (h + s * ax))
            if d < bd:
                best, bd = n, d
        groups[best].add([v.index], 1.0, "REPLACE")


def keep_largest_shell(o):
    import bmesh
    bm = bmesh.new()
    bm.from_mesh(o.data)
    bm.verts.ensure_lookup_table()
    comp = [-1] * len(bm.verts)
    sizes = []
    for v in bm.verts:
        if comp[v.index] >= 0:
            continue
        c = len(sizes)
        stack, n = [v], 0
        comp[v.index] = c
        while stack:
            x = stack.pop()
            n += 1
            for e in x.link_edges:
                y = e.other_vert(x)
                if comp[y.index] < 0:
                    comp[y.index] = c
                    stack.append(y)
        sizes.append(n)
    if len(sizes) > 1:
        big = int(np.argmax(sizes))
        bmesh.ops.delete(bm, geom=[v for v in bm.verts if comp[v.index] != big], context="VERTS")
        bm.to_mesh(o.data)
    bm.free()


def clear_skin(o, rig):
    for m in list(o.modifiers):
        if m.type == "ARMATURE":
            o.modifiers.remove(m)
    o.vertex_groups.clear()


def voxel(rig, meshes, H):
    copies = []
    for o in meshes:
        c = o.copy()
        c.data = o.data.copy()
        bpy.context.scene.collection.objects.link(c)
        for m in list(c.modifiers):
            c.modifiers.remove(m)
        c.vertex_groups.clear()
        c.parent = None
        c.matrix_world = o.matrix_world.copy()
        copies.append(c)
    select_only(copies, copies[0])
    if len(copies) > 1:
        bpy.ops.object.join()
    base = bpy.context.view_layer.objects.active
    bpy.ops.object.transform_apply(location=True, rotation=True, scale=True)
    if base.data.shape_keys:
        base.shape_key_clear()
    # heat weighting is unreliable on small objects, so weight a copy scaled to about 10 m tall against a scaled
    # copy of the armature, then put the copy back at its real size for the transfer
    k = 10.0 / H
    base.scale = (k, k, k)
    bpy.context.view_layer.update()
    select_only([base], base)
    bpy.ops.object.transform_apply(location=False, rotation=False, scale=True)
    big = rig.copy()
    big.data = rig.data.copy()
    bpy.context.scene.collection.objects.link(big)
    big.scale = (k, k, k)
    bpy.context.view_layer.update()
    names = [b.name for b in rig.data.bones if b.use_deform]
    t, src_share, method = None, 0.0, ""
    # finest voxel size first; stray inner shells (from thin or open parts) make heat weighting fail, so only the
    # largest connected shell is kept, and a coarser voxel size is tried if weighting still fails
    for div in (70, 45, 30, 20):
        if t is not None:
            bpy.data.objects.remove(t, do_unlink=True)
        t = base.copy()
        t.data = base.data.copy()
        bpy.context.scene.collection.objects.link(t)
        select_only([t], t)
        r = t.modifiers.new("remesh", "REMESH")
        r.mode = "VOXEL"
        r.voxel_size = 10.0 / div
        bpy.ops.object.modifier_apply(modifier="remesh")
        keep_largest_shell(t)
        select_only([t, big], big)
        bpy.ops.object.parent_set(type="ARMATURE_AUTO", keep_transform=True)
        src_share = weighted_share(t, names)
        method = f"heat on voxel size H/{div}"
        if src_share >= 0.98:
            break
    if src_share < 0.999:
        method += f" ({src_share:.1%} of vertices) + nearest bone for the rest"
        fill_nearest(t, big, names)
        src_share = weighted_share(t, names)
    bpy.data.objects.remove(base, do_unlink=True)
    t.name = "__weights_src"
    print("voxel copy:", len(t.data.vertices), "vertices,", method, "weighted share", round(src_share, 4))
    t.parent = None
    for m in list(t.modifiers):
        t.modifiers.remove(m)
    t.matrix_world = Matrix.Diagonal((1 / k, 1 / k, 1 / k, 1.0))
    bpy.data.objects.remove(big, do_unlink=True)
    bpy.context.view_layer.update()
    for o in meshes:
        clear_skin(o, rig)
        for n in names:
            o.vertex_groups.new(name=n)
        select_only([o], o)
        dt = o.modifiers.new("wt", "DATA_TRANSFER")
        dt.object = t
        dt.use_vert_data = True
        dt.data_types_verts = {"VGROUP_WEIGHTS"}
        dt.vert_mapping = "POLYINTERP_NEAREST"
        dt.layers_vgroup_select_src = "ALL"
        dt.layers_vgroup_select_dst = "NAME"
        if o.data.shape_keys:
            o.shape_key_clear()
        bpy.ops.object.modifier_apply(modifier="wt")
        mw = o.matrix_world.copy()
        o.parent = rig
        o.matrix_world = mw
        m = o.modifiers.new("Armature", "ARMATURE")
        m.object = rig
    bpy.data.objects.remove(t, do_unlink=True)
    return method


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--char", required=True)
    p.add_argument("--bones", required=True)
    a = p.parse_args(args_after_dashes(sys.argv))
    info, old, meshes, _ = open_prepared(a.char)
    with open(a.bones) as f:
        spec = json.load(f)
    for o in list(bpy.data.objects):
        if o.type == "ARMATURE" or o.name.startswith("__proxy"):
            bpy.data.objects.remove(o, do_unlink=True)
    for o in meshes:
        clear_skin(o, None)
    arm = bpy.data.armatures.new("Rig")
    rig = bpy.data.objects.new("Rig", arm)
    bpy.context.scene.collection.objects.link(rig)
    select_only([rig], rig)
    bpy.ops.object.mode_set(mode="EDIT")
    eb = {}
    for b in spec:
        e = arm.edit_bones.new(b["name"])
        e.head, e.tail = Vector(b["head"]), Vector(b["tail"])
        eb[b["name"]] = e
    for b in spec:
        if b.get("parent"):
            if b["parent"] not in eb:
                raise SystemExit(f"bone {b['name']}: parent {b['parent']} is not in the list")
            eb[b["name"]].parent = eb[b["parent"]]
            eb[b["name"]].use_connect = False
    bpy.ops.object.mode_set(mode="OBJECT")
    names = [b["name"] for b in spec]
    H = info["height_m"]
    method = "voxel copy (" + voxel(rig, meshes, H) + ") + transfer"
    share = min(weighted_share(o, names) for o in meshes)
    proxy = make_proxy(rig, meshes)
    save(a.char, rig, meshes, proxy, info.get("yaw_deg", 0), info["source"])
    with open(os.path.join(a.char, "build_rig.json"), "w") as f:
        json.dump({"method": method, "weighted_vertex_share": round(share, 4)}, f)
    print("weights:", method, round(share, 4))


if __name__ == "__main__":
    main()
