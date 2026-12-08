"""Shared Blender helpers. Everything here works from the character's own geometry (bounding box, armature, vertex
weights); nothing is specific to one character."""

import json
import math
import os

import bpy
import numpy as np
from bpy_extras.object_utils import world_to_camera_view
from mathutils import Matrix, Vector


def args_after_dashes(argv):
    return argv[argv.index("--") + 1:] if "--" in argv else argv[1:]


# ---------------------------------------------------------------- loading

def open_any(path):
    path = os.path.abspath(path)
    ext = os.path.splitext(path)[1].lower()
    if ext == ".blend":
        bpy.ops.wm.open_mainfile(filepath=path)
        return
    bpy.ops.wm.read_factory_settings(use_empty=True)
    if ext in (".glb", ".gltf"):
        bpy.ops.import_scene.gltf(filepath=path)
    elif ext == ".fbx":
        bpy.ops.import_scene.fbx(filepath=path)
    elif ext == ".obj":
        bpy.ops.wm.obj_import(filepath=path)
    else:
        raise SystemExit(f"unsupported character file {path}")


def open_prepared(char_dir):
    bpy.ops.wm.open_mainfile(filepath=os.path.join(os.path.abspath(char_dir), "prepared.blend"))
    with open(os.path.join(char_dir, "character.json")) as f:
        info = json.load(f)
    rig = bpy.data.objects.get(info["armature"]) if info.get("armature") else None
    meshes = [bpy.data.objects[m] for m in info["meshes"]]
    proxy = bpy.data.objects.get(info["proxy"]) if info.get("proxy") else None
    return info, rig, meshes, proxy


def mesh_world_points(objs, evaluated=True, max_points=None):
    """World coordinates of the vertices of objs (after modifiers if evaluated)."""
    dg = bpy.context.evaluated_depsgraph_get()
    out = []
    for o in objs:
        ob = o.evaluated_get(dg) if evaluated else o
        me = ob.to_mesh() if evaluated else ob.data
        co = np.empty(len(me.vertices) * 3)
        me.vertices.foreach_get("co", co)
        co = co.reshape(-1, 3)
        mw = np.array(ob.matrix_world)
        out.append(co @ mw[:3, :3].T + mw[:3, 3])
        if evaluated:
            ob.to_mesh_clear()
    pts = np.concatenate(out) if out else np.zeros((0, 3))
    if max_points and len(pts) > max_points:
        pts = pts[np.linspace(0, len(pts) - 1, max_points).astype(int)]
    return pts


def bbox(objs, evaluated=True):
    p = mesh_world_points(objs, evaluated)
    return p.min(0), p.max(0)


# ---------------------------------------------------------------- stage

def clear_stage():
    for o in list(bpy.data.objects):
        if o.type in ("CAMERA", "LIGHT") or o.name.startswith("__stage"):
            bpy.data.objects.remove(o, do_unlink=True)


def setup_stage(lo, hi, floor=True):
    """Floor, world light and lamps sized from the character's rest bounding box."""
    clear_stage()
    scene = bpy.context.scene
    size = float(max(hi - lo))
    centre = (lo + hi) / 2
    if floor:
        bpy.ops.mesh.primitive_plane_add(size=size * 30, location=(centre[0], centre[1], lo[2]))
        fl = bpy.context.active_object
        fl.name = "__stage_floor"
        m = bpy.data.materials.new("__stage_floor")
        m.use_nodes = True
        m.node_tree.nodes["Principled BSDF"].inputs["Base Color"].default_value = (0.82, 0.84, 0.88, 1)
        fl.data.materials.append(m)
    world = bpy.data.worlds.new("__stage_world")
    scene.world = world
    world.use_nodes = True
    world.node_tree.nodes["Background"].inputs["Color"].default_value = (0.9, 0.93, 0.97, 1)
    world.node_tree.nodes["Background"].inputs["Strength"].default_value = 0.6
    bpy.ops.object.light_add(type="SUN", location=(0, 0, 0))
    sun = bpy.context.active_object
    sun.name = "__stage_sun"
    sun.data.energy = 2.5
    sun.rotation_euler = (math.radians(40), math.radians(15), math.radians(30))
    bpy.ops.object.light_add(type="AREA", location=tuple(centre + np.array([-1.5, -2.0, 1.2]) * size))
    fill = bpy.context.active_object
    fill.name = "__stage_fill"
    fill.data.energy = 60 * size * size
    fill.data.size = 2 * size
    fill.rotation_euler = (Vector((0, 0, 0)) - Vector(fill.location)).to_track_quat("-Z", "Y").to_euler()
    bpy.ops.object.camera_add()
    cam = bpy.context.active_object
    cam.name = "__stage_camera"
    scene.camera = cam
    return cam


def aim(cam, target, yaw_deg, distance, elevation=0.0):
    a = math.radians(yaw_deg)
    t = Vector(tuple(target))
    cam.location = t + Vector((distance * math.sin(a), -distance * math.cos(a), elevation))
    cam.rotation_mode = "QUATERNION"
    cam.rotation_quaternion = (t - cam.location).to_track_quat("-Z", "Y")


def dance_camera(cam, lo, hi, width, height):
    """Fixed front camera for the dance: the frame is computed from the rest bounding box with room to move
    (visible area about 1.7 x the character's height and 1.3 x its width; floor about 12% above the bottom edge)."""
    scene = bpy.context.scene
    scene.render.resolution_x, scene.render.resolution_y = width, height
    H = float(hi[2] - lo[2])
    W = float(max(hi[0] - lo[0], hi[1] - lo[1]))
    aspect = width / height
    vis_h = max(1.7 * H, 1.3 * W / aspect)
    cam.data.type = "PERSP"
    cam.data.lens = 50
    cam.data.sensor_fit = "VERTICAL"
    cam.data.sensor_height = 24
    fov = 2 * math.atan(12 / 50)
    dist = vis_h / 2 / math.tan(fov / 2)
    target = Vector((float((lo[0] + hi[0]) / 2), 0.0, float(lo[2] + 0.38 * vis_h)))
    cam.location = target + Vector((0, -dist - float(hi[1] - lo[1]) / 2, 0.05 * vis_h))
    cam.rotation_mode = "QUATERNION"
    cam.rotation_quaternion = (target - cam.location).to_track_quat("-Z", "Y")
    cam.data.clip_end = dist * 10
    return dist


def setup_render(width, height, engine="eevee", samples=16, transparent=False):
    scene = bpy.context.scene
    engines = [e.identifier for e in bpy.types.RenderSettings.bl_rna.properties["engine"].enum_items]
    if engine == "eevee":
        scene.render.engine = next((e for e in ("BLENDER_EEVEE_NEXT", "BLENDER_EEVEE") if e in engines), "CYCLES")
        try:
            scene.eevee.taa_render_samples = samples
        except AttributeError:
            pass
    else:
        scene.render.engine = "BLENDER_WORKBENCH"
    scene.render.resolution_x, scene.render.resolution_y = width, height
    scene.render.resolution_percentage = 100
    scene.render.image_settings.file_format = "PNG"
    scene.render.film_transparent = transparent
    try:
        scene.view_settings.view_transform = "Standard"
    except TypeError:
        pass


def project(cam, pts):
    """World points -> pixel coordinates (x right, y down) in the current render size, plus depth."""
    scene = bpy.context.scene
    w, h = scene.render.resolution_x, scene.render.resolution_y
    out = []
    for p in pts:
        c = world_to_camera_view(scene, cam, Vector(tuple(float(x) for x in p)))
        out.append((c.x * w, (1 - c.y) * h, c.z))
    return np.array(out)


# ---------------------------------------------------------------- rig

def deform_bones(rig):
    return [b for b in rig.data.bones if b.use_deform] if rig else []


def bone_rest_world(rig, b):
    """Rest matrix (4x4) of bone b in world space; its rotation columns are the bone's local axes."""
    return rig.matrix_world @ b.matrix_local


def dominant_bone(obj, bone_names):
    """For each vertex of obj: index into bone_names of its largest weight (-1 if none) and that weight."""
    gi = {g.index: bone_names.index(g.name) for g in obj.vertex_groups if g.name in bone_names}
    n = len(obj.data.vertices)
    idx, wt = np.full(n, -1), np.zeros(n)
    for v in obj.data.vertices:
        best, bw = -1, 0.0
        for g in v.groups:
            k = gi.get(g.group)
            if k is not None and g.weight > bw:
                best, bw = k, g.weight
        idx[v.index], wt[v.index] = best, bw
    return idx, wt


def apply_channels(rig, channels, f):
    """Pose frame f of a curves.json: <bone>.quat [w,x,y,z] (bone rest frame), <bone>.loc [x,y,z] (bone rest
    frame, metres of the armature), <bone>.scale [x,y,z]."""
    for pb in rig.pose.bones:
        pb.rotation_mode = "QUATERNION"
        pb.rotation_quaternion = (1, 0, 0, 0)
        pb.location = (0, 0, 0)
        pb.scale = (1, 1, 1)
    for key, vals in channels.items():
        bone, ch = key.rsplit(".", 1)
        pb = rig.pose.bones.get(bone)
        if pb is None:
            continue
        v = vals[min(f, len(vals) - 1)]
        if ch == "quat":
            pb.rotation_quaternion = v
        elif ch == "loc":
            pb.location = v
        elif ch == "scale":
            pb.scale = v
    bpy.context.view_layer.update()
