"""Render stills from a built .blend.

blender -b file.blend -P scripts/render.py -- --views hero,side --out renders [--samples 64]
    [--res 1600x900] [--hide wings,engines] [--cam x,y,z --look x,y,z --lens 35 --name test]
    [--clip-y 0]   (cutaway: removes geometry with y below the value)
Camera coordinates are in aircraft axes (see params.py), not world axes.
"""
import argparse
import math
import os
import sys

import bpy
import bmesh
from mathutils import Vector

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import params as P  # noqa: E402

VIEWS = {  # name: (camera, target, lens or ("ortho", width), environment)
    "hero": ((-13.5, -17.5, 1.2), (12.2, 0, 0.35), 42, "studio"),
    "hero_rear": ((43, -19, 5.5), (14, 0, 0.6), 48, "studio"),
    "side": ((P.LENGTH / 2, -60, 0.9), (P.LENGTH / 2, 0, 0.9), ("ortho", 28.5), "studio"),
    "front": ((-60, 0, 0.9), (0, 0, 0.9), ("ortho", 28.5), "studio"),
    "top": ((P.LENGTH / 2, 0, 60), (P.LENGTH / 2, 0, 0), ("ortho", 49), "studio"),
    "nose": ((-4.2, -5.2, 0.7), (2.8, 0, 0.0), 50, "studio"),
}


def aim(cam, loc, tgt):
    off = Vector((0, 0, -P.GROUND_Z))
    cam.location = Vector(loc) + off
    d = Vector(tgt) - Vector(loc)
    cam.rotation_euler = d.to_track_quat("-Z", "Y").to_euler()


def gpu():
    pr = bpy.context.preferences.addons["cycles"].preferences
    for t in ("OPTIX", "CUDA"):
        try:
            pr.compute_device_type = t
            pr.get_devices()
            for d in pr.devices:
                d.use = d.type == t
            return "GPU"
        except TypeError:
            continue
    return "CPU"


SUN_AZ = 215  # sky texture rotation: sun ahead of the port wing


def concrete():
    """Apron slabs, 6 m square, with joints and mottling."""
    m = bpy.data.materials.new("apron")
    m.use_nodes = True
    N, L = m.node_tree.nodes, m.node_tree.links
    b = N["Principled BSDF"]
    co = N.new("ShaderNodeTexCoord").outputs["Object"]
    br = N.new("ShaderNodeTexBrick")
    br.offset = 0.0
    for k, v in (("Scale", 1.0), ("Mortar Size", 0.012), ("Mortar Smooth", 0.3), ("Brick Width", 6.0), ("Row Height", 6.0)):
        br.inputs[k].default_value = v
    br.inputs["Color1"].default_value = (0.30, 0.295, 0.285, 1)
    br.inputs["Color2"].default_value = (0.255, 0.25, 0.245, 1)
    br.inputs["Mortar"].default_value = (0.06, 0.06, 0.06, 1)
    n = N.new("ShaderNodeTexNoise")
    n.inputs["Scale"].default_value, n.inputs["Detail"].default_value = 0.35, 12
    r = N.new("ShaderNodeValToRGB")
    r.color_ramp.elements[0].position, r.color_ramp.elements[0].color = 0.3, (0.9, 0.9, 0.9, 1)
    r.color_ramp.elements[1].position, r.color_ramp.elements[1].color = 0.7, (1.04, 1.04, 1.04, 1)
    mx = N.new("ShaderNodeVectorMath")
    mx.operation = "MULTIPLY"
    f = N.new("ShaderNodeTexNoise")
    f.inputs["Scale"].default_value, f.inputs["Detail"].default_value = 60, 4
    bp = N.new("ShaderNodeBump")
    bp.inputs["Strength"].default_value, bp.inputs["Distance"].default_value = 0.25, 0.004
    for t in (br, n, f):
        L.new(co, t.inputs["Vector"])
    L.new(n.outputs[0], r.inputs[0])
    L.new(br.outputs[0], mx.inputs[0])
    L.new(r.outputs[0], mx.inputs[1])
    L.new(mx.outputs[0], b.inputs["Base Color"])
    L.new(f.outputs[0], bp.inputs["Height"])
    L.new(bp.outputs[0], b.inputs["Normal"])
    b.inputs["Roughness"].default_value = 0.62
    return m


def environment(kind):
    sc = bpy.context.scene
    w = bpy.data.worlds.new("env")
    sc.world = w
    w.use_nodes = True
    nt = w.node_tree
    bg = nt.nodes["Background"]
    if kind == "studio":
        tc, sp, r = (nt.nodes.new(n) for n in ("ShaderNodeTexCoord", "ShaderNodeSeparateXYZ", "ShaderNodeValToRGB"))
        nt.links.new(tc.outputs["Generated"], sp.inputs[0])
        nt.links.new(sp.outputs["Z"], r.inputs[0])
        e = r.color_ramp.elements
        e[0].position, e[0].color = 0.5, (0.62, 0.66, 0.7, 1)
        e[1].position, e[1].color = 0.85, (0.16, 0.27, 0.46, 1)
        nt.links.new(r.outputs[0], bg.inputs["Color"])
        bg.inputs["Strength"].default_value = 0.9
        for nm, loc, rot, size, en in (("key", (-6, -20, 20), (42, 0, -18), 16, 5200),
                                       ("fill", (12, 24, 14), (-58, 0, 0), 20, 2200),
                                       ("rim", (40, 6, 14), (0, 62, 0), 12, 2400)):
            l = bpy.data.lights.new(nm, "AREA")
            l.energy, l.size = en, size
            o = bpy.data.objects.new(nm, l)
            o.location, o.rotation_euler = loc, [math.radians(a) for a in rot]
            sc.collection.objects.link(o)
        import materials as M
        me = bpy.data.meshes.new("ground")
        s = 400
        me.from_pydata([(-s, -s, 0), (s, -s, 0), (s, s, 0), (-s, s, 0)], [], [(0, 1, 2, 3)])
        me.materials.append(M.mat("ground"))
        sc.collection.objects.link(bpy.data.objects.new("ground", me))
    elif kind == "apron":
        sky = nt.nodes.new("ShaderNodeTexSky")
        sky.sky_type = "MULTIPLE_SCATTERING"
        sky.sun_elevation, sky.sun_rotation = math.radians(16), math.radians(SUN_AZ)
        sky.sun_size, sky.sun_intensity = math.radians(1.5), 0.5
        sky.aerosol_density, sky.ozone_density = 1.4, 2.0
        nt.links.new(sky.outputs[0], bg.inputs["Color"])
        bg.inputs["Strength"].default_value = 0.13
        me = bpy.data.meshes.new("ground")
        s = 3000
        me.from_pydata([(-s, -s, 0), (s, -s, 0), (s, s, 0), (-s, s, 0)], [], [(0, 1, 2, 3)])
        me.materials.append(concrete())
        sc.collection.objects.link(bpy.data.objects.new("ground", me))
    else:  # daylight through the cabin windows
        tc, sp, r = (nt.nodes.new(n) for n in ("ShaderNodeTexCoord", "ShaderNodeSeparateXYZ", "ShaderNodeValToRGB"))
        nt.links.new(tc.outputs["Generated"], sp.inputs[0])
        mr = nt.nodes.new("ShaderNodeMapRange")
        mr.inputs["From Min"].default_value = -1.0
        nt.links.new(sp.outputs["Z"], mr.inputs["Value"])
        nt.links.new(mr.outputs[0], r.inputs[0])
        e = r.color_ramp.elements
        e[0].position, e[0].color = 0.494, (0.30, 0.31, 0.31, 1)   # apron
        e[1].position, e[1].color = 0.75, (0.36, 0.60, 1.0, 1)
        e.new(0.5).color = (0.86, 0.92, 1.0, 1)                     # haze at the horizon
        nt.links.new(r.outputs[0], bg.inputs["Color"])
        bg.inputs["Strength"].default_value = 2.2


def clip_y(limit):
    for ob in [o for o in bpy.context.scene.objects if o.type == "MESH" and o.name != "ground"]:
        mw = ob.matrix_world
        ys = [(mw @ Vector(c)).y for c in ob.bound_box]
        if min(ys) >= limit:
            continue
        if max(ys) <= limit:
            ob.hide_render = True
            continue
        if ob.data.users > 1:
            ob.data = ob.data.copy()
        inv = mw.inverted()
        bm = bmesh.new()
        bm.from_mesh(ob.data)
        bmesh.ops.bisect_plane(bm, geom=list(bm.verts) + list(bm.edges) + list(bm.faces),
                               plane_co=inv @ Vector((0, limit, 0)),
                               plane_no=(inv.to_3x3() @ Vector((0, 1, 0))).normalized(),
                               clear_inner=True)
        bm.to_mesh(ob.data)
        bm.free()


def open_door(deg):
    bpy.data.objects["fuselage_door_hinge"].rotation_euler.x = math.radians(deg)


def drop_stage():
    """Remove the presentation set-up that build.py stores in the file."""
    c = bpy.data.collections.get("stage")
    if c:
        for o in list(c.objects):
            bpy.data.objects.remove(o)
        bpy.data.collections.remove(c)


def main():
    argv = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
    ap = argparse.ArgumentParser()
    ap.add_argument("--views", default="")
    ap.add_argument("--out", default=os.path.join(HERE, "..", "renders"))
    ap.add_argument("--samples", type=int, default=48)
    ap.add_argument("--res", default="1600x900")
    ap.add_argument("--hide", default="")
    ap.add_argument("--clip-y", type=float)
    ap.add_argument("--cam")
    ap.add_argument("--look")
    ap.add_argument("--lens", type=float, default=35)
    ap.add_argument("--ortho", type=float)
    ap.add_argument("--env", default="studio")
    ap.add_argument("--exposure", type=float, default=0.0)
    ap.add_argument("--name", default="test")
    ap.add_argument("--door", type=float, help="main door angle in degrees, 0 closed, 118 open")
    a = ap.parse_args(argv)

    sc = bpy.context.scene
    drop_stage()
    if a.door is not None:
        open_door(a.door)
    sc.render.engine = "CYCLES"
    sc.cycles.device = gpu()
    sc.cycles.samples = a.samples
    sc.cycles.use_denoising = True
    sc.cycles.transparent_max_bounces = 24
    sc.cycles.max_bounces = 10
    sc.render.resolution_x, sc.render.resolution_y = (int(v) for v in a.res.split("x"))
    sc.view_settings.view_transform = "AgX"
    sc.view_settings.exposure = a.exposure
    for n in filter(None, a.hide.split(",")):
        if n in bpy.data.collections:
            bpy.data.collections[n].hide_render = True
        for o in bpy.data.objects:
            if o.name.startswith(n):
                o.hide_render = True
    jobs = [(v, *VIEWS[v]) for v in a.views.split(",") if v]
    if a.cam:
        t = lambda s: tuple(float(v) for v in s.split(","))  # noqa: E731
        jobs.append((a.name, t(a.cam), t(a.look), ("ortho", a.ortho) if a.ortho else a.lens, a.env))
    environment(a.env if a.env != "studio" else jobs[0][4])
    bpy.context.view_layer.update()
    if a.clip_y is not None:
        clip_y(a.clip_y)
    cd = bpy.data.cameras.new("cam")
    cd.clip_start = 0.02
    cam = bpy.data.objects.new("cam", cd)
    sc.collection.objects.link(cam)
    sc.camera = cam
    for name, loc, tgt, lens, _ in jobs:
        if isinstance(lens, tuple):
            cd.type, cd.ortho_scale = "ORTHO", lens[1]
        else:
            cd.type, cd.lens = "PERSP", lens
        aim(cam, loc, tgt)
        sc.render.filepath = os.path.abspath(os.path.join(a.out, name + ".png"))
        bpy.ops.render.render(write_still=True)
        print("RENDERED", sc.render.filepath)


if __name__ == "__main__":
    main()
