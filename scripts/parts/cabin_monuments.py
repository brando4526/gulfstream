"""Cabin monuments (closets, galley, lavatory, baggage compartment) and the helpers shared with cabin.py."""
import math

import bpy
import bmesh
import numpy as np
from mathutils import Matrix, Vector
from mathutils.geometry import delaunay_2d_cdt

import g4lib as g
import materials as M
import params as P

L = P.LINER
FZ = P.FLOOR_Z
UP = Vector((0, 0, 1))
X_GAL, X_LAV, X_BAG = P.cx(P.GALLEY[1]), P.cx(P.LAV[0]), P.CABIN_X1   # aft end of the galley, start of lavatory and baggage


# ---------------------------------------------------------------- liner section
def zl(x, y):
    """Height of the liner at half width y (upper half)."""
    w, zt, _, zm, nt, _ = L.section(x)
    return zm + (zt - zm) * (1 - min(abs(y) / w, 1) ** nt) ** (1 / nt)


def yl(x, z):
    """Half width of the liner at height z."""
    w, zt, zb, zm, nt, nb = L.section(x)
    h, n = (zt - zm, nt) if z >= zm else (zm - zb, nb)
    return w * (1 - min(abs(z - zm) / h, 1) ** n) ** (1 / n)


def v_at(x, y, z):
    return math.atan2(y, z - L.section(x)[3]) * g.R0


def vy(x, y):
    return v_at(x, y, zl(x, y))


def vz(x, z):
    return v_at(x, yl(x, z), z)


# ---------------------------------------------------------------- mesh helpers
def soft(ob, limit=50):
    """Area weighted corner normals: flat faces stay flat, bevels blend."""
    me = ob.data
    nl, nf = len(me.loops), len(me.polygons)
    vi = np.empty(nl, np.int32)
    me.loops.foreach_get("vertex_index", vi)
    fn, fa, tot = np.empty(nf * 3), np.empty(nf), np.empty(nf, np.int32)
    me.polygons.foreach_get("normal", fn)
    me.polygons.foreach_get("area", fa)
    me.polygons.foreach_get("loop_total", tot)
    fn = fn.reshape(-1, 3)
    lf = np.repeat(np.arange(nf), tot)
    order = np.argsort(vi, kind="stable")
    cnt = np.bincount(vi, minlength=len(me.vertices))
    start = np.concatenate(([0], np.cumsum(cnt)[:-1]))
    k = cnt[vi]
    a = np.repeat(np.arange(nl), k)
    within = np.arange(len(a)) - np.repeat(np.cumsum(k) - k, k)
    b = order[start[vi[a]] + within]
    na, nb = fn[lf[a]], fn[lf[b]]
    w = np.where(np.einsum("ij,ij->i", na, nb) > math.cos(math.radians(limit)), fa[lf[b]], 0) + 1e-14
    out = np.stack([np.bincount(a, nb[:, c] * w, nl) for c in range(3)], 1)
    ln = np.linalg.norm(out, axis=1)
    out = np.where(ln[:, None] > 1e-16, out / np.maximum(ln, 1e-16)[:, None], fn[lf])
    me.shade_smooth()
    me.normals_split_custom_set(out.tolist())
    return ob


def bevel(ob, w, seg=2, limit=30):
    bm = bmesh.new()
    bm.from_mesh(ob.data)
    es = [e for e in bm.edges if e.is_manifold and e.calc_face_angle(0) > math.radians(limit)]
    bmesh.ops.bevel(bm, geom=es, offset=w, segments=seg, profile=0.5, affect="EDGES", clamp_overlap=True)
    bm.to_mesh(ob.data)
    bm.free()
    return soft(ob)


def box(name, xs, ys, zs, coll, mat, r=0.002, seg=2):
    lo = [min(q) for q in (xs, ys, zs)]
    hi = [max(q) for q in (xs, ys, zs)]
    return soft(g.rbox(name, [(a + b) / 2 for a, b in zip(lo, hi)], [b - a for a, b in zip(lo, hi)],
                       coll, mat, r=r, seg=seg))


def prism(name, pts, plane, a0, a1, coll, mat, b=0.0, seg=2):
    return soft(g.prism(name, pts, plane, a0, a1, coll, mat, bevel=b, seg=seg))


def frame(o, n, up=UP):
    """Local axes on a face: w along the normal n, v up, u to the right of someone looking at the face."""
    n = Vector(n).normalized()
    v = (Vector(up) - n * n.dot(Vector(up))).normalized()
    u = v.cross(n)
    m = Matrix((u, v, n)).transposed().to_4x4()
    m.translation = Vector(o)
    return m


def triangulate(outer, holes):
    pts, edges = [], []
    for lp in [outer] + list(holes):
        b = len(pts)
        pts += [Vector((p[0], p[1])) for p in lp]
        edges += [(b + i, b + (i + 1) % len(lp)) for i in range(len(lp))]
    v, _, f, *_ = delaunay_2d_cdt(pts, edges, [], 0, 1e-7)
    keep = []
    for t in f:
        c = (sum(v[i].x for i in t) / len(t), sum(v[i].y for i in t) / len(t))
        if g.in_poly(c, outer) and not any(g.in_poly(c, h) for h in holes):
            keep.append(t)
    return v, keep


def plate(name, outer, holes, fr, t, coll, mat, b=0.002, seg=2):
    """Solid panel with real openings. Outlines are local (u, v); the front face is w = 0, the back w = -t."""
    prof = [(b * (1 - math.sin(q)), b * (1 - math.cos(q)))
            for q in (math.pi / 2 * k / seg for k in range(seg + 1))] if b else [(0, 0)]
    prof.append((0, t))
    verts, faces = [], []
    for k, lp in enumerate([outer] + list(holes)):
        sg, n, base = (1 if k else -1), len(lp), len(verts)
        for ins, d in prof:
            verts += [(p[0], p[1], -d) for p in (g.offset_loop(lp, sg * ins) if ins else lp)]
        for r in range(len(prof) - 1):
            for i in range(n):
                j = (i + 1) % n
                faces.append((base + r * n + i, base + r * n + j, base + (r + 1) * n + j, base + (r + 1) * n + i))
    for ins, d in (prof[0], prof[-1]):
        v, f = triangulate(g.offset_loop(outer, -ins) if ins else outer,
                           [g.offset_loop(h, ins) if ins else h for h in holes])
        base = len(verts)
        verts += [(p.x, p.y, -d) for p in v]
        faces += [tuple(base + i for i in q) for q in f]
    ob = g.mesh_obj(name, [fr @ Vector(v) for v in verts], faces, coll, mat)
    g.weld(ob, 1e-6)
    return soft(ob)


def rect(u0, u1, v0, v1, r=0.0, seg=4):
    if r:
        return g.rounded_rect((u0 + u1) / 2, (v0 + v1) / 2, u1 - u0, v1 - v0, r, seg)
    return [(u0, v0), (u1, v0), (u1, v1), (u0, v1)]


def circle(u, v, r, seg=24):
    return g.superellipse(u, v, 2 * r, 2 * r, 2, seg)


def as_mesh(ob):
    """Keep only the mesh of a master that is always used through `place`."""
    me = ob.data
    me.name = ob.name
    bpy.data.objects.remove(ob)
    return me


def place(src, name, coll, m):
    """Object sharing the mesh of src (object or mesh) at a matrix."""
    c = bpy.data.objects.new(name, getattr(src, "data", src))
    c.matrix_basis = m
    coll.objects.link(c)
    return c


def side_block(name, x0, x1, yin, side, coll, mat, z0=FZ, z1=None, yin1=None, gap=0.004, b=0.003):
    """Cabinet body from the aisle face yin out to the liner; z1 None runs it up to the ceiling."""
    n = 2 if x0 > 5.2 and x1 < 15.7 else 5
    yin1 = yin if yin1 is None else yin1
    rings = []
    for k in range(n):
        x, y = g.lerp(x0, x1, k / (n - 1)), g.lerp(yin, yin1, k / (n - 1))
        top = zl(x, y) - gap if z1 is None else z1
        a0, a1 = (vy(x, y) if z1 is None else vz(x, z1)), vz(x, z0)
        arc = [L.pt(x, g.lerp(a0, a1, j / 32), -gap) for j in range(33)]
        ring = [(y, z0), (y, top)] + [(p.y, p.z) for p in arc[1 if z1 is None else 0:]]
        if z1 is not None:
            ring[2] = (ring[2][0], z1)
        ring[-1] = (ring[-1][0], z0)
        rings.append([(x, side * p[0], p[1]) for p in ring])
    return bevel(g.loft(name, rings, coll, mat), b)


def quad_uv(name, fr, w, h, coll, mat):
    """Screen face centred on the frame, with UVs."""
    pts = [(-w / 2, -h / 2), (w / 2, -h / 2), (w / 2, h / 2), (-w / 2, h / 2)]
    ob = g.mesh_obj(name, [fr @ Vector((*p, 0)) for p in pts], [(0, 1, 2, 3)], coll, mat, smooth=False)
    uv = ob.data.uv_layers.new(name="UVMap")
    for li, q in zip(ob.data.polygons[0].loop_indices, ((0, 0), (1, 0), (1, 1), (0, 1))):
        uv.data[li].uv = q
    return ob


def label(name, body, size, fr, uvw, coll, mat, align="CENTER", bold=0.0):
    """Flat lettering on a frame; bold thickens the strokes by about that many metres."""
    obs = []
    for k in ((0,) if not bold else (0, -1, 1)):
        ob = g.text_obj(name, body, size, coll, mat, align=align)
        ob.data.transform(fr @ Matrix.Translation(Vector(uvw) + Vector((k * bold / 2, 0, 0))))
        obs.append(ob)
    return g.join(name, obs) if bold else obs[0]


def ball(name, c, r, coll, mat, rot=None, seg=12):
    bm = bmesh.new()
    bmesh.ops.create_uvsphere(bm, u_segments=seg, v_segments=max(6, seg // 2 + 1), radius=1)
    bmesh.ops.scale(bm, vec=Vector(r), verts=bm.verts)
    return g._finish(name, bm, c, rot, coll, mat, angle=180)


def tint(k=1.0):
    """Warm white of the cabin lamps as a camera balanced for the cabin sees it."""
    return (k, 0.90 * k, 0.77 * k)


def area(name, loc, direction, sx, sy, power, spread=180, color=None):
    """Rectangular lamp, sx along the aircraft, shining along direction."""
    li = bpy.data.lights.new(name, "AREA")
    li.shape, li.size, li.size_y, li.energy = "RECTANGLE", sx, sy, power
    li.color, li.spread = color or tint(), math.radians(spread)
    ob = bpy.data.objects.new(name, li)
    n = -Vector(direction).normalized()
    ax = Vector((1, 0, 0)) if abs(n.x) < 0.9 else Vector((0, 1, 0))
    u = (ax - n * n.dot(ax)).normalized()
    m = Matrix((u, n.cross(u), n)).transposed().to_4x4()
    m.translation = Vector(loc)
    ob.matrix_basis = m
    ob.visible_camera = False
    g.collection("cabin_lights", g.collection("cabin")).objects.link(ob)
    return ob


# ---------------------------------------------------------------- materials
def _new(name, color, rough, metal=0.0, **kw):
    """(material, nodes, links, bsdf, object coordinates) or (material, None...) when it already exists."""
    old = bpy.data.materials.get(name)
    if old:
        return old, None, None, None, None
    m = M.custom(name, color, rough, metal, **kw)
    N, K = m.node_tree.nodes, m.node_tree.links
    return m, N, K, N["Principled BSDF"], N.new("ShaderNodeTexCoord").outputs["Object"]


def _noise(N, K, co, scale, size=1.0, detail=4, dist=0.0):
    mp, t = N.new("ShaderNodeMapping"), N.new("ShaderNodeTexNoise")
    mp.inputs["Scale"].default_value = scale
    t.inputs["Scale"].default_value, t.inputs["Detail"].default_value = size, detail
    t.inputs["Distortion"].default_value = dist
    K.new(co, mp.inputs["Vector"])
    K.new(mp.outputs[0], t.inputs["Vector"])
    return t.outputs[0]


def _math(N, K, op, a, b=None, c=None, clamp=False):
    n = N.new("ShaderNodeMath")
    n.operation, n.use_clamp = op, clamp
    for i, q in enumerate((a, b, c)):
        if q is None:
            continue
        if isinstance(q, (int, float)):
            n.inputs[i].default_value = q
        else:
            K.new(q, n.inputs[i])
    return n.outputs[0]


def _ramp(N, K, fac, stops):
    r = N.new("ShaderNodeValToRGB")
    e = r.color_ramp.elements
    while len(e) < len(stops):
        e.new(0.5)
    for q, (p, c) in zip(e, stops):
        q.position, q.color = p, (*c, 1)
    K.new(fac, r.inputs[0])
    return r.outputs[0]


def _bump(N, K, b, h, strength, dist):
    q = N.new("ShaderNodeBump")
    q.inputs["Strength"].default_value, q.inputs["Distance"].default_value = strength, dist
    K.new(h, q.inputs["Height"])
    K.new(q.outputs[0], b.inputs["Normal"])


def oak(axis="Z"):
    """Light greige straight-grained oak, satin; the grain runs along the given aircraft axis."""
    m, N, K, b, co = _new("cabin_oak_" + axis.lower(), (0.315, 0.258, 0.193), 0.42, coat=0.12)
    if N:
        b.inputs["Coat Roughness"].default_value = 0.25
        k = "XYZ".index(axis)
        sc = lambda along, across: [along if i == k else across for i in range(3)]  # noqa: E731
        fine = _noise(N, K, co, sc(2.0, 150), 1.0, 5, 0.3)
        broad = _noise(N, K, co, sc(0.7, 17), 1.0, 3, 0.8)
        mix = _math(N, K, "MULTIPLY_ADD", fine, 0.55, _math(N, K, "MULTIPLY", broad, 0.45))
        K.new(_ramp(N, K, mix, [(0.33, (0.245, 0.198, 0.147)), (0.48, (0.315, 0.258, 0.193)),
                                (0.66, (0.375, 0.312, 0.238))]), b.inputs["Base Color"])
        _bump(N, K, b, fine, 0.12, 0.0006)
    return m


def marble(name="cabin_marble", base=(0.80, 0.79, 0.77), vein=(0.42, 0.41, 0.41), rough=0.14, scale=1.6, coat=0.5):
    m, N, K, b, co = _new(name, base, rough, coat=coat)
    if N:
        def veins(size, width, dist):
            n = _noise(N, K, co, (1, 0.6, 1), size, 8, dist)
            d = _math(N, K, "ABSOLUTE", _math(N, K, "SUBTRACT", n, 0.5))
            return _math(N, K, "SUBTRACT", 1.0, _math(N, K, "DIVIDE", d, width), clamp=True)
        big, small = veins(scale, 0.022, 1.6), veins(scale * 3.1, 0.012, 1.0)
        cloud = _noise(N, K, co, (1, 1, 1), scale * 1.3, 4)
        f = _math(N, K, "MULTIPLY_ADD", small, 0.25, _math(N, K, "MULTIPLY", big, _math(N, K, "MULTIPLY", cloud, 1.2)))
        K.new(_ramp(N, K, f, [(0.0, base), (1.0, vein)]), b.inputs["Base Color"])
    return m


def carpet():
    """Pale grey-beige cut pile with broad diagonal herringbone ribs."""
    m, N, K, b, co = _new("cabin_carpet", (0.47, 0.445, 0.405), 0.97, sheen=0.3)
    if N:
        width, pitch = 0.15, 0.030                # bands along the cabin, rib spacing along x
        s = N.new("ShaderNodeSeparateXYZ")
        K.new(co, s.inputs[0])
        band = _math(N, K, "FLOOR", _math(N, K, "DIVIDE", s.outputs[1], width))
        d = _math(N, K, "ADD", s.outputs[0], _math(N, K, "PINGPONG", s.outputs[1], width))
        d = _math(N, K, "MULTIPLY_ADD", band, pitch / 2, d)
        valley = _math(N, K, "POWER", _math(N, K, "ABSOLUTE", _math(N, K, "COSINE", _math(N, K, "MULTIPLY", d, math.pi / pitch))), 4)
        tuft, loop = _noise(N, K, co, (1, 1, 1), 520, 2), _noise(N, K, co, (1, 1, 1), 170, 3)
        pile = _math(N, K, "MULTIPLY_ADD", tuft, 0.6, _math(N, K, "MULTIPLY", loop, 0.4))
        h = _math(N, K, "SUBTRACT", _math(N, K, "MULTIPLY", pile, 1.3), _math(N, K, "MULTIPLY", valley, 0.55))
        tone = _math(N, K, "MULTIPLY_ADD", valley, -0.10, pile)
        K.new(_ramp(N, K, tone, [(0.30, (0.33, 0.31, 0.28)), (0.50, (0.47, 0.445, 0.405)), (0.68, (0.60, 0.575, 0.53))]),
              b.inputs["Base Color"])
        _bump(N, K, b, h, 0.8, 0.0035)
    return m


def linen():
    """Warm white wall covering with a fine, slightly irregular linen weave."""
    m, N, K, b, co = _new("cabin_linen", (0.80, 0.785, 0.75), 0.85)
    if N:
        weft = _noise(N, K, co, (14, 14, 620), 1.0, 3)
        warp = _noise(N, K, co, (620, 14, 14), 1.0, 3)
        w = _math(N, K, "MULTIPLY_ADD", weft, 0.55, _math(N, K, "MULTIPLY", warp, 0.45))
        K.new(_ramp(N, K, w, [(0.36, (0.70, 0.68, 0.64)), (0.50, (0.80, 0.785, 0.75)), (0.64, (0.86, 0.85, 0.82))]),
              b.inputs["Base Color"])
        _bump(N, K, b, w, 0.35, 0.0009)
    return m


def reeded_glass():
    """Milky ribbed glass with a blurred view of the cabinet behind it."""
    m, N, K, b, _ = _new("cabin_reeded_glass", (0.62, 0.60, 0.57), 0.16)
    if N:
        b.inputs["Transmission Weight"].default_value = 0.8
        b.inputs["IOR"].default_value = 1.25
    return m


def shade_mat():
    """Pleated shade fabric that glows when daylight stands behind it."""
    m, N, K, b, _ = _new("cabin_shade", (0.78, 0.75, 0.69), 0.9)
    if N:
        t, mix = N.new("ShaderNodeBsdfTranslucent"), N.new("ShaderNodeMixShader")
        t.inputs["Color"].default_value = (0.8, 0.76, 0.68, 1)
        mix.inputs[0].default_value = 0.3
        K.new(b.outputs[0], mix.inputs[1])
        K.new(t.outputs[0], mix.inputs[2])
        K.new(mix.outputs[0], N["Material Output"].inputs["Surface"])
    return m


CUSTOM = {
    "ceiling": dict(color=(0.86, 0.85, 0.82), rough=0.8),
    "valance": dict(color=(0.82, 0.80, 0.765), rough=0.55, bump=("leather", 300, 0.05)),
    "reveal": dict(color=(0.80, 0.785, 0.75), rough=0.6),
    "joint": dict(color=(0.55, 0.52, 0.47), rough=0.8),
    "black": dict(color=(0.016, 0.016, 0.018), rough=0.5),
    "door_dark": dict(color=(0.030, 0.027, 0.025), rough=0.36, coat=0.2),
    "ring": dict(color=(0.62, 0.59, 0.54), rough=0.3, metal=0.85),
    "pane": dict(color=(0.95, 0.97, 0.98), rough=0.02, alpha_glass=0.02),
    "glass": dict(color=(0.985, 0.992, 0.99), rough=0.01, alpha_glass=0.02),
    "led": dict(color=(1.0, 0.88, 0.72), rough=0.5, emit=5),
    "led_soft": dict(color=(1.0, 0.90, 0.77), rough=0.5, emit=1.6),
    "bag_lining": dict(color=(0.40, 0.41, 0.42), rough=0.7, bump=("noise", 260, 0.1)),
    "bag_floor": dict(color=(0.17, 0.175, 0.185), rough=0.8, bump=("noise", 700, 0.3)),
    "web": dict(color=(0.30, 0.05, 0.02), rough=0.8),
    "red": dict(color=(0.55, 0.02, 0.02), rough=0.5),
    "case_a": dict(color=(0.025, 0.04, 0.07), rough=0.35),
    "case_b": dict(color=(0.42, 0.40, 0.37), rough=0.35),
    "case_c": dict(color=(0.13, 0.055, 0.025), rough=0.5, bump=("leather", 200, 0.15)),
    "leaf": dict(color=(0.05, 0.13, 0.035), rough=0.5),
    "petal": dict(color=(0.85, 0.82, 0.80), rough=0.6),
    "coffee": dict(color=(0.03, 0.012, 0.005), rough=0.1),
    "icon": dict(color=(0.85, 0.92, 1.0), rough=0.5, emit=1.2),
}


def cm(name):
    old = bpy.data.materials.get("cabin_" + name)
    if old:
        return old
    m = M.custom("cabin_" + name, **CUSTOM[name])
    if "alpha_glass" in CUSTOM[name]:       # colourless; tableware shows more of its outline than the panes
        N = m.node_tree.nodes
        b = N["Principled BSDF"]
        b.inputs["Base Color"].default_value, b.inputs["Metallic"].default_value = (0.95, 0.96, 0.96, 1), 1.0
        if name == "glass":
            next(n for n in N if n.type == "MATH" and n.operation == "POWER").inputs[1].default_value = 1.7
    return m


# ---------------------------------------------------------------- small parts
def pull(coll, length=0.12):
    """Black finger pull, L section. Local: along u, hanging from v = 0, sticking out along w."""
    name = f"cabin_pull_{int(length * 1000)}"
    if name in bpy.data.meshes:
        return bpy.data.meshes[name]
    pts = [(0.0025, -0.001), (0.0025, 0.016), (-0.011, 0.016), (-0.011, 0.0135), (0, 0.0135), (0, -0.001)]
    return as_mesh(prism(name, pts, "YZ", -length / 2, length / 2, coll, cm("black"), 0.0007, 1))


def put_pull(coll, name, o, n, length=0.12, vertical=0):
    """vertical +1/-1 turns the pull by 90 degrees either way."""
    m = frame(o, n)
    if vertical:
        m = m @ Matrix.Rotation(math.pi / 2 * vertical, 4, "Z")
    return place(pull(coll, length), name, coll, m)


def downlight_master(coll):
    name = "cabin_downlight"
    if name in bpy.data.meshes:
        return bpy.data.meshes[name]
    ring = g.revolve("t", [(-0.0005, 0.0385), (0.0018, 0.037), (0.0022, 0.031), (0.0005, 0.0285), (-0.016, 0.0255)],
                     coll, cm("ring"), "Z", seg=40)
    cup = g.revolve("t", [(-0.015, 0.0262), (-0.024, 0.024), (-0.024, 0.0)], coll, cm("black"), "Z", seg=40)
    lens = g.revolve("t", [(-0.0235, 0.021), (-0.0205, 0.018), (-0.0195, 0.0)], coll, cm("led"), "Z", seg=32)
    return as_mesh(g.join(name, [ring, cup, lens]))


def downlight(coll, name, x, y):
    """Recessed ceiling spot. The shell cuts the matching hole through `downlight_hole`."""
    v = vy(x, y) * (1 if y >= 0 else -1)
    fr = frame(L.pt(x, v), -L.nrm(x, v), up=(1, 0, 0))
    return place(downlight_master(coll), name, coll, fr)


def downlight_hole(x, y):
    v = vy(x, y) * (1 if y >= 0 else -1)
    return [(x + 0.031 * math.cos(t), v + 0.0355 * math.sin(t)) for t in (2 * math.pi * k / 20 for k in range(20))]


# ceiling spots per zone (x, y), shared by the shell (holes) and the monuments (lamps)
SPOTS_FWD = [(X_GAL - d, y) for d, y in ((1.79, 0.0), (1.31, 0.04), (0.77, 0.04), (0.23, 0.04))] + [(P.DOOR_X, -0.50)]
SPOTS_LAV = [(X_LAV - 0.26, 0.0), (X_LAV + 0.39, 0.12), (X_LAV + 0.44, -0.50)]


def touch_panel(coll, name, fr, w=0.075, h=0.12, text=None):
    """Small black glass control with a lit read-out."""
    parts = [plate("t", rect(-w / 2 - .003, w / 2 + .003, -h / 2 - .003, h / 2 + .003, 0.009), [],
                   fr @ Matrix.Translation((0, 0, 0.005)), 0.006, coll, cm("ring"), 0.0012),
             plate("t", rect(-w / 2, w / 2, -h / 2, h / 2, 0.007), [],
                   fr @ Matrix.Translation((0, 0, 0.0065)), 0.004, coll, M.mat("screen_off"), 0.0008)]
    if text:
        parts.append(label("t", text, 0.024, fr, (0, h * 0.2, 0.0071), coll, cm("icon")))
    for i in range(3):
        for j in range(2):
            parts.append(plate("t", circle((i - 1) * w * 0.28, -h * (0.12 + 0.2 * j), 0.0042, 14), [],
                               fr @ Matrix.Translation((0, 0, 0.0071)), 0.0005, coll, cm("icon"), 0))
    return g.join(name, parts)


def tumbler(coll, name, h=0.095, r=0.034):
    return g.revolve(name, [(0, 0), (0, r * .86), (h * .5, r * .95), (h, r), (h, r - .0015), (h * .5, r * .95 - .0015),
                            (.008, r * .86 - .002), (.007, 0)], coll, cm("glass"), "Z", seg=32)


def wine_glass(coll, name):
    return g.revolve(name, [(0, 0), (0, .031), (.002, .031), (.006, .006), (.012, .0035), (.078, .0035), (.088, .012),
                            (.105, .030), (.135, .036), (.175, .029), (.175, .028), (.135, .035), (.106, .029),
                            (.091, .012), (.088, 0)], coll, cm("glass"), "Z", seg=32)


def cup(coll, name):
    c = M.mat("ceramic")
    parts = [g.revolve("t", [(0, 0), (0, .034), (.004, .058), (.0065, .068), (.0085, .068), (.006, .056), (.003, 0)],
                       coll, c, "Z", seg=40),
             g.revolve("t", [(.004, 0), (.004, .02), (.012, .029), (.052, .037), (.056, .0385), (.056, .0365),
                             (.05, .035), (.014, .026), (.009, 0)], coll, c, "Z", seg=40),
             g.revolve("t", [(.044, 0), (.044, .0338)], coll, cm("coffee"), "Z", seg=32),
             g.tube("t", [(.035 + .022 * math.sin(a), 0, .034 + .015 * math.cos(a))
                          for a in (math.pi * k / 9 for k in range(10))], .0032, coll, c, seg=8)]
    return g.join(name, parts)


def at(ob, x, y, z, rot=0.0):
    ob.location, ob.rotation_euler = (x, y, z), (0, 0, math.radians(rot))
    return ob


def tap(coll, name, x, y, z, toward, h=0.25, reach=0.075, r=0.0085):
    """Black gooseneck tap on the deck at (x, y, z), spout towards +-Y."""
    b = cm("black")
    arc = [(x, y + toward * reach * (1 - math.cos(a)), z + h + reach * math.sin(a))
           for a in (math.pi * k / 16 for k in range(17))]
    end = arc[-1]
    parts = [g.tube("t", [(x, y, z), (x, y, z + h * .5), (x, y, z + h * .95)] + arc
                    + [(end[0], end[1], end[2] - .03)], r, coll, b, seg=16),
             g.cyl("t", (x, y, z), (x, y, z + .007), .024, coll, b, r2=.022),
             g.cyl("t", (x, y, z + .007), (x, y, z + .05), .014, coll, b),
             g.cyl("t", (end[0], end[1], end[2] - .025), (end[0], end[1], end[2] - .042), r + .002, coll, b, seg=20),
             g.tube("t", [(x + .012, y, z + .035), (x + .035, y, z + .038), (x + .075, y, z + .052)],
                    [.007, .0055, .0045], coll, b)]
    return g.join(name, parts)


def basin(coll, name, cx, cy, w, h, n, ztop, depth, mat):
    """Undermounted bowl below an opening w x h."""
    rings = []
    for k in range(13):
        q = k / 12
        s = 1.02 - 0.12 * q ** 3 if q < 0.6 else 0.994 * math.cos((q - 0.6) / 0.4 * math.pi / 2 * 0.93) ** 0.5
        d = depth * (1 - (1 - q) ** 1.6)
        rings.append([(p[0], p[1], ztop - d) for p in g.superellipse(cx, cy, w * s, h * s, n, 56)])
    bowl = g.loft("t", rings, coll, mat, cap=(False, True), angle=60)
    d = ztop - depth
    drain = g.revolve("t", [(.0005, .026), (.003, .024), (.002, .017), (-.004, .015), (-.004, 0)], coll,
                      M.mat("nickel"), "Z", (cx, cy, d), seg=32)
    return g.join(name, [bowl, drain])


# ---------------------------------------------------------------- closets
def closet(coll, name, x0, x1, side, yin=0.335, handle=1):
    """Full-height closet with one oak door on the aisle side."""
    oz, s = oak("Z"), side
    side_block(f"{name}_body", x0, x1, yin, s, coll, oz)
    top = min(zl(x0, yin), zl(x1, yin)) - 0.035
    fr = frame(((x0 + x1) / 2, s * (yin - 0.020), 0), (0, -s, 0))
    w = (x1 - x0) / 2
    plate(f"{name}_door", rect(-w + .010, w - .010, FZ + .085, top), [], fr, 0.018, coll, oz, 0.002)
    box(f"{name}_kick", (x0 + .004, x1 - .004), (s * (yin - .004), s * (yin + .02)), (FZ + .002, FZ + .078), coll,
        cm("black"), 0.001)
    hx = x1 - .012 if handle > 0 else x0 + .012
    put_pull(coll, f"{name}_pull", (hx, s * (yin - .020), 0.30), (0, -s, 0), 0.16, -s * handle)


def closets_fwd(coll):
    x0, x1 = P.cx(P.CLOSET_FWD[0]) + 0.052, P.cx(P.CLOSET_FWD[1])
    for s, t in ((-1, "L"), (1, "R")):
        closet(coll, f"cabin_closet_fwd_{t}", x0, x1, s)


def entry(coll):
    """Closet aft of the airstair, handrails, door controls and lamps."""
    x0, x1 = P.cx(P.CLOSET_ENTRY[0]), P.cx(P.CLOSET_ENTRY[1]) - 0.001
    closet(coll, "cabin_closet_entry_L", x0, x1, -1)
    ni, bk = M.mat("nickel"), cm("black")
    for nm, xf, n in (("a", P.cx(P.CLOSET_FWD[1]), 1), ("b", x0, -1)):
        y = -0.46
        bend = [(xf + n * (.020 + .032 * math.sin(q)), .032 * (1 - math.cos(q))) for q in np.linspace(0, math.pi / 2, 10)]
        pts = [(xf, y, -.12)] + [(x, y, -.12 + d) for x, d in bend] + [(x, y, .48 - d) for x, d in bend[::-1]] + [(xf, y, .48)]
        rail = g.tube("t", pts, 0.011, coll, ni, seg=16)
        fl = [g.cyl("t", (xf - n * .002, y, z), (xf + n * .005, y, z), 0.022, coll, ni) for z in (-0.12, 0.48)]
        g.join(f"cabin_entry_rail_{nm}", [rail] + fl)
        fr = frame((xf, -0.62, FZ + 0.16), (n, 0, 0))
        plate(f"cabin_entry_steplight_{nm}", rect(-.05, .05, -.014, .014, .006), [], fr @ Matrix.Translation((0, 0, .003)),
              .004, coll, ni, .001)
        plate(f"cabin_entry_steplens_{nm}", rect(-.044, .044, -.008, .008, .004), [],
              fr @ Matrix.Translation((0, 0, .0042)), .003, coll, cm("led"), .0005)
    touch_panel(coll, "cabin_entry_controls", frame((P.cx(P.CLOSET_FWD[1]), -0.62, 0.40), (1, 0, 0)), text="21.5")
    fr = frame((x0, -0.62, 0.34), (-1, 0, 0))
    parts = [plate("t", rect(-.075, .075, -.055, .055, .008), [], fr @ Matrix.Translation((0, 0, .004)), .005, coll,
                   M.mat("plastic_light"), .001),
             label("t", "DOOR", .022, fr, (0, .022, .0046), coll, bk),
             box("t", (x0 - .022, x0 - .004), (-.665, -.575), (.312, .336), coll, bk, .004)]
    g.join("cabin_entry_door_control", parts)
    for i, (x, y) in enumerate(SPOTS_FWD):
        downlight(coll, f"cabin_downlight_fwd_{i}", x, y)
    area("cabin_lt_aisle_fwd", (X_GAL - 1.46, 0.0, 1.125), (0, 0, -1), 0.9, 0.12, 15)
    area("cabin_lt_aisle_mid", (X_GAL - 0.51, 0.02, 1.15), (0, 0, -1), 0.8, 0.12, 13)
    area("cabin_lt_entry", (P.DOOR_X, -0.50, 1.045), (0, -.15, -1), 0.30, 0.12, 10)


# ---------------------------------------------------------------- galley
def _bottle(coll, name, x, y, z):
    return at(g.revolve(name, [(0, 0), (0, .036), (.004, .0375), (.18, .0375), (.215, .026), (.235, .0145), (.29, .0135),
                               (.292, .0155), (.302, .0155), (.303, 0)], coll, M.mat("glass_cockpit"), "Z", seg=28), x, y, z)


def galley(coll):
    x0, x1 = P.cx(P.GALLEY[0]), P.cx(P.GALLEY[1]) - 0.002
    xt0, xt1 = P.cx(0.61), P.cx(1.00)
    oz, ox, mb, bk = oak("Z"), oak("X"), marble(), cm("black")
    ni, gl = M.mat("nickel"), M.mat("screen_off")
    yf, top = 0.400, FZ + 0.92                 # front plane of the doors, counter height

    # narrow pull-out unit next to the closet
    side_block("cabin_galley_slim", x0 + .001, xt0 - .001, yf + .02, 1, coll, oz, FZ + .08)
    zt = zl(x0, yf) - .035
    zs = (FZ + .085, 0.215, zt)
    for i in range(2):
        box(f"cabin_galley_slim_front_{i}", (x0 + .005, xt0 - .004), (yf, yf + .018), (zs[i], zs[i + 1] - .004), coll, oz)
        put_pull(coll, f"cabin_galley_slim_pull_{i}", (xt0 - .006, yf, (0.10, 0.36)[i]), (0, -1, 0), .12, -1)
    box("cabin_galley_kick_a", (x0 + .002, x1), (yf + .055, yf + .07), (FZ + .001, FZ + .085), coll, bk, .001)

    # tall appliance unit: chiller, bin drawer, coffee machine niche, oven, cupboard
    a0, a1 = xt0 + .002, xt1 - .002
    nz0, nz1 = 0.045, 0.445
    side_block("cabin_galley_tall_low", a0 + .005, a1 - .005, yf + .02, 1, coll, oz, FZ + .08, nz0)
    side_block("cabin_galley_tall_back", a0 + .005, a1 - .005, 0.80, 1, coll, cm("door_dark"), nz0, nz1)
    side_block("cabin_galley_tall_top", a0 + .005, a1 - .005, yf + .02, 1, coll, oz, nz1)
    for i, (p, q) in enumerate(((a0, a0 + .018), (a1 - .018, a1))):
        side_block(f"cabin_galley_tall_cheek_{i}", p, q, yf + .001, 1, coll, oz, FZ + .08, b=.0015)
    f0, f1 = a0 + .021, a1 - .021
    fm, fw = (f0 + f1) / 2, (f1 - f0) / 2

    def appliance(nm, z0, z1, border, handle_z):
        fr = frame((fm, yf - .002, (z0 + z1) / 2), (0, -1, 0))
        h = (z1 - z0) / 2
        ps = [plate("t", rect(-fw, fw, -h, h, .006), [rect(-fw + border, fw - border, -h + border, h - border, .005)],
                    fr, .02, coll, M.mat("aluminium"), .0015),
              plate("t", rect(-fw + border - .002, fw - border + .002, -h + border - .002, h - border + .002), [],
                    fr @ Matrix.Translation((0, 0, -.003)), .01, coll, gl, 0)]
        for sx in (-1, 1):
            ps.append(box("t", (fm + sx * (fw - .05) - .005, fm + sx * (fw - .05) + .005), (yf - .035, yf),
                          (handle_z - .005, handle_z + .005), coll, ni, .002))
        ps.append(g.cyl("t", (fm - fw + .025, yf - .036, handle_z), (fm + fw - .025, yf - .036, handle_z), .007, coll, ni))
        return g.join(nm, ps), fr, h

    _, fr, h = appliance("cabin_galley_chiller", FZ + .092, -.115, .022, -.150)
    label("cabin_galley_chiller_temp", "4\u00b0C", .020, fr, (0, h - .062, -.0024), coll, cm("icon"))
    for i in range(3):
        g.cyl(f"cabin_galley_chiller_rack_{i}", (f0 + .03, yf + .0006, -.50 + .11 * i), (f1 - .03, yf + .0006, -.50 + .11 * i),
              .0012, coll, ni, seg=8)
    box("cabin_galley_bin", (f0, f1), (yf, yf + .018), (-.110, nz0 - .004), coll, ox)
    put_pull(coll, "cabin_galley_bin_pull", (fm, yf, nz0 - .004), (0, -1, 0), .16)
    _, fr, h = appliance("cabin_galley_oven", nz1 + .004, .735, .026, .682)
    ps = [label("t", "180\u00b0", .017, fr, (-.075, h - .0135, .0006), coll, bk)]
    for i in range(4):
        ps.append(g.cyl("t", (fm + .02 + .03 * i, yf - .002, .722), (fm + .02 + .03 * i, yf - .007, .722), .0065, coll, bk, seg=20))
    g.join("cabin_galley_oven_controls", ps)
    ztop = zl(xt0, yf) - .035
    box("cabin_galley_cupboard", (f0, f1), (yf, yf + .018), (.740, ztop), coll, oz)
    put_pull(coll, "cabin_galley_cupboard_pull", (fm, yf, .742), (0, -1, 0), .16).matrix_basis @= Matrix.Rotation(math.pi, 4, "Z")

    # niche floor and coffee machine
    box("cabin_galley_niche_floor", (f0 - .002, f1 + .002), (yf + .004, .80), (nz0 + .0005, nz0 + .012), coll, mb, .002)
    n0 = nz0 + .012
    cmx = [box("t", (fm - .125, fm + .125), (.56, .78), (n0, n0 + .35), coll, bk, .010, 3),
           box("t", (fm - .125, fm + .125), (.445, .60), (n0 + .245, n0 + .35), coll, bk, .010, 3),
           box("t", (fm - .125, fm + .125), (.445, .60), (n0, n0 + .030), coll, bk, .006, 3),
           box("t", (fm - .108, fm + .108), (.455, .555), (n0 + .028, n0 + .034), coll, M.mat("aluminium"), .002),
           box("t", (fm - .040, fm + .040), (.468, .53), (n0 + .195, n0 + .25), coll, ni, .006, 3)]
    for i in range(9):
        cmx.append(box("t", (fm - .10 + .025 * i - .004, fm - .10 + .025 * i + .004), (.46, .55), (n0 + .0335, n0 + .0345),
                       coll, bk, 0))
    for sx in (-1, 1):
        cmx.append(g.cyl("t", (fm + sx * .014, .498, n0 + .197), (fm + sx * .014, .498, n0 + .172), .006, coll, ni, seg=16))
        cmx.append(g.cyl("t", (fm + sx * .088, .445, n0 + .297), (fm + sx * .088, .436, n0 + .297), .017, coll, ni, seg=28))
    fr = frame((fm, .4445, n0 + .30), (0, -1, 0))
    cmx.append(plate("t", rect(-.05, .05, -.026, .026, .004), [], fr, .003, coll, gl, .0005))
    for i in range(3):
        cmx.append(plate("t", circle(-.028 + .028 * i, 0, .0065, 18), [circle(-.028 + .028 * i, 0, .0048, 18)],
                         fr @ Matrix.Translation((0, 0, .0006)), .0005, coll, cm("icon"), 0))
    g.join("cabin_galley_coffee", cmx)
    box("cabin_galley_niche_led", (f0 + .01, f1 - .01), (yf + .035, yf + .045), (nz1 - .006, nz1 + .001), coll, cm("led_soft"), .001)

    # base cabinets below the counter
    b0, b1 = xt1 + .002, x1 - .038
    s0, s1 = X_GAL - .57, X_GAL - .14          # lower body under the sink
    for i, (p, q, zt) in enumerate(((b0, s0, top - .060), (s0, s1, top - .235), (s1, b1, top - .060))):
        side_block(f"cabin_galley_base_{i}", p, q, yf + .02, 1, coll, oz, FZ + .08, zt)
    cols = [b0 + .002, b0 + .336, b0 + .670, b1 - .001]
    rows = ([.0, .16, .32, .53, 1], [.0, .16, .32, .53, 1], [.0, .16, 1])
    zlo, zhi = FZ + .088, top - .062
    for c in range(3):
        for r in range(len(rows[c]) - 1):
            hi, lo = zhi - rows[c][r] * (zhi - zlo), zhi - rows[c][r + 1] * (zhi - zlo)
            box(f"cabin_galley_front_{c}{r}", (cols[c], cols[c + 1] - .003), (yf, yf + .018), (lo + .004, hi), coll, ox)
            put_pull(coll, f"cabin_galley_pull_{c}{r}", ((cols[c] + cols[c + 1]) / 2, yf, hi), (0, -1, 0), .14)

    # marble: counter with sink opening, front apron, aft waterfall panel, backsplash
    ye = yf - .012
    yb = yl(X_GAL, .575) - .012
    sx, sy, sw, sh = X_GAL - .355, .685, .40, .32
    flat = frame((0, 0, top), (0, 0, 1), up=(0, 1, 0))
    plate("cabin_galley_counter", rect(xt1 + .002, x1, ye, yb + .012), [g.rounded_rect(sx, sy, sw, sh, .05, 8)], flat, .058,
          coll, mb, .004, 3)
    box("cabin_galley_waterfall", (b1 + .002, x1), (ye + .0005, .60), (FZ + .001, top - .0575), coll, mb, .003)
    plate("cabin_galley_backsplash", rect(xt1 - .001, x1, top + .0005, .592), [], frame((0, yb, 0), (0, -1, 0)), .012, coll,
          mb, .001)
    basin(coll, "cabin_galley_sink", sx, sy, sw, sh, 5, top - .054, .155, M.mat("aluminium"))
    tap(coll, "cabin_galley_tap", sx, .905, top, -1, .215, .085)

    # upper unit: reeded glass doors forward, lit open shelf aft
    yu, zu, xm = .705, .585, X_GAL - .532
    zut = zl(xt1, yu) - .020
    ztc = zl(X_GAL, yu)
    dw = (xm - xt1 - .008) / 2
    for i in range(2):
        d0 = xt1 + .004 + i * (dw + .002)
        fr = frame((d0, yu, 0), (0, -1, 0))
        plate(f"cabin_galley_glass_frame_{i}", rect(0, dw, zu, zut), [rect(.014, dw - .014, zu + .014, zut - .014)], fr,
              .018, coll, bk, .001)
        n, w = 30, dw - .025                      # half-round reeds, about 7 mm wide
        front = [(d0 + .0125 + w * (j + k / 5) / n, yu + .0062 - .0016 * math.sin(math.pi * k / 5)) for j in range(n) for k in range(5)]
        front.append((d0 + .0125 + w, yu + .0062))
        prism(f"cabin_galley_glass_{i}", front + [(front[-1][0], yu + .0105), (front[0][0], yu + .0105)], "XY", zu + .0125,
              zut - .0125, coll, reeded_glass())
    box("cabin_galley_upper_bottom", (xt1 + .002, x1), (yu + .019, yl(X_GAL, zu + .02) - .003), (zu, zu + .02), coll, ox)
    box("cabin_galley_shelf_nose", (xm + .001, x1), (yu, yu + .0185), (zu, zu + .02), coll, ox)
    for nm, p, q, y in (("a", xt1 + .002, xt1 + .020, yu + .019), ("b", xm - .009, xm + .009, yu + .019), ("c", x1 - .018, x1, yu + .001)):
        side_block(f"cabin_galley_shelf_cheek_{nm}", p, q, y, 1, coll, oz, zu + .0205, b=.0015)
    box("cabin_galley_shelf_stile", (xm + .001, xm + .009), (yu, yu + .0185), (zu + .0205, zl(xm, yu) - .004), coll, oz, .001)
    ymid = yl(X_GAL, .762) - .010
    box("cabin_galley_shelf_mid", (xm + .010, x1 - .0185), (yu + .03, ymid), (.752, .760), coll, cm("glass"), .001)
    box("cabin_galley_shelf_inner", (xt1 + .0205, xm - .0095), (yu + .03, ymid), (.748, .762), coll, ox, .001)
    prism("cabin_galley_shelf_fascia", [(yu, ztc - .036), (yu + .018, ztc - .036), (yu + .018, zl(X_GAL, yu + .018) - .004),
                                        (yu, ztc - .004)], "YZ", xm + .0095, x1 - .0185, coll, ox, .001)
    zf = zl(xt1, yu + .037)
    prism("cabin_galley_upper_filler", [(yu + .019, zut - .03), (yu + .037, zut - .03), (yu + .037, zf - .003),
                                        (yu + .019, zl(xt1, yu + .019) - .003)], "YZ", xt1 + .0205, xm - .0095, coll, ox, .001)
    us = np.linspace(xt1 + .003, x1 - .0185, 9)
    g.patch("cabin_galley_shelf_back", L, us, np.linspace(vy(X_GAL, yu), vz(X_GAL, zu), 9), coll, ox, off=-.006, flip=True)
    plate0 = g.revolve("cabin_plate_0", [(0, 0), (0, .050), (.010, .092), (.012, .092), (.004, .050), (.003, 0)], coll,
                       M.mat("ceramic"), "Z", seg=40)
    at(plate0, xt1 + .13, .835, zu + .0205)
    for i in range(1, 7):
        g.instance(plate0, f"cabin_plate_{i}", coll, (xt1 + .13, .835, zu + .0205 + .0045 * i))
    box("cabin_galley_shelf_led", (xm + .02, x1 - .03), (yu + .022, yu + .030), (ztc - .048, ztc - .040), coll,
        cm("led_soft"), .001)
    box("cabin_galley_strip", (xt1 + .03, x1 - .03), (yu + .06, yu + .078), (zu - .007, zu + .001), coll, M.mat("aluminium"), .001)
    box("cabin_galley_strip_lens", (xt1 + .035, x1 - .035), (yu + .063, yu + .075), (zu - .0085, zu - .006), coll,
        cm("led_soft"), .0005)

    # props
    g0, w0 = tumbler(coll, "cabin_tumbler_0"), wine_glass(coll, "cabin_wineglass_0")
    at(g0, xm + .08, .80, zu + .0205)
    for i, (dx, y) in enumerate(((.17, .80), (.26, .81), (.35, .80), (.12, .885), (.22, .885), (.31, .885)), 1):
        g.instance(g0, f"cabin_tumbler_{i}", coll, (xm + dx, y, zu + .0205))
    at(w0, xt1 + .075, .93, top + .0005)
    for i, (x, y) in enumerate(((xt1 + .155, .95), (xt1 + .115, .86)), 1):
        g.instance(w0, f"cabin_wineglass_{i}", coll, (x, y, top + .0005))
    c0 = at(cup(coll, "cabin_cup_0"), fm, .50, n0 + .0350, 35)
    for i, dx in enumerate((.299, .437), 3):
        g.instance(c0, f"cabin_cup_{i}", coll, (xt1 + dx, .82, zu + .0205), 60 * i)
    b = at(g.revolve("cabin_bowl_0", [(0, 0), (0, .025), (.012, .045), (.034, .060), (.036, .060), (.014, .043), (.004, 0)], coll,
                     M.mat("ceramic"), "Z", seg=36), xm + .10, .785, .7605)
    b.scale = (.85,) * 3
    for i, (dx, dz) in enumerate(((.10, .0085), (.25, 0), (.25, .0085)), 1):
        g.instance(b, f"cabin_bowl_{i}", coll, (xm + dx, .785, .7605 + dz), scale=(.85,) * 3)
    tx, ty = X_GAL - .81, .60
    tr = g.rounded_rect(0, 0, .36, .24, .03, 6)
    fr = frame((tx, ty, top + .012), (0, 0, 1), up=(0, 1, 0))
    tray = [plate("t", g.offset_loop(tr, -.004), [], fr @ Matrix.Translation((0, 0, -.005)), .0065, coll, ox, .001),
            plate("t", tr, [g.offset_loop(tr, -.008)], fr @ Matrix.Translation((0, 0, .010)), .0215, coll, bk, .0015)]
    g.join("cabin_galley_tray", tray)
    for i, (dx, dy, a) in enumerate(((-.085, -.02, 20), (.06, .035, -40)), 1):
        g.instance(c0, f"cabin_cup_{i}", coll, (tx + dx, ty + dy, top + .0075), a)
    flowers(coll, xt1 + .29, .885, top + .0005)
    _bottle(coll, "cabin_galley_bottle_0", X_GAL - .08, .93, top + .0005)

    area("cabin_lt_galley_counter", (X_GAL - .53, yu + .069, zu - .012), (0, -.12, -1), .95, .015, 5.5)
    area("cabin_lt_galley_shelf", (X_GAL - .28, yu + .026, ztc - .052), (0, .35, -1), .46, .012, 1.6)
    area("cabin_lt_galley_upper", ((xt1 + xm) / 2, yu + .05, zut - .035), (0, .45, -1), .42, .012, 0.5)
    area("cabin_lt_galley_niche", (fm, yf + .06, nz1 - .010), (0, .35, -1), .28, .015, 0.9)


def flowers(coll, x, y, z):
    """Low ceramic vase with white blossoms."""
    rng = np.random.default_rng(4)
    at(g.revolve("cabin_vase", [(0, 0), (0, .028), (.01, .038), (.05, .046), (.09, .036), (.12, .022), (.132, .025),
                                (.132, .0225), (.118, .019), (.09, .032), (.02, .03), (.012, 0)], coll, M.mat("ceramic"), "Z",
                 seg=48), x, y, z)
    st, lf = [], []
    petal = [ball("t", (0, 0.017, .004), (.0125, .019, .0032), coll, cm("petal"), (24, 0, 0), 10)]
    for k in range(1, 6):
        q = petal[0].copy()
        q.data = petal[0].data.copy()
        coll.objects.link(q)
        q.data.transform(Matrix.Rotation(math.radians(60 * k), 4, "Z"))
        petal.append(q)
    petal.append(ball("t", (0, 0, .004), (.0055, .0055, .004), coll, M.mat("gold_trim"), None, 10))
    bl = g.join("cabin_blossom_0", petal)
    for i in range(11):
        a, r = 2.4 * i + rng.uniform(-.3, .3), .018 + .052 * math.sqrt((i + .5) / 11)
        top = Vector((r * math.cos(a), r * math.sin(a) * .85, .235 - r * .9 + rng.uniform(-.012, .012)))
        base = Vector((.008 * math.cos(a), .008 * math.sin(a), .10))
        mid = base.lerp(top, .55) - Vector((top.x, top.y, 0)) * .18
        st.append(g.tube("t", [base, mid, top], .0013, coll, cm("leaf"), seg=6))
        up = (Vector((top.x, top.y, .055))).normalized()
        m = Matrix.Translation(Vector((x, y, z)) + top) @ up.to_track_quat("Z", "Y").to_matrix().to_4x4()
        m = m @ Matrix.Rotation(i * .7, 4, "Z") @ Matrix.Scale(rng.uniform(.85, 1.12), 4)
        if i:
            place(bl, f"cabin_blossom_{i}", coll, m)
        else:
            bl.matrix_basis = m
        if i % 2:
            c = base.lerp(top, .62)
            q = (Vector((top.x, top.y, .03)).normalized()).to_track_quat("Y", "Z").to_matrix()
            lf.append(ball("t", c, (.008, .030, .0012), coll, cm("leaf"), q, 10))
    at(g.join("cabin_vase_stems", st + lf), x, y, z)


# ---------------------------------------------------------------- lavatory
def lavatory(coll):
    oz, ox, mb, bk = oak("Z"), oak("X"), marble(), cm("black")
    ni = M.mat("nickel")
    c0, c1 = P.cx(P.LAV_CLOSET[0]) + .001, P.cx(P.LAV_CLOSET[1])
    x0, x1 = P.cx(P.LAV[0]) + .003, P.cx(P.LAV[1]) - .002

    # angled closets
    ya, yb = .335, .53
    for s, t in ((-1, "L"), (1, "R")):
        nm = f"cabin_lav_closet_{t}"
        side_block(nm + "_body", c0, c1, ya, s, coll, oz, yin1=yb)
        f = Vector((c1 - c0, s * (yb - ya), 0))
        ln, u = f.length, f.normalized() * s
        n = u.cross(UP)
        o = Vector((c0, s * ya, 0)) if s > 0 else Vector((c1, s * yb, 0))
        fr = frame(o + n * .020, n)
        us = np.linspace(.010, ln - .010, 9)
        tops = [(float(q), zl(c0, g.lerp(ya, yb, q / ln if s > 0 else 1 - q / ln)) - .035) for q in us]
        plate(nm + "_door", [(us[0], FZ + .085), (us[-1], FZ + .085)] + tops[::-1], [], fr, .018, coll, oz, .002)
        put_pull(coll, nm + "_pull", fr @ Vector((us[-1] - .002 if s > 0 else us[0] + .002, .28, 0)), n, .16, -s)
        plate(nm + "_kick", rect(.006, ln - .006, FZ + .002, FZ + .078), [], frame(o + n * .004, n), .01, coll, bk, .001)

    # vanity, starboard
    top, yf = FZ + .845, .475
    s0, s1 = X_LAV + .295, X_LAV + .745
    for i, (p, q, zt) in enumerate(((x0, s0, top - .042), (s0, s1, top - .19), (s1, x1, top - .042))):
        side_block(f"cabin_lav_vanity_body_{i}", p, q, yf + .02, 1, coll, oz, FZ + .08, zt)
    box("cabin_lav_vanity_kick", (x0, x1), (yf + .055, yf + .07), (FZ + .001, FZ + .085), coll, bk, .001)
    xm = (x0 + x1) / 2
    for i, (p, q) in enumerate(((x0 + .002, xm - .0015), (xm + .0015, x1 - .002))):
        for j, (z0, z1) in enumerate(((FZ + .088, -.125), (-.121, top - .046))):
            box(f"cabin_lav_vanity_front_{i}{j}", (p, q), (yf, yf + .018), (z0, z1), coll, ox)
            put_pull(coll, f"cabin_lav_vanity_pull_{i}{j}", ((p + q) / 2, yf, z1), (0, -1, 0), .14)
    ym = .905
    bx, by, bw, bh = X_LAV + .52, .675, .42, .29
    flat = frame((0, 0, top), (0, 0, 1), up=(0, 1, 0))
    plate("cabin_lav_counter", rect(x0, x1, yf - .012, ym + .012), [g.superellipse(bx, by, bw, bh, 2.4, 56)], flat, .04, coll,
          mb, .004, 3)
    basin(coll, "cabin_lav_basin", bx, by, bw, bh, 2.4, top - .036, .13, M.mat("ceramic"))
    tap(coll, "cabin_lav_tap", bx, .855, top, -1, .12, .062, .0095)
    wall = frame((0, ym, 0), (0, -1, 0))
    zt = zl(xm, ym + .012) - .002
    plate("cabin_lav_mirror_wall", rect(x0, x1, top + .0005, zt), [], wall, .012, coll, mb, 0)
    m0, m1, mz0, mz1 = x0 + .197, x1, .360, .900
    yc = .745                                       # face of the mirror cabinet above the tap
    side_block("cabin_lav_mirror_cabinet", m0, m1, yc + .012, 1, coll, oz, mz0)
    face = frame((0, yc, 0), (0, -1, 0))
    lp = rect(m0 + .012, m1 - .012, mz0 + .010, mz1 - .010, .025, 8)
    plate("cabin_lav_mirror_led", g.offset_loop(lp, .007), [], face @ Matrix.Translation((0, 0, -.0065)), .0055, coll,
          cm("led_soft"), .001)
    plate("cabin_lav_mirror", lp, [], face, .0065, coll, M.mat("mirror"), .0015)
    box("cabin_lav_mirror_strip", (m0 + .05, m1 - .05), (.800, .812), (mz0 - .005, mz0 + .001), coll, cm("led_soft"), .001)
    side_block("cabin_lav_storage", x0, x0 + .195, .72, 1, coll, oz, top + .001)
    zs = zl(x0, .70) - .030
    box("cabin_lav_storage_door", (x0 + .002, x0 + .193), (.70, .718), (top + .004, zs), coll, oz)
    put_pull(coll, "cabin_lav_storage_pull", (x0 + .191, .70, .36), (0, -1, 0), .12, -1)

    # towels, soap
    ln_ = M.mat("linen")
    for i in range(3):
        box(f"cabin_lav_towel_{i}", (X_LAV + .725 - .004 * i, X_LAV + .840), (.70 + .003 * i, .87), (top + .001 + .021 * i, top + .021 + .021 * i),
            coll, ln_, .009, 4)
    at(g.revolve("cabin_lav_soap", [(0, 0), (0, .026), (.003, .028), (.095, .028), (.102, .022), (.105, .010), (.125, .009),
                                    (.126, .005), (.14, .005), (.14, 0)], coll, bk, "Z", seg=32), X_LAV + .30, .82, top + .0005)
    box("cabin_lav_soap_spout", (X_LAV + .295, X_LAV + .305), (.782, .826), (top + .138, top + .146), coll, bk, .003)
    # hand towel on a bar at the rear wall
    xb, zb = x1 - .042, .52
    g.join("cabin_lav_towelbar", [g.cyl("t", (xb, .455, zb), (xb, .715, zb), .0055, coll, bk)]
           + [g.cyl("t", (xb, y, zb), (x1 + .001, y, zb), .005, coll, bk) for y in (.467, .703)])
    drape = [(xb - .0085, zb - .24)] + [(xb + .0085 * math.cos(q), zb + .0085 * math.sin(q))
                                        for q in (math.pi * (1 - k / 8) for k in range(9))] + [(xb + .0085, zb - .19)]
    outer = [(xb - .0125, zb - .24)] + [(xb + .0125 * math.cos(q), zb + .0125 * math.sin(q))
                                        for q in (math.pi * (1 - k / 8) for k in range(9))] + [(xb + .0125, zb - .19)]
    prism("cabin_lav_handtowel", outer + drape[::-1], "XZ", .495, .675, coll, ln_, .0015)

    # toilet, port
    tx, zb = X_LAV + .44, -.30
    side_block("cabin_lav_bench", x0, x1, .545, -1, coll, oz, FZ, zb)
    plate("cabin_lav_bench_top", rect(x0, x1, -yl(tx, zb) + .006, -.535), [], frame((0, 0, zb + .022), (0, 0, 1), up=(0, 1, 0)),
          .0215, coll, mb, .003)
    iv = M.mat("lacquer_ivory")
    rings = []
    for z, k in ((FZ + .001, .84), (FZ + .05, .85), (-.52, .90), (-.40, .97), (-.32, 1.0), (-.288, 1.0), (-.280, .985)):
        rings.append([(tx + (p[0]) * k, -.59 + p[1] * k, z) for p in g.superellipse(0, 0, .43, .46, 2.7, 56)])
    g.loft("cabin_lav_shroud", rings, coll, iv, angle=45)
    plate("cabin_lav_seat", g.superellipse(tx, -.590, .425, .440, 3.2, 64), [], frame((0, 0, -.262), UP, up=(0, 1, 0)), .0175,
          coll, iv, .006, 3)
    g.cushion("cabin_lav_lid", (tx, -.590, -.236), (.435, .450, .056), coll, M.mat("leather_cream"), .30, 3.4)
    g.join("cabin_lav_hinge", [g.cyl("t", (tx + q, -.822, -.255), (tx + q + .06, -.822, -.255), .010, coll, ni)
                               for q in (-.16, .10)])
    side_block("cabin_lav_ledge", x0, x1, .87, -1, coll, oz, zb + .0225, .035)
    plate("cabin_lav_ledge_top", rect(x0, x1, -yl(tx, .05) + .006, -.862), [], frame((0, 0, .055), (0, 0, 1), up=(0, 1, 0)),
          .0195, coll, mb, .003)
    g.cushion("cabin_lav_backpad", (tx, -.846, -.115), (.43, .05, .235), coll, M.mat("leather_cream"), .25, 3.6)
    fr = frame((X_LAV + .76, -.87, -.10), (0, 1, 0))
    g.join("cabin_lav_flush", [plate("t", rect(-.035, .035, -.05, .05, .008), [], fr @ Matrix.Translation((0, 0, .004)), .005,
                                     coll, bk, .001),
                               plate("t", circle(0, .016, .014, 28), [], fr @ Matrix.Translation((0, 0, .007)), .004, coll, ni,
                                     .001),
                               plate("t", circle(0, -.022, .009, 24), [], fr @ Matrix.Translation((0, 0, .007)), .004, coll, ni,
                                     .001)])
    # paper holder on the aft face of the port closet
    py, pz = -.735, .205
    g.join("cabin_lav_paper", [
        plate("t", rect(-.078, .078, -.075, .075, .010), [], frame((c1 + .0065, py, pz), (1, 0, 0)), .006, coll, bk, .0015),
        g.revolve("t", [(-.052, .020), (-.052, .050), (.052, .050), (.052, .020)], coll, ln_, "Y", (c1 + .062, py, pz), 40,
                  closed=True),
        g.cyl("t", (c1 + .062, py - .066, pz), (c1 + .062, py + .062, pz), .008, coll, ni, seg=20),
        g.tube("t", [(c1 + .004, py - .066, pz), (c1 + .056, py - .066, pz), (c1 + .062, py - .061, pz)], .006, coll, ni),
        box("t", (c1 + .1105, c1 + .1125), (py - .050, py + .050), (pz - .10, pz + .002), coll, ln_, .0005, 1)])

    for i, (x, y) in enumerate(SPOTS_LAV):
        downlight(coll, f"cabin_downlight_lav_{i}", x, y)
    area("cabin_lt_lav_ceiling", (X_LAV + .39, 0, 1.15), (0, 0, -1), .6, .20, 11)
    area("cabin_lt_lav_vestibule", (X_LAV - .26, 0, 1.15), (0, 0, -1), .3, .20, 4)
    area("cabin_lt_lav_mirror", ((m0 + m1) / 2, .806, mz0 - .007), (0, -.25, -1), .55, .015, 3)
    area("cabin_lt_lav_toilet", (tx, -.50, 1.04), (0, -.1, -1), .3, .12, 5)


# ---------------------------------------------------------------- baggage compartment
def _case(coll, name, w, d, h, mat, ribs=5):
    """Trolley suitcase standing on z = 0: w along x, d along y."""
    bk = cm("black")
    ps = [soft(g.rbox("t", (0, 0, .035 + h / 2), (w, d, h), coll, mat, .035, 5))]
    for i in range(ribs):
        x = (i - (ribs - 1) / 2) * w / (ribs + 1)
        ps.append(box("t", (x - .009, x + .009), (-d / 2 - .0035, d / 2 + .0035), (.10, h - .03), coll, mat, .006, 3))
    ps.append(plate("t", rect(-w / 2 - .0015, w / 2 + .0015, .0335, .0365 + h, .0365, 8), [], frame((0, -.006, 0), (0, -1, 0)), .012,
                    coll, bk, .001))
    for sx in (-1, 1):
        for sy in (-1, 1):
            ps.append(g.cyl("t", (sx * w * .38 - .011, sy * d * .33, .021), (sx * w * .38 + .011, sy * d * .33, .021), .021, coll,
                            M.mat("rubber"), seg=24))
            ps.append(box("t", (sx * w * .38 - .016, sx * w * .38 + .016), (sy * d * .33 - .014, sy * d * .33 + .014), (.030, .050),
                          coll, bk, .004))
        ps.append(g.cyl("t", (sx * .075, d * .28, h), (sx * .075, d * .28, h + .10), .006, coll, M.mat("aluminium"), seg=16))
    ps.append(box("t", (-.095, .095), (d * .28 - .013, d * .28 + .013), (h + .095, h + .121), coll, bk, .008, 3))
    ps.append(g.tube("t", [(-.07, -.02, h + .034), (-.06, -.02, h + .056), (.06, -.02, h + .056), (.07, -.02, h + .034)], .008, coll,
                     bk))
    return g.join(name, ps)


def bag_door_loop():
    """Inner outline of the baggage door on the liner."""
    u, v = L.uv_at_z(P.BAG_X, P.BAG_Z, -1)
    return g.resample(g.rounded_rect(u, v, P.BAG_W, P.BAG_H * g.R0 / 1.17, .09, 12), .03)


def baggage(coll):
    x0, x1 = P.CABIN_X1 + .042, P.BAGGAGE_X1
    gy, al, bk = cm("bag_lining"), M.mat("aluminium"), cm("black")
    # aft pressure wall panel with pressed beads
    xw = x1 - .025
    n = 40
    a = vz(xw, FZ - .01)
    ring = [(p.y, p.z) for p in (L.pt(xw, g.lerp(-a, a, k / n), .010) for k in range(n + 1))]
    prism("cabin_bag_aftwall", ring, "YZ", xw, x1, coll, gy, .002)
    fr = frame((xw, 0, 0), (-1, 0, 0))
    for i, z in enumerate((-.45, -.20, .05, .30, .55, .80)):
        w = yl(xw, z) - .16
        plate(f"cabin_bag_bead_{i}", rect(-w, w, z - .022, z + .022, .0215, 8), [], fr @ Matrix.Translation((0, 0, .006)),
              .0065, coll, gy, .004, 3)
    # inner side of the baggage door, port
    lu, lv = L.uv_at_z(P.BAG_X, P.BAG_Z, -1)
    k = g.R0 / 1.17
    door = bag_door_loop()
    g.loop_frame("cabin_bagdoor_frame", L, door, [(.052, .003), (.052, -.007), (.047, -.011), (.012, -.011), (.008, -.008),
                                                  (.008, .03)], coll, al, angle=40)
    # the seal wraps behind the door edge, so the joint is closed
    seal = [(.0095, .014), (.0095, -.002), (.006, -.007), (.002, -.007), (.0005, -.003), (.0005, .012), (-.014, .012)]
    g.loop_frame("cabin_bagdoor_seal", L, door, seal, coll, M.mat("rubber"))
    g.loop_frame("cabin_bagdoor_edge", L, door, [(-.0005, .009), (-.0005, -.006), (-.004, -.0095), (-.008, -.010)], coll, gy)
    g.loop_fill("cabin_bagdoor_skin", L, g.offset_loop(door, -.008), coll, gy, off=-.010, step=.08)
    for i, dv in enumerate((-.24, -.02, .20)):
        lp = g.resample(g.rounded_rect(lu, lv + dv * k, .50, .095 * k, .045, 6), .06)
        g.loop_frame(f"cabin_bagdoor_bead_{i}", L, lp, [(.007, -.0095), (.003, -.014), (-.003, -.014), (-.007, -.0095)], coll, gy)
    hu, hv = lu, lv + .085 * k
    o, nn = L.pt(hu, hv, -.0105), -L.nrm(hu, hv)
    fr = frame(o, nn)
    ps = [plate("t", circle(0, 0, .045, 36), [], fr @ Matrix.Translation((0, 0, .010)), .011, coll, al, .003),
          plate("t", rect(-.016, .15, -.015, .015, .0145, 6), [], fr @ Matrix.Translation((0, 0, .030)), .012, coll,
                cm("red"), .003),
          plate("t", circle(0, 0, .014, 24), [], fr @ Matrix.Translation((0, 0, .034)), .03, coll, al, .002)]
    g.join("cabin_bagdoor_handle", ps)
    label("cabin_bagdoor_text", "OPEN", .024, fr, (.06, .040, .0035), coll, cm("red"), bold=.0012)
    for i, du in enumerate((-.24, .24)):
        p, nn = L.pt(lu + du, lv + P.BAG_H * k / 2 + .010, -.012), -L.nrm(lu + du, lv + P.BAG_H * k / 2)
        fr = frame(p, nn)
        plate(f"cabin_bagdoor_hinge_{i}", rect(-.05, .05, -.035, .035, .008), [], fr @ Matrix.Translation((0, 0, .009)), .012,
              coll, al, .002)

    # floor rails with stud holes and rings
    xr0, xr1 = x0 + .03, xw - .03
    holes = [circle(u, 0, .0085, 10) for u in np.arange(xr0 + .03, xr1 - .02, .0508)]
    rail = plate("cabin_bag_rail_0", rect(xr0, xr1, -.021, .021), holes, frame((0, 0, .0035), (0, 0, 1), up=(0, 1, 0)), .003, coll,
                 al, 0)
    slot = box("cabin_bag_railslot_0", (xr0 + .001, xr1 - .001), (-.012, .012), (0.0003, .0011), coll, bk, 0)
    rail.location = slot.location = (0, -.62, FZ)
    for i, y in enumerate((-.24, .24, .62), 1):
        g.instance(rail, f"cabin_bag_rail_{i}", coll, (0, y, FZ))
        g.instance(slot, f"cabin_bag_railslot_{i}", coll, (0, y, FZ))
    ringm = g.join("cabin_bag_tiering_0", [
        g.cyl("t", (0, 0, 0), (0, 0, .012), .014, coll, al, seg=24),
        g.tube("t", [(.017 * math.cos(q), .004 * math.sin(q) + .012, .026 + .017 * math.sin(q)) for q in
                     (2 * math.pi * j / 20 for j in range(20))], .0026, coll, M.mat("steel_dark"), seg=8, cap=False, closed=True)])
    spots = [(X_BAG + d, y) for d, y in ((.39, -.24), (1.27, -.24), (.27, .24), (1.37, .24), (.57, -.62))]
    for i, (x, y) in enumerate(spots):
        if i:
            g.instance(ringm, f"cabin_bag_tiering_{i}", coll, (x, y, FZ + .0036))
        else:
            ringm.location = (x, y, FZ + .0036)

    # starboard shelf on brackets, net in front
    sz, sy = .16, .50
    xs = np.linspace(x0 + .012, xw - .010, 8)
    outl = [(float(xs[0]), sy), (float(xs[-1]), sy)] + [(float(x), yl(x, sz) - .012) for x in xs[::-1]]
    plate("cabin_bag_shelf", outl, [], frame((0, 0, sz), (0, 0, 1), up=(0, 1, 0)), .024, coll, gy, .003)
    box("cabin_bag_shelf_lip", (xs[0], xs[-1]), (sy - .006, sy + .002), (sz - .030, sz + .022), coll, al, .002)
    for i, x in enumerate((X_BAG + .32, X_BAG + .92, X_BAG + 1.52)):
        prism(f"cabin_bag_bracket_{i}", [(sy + .04, sz - .0245), (yl(x, sz - .03) - .004, sz - .0245), (yl(x, sz - .30) - .004, sz - .30)],
              "YZ", x - .006, x + .006, coll, al, .001)
    nx0, nx1, nz0, nz1 = xs[0] + .03, xs[-1] - .03, sz + .03, zl(X_BAG + 1.17, sy) - .06
    sag = lambda x, z: sy + .012 + .045 * (math.sin(math.pi * (x - nx0) / (nx1 - nx0))  # noqa: E731
                                           * math.sin(math.pi * (z - nz0) / (nz1 - nz0))) ** .7
    hgt = nz1 - nz0
    m = round((nx1 - nx0) / .105)
    dx = (nx1 - nx0) / m                              # diamonds of dx, slightly stretched to fit
    q = max(2, round(hgt / dx))
    pts = [[Vector((nx0 + i * dx, 0, nz0 + j * hgt / q)) for j in range(q + 1)] for i in range(m + 1)]
    for r in pts:
        for p in r:
            p.y = sag(min(max(p.x, nx0 + 1e-6), nx1 - 1e-6), min(max(p.z, nz0 + 1e-6), nz1 - 1e-6))
    cords = []
    for sgn in (1, -1):
        for i0 in range(-q, m + q + 1):
            ln = [pts[i0 + sgn * j][j] for j in range(q + 1) if 0 <= i0 + sgn * j <= m]
            if len(ln) > 1:
                cords.append(g.tube("t", ln, .0026, coll, bk, seg=6))
    web = [pts[i][0] for i in range(m + 1)] + [pts[m][j] for j in range(1, q + 1)] + \
        [pts[i][q] for i in range(m - 1, -1, -1)] + [pts[0][j] for j in range(q - 1, 0, -1)]
    cords.append(g.tube("t", web, .0070, coll, cm("web"), seg=10, cap=False, closed=True))
    knots = [ball("t", pts[i][j], (.0050, .0045, .0050), coll, bk, None, 6) for i in range(1, m) for j in range(1, q)]
    g.join("cabin_bag_net", cords + knots)
    clips = [g.tube("t", [(x, sy + .012, z), (x, sy + .012 + .5 * abs(e), z + e)], .0045, coll, al, seg=8)
             for x in np.linspace(nx0, nx1, 5) for z, e in ((nz0, -.026), (nz1, .035))]
    g.join("cabin_bag_net_clips", clips)

    # luggage
    at(_case(coll, "cabin_case_0", .46, .27, .64, cm("case_a")), X_BAG + .39, .57, FZ + .004, 2)
    at(_case(coll, "cabin_case_1", .40, .25, .54, cm("case_b"), 4), X_BAG + .90, .56, FZ + .004, -3)
    bag = [g.cushion("t", (0, 0, .145), (.52, .27, .28), coll, cm("case_c"), .35, 2.6),
           *[g.tube("t", [(-.12 * math.cos(q), e * (.10 - .03 * math.sin(q)), .225 + (.14 + .01 * e) * math.sin(q) ** .7)
                          for q in np.linspace(0.001, math.pi - .001, 25)], .008, coll, cm("case_c")) for e in (-1, 1)],
           g.tube("t", [(-.21, 0, .271), (-.1, 0, .283), (.1, 0, .283), (.21, 0, .271)], .004, coll, M.mat("nickel"))]
    at(g.join("cabin_case_2", bag), X_BAG + .49, .76, sz + .004, 4)
    at(_case(coll, "cabin_case_3", .36, .22, .44, cm("case_b"), 3), X_BAG + 1.37, .58, FZ + .004, 6)

    # lamps
    for i, x in enumerate((X_BAG + .52, X_BAG + 1.32)):
        z = zl(x, 0)
        box(f"cabin_bag_lamp_{i}", (x - .20, x + .20), (-.035, .035), (z - .022, z - .002), coll, M.mat("plastic_light"), .006, 3)
        box(f"cabin_bag_lens_{i}", (x - .185, x + .185), (-.024, .024), (z - .026, z - .020), coll, cm("led"), .002)
        area(f"cabin_lt_bag_{i}", (x, 0, z - .032), (0, 0, -1), .36, .05, 15, color=(1, .96, .90))
