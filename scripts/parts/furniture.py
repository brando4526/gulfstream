"""Main cabin furniture: executive seats, divan, tables, side ledges, credenzas and props.

Heights called h are measured from the cabin floor. Starboard units are modelled first; port units are
real mirrored copies.
"""
import math

import bpy
import numpy as np
from mathutils import Matrix, Vector
from mathutils.geometry import delaunay_2d_cdt

import g4lib as g
import materials as M
import params as P

F = P.FLOOR_Z
LEDGE_H, LEDGE_T = 0.62, 0.035
JOINT = 0.0007                          # half width of the joints between ledge modules
TABLE_H, TABLE_T = 0.70, 0.025
WALL_Y = P.LINER.halfwidth_at_z(P.cx(5.0), F + LEDGE_H)
NOSE_Y = WALL_Y - P.LEDGE_W + 0.003     # inboard edge of the side ledge
FASCIA_Y = NOSE_Y + 0.014               # vertical face below the ledge
BACK_Y = NOSE_Y + 0.003                 # joint between the end tables and the ledge behind them
HATCH_X = [P.WIN_X[i] + s * (P.EXIT_W / 2 + 0.04) for i in P.EXITS for s in (-1, 1)]  # ledge joints: hatches stay removable


# ---------------------------------------------------------------- materials
class Shader:
    """Small node-building helper around a material's Principled BSDF."""

    def __init__(self, m):
        nt = m.node_tree
        self.N, self.L, self.b = nt.nodes, nt.links, nt.nodes["Principled BSDF"]
        tc = self.N.new("ShaderNodeTexCoord")
        self.co, self.nrm = tc.outputs["Object"], tc.outputs["Normal"]

    def put(self, node, key, v):
        if isinstance(v, bpy.types.NodeSocket):
            self.L.new(v, node.inputs[key])
        else:
            node.inputs[key].default_value = v

    def math(self, op, *args, clamp=False):
        n = self.N.new("ShaderNodeMath")
        n.operation, n.use_clamp = op, clamp
        for i, a in enumerate(args):
            self.put(n, i, a)
        return n.outputs[0]

    def xyz(self, v):
        n = self.N.new("ShaderNodeSeparateXYZ")
        self.L.new(v, n.inputs[0])
        return n.outputs

    def noise(self, vec, scale, detail=2.0, distortion=0.0):
        """Noise with one scale per axis."""
        m, n = self.N.new("ShaderNodeMapping"), self.N.new("ShaderNodeTexNoise")
        self.put(m, "Vector", vec)
        self.put(m, "Scale", scale if isinstance(scale, tuple) else (scale,) * 3)
        self.L.new(m.outputs[0], n.inputs["Vector"])
        for k, v in (("Scale", 1.0), ("Detail", detail), ("Distortion", distortion)):
            self.put(n, k, v)
        return n.outputs[0]

    def color(self, fac, *stops):
        n = self.N.new("ShaderNodeValToRGB")
        e = n.color_ramp.elements
        while len(e) < len(stops):
            e.new(0.5)
        for q, (p, c) in zip(e, stops):
            q.position, q.color = p, (*c, 1)
        self.L.new(fac, n.inputs[0])
        self.L.new(n.outputs[0], self.b.inputs["Base Color"])

    def bump(self, h, strength, dist):
        n = self.N.new("ShaderNodeBump")
        self.put(n, "Strength", strength)
        self.put(n, "Distance", dist)
        self.L.new(h, n.inputs["Height"])
        self.L.new(n.outputs[0], self.b.inputs["Normal"])


def _define(name, color, rough, metal=0.0, **kw):
    """Shader helper for a new material; None when another module already made it."""
    if bpy.data.materials.get(name):
        return None
    return Shader(M.custom(name, color, rough, metal, **kw))


def _oak(name, tone=1.0, band=False):
    """Pale straight-grained satin oak. The grain runs fore and aft; end panels carry it athwart, edge bands along the edge."""
    q = _define(name, tuple(tone * c for c in (0.32, 0.257, 0.19)), 0.42, coat=0.12)
    if q is None:
        return
    q.put(q.b, "Coat Roughness", 0.28)
    p, n = q.xyz(q.co), q.xyz(q.nrm)
    turn = q.math("GREATER_THAN", q.math("ABSOLUTE", n[0]), 0.72)
    keep = q.math("SUBTRACT", 1.0, turn)
    c = q.N.new("ShaderNodeCombineXYZ")
    q.put(c, 0, q.math("ADD", q.math("MULTIPLY", p[0], keep), q.math("MULTIPLY", p[1], turn)))
    q.put(c, 1, q.math("ADD", q.math("MULTIPLY", p[1], keep), q.math("MULTIPLY", p[0], turn)))
    q.put(c, 2, p[2])
    if band:
        q.put(c, 0, q.math("ADD", p[0], p[1]))
        for link in list(c.inputs[1].links):
            q.L.remove(link)
    fine = q.noise(c.outputs[0], (2.0, 150, 150), 5, 0.3)
    broad = q.noise(c.outputs[0], (0.7, 17, 17), 3, 0.8)
    mix = q.math("MULTIPLY_ADD", fine, 0.55, q.math("MULTIPLY", broad, 0.45))
    q.color(mix, *((at, tuple(tone * v for v in rgb)) for at, rgb in (
        (0.33, (0.250, 0.198, 0.143)), (0.48, (0.322, 0.259, 0.192)), (0.66, (0.372, 0.303, 0.230)))))
    q.bump(fine, 0.12, 0.0006)


def _leather(name, color):
    q = _define(name, color, 0.47, sheen=0.12)
    if q is None:
        return
    v = q.N.new("ShaderNodeTexVoronoi")
    v.feature = "SMOOTH_F1"
    q.put(v, "Vector", q.co)
    q.put(v, "Scale", 620.0)
    q.put(v, "Smoothness", 0.6)
    grain = q.math("ADD", v.outputs["Distance"], q.math("MULTIPLY", q.noise(q.co, 180.0, 4), 0.9))
    q.bump(grain, 0.16, 0.0009)
    tone = q.noise(q.co, 9.0, 3)
    q.color(tone, (0.25, tuple(0.95 * c for c in color)), (0.75, tuple(1.03 * c for c in color)))


def _fabric(name, color, period, strength=0.6, spread=0.22):
    """Plain weave that keeps its scale on faces of any direction, with a slight melange."""
    q = _define(name, color, 0.92, sheen=0.35)
    if q is None:
        return
    total = 0.0
    for p, n in zip(q.xyz(q.co), q.xyz(q.nrm)):
        w = q.math("SINE", q.math("MULTIPLY", p, 2 * math.pi / period))
        total = q.math("MULTIPLY_ADD", w, q.math("SUBTRACT", 1.0, q.math("ABSOLUTE", n)), total)
    yarn = q.noise(q.co, 0.45 / period, 3)
    q.bump(q.math("MULTIPLY_ADD", yarn, 1.2, total), strength, period * 0.16)
    q.color(yarn, (0.3, tuple(c * (1 - spread) for c in color)), (0.7, tuple(c * (1 + spread) for c in color)))


def _marble(name):
    base, vein = (0.80, 0.79, 0.77), (0.42, 0.41, 0.41)
    q = _define(name, base, 0.14, coat=0.5)
    if q is None:
        return

    def veins(scale, width, dist):
        d = q.math("ABSOLUTE", q.math("SUBTRACT", q.noise(q.co, scale, 8, dist), 0.5))
        return q.math("SUBTRACT", 1.0, q.math("DIVIDE", d, width), clamp=True)

    big = q.math("MULTIPLY", veins(1.9, 0.022, 1.6), q.math("MULTIPLY", q.noise(q.co, 2.3, 4), 1.2))
    q.color(q.math("MULTIPLY_ADD", veins(5.5, 0.012, 1.0), 0.25, big), (0.0, base), (1.0, vein))


def _clear_glass(name):
    """Thin clear glass: fully transparent plus a Fresnel reflection, so it never darkens what is behind."""
    q = _define(name, (0.98, 0.99, 0.99), 0.0)
    if q is None:
        return
    clear, gloss, mix = (q.N.new("ShaderNode" + k) for k in ("BsdfTransparent", "BsdfGlossy", "MixShader"))
    fr = q.N.new("ShaderNodeFresnel")
    # the node inverts the index on back faces, which would give total reflection inside the glass
    back = q.N.new("ShaderNodeNewGeometry").outputs["Backfacing"]
    q.put(fr, "IOR", q.math("ADD", 1.45, q.math("MULTIPLY", back, 1 / 1.45 - 1.45)))
    q.put(clear, "Color", (0.985, 0.992, 0.99, 1))
    q.put(gloss, "Roughness", 0.0)
    q.L.new(fr.outputs[0], mix.inputs[0])
    q.L.new(clear.outputs[0], mix.inputs[1])
    q.L.new(gloss.outputs[0], mix.inputs[2])
    q.L.new(mix.outputs[0], next(n for n in q.N if n.type == "OUTPUT_MATERIAL").inputs["Surface"])


def _materials():
    _oak("oak_greige")
    _oak("oak_band", 0.86, band=True)
    _leather("leather_dove", (0.62, 0.57, 0.50))
    _fabric("fabric_taupe", (0.43, 0.385, 0.325), 0.0021)
    _fabric("fabric_bluegrey", (0.15, 0.185, 0.225), 0.0026, 0.7, 0.3)
    _fabric("fabric_bluedeep", (0.055, 0.072, 0.095), 0.0026, 0.7, 0.4)
    _fabric("fabric_dark", (0.05, 0.05, 0.056), 0.0028, 0.8, 0.45)
    _fabric("belt_webbing", (0.30, 0.28, 0.255), 0.0014, 0.5, 0.08)
    _marble("marble_white")
    _clear_glass("glass_clear")
    M.custom("charcoal_panel", (0.035, 0.036, 0.04), 0.55, bump=("noise", 500, 0.05))
    M.custom("coffee", (0.035, 0.014, 0.006), 0.08)
    M.custom("ui_glow", (0.55, 0.78, 1.0), 0.4, emit=1.2)
    M.custom("shade_glow", (0.95, 0.80, 0.62), 0.9, emit=1.3)
    M.custom("paper", (0.78, 0.76, 0.70), 0.9)
    M.custom("cover_blue", (0.05, 0.075, 0.11), 0.6)
    M.custom("cover_sand", (0.46, 0.36, 0.25), 0.6)
    M.custom("dried_stem", (0.42, 0.31, 0.17), 0.8)


# ---------------------------------------------------------------- numerics
def curve(*pts):
    """Vectorised smooth interpolation through (x, y) points."""
    p = g.Pchip([q[0] for q in pts], [q[1] for q in pts])
    t = np.linspace(pts[0][0], pts[-1][0], 1500)
    v = np.array([p(q) for q in t])
    return lambda q: np.interp(q, t, v)


def smooth(x, a, b):
    t = np.clip((x - a) / (b - a), 0, 1)
    return t * t * (3 - 2 * t)


def round_edge(d, r):
    """Quarter-round profile: 0 on the rim, 1 from distance r inwards."""
    q = 1 - np.clip(d / r, 0, 1)
    return np.sqrt(np.clip(1 - q * q, 0, 1))


def seam(s, width, depth, crease):
    """Upholstery pulled down along a seam at s = 0: a wide soft dip plus a sharp crease."""
    return -depth * np.exp(-(s / width) ** 2) - crease * np.exp(-np.abs(s) / 0.0016)


def drape(a, b, seed=0.0):
    """Low irregular undulation of a hand-made cover, about +-1."""
    return (np.sin(41 * a + 23 * b + seed) + np.sin(-29 * a + 52 * b + 1.7 * seed + 1)
            + 0.7 * np.sin(83 * a + 11 * b + 2.3 * seed + 2)) / 2.7


SEAM_STEPS = (0, 0.0012, 0.0028, 0.0055, 0.010, 0.016)


def nodes(half, r, step, marks=(), k=6, exact=()):
    """Grid lines from -half to half: dense on the rounded rims and around seams."""
    r0, r1 = r if isinstance(r, tuple) else (r, r)
    arc = [1 - math.cos(math.pi / 2 * i / k) for i in range(k + 1)]
    pts = [-half + r0 * q for q in arc] + [half - r1 * q for q in arc]
    for m in marks:
        pts += [m + s * o for o in SEAM_STEPS for s in (-1, 1) if -half + r0 < m + s * o < half - r1]
    pts = sorted(pts + list(exact))
    keep = [pts[0]]
    for p in pts[1:]:
        if p - keep[-1] > 4e-4:
            keep.append(p)
    keep[-1] = half
    out = []
    for p, q in zip(keep, keep[1:]):
        n = max(1, math.ceil((q - p) / step))
        out += [p + (q - p) * i / n for i in range(n)]
    return np.array(out + [half])


# ---------------------------------------------------------------- upholstery
class Pad:
    """Soft closed pad over a rounded rectangle with half sizes A, B in plan coordinates (a, b).

    front(a, b, d) is the height of the cover, d the distance from the rim; warp(a, b, h) places the
    pad in space. back is the level (constant or function) of the other face: closed flat, or skinned with the full grid when solid.
    R: corner radii in the order (-a-b, +a-b, +a+b, -a+b), at least as large as the rim rounding.
    """

    def __init__(self, A, B, R, front, warp, na, nb, back=0.0, wall=2, solid=False):
        self.A, self.B = A, B
        self.R = R if isinstance(R, (tuple, list)) else (R,) * 4
        self.front, self.warp, self.na, self.nb = front, warp, na, nb
        self.back, self.wall, self.solid = back, wall, solid

    CORNERS = ((-1, -1), (1, -1), (1, 1), (-1, 1))

    def dist(self, a, b):
        d = np.minimum(self.A - np.abs(a), self.B - np.abs(b))
        for (sa, sb), r in zip(self.CORNERS, self.R):
            x, y = sa * a - (self.A - r), sb * b - (self.B - r)
            d = np.where((x > 0) & (y > 0), r - np.hypot(x, y), d)
        return np.maximum(d, 0)

    def _corners(self, a, b):
        """Bend the square grid corners into round ones (concentric map)."""
        a, b = a.copy(), b.copy()
        for (sa, sb), r in zip(self.CORNERS, self.R):
            x, y = sa * a - (self.A - r), sb * b - (self.B - r)
            k = (x > 0) & (y > 0)
            m = np.maximum(x, y)
            t = np.where(x >= y, math.pi / 4 * y / np.where(k, m, 1),
                         math.pi / 2 - math.pi / 4 * x / np.where(k, m, 1))
            a = np.where(k, sa * (self.A - r + m * np.cos(t)), a)
            b = np.where(k, sb * (self.B - r + m * np.sin(t)), b)
        return a, b

    def _place(self, a, b, h):
        return np.stack(np.broadcast_arrays(*self.warp(a, b, h)), -1).astype(float)

    def _h(self, a, b, face="front"):
        f = getattr(self, face)
        return f(a, b, self.dist(a, b)) if callable(f) else np.full(np.shape(a), float(f))

    def at(self, a, b, off=0.0, face="front"):
        """Points on the cover, lifted by off along the outward normal."""
        a, b = np.asarray(a, float), np.asarray(b, float)
        p = self._place(a, b, self._h(a, b, face))
        return p + self.normal(a, b, face) * off if np.any(off) else p

    def normal(self, a, b, face="front", e=8e-4):
        a, b = np.asarray(a, float), np.asarray(b, float)
        s = lambda i, j: self._place(a + i, b + j, self._h(a + i, b + j, face))  # noqa: E731
        n = np.cross(s(e, 0) - s(-e, 0), s(0, e) - s(0, -e))
        h = self._h(a, b, face)
        out = (self._place(a, b, h + 1e-4) - self._place(a, b, h)) * (1 if face == "front" else -1)
        n *= np.where((n * out).sum(-1, keepdims=True) < 0, -1, 1)
        return n / np.maximum(np.linalg.norm(n, axis=-1, keepdims=True), 1e-12)

    def frame(self, a, b, face="front", off=0.0):
        """Matrix whose local XY plane lies on the cover at (a, b); local X follows a."""
        o, n = Vector(self.at(a, b, off, face)), Vector(self.normal(a, b, face))
        x = Vector(self.at(a + 1e-3, b, 0, face)) - Vector(self.at(a - 1e-3, b, 0, face))
        x = (x - n * x.dot(n)).normalized()
        y = n.cross(x)
        return Matrix(((x.x, y.x, n.x, o.x), (x.y, y.y, n.y, o.y), (x.z, y.z, n.z, o.z), (0, 0, 0, 1)))

    def rim(self, d, step=0.006):
        """Closed plan loop at distance d inside the rim."""
        A, B = self.A - d, self.B - d
        lp = g.rounded_poly([(-A, -B), (A, -B), (A, B), (-A, B)], [max(r - d, 1e-3) for r in self.R], 8)
        return np.array(g.resample(lp, step))

    def mesh(self, name, coll, mat, angle=60):
        na, nb = len(self.na), len(self.nb)
        a, b = self._corners(*np.meshgrid(self.na, self.nb, indexing="ij"))
        idx = np.arange(na * nb).reshape(na, nb)
        quads = np.stack([idx[:-1, :-1], idx[1:, :-1], idx[1:, 1:], idx[:-1, 1:]], -1).reshape(-1, 4)
        ring = np.concatenate([idx[:, 0], idx[-1, 1:], idx[-2::-1, -1], idx[0, -2:0:-1]])
        h0 = self._h(a, b)
        verts, faces = [self._place(a, b, h0).reshape(-1, 3)], quads.tolist()
        ra, rb, rh = a.ravel()[ring], b.ravel()[ring], h0.ravel()[ring]
        h1 = self._h(ra, rb, "back")
        prev, count, n = ring, na * nb, len(ring)

        def join(cur):
            nonlocal prev
            faces.extend(zip(prev, np.roll(prev, -1), np.roll(cur, -1), cur))
            prev = cur

        for i in range(1, self.wall + (0 if self.solid else 1)):
            verts.append(self._place(ra, rb, rh + (h1 - rh) * i / self.wall))
            join(np.arange(count, count + n))
            count += n
        if self.solid:
            verts.append(self._place(a, b, self._h(a, b, "back")).reshape(-1, 3))
            join(ring + count)
            faces += (quads[:, ::-1] + count).tolist()
        else:
            faces.append(prev.tolist())
        ob = g.mesh_obj(name, np.concatenate(verts).tolist(), faces, coll, M.mat(mat), smooth=False)
        g.weld(ob, 1e-6)
        ob.data.shade_smooth()
        ob.data.set_sharp_from_angle(angle=math.radians(angle))
        return ob

    def path(self, ab, face="front", off=0.0, step=0.003):
        """Dense surface polyline and normals along plan points."""
        q = np.array(g.resample([tuple(p) for p in ab], step, closed=False))
        return self.at(q[:, 0], q[:, 1], off, face), self.normal(q[:, 0], q[:, 1], face)

    def piping(self, name, d, r, coll, mat, off=0.0):
        q = self.rim(d)
        return g.tube(name, self.at(q[:, 0], q[:, 1], off).tolist(), r, coll, M.mat(mat), seg=8, closed=True)

    def stitch(self, name, ab, coll, face="front", mat="stitch"):
        return stitches(name, *self.path(ab, face), coll, mat)


def stitches(name, pts, nrm, coll, mat="stitch", pitch=0.0062, length=0.0044, rad=0.00055):
    """Row of separate thread stitches along a surface polyline."""
    s = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(pts, axis=0), axis=1))])
    c = np.arange(pitch / 2, s[-1] - pitch / 2, pitch)
    ev = lambda q, v: np.stack([np.interp(q, s, v[:, k]) for k in range(3)], -1)  # noqa: E731
    n = ev(c, nrm)
    verts, faces = [], []
    p0, p1, p2 = ev(c - length / 2, pts), ev(c, pts), ev(c + length / 2, pts)
    t = p2 - p0
    t /= np.linalg.norm(t, axis=1, keepdims=True)
    w = np.cross(n, t)
    up = 0.0002
    rows = [p0 - n * 0.0004]
    for k in (-0.28, 0.28):
        mid = p1 + t * length * k + n * up
        rows += [mid + (w * cx + n * cy) * rad for cx, cy in ((1, 0), (0, 1), (-1, 0), (0, -1))]
    rows.append(p2 - n * 0.0004)
    verts = np.stack(rows, 1).reshape(-1, 3)
    unit = [(0, 1 + i, 1 + (i + 1) % 4) for i in range(4)]
    unit += [(1 + i, 5 + i, 5 + (i + 1) % 4, 1 + (i + 1) % 4) for i in range(4)]
    unit += [(9, 5 + (i + 1) % 4, 5 + i) for i in range(4)]
    for i in range(len(c)):
        faces += [tuple(q + 10 * i for q in f) for f in unit]
    return g.mesh_obj(name, verts.tolist(), faces, coll, M.mat(mat), angle=None)


def ribbon(name, pts, nrm, width, thick, coll, mat):
    """Flat strap along a polyline, lying on the given normals."""
    pts, nrm = np.asarray(pts, float), np.asarray(nrm, float)
    t = np.gradient(pts, axis=0)
    t /= np.linalg.norm(t, axis=1, keepdims=True)
    w = np.cross(nrm, t)
    w /= np.linalg.norm(w, axis=1, keepdims=True)
    n = np.cross(t, w)
    a, b, c = width / 2, thick / 2, thick * 0.35
    prof = [(-a + c, -b), (a - c, -b), (a, -b + c), (a, b - c), (a - c, b), (-a + c, b), (-a, b - c), (-a, -b + c)]
    return g.loft(name, [[Vector(p + wi * x + ni * y) for x, y in prof] for p, wi, ni in zip(pts, w, n)],
                  coll, M.mat(mat), angle=50)


def spline(pts, n):
    """Catmull-Rom curve through the points."""
    p = np.asarray(pts, float)
    p = np.concatenate([[2 * p[0] - p[1]], p, [2 * p[-1] - p[-2]]])
    out = []
    for q in np.linspace(0, len(p) - 3, n):
        i = min(int(q), len(p) - 4)
        t = q - i
        a, b, c, d = p[i:i + 4]
        out.append(0.5 * (2 * b + (c - a) * t + (2 * a - 5 * b + 4 * c - d) * t * t
                          + (3 * b - a - 3 * c + d) * t ** 3))
    return np.array(out)


# ---------------------------------------------------------------- hard parts
def rect(x0, x1, y0, y1, r=0.0, seg=6):
    pts = [(x0, y0), (x1, y0), (x1, y1), (x0, y1)]
    return g.rounded_poly(pts, r, seg) if np.any(r) else pts


def circle(x, y, r, seg=40):
    return g.superellipse(x, y, 2 * r, 2 * r, 2, seg)


def slab(name, outline, z0, z1, coll, mat, r=0.003, seg=3, holes=(), mask=None, M4=None):
    """Board with rounded edges and exact cut-outs.

    mask(x, y) -> (mx, my) switches the rounding off per outline point and axis, for butt joints.
    M4 moves the board from its local XY plane into place.
    """
    n = len(outline)
    lip = lambda q: min(0.0015, 0.8 * q)  # noqa: E731
    edge = lambda q, i: Vector(q[(i + 1) % n]) - Vector(q[i])  # noqa: E731
    for _ in range(12):  # an inset larger than a corner radius would fold over: use a smaller fillet
        q = g.offset_loop(outline, -r - lip(r))
        if all(edge(q, i).dot(edge(outline, i)) > 0 for i in range(n)):
            break
        r *= 0.75
    mk = [mask(*p) if mask else (1, 1) for p in outline]

    def ring(inset, z):
        q = g.offset_loop(outline, -inset) if inset else outline
        return [(p[0] + (o[0] - p[0]) * k[0], p[1] + (o[1] - p[1]) * k[1], z) for p, o, k in zip(outline, q, mk)]

    fil = [(r * (1 - math.sin(t)), r * (1 - math.cos(t))) for t in (math.pi / 2 * i / seg for i in range(seg + 1))]
    # the extra ring just inside the fillet keeps the shading of the big faces flat
    rim = g.offset_loop([p[:2] for p in ring(r, 0)], -lip(r))
    rings = [[(*p, z1) for p in rim]] + [ring(i, z1 - d) for i, d in fil] \
        + [ring(i, z0 + d) for i, d in reversed(fil)] + [[(*p, z0) for p in rim]]
    verts, faces = [p for q in rings for p in q], []
    for k in range(len(rings) - 1):
        faces += [(k * n + i, k * n + (i + 1) % n, (k + 1) * n + (i + 1) % n, (k + 1) * n + i) for i in range(n)]
    pts, edges, top, bot = [], [], [], []
    last = (len(rings) - 1) * n
    for i, p in enumerate(rings[0]):
        pts.append(Vector(p[:2]))
        edges.append((i, (i + 1) % n))
        top.append(i)
        bot.append(last + i)
    for h in holes:
        b0, v0, m = len(pts), len(verts), len(h)
        pts += [Vector(p) for p in h]
        edges += [(b0 + i, b0 + (i + 1) % m) for i in range(m)]
        verts += [(*p, z1) for p in h] + [(*p, z0) for p in h]
        top += range(v0, v0 + m)
        bot += range(v0 + m, v0 + 2 * m)
        faces += [(v0 + i, v0 + (i + 1) % m, v0 + m + (i + 1) % m, v0 + m + i) for i in range(m)]
    ov, _, of, orig, *_ = delaunay_2d_cdt(pts, edges, [], 0, 1e-7)
    for f in of:
        c = (sum(ov[i].x for i in f) / len(f), sum(ov[i].y for i in f) / len(f))
        if not g.in_poly(c, rim) or any(g.in_poly(c, h) for h in holes):
            continue
        q = [orig[i][0] for i in f]
        faces += [[top[i] for i in q], [bot[i] for i in reversed(q)]]
    ob = g.mesh_obj(name, verts, faces, coll, M.mat(mat), smooth=False)
    g.weld(ob, 1e-6)
    ob.data.shade_smooth()
    ob.data.set_sharp_from_angle(angle=math.radians(35))
    return put(ob, M4) if M4 else ob


def put(ob, M4):
    ob.data.transform(M4)
    return ob


def box(name, x, y, z, coll, mat, r=0.003, seg=3):
    """Rounded box from (min, max) pairs."""
    c = [(q[0] + q[1]) / 2 for q in (x, y, z)]
    return flatten(g.rbox(name, c, [abs(q[1] - q[0]) for q in (x, y, z)], coll, M.mat(mat), r=r, seg=seg))


def flatten(ob):
    """Area-weighted normals: bevels blend, big faces look flat."""
    acc = np.zeros((len(ob.data.vertices), 3))
    for p in ob.data.polygons:
        acc[list(p.vertices)] += np.array(p.normal) * p.area
    acc /= np.linalg.norm(acc, axis=1, keepdims=True)
    ob.data.normals_split_custom_set_from_vertices(acc.tolist())
    return ob


def facing_aisle(y):
    """Local (x, height, outwards) to aircraft axes for a vertical front of a starboard unit."""
    return Matrix(((1, 0, 0, 0), (0, 0, -1, y), (0, 1, 0, F), (0, 0, 0, 1)))


def on_top(h):
    return Matrix.Translation((0, 0, F + h))


def front(name, x0, x1, h0, h1, y, coll, mat="oak_greige", t=0.018, pull=0.0, side=0):
    """Drawer or door front with a black finger pull. side: 0 pull on top, -1/+1 at the fwd/aft edge."""
    M4 = facing_aisle(y)
    obs = [slab(name, rect(x0, x1, h0, h1, 0.004, 2), 0.0, t, coll, mat, r=0.0018, seg=2, M4=M4)]
    if pull:
        if side:
            xm = x0 + 0.016 if side < 0 else x1 - 0.016
            c = (xm - 0.006, xm + 0.006, h1 - 0.03 - pull, h1 - 0.03)
        else:
            c = ((x0 + x1 - pull) / 2, (x0 + x1 + pull) / 2, h1 - 0.026, h1 - 0.014)
        obs.append(slab(name + "_pull", rect(*c, 0.003, 2), t - 0.001, t + 0.011, coll, "plastic_black", r=0.0025,
                        seg=2, M4=M4))
    return obs


def join(name, obs):
    obs = [o for q in obs for o in (q if isinstance(q, (list, tuple)) else [q])]
    if len(obs) > 1:
        return g.join(name, obs)
    obs[0].name = obs[0].data.name = name
    return obs[0]


def to_side(obs, side):
    """Finish a unit modelled on the starboard side: mirror it when it belongs to port."""
    out = []
    for ob in obs:
        base = ob.name
        if side > 0:
            ob.name = ob.data.name = base + "_R"
            out.append(ob)
        else:
            m = g.mirror_y(ob, base + "_L")
            m.data.name = m.name
            old = ob.data
            bpy.data.objects.remove(ob)
            bpy.data.meshes.remove(old)
            out.append(m)
    return out


# ---------------------------------------------------------------- arm block, shared by seats and divan
def arm_pad(half_l, h0, top, r_front, thick, place, notch=None, lean=0.0, dome=0.0035):
    """Boxed armrest. top(l) is the height along the length, place(l, t, h) the position in space.

    notch = (b0, b1): the rounded front end is pressed in by 6 mm between these plan heights, under a panel.
    """
    B, r = 0.2475, 0.034
    base = thick / 2 - dome
    sb = B - 0.052
    groove = lambda b: seam(b - sb, 0.009, 0.0016, 0.0014)  # noqa: E731

    def puff(a, b):
        return dome * (1 - (a / half_l) ** 2) * (1 - (b / B) ** 2) + 0.0004 * drape(a, b, 3)

    def outer(a, b, d):
        return base + puff(a, b) - r * (1 - round_edge(d, r)) + groove(b)

    def inner(a, b, d):
        return -base - puff(a, b) + r * (1 - round_edge(d, r)) - groove(b)

    def warp(a, b, h):
        t = (b + B) / (2 * B)
        ln = a - lean * (1 - t) ** 1.3 * smooth(a, 0, half_l) + np.sign(a) * groove(b) * smooth(np.abs(a), half_l - 0.03, half_l)
        if notch:
            ln = ln - 0.006 * smooth(b, notch[0], notch[0] + 0.006) * (1 - smooth(b, notch[1] - 0.006, notch[1])) \
                * (1 - smooth(np.abs(h), 0.017, 0.025)) * smooth(a, half_l - 0.03, half_l - 0.008)
        return place(ln, h, h0 + t * (top(ln) - h0))

    eb = [q + s * o for q, s in zip(notch, (1, -1)) for o in (0.0, 0.002, 0.004, 0.006)] if notch else ()
    return Pad(half_l, B, (0.036, 0.036, r_front, 0.055), outer, warp, nodes(half_l, r, 0.014), nodes(B, r, 0.014, [sb], exact=eb),
               back=inner, wall=3, solid=True), sb


def arm_stitch(name, arm, b, coll):
    """Stitch line around the whole arm block at plan height b."""
    def reach(r):
        """Length of the outline at this height beside a corner of radius r."""
        y = max(b - (arm.B - r), 0.0)
        return arm.A - r + math.sqrt(r * r - y * y)

    lo, hi = -reach(arm.R[3]), reach(arm.R[2])
    a = nodes((hi - lo) / 2, 0.034, 0.005, k=16) + (hi + lo) / 2    # follows the round ends closely
    bb, inside = np.full_like(a, b), np.clip(a, lo + 0.0015, hi - 0.0015)
    pts = np.concatenate([arm.at(a, bb), arm.at(a[::-1], bb, 0, "back"), arm.at(a[:1], bb[:1])])
    n = np.concatenate([arm.normal(inside, bb), arm.normal(inside[::-1], bb, "back"), arm.normal(inside[:1], bb[:1])])
    return stitches(name, pts, n, coll)


# ---------------------------------------------------------------- executive seat
def seat(name, coll):
    """Seat facing +X, origin on the floor below its footprint centre, control panel on the +Y arm."""
    ob = []
    add = ob.append
    dove = "leather_dove"
    rear = curve((0.10, -0.338), (0.45, -0.357), (0.80, -0.391), (1.14, -0.424))
    face = curve((0.30, -0.132), (0.44, -0.130), (0.58, -0.134), (0.80, -0.176), (1.0, -0.224), (1.14, -0.262))
    half = curve((0.08, 0.232), (0.61, 0.232), (0.67, 0.239), (0.76, 0.264), (0.87, 0.283), (0.96, 0.281),
                 (1.05, 0.264), (1.14, 0.240))
    mid = curve((0.30, 0.113), (0.60, 0.116), (0.89, 0.122), (1.14, 0.116))
    A, SA, TOP = 0.285, 0.120, 1.122

    def ymap(a, z):
        q, m = np.abs(a), mid(z)
        return np.sign(a) * np.where(q < SA, q * m / SA, m + (q - SA) * (half(z) - m) / (A - SA))

    # back shell
    BS = (TOP - 0.10) / 2
    zs = 0.10 + BS
    seam_z = 0.725 - zs
    shell = Pad(A, BS, (0.04, 0.04, 0.10, 0.10),
                lambda a, b, d: 0.007 * (1 - (a / A) ** 2) - 0.04 * (1 - round_edge(d, 0.04))
                + seam(b - seam_z, 0.012, 0.0022, 0.0018) + 0.0004 * drape(a, b, 5),
                lambda a, b, h: (rear(zs + b) - h, ymap(a, zs + b), zs + b),
                nodes(A, 0.04, 0.016), nodes(BS, 0.04, 0.016, [seam_z]), back=-0.075)
    add(shell.mesh("s_shell", coll, dove))
    for s in (-1, 1):
        add(shell.stitch("s_shell_st", [(-0.24, seam_z + 0.007 * s), (0.24, seam_z + 0.007 * s)], coll))
    add(shell.stitch("s_shell_rim", shell.rim(0.048), coll))

    # literature pocket on the shell
    zp = 0.545 - zs
    pocket = Pad(0.17, 0.115, 0.022,
                 lambda a, b, d: 0.004 + 0.011 * round_edge(d, 0.012) + 0.007 * (1 - (a / 0.17) ** 2) * smooth(b, -0.1, 0.115),
                 lambda a, b, h: tuple(np.moveaxis(shell.at(a, b + zp, 0), -1, 0) - np.array([h, 0 * h, 0 * h])),
                 nodes(0.17, 0.012, 0.014), nodes(0.115, 0.012, 0.014), back=-0.002, wall=1)
    add(pocket.mesh("s_pocket", coll, dove))
    add(pocket.piping("s_pocket_pipe", 0.004, 0.0022, coll, dove))
    add(pocket.stitch("s_pocket_st", [(-0.157, 0.10), (-0.157, -0.085), (-0.14, -0.102), (0.14, -0.102),
                                      (0.157, -0.085), (0.157, 0.10)], coll))
    card = pocket.frame(0.0, 0.05, off=-0.012)
    add(put(box("s_card", (-0.105, 0.105), (-0.10, 0.10), (-0.0015, 0.0015), coll, "paper", r=0.001, seg=1), card))
    add(put(box("s_card_band", (-0.105, 0.105), (-0.084, -0.072), (0.0010, 0.0021), coll, "cover_blue", r=0.0004, seg=1),
            card))

    # back cushion: finely ribbed centre field, smooth bolsters and one shoulder panel above the cross seam
    Z0 = 0.33
    BC = (TOP - Z0) / 2
    zc = Z0 + BC
    N, pitch, zp0 = 30, 0.014, 0.474
    bs = zp0 + N * pitch - zc
    bolster = curve((0.30, 0.018), (0.60, 0.024), (0.80, 0.030), (0.90, 0.026), (1.0, 0.013), (1.14, 0.006))

    def rise_of(a, b):
        """Lift of the grid that turns the straight cross seam into an arc climbing to the shoulders."""
        return 0.034 * np.clip((np.abs(a) - SA) / (A - SA), 0, 1) ** 1.5 * np.exp(-((b - bs) / 0.085) ** 2)

    def cover(a, b, d):
        z = zc + b
        y, m, w = np.abs(ymap(a, z)), mid(z), half(z)
        s = y - m
        below = 1 - smooth(b, bs - 0.004, bs + 0.002)
        h = bolster(z) * smooth(s, -0.02 * (1 - below), 0.085) + 0.006 * np.sin(math.pi * np.clip(s / (w - m), 0, 1))
        h = h + below * seam(s, 0.012, 0.0036, 0.0028) + 0.0007 * drape(a, b, 1)
        h = h + seam(b - bs, 0.012, 0.0034, 0.0026) * (0.15 + 0.85 * smooth(d, 0.004, 0.04))
        q = (z - zp0) / pitch
        f = np.clip(q, 0, N) % 1.0
        end = np.clip(1 - np.clip(y / m, 0, 1) ** 26, 0, 1) ** 0.6
        rib = np.clip(1 - np.abs(2 * f - 1) ** 2.1, 0, 1) ** 0.6
        inside = (q > 0) & (q < N) & (s < 0)
        h = h + np.where(inside, end * (0.0042 + 0.0003 * drape(3 * a, 0 * b, np.floor(q))) * rib, 0)
        return h - 0.048 * (1 - round_edge(d, 0.048))

    def recline(a, b, h):
        z = zc + b + rise_of(a, b)
        return face(z) + h, ymap(a, z), z

    ribs = [zp0 + pitch * (i + o) - zc for i in range(N) for o in (0, 0.07, 0.18, 0.34, 0.5, 0.66, 0.82, 0.93)]
    cushion = Pad(A, BC, (0.05, 0.05, 0.10, 0.10), cover, recline, nodes(A, 0.048, 0.0075, [-SA, SA]),
                  nodes(BC, 0.048, 0.0075, [bs], exact=ribs), back=lambda a, b, d: rear(zc + b + rise_of(a, b)) + 0.075 - face(zc + b + rise_of(a, b)))
    add(cushion.mesh("s_back", coll, dove))
    for s in (-1, 1):
        add(cushion.stitch("s_back_st", [(s * (SA + 0.008), q) for q in np.linspace(0.44 - zc, bs - 0.012, 40)], coll))
    add(cushion.stitch("s_back_st2", [(q, bs + 0.008) for q in np.linspace(0.03 - A, A - 0.03, 80)], coll))
    q = shell.rim(0.0)
    q = q[q[:, 1] > 0.36 - zs]
    k = int(np.argmax(np.linalg.norm(np.diff(np.vstack([q, q[:1]]), axis=0), axis=1))) + 1
    q = np.roll(q, -k, axis=0)
    zz = zs + q[:, 1]
    add(g.tube("s_back_pipe", np.stack([rear(zz) + 0.075, ymap(q[:, 0], zz), zz], -1).tolist(), 0.0036, coll,
               M.mat(dove), seg=8))

    # headrest: a separate small pad hugging the top edge between the shoulders
    rf, rb, proud = 0.048, 0.040, 0.0065     # edge radii of cushion and shell, crown of the shell
    z = np.linspace(0.952, TOP - rf, 120)
    z2 = np.linspace(TOP - rb, 0.985, 80)
    t = np.linspace(0, math.pi / 2, 90)
    px = np.concatenate([face(z) + 0.001, face(TOP - rf) + 0.001 - rf * (1 - np.cos(t[1:])),
                         rear(TOP - rb) - proud + rb * (1 - np.sin(t)), rear(z2[1:]) - proud])
    pz = np.concatenate([z, TOP - rf + rf * np.sin(t[1:]), TOP - rb + rb * np.cos(t), z2[1:]])
    sl = np.concatenate([[0], np.cumsum(np.hypot(np.diff(px), np.diff(pz)))])
    even = np.linspace(0, sl[-1], 600)
    ker = np.hanning(61) / np.hanning(61).sum()
    px, pz = (np.convolve(np.pad(np.interp(even, sl, v), 30, mode="reflect", reflect_type="odd"), ker, "valid")
              for v in (px, pz))
    sl = np.concatenate([[0], np.cumsum(np.hypot(np.diff(px), np.diff(pz)))])
    L = sl[-1]
    tx, tz = np.gradient(px, sl), np.gradient(pz, sl)
    thick = curve((0, 0.040), (0.035, 0.052), (0.09, 0.050), (0.15, 0.046), (0.22, 0.043), (0.30, 0.029), (L, 0.022))
    flare = curve((0, 0.93), (0.10, 1.05), (0.19, 1.08), (0.30, 1.03), (L, 0.98))   # wider at the top
    HA, ct = 0.107, 0.150

    def head(a, b, d):
        c = b + L / 2
        h = (thick(c) + 0.007 * (1 - (a / HA) ** 2) * (1 - smooth(c, 0.18, 0.30))) * round_edge(d, 0.036)
        h = h + 0.0010 * drape(1.4 * a, 1.4 * b, 8) * np.minimum(d / 0.02, 1)
        return h + seam(c - ct, 0.011, 0.0030, 0.0022) * (0.1 + 0.9 * smooth(d, 0.006, 0.03)) - 0.002

    def fold(a, b, h):
        c = np.clip(b + L / 2, 0, L)
        nx, nz = np.interp(c, sl, tz), -np.interp(c, sl, tx)
        ln = np.hypot(nx, nz)
        return (np.interp(c, sl, px) + nx / ln * h, a * flare(c), np.interp(c, sl, pz) + nz / ln * h)

    headrest = Pad(HA, L / 2, (0.05, 0.05, 0.045, 0.045), head, fold, nodes(HA, 0.036, 0.006, k=9),
                   nodes(L / 2, 0.036, 0.006, [ct - L / 2], k=9), back=-0.004, wall=1)
    add(headrest.mesh("s_head", coll, dove))
    add(headrest.piping("s_head_pipe", 0.0035, 0.0026, coll, dove, off=0.0004))
    for o in (-0.0075, 0.0075):
        add(headrest.stitch("s_head_st", [(q, ct + o - L / 2) for q in np.linspace(0.012 - HA, HA - 0.012, 40)], coll))

    # seat cushion
    CA, CB, xc = 0.2295, 0.296, 0.141
    CS, xt = 0.122, 0.318

    def top(a, b, d):
        x, y = xc + b, np.abs(a)
        h = 0.008 * (1 - (a / CA) ** 2) * (1 - np.abs(b / CB) ** 3)
        h = h - 0.055 * np.clip((x - 0.285) / 0.152, 0, 1) ** 2.1 - 0.024 * (1 - round_edge(d, 0.024))
        calm = 0.08 + 0.92 * smooth(d, 0.006, 0.04)
        h = h + calm * seam(y - CS, 0.013, 0.0038, 0.0026) + 0.0009 * drape(a, b, 2)
        return h + seam(x - xt, 0.012, 0.0032, 0.0022) * (1 - smooth(y, CS - 0.004, CS))

    def sit(a, b, h):
        k = 1 + 0.02 * np.sin(math.pi * np.clip(-h / 0.145, 0, 1))
        return (xc + b * k, a, 0.438 + h)

    pan = Pad(CA, CB, (0.03, 0.03, 0.045, 0.045), top, sit, nodes(CA, 0.024, 0.009, [-CS, CS]),
              nodes(CB, 0.024, 0.009, [xt - xc]), back=-0.145, wall=8)
    add(pan.mesh("s_pan", coll, dove))
    add(pan.piping("s_pan_pipe", 0.0065, 0.0034, coll, dove, off=0.0008))
    for s in (-1, 1):
        add(pan.stitch("s_pan_st", [(s * (CS + 0.0075), v) for v in np.linspace(-0.27, 0.27, 40)], coll))
    add(pan.stitch("s_pan_st2", [(-CS + 0.01, xt - xc + 0.0075), (CS - 0.01, xt - xc + 0.0075)], coll))

    # armrests
    yc, slope = 0.2835, 0.075
    rise = lambda x: 0.603 - slope * (x - 0.04)  # noqa: E731
    HL, xa = 0.3725, 0.0375
    NB = (0.042, 0.138)     # plan heights of the control panel on the aisle arm
    for s in (1, -1):
        arm, sb = arm_pad(HL, 0.105, lambda q: rise(q + xa), 0.075, 0.094,
                          lambda q, h, zz, s=s: (xa + q, s * (yc + h), zz), NB if s > 0 else None, lean=0.026)
        add(arm.mesh("s_arm", coll, dove))
        for o in (0.0075, -0.0075):
            add(arm_stitch("s_arm_st", arm, sb + o, coll))
        if s > 0:
            add(seat_panel(arm, NB, coll))

    # stowed leg rest, structure, leather base box over a slim dark recess at the floor
    legrest = Pad(0.2285, 0.088, 0.02, lambda a, b, d: 0.004 * (1 - (a / 0.2285) ** 2) * (1 - (b / 0.088) ** 2)
                  - 0.018 * (1 - round_edge(d, 0.018)) + 0.0003 * drape(a, b, 4),
                  lambda a, b, h: (0.397 + 0.13 * (b - 0.088) + h, a, 0.196 + b),
                  nodes(0.2285, 0.018, 0.016), nodes(0.088, 0.018, 0.016), back=-0.05)
    add(legrest.mesh("s_legrest", coll, dove))
    add(box("s_frame", (-0.30, 0.345), (-0.226, 0.226), (0.104, 0.30), coll, "charcoal_panel", r=0.004, seg=1))
    add(slab("s_base", rect(-0.30, 0.372, -0.245, 0.293, 0.035), 0.026, 0.1025, coll, dove, r=0.008, seg=5))
    add(slab("s_plinth", rect(-0.282, 0.350, -0.232, 0.273, 0.025), 0.0, 0.030, coll, "charcoal_panel", r=0.002))
    lens = Matrix(((-1, 0, 0, 0.12), (0, 0, 1, 0.293), (0, 1, 0, 0.064), (0, 0, 0, 1)))
    add(slab("s_lamp", rect(-0.036, 0.036, -0.011, 0.011, 0.010), -0.002, 0.004, coll, "nickel", r=0.001, seg=2,
             holes=[rect(-0.030, 0.030, -0.006, 0.006, 0.0055)], M4=lens))
    add(slab("s_lens", rect(-0.0298, 0.0298, -0.0058, 0.0058, 0.0054), -0.002, 0.0026, coll, "led_warm", r=0.0008,
             seg=2, M4=lens))

    add(lap_belt(pan, -0.045, coll, (0.185, -0.285)))
    return join(name, ob)


def seat_panel(arm, nb, coll):
    """Upright black control panel let into the rounded front end of the armrest."""
    b, hh, w = (nb[0] + nb[1]) / 2, (nb[1] - nb[0]) / 2 - 0.001, 0.0265
    end = lambda q: Vector(arm._place(arm.A, q, 0.03))  # noqa: E731  (beside the pressed-in area)
    up = (end(nb[1]) - end(nb[0])).normalized()
    x = Vector((0, 1, 0))
    n = x.cross(up)
    o = Vector(arm._place(arm.A, b, 0.0)) + n * 0.006
    M4 = Matrix(((x.x, up.x, n.x, o.x), (x.y, up.y, n.y, o.y), (x.z, up.z, n.z, o.z), (0, 0, 0, 1)))
    # local z = 0 is the original leather surface at the tip of the end face
    ob = [slab("p_bezel", rect(-w, w, -hh, hh, 0.012, 8), -0.0085, 0.0018, coll, "plastic_black", r=0.0016, seg=3,
               holes=[rect(-w + 0.0035, w - 0.0035, -hh + 0.0035, hh - 0.0035, 0.009, 8)], M4=M4),
          slab("p_glass", rect(-w + 0.0037, w - 0.0037, -hh + 0.0037, hh - 0.0037, 0.0088, 8), -0.0045, 0.0004, coll, "screen_off",
               r=0.0005, seg=2, M4=M4)]

    def mark(outline, holes=(), mat="ui_glow", z=0.0007):
        ob.append(slab("p_mark", outline, 0.0001, z, coll, mat, r=0.0001, seg=1, holes=holes, M4=M4))

    # small display on top, then recline / leg rest / swivel / light keys and a dial
    mark(rect(-0.0175, 0.0175, 0.0185, 0.0365, 0.002, 3), mat="plastic_grey", z=0.0006)
    for i, (x0, x1) in enumerate(((-0.0145, 0.004), (-0.0145, -0.002), (-0.0145, 0.0085))):
        mark(rect(x0, x1, 0.0310 - 0.0045 * i, 0.0320 - 0.0045 * i), z=0.0009)
    for i in range(2):
        for j in range(2):
            c = (-0.0095 + 0.019 * i, 0.0075 - 0.0165 * j)
            mark(circle(*c, 0.0064, 28), [circle(*c, 0.0058, 28)])
            mark(rect(c[0] - 0.0026, c[0] + 0.0026, c[1] - 0.0004, c[1] + 0.0004))
            if i == 0:
                for lo in (0.0005, -0.0027):
                    mark(rect(c[0] - 0.0004, c[0] + 0.0004, c[1] + lo, c[1] + lo + 0.0022))
    dial = g.revolve("p_dial", [(0.0, 0.0), (0.0, 0.0072), (0.0046, 0.0070), (0.0054, 0.0062), (0.0054, 0.0)], coll, M.mat("nickel"),
                     axis="Z", origin=(0, -0.0285, 0), seg=32)
    ob.append(put(dial, M4))
    return ob


def strap(pad, q, width, coll, thick=0.0016):
    """Webbing along plan points q that lies on the cover over its full width and bridges the seams."""
    t = np.gradient(q, axis=0)
    t /= np.linalg.norm(t, axis=1, keepdims=True)
    k = np.linspace(-0.5, 0.5, 13)[None, :] * width
    a, b = q[:, :1] - t[:, 1:] * k, q[:, 1:] + t[:, :1] * k
    base, n = pad.at(a, b), pad.normal(a, b)
    ker = np.hanning(19)[1:-1] / np.hanning(19).sum()

    def fair(v):
        w = np.pad(v, ((8, 8),) + ((0, 0),) * (v.ndim - 1), mode="reflect", reflect_type="odd")
        return np.apply_along_axis(lambda c: np.convolve(c, ker, "valid"), 0, w)

    n = fair(n)
    n /= np.linalg.norm(n, axis=-1, keepdims=True)
    lift = 0.0014 + 0.004 * np.exp(-((np.abs(q[:, :1]) - 0.03) / 0.03) ** 2)   # rises into the buckle
    p = fair(base)
    low = np.clip(((base - p) * n).sum(-1), 0, None)
    low = np.max([np.roll(np.pad(low, ((6, 6), (0, 0)), mode="edge"), m, axis=0)[6:-6] for m in range(-5, 6)], axis=0)
    p = p + n * (lift + fair(low))[..., None]
    rows, cols = p.shape[:2]
    idx = np.arange(rows * cols).reshape(rows, cols)
    quads = np.stack([idx[:-1, :-1], idx[1:, :-1], idx[1:, 1:], idx[:-1, 1:]], -1).reshape(-1, 4)
    ring = np.concatenate([idx[:, 0], idx[-1, 1:], idx[-2::-1, -1], idx[0, -2:0:-1]])
    m = rows * cols
    faces = quads.tolist() + (quads[:, ::-1] + m).tolist() + list(zip(ring, np.roll(ring, -1), np.roll(ring, -1) + m, ring + m))
    v = np.concatenate([(p + n * thick / 2).reshape(-1, 3), (p - n * thick / 2).reshape(-1, 3)])
    return g.fix_normals(g.mesh_obj("b_strap", v.tolist(), faces, coll, M.mat("belt_webbing"), angle=50))


def lap_belt(pad, b, coll, start, width=0.047):
    """Two straps coming out behind the cushion at (+-start[0], start[1]), joined by a metal buckle at (0, b)."""
    ob = []
    for s in (-1, 1):
        u, v = start[0], start[1] - b
        q = spline([(s * u, b + v), (s * u * 0.93, b + v * 0.70), (s * u * 0.62, b + v * 0.27), (s * 0.024, b)], 60)
        ob.append(strap(pad, q, width, coll))
    M4 = pad.frame(0.0, b, off=0.0035)
    ob.append(put(box("b_body", (-0.030, 0.030), (-0.029, 0.029), (0.0, 0.0125), coll, "nickel", r=0.0035), M4))
    ob.append(put(box("b_latch", (-0.029, 0.012), (-0.0255, 0.0255), (0.0115, 0.0165), coll, "chrome", r=0.0022), M4))
    ob.append(put(box("b_logo", (-0.016, -0.004), (-0.012, 0.012), (0.0160, 0.0169), coll, "steel_dark", r=0.0003, seg=1), M4))
    ob.append(put(box("b_tongue", (0.026, 0.046), (-0.026, 0.026), (0.0035, 0.0065), coll, "nickel", r=0.0012), M4))
    ob.append(put(box("b_loop", (-0.046, -0.026), (-0.026, 0.026), (0.0035, 0.0065), coll, "nickel", r=0.0012), M4))
    return ob


# ---------------------------------------------------------------- pillows
def pillow(name, w, h, t, coll, mat, seed=0.0):
    """Scatter cushion in its local XY plane, with pinched corners and a piped edge."""
    q = np.sin(np.linspace(-math.pi / 2, math.pi / 2, 45))
    s, u = np.meshgrid(q, q, indexing="ij")

    def plan(s, u):
        return w / 2 * s * (1 - 0.07 * (1 - u * u) * s * s), h / 2 * u * (1 - 0.07 * (1 - s * s) * u * u)

    x, y = plan(s, u)
    fold = np.zeros_like(s)
    for ca, cb, ph in ((1, 1, 0), (1, -1, 2), (-1, 1, 4), (-1, -1, 5)):
        r = np.hypot(ca - s, cb - u)
        fold += np.sin(9 * np.arctan2(np.abs(cb - u) + 1e-6, np.abs(ca - s) + 1e-6) + ph + seed) * np.exp(-r / 0.45) * r
    z = t / 2 * (np.clip(1 - s * s, 0, 1) * np.clip(1 - u * u, 0, 1)) ** 0.42 * (1 - 0.12 * u) \
        * (1 + 0.24 * fold + 0.05 * drape(x, y, seed)) * (1 + 0.05 * np.sin(38 * s * w / 0.4) * u ** 6 + 0.05 * np.sin(34 * u) * s ** 6)
    n = len(q)
    idx = np.arange(n * n).reshape(n, n)
    quads = np.stack([idx[:-1, :-1], idx[1:, :-1], idx[1:, 1:], idx[:-1, 1:]], -1).reshape(-1, 4)
    v = np.concatenate([np.stack([x, y, z], -1).reshape(-1, 3), np.stack([x, y, -z], -1).reshape(-1, 3)])
    ob = g.mesh_obj(name, v.tolist(), quads.tolist() + (quads[:, ::-1] + n * n).tolist(), coll, M.mat(mat), angle=None)
    g.weld(ob, 1e-6)
    e = np.linspace(-1, 1, 24)[:-1]
    o = np.ones_like(e)
    ls, lu = np.concatenate([e, o, -e, -o]), np.concatenate([-o, e, o, -e])
    px, py = plan(ls, lu)
    pipe = g.tube(name + "_pipe", np.stack([px, py, 0 * px], -1).tolist(), 0.0028, coll, M.mat(mat), seg=8, closed=True)
    return join(name, [ob, pipe])


def lean_matrix(foot, facing, tilt, roll=0.0, yaw=0.0):
    """Stand a pillow (local X width, Y height, Z front) at foot, facing a direction, leaning back."""
    f = Vector(facing).normalized()
    f = Matrix.Rotation(math.radians(yaw), 3, "Z") @ f
    side = Vector((0, 0, 1)).cross(f)
    up = Vector((0, 0, math.cos(math.radians(tilt)))) - f * math.sin(math.radians(tilt))
    n = side.cross(up)
    R = Matrix((side, up, n)).transposed() @ Matrix.Rotation(math.radians(roll), 3, "Z")
    return Matrix.Translation(foot) @ R.to_4x4()


# ---------------------------------------------------------------- divan
def divan(coll):
    """Three-place divan with end tables, starboard."""
    x0, x1 = P.cx(P.DIVAN[0]), P.cx(P.DIVAN[1])
    ob = []
    add = ob.append
    dove, cloth = "leather_dove", "fabric_taupe"
    s0, s1 = x0 + 0.255, x1 - 0.255
    arm_w = 0.105
    c0, c1 = s0 + arm_w + 0.004, s1 - arm_w - 0.004
    pitch = (c1 - c0) / 3
    w = pitch / 2 - 0.0015
    yf, yb = 0.365, 0.985
    yc, B = (yf + yb) / 2, (yb - yf) / 2

    def seat_top(a, b, d):
        h = 0.016 * (1 - (a / w) ** 2) * (1 - (b / B) ** 2) - 0.03 * (1 - round_edge(d, 0.03))
        return h - 0.028 * np.clip((-b - 0.19) / 0.12, 0, 1) ** 2 + 0.0016 * drape(a, b, 6)

    lean, Hb = math.radians(14), 0.168
    base = Vector((0, 1.0, 0.437))
    up, out = (0.0, math.sin(lean), math.cos(lean)), (0.0, -math.cos(lean), math.sin(lean))

    def back_front(a, b, d):
        v = (b + Hb) / (2 * Hb)
        h = 0.118 + 0.026 * (1 - (a / w) ** 2) * (1 - (b / Hb) ** 2) + 0.012 * np.exp(-((v - 0.3) / 0.25) ** 2)
        return h - 0.036 * (1 - round_edge(d, 0.036)) + 0.0018 * drape(a, b, 9)

    for i in range(3):
        xm = c0 + pitch * (i + 0.5)
        pad = Pad(w, B, 0.038, lambda a, b, d, i=i: seat_top(a, b, d) + 0.0012 * drape(a, b, 3 * i),
                  lambda a, b, h, xm=xm: (xm + a, yc + b * (1 + 0.018 * np.sin(math.pi * np.clip(-h / 0.15, 0, 1))), F + 0.436 + h),
                  nodes(w, 0.03, 0.013), nodes(B, 0.03, 0.013), back=-0.15, wall=8)
        add(pad.mesh("d_seat", coll, cloth))
        add(pad.piping("d_seat_pipe", 0.008, 0.0036, coll, cloth, off=0.0008))
        rim = pad.rim(0.0)
        low = pad._place(rim[:, 0], rim[:, 1], np.full(len(rim), -0.145))
        add(g.tube("d_seat_pipe2", low.tolist(), 0.0032, coll, M.mat(cloth), seg=8, closed=True))
        back = Pad(w, Hb, 0.045, lambda a, b, d, i=i: back_front(a, b, d) + 0.0015 * drape(a, b, 4 * i + 1),
                   lambda a, b, h, xm=xm: (xm + a, base.y + up[1] * (b + Hb) + out[1] * h,
                                           F + base.z + up[2] * (b + Hb) + out[2] * h),
                   nodes(w, 0.036, 0.013), nodes(Hb, 0.036, 0.013), back=0.0, wall=5)
        add(back.mesh("d_back", coll, cloth))
        add(back.piping("d_back_pipe", 0.010, 0.0036, coll, cloth, off=0.0008))
        add(lap_belt(pad, 0.02, coll, (0.20, 0.27)))
    # upholstered back frame behind the cushions
    M4 = Matrix.Translation((0, base.y + 0.003, F + base.z)) @ Matrix(
        ((1, 0, 0, 0), (0, up[1], out[1], 0), (0, up[2], out[2], 0), (0, 0, 0, 1)))
    add(slab("d_frame", rect(c0 - 0.002, c1 + 0.002, -0.02, 0.275, 0.012), -0.028, 0.0, coll, cloth, r=0.008, M4=M4))
    # leather arm blocks
    for s, xa in ((-1, s0 + arm_w / 2), (1, s1 - arm_w / 2)):
        hl = 0.315
        arm, sb = arm_pad(hl, 0.105, lambda q: 0.592 - 0.03 * q, 0.06, arm_w,
                          lambda q, h, z, s=s, xa=xa: (xa + s * h, 0.69 - q, F + z))
        add(arm.mesh("d_arm", coll, dove))
        for o in (0.0075, -0.0075):
            add(arm_stitch("d_arm_st", arm, sb + o, coll))
    # base with drawers
    add(box("d_plinth", (s0 + 0.02, s1 - 0.02), (0.455, 0.90), (F, F + 0.108), coll, "charcoal_panel"))
    add(box("d_carcass", (c0, c1), (0.424, 0.95), (F + 0.106, F + 0.284), coll, "charcoal_panel"))
    for i in range(3):
        a = c0 + pitch * i
        add(front("d_drawer", a + 0.0015, a + pitch - 0.0015, 0.110, 0.280, 0.4235, coll, pull=0.14))
    main = join("furniture_divan_R", ob)

    tables = []
    for n, a in ((1, x0), (2, x1 - 0.25)):
        tables.append(end_table(f"furniture_endtable_{n}", a, a + 0.25, coll))
    # accent pillows: a pair at each end
    big = pillow("furniture_accent_1", 0.42, 0.40, 0.17, coll, "fabric_bluegrey", 1.0)
    small = pillow("furniture_accent_2", 0.36, 0.30, 0.145, coll, "fabric_bluedeep", 3.0)
    spots = [(big, (c0 + 0.17, 0.80, 0.634), 14, 3, -16), (small, (c0 + 0.335, 0.598, 0.592), 24, -5, 7),
             (big, (c1 - 0.17, 0.80, 0.634), 14, -3, 16), (small, (c1 - 0.335, 0.604, 0.592), 24, 5, -7)]
    for i, (src, p, tilt, roll, yaw) in enumerate(spots):
        o = src if i < 2 else g.instance(src, f"furniture_accent_{i + 1}", coll)
        o.matrix_basis = lean_matrix((p[0], p[1], F + p[2]), (0, -1, 0), tilt, roll, yaw)
    return main


def cup_holder(x, y, h, coll, depth=0.048):
    z = F + h
    return g.revolve("cup", [(z - depth - 0.003, 0.0), (z - depth - 0.003, 0.0355), (z - 0.004, 0.0368), (z + 0.0006, 0.0372),
                             (z + 0.0006, 0.0412), (z + 0.0018, 0.0402), (z + 0.0018, 0.0378), (z + 0.0002, 0.0362),
                             (z - depth + 0.003, 0.0345), (z - depth, 0.0315), (z - depth, 0.0)],
                     coll, M.mat("plastic_black"), axis="Z", origin=(x, y, 0), seg=48)


def end_table(name, x0, x1, coll):
    y0 = 0.44
    xm, ym = (x0 + x1) / 2, 0.62
    lo, hi = 0.10, LEDGE_H - LEDGE_T
    prof = [(y0 + 0.034, hi), (y0 + 0.034, lo)] + [(lower_panel_y(h) - 0.007, h) for h in (lo, 0.13, 0.16, 0.2, 0.28, 0.45)] \
        + [(lower_panel_y(0.45) - 0.007, hi)]
    ob = [slab("e_top", rect(x0 + 0.0006, x1, y0, BACK_Y - 0.0012, (0.02, 0.02, 0, 0), 5), LEDGE_H - LEDGE_T, LEDGE_H, coll,
               "oak_greige", r=0.006, holes=[circle(xm, ym, 0.0374)], mask=lambda x, y: (1, 0 if y > 1 else 1), M4=on_top(0)),
          flatten(g.prism("e_body", [(y, F + h) for y, h in prof], "YZ", x0 + 0.006, x1 - 0.006, coll, M.mat("oak_greige"), bevel=0.002)),
          box("e_plinth", (x0 + 0.02, x1 - 0.02), (y0 + 0.06, 0.90), (F, F + 0.102), coll, "charcoal_panel"),
          front("e_door", x0 + 0.008, x1 - 0.008, 0.104, 0.440, y0 + 0.0335, coll, pull=0.09, side=1),
          front("e_drawer", x0 + 0.008, x1 - 0.008, 0.443, LEDGE_H - LEDGE_T - 0.004, y0 + 0.0335, coll, pull=0.09),
          cup_holder(xm, ym, LEDGE_H, coll, 0.031)]
    ob += controls(xm, 0.74, LEDGE_H, coll) + usb(xm, 0.83, LEDGE_H, coll)
    return join(name, ob)


# ---------------------------------------------------------------- ledge fittings
def controls(x, y, h, coll):
    """Small touch panel lying in the oak."""
    M4 = Matrix.Translation((x, y, F + h))
    ob = [slab("k_plate", rect(-0.058, 0.058, -0.030, 0.030, 0.008), -0.004, 0.0014, coll, "plastic_black", r=0.0009,
               seg=2, M4=M4),
          slab("k_glass", rect(-0.054, 0.054, -0.026, 0.026, 0.005), 0.0008, 0.0020, coll, "screen_off", r=0.0004, seg=1,
               M4=M4)]
    for i in range(4):
        cx = -0.039 + 0.026 * i
        ob.append(slab("k_icon", circle(cx, 0.006, 0.0062, 24), 0.0016, 0.0024, coll, "ui_glow", r=0.0002, seg=1,
                       holes=[circle(cx, 0.006, 0.0052, 24)], M4=M4))
        ob.append(slab("k_bar", rect(cx - 0.0045, cx + 0.0045, -0.0125, -0.0113), 0.0016, 0.0023, coll, "ui_glow",
                       r=0.0001, seg=1, M4=M4))
    return ob


def usb(x, y, h, coll):
    M4 = Matrix.Translation((x, y, F + h))
    ob = [slab("u_plate", rect(-0.032, 0.032, -0.019, 0.019, 0.006), -0.004, 0.0018, coll, "plastic_black", r=0.0009,
               seg=2, M4=M4)]
    for cx, w, t in ((-0.016, 0.0095, 0.0035), (0.001, 0.0095, 0.0035), (0.018, 0.0125, 0.0050)):
        ob.append(slab("u_ring", rect(cx - w / 2, cx + w / 2, -t / 2, t / 2, t * 0.45, 4), 0.0012, 0.0024, coll, "nickel",
                       r=0.0002, seg=1, holes=[rect(cx - w / 2 + 0.0008, cx + w / 2 - 0.0008, -t / 2 + 0.0008, t / 2 - 0.0008,
                                                    t * 0.28, 4)], M4=M4))
        ob.append(slab("u_slot", rect(cx - w / 2 + 0.0007, cx + w / 2 - 0.0007, -t / 2 + 0.0007, t / 2 - 0.0007), 0.0012,
                       0.00205, coll, "gap", r=0.0001, seg=1, M4=M4))
    return ob


def lower_panel_y(h):
    """Face of the dark side panel: vertical below the ledge, following the lining near the floor."""
    a, b, k = FASCIA_Y + 0.004, P.LINER.halfwidth_at_z(P.cx(5.0), F + max(h, 0.0)) - 0.011, 0.02
    t = max(k - abs(a - b), 0) / k
    return min(a, b) - t * t * k / 4


def ledges(side, coll):
    """Side ledge with fascia, light line and dark lower panel, in modules split beside the over-wing hatches."""
    x0, x1 = P.cx(P.BULKHEAD_FWD[1]) + 0.001, P.cx(P.CREDENZA[0]) - 0.001
    if side > 0:
        runs = [(x0, P.cx(P.DIVAN[0]) - 0.001), (P.cx(P.DIVAN[1]) + 0.001, x1)]
    else:
        cuts = [x0 - JOINT, *HATCH_X, x1 + JOINT]
        runs = [(p + JOINT, q - JOINT) for p, q in zip(cuts, cuts[1:])]
    seats = [(P.cx(c), f) for c, f, s in P.SEATS if s == side]
    lids = [(P.cx(a), P.cx(b)) for a, b, s in P.TABLES if s == side]
    yw = WALL_Y + 0.003
    out = []
    for n, (a, b) in enumerate(runs):
        ob, holes = [], []
        for c, f in seats:
            if a < c < b:
                cup = (c + f * 0.345, NOSE_Y + 0.078)
                holes.append(circle(*cup, 0.0374))
                ob.append(cup_holder(*cup, LEDGE_H, coll))
                ob += controls(c + f * 0.19, NOSE_Y + 0.072, LEDGE_H, coll) + usb(c + f * 0.075, NOSE_Y + 0.072, LEDGE_H, coll)
        for l0, l1 in lids:
            xm, u0, u1 = (l0 + l1) / 2, max(l0 + 0.03, a + 0.006), min(l1 - 0.03, b - 0.006)
            if u1 - u0 < 0.05:
                continue
            lid = rect(u0, u1, NOSE_Y + 0.054, NOSE_Y + 0.134, 0.006, 3)
            holes.append(lid)
            ob.append(slab("l_lid", g.offset_loop(lid, -0.0013), LEDGE_H - 0.014, LEDGE_H - 0.0002, coll, "oak_greige",
                           r=0.0012, seg=2, M4=on_top(0)))
            ob.append(box("l_well", (u0 - 0.004, u1 + 0.004), (NOSE_Y + 0.045, NOSE_Y + 0.14), (F + LEDGE_H - 0.034, F + LEDGE_H - 0.016),
                          coll, "gap", r=0.001, seg=1))
            if a < xm < b:
                ob.append(slab("l_pull", rect(xm - 0.05, xm + 0.05, NOSE_Y + 0.062, NOSE_Y + 0.074, 0.0055), LEDGE_H - 0.004,
                               LEDGE_H + 0.0022, coll, "plastic_black", r=0.001, seg=2, M4=on_top(0)))
        # beside the divan everything below the top runs on behind the end table, so no slot opens there
        a2, b2 = (a - (0.06 if n else 0), b + (0 if n else 0.06)) if side > 0 else (a, b)
        # nose rounded on the inboard edge only
        ob.append(slab("l_top", rect(a, b, NOSE_Y, yw), LEDGE_H - LEDGE_T, LEDGE_H, coll, "oak_greige", r=0.012, seg=6,
                       holes=holes, mask=lambda x, y: (0, 1 if y < 1.1 else 0), M4=on_top(0)))
        ob.append(slab("l_fascia", rect(a2, b2, 0.505, LEDGE_H - LEDGE_T + 0.0005), -0.016, 0.0, coll, "oak_greige", r=0.002,
                       seg=2, mask=lambda x, y: (0, 1), M4=facing_aisle(FASCIA_Y)))
        ob.append(box("l_line", (a2, b2), (FASCIA_Y + 0.004, FASCIA_Y + 0.012), (F + 0.498, F + 0.5035), coll, "led_warm",
                      r=0.0005, seg=1))
        cuts = [a2] + [q for l0, l1 in lids for q in (l0, l1) if a + 0.05 < q < b - 0.05] + [b2]
        hs = [0.0, 0.03, 0.06, 0.09, 0.115, 0.14, 0.165, 0.19, 0.22, 0.26, 0.4955]
        for p, q in zip(cuts, cuts[1:]):
            sec = [(lower_panel_y(h), F + h) for h in hs] + [(lower_panel_y(h) + 0.007, F + h) for h in reversed(hs)]
            ob.append(g.loft("l_low", [[(x, *s) for s in sec] for x in (p + JOINT, q - JOINT)], coll, M.mat("charcoal_panel")))
            if p > a2:  # dark strip behind the joints, so that the pale lining does not show through
                strip = [(y + dy, z) for (y, z), dy in zip(sec, [0.0075] * len(hs) + [0.0012] * len(hs))]
                ob.append(g.loft("l_strip", [[(x, *s) for s in strip] for x in (p - 0.008, p + 0.008)], coll, M.mat("gap")))
        for l0, l1 in lids:
            if a < (l0 + l1) / 2 < b:
                ob.append(grille((l0 + l1) / 2, min(0.36, l1 - l0 - 0.10, b - a - 0.06), 0.335, coll))
        for c, f in seats:
            if a < c < b:
                ob.append(grille(c + f * 0.36, 0.09, 0.335, coll))
        out.append(join(f"furniture_ledge_{n + 1}", ob))
    if side > 0:
        # the ledge goes on behind the end tables and, narrower, behind the divan back
        a, b = P.cx(P.DIVAN[0]), P.cx(P.DIVAN[1])
        c, d, far = a + 0.3612, b - 0.3612, 1.082
        cuts = [a, *HATCH_X, b]
        for k, (p, q) in enumerate(zip(cuts, cuts[1:])):
            p, q = p + JOINT, q - JOINT
            edge_y = lambda x: far if c < x < d else BACK_Y  # noqa: E731
            near = [(p, edge_y(p))] + [(c, BACK_Y), (c, far)] * (p < c < q) + [(d, far), (d, BACK_Y)] * (p < d < q) + [(q, edge_y(q))]
            out.append(slab(f"furniture_ledge_{len(runs) + 1 + k}", near + [(q, yw), (p, yw)], LEDGE_H - 0.02, LEDGE_H, coll, "oak_greige",
                            r=0.0012, seg=2, mask=lambda x, y: (0, 1 if y < 1.1 else 0), M4=on_top(0)))
    return to_side(out, side)


def grille(x, w, h, coll):
    """Return-air grille: frame, dark back plate and slanted slats."""
    M4 = facing_aisle(FASCIA_Y + 0.004)
    hh = 0.034
    ob = [slab("r_frame", rect(x - w / 2, x + w / 2, h - hh, h + hh, 0.006), -0.002, 0.004, coll, "plastic_black", r=0.001,
               seg=2, holes=[rect(x - w / 2 + 0.006, x + w / 2 - 0.006, h - hh + 0.006, h + hh - 0.006, 0.002, 2)], M4=M4),
          slab("r_back", rect(x - w / 2 + 0.005, x + w / 2 - 0.005, h - hh + 0.005, h + hh - 0.005), 0.0004, 0.0009, coll,
               "gap", r=0.0001, seg=1, M4=M4)]
    for i in range(7):
        q = h - 0.0235 + 0.00785 * i
        s = g.rbox("r_slat", (0, 0, 0), (w - 0.0118, 0.0042, 0.0011), coll, M.mat("plastic_grey"), r=0.0003, seg=1, rot=(38, 0, 0))
        ob.append(put(s, M4 @ Matrix.Translation((x, q, 0.0023))))
    return ob


# ---------------------------------------------------------------- tables
def fold_table(name, x0, x1, side, coll):
    """Two-leaf table deployed from the side ledge."""
    ya = P.SEAT_Y - P.SEAT_W / 2 + 0.055
    yb = NOSE_Y + 0.040
    ym, xm = (ya + yb) / 2, (x0 + x1) / 2
    h0, h1 = TABLE_H - TABLE_T, TABLE_H
    ob = []
    R = 0.045
    for a, b, rr in ((ya, ym - 0.0008, (R, R, 0.002, 0.002)), (ym + 0.0008, yb, (0.002, 0.002, 0.018, 0.018))):
        lp = rect(x0, x1, a, b, rr, 24)
        inner, cut = (rect(x0 + q, x1 - q, a + q, b - q, tuple(max(c - q, 0.0015) for c in rr), 24) for q in (0.0074, 0.007))
        ob.append(slab("t_leaf", inner, h0 + 0.0004, h1, coll, "oak_greige", r=0.0006, seg=1, M4=on_top(0)))
        ob.append(slab("t_band", lp, h0, h1, coll, "oak_band", r=0.0035, holes=[cut], M4=on_top(0)))
    for s in (-1, 1):
        xh = xm + s * (x1 - x0) * 0.32
        ob.append(slab("t_hinge", rect(xh - 0.022, xh + 0.022, ym - 0.009, ym + 0.009, 0.004), h1 - 0.003, h1 + 0.0007, coll,
                       "nickel", r=0.0004, seg=1, M4=on_top(0)))
        ob.append(box("t_post", (xh - 0.016, xh + 0.016), (NOSE_Y + 0.018, NOSE_Y + 0.036), (F + LEDGE_H - 0.004, F + h0 + 0.001),
                      coll, "aluminium", r=0.004))
        ob.append(box("t_foot", (xh - 0.024, xh + 0.024), (NOSE_Y + 0.013, NOSE_Y + 0.041), (F + LEDGE_H - 0.002, F + LEDGE_H + 0.004),
                      coll, "aluminium", r=0.0018))
    # curved support arm from the ledge fascia to the underside of the outer leaf
    y1 = FASCIA_Y
    arm = [(y1 + 0.003, 0.508), (y1 + 0.003, 0.574), (y1 - 0.030, 0.580), (y1 - 0.060, 0.622), (y1 - 0.115, 0.6665),
           (ya + 0.10, 0.6665), (ya + 0.10, 0.656), (y1 - 0.15, 0.638), (y1 - 0.095, 0.588), (y1 - 0.062, 0.532)]
    arm = g.rounded_poly([(y, F + h) for y, h in arm], (0, 0, 0.016, 0.05, 0.04, 0.001, 0.004, 0.06, 0.05, 0.03), 7)
    ob.append(g.prism("t_arm", arm, "YZ", xm - 0.017, xm + 0.017, coll, M.mat("aluminium"), bevel=0.003, seg=2))
    ob.append(box("t_housing", (xm - 0.05, xm + 0.05), (y1 - 0.007, y1 + 0.002), (F + 0.509, F + 0.579), coll, "steel_dark", r=0.003))
    ob.append(box("t_plate", (xm - 0.10, xm + 0.10), (ya + 0.07, ym - 0.012), (F + 0.666, F + h0 + 0.0006), coll, "steel_dark", r=0.002))
    ob.append(box("t_plate2", (xm - 0.10, xm + 0.10), (ym + 0.012, y1 - 0.09), (F + 0.666, F + h0 + 0.0006), coll, "steel_dark", r=0.002))
    return to_side([join(name, ob)], side)[0]


# ---------------------------------------------------------------- credenza
def credenza(side, coll):
    x0, x1 = P.cx(P.CREDENZA[0]), P.cx(P.CREDENZA[1])
    top, ct = 0.86, 0.028
    yi = 0.475
    wall = lambda h: P.LINER.halfwidth_at_z((x0 + x1) / 2, F + h) + 0.001  # noqa: E731
    hs = [0.09, 0.13, 0.18, 0.25, 0.35, 0.45, 0.6, 0.72, top - ct + 0.0005]
    prof = [(yi, F + hs[-1]), (yi, F + 0.09)] + [(wall(h), F + h) for h in hs]
    ob = [flatten(g.prism("z_body", prof, "YZ", x0 + 0.001, x1 - 0.001, coll, M.mat("oak_greige"), bevel=0.0015))]
    ob.append(box("z_plinth", (x0 + 0.012, x1 - 0.002), (yi + 0.035, 0.90), (F, F + 0.092), coll, "charcoal_panel"))
    yw = wall(top) + 0.001
    ob.append(slab("z_top", rect(x0 - 0.0005, x1 - 0.001, yi - 0.022, yw, (0.010, 0, 0, 0), 5), top - ct, top, coll, "marble_white",
                   r=0.005, seg=4, mask=lambda x, y: (1 if x < x0 + 0.1 else 0, 1 if y < 1 else 0), M4=on_top(0)))
    xm = (x0 + x1) / 2
    for a, b in ((x0 + 0.004, xm - 0.0012), (xm + 0.0012, x1 - 0.004)):
        for h0, h1 in ((0.095, 0.340), (0.343, 0.588), (0.591, top - ct - 0.006)):
            ob += front("z_drawer", a, b, h0, h1, yi - 0.0005, coll, pull=0.11)
    unit = to_side([join("furniture_credenza", ob)], side)[0]
    return unit


# ---------------------------------------------------------------- props (origin on the supporting surface)
def cup_and_saucer(name, coll):
    ob = [g.revolve("q_saucer", [(0.0, 0.0), (0.0, 0.028), (0.003, 0.034), (0.0105, 0.071), (0.0125, 0.0735), (0.0135, 0.0725),
                                 (0.006, 0.036), (0.0045, 0.026), (0.0045, 0.0)], coll, M.mat("ceramic"), axis="Z", seg=112, angle=50),
          g.revolve("q_cup", [(0.005, 0.0), (0.005, 0.020), (0.008, 0.0225), (0.013, 0.026), (0.030, 0.0375), (0.050, 0.0425),
                              (0.0625, 0.0435), (0.0632, 0.0427), (0.0625, 0.0417), (0.050, 0.0405), (0.030, 0.0355), (0.013, 0.022),
                              (0.010, 0.0)], coll, M.mat("ceramic"), axis="Z", seg=112, angle=50),
          g.revolve("q_coffee", [(0.0535, 0.0), (0.0535, 0.0405), (0.050, 0.0403), (0.050, 0.0)], coll, M.mat("coffee"), axis="Z", seg=96)]
    loop = spline([(0.0405, 0, 0.0530), (0.0540, 0, 0.0555), (0.0625, 0, 0.0460), (0.0570, 0, 0.0300), (0.0440, 0, 0.0215),
                   (0.0300, 0, 0.0205)], 30)
    ob.append(g.tube("q_handle", loop.tolist(), 0.0027, coll, M.mat("ceramic"), seg=12))
    spoon = [(-0.062, -0.030, 0.0125), (-0.03, -0.047, 0.0118), (0.012, -0.056, 0.0115), (0.055, -0.058, 0.0150)]
    ob.append(ribbon("q_spoon", spline(spoon, 24), np.tile([0, 0, 1.0], (24, 1)), 0.005, 0.0013, coll, "nickel"))
    ob.append(g.cushion("q_bowl", (-0.068, -0.026, 0.0128), (0.034, 0.021, 0.0045), coll, M.mat("nickel"), n=1.05, puff=0, rot=(0, 0, 152), seg=(14, 12, 6)))
    return join(name, ob)


def tumbler(name, coll):
    ob = [g.revolve("g_glass", [(0.0, 0.0), (0.0, 0.028), (0.002, 0.0305), (0.09, 0.0365), (0.091, 0.0358), (0.0905, 0.0350),
                                (0.014, 0.0288), (0.011, 0.0255), (0.0105, 0.0)], coll, M.mat("glass_clear"), axis="Z", seg=96, angle=50)]
    return join(name, ob)


def tablet(name, coll):
    ob = [box("i_body", (-0.0875, 0.0875), (-0.124, 0.124), (0.0, 0.0064), coll, "aluminium", r=0.0028),
          slab("i_glass", rect(-0.0855, 0.0855, -0.122, 0.122, 0.010), 0.0058, 0.0068, coll, "screen_off", r=0.0003, seg=1)]
    return join(name, ob)


def napkin(name, coll):
    """Linen napkin folded in three: one continuous cloth."""
    w, gap, path = 0.052, 0.0034, []
    for k in range(4):
        s, z = (1 if k % 2 == 0 else -1), 0.0012 + gap * k
        path += [(-s * (w - 0.004 * (k == 0) - 0.0006 * k) * (1 - 2 * q), z + 0.0004 * math.sin(3 * q + k)) for q in np.linspace(0, 1, 16)]
        if k < 3:
            path += [(s * (w - 0.0006 * k + gap / 2 * math.sin(a)), z + gap / 2 * (1 - math.cos(a))) for a in np.linspace(0.5, 2.64, 5)]
    p = np.array([(x, 0.0, z) for x, z in path])
    t = np.gradient(p, axis=0)
    n = np.stack([-t[:, 2], 0 * t[:, 0], t[:, 0]], -1)
    n /= np.linalg.norm(n, axis=1, keepdims=True)
    cloth = ribbon("n_cloth", p, n, 0.20, 0.0021, coll, "linen")
    hem = [stitches("n_hem", np.array([(x, y, p[-1, 2] + 0.0011) for x in np.linspace(-w + 0.006, w - 0.008, 40)]),
                    np.tile([0, 0, 1.0], (40, 1)), coll, "paper", 0.004, 0.0026, 0.0004) for y in (-0.094, 0.094)]
    return join(name, [cloth] + hem)


def tray(name, coll):
    lp = rect(-0.075, 0.075, -0.13, 0.13, 0.030, 8)
    ob = [slab("y_floor", g.offset_loop(lp, -0.004), 0.0, 0.006, coll, "leather_dove", r=0.0008, seg=1),
          slab("y_rim", lp, 0.0, 0.017, coll, "oak_band", r=0.0022, holes=[g.offset_loop(lp, -0.0065)])]
    return join(name, ob)


def books(name, coll):
    ob, z = [], 0.0
    for w, d, t, mat, rot in ((0.21, 0.27, 0.026, "cover_blue", 0), (0.195, 0.25, 0.021, "cover_sand", 5), (0.165, 0.215, 0.018, "linen", -7)):
        R = Matrix.Translation((0, 0, z)) @ Matrix.Rotation(math.radians(rot), 4, "Z")
        ob.append(put(box("k_pages", (-w / 2 + 0.004, w / 2 - 0.005), (-d / 2 + 0.004, d / 2 - 0.004), (0.002, t - 0.002), coll, "paper", r=0.001, seg=1), R))
        for q in (0.0, t - 0.0026):
            ob.append(put(box("k_cover", (-w / 2, w / 2), (-d / 2, d / 2), (q, q + 0.0026), coll, mat, r=0.0009, seg=2), R))
        ob.append(put(box("k_spine", (-w / 2 - 0.0008, -w / 2 + 0.0022), (-d / 2, d / 2), (0.0004, t - 0.0004), coll, mat, r=0.0011, seg=2), R))
        z += t + 0.0003
    return join(name, ob)


def vase(name, coll):
    prof = [(0.0, 0.0), (0.0, 0.034), (0.004, 0.039), (0.035, 0.056), (0.075, 0.060), (0.115, 0.046), (0.150, 0.0225), (0.178, 0.0175),
            (0.198, 0.0215), (0.2, 0.0205), (0.198, 0.0190), (0.178, 0.0150), (0.150, 0.0195), (0.115, 0.043), (0.05, 0.050), (0.02, 0.0)]
    a = g.Pchip(range(10), [p[0] for p in prof[:10]])
    r = g.Pchip(range(10), [p[1] for p in prof[:10]])
    fine = [(0.0, 0.0)] + [(a(q), r(q)) for q in np.linspace(1, 9, 50)] + prof[10:]
    ob = [g.revolve("v_body", fine, coll, M.mat("ceramic"), axis="Z", seg=56, angle=50)]
    for i in range(7):
        az, lean, L = 2.4 * i, 0.05 + 0.022 * (i % 4), 0.12 + 0.020 * ((i * 3) % 5)
        dx, dy = math.cos(az) * lean, math.sin(az) * lean
        pts = spline([(0, 0, 0.03), (dx * 0.04, dy * 0.04, 0.185), (dx * 0.45, dy * 0.45, 0.19 + L * 0.5), (dx * 1.25, dy * 1.25, 0.185 + L)], 22)
        ob.append(g.tube("v_stem", pts.tolist(), [0.0014 - 0.0006 * k / 21 for k in range(22)], coll, M.mat("dried_stem"), seg=6))
        for k in range(9, 22):
            sgn = 1 if k % 2 else -1
            t = Vector(pts[min(k + 1, 21)] - pts[k - 1]).normalized()
            q = t.cross(Vector((math.cos(az + k), math.sin(az + k), 0.2))).normalized() * sgn
            c = Vector(pts[k]) + q * 0.006 + t * 0.004
            R = (t * 0.8 + q * 0.6).to_track_quat("X", "Z").to_matrix()
            ob.append(g.cushion("v_bud", c, (0.017, 0.0065, 0.0055), coll, M.mat("dried_stem"), n=1.4, rot=R, seg=(6, 5, 4)))
    return join(name, ob)


def lamp(name, coll):
    ob = [g.revolve("j_base", [(0.0, 0.0), (0.0, 0.052), (0.002, 0.054), (0.012, 0.054), (0.015, 0.051), (0.0155, 0.012), (0.020, 0.0065),
                               (0.165, 0.0055), (0.165, 0.0)], coll, M.mat("nickel"), axis="Z", seg=56),
          g.revolve("j_shade", [(0.135, 0.075), (0.262, 0.055), (0.2622, 0.0535), (0.260, 0.0533), (0.1365, 0.0732), (0.1352, 0.0735)], coll,
                    M.mat("shade_glow"), axis="Z", seg=64, closed=True),
          g.revolve("j_cap", [(0.250, 0.0), (0.250, 0.0545), (0.2535, 0.0540), (0.2535, 0.0)], coll, M.mat("linen"), axis="Z", seg=48)]
    return join(name, ob)


def props(coll):
    tz = F + TABLE_H + 0.0009   # clears the hinge plates
    tab = [(P.cx((a + b) / 2), s) for a, b, s in P.TABLES]

    def at(ob, x, y, z, rot=0.0):
        ob.location, ob.rotation_euler = (x, y, z), (0, 0, math.radians(rot))
        return ob

    x, s = tab[0]
    at(cup_and_saucer("furniture_cup_1", coll), x - 0.20, s * 0.56, tz, 205)
    at(tablet("furniture_tablet_1", coll), x + 0.16, s * 0.61, tz, 97)
    at(napkin("furniture_napkin_1", coll), x - 0.03, s * 0.64, tz, 4)
    x, s = tab[2]
    at(tray("furniture_tray_1", coll), x + 0.12, s * 0.66, tz, 0)
    glass = at(tumbler("furniture_glass_1", coll), x + 0.105, s * 0.72, tz + 0.0062)
    g.instance(glass, "furniture_glass_2", coll, (x + 0.135, s * 0.61, tz + 0.0062), 30)
    g.instance(bpy.data.objects["furniture_napkin_1"], "furniture_napkin_2", coll, (x - 0.13, s * 0.60, tz), -3)

    x = P.cx(sum(P.CREDENZA) / 2)
    cz = F + 0.8606
    at(lamp("furniture_lamp_1", coll), x + 0.13, -0.93, cz)
    at(books("furniture_books_1", coll), x - 0.07, -0.72, cz, 82)
    at(vase("furniture_vase_1", coll), x + 0.06, 0.76, cz)


# ---------------------------------------------------------------- assembly
def build(coll):
    _materials()

    # aisle on the seat's own +Y side, and the mirrored version
    master = {1: seat("furniture_seat_a", coll)}
    master[-1] = g.mirror_y(master[1], "furniture_seat_b")
    master[-1].data.name = "furniture_seat_b"
    cushion = pillow("furniture_pillow_1", 0.36, 0.29, 0.135, coll, "fabric_dark", 2.0)
    pillows = 0
    for i, (d, facing, side) in enumerate(P.SEATS):
        x, y, aisle = P.cx(d), side * P.SEAT_Y, -side * facing
        g.instance(master[aisle], f"furniture_seat_{i + 1}", coll, (x, y, F), 0 if facing > 0 else 180)
        li = bpy.data.lights.new(f"furniture_floorlight_{i + 1}", "POINT")
        li.energy, li.shadow_soft_size, li.color = 0.35, 0.015, (1.0, 0.80, 0.58)
        lo = bpy.data.objects.new(li.name, li)
        lo.location = (x + facing * 0.12, side * (P.SEAT_Y - 0.322), F + 0.05)
        lo.visible_camera = False
        coll.objects.link(lo)
        if i in (1, 4, 7):
            pillows += 1
            o = cushion if pillows == 1 else g.instance(cushion, f"furniture_pillow_{pillows}", coll)
            o.matrix_basis = lean_matrix((x - facing * 0.062, y + 0.01, F + 0.596), (facing, 0, 0), 15, (4, -6, 5)[pillows - 1],
                                         (6, -5, 4)[pillows - 1])
    for m in master.values():
        bpy.data.objects.remove(m)

    divan(coll)
    for side in (-1, 1):
        ledges(side, coll)
        credenza(side, coll)
    for i, (a, b, side) in enumerate(P.TABLES):
        fold_table(f"furniture_table_{i + 1}", P.cx(a), P.cx(b), side, coll)
    props(coll)
