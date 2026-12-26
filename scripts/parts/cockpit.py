"""Symmetry flight deck: everything inside the fuselage forward of params.CABIN_X0."""
import functools
import math

import bmesh
import bpy
import numpy as np
from mathutils import Vector
from mathutils.bvhtree import BVHTree

import g4lib as g
import materials as M
import params as P
from parts import cockpit_screens as S

EYE = (3.10, 0.53, 0.55)
DECK_Z = 0.329                       # glareshield top
CON_Z = -0.06                        # side console top
SEAT_X = 3.24                        # seat reference: hip line
AFT = P.CABIN_X0 - 0.006             # end of the flight deck, just clear of the cabin partition
CAB_X = 3.60                         # front of the cabinets behind the seats
WALL_OFF, ROOF_OFF = 0.080, 0.112    # trim depth below and above the window sill

_CUSTOM = {
    "ck_trim": dict(color=(0.019, 0.020, 0.022), rough=0.62, bump=("noise", 420, 0.05)),
    "ck_console": dict(color=(0.016, 0.017, 0.019), rough=0.5, bump=("noise", 500, 0.04)),
    "ck_plate": dict(color=(0.020, 0.021, 0.024), rough=0.5, bump=("noise", 600, 0.04)),
    "ck_panel": dict(color=(0.018, 0.019, 0.021), rough=0.55, bump=("noise", 600, 0.04)),
    "ck_bezel": dict(color=(0.010, 0.010, 0.012), rough=0.32),
    "ck_shield": dict(color=(0.017, 0.017, 0.019), rough=0.62, bump=("leather", 420, 0.2)),
    "ck_key": dict(color=(0.024, 0.025, 0.028), rough=0.42),
    "ck_legend": dict(color=(0.86, 0.88, 0.9), rough=0.6, emit=0.35),
    "ck_stitch": dict(color=(0.36, 0.36, 0.37), rough=0.8),
    "ck_red": dict(color=(0.55, 0.012, 0.01), rough=0.35),
    "ck_yellow": dict(color=(0.75, 0.48, 0.02), rough=0.4),
    "ck_lit_green": dict(color=(0.08, 0.85, 0.2), rough=0.3, emit=1.6),
    "ck_lit_white": dict(color=(0.95, 0.96, 1.0), rough=0.3, emit=1.2),
    "ck_dome": dict(color=(1.0, 0.95, 0.88), rough=0.4, emit=2.2),
    "ck_lens_red": dict(color=(0.16, 0.01, 0.01), rough=0.12),
    "ck_lens_amber": dict(color=(0.22, 0.1, 0.01), rough=0.12),
    "ck_silver": dict(color=(0.62, 0.63, 0.65), rough=0.28, metal=1.0),
    "ck_hole": dict(color=(0.0012, 0.0012, 0.0013), rough=1.0),
    "ck_brushed": dict(color=(0.66, 0.67, 0.69), rough=0.34, metal=1.0),
    "ck_seat": dict(color=(0.020, 0.020, 0.022), rough=0.44, bump=("leather", 640, 0.10)),
    "ck_web": dict(color=(0.13, 0.135, 0.145), rough=0.85, bump=("weave", 900, 0.2)),
    "ck_cabinet": dict(color=(0.40, 0.385, 0.36), rough=0.55, bump=("noise", 500, 0.04)),
    "ck_smoke": dict(color=(0.32, 0.34, 0.36), rough=0.04, alpha_glass=0.35),
    "ck_combiner": dict(color=(0.86, 0.95, 0.88), rough=0.01, alpha_glass=0.07),
}


def _mat(name):
    if name not in _CUSTOM:
        return M.mat(name)
    new = name not in bpy.data.materials
    m = M.custom(name, **_CUSTOM[name])
    if new and name == "ck_brushed":  # fine scratches athwartships
        nt = m.node_tree
        co, mp, no, bp = (nt.nodes.new("ShaderNode" + k) for k in ("TexCoord", "Mapping", "TexNoise", "Bump"))
        mp.inputs["Scale"].default_value = (1500, 18, 1500)
        no.inputs["Scale"].default_value = 1.0
        bp.inputs["Strength"].default_value, bp.inputs["Distance"].default_value = 0.035, 0.001
        for a, b in ((co.outputs["Object"], mp.inputs["Vector"]), (mp.outputs[0], no.inputs["Vector"]),
                     (no.outputs[0], bp.inputs["Height"]), (bp.outputs[0],
                                                            nt.nodes["Principled BSDF"].inputs["Normal"])):
            nt.links.new(a, b)
    return m


# ---------------------------------------------------------------- trim surface
class _Trim(g.Surface):
    """Inside face of the lining: the fuselage skin moved inboard, thinner below the window sill."""

    def __init__(self):
        super().__init__(self._pos)

    @staticmethod
    def depth(u, v):
        z = P.FUS.fn(u, v)[2]
        return g.lerp(WALL_OFF, ROOF_OFF, max(g.smoothstep(P.GLZ_Z0 - 0.18, P.GLZ_Z0 - 0.06, z),
                                               g.smoothstep(3.30, 3.62, u)))

    def _pos(self, u, v):
        p = P.FUS.pt(u, v, -self.depth(u, v))
        p.x = g.lerp(p.x, u, g.smoothstep(3.50, 3.85, u))  # square end at the cabin partition
        return p

    def nrm(self, u, v, e=1e-3):
        return P.FUS.nrm(u, v)


TRIM = _Trim()


@functools.lru_cache(None)
def _trim_uv(x, y=None, z=None):
    """(u, v) on the starboard trim at x and either y (roof) or z (side wall)."""
    k, q = (1, y) if z is None else (2, z)
    u = x
    v = P.FUS.v(math.degrees(math.asin(min(0.95, abs(y) / 1.1)))) if z is None else P.FUS.uv_at_z(x, z, 1)[1]
    for _ in range(7):
        p, a, b = TRIM.pt(u, v), TRIM.pt(u + 1e-3, v), TRIM.pt(u, v + 1e-3)
        j = np.array([[a.x - p.x, b.x - p.x], [a[k] - p[k], b[k] - p[k]]]) * 1e3
        d = np.linalg.solve(j, [x - p.x, q - p[k]])
        u, v = u + max(-0.15, min(0.15, d[0])), v + max(-0.15, min(0.15, d[1]))
    return u, v


def wall(x, z):
    """Half width of the lining at (x, z)."""
    return TRIM.pt(*_trim_uv(round(x, 4), z=round(z, 4))).y


def roof(x, y):
    """Height of the lining at (x, y)."""
    return TRIM.pt(*_trim_uv(round(x, 4), y=round(abs(y), 4))).z


# ---------------------------------------------------------------- frames and mesh collector
class Frame:
    """Local axes: a to the reader's right, b up on the face, n out of the face (a x b)."""

    def __init__(self, o, a, b):
        a, b = np.array(a, float), np.array(b, float)
        a /= np.linalg.norm(a)
        n = np.cross(a, b)
        n /= np.linalg.norm(n)
        self.o, self.m = np.array(o, float), np.array([a, np.cross(n, a), n])

    def __call__(self, pts):
        return self.o + np.atleast_2d(np.asarray(pts, float)) @ self.m

    def at(self, u=0.0, v=0.0, w=0.0, rot=0.0, tilt=0.0, yaw=0.0):
        """Moved frame; rot about n, tilt leans the top backwards, yaw turns the face to the right."""
        f = Frame.__new__(Frame)
        f.o = self((u, v, w))[0]
        m = self.m
        for ang, ax in ((yaw, 1), (tilt, 0), (rot, 2)):
            c, s = math.cos(math.radians(ang)), math.sin(math.radians(ang))
            m = np.array({0: [(1, 0, 0), (0, c, -s), (0, s, c)], 1: [(c, 0, -s), (0, 1, 0), (s, 0, c)],
                          2: [(c, s, 0), (-s, c, 0), (0, 0, 1)]}[ax]) @ m
        f.m = m
        return f


WORLD = Frame((0, 0, 0), (1, 0, 0), (0, 1, 0))


def deck_frame(x, y, z):
    """Horizontal surface read by somebody who looks forward."""
    return Frame((x, y, z), (0, 1, 0), (-1, 0, 0))


def wall_frame(x, s, y=None, z=None):
    """Frame on the lining, facing inboard. s is the side."""
    u, v = _trim_uv(round(x, 4), y=y, z=z)
    n = -TRIM.nrm(u, s * v)
    up = Vector((0, 0, 1)) if abs(n.z) < 0.93 else Vector((1, 0, 0))
    b = (up - n * up.dot(n)).normalized()
    return Frame(TRIM.pt(u, s * v), b.cross(n), b)


class Geo:
    """Collects many small primitives into one mesh object."""

    def __init__(self):
        self.v, self.f, self.mi, self.mats, self.n, self.open = [], [], [], [], 0, []

    def add(self, pts, faces, mat, closed=True):
        """mat: a name, or one name per face. closed=False keeps the given winding."""
        names = [mat] * len(faces) if isinstance(mat, str) else mat
        for k in names:
            if k not in self.mats:
                self.mats.append(k)
        self.v.append(np.asarray(pts, float))
        self.f += [tuple(i + self.n for i in f) for f in faces]
        self.mi += [self.mats.index(k) for k in names]
        self.open += [not closed] * len(faces)
        self.n += len(pts)

    def finish(self, name, coll, angle=35):
        me = bpy.data.meshes.new(name)
        me.from_pydata(np.concatenate(self.v).tolist(), [], self.f)
        me.polygons.foreach_set("material_index", self.mi)
        me.update()
        bm = bmesh.new()
        bm.from_mesh(me)
        bm.faces.ensure_lookup_table()
        bmesh.ops.recalc_face_normals(bm, faces=[f for f, o in zip(bm.faces, self.open) if not o])
        bm.to_mesh(me)
        bm.free()
        me.shade_smooth()
        me.set_sharp_from_angle(angle=math.radians(angle))
        ob = g.add_object(name, me, coll, [_mat(k) for k in self.mats])
        # bake area-weighted normals, so that large faces stay flat next to small bevels
        md = ob.modifiers.new("wn", "WEIGHTED_NORMAL")
        md.keep_sharp, md.weight = True, 60
        dg = bpy.context.evaluated_depsgraph_get()
        ob.data = bpy.data.meshes.new_from_object(ob.evaluated_get(dg), preserve_all_data_layers=True, depsgraph=dg)
        ob.modifiers.remove(md)
        bpy.data.meshes.remove(me)
        ob.data.name = name
        return ob

    # -------- primitives, all in frame coordinates
    def rings(self, fr, rings, mat, caps=(True, True), wrap=False):
        n, m = len(rings[0]), len(rings)
        fs = [(r * n + i, r * n + (i + 1) % n, (r + 1) % m * n + (i + 1) % n, (r + 1) % m * n + i)
              for r in range(m if wrap else m - 1) for i in range(n)]
        if caps[0] and not wrap:
            fs.append(tuple(reversed(range(n))))
        if caps[1] and not wrap:
            fs.append(tuple(range((m - 1) * n, m * n)))
        self.add(fr(np.concatenate([np.asarray(r, float) for r in rings])), fs, mat)

    def plate(self, fr, loop, w0, w1, mat, bev=0.0012, seg=2, both=False):
        """Extruded outline with a rounded front edge (and back edge)."""
        at = lambda d, w: [(*p, w) for p in (g.offset_loop(loop, -d) if d else loop)]  # noqa: E731
        arc = [(bev * (1 - math.cos(math.pi / 2 * k / seg)), bev * (1 - math.sin(math.pi / 2 * k / seg)))
               for k in range(seg + 1)] if bev else [(0, 0)]
        rs = [at(d, w0 + h) for d, h in reversed(arc)] if both else [at(0, w0)]
        rs += [at(d, w1 - h) for d, h in arc]
        self.rings(fr, rs, mat)

    def rect(self, fr, u, v, w, h, w0, w1, mat, r=0.003, bev=0.0012, seg=2, both=False, cs=4):
        self.plate(fr, g.rounded_rect(u, v, w, h, r, cs), w0, w1, mat, bev, seg, both)

    def lathe(self, fr, prof, mat, seg=24, u=0.0, v=0.0, caps=(True, True)):
        """Revolve [(radius, height)] about the normal."""
        t = np.arange(seg) * 2 * math.pi / seg
        self.rings(fr, [np.stack([u + r * np.cos(t), v + r * np.sin(t), np.full(seg, w)], 1) for r, w in prof], mat,
                   caps)

    def tube(self, pts, r, mat, seg=10, fr=WORLD, closed=False):
        p = [Vector(q) for q in pts]
        n, up, rs = len(p), None, []
        rad = r if isinstance(r, (list, tuple)) else [r] * n
        for i in range(n):
            t = ((p[(i + 1) % n] - p[i - 1]) if closed or 0 < i < n - 1 else p[1] - p[0] if i == 0 else p[-1] - p[-2]).normalized()
            if up is None:
                up = Vector((0, 0, 1)) if abs(t.z) < 0.9 else Vector((1, 0, 0))
            s = t.cross(up).normalized()
            up = s.cross(t).normalized()
            rs.append([p[i] + (s * math.cos(q) + up * math.sin(q)) * rad[i]
                       for q in (2 * math.pi * k / seg for k in range(seg))])
        self.rings(fr, rs, mat, wrap=closed)

    def ribbon(self, fr, pts, w, off, mat, closed=False):
        """Flat strip along a 2D polyline."""
        p = [Vector(q) for q in pts]
        n, L, R = len(p), [], []
        for i in range(n):
            a = p[i] - p[i - 1] if i or closed else p[1] - p[0]
            b = p[(i + 1) % n] - p[i] if i < n - 1 or closed else a
            a, b = a.normalized(), b.normalized()
            t = (a + b).normalized() if (a + b).length > 1e-6 else b
            q = Vector((-t.y, t.x)) * (w / 2 / max(0.5, t.dot(b)))
            L.append((*(p[i] + q), off))
            R.append((*(p[i] - q), off))
        self.add(fr(L + R), [(n + i, n + (i + 1) % n, (i + 1) % n, i) for i in range(n if closed else n - 1)], mat,
                 False)

    def text(self, fr, s, u, v, size, mat="ck_legend", align="C", lw=None, off=0.0006):
        """Engraved legend; v is the middle of the capitals."""
        lw, k = lw or size * 0.15, size / 6
        for ch, o in S.layout(s, size, align)[0]:
            for pl in S.strokes(ch)[0]:
                q = [(u + o + a * k, v - size / 2 + b * k) for a, b in pl]
                if len(q) == 2 and (Vector(q[1]) - Vector(q[0])).length < lw:
                    q = [(q[0][0] - lw / 2, q[0][1]), (q[0][0] + lw / 2, q[0][1])]
                loop = q[0] == q[-1]
                self.ribbon(fr, q[:-1] if loop else q, lw, off, mat, loop)

    def drape(self, first, bvh, d, off=0.0005):
        """Lay the parts added since index first on a curved face, looking along d."""
        d = Vector(d)
        for k in range(first, len(self.v)):
            for i, p in enumerate(self.v[k]):
                hit = bvh.ray_cast(Vector(p) - d * 0.02, d)[0]
                if hit:
                    self.v[k][i] = hit - d * off

    def group(self, fr, s, u0, u1, v, size=0.0035, off=0.0006):
        """Legend with a line on both sides, turned down at the ends."""
        w = S.layout(s, size)[1] / 2 + 0.004
        m = (u0 + u1) / 2
        self.text(fr, s, m, v, size, off=off)
        for a, b in ((u0, m - w), (u1, m + w)):
            if abs(b - a) > 0.004 and (b - a) * (m - a) > 0:
                self.ribbon(fr, [(a, v - size * 1.1), (a, v), (b, v)], 0.0006, off, "ck_legend")

    # -------- cockpit hardware
    def screw(self, fr, u, v, w=0.0, r=0.0022):
        self.lathe(fr, [(r, w - 0.001), (r, w + 0.0004), (r * 0.8, w + 0.0008)], "steel_dark", 10, u, v)
        self.ribbon(fr, [(u - r * 0.6, v), (u + r * 0.6, v)], r * 0.3, w + 0.0013, "gap")

    def panel(self, fr, u, v, w, h, mat="ck_plate", th=0.002, screws=True, r=0.003):
        self.rect(fr, u, v, w, h, -0.002, th, mat, r, 0.0008)
        if screws:
            for a in (-1, 1):
                for b in (-1, 1):
                    self.screw(fr, u + a * (w / 2 - 0.006), v + b * (h / 2 - 0.006), th)
        return fr.at(0, 0, th)

    def bezel(self, fr, u, v, W, H, w, h, w1, rec=0.0016, mat="ck_bezel", r=0.006, w0=-0.002):
        """Display frame with a real recess for the glass."""
        o = g.rounded_rect(u, v, W, H, r, 5)
        i = g.rounded_rect(u, v, w, h, 0.0015, 5)
        e = 0.0014
        self.rings(fr, [[(*p, z) for p in lp] for lp, z in (
            (o, w0), (o, w1 - e), (g.offset_loop(o, -e * 0.3), w1 - e * 0.3), (g.offset_loop(o, -e), w1),
            (g.offset_loop(i, 0.0008), w1), (i, w1 - 0.0008), (i, w1 - rec))], mat, (False, False))

    def knob(self, fr, u, v, r, h, mat="ck_key", teeth=30, mark=True, w=0.0, skirt=True, cap=None):
        """Knurled rotary knob with a pointer line."""
        if skirt:
            self.lathe(fr, [(r * 1.22, w), (r * 1.22, w + 0.0012), (r * 1.1, w + 0.0022)], "plastic_black", 28, u, v)
        t = np.arange(teeth * 2) * math.pi / teeth
        q = np.where(np.arange(teeth * 2) % 2, 1.0, 0.93)
        ring = lambda k, z, fl: np.stack([u + r * k * (q if fl else 0.93) * np.cos(t),  # noqa: E731
                                          v + r * k * (q if fl else 0.93) * np.sin(t), np.full(len(t), w + z)], 1)
        self.rings(fr, [ring(1, 0.0012, 1), ring(1, h * 0.86, 1), ring(0.99, h * 0.92, 0), ring(0.88, h, 0)], mat)
        if cap:
            self.lathe(fr, [(r * 0.62, w + h - 0.0004), (r * 0.62, w + h + 0.0005), (r * 0.56, w + h + 0.0009)], cap,
                       24, u, v)
        if mark:
            self.ribbon(fr, [(u, v + r * 0.25), (u, v + r * 0.80)], r * 0.13, w + h + (0.0014 if cap else 0.0005),
                        "ck_legend")

    def toggle(self, fr, u, v, w=0.0, up=True, mat="ck_silver", s=1.0):
        """Bat-handle switch with its hex nut."""
        self.lathe(fr, [(0.0062 * s, w), (0.0062 * s, w + 0.0018 * s)], "steel_dark", 6, u, v)
        self.lathe(fr, [(0.0042 * s, w + 0.0018 * s), (0.0042 * s, w + 0.0044 * s), (0.0034 * s, w + 0.005 * s)],
                   "ck_silver", 14, u, v)
        f = fr.at(u, v, w + 0.0035 * s, tilt=20 if up else -20)
        self.lathe(f, [(0.0014 * s, 0), (0.0017 * s, 0.006 * s), (0.0027 * s, 0.014 * s), (0.0025 * s, 0.0165 * s),
                       (0.0014 * s, 0.018 * s)], mat, 12)

    def button(self, fr, u, v, bw, bh, label="", w=0.0, lit=None, size=0.0026, mat="ck_key"):
        """Push button in a thin frame; lit is the colour of its light bar."""
        self.rect(fr, u, v, bw + 0.003, bh + 0.003, w - 0.001, w + 0.0014, "ck_bezel", 0.0016, 0.0005)
        self.rect(fr, u, v, bw, bh, w, w + 0.0036, mat, 0.0012, 0.0007)
        dv = 0.0
        if lit:
            self.rect(fr, u, v - bh * 0.28, bw * 0.55, bh * 0.14, w + 0.003, w + 0.0041, "ck_lit_" + lit, 0.0002, 0)
            dv = bh * 0.14
        if label:
            self.text(fr, label, u, v + dv, min(size, bw * 0.92 * size / max(S.layout(label, size)[1], 1e-6)),
                      off=w + 0.0041)

    def lamp(self, fr, u, v, r, mat, w=0.0):
        """Round annunciator."""
        self.lathe(fr, [(r * 1.35, w - 0.001), (r * 1.35, w + 0.0016), (r * 1.2, w + 0.0024), (r * 1.02, w + 0.0024),
                        (r * 1.0, w + 0.0012)], "ck_silver", 20, u, v, (False, False))
        self.lathe(fr, [(r, w + 0.0008), (r * 0.96, w + 0.0024), (r * 0.75, w + 0.0036), (r * 0.4, w + 0.0044)], mat,
                   20, u, v)

    def gasper(self, fr, u, v, r=0.017, w=0.0):
        """Eyeball air outlet."""
        self.lathe(fr, [(r * 1.35, w - 0.001), (r * 1.33, w + 0.003), (r * 1.15, w + 0.0045), (r, w + 0.002)],
                   "plastic_black", 28, u, v,
                   (False, False))
        self.lathe(fr, [(r, w), (r * 0.97, w + 0.005), (r * 0.78, w + 0.010), (r * 0.52, w + 0.0125),
                   (r * 0.46, w + 0.0125),
                        (r * 0.42, w + 0.006)], "steel_dark", 28, u, v)
        self.ribbon(fr, [(u - r * 0.4, v), (u + r * 0.4, v)], r * 0.12, w + 0.0085, "ck_silver")


def screen(name, fr, u, v, w, h, image, coll, strength=2.1, uv=(0, 0, 1, 1)):
    """Glass quad that shows an image, upright and readable from the front of the frame."""
    me = bpy.data.meshes.new(name)
    a, b = w / 2 + 0.0002, h / 2 + 0.0002
    me.from_pydata(fr([(u - a, v - b, 0), (u + a, v - b, 0), (u + a, v + b, 0), (u - a, v + b, 0)]).tolist(), [],
                   [(0, 1, 2, 3)])
    lay = me.uv_layers.new(name="UVMap")
    for i, q in enumerate(((uv[0], uv[1]), (uv[2], uv[1]), (uv[2], uv[3]), (uv[0], uv[3]))):
        lay.data[i].uv = q
    me.update()
    mt = M.emissive_image("ck_scr_" + image.name, image, strength)
    b = mt.node_tree.nodes["Principled BSDF"]  # anti-glare coating
    b.inputs["Specular IOR Level"].default_value, b.inputs["Roughness"].default_value = 0.10, 0.25
    return g.add_object(name, me, coll, mt)


def _spline(pts, k=8):
    """Catmull-Rom curve through the points."""
    p = np.asarray(pts, float)
    q = np.vstack([2 * p[0] - p[1], p, 2 * p[-1] - p[-2]])
    out = []
    for i in range(1, len(q) - 2):
        for t in np.arange(k) / k:
            out.append(0.5 * (2 * q[i] + (q[i + 1] - q[i - 1]) * t + (2 * q[i - 1] - 5 * q[i] + 4 * q[i + 1] - q[i + 2]) * t ** 2
                              + (3 * q[i] - q[i - 1] - 3 * q[i + 1] + q[i + 2]) * t ** 3))
    return out + [p[-1]]


# ---------------------------------------------------------------- lining, floor, bulkhead
def _lining(coll):
    fv = P.FUS.v
    # dark zone: posts, sills and everything below; its upper edge follows the glazing
    z1 = P.GLZ_Z1 + 0.075
    edge = [(P._x_at(t, z1), fv(t)) for t in np.linspace(0, P.FUS.th_at_z(AFT, z1, 1), 48)]
    u0, v1 = 1.60, fv(142)  # the loop must not leave the grid, or the patch grows a sheet across the ends
    loop = edge + [(AFT, v1), (u0, v1), (u0, -v1), (AFT, -v1)]
    loop += [(u, -v) for u, v in reversed(edge[1:])]
    grow = 0.045
    # resampled, so that the straight pane edges follow the curved skin
    panes = [(k, s, g.resample(P.pane_loop(k, s), 0.025)) for k in ("front", "side") for s in (-1, 1)]
    holes = [g.offset_loop(lp, grow) for _, _, lp in panes]
    skin = g.patch("cockpit_lining", TRIM, np.linspace(u0, AFT, 52), np.linspace(-v1, v1, 72), coll,
            [_mat("headliner"), _mat("ck_trim")], holes=holes, regions=[(loop, 1)], flip=True,
            keep=lambda u, v: TRIM.fn(u, v)[2] > P.FLOOR_Z - 0.03)
    geo = Geo()
    for k, s, lp in panes:
        rs = []
        # starts flush with the inner end of the outer window reveal
        for o, h in ((0.0004, -0.0455), (-0.0020, -0.0462), (-0.004, -0.0475), (-0.004, -0.0495), (0.0, -0.0535),
                     (0.006, -0.061),
                     (0.014, -0.075), (0.024, -0.088), (0.034, None), (grow, None)):
            q = g.offset_loop(lp, o)
            if h is None:  # land exactly on the lining
                rs.append([TRIM.pt(u, v, 0.0025 if o < grow else 0.0) for u, v in q])
            else:
                rs.append([P.FUS.pt(u, v, max(h, 0.001 - TRIM.depth(u, v))) for u, v in q])
        n, a, b, c = len(lp), rs[-2][0], rs[-2][1], rs[-1][0]
        inward = (b - a).cross(c - a).dot(P.FUS.nrm(*lp[0])) < 0
        fs = [(r * n + i, r * n + (i + 1) % n, (r + 1) * n + (i + 1) % n,
              (r + 1) * n + i) for r in range(len(rs) - 1) for i in range(n)]
        geo.add([p for r in rs for p in r], fs if inward else [f[::-1] for f in fs], "ck_trim", False)
        geo.tube([P.FUS.pt(u, v, -0.0510) for u, v in g.offset_loop(lp, -0.0015)[::2]], 0.0030, "rubber", 6,
                 closed=True)
    reveals = geo.finish("cockpit_window_reveals", coll, 50)

    geo = Geo()
    full = [(u, -v) for u, v in reversed(edge[1:])] + edge
    geo.tube([TRIM.pt(u, v, -0.001) for u, v in full], 0.0035, "ck_bezel", 6)
    bvh = _tree([skin])

    def seam(uvs):
        """Joint line laid on the lining mesh itself, which is a little flatter than the true surface."""
        pts = []
        for u, v in uvs:
            n = TRIM.nrm(u, v)
            hit = bvh.ray_cast(TRIM.pt(u, v, -0.03), n, 0.06)[0]
            if hit:
                pts.append(hit - n * 0.0004)
        geo.tube(pts, 0.0016, "gap", 6)

    # headliner joints
    for x in (3.36, 3.60):
        a = P.FUS.v(P.FUS.th_at_z(x, z1, 1))
        seam([(x, v) for v in np.linspace(-a, a, 90)])
    for s in (-1, 1):  # side wall joint above the console
        seam([(u, s * v) for u, v in (_trim_uv(3.24, z=float(z)) for z in np.linspace(0.30, CON_Z, 40))])
    geo.finish("cockpit_lining_joints", coll)
    return [skin, reveals]


def _outline_yz(x, z0, z1, n=14, inset=0.0):
    zs = np.linspace(z0, z1, n)
    r = [(wall(x, z) - inset, z) for z in zs]
    return r + [(-y, z) for y, z in reversed(r)]


def _structure(coll):
    geo = Geo()
    # floor
    xs = np.linspace(1.76, AFT, 16)
    r = [(x, wall(x, P.FLOOR_Z) + 0.004) for x in xs]
    geo.plate(WORLD, r + [(x, -y) for x, y in reversed(r)], P.FLOOR_Z - 0.02, P.FLOOR_Z, "carpet_dark", 0)
    # forward pressure bulkhead with stiffeners
    yz = Frame((1.775, 0, 0), (0, 1, 0), (0, 0, 1))
    geo.plate(yz, _outline_yz(1.775, P.FLOOR_Z - 0.02, 0.16, 16, -0.004), -0.02, 0, "plastic_grey", 0)
    for y in (-0.52, -0.34, 0.34, 0.52):
        geo.rect(yz, y, -0.32, 0.022, 0.66, -0.002, 0.018, "plastic_grey", 0.003)
    for z in (-0.52, -0.12):
        geo.rect(yz, 0, z, 1.16, 0.026, -0.002, 0.024, "plastic_grey", 0.003)
    # centre tunnel under the panel, foot rests and scuff plates
    geo.rect(yz, 0, -0.365, 0.30, 0.69, 0, 0.535, "ck_console", 0.02, 0.004)
    for s in (-1, 1):
        f = Frame((2.10, s * 0.505, P.FLOOR_Z), (0, 1, 0), (-1, 0, 0.0))
        geo.rect(f, 0, 0, 0.36, 0.42, 0, 0.004, "steel_dark", 0.012, 0.001)
        for i in range(9):
            geo.rect(f, 0, -0.18 + i * 0.045, 0.32, 0.010, 0.0035, 0.0062, "aluminium", 0.004, 0.0008)
    geo.finish("cockpit_floor_bulkhead", coll)
    # under-panel shroud: closes the footwell towards the panel wiring
    geo = Geo()
    rs = []
    for x, z, k in ((2.324, -0.030, 1), (2.24, -0.018, 0.5), (2.05, 0.024, 0), (1.78, 0.11, 0)):
        w = wall(x, z) + 0.004
        bend = lambda y: x + k * 0.46 * max(0.0, abs(y) - BOARD_U)  # noqa: E731, B023, runs along the angled wings
        ys = [-w, -BOARD_U, 0, BOARD_U, w]
        if w < BOARD_U + 0.01:
            ys = [-w, -w * 0.9, 0, w * 0.9, w]
        rs.append([(bend(y), y, z) for y in ys] + [(bend(y), y, z + 0.012) for y in ys[::-1]])
    geo.rings(WORLD, rs, "ck_console")
    for s in (-1, 1):
        for y in (0.30, 0.46, 0.62):
            f = Frame((2.245, s * y, -0.0190), (0, 1, 0), (0.99, 0, -0.14))
            geo.lamp(f, 0, 0, 0.010, "ck_lit_white") if y == 0.46 else geo.screw(f, 0, 0)
    geo.finish("cockpit_footwell_shroud", coll)


# ---------------------------------------------------------------- main panel
LEAN = math.radians(10)
MAIN = Frame((2.30, 0, 0.130), (0, 1, 0), (-math.sin(LEAN), 0, math.cos(LEAN)))
DU_W, DU_H = 0.2864, 0.2148          # 0.358 m diagonal, 4:3
BOARD_U, BOARD_V = 0.618, (-0.165, 0.172)
TC_W, TC_H = 0.0915, 0.1525          # 7 inch touch controller, portrait


def _wing_frame(s):
    a = math.radians(25)
    return Frame(MAIN((s * BOARD_U, 0, 0))[0], (s * math.sin(a), math.cos(a), 0), MAIN.m[1])


def touch_controller(geo, coll, name, fr, u, v, image, th=0.012):
    geo.bezel(fr, u, v, TC_W + 0.015, TC_H + 0.021, TC_W, TC_H, th, 0.0013, r=0.007)
    screen(name, fr.at(0, 0, th - 0.0010), u, v, TC_W, TC_H, image, coll)


def _main_panel(coll, img):
    geo = Geo()
    geo.rect(MAIN, 0, sum(BOARD_V) / 2, 2 * BOARD_U, BOARD_V[1] - BOARD_V[0], -0.03, 0, "ck_panel", 0, 0)
    for i, im in enumerate((img["pfd_l"], img["nav"], img["chart"], img["pfd_r"])):
        u = (i - 1.5) * 0.3045
        geo.bezel(MAIN, u, 0, DU_W + 0.0160, DU_H + 0.0200, DU_W, DU_H, 0.009, 0.0016, r=0.007)
        screen(f"cockpit_display_{i + 1}", MAIN.at(0, 0, 0.0078), u, 0, DU_W, DU_H, im, coll)
    # slim ledge below the displays
    low = -0.1415
    geo.rect(MAIN, 0, low, 2 * BOARD_U - 0.004, 0.043, -0.002, 0.009, "ck_console", 0.004, 0.003, 3)
    f = MAIN.at(0, 0, 0.009)
    for s, lab in ((-1, "L"), (1, "R")):
        geo.text(f, lab, s * 0.4567, low, 0.0070)
    # landing gear handle, down, with three greens
    u0 = 0.1200
    geo.rect(f, u0, low, 0.0150, 0.0375, -0.001, 0.0010, "ck_bezel", 0.006, 0.0004)
    geo.rect(f, u0, low, 0.0085, 0.0315, 0, 0.0016, "gap", 0.004, 0)
    lev = f.at(u0, low + 0.002, -0.002, tilt=-26)
    geo.lathe(lev, [(0.0036, 0), (0.0032, 0.040)], "ck_silver", 14)
    whl = Frame(lev((-0.0065, 0, 0.044))[0], lev.m[1], lev.m[2])
    geo.lathe(whl, [(0.005, 0), (0.0110, 0.0005), (0.0128, 0.003), (0.0128, 0.010), (0.0110, 0.0125), (0.005, 0.013)],
              "plastic_light", 28)
    for u, lab in ((0.152, "L"), (0.168, "N"), (0.184, "R")):
        geo.lamp(f, u, low - 0.001, 0.0042, "ck_lit_green")
        geo.text(f, lab, u, low - 0.0125, 0.0034)
    geo.text(f, "LDG GEAR", 0.168, low + 0.0125, 0.0036)
    # angled outboard wings with the touch controllers; the lower edge drops to the side consoles
    for s in (-1, 1):
        w = _wing_frame(s)
        inner = [tuple(((MAIN((s * BOARD_U, v, 0))[0] - w.o) @ w.m.T)[:2]) for v in np.linspace(*BOARD_V, 7)]

        def edge(q):
            lo, hi = 0.05, 0.35
            for _ in range(24):
                d = (lo + hi) / 2
                x, y, z = w((q[0] + s * d, q[1], 0))[0]
                lo, hi = (d, hi) if abs(y) < wall(x, z) + 0.004 else (lo, d)
            return lo

        drop = lambda d: inner[0][1] - 0.050 * g.smoothstep(0.055, 0.115, d)  # noqa: E731, B023
        out = [(q[0] + s * edge(q), q[1]) for q in inner[1:]]
        end = edge((inner[0][0], drop(1)))
        low_edge = [(inner[0][0] + s * d, drop(d)) for d in np.linspace(end, 0.02, 16)]
        geo.plate(w, inner + out[::-1] + low_edge, -0.02, 0, "ck_panel", 0)
        sd = "L" if s < 0 else "R"
        geo.rect(w, s * 0.070, 0.022, TC_W + 0.030, TC_H + 0.034, -0.002, 0.005, "ck_plate", 0.010, 0.002)
        touch_controller(geo, coll, f"cockpit_touch_outboard_{sd}", w, s * 0.070, 0.022,
                         img["tc_home" if s < 0 else "tc_sys"], 0.015)
        geo.gasper(w, s * 0.156, 0.050, 0.016)
    geo.finish("cockpit_main_panel", coll)


# ---------------------------------------------------------------- glareshield
def _shield_edge(y):
    return 2.395 + 0.06 * g.smoothstep(0.58, 0.80, abs(y))


def _glareshield(coll, img, trim):
    # front edge: where the deck meets the lining and the window reveals, taken wide at the centre post
    bvh, ys = _tree(trim), np.linspace(0, 0.9, 181)
    hits = [bvh.ray_cast(Vector((2.7, y, DECK_Z)), Vector((-1, 0, 0)))[0] for y in ys]
    xs = np.array([h.x if h else 2.7 for h in hits])
    xs = np.array([xs[abs(ys - y) < (0.021 if y < 0.15 else 0.003)].min() for y in ys])
    front = lambda y: float(np.interp(abs(y), ys, xs))  # noqa: E731
    ye = 0.5
    while front(ye + 0.002) < _shield_edge(ye + 0.002) - 0.004 and ye < 0.95:
        ye += 0.002
    top = lambda y, t: DECK_Z + 0.006 * math.sin(math.pi * min(1, t * 1.1)) - 0.004 * t  # noqa: E731
    geo, rs = Geo(), []
    r = 0.018
    for y in np.concatenate([[-ye], np.linspace(-ye + 0.004, ye - 0.004, 81), [ye]]):
        a, f = _shield_edge(y), front(y) - 0.010
        sec = [(f + (a - r - f) * t, top(y, t)) for t in np.linspace(0, 1, 9)]
        zc = sec[-1][1] - r
        sec += [(a - r + r * math.sin(q), zc + r * math.cos(q)) for q in np.linspace(0, math.pi, 11)[1:]]
        b = min(2.262, a - r - 0.01) if f < 2.24 else max(f, min(2.262, a - r - 0.01))
        sec += [(b, zc - r), (max(f, b - 0.02), zc - r + 0.004)]
        rs.append([(x, y, z) for x, z in sec])
    geo.rings(WORLD, rs, "ck_shield")
    # stitched seams along the lip, outboard of the pod, and across the cover
    lim = ye - 0.03

    def lip(d, s):
        def path(t):
            y = s * g.lerp(0.405, lim, t)
            a, f = _shield_edge(y) - d, front(y) - 0.010
            return Vector((a, y, top(y, max(0, (a - f) / max(_shield_edge(y) - r - f, 0.01))) + 0.0004))
        return path

    def cross(y):
        def path(t):
            f, a = front(y) + 0.004, _shield_edge(y) - 0.042
            x = f + (a - f) * t
            return Vector((x, y, top(y, (x - f + 0.014) / (_shield_edge(y) - r - f + 0.014)) + 0.0004))
        return path

    for s in (-1, 1):
        _stitches(geo, lip(0.030, s), 48)
        _stitches(geo, lip(0.040, s), 48)
        geo.tube([lip(0.035, s)(t) - Vector((0, 0, 0.0008)) for t in np.linspace(0, 1, 40)], 0.0014, "gap", 6)
        for d in (-0.005, 0.005):
            _stitches(geo, cross(s * 0.56 + d), 22)
        geo.tube([cross(s * 0.56)(t) - Vector((0, 0, 0.0008)) for t in np.linspace(0, 1, 12)], 0.0014, "gap", 6)
        # defog slot at the foot of the windshield
        path = [Vector((front(y) + 0.045, y, DECK_Z + 0.0065)) for y in np.linspace(s * 0.07, s * 0.46, 16)]
        geo.tube([p - Vector((0, 0, 0.002)) for p in path], 0.0062, "ck_bezel", 8)
        geo.tube([p + Vector((0, 0, 0.0032)) for p in path], 0.0022, "gap", 6)
    geo.finish("cockpit_glareshield", coll)
    _pod(coll, img)


def _stitches(geo, path, n, up=(0, 0, 0.0005), fr=None):
    """Thread along path(t), t from 0 to 1, in n stitches."""
    for i in range(n):
        t = (i + 0.5) / n
        p, q = path(t - 0.27 / n), path(t + 0.27 / n)
        geo.tube([p, (p + q) / 2 + Vector(up), q], [0.0004, 0.0006, 0.0004], "ck_stitch", 5, fr or WORLD)


def _pod(coll, img):
    """Hooded glareshield pod: standby displays outboard, guidance panel between them."""
    geo = Geo()
    f = Frame((2.392, 0, 0.3675), (0, 1, 0), (-math.sin(math.radians(18)), 0, math.cos(math.radians(18))))
    lp = g.resample(g.rounded_rect(0, 0, 0.800, 0.165, 0.072, 12), 0.02)
    hood = lambda v: g.lerp(0.010, 0.042, g.smoothstep(-0.055, 0.0825, v))  # noqa: E731
    rs = [[(u * a, v * b + c, w) for u, v in lp] for w, a, b,
          c in ((-0.235, 0.92, 0.50, -0.030), (-0.17, 0.965, 0.70, -0.012),
                                                                    (-0.09, 0.992, 0.90, 0.004), (-0.03, 1, 1, 0))]
    for d, k in ((0, -0.008), (0.0012, -0.004), (0.0042, -0.001), (0.0080, 0), (0.0110, -0.0014), (0.0128, -0.0045)):
        rs.append([(*p, hood(q[1]) + k) for p, q in zip(g.offset_loop(lp, -d), lp)])
    rs.append([(*p, -0.004) for p in g.offset_loop(lp, -0.0140)])
    geo.rings(f, rs, "ck_shield", (False, False))
    geo.plate(f, g.offset_loop(lp, -0.0136), -0.010, 0, "ck_panel", 0)
    _stitches(geo, lambda t: Vector((g.lerp(-0.32, 0.32, t), 0.0829, 0.018)), 90, (0, 0.0005, 0), f)
    _stitches(geo, lambda t: Vector((g.lerp(-0.32, 0.32, t), 0.0829, 0.010)), 90, (0, 0.0005, 0), f)
    for s, im in ((-1, img["stby"]), (1, img["stby_nav"])):
        geo.bezel(f, s * 0.225, 0, 0.134, 0.0964, 0.1180, 0.0804, 0.0045, 0.0014, r=0.007)
        screen("cockpit_standby_" + ("L" if s < 0 else "R"), f.at(0, 0, 0.0034), s * 0.225, 0, 0.1180, 0.0804, im, coll)
        for k, (lab, m) in enumerate((("WARN", "ck_lens_red"), ("CAUT", "ck_lens_amber"))):
            v = 0.015 - 0.030 * k
            geo.rect(f, s * 0.335, v, 0.038, 0.025, -0.001, 0.0020, "ck_bezel", 0.003, 0.0006)
            geo.rect(f, s * 0.335, v, 0.034, 0.021, 0, 0.0050, m, 0.002, 0.001)
            geo.text(f, "MASTER", s * 0.335, v + 0.0038, 0.0034, off=0.0056)
            geo.text(f, lab, s * 0.335, v - 0.0038, 0.0042, off=0.0056)
    keys = ((("LNAV", "APPR"), ("AP", "YD")), (("NAV", "BANK"), ("FD", "SYNC")), (("VNAV", "FLCH"), ("A/T", "HUD")),
            (("HOLD", "FPA"), ("EVS", "MINS")))
    for i, lab in enumerate(("SPEED", "HEADING", "V SPEED", "ALTITUDE")):
        u = (i - 1.5) * 0.0745
        geo.bezel(f, u, 0.0465, 0.056, 0.0235, 0.0480, 0.0180, 0.0022, 0.0010, r=0.0025, w0=-0.0005)
        screen(f"cockpit_guidance_window_{i + 1}", f.at(0, 0, 0.0014), u, 0.0465, 0.0480, 0.0180, img["win"], coll,
               uv=(i / 4, 0, (i + 1) / 4, 1))
        geo.text(f, lab, u, 0.0300, 0.0032)
        geo.knob(f, u, 0.0095, 0.0135, 0.020, "ck_key", 36, cap="ck_silver")
        for d, q in ((-1, "-" if i != 1 else "<"), (1, "+" if i != 1 else ">")):
            geo.text(f, q, u + d * 0.0215, 0.0095, 0.0036)
        for r in range(2):
            for k in range(2):
                name = keys[i][r][k]
                geo.button(f, u + (k - 0.5) * 0.0345, -0.0240 - 0.0205 * r, 0.0290, 0.0145, name, size=0.0036,
                           lit="green" if name in ("FD", "MINS") else None)
    geo.finish("cockpit_glareshield_pod", coll)


# ---------------------------------------------------------------- centre pedestal
_DECK = ((2.503, -0.130), (2.90, -0.153), (3.175, -0.158))
PED_W, PED_F = 0.170, 0.234          # half width aft and at the touch controllers
PED_W = 0.170


def _ped(x, y=0.0):
    """Frame on the pedestal deck."""
    a, b = _DECK[:2] if x < _DECK[1][0] else _DECK[1:]
    k = (b[1] - a[1]) / (b[0] - a[0])
    return Frame((x, y, a[1] + (x - a[0]) * k), (0, 1, 0), (-1, 0, -k))


def _pedestal(coll, img):
    geo = Geo()
    side = Frame((0, 0, 0), (1, 0, 0), (0, 0, 1))
    s0, slope, rs = (2.330, -0.030), math.radians(30), []
    st = [(2.306, -0.030), s0, _DECK[0]] + [(x, float(np.interp(x, *zip(*_DECK)))) for x in
                                            (2.60, 2.70, *np.linspace(2.72, 2.83, 9), 2.90, 3.175)]
    for x, z in st:
        w, r = g.lerp(PED_F, PED_W, g.smoothstep(2.71, 2.83, x)), 0.007
        q = [(w, -0.225), (w, z - r)] + [(w - r + r * math.cos(a), z - r + r * math.sin(a)) for a in np.linspace(0,
            math.pi / 2, 5)[1:]]
        q = [(PED_W, -0.46), (PED_W, -0.33)] + q
        rs.append([(x, y, h) for y, h in q] + [(x, -y, h) for y, h in reversed(q)])
    geo.rings(WORLD, rs, "ck_panel")
    prof = g.rounded_poly([(3.170, -0.255), (3.440, -0.255), (3.440, -0.46), (3.170, -0.46)], [0, 0, 0.03, 0], 5)
    geo.plate(side, prof, -PED_W, PED_W, "ck_panel", 0.004, 3, True)
    geo.plate(side, g.rounded_poly([(2.312, P.FLOOR_Z), (3.405, P.FLOOR_Z), (3.405, -0.452), (2.312, -0.452)],
                                   [0, 0, 0.02, 0]),
              -0.146, 0.146, "ck_console", 0.004, 2, True)
    geo.plate(side, [(2.312, P.FLOOR_Z), (3.412, P.FLOOR_Z), (3.412, P.FLOOR_Z + 0.09), (2.312, P.FLOOR_Z + 0.09)],
              -0.151, 0.151,
              "steel_dark", 0.002, 2, True)
    for s in (-1, 1):  # access panels on the flanks
        f = Frame((0, s * PED_W, 0), (-s, 0, 0), (0, 0, 1))
        for x0, x1, z0, z1 in ((2.40, 2.80, -0.45, -0.345), (2.86, 3.14, -0.435, -0.195)):
            geo.rect(f, -s * (x0 + x1) / 2, (z0 + z1) / 2, x1 - x0, z1 - z0, -0.002, 0.002, "ck_plate", 0.012, 0.001)
            for x in (x0 + 0.015, x1 - 0.015):
                for z in (z0 + 0.015, z1 - 0.015):
                    geo.screw(f, -s * x, z, 0.002, 0.0035)
    # touch controllers on the slope, thrust levers between them
    sl = Frame((s0[0] + 0.1 * math.cos(slope), 0, s0[1] - 0.1 * math.sin(slope)), (0, 1, 0),
               (-math.cos(slope), 0, math.sin(slope)))
    for s, im in ((-1, img["tc_radio"]), (1, img["tc_fpl"])):
        touch_controller(geo, coll, "cockpit_touch_pedestal_" + ("L" if s < 0 else "R"), sl, s * 0.174, 0.0, im)
    _quadrant(geo)
    _pedestal_panels(geo)
    _pedestal_rear(geo, coll)
    geo.finish("cockpit_pedestal", coll)


QC, QR = (2.430, -0.275), 0.240       # pivot and radius of the throttle quadrant
IDLE = -14.0                          # thrust lever angle, degrees aft


def _arc_frame(deg, y=0.0, r=QR):
    a = math.radians(deg)
    return Frame((QC[0] - r * math.sin(a), y, QC[1] + r * math.cos(a)), (0, 1, 0), (-math.cos(a), 0, -math.sin(a)))


def _quadrant(geo):
    side = Frame((0, 0, 0), (1, 0, 0), (0, 0, 1))
    arc = [(QC[0] - QR * math.sin(q), QC[1] + QR * math.cos(q)) for q in np.radians(np.linspace(24, -57, 60))]
    geo.plate(side, [(arc[0][0], -0.20), (arc[-1][0], -0.20), *arc[::-1]], -0.0845, 0.0845, "ck_plate", 0.004, 3, True)

    def strip(y, w, a0, a1, off, mat):
        q = np.linspace(a0, a1, 24)
        pts = [_arc_frame(a)((u, 0, off))[0] for u in (y + w / 2, y - w / 2) for a in q]
        geo.add(pts, [(24 + i, 24 + i + 1, i + 1, i) for i in range(23)], mat)

    for y in (-0.045, 0.045):
        strip(y, 0.013, 12.5, -18.5, 0.0007, "ck_bezel")
        strip(y, 0.0065, 12, -18, 0.0013, "gap")
    for a, lab in ((9.0, "MAX"), (3.0, "CLB"), (-4.0, "CRZ"), (IDLE, "IDLE")):
        f = _arc_frame(a)
        geo.text(f, lab, 0, 0, 0.0046)
        for s in (-1, 1):
            geo.ribbon(f, [(s * 0.016, 0), (s * 0.034, 0)], 0.0008, 0.0006, "ck_legend")
            geo.ribbon(f, [(s * 0.056, 0), (s * 0.068, 0)], 0.0008, 0.0006, "ck_legend")
    # thrust levers at idle: slim arms with brushed bar grips
    a = math.radians(IDLE)
    for s in (-1, 1):
        f = Frame((QC[0], s * 0.045, QC[1]), (0, 1, 0), (-math.cos(a), 0, -math.sin(a)))
        geo.rect(f, 0, 0, 0.0070, 0.024, 0.215, 0.322, "ck_brushed", 0.003, 0.001)
        u, top = -s * 0.0035, 0.3255
        bar = Frame(f((u, 0, top))[0], f.m[1], f.m[2])
        geo.rings(bar, [[(*q, w) for q in g.superellipse(0, 0, 0.037 * k, 0.030 * k, 2.7, 44)] for w, k in (
            (-0.0400, 0.50), (-0.0394, 0.74), (-0.0378, 0.90), (-0.0350, 0.985), (-0.0320, 1), (0.0320, 1),
            (0.0350, 0.985),
            (0.0378, 0.90), (0.0394, 0.74), (0.0400, 0.50))], "ck_brushed")
        aft = Frame(f((u, -0.0182, top))[0], f.m[0], f.m[2])
        geo.rect(aft, s * 0.012, 0, 0.034, 0.0125, -0.003, 0.0010, "plastic_black", 0.006, 0.0005)
        geo.lathe(aft, [(0.0044, 0), (0.0044, 0.0028), (0.0036, 0.0034)], "ck_key", 20, s * 0.021, 0)
        geo.text(aft, "TOGA", s * 0.0065, 0, 0.0040, off=0.0014)
        end = Frame(f((u + s * 0.0398, 0, top))[0], f.m[1] * s, f.m[2])
        geo.lathe(end, [(0.0070, -0.002), (0.0070, 0.0016), (0.0060, 0.0022)], "ck_bezel", 22)
        geo.lathe(end, [(0.0050, 0.002), (0.0050, 0.0040), (0.0040, 0.0048)], "ck_red", 22)
        # reverser lever hinged in front of the arm
        geo.tube(_spline([(0, 0.009, 0.262), (0, 0.027, 0.268), (0, 0.0365, 0.284), (0, 0.040, 0.304)], 6), 0.0042,
                 "ck_bezel", 12, f)
        geo.rect(f, u, 0.0405, 0.056, 0.0115, 0.300, 0.3115, "plastic_black", 0.0055, 0.0035, 4, True)
    # engine switches on the aft slope of the quadrant
    p = _arc_frame(-38)
    geo.rect(p, 0, 0, 0.156, 0.074, -0.008, 0.0024, "ck_panel", 0.006, 0.001)
    p = p.at(0, 0, 0.0024)
    geo.group(p, "ENGINE MASTER", -0.058, 0.058, 0.030, 0.0036)
    for s, lab in ((-1, "L"), (1, "R")):
        u = s * 0.034
        geo.rect(p, u, -0.002, 0.022, 0.036, -0.001, 0.0014, "ck_bezel", 0.004, 0.0005)
        geo.toggle(p, u, -0.002, 0.0014, False, "ck_silver", 1.35)
        geo.text(p, "RUN", u, 0.0212, 0.0034)
        geo.text(p, "OFF", u, -0.0245, 0.0034)
        geo.text(p, lab, s * 0.058, -0.002, 0.0060)
        geo.button(p, 0, 0.010 if s < 0 else -0.012, 0.024, 0.0145, "START" if s < 0 else "IGN", size=0.0034)


def _lever_plate(geo, s, labels, title):
    """Slotted gate behind the touch controllers. Returns the frame and the detent positions."""
    f = _ped(2.615, s * 0.150)
    p = geo.panel(f, 0, 0, 0.078, 0.198)
    geo.rect(p, -s * 0.012, -0.006, 0.0125, 0.150, -0.0005, 0.0008, "ck_bezel", 0.006, 0.0003)
    geo.rect(p, -s * 0.012, -0.006, 0.0065, 0.142, 0, 0.0014, "gap", 0.003, 0)
    vs = np.linspace(0.056, -0.068, len(labels))
    for v, lab in zip(vs, labels):
        geo.rect(p, -s * 0.0085, v, 0.012, 0.0055, 0, 0.0015, "gap", 0.002, 0)
        geo.text(p, lab, s * 0.0135, v, 0.0056)
    geo.text(p, title, 0, 0.0845, 0.0044)
    return p.at(-s * 0.012, 0, 0), vs


def _t_grip(geo, f, v, h=0.046):
    """Silver T-handle on a slim blade."""
    lv = f.at(0, v, 0, tilt=6)
    geo.rect(lv, 0, 0, 0.0050, 0.015, -0.002, h, "ck_brushed", 0.0022, 0.0008)
    bar = Frame(lv((0, 0, h + 0.004))[0], lv.m[1], lv.m[2])
    geo.rings(bar, [[(*q, w) for q in g.superellipse(0, 0, 0.021 * k, 0.016 * k, 2.6, 36)] for w, k in (
        (-0.0240, 0.5), (-0.0234, 0.78), (-0.0218, 0.94), (-0.0195, 1), (0.0195, 1), (0.0218, 0.94), (0.0234, 0.78),
        (0.0240, 0.5))],
        "ck_brushed")


def _pedestal_panels(geo):
    for s, labels, title in ((1, ("0", "10", "20", "39"), "FLAPS"), (-1, ("RET", "1/4", "1/2", "FULL"), "SPD BRAKE")):
        f, vs = _lever_plate(geo, s, labels, title)
        _t_grip(geo, f, vs[0])
    # trim controls behind the quadrant
    p = geo.panel(_ped(2.6835), 0, 0, 0.206, 0.084)
    geo.group(p, "STAB TRIM", -0.028, 0.028, 0.0345, 0.0036)
    for s in (-1, 1):
        geo.rect(p, s * 0.0085, 0, 0.0165, 0.044, 0, 0.0014, "ck_bezel", 0.003, 0.0005)
        k = p.at(s * 0.0085, 0, 0.001, tilt=5)
        geo.rect(k, 0, 0, 0.0130, 0.040, 0, 0.0075, "ck_key", 0.003, 0.002, 3)
        for i in range(7):
            geo.ribbon(k, [(-0.0045, -0.009 + i * 0.003), (0.0045, -0.009 + i * 0.003)], 0.0008, 0.0081, "gap")
        geo.knob(p, s * 0.068, 0.0, 0.0150, 0.018, "ck_key", 38)
        geo.text(p, "AIL TRIM" if s < 0 else "RUD TRIM", s * 0.068, 0.0290, 0.0036)
        for d, q in ((-1, "L"), (1, "R")):
            geo.text(p, q, s * 0.068 + d * 0.0245, 0, 0.0040)
        geo.button(p, s * 0.068, -0.0315, 0.026, 0.0110, "CENTRE", size=0.0030)
    geo.text(p, "NOSE DN", 0, 0.0265, 0.0030)
    geo.text(p, "NOSE UP", 0, -0.0275, 0.0030)
    # second row: parking brake, display control, brakes
    x = 2.8015
    p = geo.panel(_ped(x, -0.1265), 0, 0, 0.066, 0.132)
    geo.lathe(p, [(0.013, 0), (0.013, 0.004), (0.0105, 0.006)], "ck_silver", 28, 0, 0.008)
    geo.lathe(p, [(0.0055, 0), (0.0055, 0.034)], "ck_silver", 16, 0, 0.008)
    geo.rect(p, 0, 0.008, 0.050, 0.017, 0.030, 0.045, "ck_console", 0.0075, 0.005, 4, True)
    geo.text(p, "PARK", 0, 0.008, 0.0062, off=0.0455)
    geo.text(p, "PARK / EMER", 0, 0.046, 0.0036)
    geo.text(p, "BRAKE", 0, 0.039, 0.0036)
    geo.text(p, "PULL / TURN", 0, -0.026, 0.0032)
    geo.lamp(p, 0, -0.044, 0.0042, "ck_lit_white")
    p = geo.panel(_ped(x), 0, 0, 0.164, 0.132)
    geo.group(p, "DISPLAY CONTROL", -0.070, 0.070, 0.056, 0.0036)
    for k, lab in enumerate(("PFD", "MFD", "FLOOD", "PANEL")):
        geo.knob(p, -0.054 + k * 0.036, 0.029, 0.0100, 0.014)
        geo.text(p, lab, -0.054 + k * 0.036, 0.0095, 0.0032)
    for k, lab in enumerate(("SWAP", "SENSOR", "REVERT", "CKLST", "EVENT", "CAMERA", "DIM", "TEST")):
        geo.button(p, -0.054 + (k % 4) * 0.036, -0.014 - 0.026 * (k // 4), 0.028, 0.017, lab, size=0.0032,
                   lit="green" if lab == "SENSOR" else None)
    p = geo.panel(_ped(x, 0.1265), 0, 0, 0.066, 0.132)
    geo.group(p, "BRAKES", -0.026, 0.026, 0.056, 0.0036)
    geo.knob(p, 0, 0.020, 0.0135, 0.016)
    for k, lab in enumerate(("OFF", "LO", "MED", "HI")):
        a = math.radians(-66 + 44 * k)
        geo.text(p, lab, 0.0235 * math.sin(a), 0.020 + 0.0215 * math.cos(a), 0.0030)
    geo.text(p, "AUTO BRAKE", 0, -0.003, 0.0032)
    geo.button(p, 0, -0.021, 0.034, 0.015, "ANTI-SKID", size=0.0032)
    geo.button(p, 0, -0.045, 0.034, 0.015, "GND SPLR", size=0.0032)
    # third row: audio panels and printer
    x = 2.9385
    for s in (-1, 1):
        p = geo.panel(_ped(x, s * 0.1265), 0, 0, 0.066, 0.118)
        geo.group(p, "AUDIO", -0.026, 0.026, 0.050, 0.0034)
        for i in range(4):
            u, v = -0.0145 + 0.029 * (i % 2), 0.029 - 0.030 * (i // 2)
            geo.knob(p, u, v, 0.0075, 0.011, "ck_key", 22)
            geo.text(p, ("COM1", "COM2", "NAV", "INT")[i], u, v - 0.0130, 0.0028)
        geo.button(p, 0, -0.040, 0.044, 0.013, "MIC / INTPH", lit="white")
    p = geo.panel(_ped(x), 0, 0, 0.164, 0.118)
    geo.rect(p, 0, 0.012, 0.132, 0.062, -0.001, 0.0040, "ck_console", 0.005, 0.0015)
    geo.rect(p, 0, 0.034, 0.112, 0.0045, 0.003, 0.0046, "gap", 0.002, 0)
    geo.text(p, "PRINTER", 0, 0.010, 0.0052, off=0.0046)
    for k, lab in enumerate(("FEED", "STBY RUD", "FCS RST", "YAW DAMP")):
        geo.button(p, -0.054 + k * 0.036, -0.038, 0.029, 0.0145, lab, size=0.0032)
    # cursor controls with palm rest and trackpad
    for s in (-1, 1):
        p = _ped(3.083, s * 0.0855)
        geo.rect(p, 0, 0, 0.158, 0.158, -0.002, 0.012, "ck_shield", 0.022, 0.010, 5)
        q = p.at(0, 0.018, 0.012)
        geo.bezel(q, 0, 0, 0.078, 0.062, 0.066, 0.050, 0.0030, 0.0012, "steel_dark", 0.008)
        geo.rect(q, 0, 0, 0.067, 0.051, -0.001, 0.0018, "ck_key", 0.0015, 0)
        for d in (-1, 1):
            geo.rect(q, d * 0.020, -0.043, 0.034, 0.013, -0.002, 0.0035, "ck_key", 0.004, 0.0015)
        geo.knob(q, s * 0.056, 0.0, 0.0095, 0.012, "ck_key", 28, cap="ck_silver")


def _pedestal_rear(geo, coll):
    z = -0.158
    out = g.rounded_rect(3.3075, 0, 0.265, 2 * PED_W, 0.012, 5)
    geo.rings(WORLD, [[(*q, h) for q in g.offset_loop(out, d)] for h,
              d in ((-0.262, 0), (z - 0.003, 0), (z - 0.001, -0.001), (z, -0.003))],
              "ck_panel", (False, False))
    cups = [(3.224, s * 0.088) for s in (-1, 1)]
    r = 0.0385
    circ = lambda c, q: g.superellipse(c[0], c[1], 2 * q, 2 * q, 2, 40)  # noqa: E731
    tray = g.rounded_rect(3.224, 0, 0.072, 0.074, 0.010, 5)
    top = g.offset_loop(out, -0.003)
    g.patch("cockpit_pedestal_rear_top", g.Surface(lambda u, v: (u, v, z)), np.linspace(3.174, 3.441, 8),
            np.linspace(-PED_W, PED_W, 10),
            coll, _mat("ck_panel"), holes=[circ(c, r) for c in cups] + [tray], regions=[(top, 0)],
            keep=lambda u, v: g.in_poly((u, v), top))
    for c in cups:
        f = Frame((c[0], c[1], z), (1, 0, 0), (0, 1, 0))
        geo.lathe(f, [(r + 0.0045, 0.0002), (r + 0.004, 0.0022), (r + 0.001, 0.0026), (r - 0.0008, 0.0016),
                  (r - 0.0008, -0.001)],
                  "ck_silver", 40, caps=(False, False))
        geo.lathe(f, [(r, 0), (r, -0.070), (r - 0.004, -0.074)], "ck_bezel", 40, caps=(False, True))
        geo.lathe(f, [(r - 0.006, -0.0735), (r - 0.008, -0.0715)], "rubber", 40)
    geo.rings(WORLD, [[(*q, h) for q in lp] for lp, h in ((g.offset_loop(tray, 0.002), z + 0.0008),
              (tray, z + 0.0008), (tray, z - 0.045))],
              "ck_bezel", (False, True))
    # padded storage lid with piping, latch and hinge
    f = Frame((3.354, 0, z), (0, 1, 0), (-1, 0, 0))
    geo.rect(f, 0, 0, 0.316, 0.152, 0.0006, 0.004, "ck_bezel", 0.016, 0.001)
    geo.rect(f, 0, 0, 0.310, 0.146, 0.003, 0.026, "ck_shield", 0.020, 0.013, 6, cs=6)
    for d in (0.016, 0.020):
        lp = g.resample(g.rounded_rect(0, 0, 0.310 - 2 * d, 0.146 - 2 * d, 0.012, 5), 0.0066)
        for i in range(0, len(lp) - 1, 2):
            geo.tube([(*lp[i], 0.0258), (*lp[i + 1], 0.0258)], 0.0005, "ck_stitch", 5, f)
    geo.rect(f, 0, 0.077, 0.050, 0.010, 0.004, 0.015, "ck_silver", 0.003, 0.0015)
    # rear face: ventilation grille and power sockets
    f = Frame((3.440, 0, -0.34), (0, 1, 0), (0, 0, 1))
    geo.bezel(f, 0, 0.012, 0.240, 0.085, 0.224, 0.069, 0.004, 0.003, r=0.008)
    geo.rect(f, 0, 0.012, 0.226, 0.071, -0.001, 0.0006, "gap", 0.001, 0)
    for i in range(8):
        geo.rect(f.at(0, -0.018 + i * 0.0086, 0.002, tilt=30), 0, 0, 0.224, 0.0062, -0.0006, 0.0006, "ck_key", 0.0005,
                 0)
    for u in (-0.03, 0.03):
        geo.rect(f, u, -0.063, 0.032, 0.022, -0.001, 0.002, "ck_bezel", 0.004, 0.0008)
        geo.rect(f, u, -0.063, 0.014, 0.006, 0.0015, 0.0026, "gap", 0.001, 0)


# ---------------------------------------------------------------- overhead panel
OH_X = (2.665, 3.063, 3.488)          # front, fold and aft end of the overhead panel face
OH_Z = (0.757, 0.903, 0.993)
OH1 = Frame((OH_X[0], 0, OH_Z[0]), (0, 1, 0), (OH_X[1] - OH_X[0], 0, OH_Z[1] - OH_Z[0]))
OH2 = Frame((OH_X[1], 0, OH_Z[1]), (0, 1, 0), (OH_X[2] - OH_X[1], 0, OH_Z[2] - OH_Z[1]))


def _oh_half(x):
    return 0.245 + 0.055 * (x - OH_X[0]) / (OH_X[2] - OH_X[0])


def _keys(geo, f, v, us, labels, lit=None, link=True, size=0.0180):
    """Row of flat square push buttons joined by a thin line. lit: {label: (text, colour)}."""
    for i, (u, lab) in enumerate(zip(us, labels)):
        geo.rect(f, u, v, size + 0.0030, size + 0.0030, -0.001, 0.0010, "ck_bezel", 0.0015, 0.0004)
        geo.rect(f, u, v, size, size, 0, 0.0034, "ck_key", 0.0012, 0.0006)
        if lit and lab in lit:
            s, col = lit[lab]
            geo.text(f, s, u, v, 0.0036, "ck_lit_" + col, off=0.0040)
        geo.text(f, lab, u, v - size / 2 - 0.0045, min(0.0030, 0.0030 * 0.030 / S.layout(lab, 0.0030)[1]))
        if link and i:
            geo.ribbon(f, [(us[i - 1] + size / 2 + 0.0026, v), (u - size / 2 - 0.0026, v)], 0.0007, 0.0006, "ck_legend")


def _dial(geo, f, u, v, lab, r=0.0105):
    geo.knob(f, u, v, r, 0.014, "ck_key", 28)
    for a in range(-120, 121, 40):
        q = math.radians(a)
        geo.ribbon(f, [((r + 0.004) * math.sin(q) + u, (r + 0.004) * math.cos(q) + v),
                       ((r + 0.0065) * math.sin(q) + u, (r + 0.0065) * math.cos(q) + v)], 0.0007, 0.0006, "ck_legend")
    geo.text(f, lab, u, v - r - 0.0095, 0.0030)


def _overhead(coll, img):
    geo, rs = Geo(), []
    (x0, x1, x2), xf = OH_X, OH_X[0] - 0.040
    k0 = (OH_Z[1] - OH_Z[0]) / (x1 - x0)
    z = lambda x: OH_Z[0] + (x - x0) * k0 if x < x1 else float(np.interp(x, OH_X, OH_Z))  # noqa: E731
    R = 0.055  # plan radius of the front corners
    st = [(xf + d, z(xf) + h) for d, h in ((0, 0.052), (0.0005, 0.036), (0.003, 0.0185), (0.009, 0.0045),
                                           (0.017, 0.0006))]
    st += [(x, z(x)) for x in (xf + 0.027, x0, x0 + 0.015, 2.78, 2.92, x1 - 0.02)] + [(x1, z(x1) - 0.0008)]
    st += [(x, z(x)) for x in (x1 + 0.02, 3.25, x2)]
    st += [(x2 + d, z(x2) + h) for d, h in ((0.015, 0.007), (0.024, 0.022), (0.027, 0.044))]
    for x, zf in st:
        k = max(0.0, R - (x - xf))
        d = R - math.sqrt(max(0.0, R * R - k * k)) + (0.012 * ((x - x2) / 0.027) ** 2 if x > x2 else 0)
        h, r = _oh_half(x) - d, 0.012
        up = [(y, roof(x, y) + 0.008) for y in np.linspace(h + 0.018, -h - 0.018, 11)]
        arc = [(h - r + r * math.cos(q), zf + r - r * math.sin(q)) for q in np.linspace(0, math.pi / 2, 5)]
        rs.append([(x, y, z) for y, z in up + [(-y, z) for y, z in arc] + arc[::-1]])
    geo.rings(WORLD, rs, "ck_panel")
    # three equal touch screens: a pair at the front, a single one centred further aft
    for f, u, v, im, sd in ((OH1, -0.0935, 0.084, "oh_fuel", "front_L"), (OH1, 0.0935, 0.084, "oh_air", "front_R"),
                            (OH2, 0.0, 0.080, "oh_main", "aft")):
        geo.bezel(f, u, v, 0.184, 0.121, 0.168, 0.105, 0.008, 0.0014, r=0.008)
        screen("cockpit_overhead_display_" + sd, f.at(0, 0, 0.0070), u, v, 0.168, 0.105, img[im], coll)
    for s in (-1, 1):
        for k, lab in enumerate((("LAMP", "DIM", "TEST"), ("EVENT", "CVR", "ELT"))[s > 0]):
            _keys(geo, OH1, 0.119 - 0.034 * k, [s * 0.2155], [lab], link=False, size=0.0165)
        geo.ribbon(OH1, [(s * 0.2300, 0.119), (s * 0.2345, 0.119), (s * 0.2345, 0.051), (s * 0.2300, 0.051)], 0.0007,
                   0.0006,
                   "ck_legend")
    # fire handles, the only red on the panel
    p = geo.panel(OH1, 0, 0.187, 0.480, 0.064)
    for u, lab in ((-0.085, "L ENG"), (0.0, "APU"), (0.085, "R ENG")):
        geo.rect(p, u, 0.191, 0.056, 0.030, -0.001, 0.0012, "ck_bezel", 0.004, 0.0004)
        for d in (-0.016, 0.016):
            geo.rect(p, u + d, 0.191, 0.006, 0.006, 0, 0.012, "ck_silver", 0.002, 0.0005)
        geo.rect(p, u, 0.191, 0.050, 0.0170, 0.010, 0.0190, "ck_red", 0.005, 0.003, 3, True)
        geo.text(p, lab + " FIRE", u, 0.191, 0.0050, off=0.0194)
        geo.text(p, "PULL", u, 0.1705, 0.0032)
    for s, labs in ((-1, ("L BTL", "R BTL", "TEST")), (1, ("L BTL", "R BTL", "HORN"))):
        us = [s * (0.146 + 0.034 * k) for k in range(3)]
        _keys(geo, p, 0.191, us[::s], labs, size=0.0165)
        geo.ribbon(p, [(s * 0.1160, 0.191), (s * 0.1350, 0.191)], 0.0007, 0.0006, "ck_legend")
    # electrical and fuel, two rows with their flow lines
    p = geo.panel(OH1, 0, 0.279, 0.496, 0.108)
    geo.group(p, "ELECTRICAL", -0.232, -0.014, 0.3245, 0.0038)
    geo.group(p, "FUEL", 0.014, 0.232, 0.3245, 0.0038)
    on, white = ("ON", "green"), ("ON", "white")
    for s, top, bot in ((-1, ("L GEN", "APU GEN", "EXT PWR", "BUS TIE", "R GEN"),
                         ("L TRU", "BATT 1", "ESS BUS", "BATT 2", "R TRU")),
                        (1, ("L PUMP 1", "L PUMP 2", "XFLOW", "R PUMP 1", "R PUMP 2"),
                         ("L HEAT", "L VALVE", "BALANCE", "R VALVE", "R HEAT"))):
        us = [s * 0.123 + (k - 2) * 0.0425 for k in range(5)]
        lit = {"EXT PWR": on, "BATT 1": white, "BATT 2": white}
        _keys(geo, p, 0.300, us, top, lit)
        _keys(geo, p, 0.255, us, bot, lit)
        for u in us:
            geo.ribbon(p, [(u, 0.2838), (u, 0.2666)], 0.0007, 0.0006, "ck_legend")
    # ice protection, auxiliary power, hydraulics
    p = geo.panel(OH1, 0, 0.3775, 0.512, 0.076)
    geo.group(p, "ANTI-ICE", -0.240, -0.096, 0.4070, 0.0038)
    geo.group(p, "APU", -0.076, 0.076, 0.4070, 0.0038)
    geo.group(p, "HYDRAULIC", 0.096, 0.240, 0.4070, 0.0038)
    for k, lab in enumerate(("WING", "L COWL", "R COWL")):
        _dial(geo, p, -0.220 + 0.052 * k, 0.379, lab)
    _keys(geo, p, 0.379, [-0.054, -0.018, 0.018, 0.054], ("MASTER", "START", "STOP", "BLEED"))
    _keys(geo, p, 0.379, [0.114, 0.150, 0.186, 0.222], ("L PUMP", "PTU", "AUX", "R PUMP"))
    # aft facet: button fields on both sides of the single screen
    for s, title, rows in ((-1, "BLEED AIR", (("L ENG", "ISLN", "APU", "R ENG"),
                                              ("L PACK", "RAM AIR", "TRIM", "R PACK"),
                                             ("CKPT", "FWD", "AFT", "BAG"))),
                           (1, "PRESSURE / OXYGEN", (("AUTO", "MAN", "LDG EL", "DUMP"),
                                                     ("PASS", "CREW", "MASK", "FLOW"),
                                                     ("DOOR", "SEAT", "NO SMK", "CALL")))):
        p = geo.panel(OH2, s * 0.1855, 0.080, 0.172, 0.130)
        us = [s * 0.1855 + (k - 1.5) * 0.0395 for k in range(4)]
        geo.group(p, title, us[0] - 0.012, us[-1] + 0.012, 0.1385, 0.0036)
        for r, labs in enumerate(rows):
            v = 0.1190 - 0.0365 * r
            _keys(geo, p, v, us, labs, {"AUTO": ("AUTO", "white")}, size=0.0170)
            if r < 2:
                for u in us[::3]:
                    geo.ribbon(p, [(u, v - 0.0170), (u, v - 0.0262)], 0.0007, 0.0006, "ck_legend")
    p = geo.panel(OH2, 0, 0.1855, 0.556, 0.070)
    geo.group(p, "WINDOW HEAT", -0.262, -0.120, 0.2130, 0.0038)
    geo.group(p, "FLIGHT CONTROLS", -0.092, 0.092, 0.2130, 0.0038)
    geo.group(p, "WIPERS", 0.120, 0.262, 0.2130, 0.0038)
    _keys(geo, p, 0.185, [-0.245 + 0.036 * k for k in range(4)], ("L FRONT", "L SIDE", "R SIDE", "R FRONT"))
    _keys(geo, p, 0.185, [(k - 2) * 0.037 for k in range(5)], ("FCC 1", "FCC 2", "NORMAL", "ALTN", "BFCU"),
          {"NORMAL": ("NORM", "white")})
    _dial(geo, p, 0.150, 0.187, "L")
    _keys(geo, p, 0.185, [0.191], ["WASH"], link=False)
    _dial(geo, p, 0.232, 0.187, "R")
    p = geo.panel(OH2, 0, 0.2650, 0.568, 0.074)
    geo.group(p, "EXTERIOR LIGHTS", -0.268, 0.020, 0.2940, 0.0038)
    geo.group(p, "CABIN / FLIGHT DECK", 0.048, 0.268, 0.2940, 0.0038)
    _keys(geo, p, 0.265, [-0.250 + 0.0418 * k for k in range(7)],
          ("LDG L", "LDG R", "TAXI", "NAV", "BEACON", "STROBE", "LOGO"),
          {"NAV": white}, link=False)
    for k, lab in enumerate(("PANEL", "FLOOD", "DOME", "CHART")):
        _dial(geo, p, 0.074 + 0.056 * k, 0.267, lab)
    # small dome lights, voice recorder microphone
    for s in (-1, 1):
        geo.lathe(OH2, [(0.0245, -0.001), (0.0245, 0.003), (0.0225, 0.005), (0.0190, 0.005), (0.0180, 0.002)],
                  "ck_silver", 36, s * 0.190,
                  0.370, (False, False))
        geo.lathe(OH2, [(0.0180, 0.001), (0.0170, 0.0038), (0.0125, 0.0056), (0.0065, 0.0066), (0.002, 0.0068)],
                  "ck_dome", 36,
                  s * 0.190, 0.370)
    geo.rect(OH2, 0, 0.370, 0.062, 0.036, -0.001, 0.003, "ck_bezel", 0.010, 0.001)
    for i in range(5):
        for j in range(3):
            geo.lathe(OH2, [(0.0020, 0.002), (0.0020, 0.0036)], "ck_key", 8, (i - 2) * 0.0095, 0.370 + (j - 1) * 0.0090)
    geo.finish("cockpit_overhead_panel", coll)

# ---------------------------------------------------------------- side consoles
def _con_in(x):
    return g.lerp(0.735, 0.800, g.smoothstep(2.55, 2.95, x))


def _consoles(coll):
    geo = Geo()
    for s in (-1, 1):
        rs = []
        for x in np.concatenate([np.linspace(2.335, 3.0, 18), np.linspace(3.06, CAB_X + 0.004, 10)]):
            y, r = _con_in(x), 0.014
            sec = [(y, P.FLOOR_Z), (y, CON_Z - r)]
            sec += [(y + r - r * math.cos(q), CON_Z - r + r * math.sin(q)) for q in np.linspace(0, math.pi / 2, 6)[1:]]
            sec += [(wall(x, z) + 0.006, z) for z in (CON_Z, -0.22, -0.40, -0.55, P.FLOOR_Z)]
            rs.append([(x, s * a, b) for a, b in sec])
        geo.rings(WORLD, rs, "ck_console")
        at = lambda x, y: deck_frame(x, s * y, CON_Z)  # noqa: E731, B023
        # flank panels and kick strip
        f = Frame((0, s * 0.80, 0), (s, 0, 0), (0, 0, 1))
        for x0, x1 in ((2.98, 3.27), (3.28, 3.57)):
            geo.rect(f, s * (x0 + x1) / 2, -0.36, x1 - x0, 0.48, -0.002, 0.002, "ck_plate", 0.015, 0.001)
            for x in (x0 + 0.02, x1 - 0.02):
                for z in (-0.58, -0.14):
                    geo.screw(f, s * x, z, 0.002, 0.0035)
        # nose wheel steering
        p = geo.panel(at(2.545, 0.845), 0, 0, 0.112, 0.100, r=0.012)
        geo.lathe(p, [(0.034, 0), (0.034, 0.006), (0.030, 0.010), (0.014, 0.012), (0.012, 0.030)], "ck_bezel", 40)
        geo.lathe(p, [(0.014, 0.028), (0.028, 0.029), (0.0315, 0.034), (0.0315, 0.044), (0.028, 0.049),
                  (0.010, 0.051)], "ck_silver", 40)
        geo.rect(p, 0, 0, 0.050, 0.016, 0.044, 0.064, "plastic_black", 0.0078, 0.006, 4, True)
        geo.ribbon(p, [(0, -0.005), (0, 0.005)], 0.0012, 0.0646, "ck_legend")
        geo.text(p, "NOSE STEER", 0, -0.043, 0.0036)
        for a in range(-60, 61, 20):
            q = math.radians(a)
            geo.ribbon(p, [(0.037 * math.sin(q), 0.037 * math.cos(q)), (0.0405 * math.sin(q), 0.0405 * math.cos(q))],
                       0.0008, 0.0006,
                       "ck_legend")
        # arm rest pad on two posts
        f = at(2.965, 0.897)
        for v in (-0.07, 0.07):
            geo.lathe(f, [(0.011, -0.002), (0.011, 0.030)], "ck_silver", 20, 0, v)
        geo.rect(f, 0, 0, 0.096, 0.230, 0.022, 0.052, "ck_seat", 0.040, 0.013, 6, True, 8)
        # oxygen mask box
        p = geo.panel(at(3.195, 0.905), 0, 0, 0.150, 0.190, r=0.006)
        geo.rect(p, 0, 0.004, 0.122, 0.128, 0, 0.0035, "plastic_grey", 0.006, 0.001)
        geo.ribbon(p, [(0, -0.058), (0, 0.066)], 0.0016, 0.0042, "gap")
        for d in (-1, 1):
            geo.rect(p, d * 0.0115, 0.004, 0.017, 0.050, 0.003, 0.0105, "ck_red", 0.004, 0.002)
        geo.text(p, "OXYGEN MASK", 0, 0.052, 0.0060, off=0.0042)
        geo.text(p, "SQUEEZE AND PULL", 0, -0.043, 0.0038, off=0.0042)
        geo.lamp(p, -0.052, -0.076, 0.0045, "ck_lens_amber")
        geo.button(p, 0.040, -0.076, 0.034, 0.012, "PRESS TEST")
        geo.text(p, "FLOW", -0.032, -0.076, 0.0032)
        # headset jacks
        p = geo.panel(at(3.362, 0.910), 0, 0, 0.140, 0.100, r=0.006)
        geo.group(p, "HEADSET", -0.052, 0.052, 0.040)
        for u, lab in ((-0.045, "PHONE"), (-0.015, "MIC"), (0.015, "BOOM")):
            geo.lathe(p, [(0.0075, 0), (0.0075, 0.0035), (0.006, 0.0042), (0.0038, 0.0042), (0.0036, 0.001)],
                      "ck_silver", 20, u, 0.010)
            geo.text(p, lab, u, -0.006, 0.0028)
        geo.knob(p, 0.046, 0.010, 0.0100, 0.013)
        geo.text(p, "VOL", 0.046, -0.010, 0.0028)
        for u in (-0.035, 0.0):
            geo.rect(p, u, -0.030, 0.020, 0.012, 0, 0.0014, "ck_bezel", 0.003, 0.0004)
            geo.rect(p, u, -0.030, 0.011, 0.0045, 0.0005, 0.0020, "ck_lit_white" if u else "gap", 0.001, 0)
        # cup holder
        f = at(3.500, 0.905)
        geo.lathe(f, [(0.050, -0.001), (0.050, 0.026), (0.047, 0.031), (0.041, 0.032), (0.039, 0.029),
                  (0.0385, 0.002)], "ck_plate", 40)
        geo.lathe(f, [(0.0470, 0.0305), (0.0455, 0.0330), (0.0425, 0.0330), (0.0410, 0.0315)], "ck_silver", 40,
                  caps=(False, False))
        # chart pocket with paper, light strip and reading lamp on the side wall
        w = wall_frame(3.05, s, z=0.13)
        geo.rect(w, 0, -0.005, 0.34, 0.135, -0.004, 0.024, "ck_console", 0.018, 0.006, 4)
        geo.rect(w, 0, 0.055, 0.312, 0.012, 0.004, 0.0205, "gap", 0.004, 0)
        geo.rect(w, -s * 0.03, 0.052, 0.212, 0.060, 0.007, 0.010, "linen", 0.002, 0)
        geo.rect(w, s * 0.02, 0.050, 0.220, 0.046, 0.0125, 0.016, "plastic_light", 0.002, 0)
        geo.rect(w, 0, -0.030, 0.060, 0.014, 0.022, 0.0252, "ck_plate", 0.005, 0.0008)
        w = wall_frame(3.42, s, z=0.215)
        geo.lathe(w, [(0.018, -0.003), (0.018, 0.004), (0.015, 0.007)], "ck_bezel", 28)
        neck = _spline([(0, 0, 0.005), (0, 0.01, 0.04), (-s * 0.05, 0.045, 0.062), (-s * 0.11, 0.050, 0.066)], 8)
        geo.tube(neck, 0.0042, "ck_bezel", 10, w)
        geo.tube([neck[-1] + np.array((-s * d, -d * 0.25, 0)) for d in (0, 0.004, 0.030, 0.036)],
                 [0.007, 0.0095, 0.0095, 0.008], "ck_bezel", 20, w)
        geo.tube([neck[-1] + np.array((-s * d, -d * 0.25, 0)) for d in (0.0345, 0.0368)], [0.0062, 0.0062],
                 "ck_lit_white", 16, w)
        w = wall_frame(2.77, s, z=0.21)
        geo.gasper(w, 0, 0, 0.019)
    geo.finish("cockpit_side_consoles", coll)


def _sidestick(coll):
    """Leaning grip: brushed upper face, leather underside, growing out of a shaped base."""
    ls = [0, 0.004, 0.010, 0.018, 0.028, 0.045, 0.070, 0.095, 0.120, 0.140, 0.155, 0.168, 0.177, 0.182, 0.184]
    wu = g.Pchip(ls, [.104, .098, .076, .056, .045, .039, .042, .046, .047, .050, .051, .047, .037, .022, .008])
    wv = g.Pchip(ls, [.158, .148, .112, .080, .060, .046, .049, .054, .050, .051, .051, .045, .034, .019, .006])
    for s, sd in ((-1, "L"), (1, "R")):
        geo, n = Geo(), 56
        up, q = np.array((0, 0, 1.0)), np.array((-0.866, -s * 0.5, 0))  # lean: forward and 30 degrees inboard
        ts = np.concatenate([np.linspace(0, 0.030, 14), np.linspace(0.034, 0.166, 40), np.linspace(0.169, 0.184, 9)])
        c, last, rs, fr = np.array((2.795, s * 0.890, CON_Z + 0.0005)), 0.0, [], []
        for h in ts:
            a = math.radians(42) * g.smoothstep(0.004, 0.060, h)
            d = q * math.sin(a) + up * math.cos(a)
            c = c + d * (h - last)
            last = h
            b = up * math.sin(a) - q * math.cos(a)  # upper face, towards the pilot
            f = Frame(c, np.cross(d, b), d)         # face frame: a to the right, b up the grip, n = upper face
            fr.append(f)
            w, v, ring = wu(h), wv(h), []
            for i in range(n):
                t = 2 * math.pi * (i + 0.5) / n
                x, y = math.cos(t), math.sin(t)
                k = 1.0
                if h > 0.047:
                    k -= 0.045 * math.exp(-(min(abs(t - 0.12), abs(t - math.pi + 0.12)) / 0.07) ** 2)  # seam
                    if y < 0 and h < 0.135:  # finger grooves below
                        k += 0.035 * y * (0.5 - 0.5 * math.cos((h - 0.047) / 0.022 * 2 * math.pi))
                p = 0.78 if y > 0 and h > 0.047 else 0.94
                ring.append((k * w / 2 * math.copysign(abs(x) ** p, x), 0, k * v / 2 * math.copysign(abs(y) ** p, y)))
            rs.append(f(ring))
        m, fs, mt = len(rs), [], []
        for r in range(m - 1):
            for i in range(n):
                fs.append((r * n + i, r * n + (i + 1) % n, (r + 1) * n + (i + 1) % n, (r + 1) * n + i))
                t = 2 * math.pi * (i + 1) / n
                top = 0.12 < t < math.pi - 0.11
                mt.append("ck_console" if ts[r] < 0.0465 else "ck_brushed" if top and ts[r] < 0.175 else "ck_seat")
        geo.add(np.concatenate(rs), fs + [tuple(range((m - 1) * n, m * n))], mt + ["ck_seat"])
        skin = BVHTree.FromPolygons(np.concatenate(rs).tolist(), fs)
        # thread along the leather next to the seam
        for i in (n - 1, n // 2):
            path = [Vector(rs[r][i]) + Vector(fr[r].m[2]) * -0.0004 for r in range(m) if 0.052 < ts[r] < 0.165]
            for k in range(0, len(path) - 1):
                for e in (0.05, 0.55):
                    geo.tube([path[k].lerp(path[k + 1], e), path[k].lerp(path[k + 1], e + 0.36)], 0.00045, "ck_stitch",
                             5)

        def face(h, u=0.0):
            j = int(np.argmin(abs(ts - h)))
            return fr[j].at(u, h - ts[j], wv(h) / 2)

        # ribbed cone hat switch
        f = face(0.150)
        geo.lathe(f, [(0.0132, -0.004), (0.0132, 0.0008), (0.0122, 0.0016), (0.0112, 0.0004)], "ck_bezel", 36)
        t, k = np.arange(36) * math.pi / 18, np.where(np.arange(36) % 2, 1.0, 0.88)
        cone = lambda r, w, q: [(r * a * math.cos(b), r * a * math.sin(b), w) for a, b in zip(k if q else np.full(36, 0.92), t)]  # noqa: E731
        geo.rings(f, [cone(0.0108, 0, 1), cone(0.0100, 0.0030, 1), cone(0.0068, 0.0110, 1), cone(0.0064, 0.0122, 0),
                      cone(0.0050, 0.0130, 0)],
                  "plastic_black")
        # recessed disconnect button
        f = face(0.118)
        geo.lathe(f, [(0.0105, -0.004), (0.0105, 0.0014), (0.0094, 0.0022), (0.0082, 0.0018), (0.0078, -0.001)],
                  "ck_bezel", 32, caps=(False, False))
        geo.lathe(f, [(0.0076, -0.003), (0.0076, 0.0004), (0.0064, 0.0010)], "ck_red", 32)
        f, first = face(0.1010), len(geo.v)
        geo.text(f, "AP DISC", 0, 0, 0.0036, "gap")
        geo.drape(first, skin, -f.m[2])
        # push-to-talk trigger below the head
        f = face(0.146)
        under = Frame(f((0, 0, -wv(0.146) + 0.001))[0], -f.m[0], f.m[1])
        geo.rect(under, 0, 0, 0.016, 0.026, -0.006, 0.0040, "ck_key", 0.005, 0.0025, 4)
        geo.finish(f"cockpit_sidestick_{sd}", coll, 40)


# ---------------------------------------------------------------- rudder pedals
def _pedals(coll):
    geo = Geo()
    for s in (-1, 1):
        for d in (-0.098, 0.098):
            y = s * 0.53 + d
            f = Frame((2.075, y, -0.485), (0, 1, 0), (-0.42, 0, 0.907))
            geo.rect(f, 0, 0, 0.104, 0.200, -0.004, 0.006, "aluminium", 0.012, 0.002, 3, True)
            for i in range(8):
                geo.rect(f, 0, -0.080 + i * 0.0225, 0.086, 0.0115, 0.0055, 0.0115, "rubber", 0.003, 0.0015)
            t = f.at(0, 0.103, 0.002, tilt=-14)  # toe brake
            geo.rect(t, 0, 0.034, 0.104, 0.064, -0.004, 0.006, "aluminium", 0.012, 0.002, 3, True)
            for i in range(2):
                geo.rect(t, 0, 0.024 + i * 0.022, 0.086, 0.0115, 0.0055, 0.0115, "rubber", 0.003, 0.0015)
            for e in (-1, 1):
                geo.rect(f, e * 0.0545, -0.02, 0.005, 0.140, -0.012, 0.018, "aluminium", 0.002, 0.0015, 2, True)
            geo.tube(_spline([f((0, 0.02, -0.004))[0], f((0, 0.03, -0.035))[0], (1.972, y, -0.33), (1.935, y, -0.18)],
                     8), 0.013, "steel_dark", 14)
            geo.lathe(Frame((1.935, y - 0.024, -0.18), (0, 0, 1), (1, 0, 0)), [(0.024, 0), (0.024, 0.048)],
                      "aluminium", 24)
        geo.tube([(1.935, s * 0.53 - 0.19, -0.18), (1.935, s * 0.53 + 0.19, -0.18)], 0.0145, "steel_dark", 20)
        for d in (-0.185, 0.0, 0.185):
            geo.rect(Frame((1.865, s * 0.53 + d, -0.18), (1, 0, 0), (0, 0, 1)), 0, 0, 0.19, 0.055, -0.006, 0.006,
                     "plastic_grey", 0.02, 0.0015, 2, True)
        # adjuster housing with folding crank
        b = Frame((1.99, s * 0.53, -0.59), (0, 1, 0), (0, 0, 1))
        geo.rect(b, 0, 0, 0.082, 0.215, -0.21, 0, "ck_console", 0.012, 0.005, 3)
        geo.lathe(b, [(0.020, 0), (0.020, 0.008), (0.012, 0.010), (0.010, 0.022)], "ck_silver", 28, 0, 0.045)
        geo.rect(b.at(0, 0.045, 0, rot=-35), 0.022, 0, 0.062, 0.013, 0.020, 0.026, "ck_silver", 0.006, 0.0015)
        geo.lathe(b.at(0, 0.045, 0, rot=-35), [(0.0085, 0.025), (0.0095, 0.045), (0.0070, 0.050)], "ck_red", 20,
                  0.046, 0)
        geo.text(b, "PEDAL ADJ", 0, 0.088, 0.0080)
        geo.ribbon(b, [(-0.022, 0.078), (0.022, 0.078)], 0.0012, 0.0006, "ck_legend")
    geo.finish("cockpit_rudder_pedals", coll)

# ---------------------------------------------------------------- head-up display, compass, visors, handles
def _roof_frame(x, y):
    """Frame on the headliner: a to starboard, b aft, facing down."""
    u, v = _trim_uv(round(x, 4), y=round(abs(y), 4))
    v = math.copysign(v, y)
    n = -TRIM.nrm(u, v)
    b = Vector((1, 0, 0))
    b = (b - n * b.dot(n)).normalized()
    return Frame(TRIM.pt(u, v), b.cross(n), b)


def _hud(coll):
    geo = Geo()
    # projector on the ceiling above the left seat, trimmed like the headliner
    f = _roof_frame(3.12, -0.475)
    lp = g.rounded_poly([(-0.082, -0.165), (0.082, -0.165), (0.102, 0.06), (0.080, 0.185), (-0.080, 0.185),
                         (-0.102, 0.06)],
                        [0.03, 0.03, 0.08, 0.05, 0.05, 0.08], 6)
    geo.plate(f, lp, -0.016, 0.074, "headliner", 0.026, 7)
    geo.plate(f, g.offset_loop(lp, 0.004), -0.016, 0.0035, "ck_bezel", 0.001)
    q = f.at(0, -0.095, 0.069, tilt=16)
    lens = lambda k, z: [(a * k, b * k, z) for a, b in g.superellipse(0, 0, 0.118, 0.084, 2.6, 40)]  # noqa: E731
    geo.rings(q, [lens(1.14, -0.01), lens(1.14, 0.007), lens(1.09, 0.010), lens(1.0, 0.010), lens(0.97, 0.002)],
              "ck_bezel", (False, False))
    geo.rings(q, [lens(0.99, 0.001), lens(0.8, 0.0045), lens(0.5, 0.0068), lens(0.15, 0.008)], "screen_off")
    # control head on the aft end
    p = f.at(0, 0.112, 0.0742)
    geo.rect(p, 0, 0, 0.112, 0.074, -0.004, 0.0025, "ck_plate", 0.006, 0.0008)
    p = p.at(0, 0, 0.0025)
    geo.text(p, "HUD", 0, 0.029, 0.0055)
    geo.knob(p, -0.034, 0.004, 0.0110, 0.014)
    geo.text(p, "BRT", -0.034, -0.017, 0.0032)
    for k, lab in enumerate(("MODE", "EVS", "DCLT", "CLEAR")):
        geo.button(p, 0.002 + 0.033 * (k % 2), 0.012 - 0.021 * (k // 2), 0.027, 0.014, lab)
    # frameless curved combiner in front of the eye point
    a = math.radians(20)
    c = Frame((2.868, -EYE[1], 0.604), (0, 1, 0), (-math.sin(a), 0, math.cos(a)))
    W, H, R, th = 0.190, 0.166, 0.60, 0.0055
    base = g.resample(g.rounded_rect(0, 0, W, H, 0.030, 8), 0.010)
    bow = lambda x, y: (x * x + y * y) / (2 * R)  # noqa: E731
    k, e = np.linspace(0.08, 0.993, 10), 0.0007
    rs = [[(x * t, y * t, bow(x * t, y * t)) for x, y in base] for t in k]
    rs += [[(x, y, bow(x, y) - e) for x, y in base], [(x, y, bow(x, y) - th + e) for x, y in base]]
    rs += [[(x * t, y * t, bow(x * t, y * t) - th) for x, y in base] for t in k[::-1]]
    gl = Geo()
    gl.rings(c, rs, "ck_combiner")
    gl.finish("cockpit_hud_combiner_glass", coll)
    # thin carrier along the top edge, one arm on the inboard side
    vt, sec = H / 2 + 0.0015, []
    for u in np.linspace(-0.074, 0.080, 24):
        t = 1 if -0.070 < u < 0.076 else 0.6
        sec.append([(u, vt + t * y, bow(u, H / 2) - th / 2 + t * z) for y,
                    z in g.rounded_rect(0, 0, 0.0085, 0.0125, 0.003, 3)])
    geo.rings(c, sec, "ck_bezel")
    top = bow(0.066, H / 2)
    geo.rect(c, 0.066, H / 2 + 0.009, 0.020, 0.024, top - 0.010, top + 0.006, "ck_bezel", 0.007, 0.003, 3, True)
    p0, p1 = c((0.066, H / 2 + 0.014, top - 0.002))[0], f((0.060, -0.150, 0.034))[0]
    m = (p0 + p1) / 2 + np.array((-0.026, 0, 0.010))
    geo.tube(_spline([p0, m, p1], 10), 0.0055, "ck_bezel", 16)
    geo.lathe(Frame(m - np.array((0, 0.0105, 0)), (0, 0, 1), (1, 0, 0)),
              [(0.0082, 0), (0.0090, 0.002), (0.0090, 0.019), (0.0082, 0.021)],
              "ck_bezel", 28)
    geo.lathe(Frame(m + np.array((0, 0.0105, 0)), (0, 0, 1), (1, 0, 0)), [(0.0060, 0), (0.0060, 0.0012)], "ck_silver",
              6)
    geo.finish("cockpit_hud", coll)


def _fittings(coll):
    """Visors, reading lights, loudspeakers and air outlets around the glazing."""
    geo, gl = Geo(), Geo()
    for s in (-1, 1):
        # visor stowed against the headliner
        f = _roof_frame(2.835, s * 0.372)
        lp = g.rounded_rect(0, 0, 0.150, 0.105, 0.016, 6)
        gl.plate(f, lp, 0.022, 0.0252, "ck_smoke", 0.0008, 1, True)
        geo.tube([(*q, 0.0236) for q in lp], 0.0030, "ck_bezel", 8, f, True)
        geo.tube([(-0.088, -0.058, 0.0236), (0.088, -0.058, 0.0236)], 0.0045, "ck_silver", 12, f)
        for u in (-0.082, 0.082):
            geo.rect(f, u, -0.058, 0.014, 0.018, -0.006, 0.030, "ck_bezel", 0.005, 0.002)
        # side window visor, folded up against the headliner behind the HUD projector
        w = wall_frame(3.430, s, z=0.865)
        lp = g.rounded_rect(0, 0, 0.200, 0.090, 0.016, 6)
        gl.plate(w, lp, 0.016, 0.0192, "ck_smoke", 0.0008, 1, True)
        geo.tube([(*q, 0.0176) for q in lp], 0.0030, "ck_bezel", 8, w, True)
        geo.tube([(-0.112, -0.0515, 0.0176), (0.112, -0.0515, 0.0176)], 0.0042, "ck_silver", 12, w)
        for u in (-0.108, 0.108):
            geo.rect(w, u, -0.0515, 0.013, 0.018, -0.010, 0.024, "ck_bezel", 0.005, 0.002)
        # small clip on the post between the panes
        (a0, a1), (b0, b1) = P.GLZ_POST
        x, z = g.lerp((a0 + a1) / 2, (b0 + b1) / 2, 0.30), g.lerp(P.GLZ_Z0, P.GLZ_Z1, 0.30)
        slope = (P.GLZ_Z1 - P.GLZ_Z0) / ((b0 + b1 - a0 - a1) / 2)
        u, v = P.FUS.uv_at_z(x, z, s)
        n = -TRIM.nrm(u, v)
        up = (TRIM.pt(u + 0.02, P.FUS.uv_at_z(x + 0.02, z + 0.02 * slope, s)[1]) - TRIM.pt(u, v)).normalized()
        w = Frame(TRIM.pt(u, v), up.cross(n), up)
        geo.rect(w, 0, 0, 0.016, 0.034, -0.004, 0.003, "ck_bezel", 0.007, 0.001)
        geo.rect(w, 0, 0.004, 0.009, 0.018, 0.002, 0.009, "ck_key", 0.004, 0.002)
        # reading light and air outlet
        f = _roof_frame(3.475, s * 0.470)
        geo.rect(f, 0, 0, 0.066, 0.128, -0.004, 0.004, "ck_console", 0.020, 0.002)
        geo.lathe(f, [(0.0245, 0.002), (0.0245, 0.007), (0.021, 0.009), (0.019, 0.004)], "ck_silver", 32, 0, 0.030,
                  (False, False))
        k = f.at(0, 0.030, 0.003, tilt=18)
        geo.lathe(k, [(0.0185, -0.004), (0.0180, 0.008), (0.0140, 0.013), (0.0125, 0.013)], "ck_bezel", 28,
                  caps=(False, False))
        geo.lathe(k, [(0.0125, 0.0115), (0.0060, 0.0135)], "ck_dome", 24)
        geo.gasper(f, 0, -0.030, 0.0155, 0.004)
        # loudspeaker
        f = _roof_frame(3.672, s * 0.200)
        geo.lathe(f, [(0.056, -0.004), (0.056, 0.003), (0.052, 0.005)], "plastic_light", 40)
        for r, n in ((0.008, 5), (0.017, 10), (0.026, 16), (0.035, 22), (0.044, 28)):
            for i in range(n):
                t = 2 * math.pi * i / n
                geo.lathe(f, [(0.0026, 0.0045), (0.0026, 0.0056)], "gap", 6, r * math.cos(t), r * math.sin(t))
    geo.finish("cockpit_fittings", coll)
    gl.finish("cockpit_visor_panes", coll)

# ---------------------------------------------------------------- crew seats
RAKE = math.radians(12)
BACK_O = np.array((0.046, 0.0, 0.398))


def _rake(p):
    """Seat back coordinates (x thickness, y, z along the back) to seat coordinates."""
    p = np.atleast_2d(np.asarray(p, float))
    c, s = math.cos(RAKE), math.sin(RAKE)
    return np.stack([p[:, 0] * c + p[:, 2] * s, p[:, 1], -p[:, 0] * s + p[:, 2] * c], 1) + BACK_O


def _sstep(a, b, x):
    t = np.clip((x - a) / (b - a), 0, 1)
    return t * t * (3 - 2 * t)


def _pad(name, size, coll, mat, shape, puff=0.25, n=3.2, seg=(16, 44, 48)):
    ob = g.cushion(name, (0, 0, 0), size, coll, _mat(mat), puff, n, None, seg)
    me = ob.data
    co = np.empty(len(me.vertices) * 3)
    me.vertices.foreach_get("co", co)
    me.vertices.foreach_set("co", shape(co.reshape(-1, 3)).ravel())
    me.update()
    return ob


def _tree(obs):
    v, f = [], []
    for ob in obs:
        k = len(v)
        v += [p.co.copy() for p in ob.data.vertices]
        f += [[i + k for i in q.vertices] for q in ob.data.polygons]
    return BVHTree.FromPolygons(v, f)


def _insert(geo, bvh, ray, w, h, r, seams=(), step=0.0055, thick=0.008):
    """Perforated leather insert with stitched cross seams, draped on the upholstery.

    ray(a, b) gives origin and direction for a point of the insert, seams are the b positions."""
    nu, nv = int(w / step), int(h / step)
    A, B = np.meshgrid(np.linspace(-w / 2, w / 2, nu), np.linspace(-h / 2, h / 2, nv))
    dx, dy = abs(A) - w / 2 + r, abs(B) - h / 2 + r
    sd = np.hypot(np.maximum(dx, 0), np.maximum(dy, 0)) + np.minimum(np.maximum(dx, dy), 0) - r
    quads = [(j, i) for j in range(nv - 1) for i in range(nu - 1) if sd[j:j + 2, i:i + 2].min() < -0.2 * step]
    gb, ga = np.gradient(sd, B[1, 0] - B[0, 0], A[0, 1] - A[0, 0])
    k = np.where(sd > -0.2 * step, sd / np.maximum(np.hypot(ga, gb), 0.5), 0)  # clean rim on the outline
    A, B, sd = A - ga * k, B - gb * k, np.where(k != 0, 0, sd)
    e = np.clip(-sd / 0.016, 0, 1)
    lift = thick * np.sqrt(1 - (1 - e) ** 2)
    for q in seams:
        lift = lift - 0.0050 * np.exp(-((B - q) / 0.0060) ** 2) * e
    lift = np.where(sd < 0, lift, -0.0015)
    pts = np.empty((nv, nu, 3))
    for j in range(nv):
        for i in range(nu):
            o, d = ray(A[j, i], B[j, i])
            pts[j, i] = bvh.ray_cast(Vector(o), Vector(d))[0] - Vector(d) * lift[j, i]
    geo.add(pts.reshape(-1, 3), [(j * nu + i, j * nu + i + 1, (j + 1) * nu + i + 1, (j + 1) * nu + i) for j,
                                 i in quads], "ck_seat")

    def on(a, b):
        """Point and outward normal of the insert at pad coordinates."""
        x, y = (a / w + 0.5) * (nu - 1), (b / h + 0.5) * (nv - 1)
        i, j = min(int(x), nu - 2), min(int(y), nv - 2)
        x, y = x - i, y - j
        p = pts[j, i] * (1 - x) * (1 - y) + pts[j, i + 1] * x * (1 - y) + pts[j + 1, i] * (1 - x) * y + pts[j + 1,
            i + 1] * x * y
        n = np.cross(pts[j, i + 1] - pts[j, i], pts[j + 1, i] - pts[j, i])
        return p, n / np.linalg.norm(n)

    out = np.asarray(ray(0, 0)[1], float)
    sign = -1 if np.dot(on(0, 0)[1], out) > 0 else 1
    inside = lambda a, b, m: math.hypot(max(abs(a) - w / 2 + r, 0), max(abs(b) - h / 2 + r, 0)) - r < -m \
        and abs(a) < w / 2 - m and abs(b) < h / 2 - m  # noqa: E731
    vs, fs, pitch = [], [], 0.0062
    hexa = np.array([(math.cos(q), math.sin(q)) for q in np.arange(6) * math.pi / 3]) * 0.00095
    for j in range(int(h / pitch / 0.866) + 1):
        for i in range(int(w / pitch) + 1):
            a, b = (i + 0.5 * (j % 2)) * pitch - w / 2, j * pitch * 0.866 - h / 2
            if not inside(a, b, 0.016) or any(abs(b - q) < 0.0115 for q in seams):
                continue
            p, n = on(a, b)
            n = n * sign
            s = np.cross(n, (0.0, 1.0, 0.0))
            s /= np.linalg.norm(s)
            k = len(vs)
            vs += [p + n * 0.0006 + s * x + np.cross(n, s) * y for x, y in hexa]
            fs.append(tuple(range(k, k + 6)))
    geo.add(vs, fs, "ck_hole", False)

    def thread(path, n):
        def at(t):
            p, q = on(*path(t))
            return Vector(p + q * sign * 0.0004)
        _stitches(geo, at, n, (0, 0, 0))

    for q in seams:
        for d in (-0.0072, 0.0072):
            thread(lambda t: (g.lerp(-w / 2 + 0.014, w / 2 - 0.014, t), q + d), int(w / 0.0068))  # noqa: B023
    rim = g.resample(g.rounded_rect(0, 0, w - 0.020, h - 0.020, r - 0.010, 6), 0.004)
    thread(lambda t: rim[int(t * len(rim)) % len(rim)], int((w + h) * 2 / 0.0076))


def _strap(geo, bvh, keys, w, n=60, mat="ck_web", lift=0.0030, span=None):
    """Webbing draped over the seat. keys: (origin, direction) of the rays along the strap. Returns centre frames.

    span: (first, last) key between which the strap hangs free in a smooth curve."""
    t = np.linspace(0, len(keys) - 1, n)
    idx = np.arange(len(keys))
    O = np.stack([np.interp(t, idx, [k[0][c] for k in keys]) for c in range(3)], 1)
    D = np.stack([np.interp(t, idx, [k[1][c] for k in keys]) for c in range(3)], 1)
    D /= np.linalg.norm(D, axis=1)[:, None]

    def cast(o, d):
        h = bvh.ray_cast(Vector(o), Vector(d))[0]
        return np.array(h) if h else None

    def smooth(q):
        for _ in range(4):
            q[1:-1] = (q[:-2] + 2 * q[1:-1] + q[2:]) / 4
        return q

    mid = [cast(o, d) for o, d in zip(O, D)]
    keep = [i for i, m in enumerate(mid) if m is not None]
    mid, D, n = smooth(np.array([mid[i] for i in keep])), D[keep], len(keep)
    O = O[keep]
    T = np.gradient(mid, axis=0)
    side = np.cross(T, D)
    side /= np.linalg.norm(side, axis=1)[:, None]
    rows = []
    for k in np.linspace(-1, 1, 5):
        q = [cast(o + s * k * w / 2, d) for o, s, d in zip(O, side, D)]
        rows.append(smooth(smooth(np.array([a if a is not None else m + s * k * w / 2 for a, m,
                    s in zip(q, mid, side)]))))
    if span:
        i0, i1 = (int(np.searchsorted(t[keep], q)) for q in span)
        s = np.linspace(0, 1, i1 - i0 + 1)[:, None]
        for r in rows + [mid]:
            a, b = r[i0].copy(), r[i1].copy()
            k = np.linalg.norm(b - a) * 1.25
            ta, tb = r[i0] - r[i0 - 4], r[i1 + 4] - r[i1]
            ta, tb = ta / np.linalg.norm(ta) * k, tb / np.linalg.norm(tb) * k
            r[i0:i1 + 1] = ((2 * s ** 3 - 3 * s ** 2 + 1) * a + (s ** 3 - 2 * s ** 2 + s) * ta
                            + (3 * s ** 2 - 2 * s ** 3) * b + (s ** 3 - s ** 2) * tb)
        n0, n1 = D[i0].copy(), D[i1].copy()
        q = _sstep(0, 1, s)
        D[i0:i1 + 1] = (1 - q) * n0 + q * n1
        D[i0:i1 + 1] /= np.linalg.norm(D[i0:i1 + 1], axis=1)[:, None]
    up = [r - D * (lift + 0.0016) for r in rows]
    lo = [r - D * (lift - 0.0004) for r in rows]
    geo.rings(WORLD, [[u[i] for u in up] + [q[i] for q in reversed(lo)] for i in range(n)], mat)
    return [Frame(up[2][i], side[i], np.cross(-D[i], side[i])) for i in range(n)]


def _seat(coll):
    c = g.collection("cockpit_seats", coll)
    # upholstery

    def cushion(p):
        x, y, z = p.T
        w = np.clip(z / 0.04, 0, 1)
        z = z + w * (0.024 * _sstep(0.58, 0.92, abs(y) / 0.23) - 0.010 * (1 - np.clip(abs(y) / 0.15, 0, 1) ** 2))
        z = z - 0.050 * np.clip((-x - 0.08) / 0.17, 0, 1) ** 2 + 0.012 * _sstep(0.10, 0.25, x)
        y = y * (1 - 0.05 * _sstep(-0.05, -0.25, x))
        return np.stack([x - 0.250, y, z + 0.402], 1)

    def back(p):
        x, y, z = p.T
        w = np.clip(-x / 0.035, 0, 1)
        x = x - w * (0.032 * _sstep(0.56, 0.92, abs(y) / 0.23) * (1 - 0.65 * _sstep(0.10, 0.31,
                     z)) + 0.013 * np.exp(-((z + 0.16) / 0.09) ** 2)
                     - 0.008 * (1 - np.clip(abs(y) / 0.15, 0, 1) ** 2))
        y = y * (1 - 0.24 * _sstep(0.02, 0.33, z) + 0.02 * _sstep(-0.1, -0.33, z))
        return _rake(np.stack([x, y, z + 0.335], 1))

    def shell(p):
        x, y, z = p.T
        y = y * (1 - 0.24 * _sstep(0.02, 0.33, z))
        x = x + 0.030 * (abs(y) / 0.23) ** 2 * -1
        return _rake(np.stack([x + 0.072, y, z + 0.335], 1))

    def head(p):
        x, y, z = p.T
        x = x - 0.022 * _sstep(0.45, 1.0, abs(y) / 0.135) + 0.02 * (z / 0.085) ** 2 * (x < 0) * 0.4
        return _rake(np.stack([x + 0.012, y, z + 0.790], 1))

    q = _pad("cockpit_seat_cushion", (0.50, 0.46, 0.118), c, "ck_seat", cushion, 0.2, 3.4, (48, 44, 12))
    b = _pad("cockpit_seat_back", (0.108, 0.46, 0.665), c, "ck_seat", back, 0.2, 3.4, (12, 44, 60))
    h = _pad("cockpit_seat_headrest", (0.088, 0.270, 0.172), c, "ck_seat", head, 0.35, 2.6, (12, 30, 22))
    s = _pad("cockpit_seat_shell", (0.052, 0.468, 0.640), c, "ck_console", shell, 0.1, 5.0, (6, 30, 40))
    ray_b = lambda y, z: (_rake((-0.35, y * (1 - 0.13 * g.smoothstep(0.0, 0.3, z)), z + 0.335))[0],  # noqa: E731
                          (math.cos(RAKE), 0, -math.sin(RAKE)))
    geo = Geo()
    _insert(geo, _tree([b]), ray_b, 0.285, 0.575, 0.045, (-0.19, -0.095, 0.0, 0.095, 0.19))
    _insert(geo, _tree([h]), lambda y, z: (_rake((-0.3, y, z + 0.790))[0], (math.cos(RAKE), 0, -math.sin(RAKE))), 0.205,
            0.125, 0.040)
    ib = geo.finish("cockpit_seat_insert_back", c, 180)
    geo = Geo()
    _insert(geo, _tree([q]), lambda a, x: ((x - 0.245, a, 0.8), (0, 0, -1)), 0.285, 0.425, 0.045, (-0.105, 0.0, 0.105))
    iq = geo.finish("cockpit_seat_insert_base", c, 180)
    # harness: shoulder straps over back and cushion, lap belt over the cushion only
    geo, bvh, low = Geo(), _tree([q, b, ib, iq]), _tree([q, iq])
    dn, ft = np.array((0, 0, -1.0)), np.array((math.cos(RAKE), 0, -math.sin(RAKE)))
    B = lambda x, y, z: _rake((x, y, z))[0]  # noqa: E731
    bx = -0.150
    for e in (-1, 1):
        keys = [(B(0.030, e * 0.060, 1.0), _rake((0, 0, -1))[0] - BACK_O),
                (B(-0.02, e * 0.060, 1.0), _rake((0.1, 0, -1))[0] - BACK_O),
                (B(-0.25, e * 0.062, 0.80), _rake((1, 0, -0.75))[0] - BACK_O), (B(-0.30, e * 0.064, 0.56), ft),
                (B(-0.30, e * 0.066, 0.40), ft),
                (B(-0.30, e * 0.066, 0.22), ft), (B(-0.30, e * 0.064, 0.11), ft + dn * 0.35),
                ((-0.20, e * 0.058, 0.72), ft * 0.7 + dn),
                ((-0.115, e * 0.046, 0.8), dn), ((bx + 0.022, e * 0.018, 0.8), dn)]
        fr = _strap(geo, bvh, keys, 0.045, 110, span=(5.2, 7.75))
        a = fr[46]
        geo.rect(a, 0, 0, 0.056, 0.030, -0.001, 0.0032, "ck_silver", 0.004, 0.001)
        geo.rect(a, 0, 0, 0.044, 0.007, 0.002, 0.0062, "steel_dark", 0.003, 0.001)
        keys = [((-0.080, e * 0.50, 0.380), (0, -e, 0)), ((-0.082, e * 0.50, 0.420), (0, -e, -0.1)),
                ((-0.090, e * 0.42, 0.62), (0, -e * 0.7, -0.7)),
                ((-0.110, e * 0.200, 0.8), dn), ((-0.135, e * 0.120, 0.8), dn), ((bx - 0.004, e * 0.020, 0.8), dn)]
        fr = _strap(geo, low, keys, 0.045, 64)
        geo.rect(fr[40], 0, 0, 0.054, 0.028, -0.001, 0.0032, "ck_silver", 0.004, 0.001)
        geo.rect(Frame((-0.080, e * 0.236, 0.352), (-e, 0, 0), (0, 0, 1)), 0, 0, 0.040, 0.060, -0.004, 0.003,
                 "ck_silver", 0.012, 0.001)
    keys = [((-0.330, 0, 0.8), dn), ((-0.25, 0, 0.8), dn), ((bx - 0.018, 0, 0.8), dn)]
    fr = _strap(geo, bvh, keys, 0.040, 30)
    geo.rect(fr[1], 0, 0, 0.056, 0.014, -0.003, 0.003, "ck_bezel", 0.005, 0.001)
    z = bvh.ray_cast(Vector((bx, 0, 0.8)), Vector(dn))[0].z
    f = Frame((bx, 0, z + 0.004), (0, 1, 0), (-1, 0, 0))
    for ang, dd in ((0, 0.040), (128, 0.040), (-128, 0.040), (68, 0.042), (-68, 0.042)):
        t = f.at(rot=180 + ang)
        geo.rect(t, 0, dd, 0.036, 0.030, -0.001, 0.0030, "ck_silver", 0.005, 0.001)
    geo.lathe(f, [(0.031, 0), (0.031, 0.009), (0.028, 0.013), (0.021, 0.0135)], "ck_silver", 40)
    geo.lathe(f, [(0.0215, 0.013), (0.0215, 0.018), (0.0195, 0.0205), (0.010, 0.021)], "ck_bezel", 36)
    for a in (45, 135):
        geo.rect(f.at(rot=a), 0, 0, 0.040, 0.0060, 0.0195, 0.0245, "ck_red", 0.0025, 0.001)
    ha = geo.finish("cockpit_seat_harness", c, 40)
    st = _seat_frame(c)
    for ob in (q, b, h, s):
        ob.data.set_sharp_from_angle(angle=math.pi)
    for ob in (q, b, h, s, ib, iq, ha, st):
        ob.location = (SEAT_X, -EYE[1], P.FLOOR_Z)
        stem = ob.name
        ob.name = stem + "_L"
        g.instance(ob, stem + "_R", c, (SEAT_X, EYE[1], P.FLOOR_Z))
    # rails on the floor
    geo = Geo()
    for sd in (-1, 1):
        for d in (-0.165, 0.165):
            y = sd * EYE[1] + d
            f = Frame((0, 0, 0), (0, 1, 0), (0, 0, 1))
            pr = [(-0.020, 0), (0.020, 0), (0.020, 0.004), (0.011, 0.005), (0.011, 0.012), (0.004, 0.012),
                  (0.004, 0.006), (-0.004, 0.006),
                  (-0.004, 0.012), (-0.011, 0.012), (-0.011, 0.005), (-0.020, 0.004)]
            geo.plate(f, [(y + a, P.FLOOR_Z + b) for a, b in pr], 2.70, 3.585, "aluminium", 0)
            for x in np.arange(2.72, 3.58, 0.0254):
                geo.lathe(Frame((x, y, P.FLOOR_Z), (1, 0, 0), (0, 1, 0)), [(0.0070, 0.0050), (0.0070, 0.0066)], "gap",
                          12)
            for x in (2.702, 3.583):
                geo.rect(Frame((x, y, P.FLOOR_Z), (1, 0, 0), (0, 1, 0)), 0, 0, 0.022, 0.044, 0, 0.016,
                         "plastic_black", 0.004, 0.003)
    geo.finish("cockpit_seat_rails", c)


def _seat_frame(c):
    """Everything on the seat that is not upholstery, in seat coordinates."""
    geo = Geo()
    up = lambda x, y, z: Frame((x, y, z), (0, 1, 0), (-1, 0, 0))  # noqa: E731
    for e in (-1, 1):
        for x in (-0.36, -0.02):
            geo.rect(up(x, e * 0.165, 0), 0, 0, 0.050, 0.085, 0.0125, 0.046, "steel_dark", 0.006, 0.003)
            geo.lathe(Frame((x, e * 0.190, 0.032), (-e, 0, 0), (0, 0, 1)), [(0.008, 0), (0.008, 0.006)], "ck_silver", 6)
        geo.rect(up(-0.19, e * 0.165, 0), 0, 0, 0.036, 0.44, 0.044, 0.078, "plastic_grey", 0.008, 0.004, 3)
    geo.rect(up(-0.19, 0, 0), 0, 0, 0.34, 0.34, 0.050, 0.088, "plastic_grey", 0.030, 0.006, 3)
    # height column under a rubber gaiter
    rs = []
    for k in range(15):
        w = 0.270 + (0.018 if k % 2 else 0) - 0.0016 * k
        rs.append([(*p, 0.088 + 0.0142 * k) for p in g.rounded_rect(-0.19, 0, w, w, 0.045, 5)])
    geo.rings(WORLD, rs, "rubber")
    pan = g.rounded_poly([(-0.49, -0.200), (0.03, -0.228), (0.03, 0.228), (-0.49, 0.200)], [0.06, 0.03, 0.03, 0.06], 6)
    geo.plate(WORLD, pan, 0.285, 0.352, "ck_console", 0.016, 4, True)
    # recline brackets and headrest posts
    for e in (-1, 1):
        f = Frame((0, e * 0.231, 0), (-e, 0, 0), (0, 0, 1))
        lp = g.rounded_poly([(e * 0.045, 0.300), (e * -0.075, 0.300), (e * -0.165, 0.560), (e * -0.095, 0.575)],
                            [0.02, 0.02, 0.025, 0.025], 5)
        geo.plate(f, lp, -0.006, 0.006, "steel_dark", 0.0015, 2, True)
        geo.lathe(f, [(0.026, 0.004), (0.026, 0.012), (0.022, 0.015)], "ck_silver", 32, -e * 0.045, 0.395)
        geo.tube([_rake((0.018, e * 0.085, 0.64))[0], _rake((0.018, e * 0.085, 0.76))[0]], 0.0065, "ck_silver", 14)
        # arm rest: pivot at the seat back, sculpted pad, angle wheel under the front end
        a = Frame((0.085, e * 0.250, 0.640), (0, 1, 0), (-1, 0, 0.03))
        geo.lathe(Frame((0.085, e * 0.226, 0.640), (-e, 0, 0), (0, 0, 1)), [(0.027, -0.012), (0.027, 0.004)],
                  "steel_dark", 32)
        geo.rect(a, 0, 0.165, 0.030, 0.360, -0.020, 0.006, "ck_console", 0.012, 0.004, 3, True)
        geo.rect(a, 0, 0.190, 0.054, 0.330, 0.004, 0.040, "ck_seat", 0.026, 0.014, 6, True, 8)
        w = Frame(a((0, 0.300, -0.026))[0], (0, 0, 1), (1, 0, 0))
        geo.knob(w.at(0, 0, -0.008), 0, 0, 0.0135, 0.016, "ck_key", 24, mark=False, skirt=False)
    # adjustment levers under the front edge, lumbar wheel on the side
    for y, col, L in ((-0.150, "ck_red", 0.055), (-0.095, "plastic_black", 0.045), (0.110, "plastic_black", 0.050),
                      (0.160, "ck_yellow", 0.050)):
        geo.tube(_spline([(-0.40, y, 0.262), (-0.475, y, 0.258), (-0.500, y, 0.262), (-0.505 - L * 0.2, y, 0.275)],
                 6), 0.0048, "ck_silver", 10)
        geo.rect(Frame((-0.508 - L * 0.2, y, 0.280), (0, 1, 0), (0, 0, 1)), 0, 0, 0.034, 0.020, -0.006, 0.006, col,
                 0.008, 0.004, 3, True)
    for x in (-0.13, -0.21):
        geo.knob(Frame((x, 0.217, 0.322), (-1, 0, 0), (0, 0, 1)), 0, 0, 0.022, 0.018, "ck_key", 32, mark=False)
    # rear of the shell: life vest pouch, map pocket, handle, reel cover
    r = Frame(_rake((0.0965, 0, 0))[0], (0, 1, 0), _rake((0, 0, 1))[0] - BACK_O)
    geo.rect(r, 0, 0.125, 0.300, 0.150, -0.012, 0.050, "ck_shield", 0.030, 0.016, 5)
    geo.rect(r, 0, 0.178, 0.306, 0.060, 0.030, 0.054, "ck_seat", 0.022, 0.008, 4)
    geo.rect(r, 0, 0.150, 0.030, 0.034, 0.045, 0.0565, "ck_red", 0.005, 0.002)
    geo.rect(r, 0, 0.098, 0.150, 0.026, 0.045, 0.0508, "ck_yellow", 0.004, 0.0005)
    geo.text(r, "LIFE VEST", 0, 0.098, 0.0125, "gap", off=0.0514)
    geo.rect(r, 0, 0.330, 0.270, 0.190, -0.012, 0.014, "ck_seat", 0.025, 0.007, 4)
    geo.rect(r, 0, 0.415, 0.258, 0.014, 0.006, 0.0165, "ck_bezel", 0.006, 0.002)
    lp = g.resample(g.rounded_rect(0, 0.325, 0.248, 0.165, 0.018, 5), 0.0066)
    for i in range(0, len(lp) - 1, 2):
        geo.tube([(*lp[i], 0.0140), (*lp[i + 1], 0.0140)], 0.0005, "ck_stitch", 5, r)
    geo.rect(r, 0, 0.560, 0.150, 0.075, -0.012, 0.018, "plastic_grey", 0.020, 0.008, 4)
    for e in (-1, 1):
        geo.rect(r, e * 0.040, 0.605, 0.050, 0.006, 0.000, 0.012, "gap", 0.002, 0.0005)
    geo.tube(_spline([(-0.085, 0.470, 0.000), (-0.080, 0.470, 0.022), (-0.055, 0.470, 0.030), (0.055, 0.470, 0.030),
             (0.080, 0.470, 0.022),
                      (0.085, 0.470, 0.000)], 6), 0.0075, "ck_bezel", 12, r)
    return geo.finish("cockpit_seat_frame", c)

# ---------------------------------------------------------------- cabinets behind the seats
CAB_Y = {1: 0.36, -1: 0.42}          # inboard faces; the port one is set back for the folded jump seat


def _cabinet(geo, s):
    y0, rs = CAB_Y[s], []
    for x, d in ((CAB_X, 0.006), (CAB_X + 0.006, 0.0), (3.78, 0.0), (AFT - 0.004, 0.0)):
        yt = 0.80
        sec = [(y0 + d, P.FLOOR_Z), (y0 + d, roof(x, y0) - 0.012 - d), (y0 + 0.008 + d, roof(x, y0) - 0.004 - d)]
        sec += [(y, roof(x, y) - 0.004 - d) for y in np.linspace(y0 + 0.06, yt, 9)]
        sec += [(wall(x, z) - 0.004 - d, z) for z in np.linspace(roof(x, yt) - 0.05, P.FLOOR_Z, 14)]
        rs.append([(x, s * a, b) for a, b in sec])
    geo.rings(WORLD, rs, "ck_cabinet")


def _door(geo, f, u0, u1, v0, v1, label="", latch=1, mat="ck_cabinet"):
    """Flush door with shadow gap, paddle latch and hinges."""
    u, v, w, h = (u0 + u1) / 2, (v0 + v1) / 2, u1 - u0, v1 - v0
    geo.rect(f, u, v, w, h, -0.001, 0.0008, "gap", 0.010, 0)
    geo.rect(f, u, v, w - 0.006, h - 0.006, 0, 0.006, mat, 0.008, 0.0016)
    lu = u + latch * (w / 2 - 0.028)
    geo.rect(f, lu, v, 0.026, 0.060, 0.005, 0.0075, "ck_bezel", 0.006, 0.0006)
    geo.rect(f, lu, v + 0.006, 0.016, 0.036, 0.007, 0.0115, "ck_silver", 0.004, 0.0015)
    for d in (-0.32, 0.32):
        geo.rect(f, u - latch * (w / 2 - 0.004), v + d * h, 0.010, 0.040, 0.004, 0.0085, "ck_silver", 0.003, 0.001)
    if label:
        geo.text(f, label, u - latch * 0.01, v + h / 2 - 0.022,
                 min(0.0085, (w - 0.08) / max(S.layout(label, 1)[1], 1e-6)), "gap", off=0.0066)


def _aft(coll):
    geo = Geo()
    for s in (-1, 1):
        _cabinet(geo, s)
    # starboard front: circuit breaker panel
    f = Frame((CAB_X, 0, 0), (0, -1, 0), (0, 0, 1))
    geo.rect(f, -0.610, 0.360, 0.420, 0.620, -0.001, 0.004, "ck_panel", 0.010, 0.0015)
    p = f.at(0, 0, 0.004)
    names = ("FCS", "ESS DC", "AVIONICS", "L MAIN", "R MAIN", "FUEL", "ENGINE", "LIGHTS", "ECS")
    for r in range(9):
        v = 0.630 - r * 0.0665
        n = 9 if r > 0 else 7
        geo.group(p, names[r], -0.610 - n * 0.0205, -0.610 + n * 0.0205, v + 0.0225, 0.0050)
        for k in range(n):
            u = -0.610 + (k - (n - 1) / 2) * 0.042
            out = (r * 7 + k * 5) % 23 == 0
            geo.lathe(p, [(0.0082, 0), (0.0082, 0.0032), (0.0066, 0.0042)], "ck_silver", 12, u, v)
            geo.lathe(p, [(0.0050, 0.004), (0.0050, 0.0125 if out else 0.0088), (0.0042, 0.0135 if out else 0.0098)],
                      "ck_bezel", 12, u, v)
            if out:
                geo.lathe(p, [(0.0052, 0.0042), (0.0052, 0.0075)], "ck_legend", 12, u, v)
            geo.text(p, ("5", "7.5", "10", "3", "15")[(r + k) % 5], u, v - 0.0135, 0.0042)
    for u in (-0.808, -0.412):
        for v in (0.065, 0.655):
            geo.screw(p, u, v, 0, 0.0035)
    _door(geo, f, -0.800, -0.385, -0.300, 0.030, "NAV KIT", -1)
    # port front: document stowage and extinguisher
    _door(geo, f, 0.440, 0.830, 0.380, 0.660, "CHARTS")
    _door(geo, f, 0.440, 0.830, 0.075, 0.370, "EMERGENCY EQUIPMENT")
    _door(geo, f, 0.440, 0.830, -0.250, 0.065, "OXYGEN")
    b = [(0.030, 0), (0.044, 0.006), (0.046, 0.018), (0.046, 0.225), (0.042, 0.250), (0.028, 0.268), (0.017, 0.274),
         (0.017, 0.290)]
    up = Frame((CAB_X - 0.060, -0.690, -0.655), (0, -1, 0), (1, 0, 0))
    geo.lathe(up, b, "ck_red", 36)
    geo.lathe(up, [(0.019, 0.288), (0.019, 0.312), (0.012, 0.318)], "ck_silver", 24)
    geo.rect(up, 0.028, 0, 0.090, 0.018, 0.316, 0.328, "ck_bezel", 0.007, 0.003, 3, True)
    for v in (0.055, 0.205):
        geo.lathe(up, [(0.0475, v), (0.0475, v + 0.020)], "ck_bezel", 36)
        geo.rect(up, 0, 0.040, 0.050, 0.044, v, v + 0.020, "ck_bezel", 0.004, 0.001)
    lab = Frame(up((0, -0.0462, 0.125))[0], (0, -1, 0), (0, 0, 1))
    geo.rect(lab, 0, 0, 0.036, 0.055, -0.004, 0.0010, "plastic_light", 0.003, 0.0004)
    geo.text(lab, "HALON", 0, 0.016, 0.0062, "gap", off=0.0016)
    # starboard inboard face: storage doors and coat hook
    f = Frame((0, CAB_Y[1], 0), (1, 0, 0), (0, 0, 1))
    x0, x1 = CAB_X + 0.018, AFT - 0.018
    _door(geo, f, x0, x1, 0.52, 0.94, "CREW")
    _door(geo, f, x0, x1, -0.02, 0.50, "MANUALS")
    _door(geo, f, x0, x1, -0.64, -0.04, "STOWAGE")
    # port inboard face, above and below the jump seat
    f = Frame((0, -CAB_Y[-1], 0), (-1, 0, 0), (0, 0, 1))
    _door(geo, f, -x1, -x0, 0.60, 0.90, "BRIEFCASE")
    geo.finish("cockpit_cabinets", coll)
    _jump_seat(coll, f)


def _jump_seat(coll, f):
    """Observer's seat folded flat against the port cabinet."""
    geo = Geo()
    m = -(CAB_X + AFT) / 2
    geo.rect(f, m, -0.045, 0.312, 1.18, 0.0005, 0.012, "ck_console", 0.020, 0.003)
    for d in (-1, 1):
        geo.rect(f, m + d * 0.146, -0.045, 0.014, 1.14, 0.010, 0.026, "aluminium", 0.004, 0.002)
        geo.lathe(Frame(f((m + d * 0.146 - 0.012, -0.160, 0.032))[0], f.m[1], f.m[2]), [(0.017, 0), (0.017, 0.024)],
                  "ck_silver", 28)
        geo.tube([f((m + d * 0.128, -0.160, 0.034))[0], f((m + d * 0.128, 0.215, 0.060))[0]], 0.0065, "ck_silver", 12)
    geo.rect(f, m, 0.265, 0.262, 0.480, 0.011, 0.045, "ck_seat", 0.035, 0.014, 6, cs=8)      # back
    geo.rect(f, m, 0.045, 0.250, 0.350, 0.046, 0.054, "plastic_grey", 0.025, 0.003, 3, True)    # seat pan, folded up
    geo.rect(f, m, 0.045, 0.238, 0.338, 0.053, 0.074, "ck_seat", 0.030, 0.010, 5, cs=8)
    for v in (-0.045, 0.045, 0.135):
        geo.ribbon(f, [(m - 0.105, v), (m + 0.105, v)], 0.0014, 0.0745, "gap")
    geo.rect(f, m, 0.455, 0.200, 0.085, 0.040, 0.062, "ck_seat", 0.025, 0.010, 5, cs=8)        # head pad
    geo.rect(f, m, 0.232, 0.070, 0.018, 0.050, 0.080, "ck_red", 0.007, 0.004, 3)               # release strap
    geo.text(f, "PULL", m, 0.232, 0.0070, off=0.0806)
    geo.rect(f, m, -0.380, 0.235, 0.300, 0.011, 0.020, "ck_plate", 0.020, 0.002)               # fold-out leg frame
    leg = g.rounded_rect(m, -0.370, 0.180, 0.250, 0.030, 6)
    geo.tube([(*q, 0.028) for q in leg], 0.0085, "ck_silver", 12, f, True)
    for d in (-1, 1):  # stowed belts
        geo.rect(f, m + d * 0.060, 0.330, 0.040, 0.300, 0.0445, 0.0475, "ck_web", 0.004, 0.0005)
        geo.rect(f, m + d * 0.060, 0.270, 0.050, 0.026, 0.0470, 0.0510, "ck_silver", 0.004, 0.001)
    geo.finish("cockpit_jump_seat", coll)


# ---------------------------------------------------------------- lighting
def _lights(coll):
    c = g.collection("cockpit_lights", coll)

    def area(name, loc, to, size, energy, color=(1.0, 0.93, 0.84)):
        d = bpy.data.lights.new(name, "AREA")
        d.shape, d.size, d.size_y, d.energy, d.color = "RECTANGLE", size[0], size[1], energy, color
        ob = bpy.data.objects.new(name, d)
        ob.location = loc
        ob.rotation_euler = (Vector(to) - Vector(loc)).to_track_quat("-Z", "Y").to_euler()
        ob.visible_camera = False
        c.objects.link(ob)

    for s, sd in ((-1, "L"), (1, "R")):
        p = OH2((s * 0.190, 0.370, 0.012))[0]
        area(f"cockpit_light_dome_{sd}", p, (p[0] - 0.15, p[1], 0), (0.036, 0.036), 5.0)
        area(f"cockpit_light_panel_{sd}", (2.378, s * 0.36, 0.268), (2.31, s * 0.36, -0.02), (0.62, 0.012), 1.0)
        area(f"cockpit_light_footwell_{sd}", (2.20, s * 0.53, -0.030), (2.10, s * 0.53, -0.6), (0.30, 0.10), 3.2)
        area(f"cockpit_light_console_{sd}", (2.96, s * 0.875, 0.335), (2.90, s * 0.86, -0.06), (0.50, 0.03), 2.0)
        area(f"cockpit_light_wall_{sd}", (3.05, s * 0.296, 0.870), (2.95, s * 0.90, -0.10), (0.30, 0.02), 3.0)
    area("cockpit_light_pedestal", (OH_X[0] - 0.015, 0, OH_Z[0] - 0.028), (2.87, 0, -0.20), (0.10, 0.02), 1.8)
    area("cockpit_light_entry", (3.80, 0, 1.085), (3.78, 0, 0), (0.22, 0.22), 7.0)


def _images():
    W = S.WHITE
    return {
        "pfd_l": S.pfd("ck_pfd_captain"), "pfd_r": S.pfd("ck_pfd_copilot", copilot=True),
        "nav": S.navigation("ck_navigation"),
        "chart": S.chart_systems("ck_chart_systems"), "stby": S.standby("ck_standby_attitude"),
        "stby_nav": S.standby("ck_standby_compass", nav=True), "tc_home": S.tc_home("ck_tc_home", S.HOME_FLIGHT),
        "tc_sys": S.tc_home("ck_tc_systems", S.HOME_SYSTEMS, "SYSTEMS", 4), "tc_radio": S.tc_radio("ck_tc_radio"),
        "tc_fpl": S.tc_flightplan("ck_tc_flightplan"), "oh_main": S.overhead_main("ck_overhead_electrical"),
        "oh_fuel": S.overhead_small("ck_overhead_fuel", "FUEL", S.OVHD_FUEL),
        "oh_air": S.overhead_small("ck_overhead_air", "AIR / PRESS", S.OVHD_AIR),
        "win": S.windows("ck_guidance", [(f"{S.SEL_SPD}", W), (f"{S.SEL_HDG:03d}", W), ("----", W),
                                         (f"{S.SEL_ALT:05d}", W)]),
    }


def build(coll):
    img = _images()
    trim = _lining(coll)
    _structure(coll)
    _main_panel(coll, img)
    _glareshield(coll, img, trim)
    _pedestal(coll, img)
    _overhead(coll, img)
    _consoles(coll)
    _sidestick(coll)
    _pedals(coll)
    _hud(coll)
    _fittings(coll)
    _seat(coll)
    _aft(coll)
    _lights(coll)
