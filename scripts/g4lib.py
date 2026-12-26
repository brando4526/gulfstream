"""Geometry toolkit shared by all part builders. See README.md for the conventions."""
import math
import bpy
import bmesh
import numpy as np
from mathutils import Vector, Matrix
from mathutils.geometry import delaunay_2d_cdt

R0 = 1.35  # nominal radius that turns fuselage angles into arc metres


# ---------------------------------------------------------------- numerics
class Pchip:
    """Monotone cubic interpolation: no overshoot between control points."""

    def __init__(self, xs, ys):
        x = self.x = np.asarray(xs, float)
        y = self.y = np.asarray(ys, float)
        h = np.diff(x)
        d = np.diff(y) / h
        m = np.zeros_like(y)
        if len(x) == 2:
            m[:] = d[0]
        else:
            for i in range(1, len(x) - 1):
                if d[i - 1] * d[i] > 0:
                    w1, w2 = 2 * h[i] + h[i - 1], h[i] + 2 * h[i - 1]
                    m[i] = (w1 + w2) / (w1 / d[i - 1] + w2 / d[i])
            m[0] = self._end(h[0], h[1], d[0], d[1])
            m[-1] = self._end(h[-1], h[-2], d[-1], d[-2])
        self.m, self.h = m, h

    @staticmethod
    def _end(h0, h1, d0, d1):
        v = ((2 * h0 + h1) * d0 - h0 * d1) / (h0 + h1)
        if v * d0 <= 0:
            return 0.0
        if d0 * d1 < 0 and abs(v) > 3 * abs(d0):
            return 3 * d0
        return v

    def __call__(self, q):
        q = min(max(float(q), self.x[0]), self.x[-1])
        i = min(int(np.searchsorted(self.x, q, side="right")) - 1, len(self.h) - 1)
        i = max(i, 0)
        h = self.h[i]
        t = (q - self.x[i]) / h
        t2, t3 = t * t, t * t * t
        return ((2 * t3 - 3 * t2 + 1) * self.y[i] + (t3 - 2 * t2 + t) * h * self.m[i]
                + (-2 * t3 + 3 * t2) * self.y[i + 1] + (t3 - t2) * h * self.m[i + 1])


def lerp(a, b, t):
    return a + (b - a) * t


def smoothstep(a, b, x):
    t = min(max((x - a) / (b - a), 0.0), 1.0)
    return t * t * (3 - 2 * t)


# ---------------------------------------------------------------- surfaces
class Surface:
    """Parametric surface. fn(u, v) -> (x, y, z); u and v should be close to metres."""

    def __init__(self, fn, flip=False):
        self.fn, self.sign = fn, -1.0 if flip else 1.0

    def pt(self, u, v, off=0.0):
        p = Vector(self.fn(u, v))
        return p + self.nrm(u, v) * off if off else p

    def nrm(self, u, v, e=1e-3):
        du = Vector(self.fn(u + e, v)) - Vector(self.fn(u - e, v))
        dv = Vector(self.fn(u, v + e)) - Vector(self.fn(u, v - e))
        n = du.cross(dv)
        return (n.normalized() if n.length > 1e-14 else Vector((-1, 0, 0))) * self.sign

    def offset(self, off):
        return Surface(lambda u, v: self.pt(u, v, off), self.sign < 0)


class Fuselage(Surface):
    """Lofted body. u = x (m), v = angle from the crown * R0, positive to starboard.

    th (degrees): 0 crown, +90 starboard, -90 port, +-180 keel.
    Stations are rows of (x, half_width, z_top, z_bottom, z_maxwidth, n_top, n_bottom).
    """

    def __init__(self, rows):
        a = np.array(rows, float)
        s = np.sqrt(a[:, 0])  # sqrt spacing gives a properly rounded nose
        self.x0, self.x1 = a[0, 0], a[-1, 0]
        self._c = [Pchip(s, a[:, k]) for k in range(1, 7)]
        super().__init__(self._fn)

    def section(self, x):
        s = math.sqrt(min(max(x, self.x0), self.x1))
        return tuple(c(s) for c in self._c)

    def _fn(self, x, v):
        w, zt, zb, zm, nt, nb = self.section(x)
        th = v / R0
        sn, cs = math.sin(th), math.cos(th)
        h, n = (zt - zm, nt) if cs >= 0 else (zm - zb, nb)
        w, h = max(w, 1e-6), max(h, 1e-6)
        r = (abs(sn / w) ** n + abs(cs / h) ** n) ** (-1.0 / n)
        return (x, r * sn, zm + r * cs)

    def nrm(self, x, v, e=1e-3):
        if x <= self.x0 + 1e-6:
            return Vector((-1, 0, 0))
        e = min(e, (x - self.x0) * 0.5)
        n = Vector(self.fn(x, v + e)) - Vector(self.fn(x, v - e))
        n = n.cross(Vector(self.fn(x + e, v)) - Vector(self.fn(x - e, v)))
        n.normalize()
        p = Vector(self.fn(x, v))
        return n if n.dot(p - Vector((x, 0, self.section(x)[3]))) >= 0 else -n

    @staticmethod
    def v(th_deg):
        return math.radians(th_deg) * R0

    def at(self, x, th_deg, off=0.0):
        return self.pt(x, self.v(th_deg), off)

    def th_at_z(self, x, z, side=-1):
        """Angle (deg) where the skin is at height z. side -1 port, +1 starboard."""
        lo, hi = 0.0, 180.0
        for _ in range(50):
            mid = (lo + hi) / 2
            if self.fn(x, self.v(mid))[2] > z:
                lo = mid
            else:
                hi = mid
        return side * (lo + hi) / 2

    def uv_at_z(self, x, z, side=-1):
        return (x, self.v(self.th_at_z(x, z, side)))

    def halfwidth_at_z(self, x, z):
        return abs(self.pt(*self.uv_at_z(x, z, 1)).y)


# ---------------------------------------------------------------- 2D loops
def superellipse(cx, cy, w, h, n=2.0, seg=48):
    """Closed loop, full width w and height h. n=2 ellipse, 2.6 is a soft 'aircraft' oval."""
    out = []
    for i in range(seg):
        t = 2 * math.pi * i / seg
        c, s = math.cos(t), math.sin(t)
        out.append((cx + w / 2 * math.copysign(abs(c) ** (2 / n), c),
                    cy + h / 2 * math.copysign(abs(s) ** (2 / n), s)))
    return out


def rounded_poly(pts, r, seg=6):
    """Round the corners of a polygon. r is one radius or one per corner."""
    out, n = [], len(pts)
    rs = r if isinstance(r, (list, tuple)) else [r] * n
    for i in range(n):
        p0, p, p1 = (Vector(pts[(i + k) % n]).to_2d() for k in (-1, 0, 1))
        a, b = (p0 - p), (p1 - p)
        la, lb = a.length, b.length
        a, b = a / la, b / lb
        ang = math.acos(max(-1, min(1, a.dot(b))))
        if rs[i] <= 0 or ang > math.pi - 0.02:
            out.append((p.x, p.y))
            continue
        d = min(rs[i] / math.tan(ang / 2), la * 0.49, lb * 0.49)
        rr = d * math.tan(ang / 2)
        c = p + (a + b).normalized() * (rr / math.sin(ang / 2))
        s, e = p + a * d - c, p + b * d - c
        a0 = math.atan2(s.y, s.x)
        da = (math.atan2(e.y, e.x) - a0 + math.pi) % (2 * math.pi) - math.pi
        for k in range(seg + 1):
            t = a0 + da * k / seg
            out.append((c.x + rr * math.cos(t), c.y + rr * math.sin(t)))
    return out


def rounded_rect(cx, cy, w, h, r, seg=6):
    return rounded_poly([(cx - w / 2, cy - h / 2), (cx + w / 2, cy - h / 2),
                         (cx + w / 2, cy + h / 2), (cx - w / 2, cy + h / 2)], r, seg)


def resample(pts, step, closed=True):
    out, n = [], len(pts)
    for i in range(n if closed else n - 1):
        a, b = Vector(pts[i]), Vector(pts[(i + 1) % n])
        k = max(1, int(math.ceil((b - a).length / step)))
        out += [tuple(a.lerp(b, j / k)) for j in range(k)]
    if not closed:
        out.append(tuple(pts[-1]))
    return out


def poly_area(p):
    return sum(p[i][0] * p[(i + 1) % len(p)][1] - p[(i + 1) % len(p)][0] * p[i][1]
               for i in range(len(p))) / 2


def offset_loop(pts, d):
    """Move a closed 2D loop outwards by d (negative = inwards)."""
    s = 1 if poly_area(pts) > 0 else -1
    out, n = [], len(pts)
    for i in range(n):
        a, p, b = (Vector(pts[(i + k) % n]) for k in (-1, 0, 1))
        e0, e1 = (p - a), (b - p)
        n0 = Vector((e0.y, -e0.x)).normalized() if e0.length > 1e-9 else Vector((0, 0))
        n1 = Vector((e1.y, -e1.x)).normalized() if e1.length > 1e-9 else Vector((0, 0))
        m = n0 + n1
        if m.length < 1e-6:
            m = n1
        m.normalize()
        out.append(tuple(p + m * (s * d / max(0.35, m.dot(n1)))))
    return out


def in_poly(pt, poly):
    x, y, c, j = pt[0], pt[1], False, len(poly) - 1
    for i in range(len(poly)):
        xi, yi = poly[i]
        xj, yj = poly[j]
        if (yi > y) != (yj > y) and x < (xj - xi) * (y - yi) / (yj - yi) + xi:
            c = not c
        j = i
    return c


# ---------------------------------------------------------------- objects
def collection(name, parent=None):
    c = bpy.data.collections.get(name)
    if c is None:
        c = bpy.data.collections.new(name)
        (parent or bpy.context.scene.collection).children.link(c)
    return c


def add_object(name, mesh, coll, mats=None, parent=None):
    ob = bpy.data.objects.new(name, mesh)
    (coll or bpy.context.scene.collection).objects.link(ob)
    for m in (mats if isinstance(mats, (list, tuple)) else [mats] if mats else []):
        mesh.materials.append(m)
    if parent:
        ob.parent = parent
    return ob


def mesh_obj(name, verts, faces, coll, mat=None, smooth=True, angle=35, face_mats=None,
             normals=None):
    """Mesh object from raw data. angle: auto-smooth limit in degrees, None for fully smooth."""
    me = bpy.data.meshes.new(name)
    me.from_pydata([tuple(v) for v in verts], [], [tuple(f) for f in faces])
    if face_mats is not None:
        me.polygons.foreach_set("material_index", face_mats)
    me.validate(clean_customdata=False)
    me.update()
    if smooth:
        me.shade_smooth()
        if normals is not None:
            me.normals_split_custom_set_from_vertices([tuple(n) for n in normals])
        elif angle is not None:
            me.set_sharp_from_angle(angle=math.radians(angle))
    return add_object(name, me, coll, mat)


def patch(name, surf, us, vs, coll, mats, holes=(), regions=(), lines=(), off=0.0,
          keep=None, weld=1e-5, flip=False):
    """Skin a parametric surface with exact cut-outs and paint regions, analytic normals.

    us, vs   : sorted grid parameters
    holes    : closed (u, v) loops that are removed
    regions  : [(loop, material_index)], later entries win; the default index is 0
    lines    : open (u, v) polylines forced in as edges
    keep     : optional predicate (u, v) -> bool, drops faces whose centre fails
    """
    pts, edges = [], []
    loops = list(holes) + [r[0] for r in regions]
    for lp in loops:
        b = len(pts)
        pts += [Vector((p[0], p[1])) for p in lp]
        edges += [(b + i, b + (i + 1) % len(lp)) for i in range(len(lp))]
    for ln in lines:
        b = len(pts)
        pts += [Vector((p[0], p[1])) for p in ln]
        edges += [(b + i, b + i + 1) for i in range(len(ln) - 1)]
    fixed = np.array([(p.x, p.y) for p in pts]) if pts else np.zeros((0, 2))
    nu, nv = len(us), len(vs)
    gap = 0.22 * min(np.min(np.diff(us)) if nu > 1 else 1, np.min(np.diff(vs)) if nv > 1 else 1)
    gap = max(gap, 0.004)
    for i, u in enumerate(us):
        for j, v in enumerate(vs):
            rim = i in (0, nu - 1) or j in (0, nv - 1)
            if not rim and len(fixed) and np.min(np.hypot(fixed[:, 0] - u, fixed[:, 1] - v)) < gap:
                continue  # avoids slivers next to the cut-out edges
            pts.append(Vector((u, v)))
    out_v, _, out_f, *_ = delaunay_2d_cdt(pts, edges, [], 0, 1e-7)
    hb = [(min(p[0] for p in h), max(p[0] for p in h), min(p[1] for p in h), max(p[1] for p in h), h)
          for h in holes]
    rb = [(min(p[0] for p in r), max(p[0] for p in r), min(p[1] for p in r), max(p[1] for p in r), r, m)
          for r, m in regions]
    faces, fm = [], []
    for f in out_f:
        c = (sum(out_v[i].x for i in f) / len(f), sum(out_v[i].y for i in f) / len(f))
        if any(b[0] <= c[0] <= b[1] and b[2] <= c[1] <= b[3] and in_poly(c, b[4]) for b in hb):
            continue
        if keep and not keep(*c):
            continue
        m = 0
        for b in rb:
            if b[0] <= c[0] <= b[1] and b[2] <= c[1] <= b[3] and in_poly(c, b[4]):
                m = b[5]
        faces.append(list(f))
        fm.append(m)
    verts, nrms, index, remap = [], [], {}, {}
    for i in sorted({i for f in faces for i in f}):
        u, v = out_v[i]
        p = surf.pt(u, v, off)
        key = tuple(round(c / weld) for c in p) if weld else i
        if key not in index:
            index[key] = len(verts)
            verts.append(p)
            nrms.append(surf.nrm(u, v))
        remap[i] = index[key]
    vf, vm = [], []
    for f, m in zip(faces, fm):
        g = [remap[i] for i in f]
        g = [a for k, a in enumerate(g) if a != g[k - 1]]
        if len(set(g)) < 3:
            continue
        a, b, c = (verts[k] for k in g[:3])
        n = (b - a).cross(c - a)
        want = nrms[g[0]] + nrms[g[1]] + nrms[g[2]]
        if (n.dot(want) < 0) != flip:
            g.reverse()
        vf.append(g)
        vm.append(m)
    if flip:
        nrms = [-n for n in nrms]
    return mesh_obj(name, verts, vf, coll, mats, face_mats=vm, normals=nrms)


def loop_frame(name, surf, loop, profile, coll, mat, closed_profile=False, angle=40):
    """Sweep a profile around a closed (u, v) loop lying on a surface.

    profile: [(outset, height)] outset is measured in the surface away from the loop
    (negative = into the opening), height along the surface normal (negative = inboard).
    Use it for window frames, seals, reveals, door gaps and panel lines.
    """
    rows = [[surf.pt(u, v, h) for u, v in (offset_loop(loop, o) if o else loop)] for o, h in profile]
    n, k = len(loop), len(profile)
    verts = [p for r in rows for p in r]
    faces = []
    for r in range(k if closed_profile else k - 1):
        r1 = (r + 1) % k
        for i in range(n):
            j = (i + 1) % n
            faces.append((r * n + i, r * n + j, r1 * n + j, r1 * n + i))
    ob = mesh_obj(name, verts, faces, coll, mat, angle=angle)
    fix_normals(ob)
    return ob


def loop_fill(name, surf, loop, coll, mat, off=0.0, step=0.06):
    """Cap a closed (u, v) loop with a patch that follows the surface (glass, doors, decals)."""
    us = [p[0] for p in loop]
    vs = [p[1] for p in loop]
    nu = max(2, int((max(us) - min(us)) / step) + 1)
    nv = max(2, int((max(vs) - min(vs)) / step) + 1)
    pad = 1e-4
    return patch(name, surf, np.linspace(min(us) - pad, max(us) + pad, nu),
                 np.linspace(min(vs) - pad, max(vs) + pad, nv), coll, mat,
                 regions=[(loop, 0)], off=off, keep=lambda u, v: in_poly((u, v), loop))


def panel_line(name, surf, pts, coll, mat, width=0.004, closed=True, off=0.0006):
    """Thin dark strip just above the skin. pts is a (u, v) polyline."""
    if closed:
        return loop_frame(name, surf, pts, [(-width / 2, off), (width / 2, off)], coll, mat)
    n, L, R = len(pts), [], []
    for i in range(n):
        a, b = Vector(pts[max(i - 1, 0)]), Vector(pts[min(i + 1, n - 1)])
        t = (b - a).normalized()
        q = Vector((-t.y, t.x)) * width / 2
        L.append(surf.pt(pts[i][0] + q.x, pts[i][1] + q.y, off))
        R.append(surf.pt(pts[i][0] - q.x, pts[i][1] - q.y, off))
    return mesh_obj(name, L + R, [(i, i + 1, n + i + 1, n + i) for i in range(n - 1)], coll, mat)


def fix_normals(ob):
    bm = bmesh.new()
    bm.from_mesh(ob.data)
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    bm.to_mesh(ob.data)
    bm.free()
    return ob


def loft(name, sections, coll, mat, closed=True, cap=(True, True), angle=35, wrap=False):
    """Skin a list of equal-length point rings."""
    n = len(sections[0])
    verts = [p for s in sections for p in s]
    faces, m = [], len(sections)
    for r in range(m if wrap else m - 1):
        r1 = (r + 1) % m
        for i in range(n if closed else n - 1):
            j = (i + 1) % n
            faces.append((r * n + i, r * n + j, r1 * n + j, r1 * n + i))
    if closed and not wrap:
        if cap[0]:
            faces.append(tuple(reversed(range(n))))
        if cap[1]:
            faces.append(tuple(range((m - 1) * n, m * n)))
    return fix_normals(mesh_obj(name, verts, faces, coll, mat, angle=angle))


def revolve(name, profile, coll, mat, axis="X", origin=(0, 0, 0), seg=64, angle=35, closed=False):
    """Revolve [(along, radius)] about an axis through origin. closed joins last to first."""
    o, rings = Vector(origin), []
    for a, r in profile:
        ring = []
        for i in range(seg):
            t = 2 * math.pi * i / seg
            c, s = r * math.cos(t), r * math.sin(t)
            ring.append(o + Vector({"X": (a, c, s), "Y": (s, a, c), "Z": (c, s, a)}[axis]))
        rings.append(ring)
    ob = loft(name, rings, coll, mat, cap=(False, False), angle=angle, wrap=closed)
    weld(ob)
    return ob


def weld(ob, d=1e-5):
    bm = bmesh.new()
    bm.from_mesh(ob.data)
    bmesh.ops.remove_doubles(bm, verts=bm.verts, dist=d)
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    bm.to_mesh(ob.data)
    bm.free()
    return ob


def tube(name, pts, r, coll, mat, seg=12, cap=True, closed=False):
    """Pipe along a polyline. r is a radius or one per point."""
    P = [Vector(p) for p in pts]
    n, rings = len(P), []
    rs = r if isinstance(r, (list, tuple)) else [r] * n
    up = None
    for i in range(n):
        a = P[(i - 1) % n] if closed or i else P[0]
        b = P[(i + 1) % n] if closed or i < n - 1 else P[-1]
        t = (b - a).normalized()
        if up is None:
            up = Vector((0, 0, 1)) if abs(t.z) < 0.9 else Vector((1, 0, 0))
        s = t.cross(up).normalized()
        up = s.cross(t).normalized()
        rings.append([P[i] + (s * math.cos(q) + up * math.sin(q)) * rs[i]
                      for q in (2 * math.pi * k / seg for k in range(seg))])
    return loft(name, rings, coll, mat, cap=(cap, cap), angle=50, wrap=closed)


def cyl(name, p0, p1, r, coll, mat, seg=32, r2=None):
    return tube(name, [p0, p1], [r, r if r2 is None else r2], coll, mat, seg=seg)


def rbox(name, center, size, coll, mat, r=0.01, seg=3, rot=None):
    """Box with rounded edges. rot: Euler tuple in degrees or a Matrix, about the centre."""
    bm = bmesh.new()
    bmesh.ops.create_cube(bm, size=1.0)
    bmesh.ops.scale(bm, vec=Vector(size), verts=bm.verts)
    r = min(r, min(size) * 0.49)
    if r > 0:
        bmesh.ops.bevel(bm, geom=list(bm.edges), offset=r, segments=seg, profile=0.5,
                        affect="EDGES", clamp_overlap=True)
    return _finish(name, bm, center, rot, coll, mat)


def _finish(name, bm, center, rot, coll, mat, angle=35):
    M = Matrix.Translation(Vector(center))
    if rot is not None:
        from mathutils import Euler
        R = rot if isinstance(rot, Matrix) else Euler([math.radians(a) for a in rot]).to_matrix()
        M = M @ R.to_4x4()
    bmesh.ops.transform(bm, matrix=M, verts=bm.verts)
    me = bpy.data.meshes.new(name)
    bm.to_mesh(me)
    bm.free()
    me.shade_smooth()
    me.set_sharp_from_angle(angle=math.radians(angle))
    return add_object(name, me, coll, mat)


def cushion(name, center, size, coll, mat, puff=0.25, n=3.2, rot=None, seg=(20, 20, 10)):
    """Soft superellipsoid-like pad for upholstery. puff 0..1 controls how domed the faces are."""
    bm = bmesh.new()
    sx, sy, sz = (s / 2 for s in size)
    grid = {}

    def vert(i, j, k):
        key = (i, j, k)
        if key not in grid:
            p = Vector((2 * i / seg[0] - 1, 2 * j / seg[1] - 1, 2 * k / seg[2] - 1))
            m = max(abs(c) for c in p)
            q = sum(abs(c) ** (n * 2) for c in p) ** (1 / (n * 2))
            p = p * (m / q)
            dome = [1 - puff * 0.35 * (abs(p[(a + 1) % 3]) ** 2.5 + abs(p[(a + 2) % 3]) ** 2.5) / 2
                    for a in range(3)]
            grid[key] = bm.verts.new((p.x * dome[0] * sx, p.y * dome[1] * sy, p.z * dome[2] * sz))
        return grid[key]

    for a, b, c in ((0, 1, 2), (1, 2, 0), (2, 0, 1)):
        for side in (0, seg[c]):
            for i in range(seg[a]):
                for j in range(seg[b]):
                    q = []
                    for di, dj in ((0, 0), (1, 0), (1, 1), (0, 1)):
                        k = [0, 0, 0]
                        k[a], k[b], k[c] = i + di, j + dj, side
                        q.append(vert(*k))
                    bm.faces.new(q if side else q[::-1])
    return _finish(name, bm, center, rot, coll, mat, angle=180)


def prism(name, pts2d, plane, a0, a1, coll, mat, bevel=0.0, seg=2):
    """Extrude a 2D outline. plane 'XZ' extrudes along Y, 'XY' along Z, 'YZ' along X."""
    f = {"XZ": lambda p, a: (p[0], a, p[1]), "XY": lambda p, a: (p[0], p[1], a),
         "YZ": lambda p, a: (a, p[0], p[1])}[plane]
    bm = bmesh.new()
    lo = [bm.verts.new(f(p, a0)) for p in pts2d]
    hi = [bm.verts.new(f(p, a1)) for p in pts2d]
    n = len(pts2d)
    bm.faces.new(lo)
    bm.faces.new(hi[::-1])
    for i in range(n):
        bm.faces.new((lo[i], hi[i], hi[(i + 1) % n], lo[(i + 1) % n]))
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    if bevel > 0:
        es = [e for e in bm.edges if e.is_manifold and e.calc_face_angle(0) > math.radians(30)]
        bmesh.ops.bevel(bm, geom=es, offset=bevel, segments=seg, profile=0.5, affect="EDGES",
                        clamp_overlap=True)
    return _finish(name, bm, (0, 0, 0), None, coll, mat)


def mirror_y(ob, name=None, coll=None):
    """Real mirrored copy on the other side of the aircraft, with correct winding and normals."""
    me = ob.data.copy()
    M = Matrix.Scale(-1, 4, (0, 1, 0))
    custom = [n.vector.copy() for n in me.corner_normals] if me.has_custom_normals else None
    loops = [list(p.loop_indices) for p in me.polygons]
    me.transform(M @ ob.matrix_basis)
    me.flip_normals()
    if custom:
        new = [None] * len(custom)
        for p, old in zip(me.polygons, loops):
            by_vert = {}
            for li in old:
                by_vert[ob.data.loops[li].vertex_index] = custom[li]
            for li in p.loop_indices:
                q = by_vert[me.loops[li].vertex_index]
                new[li] = (q.x, -q.y, q.z)
        me.normals_split_custom_set(new)
    n = name or (ob.name[:-2] + "_R" if ob.name.endswith("_L") else ob.name + "_mir")
    return add_object(n, me, coll or ob.users_collection[0])


def join(name, obs, coll=None):
    """Merge objects into one mesh, keeping materials and custom normals."""
    obs = [o for o in obs if o]
    with bpy.context.temp_override(active_object=obs[0], object=obs[0], selected_objects=obs,
                                   selected_editable_objects=obs):
        bpy.ops.object.join()
    ob = obs[0]
    ob.name = ob.data.name = name
    return ob


def instance(ob, name, coll, loc=(0, 0, 0), rot_z=0.0, scale=(1, 1, 1)):
    """Linked duplicate (shares mesh data)."""
    c = bpy.data.objects.new(name, ob.data)
    c.location, c.rotation_euler, c.scale = loc, (0, 0, math.radians(rot_z)), scale
    coll.objects.link(c)
    return c


def empty(name, loc, coll, parent=None):
    e = bpy.data.objects.new(name, None)
    e.location, e.empty_display_size = loc, 0.2
    coll.objects.link(e)
    if parent:
        e.parent = parent
    return e


def text_obj(name, body, size, coll, mat, loc=(0, 0, 0), rot=(0, 0, 0), align="CENTER", extrude=0.0):
    """Flat text converted to a mesh; rot in degrees."""
    cu = bpy.data.curves.new(name, "FONT")
    cu.body, cu.size, cu.align_x, cu.align_y, cu.extrude = body, size, align, "CENTER", extrude
    tmp = bpy.data.objects.new(name + "_tmp", cu)
    bpy.context.scene.collection.objects.link(tmp)
    bpy.context.view_layer.update()
    me = bpy.data.meshes.new_from_object(tmp.evaluated_get(bpy.context.evaluated_depsgraph_get()))
    bpy.data.objects.remove(tmp)
    bpy.data.curves.remove(cu)
    me.name = name
    me.materials.clear()
    ob = add_object(name, me, coll, mat)
    ob.location, ob.rotation_euler = loc, [math.radians(a) for a in rot]
    return ob


# ---------------------------------------------------------------- airfoils
def airfoil(n=40, t=0.11, camber=0.015, p=0.45, te=0.002, aft=0.0):
    """Unit-chord section, TE upper -> LE -> TE lower, as (x, z). aft adds rear loading."""
    up, lo = [], []
    for i in range(n + 1):
        x = 0.5 * (1 - math.cos(math.pi * i / n))
        yt = 5 * t * (0.2969 * math.sqrt(x) - 0.126 * x - 0.3516 * x ** 2 + 0.2843 * x ** 3
                      - 0.1036 * x ** 4) + te / 2 * x
        yc = (camber / p ** 2 * (2 * p * x - x * x) if x < p else
              camber / (1 - p) ** 2 * ((1 - 2 * p) + 2 * p * x - x * x))
        yc += aft * math.sin(math.pi * min(1, max(0, (x - 0.5) / 0.5))) * 0.5
        up.append((x, yc + yt))
        lo.append((x, yc - yt))
    return up[::-1] + lo[1:]
