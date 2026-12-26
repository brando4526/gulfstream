"""Fuselage: shell with livery, glazing, doors, belly fairing, tail cone and external fittings."""
import math

import bpy
import numpy as np
from mathutils import Matrix, Vector

import g4lib as g
import materials as M
import params as P

R0 = g.R0
VK = math.pi * R0  # v at the keel
WHITE, NAVY, GREY, PALE = range(4)  # paint slots of every skin mesh
SKIN_T = 0.045     # depth of the inner skin and of the window reveals

DOOR_OPEN_DEG = 0  # 0 closed, about 118 rests the airstair near the ground


# ---------------------------------------------------------------- outer surface
class Skin(g.Fuselage):
    """P.FUS united with the belly fairing through a soft fillet.

    (u, v) are those of P.FUS wherever the fairing has no influence. Normals come from a slightly
    smoothed profile, which hides the curvature jumps at the control stations in reflections.
    """
    X0, X1, TH0 = 5.2, 17.3, 100.0
    K = 0.46              # fillet size
    DX, DV = 0.02, 0.008  # step of the fairing table

    def __init__(self, fairing=True):
        self._sec, self._soft, self._tab = {}, {}, None
        super().__init__(P.FUS_ROWS)
        st = self._st = 0.002
        n, k = int(math.sqrt(self.x1) / st) + 2, 90
        y = np.array([[c(i * st) for c in self._c] for i in range(n)])
        y = np.vstack([2 * y[0] - y[k:0:-1], y, 2 * y[-1] - y[-2:-k - 2:-1]])
        w = np.exp(-0.5 * (np.arange(-k, k + 1) * st / 0.045) ** 2)
        self._smooth = np.stack([np.convolve(c, w / w.sum(), mode="valid") for c in y.T], axis=1)
        if fairing:
            self._fairing()

    def section(self, x):
        s = self._sec.get(x)
        if s is None:
            s = self._sec[x] = super().section(x)
        return s

    def _soft_section(self, x):
        s = self._soft.get(x)
        if s is None:
            q = math.sqrt(min(max(x, self.x0), self.x1)) / self._st
            i = min(int(q), len(self._smooth) - 2)
            s = self._soft[x] = tuple(float(c) for c in g.lerp(self._smooth[i], self._smooth[i + 1], q - i))
        return s

    def _origin(self, x, th, zm):
        """Height of the point from which the fairing is projected outwards."""
        return zm - (g.smoothstep(5.2, 6.4, x) * g.smoothstep(17.3, 16.1, x) * 1.1
                     * g.smoothstep(self.TH0, 140, th))

    def _fairing(self):
        """Tabulate the distance from the fuselage to the fairing along each projection ray."""
        xs = np.arange(self.X0 - 1, self.X1 + 1, self.DX)
        sec = np.array([super(Skin, self).section(x) for x in xs])
        w, zt, zb, zm, _, nb = sec.T
        k = np.arange(-40, 41) * self.DX
        kern = np.exp(-0.5 * (k / 0.2) ** 2)

        def smooth(pts):
            c = g.Pchip(*zip(*pts))
            return np.convolve(np.pad([c(x) for x in xs], 40, mode="edge"), kern / kern.sum(), mode="valid")

        depth = [(x, max(0.0, P.FUS.section(x)[2] - z)) for x, z in P.BELLY]
        depth[0], depth[-1] = (depth[0][0], 0.0), (depth[-1][0], 0.0)
        d = smooth([(4.0, 0.0)] + depth + [(18.5, 0.0)])
        hw = P.BELLY_HALF_W
        bw = smooth([(4.0, 0.3), (5.4, 0.42), (6.2, 0.82), (6.9, 1.14), (7.6, 1.38), (8.4, hw), (13.1, hw),
                     (14.2, 1.38), (15.2, 1.05), (16.2, 0.68), (17.0, 0.42), (18.5, 0.3)])
        top = smooth([(4.0, -0.5), (5.6, -0.66), (7.4, -0.94), (13.6, -0.94), (15.6, -0.62), (17.0, -0.4), (18.5, -0.3)])
        K = self.K
        lo, hi = np.zeros_like(d), np.full_like(d, K)
        for _ in range(40):  # height of the fairing body for which the union lands on the P.BELLY line
            m = (lo + hi) / 2
            f = np.minimum(d, m) - np.maximum(K - np.abs(d - m), 0) ** 3 / (6 * K * K)
            lo, hi = np.where(f < 0, m, lo), np.where(f < 0, hi, m)
        bot = np.minimum(zb - d + lo, top - 0.2)
        bz = top + (bot - top) * 0.4

        def dist(y, z, w, zc, ht, hb, n):
            h = np.where(z > zc, ht, hb)
            a, b = np.abs(y) / w, np.abs(z - zc) / h
            f = np.maximum((a ** n + b ** n) ** (1 / n), 1e-6)
            return (f - 1) / (f ** (1 - n) * np.hypot(a ** (n - 1) / w, b ** (n - 1) / h) + 1e-9)

        def col(a):
            return a[:, None]

        def union(y, z):
            a = dist(y, z, col(w), col(zm), col(zt - zm), col(zm - zb), col(nb))
            b = dist(y, z, col(bw), col(bz), col(top - bz), col(bz - bot), 2.5)
            return np.minimum(a, b) - np.maximum(K - np.abs(a - b), 0) ** 3 / (6 * K * K)

        vs = np.arange(R0 * math.radians(self.TH0) - 2 * self.DV, VK + 3 * self.DV, self.DV)
        th = np.degrees(vs / R0)
        base = np.array([[super(Skin, self)._fn(x, v)[1:] for v in vs] for x in xs])
        o = np.array([[self._origin(x, min(t, 360 - t), z) for t in th] for x, z in zip(xs, zm)])
        y0, z0 = base[..., 0], base[..., 1]
        dy, dz = y0, z0 - o
        q = np.hypot(dy, dz)
        dy, dz = dy / q, dz / q
        lo, hi = np.zeros_like(y0), np.full_like(y0, 1.4)
        for _ in range(34):
            m = (lo + hi) / 2
            f = union(y0 + m * dy, z0 + m * dz) < 0
            lo, hi = np.where(f, m, lo), np.where(f, hi, m)
        t = np.where(union(y0, z0) > -1e-6, 0.0, (lo + hi) / 2)
        t[(xs < self.X0) | (xs > self.X1)] = 0
        self._tx, self._tv, self._tab = xs[0], vs[0], t.tolist()

    def _fn(self, x, v, soft=False):
        w, zt, zb, zm, nt, nb = self._soft_section(x) if soft else self.section(x)
        a = v / R0
        sn, cs = math.sin(a), math.cos(a)
        h, n = (zt - zm, nt) if cs >= 0 else (zm - zb, nb)
        w, h = max(w, 1e-6), max(h, 1e-6)
        r = (abs(sn / w) ** n + abs(cs / h) ** n) ** (-1.0 / n)
        y, z = r * sn, zm + r * cs
        if self._tab is None or not self.X0 < x < self.X1:
            return (x, y, z)
        th = abs(math.degrees(a))
        if th > 180:
            th, v = 360 - th, 2 * VK - abs(v)
        if th <= self.TH0:
            return (x, y, z)
        fi, fj = (x - self._tx) / self.DX, (abs(v) - self._tv) / self.DV
        i, j = int(fi), int(fj)
        (a0, a1, a2, a3), (b0, b1, b2, b3) = _cubic(fi - i), _cubic(fj - j)
        t = 0.0
        for c, row in zip((a0, a1, a2, a3), self._tab[i - 1:i + 3]):
            t += c * (b0 * row[j - 1] + b1 * row[j] + b2 * row[j + 1] + b3 * row[j + 2])
        if t < 1e-7:
            return (x, y, z)
        dz = z - self._origin(x, th, zm)
        q = t / math.hypot(y, dz)
        return (x, y + y * q, z + dz * q)

    def nrm(self, x, v, e=1e-3):
        if x <= self.x0 + 1e-6:
            return Vector((-1, 0, 0))
        e = min(e, (x - self.x0) * 0.5, max(self.x1 - x, 2e-4))
        n = (Vector(self._fn(x + e, v, True)) - Vector(self._fn(x - e, v, True))).cross(
            Vector(self._fn(x, v + e, True)) - Vector(self._fn(x, v - e, True)))
        return n.normalized()

    def v_at_z(self, x, z, side=1):
        lo, hi = 0.0, VK
        for _ in range(36):
            m = (lo + hi) / 2
            lo, hi = (m, hi) if self._fn(x, m)[2] > z else (lo, m)
        return side * (lo + hi) / 2

    def v_at_y(self, x, y):
        """v on the underside at lateral position y."""
        lo, hi = R0 * math.radians(140), VK
        for _ in range(36):
            m = (lo + hi) / 2
            lo, hi = (m, hi) if self._fn(x, m)[1] > abs(y) else (lo, m)
        return math.copysign((lo + hi) / 2, y)


def _cubic(t):
    """Catmull-Rom weights."""
    return ((-t + 2 * t * t - t ** 3) / 2, (2 - 5 * t * t + 3 * t ** 3) / 2,
            (t + 4 * t * t - 3 * t ** 3) / 2, (t ** 3 - t * t) / 2)


OML = Skin()
BARE = Skin(fairing=False)  # fuselage without the belly fairing


# ---------------------------------------------------------------- helpers
def spline(xs, ys):
    """Natural cubic spline through the points (C2, for flowing paint lines)."""
    x, y = np.asarray(xs, float), np.asarray(ys, float)
    h, n = np.diff(x), len(x)
    A, r = np.eye(n), np.zeros(n)
    for i in range(1, n - 1):
        A[i, i - 1:i + 2] = h[i - 1], 2 * (h[i - 1] + h[i]), h[i]
        r[i] = 6 * ((y[i + 1] - y[i]) / h[i] - (y[i] - y[i - 1]) / h[i - 1])
    m = np.linalg.solve(A, r)

    def f(q):
        i = min(max(int(np.searchsorted(x, q)) - 1, 0), n - 2)
        a, b, s = x[i + 1] - q, q - x[i], h[i]
        return float(m[i] * a ** 3 / (6 * s) + m[i + 1] * b ** 3 / (6 * s)
                     + (y[i] / s - m[i] * s / 6) * a + (y[i + 1] / s - m[i + 1] * s / 6) * b)
    return f


_AFT = g.Pchip([17.0, 18.0, 19.0, 20.0], [0.0, 0.12, 0.19, 0.20])


def aft(x):
    """Station on the rear fuselage, carried along with the tail cone (0 at x 17, 0.20 m from x 20)."""
    return x + _AFT(x)


APU_X = aft(20.15)


def mir(loop):
    return [(u, -v) for u, v in loop]


def dirs(surf, loop, closed=True):
    """(du, dv) per metre of surface distance, pointing out of a loop (right of an open line)."""
    n = len(loop)
    pts = [surf.pt(*p) for p in loop]
    sg = 1 if not closed or g.poly_area(loop) > 0 else -1
    out = []
    for i, (u, v) in enumerate(loop):
        e = min(1e-3, max(u * 0.5, 1e-6))
        pu = (Vector(surf.fn(u + e, v)) - Vector(surf.fn(u - e, v))) / (2 * e)
        pv = (Vector(surf.fn(u, v + 1e-3)) - Vector(surf.fn(u, v - 1e-3))) / 2e-3
        a = pts[(i - 1) % n] if closed or i else pts[0]
        b = pts[(i + 1) % n] if closed or i < n - 1 else pts[-1]
        o = (b - a).cross(pu.cross(pv)).normalized() * sg
        uu, uv, vv = pu.dot(pu), pu.dot(pv), pv.dot(pv)
        det = max(uu * vv - uv * uv, 1e-12)
        ou, ov = o.dot(pu), o.dot(pv)
        out.append(((ou * vv - ov * uv) / det, (ov * uu - ou * uv) / det))
    return out


def shift(surf, loop, d, closed=True):
    """Offset a (u, v) polyline by d metres measured on the surface (d: number or one per point)."""
    ds = d if isinstance(d, (list, tuple)) else [d] * len(loop)
    return [(u + a * k, v + b * k) for (u, v), (a, b), k in zip(loop, dirs(surf, loop, closed), ds)]


def ring(name, surf, loop, profile, coll, mat, closed_profile=False, angle=40):
    """Like g.loop_frame, but the outset is true surface distance."""
    dd, n, k = dirs(surf, loop), len(loop), len(profile)
    verts = [surf.pt(u + a * o, v + b * o, h) for o, h in profile for (u, v), (a, b) in zip(loop, dd)]
    faces = [(r * n + i, r * n + (i + 1) % n, (r + 1) % k * n + (i + 1) % n, (r + 1) % k * n + i)
             for r in range(k if closed_profile else k - 1) for i in range(n)]
    return g.fix_normals(g.mesh_obj(name, verts, faces, coll, mat, angle=angle))


def on_side(x, z, w, h, r, side, seg=5, step=0.05):
    """Rounded rectangle on the flank, centred at (x, z), sizes measured on the skin."""
    v0 = OML.v_at_z(x, z, 1)
    k = (Vector(OML.fn(x, v0 + 0.01)) - Vector(OML.fn(x, v0 - 0.01))).length / 0.02
    lp = g.resample(g.rounded_rect(0, 0, w, h, r, seg), step)
    return [(x + a, side * (v0 + b / k)) for a, b in lp]


def on_belly(pts):
    """(x, y) outline seen from below -> (u, v). The outline must stay on one side of the keel."""
    return [(x, OML.v_at_y(x, y)) for x, y in pts]


def split(ob, name, pred):
    """Move the faces whose centre satisfies pred into a second object, keeping the normals."""
    me = ob.data

    def read(items, attr, width, kind):
        a = np.empty(len(items) * width, kind)
        items.foreach_get(attr, a)
        return a.reshape(-1, width) if width > 1 else a

    corner = read(me.loops, "vertex_index", 1, np.int32)
    nr = np.zeros((len(me.vertices), 3), np.float32)
    nr[corner] = read(me.corner_normals, "vector", 3, np.float32)
    nr, co = nr.tolist(), read(me.vertices, "co", 3, np.float32).tolist()
    parts = ([], []), ([], [])
    for start, n, m, c in zip(read(me.polygons, "loop_start", 1, np.int32), read(me.polygons, "loop_total", 1, np.int32),
                              read(me.polygons, "material_index", 1, np.int32).tolist(),
                              read(me.polygons, "center", 3, np.float32).tolist()):
        f, slots = parts[1 if pred(Vector(c)) else 0]
        f.append(corner[start:start + n].tolist())
        slots.append(m)
    coll, base, out = ob.users_collection[0], ob.name, []
    mats = list(me.materials)
    bpy.data.objects.remove(ob)
    bpy.data.meshes.remove(me)
    for (f, m), nm in zip(parts, (base, name)):
        used = sorted({i for q in f for i in q})
        idx = {i: k for k, i in enumerate(used)}
        out.append(g.mesh_obj(nm, [co[i] for i in used], [[idx[i] for i in q] for q in f], coll, mats,
                              face_mats=m, normals=[nr[i] for i in used]))
    return out


# ---------------------------------------------------------------- livery
def _dense(x0, x1, step):
    n = max(2, int(math.ceil((x1 - x0) / step)))
    return [g.lerp(x0, x1, i / n) for i in range(n + 1)]


def _cap_edge():
    """Lower edge of the navy cap, starboard, from the nose to its round end on the crown."""
    z = spline([0.036, 0.5, 1.0, 1.7, 2.5, 3.2, 4.0, 4.8, 5.6, 6.5, 7.4, 8.8, 9.6],
               [-0.518, -0.433, -0.327, -0.166, 0.008, 0.172, 0.36, 0.53, 0.69, 0.86, 1.02, 1.19, 1.255])
    lo, hi = 0.005, 0.2
    for _ in range(50):
        m = (lo + hi) / 2
        lo, hi = (m, hi) if OML.section(m)[1] < z(m) else (lo, m)
    xs = [hi + 0.6 * (i / 90) ** 2 for i in range(90)] + _dense(hi + 0.6, 8.8, 0.05)
    e = [(hi, 0.0)] + [(x, OML.v_at_z(x, z(x))) for x in xs[1:]]
    (ua, va), (ub, vb) = e[-2:]
    s = (vb - va) / (ub - ua)
    p = [(ub, vb), (ub + 0.45, vb + 0.45 * s), (9.8, 0.30), (9.8, 0.0)]
    for i in range(1, 37):
        t = i / 36
        c = ((1 - t) ** 3, 3 * t * (1 - t) ** 2, 3 * t * t * (1 - t), t ** 3)
        e.append(tuple(sum(k * q[a] for k, q in zip(c, p)) for a in (0, 1)))
    return e


def _band(a, b, step=0):
    """Fill between two equally long edges, as a chain of short loops (fast point-in-loop tests)."""
    out = []
    for i in range(0, len(a) - 1, 9):
        lp = a[i:i + 10] + b[i:i + 10][::-1]
        out.append(g.resample(lp, step) if step else lp)
    return out


def _stripe(line, width):
    """Loops around a centre line; width(x) in metres."""
    w = [width(u) / 2 for u, _ in line]
    dd = dirs(OML, line, closed=False)
    end = P.TAILCONE_X
    return _band([(min(u + p * k, end), v + q * k) for (u, v), (p, q), k in zip(line, dd, w)],
                 [(min(u - p * k, end), v - q * k) for (u, v), (p, q), k in zip(line, dd, w)])


def livery():
    """[(loop, paint slot)] for the whole skin, both sides."""
    edge = _cap_edge()
    out = [(lp, NAVY) for lp in _band(edge, mir(edge), 0.053)]

    def both(loops, m):
        for lp in loops:
            out.extend(((lp, m), (mir(lp), m)))

    def along(zs, xs):
        z = spline(*zip(*zs))
        return [(x, OML.v_at_z(x, z(x))) for x in xs]

    # upper grey stripe: below the cap, separated by a white band that narrows towards the nose
    gap = g.Pchip([0.1, 1.0, 2.5, 4.5], [0.11, 0.20, 0.30, 0.345])
    low = [p for p in edge if 0.12 < p[0] < 5.0]
    down = [gap(u) for u, _ in low]
    off = shift(OML, low, down, closed=False)
    if off[-1][1] < low[-1][1]:
        off = shift(OML, low, [-d for d in down], closed=False)
    zs = [(u, OML.fn(u, v)[2]) for u, v in off][::6]
    x0 = zs[0][0]
    zs = [q for q in zs if q[0] < 4.9] + [(5.6, 0.37), (6.5, 0.575), (7.3, 0.74), (8.2, 0.862), (9.2, 0.95), (10.6, 1.028), (12.25, 1.08)]
    w = g.Pchip([x0, 1.0, 2.5, 4.5, 9.2, 12.25], [0.0, 0.07, 0.11, 0.145, 0.15, 0.0])
    both(_stripe(along(zs, [x0 + 0.6 * (i / 20) ** 2 for i in range(20)] + _dense(x0 + 0.6, 12.25, 0.06)), w), GREY)
    # lower grey band: a thin line on the nose that widens over the belly fairing
    zs = [(0.8, -0.715), (2.0, -0.742), (3.5, -0.752), (5.2, -0.735), (6.6, -0.675), (7.8, -0.59), (9.0, -0.485), (10.3, -0.37),
          (11.1, -0.308), (12.2, -0.185), (13.1, -0.04), (14.0, 0.095), (14.7, 0.205)]
    w = g.Pchip([0.8, 2.0, 5.0, 7.5, 10.3, 13.1, 14.7], [0.0, 0.03, 0.05, 0.11, 0.20, 0.13, 0.0])
    both(_stripe(along(zs, _dense(0.8, 14.7, 0.06)), w), GREY)
    # navy wedge above the wing root, running up under the pylon root
    zs = [(8.8, -0.785), (9.6, -0.785), (10.5, -0.74), (11.5, -0.65), (12.5, -0.53), (13.5, -0.39), (14.5, -0.23), (15.2, -0.075),
          (15.8, 0.12), (16.3, 0.33), (16.75, 0.54)]
    w = spline([8.8, 9.7, 10.6, 11.5, 12.5, 13.5, 14.5, 15.6, 16.75], [0.0, 0.14, 0.29, 0.40, 0.385, 0.32, 0.25, 0.20, 0.16])
    both(_stripe(along(zs, _dense(8.8, 16.75, 0.05)), w), NAVY)
    # thin line leaving the wedge and running to the end of the tail cone
    zs = [(14.0, -0.32), (14.6, -0.23), (15.5, -0.105), (16.5, 0.015), (aft(18.0), 0.145), (aft(20.0), 0.23), (P.TAILCONE_X, 0.255)]
    w = g.Pchip([14.0, 15.0, 16.0, P.TAILCONE_X], [0.0, 0.03, 0.026, 0.02])
    both(_stripe(along(zs, _dense(14.0, P.TAILCONE_X, 0.06)), w), NAVY)
    # navy chin of the belly fairing: rounded front at the keel, up to the wing leading edge, back under the wing
    z = spline([6.2, 6.6, 7.0, 7.42, 8.0, 8.5, 9.0, 9.4, 9.7], [-1.377, -1.335, -1.28, -1.215, -1.255, -1.39, -1.59, -1.765, -1.889])
    xs = [7.95 - 1.75 * math.cos(math.pi * i / 90) for i in range(91)]
    chin = [(x, OML.v_at_z(x, z(x))) for x in xs]
    chin[0], chin[-1] = (xs[0], VK), (xs[-1], VK)
    both(_band(chin, [(x, VK) for x in xs], 0.05), NAVY)
    return out


def paint_at(paint, u, v):
    m = WHITE
    for lp, k in paint:
        if g.in_poly((u, v), lp):
            m = k
    return m


def skin_mats():
    return [M.mat("paint_white"), M.mat("paint_navy"), M.mat("paint_grey"),
            M.custom("paint_pale", (0.5, 0.52, 0.55), 0.24, coat=1.0)]


# ---------------------------------------------------------------- cut-outs
GROOVE = 0.005


def cabin_window(i, side):
    return P.window_loop(i, side, 0.0, 96)


def exit_loop(i, side):
    u, v = P.FUS.uv_at_z(P.WIN_X[i], P.WIN_Z, side)
    return g.resample(g.rounded_rect(u, v, P.EXIT_W, P.EXIT_H, P.EXIT_R, 18), 0.04)


def _cornered(chains, radii, seg=10):
    """Closed loop from smooth chains that meet in rounded corners; radii[i] is at the start of chain i."""
    n, cut = len(chains), []
    for i, r in enumerate(radii):
        c, a, b = (Vector(q) for q in (chains[i][0], chains[i - 1][-2], chains[i][1]))
        cut.append(r / math.tan((a - c).angle(b - c) / 2))
    pts, rs = [], []
    for i, ch in enumerate(chains):
        k = (i + 1) % n
        inner = [q for q in ch[1:-1] if math.dist(q, ch[0]) > 2.1 * cut[i] and math.dist(q, ch[-1]) > 2.1 * cut[k]]
        pts += [ch[0]] + inner
        rs += [radii[i]] + [0] * len(inner)
    return [(float(u), float(v)) for u, v in g.rounded_poly(pts, rs, seg)]


def _sill(z, a, b, n):
    """Points of the skin at height z between the angles a and b."""
    return [(P._x_at(t, z), OML.v(t)) for t in np.linspace(a, b, n)]


def pane_loop(kind, side):
    """P.pane_loop with finer edges and the full corner radius."""
    th = P.FUS.th_at_z
    (f0, a0), (f1, a1) = P.GLZ_POST
    if kind == "front":
        lo, hi = (P.GLZ_CENTRE_TH, th(f0, P.GLZ_Z0, 1)), (P.GLZ_CENTRE_TH, th(f1, P.GLZ_Z1, 1))
    else:
        lo = th(a0, P.GLZ_Z0, 1), th(P.GLZ_AFT[0], P.GLZ_Z0, 1)
        hi = th(a1, P.GLZ_Z1, 1), th(P.GLZ_AFT[1], P.GLZ_Z1, 1)
    base, top = _sill(P.GLZ_Z0, *lo, 41), _sill(P.GLZ_Z1, *hi[::-1], 41)
    lp = _cornered([base, [base[-1], top[0]], top, [top[-1], base[0]]], [0.035] * 4)
    return [(u, side * v) for u, v in lp]


SURROUND_Z = 0.35, 0.83    # lower and upper edge of the metal around the panes
SURROUND_AFT = 3.27, 3.70  # aft corners on those edges: the lower one rounded, the upper one a point


def glazing_outline():
    """Outer edge of the cockpit window surround, both sides."""
    (z0, z1), (x0, x1) = SURROUND_Z, SURROUND_AFT
    a, b = P.FUS.th_at_z(x0, z0, 1), P.FUS.th_at_z(x1, z1, 1)
    rise = [P.FUS.uv_at_z(g.lerp(x0, x1, t), g.lerp(z0, z1, t), 1) for t in np.linspace(0, 1, 13)]
    return g.resample(_cornered([_sill(z0, -a, a, 121), rise, _sill(z1, b, -b, 121), mir(rise)[::-1]],
                                [0.10, 0.10, 0.007, 0.007]), 0.035)


def door_loop():
    """P.door_loop with finer corners."""
    v0, v1 = (P.FUS.uv_at_z(P.DOOR_X, z, -1)[1] for z in (P.DOOR_Z1, P.DOOR_Z0))
    return g.resample(g.rounded_rect(P.DOOR_X, (v0 + v1) / 2, P.DOOR_W, abs(v1 - v0), P.DOOR_R, 18), 0.04)


def fairing_joint(side):
    """Joint line where the belly fairing meets the fuselage, from keel to keel."""
    out = []
    for i in range(121):
        a = math.pi * i / 120
        c, s = math.cos(a), math.sin(a)
        u = 11.15 - 5.35 * math.copysign(abs(c) ** (2 / 2.6), c)
        out.append((u, side * (VK - R0 * math.radians(51) * s ** (2 / 2.6))))
    return out


def nose_bay_halves(surf, grow=0.0):
    """P.nose_bay_outline as two (u, v) loops, one per side of the keel seam."""
    out, pts = [], g.resample(P.nose_bay_outline(grow), 0.03)
    n = len(pts)
    for s in (1, -1):
        i = next(k for k in range(n) if s * pts[k][1] <= 0 < s * pts[(k + 1) % n][1])
        half = []
        for k in range(n):
            (xa, ya), (xb, yb) = pts[(i + k) % n], pts[(i + k + 1) % n]
            if s * ya > 0:
                half.append((xa, surf.v_at_y(xa, ya)))
            if (s * ya > 0) != (s * yb > 0):
                half.append((g.lerp(xa, xb, ya / (ya - yb)), s * VK))
        out.append(half)
    return out


def bag_loop():
    return on_side(P.BAG_X, P.BAG_Z, P.BAG_W, P.BAG_H, 0.09, -1)


def handles():
    """Flush latch pockets: name -> loop. The main door handle is cut into the door itself."""
    out = {}
    for i in P.EXITS:
        for side, t in ((-1, "L"), (1, "R")):
            u, v = P.FUS.uv_at_z(P.WIN_X[i], P.WIN_Z, 1)
            z = P.FUS.fn(u, v - (P.WIN_H + P.EXIT_H) / 4)[2]  # midway between the window and the hatch edge
            out[f"exit{i + 1}_{t}"] = on_side(u, z, 0.15, 0.030, 0.010, side, 4)
    for k in (-1, 1):
        out[f"baggage_{(k + 3) // 2}"] = on_side(P.BAG_X + 0.2 * k, P.BAG_Z - 0.34, 0.12, 0.04, 0.012, -1, 4)
    return out


def belly_inlet(side):
    """Ram air inlet in the rising front of the belly fairing."""
    lp = g.superellipse(6.92, 0.60, 0.36, 0.20, 2.6, 48)
    return [(x, OML.v_at_y(x, side * (y + 0.18 * (x - 6.92)))) for x, y in lp]


def apu_inlet():
    return on_side(APU_X, 0.74, 0.36, 0.13, 0.05, 1)


# ---------------------------------------------------------------- shell
NOSE_X = 1.2


def _stretch(u):
    """x -> grid coordinate, stretched towards the tip so that the mesh cells there stay square."""
    return u if u >= NOSE_X else NOSE_X * (2 * math.sqrt(max(u, 0.0) / NOSE_X) - 1)


def _unstretch(s):
    return s if s >= NOSE_X else NOSE_X * ((max(s, -NOSE_X) / NOSE_X + 1) / 2) ** 2


class _Stretched(g.Surface):
    """OML over the stretched coordinate."""

    def __init__(self):
        super().__init__(lambda s, v: OML.fn(_unstretch(s), v))

    def nrm(self, s, v, e=1e-3):
        return OML.nrm(_unstretch(s), v)


def grid():
    us = _dense(-NOSE_X, NOSE_X, 0.0546)[:-1] + _dense(NOSE_X, 4.0, 0.05)[:-1] + _dense(4.0, 15.8, 0.09)[:-1]
    us += _dense(15.8, P.TAILCONE_X, 0.075)
    a = R0 * math.radians(104)
    vs = _dense(0, a, 0.053)[:-1] + _dense(a, VK, 0.031)
    return us, [-v for v in vs[:0:-1]] + vs


def _box(lp):
    us, vs = [p[0] for p in lp], [p[1] for p in lp]
    return min(us), max(us), min(vs), max(vs)


def shell(coll, paint):
    us, vs = grid()
    sides = ((-1, "L"), (1, "R"))
    holes = [shift(OML, cabin_window(i, s), 0.011) for i in range(5) for s, _ in sides]
    holes += [shift(OML, pane_loop(k, s), 0.008) for k in ("front", "side") for s, _ in sides]
    holes += [door_loop(), apu_inlet(), belly_inlet(-1), belly_inlet(1)] + list(handles().values()) + nose_bay_halves(OML)
    paint = list(paint) + [(shift(OML, door_loop(), 0.032), PALE)]
    rims = {"baggage_door": bag_loop()}
    for i in P.EXITS:
        for s, t in sides:
            lp = exit_loop(i, s)
            rims[f"exit{i + 1}_{t}"] = lp
            paint += [(shift(OML, lp, 0.022), PALE), (lp, WHITE)]
    # narrow grooves around the hatches: real gaps with a dark floor
    grooves = []
    for nm, lp in rims.items():
        inner = shift(OML, lp, -GROOVE)
        grooves.append((_box(lp), lp, inner))
        ring(f"fuselage_{nm}_gap", OML, lp, [(0, 0), (0, -0.008), (-GROOVE, -0.008), (-GROOVE, 0)], coll, M.mat("gap"))
    joints = []
    for s, t in sides:
        ln = fairing_joint(s)
        lp = shift(OML, ln, 0.0016, closed=False) + shift(OML, ln, -0.0016, closed=False)[::-1]
        for q in (0, len(ln) - 1, len(ln), len(lp) - 1):
            lp[q] = (lp[q][0], s * VK)
        joints.append(lp)
        n = len(ln)
        a, b = lp[:n], lp[n:][::-1]
        rows = [[OML.pt(*p, h) for p in e] for e, h in ((a, 0), (a, -0.004), (b, -0.004), (b, 0))]
        g.loft(f"fuselage_fairing_joint_{t}", [list(r) for r in zip(*rows)], coll, M.mat("gap"), closed=False)
    lines = [lp + lp[:1] for gr in grooves for lp in gr[1:]] + [ln for ln, _ in seam_lines()]

    def to_grid(lp):
        return [(_stretch(u), v) for u, v in lp]

    def keep(u, v):
        for (a, b, c, d), outer, inner in grooves:
            if a <= u <= b and c <= v <= d and g.in_poly((u, v), outer) and not g.in_poly((u, v), inner):
                return False
        return True

    ob = g.patch("fuselage_shell", _Stretched(), us, vs, coll, skin_mats(), holes=[to_grid(lp) for lp in holes + joints],
                 regions=[(to_grid(lp), m) for lp, m in paint], lines=[to_grid(ln) for ln in lines], keep=keep)
    split(ob, "fuselage_belly_fairing", lambda c: Skin.X0 + 0.1 < c.x < Skin.X1 - 0.1 and c.z < -0.33)

    # inner skin, visible in the openings and in cutaways
    holes = [cabin_window(i, s) for i in range(5) for s, _ in sides]
    holes += [pane_loop(k, s) for k in ("front", "side") for s, _ in sides]
    holes += [shift(BARE, door_loop(), 0.034)] + nose_bay_halves(BARE, 0.015)
    g.patch("fuselage_inner_skin", BARE, _dense(0.9, 4.0, 0.08)[:-1] + _dense(4.0, 17.0, 0.16), _dense(-VK, VK, 0.085), coll,
            M.custom("fuselage_insulation", (0.05, 0.052, 0.05), 0.85), holes=holes, off=-SKIN_T, flip=True)


# ---------------------------------------------------------------- glazing
def cabin_windows(coll):
    for side, t in ((-1, "L"), (1, "R")):
        for i in range(5):
            lp, n = cabin_window(i, side), f"{t}{i + 1}"
            ring(f"fuselage_window_frame_{n}", OML, lp,
                 [(0.0155, -0.0006), (0.015, 0.0008), (0.0135, 0.0018), (0.0115, 0.0022), (0.0035, 0.0022), (0.0015, 0.0016),
                  (0.0002, 0.0002), (0, -0.0015), (0, -0.009)], coll, M.mat("polished"), angle=60)
            ring(f"fuselage_window_seal_{n}", OML, lp,
                 [(0.0005, -0.0022), (-0.002, -0.0014), (-0.0075, -0.0018), (-0.0095, -0.003), (-0.0098, -0.007),
                  (-0.006, -0.009), (0, -0.0095)], coll, M.mat("rubber"), angle=60)
            g.loop_fill(f"fuselage_window_glass_{n}", OML, shift(OML, lp, -0.007), coll, M.mat("glass_cabin"), off=-0.0045)
            ring(f"fuselage_window_reveal_{n}", OML, lp, [(-0.0055, -0.0095), (-0.004, -0.022), (0, -SKIN_T)], coll,
                 M.mat("plastic_light"))


def cockpit_windows(coll):
    metal = M.custom("glazing_frame", (0.52, 0.54, 0.57), 0.3, 0.75)
    bolts, openings = [], []
    for kind in ("front", "side"):
        for side, t in ((-1, "L"), (1, "R")):
            lp = g.resample(pane_loop(kind, side), 0.035)
            n = f"{kind}_{t}"
            openings.append(shift(OML, lp, 0.0055))
            ring(f"fuselage_cockpit_frame_{n}", OML, lp, [(0.0055, 0.0032), (0.0035, 0.0026), (0.0022, 0.001), (0.002, -0.004),
                                                          (0.002, -0.009)], coll, metal, angle=50)
            ring(f"fuselage_cockpit_seal_{n}", OML, lp,
                 [(0.0025, 0.0002), (0.001, 0.0016), (-0.001, 0.0018), (-0.0085, 0.0004), (-0.011, -0.0018), (-0.011, -0.007),
                  (-0.006, -0.009), (0.002, -0.0095)], coll, M.mat("rubber"), angle=60)
            g.loop_fill(f"fuselage_cockpit_glass_{n}", OML, shift(OML, lp, -0.007), coll, M.mat("glass_cockpit"), off=-0.0035,
                        step=0.045)
            ring(f"fuselage_cockpit_reveal_{n}", OML, lp, [(-0.0055, -0.0095), (-0.003, -0.025), (0, -SKIN_T)], coll,
                 M.mat("plastic_black"))
            mid = g.resample(shift(OML, lp, 0.026), 0.01)
            acc, last = 0.0, OML.pt(*mid[0])
            for q in mid:
                p = OML.pt(*q)
                acc += (p - last).length
                last = p
                if acc > 0.062:
                    acc = 0.0
                    bolts.append(q)
    # one metal surround for all panes, posts included
    lp = glazing_outline()
    ring("fuselage_cockpit_surround_edge", OML, lp, [(0, -0.001), (-0.0005, 0.0012), (-0.002, 0.0026), (-0.004, 0.0032)], coll,
         metal, angle=50)
    rim = shift(OML, lp, -0.004)
    u0, u1, v0, v1 = _box(rim)
    g.patch("fuselage_cockpit_surround", OML, _dense(u0 - 0.02, u1 + 0.02, 0.04), _dense(v0 - 0.02, v1 + 0.02, 0.045), coll, metal,
            holes=openings, lines=[rim + rim[:1]], off=0.0032, keep=lambda u, v: g.in_poly((u, v), rim))
    verts, faces = [], []
    for u, v in bolts:
        p, n = OML.pt(u, v), OML.nrm(u, v)
        a = n.orthogonal().normalized()
        b, k = n.cross(a), len(verts)
        for r, h in ((0.0042, 0.003), (0.0042, 0.0036), (0.0036, 0.0039), (0.0014, 0.0037)):
            verts += [p + (a * math.cos(q) + b * math.sin(q)) * r + n * h for q in (2 * math.pi * j / 10 for j in range(10))]
        faces += [(k + 10 * r + j, k + 10 * r + (j + 1) % 10, k + 10 * r + 10 + (j + 1) % 10, k + 10 * r + 10 + j)
                  for r in range(3) for j in range(10)]
        faces.append(tuple(range(k + 30, k + 40)))
    g.fix_normals(g.mesh_obj("fuselage_cockpit_fasteners", verts, faces, coll, M.mat("steel_dark")))


def flush_handle(tag, loop, coll, depth=0.02):
    """Recessed pan with a flat lever lying flush with the skin."""
    us, vs = [p[0] for p in loop], [p[1] for p in loop]
    cu, cv = (min(us) + max(us)) / 2, (min(vs) + max(vs)) / 2
    lever = [(cu + (u - cu) * 0.93, cv + (v - cv) * 0.62) for u, v in loop]
    obs = [ring("t", OML, loop, [(0.0025, 0.0003), (0.0008, 0.0006), (0, -0.0004), (0, -depth)], coll, M.mat("aluminium")),
           g.loop_fill("t", OML, loop, coll, M.mat("steel_dark"), off=-depth, step=0.05),
           g.loop_fill("t", OML, shift(OML, lever, -0.0012), coll, M.mat("aluminium"), off=-0.0008, step=0.05),
           ring("t", OML, lever, [(-0.0012, -0.0008), (0, -0.0018), (0, -0.009)], coll, M.mat("aluminium"))]
    return g.join(f"fuselage_{tag}_handle", obs)


# ---------------------------------------------------------------- main door with airstair
OPEN_A = math.radians(118)   # door angle for which the treads are level
SILL_Z = P.FLOOR_Z + 0.025   # everything on the door above this height may stand proud over the cabin sill


def _door_depth(v):
    """Door thickness: thin where it passes outboard of the cabin floor and sill."""
    z = OML.fn(P.DOOR_X, v)[2]
    return g.lerp(0.019, 0.09, g.smoothstep(SILL_Z + 0.005, SILL_Z + 0.03, z))


def _drive(ob, axis, hinge, angle):
    """Rotate ob from angle (door shut) to zero (door open at OPEN_A) as the door hinge turns."""
    d = ob.driver_add("rotation_euler", axis).driver
    var = d.variables.new()
    var.name = "a"
    var.targets[0].id, var.targets[0].data_path = hinge, "rotation_euler[0]"
    d.expression = f"{angle:.5f}*max(0,1-a/{OPEN_A:.5f})"


def main_door(coll, paint):
    loop = door_loop()
    hinge_p = OML.pt(*P.FUS.uv_at_z(P.DOOR_X, P.DOOR_Z0, -1)) + Vector((0, -0.004, -0.008))
    hinge = g.empty("fuselage_door_hinge", hinge_p, coll)
    back = Matrix.Translation(-hinge_p)

    def fix(ob, name=None):
        if name:
            ob.name = ob.data.name = name
        ob.parent, ob.matrix_parent_inverse = hinge, back
        return ob

    # frame of the opening: skin edge, seal land and landing behind it
    ring("fuselage_door_frame", OML, loop, [(0, 0), (0, -0.003), (0.034, -0.0032), (0.034, -SKIN_T)], coll, M.mat("rubber"))

    # scuff plate between the cabin sill and the lower edge of the opening
    land = shift(OML, loop, 0.033)
    top = P.FUS.uv_at_z(P.DOOR_X, P.FLOOR_Z - 0.021, -1)[1]
    a0, a1, b0, _ = _box(land)
    g.patch("fuselage_door_scuff_plate", BARE, np.linspace(a0 - 0.01, a1 + 0.01, 14), np.linspace(b0 - 0.01, top, 12), coll,
            M.mat("aluminium"), lines=[land + land[:1]], off=-0.037, keep=lambda u, v: v < top and g.in_poly((u, v), land))

    skin = shift(OML, loop, -0.004)
    grip = on_side(P.DOOR_X + 0.20, -0.17, 0.20, 0.055, 0.016, -1, 5)
    u0, u1, v0, v1 = _box(skin)
    local = [(lp, m) for lp, m in paint if _box(lp)[1] > u0 and _box(lp)[0] < u1 and _box(lp)[2] < v1 and _box(lp)[3] > v0]
    fix(g.patch("fuselage_door_skin", OML, np.linspace(u0 - 0.02, u1 + 0.02, 16), np.linspace(v0 - 0.02, v1 + 0.02, 60), coll,
                skin_mats(), holes=[grip], regions=local, lines=[skin + skin[:1]],
                keep=lambda u, v: g.in_poly((u, v), skin)))
    fix(flush_handle("door", grip, coll, 0.024))
    # edge of the panel with its bulb seal, then the lining
    rows = []
    for o, h in ((0, 0.0), (0, -0.006), (0.0034, -0.0075), (0.0034, -0.0105), (0, -0.012), (0, None), (-0.005, None)):
        q = shift(OML, skin, o) if o else skin
        rows.append([OML.pt(u, v, (0.004 if not o else 0) - _door_depth(v) if h is None else h) for u, v in q])
    n = len(skin)
    fix(g.fix_normals(g.mesh_obj("fuselage_door_edge", [p for r in rows for p in r], [
        (r * n + i, r * n + (i + 1) % n, r * n + n + (i + 1) % n, r * n + n + i) for r in range(len(rows) - 1) for i in range(n)],
        coll, [M.mat("aluminium"), M.mat("rubber")], face_mats=[1 if 1 <= r <= 3 else 0 for r in range(len(rows) - 1) for _ in range(n)])))
    lining = shift(OML, skin, -0.005)
    inside = g.Surface(lambda u, v: OML.pt(u, v, -_door_depth(v)))
    steps = [P.FUS.uv_at_z(P.DOOR_X, SILL_Z + d, -1)[1] for d in (0.005, 0.012, 0.018, 0.024, 0.03)]
    fix(g.patch("fuselage_door_lining", inside, np.linspace(u0 - 0.02, u1 + 0.02, 12),
                sorted(list(np.linspace(v0 - 0.02, v1 + 0.02, 44)) + steps), coll, M.mat("lacquer_ivory"),
                lines=[lining + lining[:1]], keep=lambda u, v: g.in_poly((u, v), lining), flip=True))
    airstair(coll, hinge, hinge_p, fix)
    hinge.rotation_euler.x = math.radians(DOOR_OPEN_DEG)
    return hinge


def _bend(pts, r, seg=6):
    """Polyline with rounded corners."""
    P3 = [Vector(p) for p in pts]
    out = [P3[0]]
    for a, b, c in zip(P3, P3[1:], P3[2:]):
        d0, d1 = (a - b).normalized(), (c - b).normalized()
        k = min(r, (a - b).length * 0.45, (c - b).length * 0.45)
        p0, p1 = b + d0 * k, b + d1 * k
        out += [(p0.lerp(b, t)).lerp(b.lerp(p1, t), t) for t in (i / seg for i in range(seg + 1))]
    return out + [P3[-1]]


def airstair(coll, hinge, hinge_p, fix):
    """Six treads and folding handrails, laid out in the open pose and turned into the closed one.

    Four treads sit between side panels on the door; the last two are on a section that folds back
    over them. The section and the rails follow the door angle through drivers.
    """
    X = P.DOOR_X
    shut = Matrix.Translation(hinge_p) @ Matrix.Rotation(-OPEN_A, 4, "X") @ Matrix.Translation(-hinge_p)
    alu, dark, cream = M.mat("aluminium"), M.mat("rubber"), M.mat("lacquer_ivory")
    y0, z0, dy, dz, deep = -1.285, -1.06, -0.378, -0.26, 0.26
    tread = [Vector((X, y0 + dy * i, z0 + dz * i)) for i in range(4)]

    def step(p, w, d):
        """Tread with its walking surface at p, a grip pad and a bright nosing."""
        obs = [g.rbox("t", p + Vector((0, 0.004, -0.018)), (w, d - 0.008, 0.034), coll, cream, r=0.005),
               g.rbox("t", p + Vector((0, -d / 2 + 0.010, -0.017)), (w, 0.022, 0.038), coll, alu, r=0.004),
               g.rbox("t", p + Vector((0, 0.012, 0.0003)), (w - 0.04, d - 0.055, 0.005), coll, dark, r=0.002, seg=2)]
        obs += [g.rbox("t", p + Vector((0, -d / 2 + 0.045 + k * 0.024, 0.0032)), (w - 0.05, 0.007, 0.003), coll, dark, r=0.001, seg=1)
                for k in range(int((d - 0.075) / 0.024) + 1)]
        return g.join("t", obs)

    def closed(ob):
        ob.data.transform(shut)
        return ob

    for i, p in enumerate(tread):
        fix(closed(step(p, 0.715, deep)), f"fuselage_door_tread_{i + 1}")

    # side panels from the lining up to the nosing line, in the closed pose
    nose = [shut @ (p + Vector((0, -deep / 2, 0))) for p in tread]
    slope = (nose[-1] - nose[0]).normalized()
    foot, head = SILL_Z + 0.012, nose[-1].z + 0.05
    at = lambda z: nose[0] + slope * ((z - nose[0].z) / slope.z)  # noqa: E731
    arc = [OML.pt(X, OML.v_at_z(X, z, -1), -0.0885) for z in np.linspace(foot + 0.02, head, 30)]
    outline = [(p.y, p.z) for p in arc] + [(at(head).y, head), (at(foot).y, foot), (arc[0].y, foot)]
    for s, t in ((-1, "F"), (1, "A")):
        fix(g.prism(f"fuselage_door_stair_side_{t}", g.rounded_poly(outline, [0] * 30 + [0.03, 0.05, 0]), "YZ",
                    X + s * 0.372 - 0.011, X + s * 0.372 + 0.011, coll, cream, bevel=0.004))

    # lower section on its own hinge
    pitch = Vector((0, dy, dz)).normalized()                      # down the stairs
    up = Vector((0, dz, -dy)).normalized()
    pivot = tread[-1] + Vector((0, -deep / 2 - 0.03, 0)) + up * 0.085
    run = Vector((0, -math.cos(math.radians(53)), -math.sin(math.radians(53))))
    length = (pivot.z - P.GROUND_Z - 0.03) / -run.z
    obs = []
    for s in (-1, 1):
        o = Vector((s * 0.318, 0, 0))
        a, b, c = pivot + o - run * 0.03, pivot + o + run * length, Vector((0.012, 0, 0))
        nr = Vector((0, run.z, -run.y)) * 0.024
        obs.append(g.loft("t", [[q + c + nr, q - c + nr, q - c - nr, q + c - nr] for q in (a, b)], coll, alu))
        obs.append(g.rbox("t", b + Vector((0, 0, 0.004)), (0.05, 0.07, 0.03), coll, dark, r=0.008))
        obs.append(g.cyl("t", pivot + o * 0.95, pivot + o * 1.12, 0.016, coll, M.mat("steel_dark"), seg=20))
    for z in (tread[-1].z - 0.275, tread[-1].z - 0.565):
        k = (pivot.z - z) / -run.z
        obs.append(step(pivot + run * k + Vector((0, 0.105, 0)), 0.61, 0.24))
    low = closed(g.join("fuselage_door_lower_stair", obs))
    e = g.empty("fuselage_door_fold_hinge", shut @ pivot, coll, hinge)
    e.matrix_parent_inverse = Matrix.Translation(-hinge_p)
    low.parent, low.matrix_parent_inverse = e, Matrix.Translation(-(shut @ pivot))
    turn = math.degrees(math.atan2(-pitch.z, -pitch.y)) - (180 + 53)
    _drive(e, 0, hinge, math.radians(turn))
    for s in (-1, 1):  # brackets carrying the fold hinge on the side panels
        q = shut @ (pivot + Vector((s * 0.352, 0, 0)))
        foot_p = at(q.z - 0.03) + Vector((s * 0.366, -0.01, 0))
        fix(g.join("t", [g.cyl("t", q - Vector((0.010, 0, 0)), q + Vector((0.016, 0, 0)), 0.024, coll, alu, seg=24),
                         g.tube("t", [q + Vector((s * 0.008, 0, 0)), foot_p], 0.013, coll, alu)]),
            f"fuselage_door_fold_bracket_{'FA'[s > 0]}")

    # handrails: hinged along the side panels, folded flat over the treads when shut
    for s, t, lift in ((-1, "F", 0.017), (1, "A", 0.043)):
        base = tread[0] + Vector((0, -deep / 2, 0)) + up * lift
        base = base + Vector((s * 0.372, 0, 0))
        end = base + pitch * ((tread[-1] - tread[0]).length - 0.02)
        z = Vector((0, 0, 0.80))
        # the first post leans down the stairs, otherwise the folded rail would reach below the cabin floor
        top0, top1 = base + up * z.dot(up) - pitch * 0.12, end + z
        obs = [g.tube("t", _bend([base, top0 + pitch * 0.02, top1 - pitch * 0.02, end], 0.12), 0.0125, coll, M.mat("nickel"), seg=14)]
        mid = base.lerp(end, 0.5)
        obs.append(g.cyl("t", mid, mid + z, 0.009, coll, M.mat("nickel"), seg=12))
        obs.append(g.tube("t", [base.lerp(top0, 0.5), end + z * 0.5], 0.0075, coll, M.mat("nickel"), seg=12))
        frame = Matrix(((0, 1, 0), (pitch.y, 0, up.y), (pitch.z, 0, up.z))).to_4x4()
        axis = shut @ Matrix.Translation(base) @ frame
        rail = g.join(f"fuselage_door_handrail_{t}", obs)
        rail.data.transform(axis.inverted() @ shut)
        e = g.empty(f"fuselage_door_rail_hinge_{t}", (0, 0, 0), coll, hinge)
        e.matrix_parent_inverse = Matrix.Translation(-hinge_p) @ axis
        rail.parent = e
        _drive(e, 0, hinge, s * math.pi / 2)
        socks = []
        for q in (base, mid, end):
            a, b = shut @ (q - pitch * 0.022), shut @ (q + pitch * 0.022)
            c = shut @ (q - up * (lift + 0.01))
            socks += [g.cyl("t", a, b, 0.0165, coll, alu, seg=16), g.cyl("t", c, (a + b) / 2, 0.012, coll, alu, seg=16)]
        fix(g.join("t", socks), f"fuselage_door_rail_sockets_{t}")


# ---------------------------------------------------------------- joints and panels
def seam(name, pts, coll, paint, width=0.0022, off=0.0005):
    """Fine skin joint that is a little darker than whatever paint it crosses."""
    mats = [M.custom("fuselage_seam_white", (0.36, 0.37, 0.39), 0.5), M.custom("fuselage_seam_navy", (0.003, 0.006, 0.017), 0.5),
            M.custom("fuselage_seam_grey", (0.13, 0.14, 0.155), 0.5)]
    a, b = (shift(OML, pts, k * width / 2, closed=False) for k in (1, -1))
    n = len(pts)
    x0, x1 = min(p[0] for p in pts), max(p[0] for p in pts)
    near = [(lp, m) for lp, m in paint if _box(lp)[0] <= x1 and _box(lp)[1] >= x0]
    fm = [min(paint_at(near, *(g.lerp(p, q, 0.5) for p, q in zip(pts[i], pts[i + 1]))), 2) for i in range(n - 1)]
    return g.mesh_obj(name, [OML.pt(*p, off) for p in a + b], [(i, i + 1, n + i + 1, n + i) for i in range(n - 1)], coll,
                      mats, face_mats=fm)


def seam_lines():
    """[(polyline, width)] of the circumferential and longitudinal skin joints."""
    ln = fairing_joint(1)
    lim = lambda x: abs(float(np.interp(x, [p[0] for p in ln], [p[1] for p in ln])))  # noqa: E731
    out = []
    for x in (3.95, 5.66, 7.475, 10.175, 13.0, 15.3, aft(17.6), aft(19.2), aft(20.9)):
        top = lim(x) - 0.01 if 5.8 < x < 16.5 else VK
        n = int(2 * top / 0.045)
        out.append(([(x, g.lerp(-top, top, i / n)) for i in range(n + 1)], 0.0022))
    for s in (-1, 1):
        for th, x0, x1 in ((33, 3.95, aft(17.6)), (102, 5.66, 15.3), (145, 1.1, 3.95), (100, aft(17.6), aft(20.9))):
            out.append(([(x, s * OML.v(th)) for x in _dense(x0, x1, 0.06)], 0.0018))
    return out


def joints(coll, paint):
    g.join("fuselage_skin_joints", [seam("t", ln, coll, paint, w) for ln, w in seam_lines()])
    seam("fuselage_radome_joint", [(1.1, g.lerp(-VK, VK, i / 200)) for i in range(201)], coll, paint, 0.004, 0.0006)


def rivet_row(name, spots, r, coll, mat, h=0.0012, seg=12):
    """Low round heads at (u, v) spots."""
    verts, faces = [], []
    for u, v in spots:
        p, n = OML.pt(u, v), OML.nrm(u, v)
        a = n.orthogonal().normalized()
        b, k = n.cross(a), len(verts)
        for q, e in ((1, -0.0005), (1, h * 0.6), (0.85, h)):
            verts += [p + (a * math.cos(t) + b * math.sin(t)) * r * q + n * e
                      for t in (2 * math.pi * j / seg for j in range(seg))]
        faces += [(k + seg * i + j, k + seg * i + (j + 1) % seg, k + seg * (i + 1) + (j + 1) % seg, k + seg * (i + 1) + j)
                  for i in range(2) for j in range(seg)]
        faces.append(tuple(range(k + 2 * seg, k + 3 * seg)))
    return g.fix_normals(g.mesh_obj(name, verts, faces, coll, mat))


def panels(coll, paint):
    line = M.custom("fuselage_panel_line", (0.1, 0.105, 0.11), 0.6)
    spec = {  # name: loop
        "avionics_L": on_side(2.97, -0.55, 0.62, 0.29, 0.05, -1), "avionics_R": on_side(2.97, -0.55, 0.62, 0.29, 0.05, 1),
        "ground_power": on_side(4.75, -0.62, 0.30, 0.22, 0.03, 1), "oxygen": on_side(5.30, -0.60, 0.24, 0.18, 0.03, 1),
        "refuel": on_side(6.35, -0.42, 0.34, 0.26, 0.035, 1),
        "water": on_side(16.75, -0.52, 0.30, 0.22, 0.03, 1), "waste": on_side(aft(17.25), -0.42, 0.26, 0.22, 0.03, 1),
        "hydraulics": on_side(aft(18.2), -0.36, 0.42, 0.28, 0.04, -1), "apu_L": on_side(aft(20.05), -0.10, 1.1, 0.34, 0.05, -1),
        "apu_R": on_side(aft(20.05), -0.10, 1.1, 0.34, 0.05, 1)}
    for s, t in ((-1, "L"), (1, "R")):
        for k, (x0, x1, a, b) in enumerate(((8.0, 9.1, 0.16, 0.95), (9.3, 10.9, 0.16, 0.95), (11.2, 12.8, 0.16, 0.95))):
            lp = g.resample(g.rounded_rect((x0 + x1) / 2, (a + b) / 2, x1 - x0, b - a, 0.06, 5), 0.06)
            spec[f"belly{k + 1}_{t}"] = on_belly([(x, s * y) for x, y in lp])
    spots = []
    for nm, lp in spec.items():
        w = 0.0014
        if nm.startswith("belly"):
            seam(f"fuselage_panel_{nm}", lp + lp[:1], coll, paint, 0.0028, 0.0008)
        else:
            ring(f"fuselage_panel_{nm}", OML, lp, [(-w, 0.0002), (-w, 0.0008), (w, 0.0008), (w, 0.0002)], coll, line)
        inner = shift(OML, lp, -0.022)
        acc, last, gap = 0.0, OML.pt(*inner[0]), 0.16 if nm.startswith("belly") else 0.11
        for q in g.resample(inner, 0.01):
            p = OML.pt(*q)
            acc, last = acc + (p - last).length, p
            if acc > gap:
                acc = 0.0
                if paint_at(paint, *q) != NAVY:
                    spots.append(q)
    rivet_row("fuselage_panel_latches", spots, 0.0045, coll, M.mat("aluminium"), 0.0008)


# ---------------------------------------------------------------- fittings
def seat(ob, u, v, yaw=0.0, name=None):
    """Place a part modelled at the origin (x forward, z outward) on the skin."""
    n = OML.nrm(u, v)
    f = Vector((-1, 0, 0))
    f = (f - n * f.dot(n)).normalized()
    m = Matrix((f, n.cross(f), n)).transposed().to_4x4()
    m.translation = OML.pt(u, v)
    ob.data.transform(m @ Matrix.Rotation(math.radians(yaw), 4, "Z"))
    if name:
        ob.name = ob.data.name = name
    return ob


def disc(r, h, coll, mat, z0=-0.002, seg=32, e=0.0012):
    """Round plate with a softened rim."""
    return g.revolve("t", [(z0, r), (h - e, r), (h - e * 0.3, r - e * 0.3), (h, r - e), (h, 0.0)], coll, mat, axis="Z", seg=seg)


def blade(coll, mat, chord, tip, height, sweep, t=0.1, base=True):
    """Swept blade standing on the skin, leading edge forward."""
    sec, rings = g.airfoil(16, t, 0.0), []
    hs = [0.0, 0.25, 0.5, 0.75, 0.93, 0.98, 1.0]
    for h, k in zip([-0.01 / height] + hs[1:], (1, 1, 1, 1, 0.97, 0.88, 0.62)):
        c = g.lerp(chord, tip, h)
        x0 = chord / 2 - sweep * h - c * (1 - k) / 2
        rings.append([Vector((x0 - x * c * k, z * c * k, h * height)) for x, z in sec])
    ob = g.loft("t", rings, coll, mat)
    if not base:
        return ob
    foot = g.loft("t", [[Vector((r * chord * 0.62 * math.cos(a), r * chord * 0.17 * math.sin(a), z)) for a in
                         (2 * math.pi * k / 40 for k in range(40))] for r, z in ((1, -0.003), (1, 0.002), (0.96, 0.0035))], coll, mat)
    return g.join("t", [ob, foot])


def blister(name, u0, v0, length, width, height, coll, mat, nose=0.42, power=2.4):
    """Streamlined bump that follows the skin."""
    k = (Vector(OML.fn(u0, v0 + 0.01)) - Vector(OML.fn(u0, v0 - 0.01))).length / 0.02
    rings, n = [], 56
    for r in (1.0, 0.995, 0.98, 0.95, 0.9, 0.83, 0.74, 0.62, 0.48, 0.32, 0.16, 0.05):
        h = -0.002 if r == 1.0 else height * (1 - r ** power) ** 0.62
        ring_ = []
        for i in range(n):
            a = 2 * math.pi * i / n
            c = math.cos(a)
            ring_.append(OML.pt(u0 + c * r * length * (nose if c < 0 else 1 - nose), v0 + math.sin(a) * r * width / 2 / k, h))
        rings.append(ring_)
    return g.loft(name, rings, coll, mat, cap=(False, True), angle=60)


def beacon(name, u, v, coll):
    base = g.revolve("t", [(-0.004, 0.062), (0.006, 0.060), (0.010, 0.054), (0.012, 0.046), (0.012, 0.0)], coll,
                     M.mat("aluminium"), axis="Z", seg=40)
    dome = g.revolve("t", [(0.011, 0.045), (0.028, 0.044), (0.044, 0.039), (0.056, 0.029), (0.063, 0.016), (0.065, 0.0)], coll,
                     M.mat("light_red"), axis="Z", seg=40)
    return seat(g.join(name, [base, dome]), u, v, name=name)


def lamp(name, x, z, side, w, h, coll):
    """Flush oval light: reflector pan, bright element and lens."""
    lp = [(x + a, side * v) for a, v in ((p, OML.v_at_z(x, z, 1) + q) for p, q in g.superellipse(0, 0, w, h, 2.4, 40))]
    g.join(name, [ring("t", OML, lp, [(0.008, -0.0005), (0.0075, 0.0018), (0.006, 0.0026), (0.001, 0.0026), (0, 0.001)], coll,
                       M.mat("polished")),
                  g.loop_fill("t", OML, lp, coll, M.mat("mirror"), off=0.0006),
                  g.loop_fill("t", OML, shift(OML, lp, -h * 0.27), coll, M.mat("light_white"), off=0.0011),
                  g.loop_fill("t", OML, lp, coll, M.mat("light_lens"), off=0.0018)])


def pitot(coll):
    st, dark = M.mat("steel_dark"), M.mat("gap")
    al = M.mat("polished")
    sec = g.airfoil(12, 0.2, 0.0)
    strut = [[Vector((x0 + c / 2 - x * c, y * c, z)) for x, y in sec]
             for x0, z, c in ((-0.02, -0.004, 0.078), (-0.012, 0.02, 0.068), (0.004, 0.05, 0.056), (0.022, 0.076, 0.046))]
    plate = g.loft("t", [[Vector((-0.02 + r * 0.068 * math.cos(a), r * 0.036 * math.sin(a), z)) for a in
                          (2 * math.pi * k / 36 for k in range(36))] for r, z in ((1, -0.002), (1, 0.002), (0.95, 0.0035))], coll, al)
    tube = g.revolve("t", [(-0.012, 0.0), (-0.004, 0.006), (0.012, 0.0095), (0.10, 0.0095), (0.165, 0.0085), (0.196, 0.0062),
                           (0.198, 0.0055), (0.196, 0.0048), (0.17, 0.0045)], coll, al, seg=24)
    tube.data.transform(Matrix.Translation((0.0, 0, 0.078)))
    hole = g.revolve("t", [(0.171, 0.0046), (0.171, 0.0)], coll, dark, seg=16)
    hole.data.transform(Matrix.Translation((0.0, 0, 0.078)))
    heat = g.revolve("t", [(0.128, 0.0089), (0.1285, 0.0094), (0.142, 0.0092), (0.1425, 0.0086)], coll, st, seg=24)
    heat.data.transform(Matrix.Translation((0.0, 0, 0.078)))
    ob = g.join("t", [g.loft("t", strut, coll, al), plate, tube, hole, heat])
    ob.data.transform(Matrix.Translation((0.02, 0, 0)))  # foot of the mast at the origin
    return ob


def aoa_vane(coll):
    base = disc(0.048, 0.003, coll, M.mat("aluminium"))
    hub = g.revolve("t", [(0.002, 0.017), (0.012, 0.016), (0.015, 0.012), (0.016, 0.0)], coll, M.mat("polished"), axis="Z", seg=28)
    sec = g.airfoil(12, 0.13, 0.0)
    fin = [[Vector((x0 - x * c, y * c, z)) for x, y in sec]
           for x0, z, c in ((0.030, 0.006, 0.075), (-0.030, 0.045, 0.063), (-0.086, 0.081, 0.052), (-0.095, 0.085, 0.042))]
    return g.join("t", [base, hub, g.loft("t", fin, coll, M.mat("polished"))])


def static_port(coll):
    obs = [disc(0.040, 0.0016, coll, M.mat("polished"))]
    for k in range(5):
        a = 2 * math.pi * k / 5
        d = disc(0.0032, 0.0021, coll, M.mat("gap"), z0=0.001, seg=10, e=0.0002)
        d.data.transform(Matrix.Translation((0.018 * math.cos(a), 0.018 * math.sin(a), 0)))
        obs.append(d)
    return g.join("t", obs)


def nose_fittings(coll):
    for s, t in ((-1, "L"), (1, "R")):
        for k, (x, z, droop) in enumerate(((1.88, -0.49, 6), (2.17, -0.04, 0))):
            seat(pitot(coll), x, OML.v_at_z(x, z, s), -s * droop, f"fuselage_pitot_{t}{k + 1}")
        seat(aoa_vane(coll), 1.59, OML.v_at_z(1.59, -0.89, s), s * 12, f"fuselage_aoa_vane_{t}")
        for k, x in enumerate((1.84, 1.94)):
            seat(static_port(coll), x, OML.v_at_z(x, -0.87, s), name=f"fuselage_static_port_{t}{k + 1}")
    # total temperature probe and ice detector
    tat = g.join("t", [disc(0.034, 0.003, coll, M.mat("aluminium")),
                       g.loft("t", [[Vector((0.018 - x * 0.036, y * 0.036, z)) for x, y in g.airfoil(10, 0.3, 0.0)] for z in (0, 0.052)],
                              coll, M.mat("aluminium")),
                       g.revolve("t", [(-0.030, 0.007), (-0.028, 0.012), (0.030, 0.013), (0.032, 0.012), (0.031, 0.0105), (0.0, 0.010),
                                       (0.0, 0.0)], coll, M.mat("polished"), origin=(0, 0, 0.058), seg=24)])
    seat(tat, 2.42, OML.v_at_z(2.42, -0.60, 1), name="fuselage_tat_probe")
    ice = g.join("t", [disc(0.03, 0.003, coll, M.mat("aluminium")),
                       g.loft("t", [[Vector((0.017 - x * 0.034, y * 0.034, z)) for x, y in g.airfoil(10, 0.35, 0.0)] for z in (0, 0.03)],
                              coll, M.mat("aluminium")),
                       g.revolve("t", [(0.028, 0.0035), (0.052, 0.0034), (0.054, 0.002), (0.054, 0.0)], coll, M.mat("chrome"), axis="Z", seg=14)])
    seat(ice, 2.42, OML.v_at_z(2.42, -0.60, -1), name="fuselage_ice_detector")
    camera_housing(coll)


def camera_housing(coll):
    """Streamlined housing ahead of the windshield with a dark window in its blunt front."""
    length, width, height, nose = 0.55, 0.25, 0.07, 0.40
    u0 = P._x_at(0.0, SURROUND_Z[0]) - 0.012 - length * (1 - nose)
    k = (Vector(OML.fn(u0, 0.01)) - Vector(OML.fn(u0, -0.01))).length / 0.02

    def at(a, r, low=0.0):
        """Point at angle a (0 = straight ahead) and relative radius r of the footprint."""
        c, s = math.cos(a), math.sin(a)
        q = (abs(c) ** 2.3 + abs(s) ** 2.3) ** (-1 / 2.3) * r
        power = g.lerp(1.7, 3.2, (1 + c) / 2)
        h = height * max(0.0, 1 - r ** power) ** 0.62
        return OML.pt(u0 - c * q * length * (nose if c > 0 else 1 - nose), s * q * width / 2 / k, h - low)

    rs = (1.0, 0.998, 0.99, 0.975, 0.95, 0.915, 0.87, 0.81, 0.74, 0.65, 0.54, 0.42, 0.30, 0.18, 0.07)
    g.loft("fuselage_camera_housing", [[at(2 * math.pi * i / 72, r, 0.003 if r == 1.0 else 0) for i in range(72)] for r in rs], coll,
           M.mat("paint_navy"), cap=(False, True), angle=60)
    # window outlined in front view (y, height above the skin at the nose) and projected back onto the dome
    foot = at(0.0, 1.0)

    def front(y, z):
        """Point of the blunt front seen from ahead at lateral position y, z above the foot."""
        a, r = y / 0.1, 0.8
        for _ in range(12):  # Newton
            p, pa, pr = at(a, r), at(a + 1e-4, r), at(a, r + 1e-4)
            ya, yr, za, zr = ((q - w) * 1e4 for q, w in ((pa.y, p.y), (pr.y, p.y), (pa.z, p.z), (pr.z, p.z)))
            ey, ez = y - p.y, z + foot.z - p.z
            det = ya * zr - yr * za
            a += max(-0.4, min(0.4, (ey * zr - ez * yr) / det))
            r = max(0.2, min(0.995, r + (ya * ez - za * ey) / det))
            if abs(ey) + abs(ez) < 1e-8:
                break
        return at(a, r)

    face = g.Surface(lambda u, z: front(u - 1, z))  # dirs() needs u > 0
    if face.nrm(1, 0.04).x > 0:
        face.sign = -1.0
    lp = g.resample(g.rounded_rect(1, 0.041, 0.112, 0.036, 0.012, 6), 0.007)
    ring("fuselage_camera_window_seal", face, lp, [(0.005, -0.0008), (0.0045, 0.0012), (0.0032, 0.0018), (0.0004, 0.0018), (-0.001, 0.0008)],
         coll, M.mat("rubber"))
    g.loop_fill("fuselage_camera_window", face, lp, coll, M.mat("screen_off"), off=0.0010, step=0.010)


def duct(name, loop, vec, coll, lip=0.006):
    """Inlet with a rolled metal lip and a dark throat that runs along vec."""
    n, vec = len(loop), Vector(vec)
    ring(f"{name}_lip", OML, loop, [(lip, -0.0005), (lip * 0.85, 0.002), (lip * 0.4, 0.0036), (-0.001, 0.0028), (-0.0045, -0.001),
                                    (-0.006, -0.008), (-0.006, -0.018)], coll, M.mat("polished"), angle=60)
    base = [OML.pt(u, v, -0.012) for u, v in shift(OML, loop, -0.0055)]
    c = sum(base, Vector()) / n
    rows = [[c + (p - c) * k + vec * d for p in base] for k, d in ((1, 0), (0.97, 0.25), (0.9, 0.6), (0.8, 1.0))]
    ob = g.loft(f"{name}_throat", rows, coll, M.mat("composite_black"), cap=(False, True))
    ob.data.flip_normals()


def body_fittings(coll):
    white = M.mat("paint_white")
    for k, x in enumerate((5.2, 6.95)):
        blister(f"fuselage_crown_bump_{k + 1}", x, 0.0, 0.50, 0.30, 0.045, coll, white)
    for s, t in ((-1, "L"), (1, "R")):
        seat(blade(coll, white, 0.17, 0.09, 0.14, 0.085), 6.2, s * 0.25, name=f"fuselage_antenna_small_{t}")
    seat(blade(coll, white, 0.42, 0.20, 0.36, 0.26), 7.75, 0.0, name="fuselage_antenna_top")
    blister("fuselage_antenna_flat", 9.15, 0.0, 0.26, 0.16, 0.014, coll, white, nose=0.5, power=7)
    for k, x in enumerate((11.05, 11.35)):
        seat(blade(coll, white, 0.12, 0.07, 0.10, 0.055), x, 0.0, name=f"fuselage_antenna_aft_{k + 1}")
    seat(blade(coll, white, 0.28, 0.14, 0.277, 0.29), 5.54, VK, name="fuselage_antenna_belly")
    beacon("fuselage_beacon_top", 12.55, 0.0, coll)
    beacon("fuselage_beacon_belly", 10.05, VK, coll)
    for x, y, nm in ((4.15, 0.30, "fwd"), (16.55, -0.22, "aft")):
        ob = blade(coll, M.mat("aluminium"), 0.085, 0.06, 0.13, 0.055, 0.22, base=True)
        seat(ob, x, OML.v_at_y(x, y), name=f"fuselage_drain_mast_{nm}")
    for s, t in ((-1, "L"), (1, "R")):
        lamp(f"fuselage_wing_inspection_light_{t}", 6.10, -0.14, s, 0.13, 0.075, coll)
        lamp(f"fuselage_exit_light_{t}", 10.175, 0.42, s, 0.075, 0.045, coll)
        duct(f"fuselage_belly_inlet_{t}", belly_inlet(s), (0.0, 0.0, 0.17), coll, 0.009)
    lamp("fuselage_entry_light", 5.62, 0.02, -1, 0.075, 0.045, coll)


def tail_cone(coll):
    x, (w, zt, zb, zm, *_) = P.TAILCONE_X, OML.section(P.TAILCONE_X)
    zc, r = (zt + zb) / 2, w
    o = (0, 0, zc)
    # heat-stained band, rolled lip and hollow pipe
    g.revolve("fuselage_apu_exhaust_rim", [(x - 0.004, r - 0.004), (x - 0.002, r + 0.0008), (x + 0.045, r - 0.003), (x + 0.058, r - 0.0055),
                                           (x + 0.063, r - 0.011), (x + 0.060, r - 0.017), (x + 0.045, r - 0.020), (x + 0.0, r - 0.021)],
              coll, M.mat("titanium"), origin=o, seg=72, angle=50)
    # wide shroud with the narrower primary nozzle inside it, which keeps clear of the fin root above
    soot = M.custom("fuselage_soot", (0.025, 0.023, 0.021), 0.75, 0.3)
    g.revolve("fuselage_apu_exhaust_pipe", [(x + 0.002, r - 0.0205), (x - 0.16, r - 0.024), (x - 0.165, r - 0.028), (x - 0.165, 0.076)],
              coll, soot, origin=o, seg=72)
    g.revolve("fuselage_apu_exhaust_nozzle", [(x - 0.166, 0.082), (x - 0.095, 0.080), (x - 0.091, 0.0785), (x - 0.091, 0.0755),
                                              (x - 0.095, 0.074)], coll, M.mat("titanium"), origin=o, seg=64, angle=50)
    g.revolve("fuselage_apu_exhaust_duct", [(x - 0.095, 0.074), (x - 0.30, 0.072), (x - 0.8, 0.070), (x - 0.8, 0.0)], coll, soot,
              origin=o, seg=64)
    cone = [(x - 0.80, 0.0), (x - 0.795, 0.03), (x - 0.72, 0.034), (x - 0.55, 0.012), (x - 0.53, 0.0)]
    g.revolve("fuselage_apu_exhaust_plug", cone, coll, M.mat("titanium"), origin=o, seg=32)
    # APU inlet with turning vanes
    lp = apu_inlet()
    n = OML.nrm(APU_X, OML.v_at_z(APU_X, 0.74, 1))
    vec = n * -0.16 + Vector((0.05, 0, 0))
    duct("fuselage_apu_inlet", lp, vec, coll, 0.007)
    vanes = []
    vm = OML.v_at_z(APU_X, 0.74, 1)
    for k in range(-3, 4):
        a, b = (OML.pt(APU_X + k * 0.045, vm + q * 0.112, -0.014) for q in (-1, 1))
        d = (vec * 0.22 + Vector((0.012, 0, 0)))
        th = Vector((0.0022, 0, 0))
        vanes.append(g.loft("t", [[q - th, q + th, q + d + th, q + d - th] for q in (a, b)], coll, M.mat("aluminium")))
    g.join("fuselage_apu_inlet_vanes", vanes)
    # tail navigation light below the exhaust
    body = g.revolve("t", [(-0.006, 0.040), (0.004, 0.039), (0.008, 0.036), (0.009, 0.031), (0.009, 0.0)], coll, M.mat("aluminium"),
                     axis="Z", seg=36)
    lens = g.revolve("t", [(0.008, 0.030), (0.016, 0.029), (0.024, 0.024), (0.029, 0.015), (0.031, 0.0)], coll, M.mat("light_white"),
                     axis="Z", seg=36)
    ob = g.join("t", [body, lens])
    ob.data.transform(Matrix.Diagonal((1.6, 0.8, 1, 1)))
    seat(ob, P.TAILCONE_X - 0.21, VK, name="fuselage_tail_light")


def build(coll):
    paint = livery()
    shell(coll, paint)
    joints(coll, paint)
    panels(coll, paint)
    cabin_windows(coll)
    cockpit_windows(coll)
    for nm, lp in handles().items():
        flush_handle(nm, lp, coll, 0.012)
    main_door(coll, paint)
    nose_fittings(coll)
    body_fittings(coll)
    tail_cone(coll)
