"""Wings with blended winglets, separate control surfaces, polished leading edges and lights.

Everything is modelled on the starboard side and mirrored numerically. A point of the wing is addressed by
(u, xi): u is the span coordinate (y on the wing, arc length around the winglet) and xi = +-sqrt(chord fraction),
positive on the upper surface. Decals use the nearly orthonormal chart (u, x).
The mesh and surface helpers of this module are shared with tail.py.
"""
import math

import numpy as np
from mathutils import Vector
from mathutils.geometry import delaunay_2d_cdt

import g4lib as g
import materials as M
import params as P

FLAP_DEG = 0            # Fowler flap deflection in degrees, 0 = retracted

U_FLAP = (2.50, 4.90, 8.75)      # inboard end, split at the trailing edge kink, outboard end
U_AIL = (9.05, 11.70)
U_SPOILERS = ((2.95, 4.72), (5.06, 6.72), (6.76, 8.42))
U_ROOT = 0.90                    # the nose starts here, outboard of the ram air inlets of the belly fairing
U_LAMP = (1.82, 2.28)            # landing light window in the root leading edge
U_NAV = (12.02, 12.36)           # navigation light window at the winglet base
U_BEND = 11.95                   # the winglet curve starts here
CANT = 74.0                      # final winglet angle from the horizontal
GAP = 0.008

WHITE, DARK, BARE, BLACK = range(4)


def materials():
    return [M.mat("paint_white"), M.mat("gap"), M.mat("polished"), M.mat("composite_black")]


# ---------------------------------------------------------------- numerics
def unit(a):
    return a / np.maximum(np.linalg.norm(a, axis=-1, keepdims=True), 1e-12)


def sstep(a, b, x):
    t = np.clip((x - a) / (b - a), 0, 1)
    return t * t * (3 - 2 * t)


def quintic(t):
    t = np.clip(t, 0, 1)
    return t ** 3 * (10 - 15 * t + 6 * t * t)


class Table:
    """Smooth vectorised lookup of densely sampled functions (columns of y)."""

    def __init__(self, x, y):
        self.x, self.y = np.asarray(x, float), np.asarray(y, float)
        self.m = np.gradient(self.y, self.x, axis=0, edge_order=2)

    def __call__(self, q):
        q = np.clip(q, self.x[0], self.x[-1])
        i = np.clip(np.searchsorted(self.x, q, side="right") - 1, 0, len(self.x) - 2)
        h = self.x[i + 1] - self.x[i]
        t = ((q - self.x[i]) / h)[..., None]
        h, t2, t3 = h[..., None], t * t, t * t * t
        return ((2 * t3 - 3 * t2 + 1) * self.y[i] + (t3 - 2 * t2 + t) * h * self.m[i]
                + (3 * t2 - 2 * t3) * self.y[i + 1] + (t3 - t2) * h * self.m[i + 1])


def soft_kinks(pts, w):
    """P-chip through a polyline whose interior kinks are rounded by a parabola of half width w."""
    ks = [pts[0]]
    for a, p, b in zip(pts, pts[1:], pts[2:]):
        s0, s1 = (p[1] - a[1]) / (p[0] - a[0]), (b[1] - p[1]) / (b[0] - p[0])
        r = min(w, 0.45 * (p[0] - a[0]), 0.45 * (b[0] - p[0]))
        for t in np.linspace(-r, r, 9):
            ks.append((p[0] + t, p[1] + s0 * t + (s1 - s0) * (t + r) ** 2 / (4 * r)))
    ks.append(pts[-1])
    return g.Pchip([k[0] for k in ks], [k[1] for k in ks])

# modified four-digit thickness form with the crest at 40 % chord (blunt nose, flat top)
_R1 = 0.2 * 0.36 / (0.588 - 1.2 * 0.315)
_A0 = 0.296904
_FWD = (0.75 - 1.875 * _A0 / 0.4 ** 0.5 - 0.04 / _R1, -1.875 + 1.25 * _A0 / 0.4 ** 1.5 + 0.2 / _R1,
        1.5625 - 0.375 * _A0 / 0.4 ** 2.5 - 0.25 / _R1)
_AFT = (0.002, 0.315, (0.294 - 1.2 * 0.315) / 0.36, (-0.196 + 0.6 * 0.315) / 0.216)


def half_thickness(r, tc):
    """r = sqrt(chord fraction) keeps the nose smooth."""
    x, q = r * r, 1 - r * r
    f = _A0 * r + _FWD[0] * x + _FWD[1] * x ** 2 + _FWD[2] * x ** 3
    a = _AFT[0] + _AFT[1] * q + _AFT[2] * q ** 2 + _AFT[3] * q ** 3
    return np.where(x < 0.4, f, a) * tc / 0.2


def camber_line(x, m, aft, p=0.4):
    w = np.clip((x - 0.4) / 0.6, 0, 1)
    return (np.where(x < p, m / p ** 2 * (2 * p * x - x * x),
                     m / (1 - p) ** 2 * ((1 - 2 * p) + 2 * p * x - x * x))
            + aft * 6.75 * w * w * (1 - w))


# ---------------------------------------------------------------- mesh accumulator
class Acc:
    """Collects vertex grids with exact normals; emit() makes one object, optionally mirrored to port."""

    def __init__(self):
        self.v, self.n, self.f, self.m, self.k = [], [], [], [], 0

    def grid(self, X, N, mat=0):
        """X, N: (rows, cols, 3). mat: index or a (rows-1, cols-1) array. Winding follows N."""
        X = np.asarray(X, float)
        N = np.broadcast_to(np.asarray(N, float), X.shape)
        r, c = X.shape[:2]
        i = np.arange(r * c).reshape(r, c)
        a, b, d, e = i[:-1, :-1].ravel(), i[1:, :-1].ravel(), i[1:, 1:].ravel(), i[:-1, 1:].ravel()
        x, n = X.reshape(-1, 3), N.reshape(-1, 3)
        fn = np.cross(x[d] - x[a], x[e] - x[b])
        neg = np.einsum("ij,ij->i", fn, n[a] + n[b] + n[d] + n[e]) < 0
        q = np.stack([a, b, d, e], 1)
        q[neg] = q[neg][:, ::-1]
        self.v.append(x)
        self.n.append(n)
        self.f.append(q + self.k)
        self.m.append(np.broadcast_to(np.asarray(mat, int), (r - 1, c - 1)).ravel())
        self.k += len(x)

    def faces(self, X, N, F, mat=0):
        """Loose polygons; F holds equally long index rows. Winding follows N."""
        X, N, F = np.asarray(X, float), np.asarray(N, float), np.array(F, int)
        fn = np.cross(X[F[:, 1]] - X[F[:, 0]], X[F[:, 2]] - X[F[:, 0]])
        neg = np.einsum("ij,ij->i", fn, N[F[:, 0]]) < 0
        F[neg] = F[neg][:, ::-1]
        self.v.append(X)
        self.n.append(N)
        self.f.append(F + self.k)
        self.m.append(np.full(len(F), mat))
        self.k += len(X)

    def wall(self, A, B, toward, mat=DARK):
        """Flat strip between two polylines, facing roughly the given direction."""
        A, B = np.asarray(A, float), np.asarray(B, float)
        t = np.gradient(A, axis=0)
        n = np.cross(t, B - A)
        bad = np.linalg.norm(n, axis=1) < 1e-10
        n = unit(n)
        n[bad] = unit(np.asarray(toward, float))
        s = np.sign(np.einsum("ij,j->i", n, np.asarray(toward, float)))
        n = n * np.where(s == 0, 1, s)[:, None]
        self.grid(np.stack([A, B]), np.stack([n, n]), mat)

    def mirrored(self):
        """Append the port copy of everything collected so far."""
        k, flip = self.k, np.array([1, -1, 1])
        self.v += [x * flip for x in self.v]
        self.n += [x * flip for x in self.n]
        self.f += [f[:, ::-1] + k for f in self.f]
        self.m += list(self.m)
        self.k *= 2
        return self

    def emit(self, name, coll, mats, side=1):
        v, n, m = (np.concatenate(a) for a in (self.v, self.n, self.m))
        f = [q for part in self.f for q in part[:, ::side].tolist()]
        if side < 0:
            v, n = v * [1, -1, 1], n * [1, -1, 1]
        used = sorted(set(m.tolist()))
        lut = np.zeros(max(used) + 1, int)
        lut[used] = range(len(used))
        return g.mesh_obj(name, v.tolist(), f, coll, [mats[i] for i in used],
                          face_mats=lut[m].tolist(), normals=n.tolist())

    def both(self, name, coll, mats):
        return [self.emit(name + "_R", coll, mats, 1), self.emit(name + "_L", coll, mats, -1)]


def ring_normals(R):
    """Outward normals of a (rows, k, 3) stack of open rings."""
    n = unit(np.cross(np.gradient(R, axis=0), np.gradient(R, axis=1)))
    out = np.einsum("ijk,ijk->", n, R - R.mean(axis=1, keepdims=True))
    return n if out > 0 else -n


def ring_from(U, L, NU, NL, r=0.004):
    """Section rings TE -> front (upper), rounded front corners, front -> TE (lower)."""
    out = []
    for X, N in ((U, NU), (L, NL)):
        t = unit(X[:, 1] - X[:, 0])
        n = N[:, 0]
        o = X[:, 0] + (t - n) * r
        arc = [o + r * (n * math.cos(a) - t * math.sin(a)) for a in np.linspace(0, math.pi / 2, 5)]
        keep = np.linalg.norm(X[0] - X[0, :1], axis=1) > 1.5 * r
        out.append((X[:, keep], np.stack(arc, 1)))
    (u, ua), (l, la) = out
    mid = np.stack([ua[:, -1] * (1 - f) + la[:, -1] * f for f in (0.33, 0.67)], 1)
    return np.concatenate([u[:, ::-1], ua, mid, la[:, ::-1], l], 1)


def body(acc, R, mat=0, e=0.003, hinged=True):
    """Closed control surface from section rings: skin, trailing edge, rounded and capped ends.

    hinged: the ring comes from ring_from() and its flat front face is painted dark.
    """
    if hinged:
        h = R.shape[1] // 2
        mat = np.array(np.broadcast_to(mat, (R.shape[0] - 1, R.shape[1] - 1)))
        mat[:, h - 2:h + 1] = DARK
    N = ring_normals(R)
    ew = np.minimum(e, 0.35 * np.linalg.norm(R - R[:, ::-1], axis=2, keepdims=True))
    s0, s1 = unit(R[1] - R[0]), unit(R[-2] - R[-1])
    head = [R[0] - ew[0] * N[0], R[0] + ew[0] * 0.3 * s0 - ew[0] * 0.3 * N[0], R[0] + ew[0] * s0]
    tail = [R[-1] + ew[-1] * s1, R[-1] + ew[-1] * 0.3 * s1 - ew[-1] * 0.3 * N[-1], R[-1] - ew[-1] * N[-1]]
    X = np.concatenate([np.stack(head), R[1:-1], np.stack(tail)])
    if np.ndim(mat):
        mat = np.concatenate([mat[:1]] * 2 + [mat] + [mat[-1:]] * 2)
        end0, end1 = mat[0, 0], mat[-1, 0]
        te = mat[:, 0]
    else:
        end0 = end1 = te = mat
    NX = ring_normals(X)
    acc.grid(X, NX, mat)
    aft = unit((X[:, 0] - X[:, 3]).mean(axis=0))
    acc.wall(X[:, 0], X[:, -1], aft, te if np.ndim(te) else mat)
    k = X.shape[1]
    h = k // 2
    acc.wall(X[0, :h], X[0, ::-1][:h], -s0.mean(axis=0), end0)
    acc.wall(X[-1, :h], X[-1, ::-1][:h], -s1.mean(axis=0), end1)


# ---------------------------------------------------------------- lifting surface
class Blade:
    """Lofted lifting surface. columns: LE x, chord, y, z, section tilt (rad), incidence (rad), t/c."""

    def __init__(self, u, cols, camber=0.006, aft=0.0):
        self.tab, self.camber, self.aft = Table(u, np.stack(cols, 1)), camber, aft
        self.u1 = u[-1]

    def __call__(self, u):
        return self.tab(np.asarray(u, float))

    def chord(self, u):
        return self(u)[..., 1]

    def te(self, u):
        c = self(u)
        return c[..., 0] + c[..., 1]

    def section(self, u, xi):
        c = self(u)
        r = np.abs(xi)
        return c[..., 1] * (camber_line(r * r, self.camber, self.aft) + np.sign(xi) * half_thickness(r, c[..., 6]))

    def place(self, u, a, b):
        """Section coordinates in metres (a along the chord, b normal to it) to space."""
        c = self(u)
        st, ct, si, ci = np.sin(c[..., 4]), np.cos(c[..., 4]), np.sin(c[..., 5]), np.cos(c[..., 5])
        up = -a * si + b * ci
        return np.stack([c[..., 0] + a * ci + b * si, c[..., 2] - st * up, c[..., 3] + ct * up], -1)

    def pt(self, u, xi):
        u, xi = np.broadcast_arrays(np.asarray(u, float), np.asarray(xi, float))
        return self.place(u, xi * xi * self.chord(u), self.section(u, xi))

    def nrm(self, u, xi, e=2e-3):
        u, xi = np.broadcast_arrays(np.asarray(u, float), np.asarray(xi, float))
        lo, hi = np.maximum(u - e, 0), np.minimum(u + e, self.u1)
        du = self.pt(hi, xi) - self.pt(lo, xi)
        dv = self.pt(u, np.minimum(xi + 1e-3, 1)) - self.pt(u, np.maximum(xi - 1e-3, -1))
        return -unit(np.cross(du, dv))

    def patch(self, acc, us, xa, xb, n, mat=0, off=0.0):
        """Skin between two chordwise limits given in xi per station (arrays or numbers)."""
        xa, xb = np.broadcast_to(xa, us.shape), np.broadcast_to(xb, us.shape)
        t = np.linspace(0, 1, n)
        X = xa[:, None] * (1 - t) + xb[:, None] * t
        U = np.broadcast_to(us[:, None], X.shape)
        N = self.nrm(U, X)
        Q = self.pt(U, X) + N * off
        acc.grid(Q, N, mat)
        return Q, N

    def patch_cut(self, acc, us, xa, xb, n, loop, mat=0):
        """patch() on the underside with the area inside a closed (x, y) loop left open. xa, xb: functions of u."""
        goal = np.array(loop)[:, ::-1]
        q = goal.copy()
        for _ in range(6):  # chart coordinates of the outline seen from straight below
            q += goal - self.chart(q, -1)[0][:, [1, 0]]
        c = self(q[:, 0])
        xi = -np.sqrt((q[:, 1] - c[:, 0]) / c[:, 1])
        hole = np.stack([q[:, 0], (xi - xa(q[:, 0])) / (xb(q[:, 0]) - xa(q[:, 0]))], 1)
        U, T = np.meshgrid(us, np.linspace(0, 1, n), indexing="ij")
        nodes = np.stack([U.ravel(), T.ravel()], 1)
        rim = (np.isin(nodes[:, 0], us[[0, -1]])) | (nodes[:, 1] == 0) | (nodes[:, 1] == 1)
        near = np.min(np.linalg.norm(nodes[:, None] - hole[None], axis=2), axis=1) < 0.018
        pts = [Vector(p) for p in np.concatenate([hole, nodes[rim | ~near]])]
        k = len(hole)
        out, _, tri, *_ = delaunay_2d_cdt(pts, [(i, (i + 1) % k) for i in range(k)], [], 0, 1e-7)
        p = np.array(out)
        tri = [t for t in tri if not g.in_poly(p[list(t)].mean(axis=0), hole)]
        x = xa(p[:, 0]) * (1 - p[:, 1]) + xb(p[:, 0]) * p[:, 1]
        used, tri = np.unique(np.array(tri), return_inverse=True)
        u, x = p[used, 0], x[used]
        acc.faces(self.pt(u, x), self.nrm(u, x), tri.reshape(-1, 3), mat)

    def xi_te(self, u, d, side=1):
        """xi at the distance d (metres) ahead of the trailing edge."""
        return side * np.sqrt(np.clip(1 - np.asarray(d) / self.chord(u), 0, 1))

    def chart(self, p, side=1, off=0.0):
        """Decal coordinates (u, x) to space, and the normals there."""
        p = np.asarray(p, float)
        c = self(p[..., 0])
        xi = side * np.sqrt(np.clip((p[..., 1] - c[..., 0]) / c[..., 1], 0, 1))
        n = self.nrm(p[..., 0], xi)
        return self.pt(p[..., 0], xi) + n * off, n

    def surface(self, side=1):
        """g4lib surface over (u, x) for loop fills."""
        s = g.Surface(lambda u, x: self.chart((u, x), side)[0])
        s.nrm = lambda u, x, e=0: Vector(self.chart((u, x), side)[1])
        return s


def line(acc, chart, pts, width=0.004, closed=False, off=0.0007, mat=DARK, step=0.04):
    """Thin strip along a polyline in chart coordinates. chart(p, off=) -> points, normals."""
    pts = np.array(g.resample([tuple(p) for p in pts], step, closed))
    if closed:
        A = np.array(g.offset_loop(pts, -width / 2))
        B = np.array(g.offset_loop(pts, width / 2))
        A, B = np.vstack([A, A[:1]]), np.vstack([B, B[:1]])
    else:
        t = unit(np.gradient(pts, axis=0))
        q = np.stack([-t[:, 1], t[:, 0]], 1) * width / 2
        A, B = pts + q, pts - q
    (a, na), (b, nb) = chart(A, off=off), chart(B, off=off)
    acc.grid(np.stack([a, b]), np.stack([na, nb]), mat)


def stations(u1, breaks, step, tip):
    """Span stations through all breakpoints, cosine-clustered towards a rounded tip."""
    b = sorted(set(round(x, 5) for x in breaks) | {0.0, round(u1 - tip, 5)})
    out = []
    for p, q in zip(b, b[1:]):
        k = max(1, int(math.ceil((q - p) / step(p))))
        out += list(np.linspace(p, q, k + 1)[:-1])
    out += list(u1 - tip * (1 - np.sin(np.linspace(0, math.pi / 2, 15))))
    out[-1] = u1
    return np.array(out)


def round_tip(u, u1, cap, corner, back):
    """Thickness factor and leading edge setback that close a blade with a rounded tip."""
    a = np.clip((u - (u1 - cap)) / cap, 0, 1)
    b = np.clip((u - (u1 - corner)) / corner, 0, 1)
    return np.sqrt(1 - a * a), back * (1 - np.sqrt(1 - b * b))


# ---------------------------------------------------------------- wing definition
def wing_blade():
    W = P.WING
    le = soft_kinks([(w[0], w[1]) for w in W], 0.6)
    te = soft_kinks([(w[0], w[1] + w[2]) for w in W], 0.85)
    zc, inc, tc = (g.Pchip([w[0] for w in W], [w[k] for w in W]) for k in (3, 4, 5))
    ua = np.linspace(0, U_BEND, 1400)
    ya = np.array([[le(u), te(u), zc(u), inc(u), tc(u)] for u in ua])
    sl_le = (W[3][1] - W[2][1]) / (W[3][0] - W[2][0])
    sl_te = (W[3][1] + W[3][2] - W[2][1] - W[2][2]) / (W[3][0] - W[2][0])
    th0 = math.atan((ya[-1, 2] - ya[-2, 2]) / (ua[1] - ua[0]))
    th1 = math.radians(CANT)
    ty, tz = P.SPAN / 2, P.WING[3][3] + P.WINGLET_H
    ay, az = 0.0, 0.0
    f = np.linspace(0, 1, 2000)
    bend = th0 + (th1 - th0) * quintic(f)
    cy, cz = np.trapezoid(np.cos(bend), f), np.trapezoid(np.sin(bend), f)
    for _ in range(8):  # the skin, not the chord line, has to touch the published span and height
        A, S = np.linalg.solve([[cy, math.cos(th1)], [cz, math.sin(th1)]],
                               [ty + ay - U_BEND, tz + az - ya[-1, 2]])
        ub = np.linspace(0, A + S, 900)[1:]
        th = th0 + (th1 - th0) * quintic(ub / A)
        full = np.concatenate([[0], ub])
        tf = np.concatenate([[th0], th])
        step = np.diff(full)
        yb = U_BEND + np.cumsum((np.cos(tf[1:]) + np.cos(tf[:-1])) / 2 * step)
        zb = ya[-1, 2] + np.cumsum((np.sin(tf[1:]) + np.sin(tf[:-1])) / 2 * step)
        ramp = quintic(full / (0.85 * A))
        area = np.concatenate([[0], np.cumsum((ramp[1:] + ramp[:-1]) / 2 * step)])

        def sweep(start, slope, end):
            k = (end - start - slope * full[-1]) / area[-1]
            return start + slope * full[1:] + k * area[1:]

        leb = sweep(ya[-1, 0], sl_le, P.WINGLET_TIP[1])
        teb = sweep(ya[-1, 1], sl_te, P.WINGLET_TIP[1] + P.WINGLET_TIP[2])
        mix = quintic(ub / A)
        u = np.concatenate([ua, U_BEND + ub])
        t_c = np.concatenate([ya[:, 4], ya[-1, 4] + (0.088 - ya[-1, 4]) * mix])
        thin, setback = round_tip(u, u[-1], 0.024, 0.13, 0.17)
        lex = np.concatenate([ya[:, 0], leb]) + setback
        tex = np.concatenate([ya[:, 1], teb])
        z = np.concatenate([ya[:, 2], zb])
        dih = np.concatenate([np.arctan(np.gradient(ya[:, 2], ua)) * sstep(0, 0.6, ua), th])
        rad = np.radians(np.concatenate([ya[:, 3], ya[-1, 3] * (1 - mix)]))
        bl = Blade(u, [lex, tex - lex, np.concatenate([ua, yb]), z, dih, rad, t_c * thin], 0.007, 0.011)
        X = bl.pt(np.linspace(u[-1] - 0.5, u[-1], 200)[:, None], np.linspace(-1, 1, 121)[None])
        ay += P.SPAN / 2 - X[..., 1].max()
        az += tz - X[..., 2].max()
    bl.bend_len = A
    return bl


class Layout:
    """Chordwise positions of the edges, as distances ahead of the trailing edge."""

    def __init__(self, w):
        self.w = w

    def _outer(self, u, d):
        u = np.asarray(u, float)
        k = 0.43 / float(self.w.chord(U_AIL[1]))
        return np.where(u > U_AIL[1], k * self.w.chord(u), d)

    def lower(self, u):   # skin joint ahead of the main gear slot, flap lip, aileron hinge
        x, y, sx, sy, _ = P.MAIN_BAY
        slot = float(self.w.te(y - sy / 2)) - (x - sx / 2) + 0.08
        return self._outer(u, np.interp(u, [0, y + sy / 2 + 0.05, 2.5, 4.9, 8.75, 9.05, 11.7],
                                        [slot, slot, 0.95, 0.90, 0.62, 0.605, 0.43]))

    def upper(self, u):   # spoiler hinge, then aileron hinge
        return self._outer(u, np.interp(u, [0, 2.5, 4.9, 8.75, 9.05, 11.7], [1.2, 1.17, 1.10, 0.80, 0.605, 0.43]))

    def shroud(self, u):  # spoiler trailing edge
        return np.interp(u, [2.5, 4.9, 8.75], [0.62, 0.60, 0.42])

    def lead(self, u):    # chord fraction of the polished strip
        return np.interp(u, [0, 4.9, 12.4, self.w.u1], [0.045, 0.058, 0.066, 0.075])


# ---------------------------------------------------------------- wing parts
def build_skin(w, lay, us):
    a = Acc()
    xl = np.sqrt(lay.lead(us))
    xu, xd = w.xi_te(us, lay.upper(us)), w.xi_te(us, lay.lower(us), -1)
    w.patch(a, us, xl, xu, 34, WHITE)
    w.patch(a, us, -xl, xd, 34, WHITE)

    def span(u0, u1):
        return us[(us > u0 - 1e-6) & (us < u1 + 1e-6)]

    plain = [(0, U_FLAP[0]), (U_FLAP[2], U_AIL[0]), (U_AIL[1], w.u1)]
    for u0, u1 in plain:
        s = span(u0, u1)
        q, _ = w.patch(a, s, w.xi_te(s, lay.upper(s)), 1, 16, WHITE)
        if u0 < P.MG_Y < u1:  # open slot of the main gear leg, lined by gear.py
            w.patch_cut(a, s, lambda u: w.xi_te(u, lay.lower(u), -1), lambda u: -np.ones_like(u), 16,
                        P.main_bay_outline(1), WHITE)
        else:
            w.patch(a, s, w.xi_te(s, lay.lower(s), -1), -1, 16, WHITE)
        a.wall(q[:, -1], w.pt(s, -1), (1, 0, 0), WHITE)

    # ribs that close the ends of the cut-outs
    for u, d, sgn in ((U_FLAP[0], lay.lower, 1), (U_FLAP[2], lay.lower, -1), (U_AIL[0], lay.lower, 1),
                      (U_AIL[1], lay.lower, -1)):
        dd = np.linspace(0, float(d(u)), 16)
        uu = np.full(16, u)
        a.wall(w.pt(uu, w.xi_te(uu, dd)), w.pt(uu, w.xi_te(uu, dd, -1)), (0, sgn, 0))

    # aileron hinge wall
    s = span(*U_AIL)
    a.wall(w.pt(s, w.xi_te(s, lay.upper(s))), w.pt(s, w.xi_te(s, lay.lower(s), -1)), (1, 0, 0))

    gap_seal(a, w, np.stack([s, s]), lay.lower(s) + np.array([[0.002], [-GAP - 0.012]]))
    k = np.linspace(0.02, 1, 12)
    for u, e in ((U_AIL[0], 1), (U_AIL[1], -1)):
        uu = np.stack([np.full(12, u - 0.002 * e), np.full(12, u + (GAP + 0.012) * e)])
        gap_seal(a, w, uu, lay.lower(uu) * k)

    # flap bay: spoiler wells, fixed shroud between the spoilers and the cove around the flap nose
    s = span(U_FLAP[0], U_FLAP[2])
    ds0, ds1, df = lay.upper(s), lay.shroud(s), lay.lower(s)
    t = np.linspace(0, 1, 9)

    def depth(st, d, off):
        x = w.xi_te(st, d)
        return w.pt(st, x) - w.nrm(st, x) * off

    ceil = np.stack([depth(s, ds0 + (ds1 + 0.10 - ds0) * k, 0.022 - 0.006 * k) for k in t], 1)
    a.grid(ceil, w.nrm(s, w.xi_te(s, ds0))[:, None], DARK)
    a.wall(depth(s, ds0, 0), ceil[:, 0], (1, 0, 0))
    top, low = depth(s, df + 0.03, 0.021), w.pt(s, w.xi_te(s, df, -1))
    a.wall(top, low, (1, 0, 0))
    edges = [U_FLAP[0]] + [e for sp in U_SPOILERS for e in sp] + [U_FLAP[2]]
    for u0, u1 in zip(edges[::2], edges[1::2]):
        s = span(u0, u1)
        d0, d1 = lay.upper(s), lay.shroud(s)
        q, n = w.patch(a, s, w.xi_te(s, d0), w.xi_te(s, d1), 9, WHITE)
        under = q - n * np.linspace(0.02, 0.003, 9)[None, :, None]
        a.grid(under, -n, DARK)
        a.wall(q[:, -1], under[:, -1], (1, 0, 0), WHITE)
        for k, sgn in ((0, -1), (-1, 1)):
            a.wall(q[k], under[k], (0, sgn, 0), DARK)
    return a


def build_leading_edge(w, lay, us):
    a = Acc()
    for u0, u1 in ((U_ROOT, U_LAMP[0]), (U_LAMP[1], U_NAV[0]), (U_NAV[1], w.u1)):
        s = us[(us > u0 - 1e-6) & (us < u1 + 1e-6)]
        x = np.sqrt(lay.lead(s))
        w.patch(a, s, -x, x, 33, BARE)
    return a


def build_spoiler(w, lay, us, u0, u1):
    a = Acc()
    s = np.concatenate([[u0 + 0.005], us[(us > u0 + 0.03) & (us < u1 - 0.03)], [u1 - 0.005]])
    d0, d1 = lay.upper(s) - 0.006, lay.shroud(s) + 0.0005
    t = np.linspace(0, 1, 12)
    X = np.stack([w.xi_te(s, d0 + (d1 - d0) * k) for k in t], 1)
    U = np.broadcast_to(s[:, None], X.shape)
    q, n = w.pt(U, X), w.nrm(U, X)
    low = q - n * (0.017 - 0.014 * t)[None, :, None]
    body(a, ring_from(q, low, n, -n, 0.002), WHITE, 0.002)
    return a


def gap_seal(acc, w, u, d):
    """Dark web at mid thickness that stops light passing straight through a hinge gap. u, d: (2, n) arrays."""
    mid = (w.pt(u, w.xi_te(u, d)) + w.pt(u, w.xi_te(u, d, -1))) / 2
    acc.grid(mid, np.array([0.0, 0.0, 1.0]), DARK)


def build_aileron(w, lay, us):
    a = Acc()
    s = np.concatenate([[U_AIL[0] + GAP], us[(us > U_AIL[0] + 0.03) & (us < U_AIL[1] - 0.03)], [U_AIL[1] - GAP]])
    d = lay.lower(s) - GAP
    t = np.linspace(0, 1, 16)
    q = []
    for side in (1, -1):
        X = np.stack([w.xi_te(s, d * (1 - k), side) for k in t], 1)
        U = np.broadcast_to(s[:, None], X.shape)
        q += [w.pt(U, X), w.nrm(U, X)]
    body(a, ring_from(q[0], q[2], q[1], q[3]), WHITE)
    return a


def deflect(w, lay, R, u0, u1, k=1.0):
    """Fowler motion of the flap between u0 and u1. k: share of the full motion, a number or one per row."""
    s = np.array([u0, u1])
    d = 0.75 * lay.lower(s)
    lo = w.place(s, w.chord(s) - d, w.section(s, w.xi_te(s, d, -1)) - 0.28)
    ax, v = unit(lo[1] - lo[0]), R - lo[0]
    k = np.broadcast_to(np.asarray(k, float), len(R))[:, None, None]
    an = math.radians(FLAP_DEG) * k
    turned = v * np.cos(an) + np.cross(ax, v) * np.sin(an) + ax * (v @ ax)[..., None] * (1 - np.cos(an))
    return lo[0] + turned + k * np.array([min(1, FLAP_DEG / 20) * 0.35 * float(lay.lower(s).mean()), 0, 0])


def build_flap(w, lay, us, u0, u1):
    """Fowler flap: visible part on the wing contour, the nose tucked under the spoilers."""
    s = np.concatenate([[u0], us[(us > u0 + 0.03) & (us < u1 - 0.03)], [u1]])
    ch, d1, dn = w.chord(s), lay.shroud(s), lay.lower(s) - GAP
    f0 = d1 + 0.6 * (dn - d1)

    def top(d):
        drop = 0.007 * sstep(0, 1, d / d1) + 1.6 * np.maximum(d - d1, 0) ** 2
        return w.section(s, w.xi_te(s, d)) - drop

    def low(d):
        return w.section(s, w.xi_te(s, d, -1))

    pts = [(k * f0, top(k * f0)) for k in np.linspace(0, 1, 18)]
    slope = 3.2 * (f0 - d1)
    dl = dn - 0.035
    p = [(f0, top(f0)), (dn - 0.004, top(f0) - slope * (dn - f0)), (dn + 0.006, low(dn) + 0.004), (dl, low(dl))]
    for t in np.linspace(0, 1, 14)[1:-1]:
        c = ((1 - t) ** 3, 3 * t * (1 - t) ** 2, 3 * t * t * (1 - t), t ** 3)
        pts.append(tuple(sum(k * q[i] for k, q in zip(c, p)) for i in (0, 1)))
    pts += [(k * dl, low(k * dl)) for k in np.linspace(1, 0, 14)]
    R = np.stack([w.place(s, ch - d, b) for d, b in pts], 1)
    if FLAP_DEG:
        R = deflect(w, lay, R, u0, u1)
    a = Acc()
    body(a, R, WHITE, hinged=False)
    return a


def build_track_fairing(w, lay, u, length, depth):
    """Slim canoe under the wing that ends just behind the trailing edge."""
    te = float(w.te(u))
    x0, x1 = te - length, te + 0.17
    c = w(u)
    rows = []
    for t in 0.5 * (1 - np.cos(np.linspace(0, math.pi, 34))):
        x = x0 + (x1 - x0) * t
        body_x = min(x, te - 0.02)
        low = w.chart((u, body_x), -1)[0]
        full = (min(1, t / 0.42) * (2 - min(1, t / 0.42))) ** 0.62 * (1 - 0.94 * max(0, (t - 0.42) / 0.58) ** 2.4)
        k = 1 - min(1, max(0, (t - 0.78) / 0.22))
        bottom = low[2] - depth * full - 0.012 * (1 - k)
        roof = low[2] + 0.035 * min(1, t / 0.06) * k - 0.02 * (1 - k)
        hw = 0.074 * full + 0.004
        zc, h = (roof + bottom) / 2, max((roof - bottom) / 2, 0.002)
        ring = []
        for q in np.linspace(0, 2 * math.pi, 33)[:-1]:
            cs, sn = math.cos(q), math.sin(q)
            r = (abs(cs) ** 2.3 + abs(sn) ** 2.3) ** (-1 / 2.3)
            ring.append((x, float(c[2]) + hw * r * cs, zc + h * r * sn))
        rows.append(ring)
    R = np.array(rows)
    if FLAP_DEG:  # the rear of the canoe droops with its flap
        bay = U_FLAP[:2] if u < U_FLAP[1] else U_FLAP[1:]
        nose = te - float(lay.lower(u))
        R = deflect(w, lay, R, *bay, sstep(nose - 0.45, nose + 0.05, R[:, 0, 0]))
    R = np.concatenate([R, R[:, :1]], 1)
    a = Acc()
    N = ring_normals(R)
    N[:, 0] = N[:, -1] = unit(N[:, 0] + N[:, -1])
    a.grid(R, N, WHITE)
    for k, sgn in ((0, -1), (-1, 1)):
        a.wall(R[k, :17], R[k, ::-1][:17], (sgn, 0, 0), WHITE)
    return a


def ellipse(u, x, w, h, n=36):
    return g.superellipse(u, x, w, h, 2.0, n)


def build_lines(w, lay):
    """Panel lines, access panels and walkway outline. The main gear slot in the root is drawn by gear.py."""
    a = Acc()
    up = lambda p, off=0.0: w.chart(p, 1, off)  # noqa: E731
    dn = lambda p, off=0.0: w.chart(p, -1, off)  # noqa: E731

    def at(u, frac):
        c = w(u)
        return float(c[0] + frac * c[1])

    def spanwise(chart, u0, u1, fx, width, step=0.12):
        us = np.linspace(u0, u1, max(2, int((u1 - u0) / step)))
        line(a, chart, [(u, fx(u)) for u in us], width)

    for chart in (up, dn):
        for u0, u1 in ((U_ROOT, U_NAV[0]), (U_NAV[1], w.u1 - 0.03)):
            spanwise(chart, u0, u1, lambda u: at(u, float(lay.lead(u))), 0.0045, 0.05)
        spanwise(chart, U_NAV[0] - 0.004, U_NAV[1] + 0.004, lambda u: at(u, float(lay.lead(u))), 0.009, 0.03)
        for u in (3.35, 5.0, 6.55, 8.2, 9.9, 11.3):
            line(a, chart, [(u, at(u, float(lay.lead(u)))), (u, at(u, 0.17))], 0.0032)
    spanwise(up, 1.4, U_BEND, lambda u: at(u, 0.17), 0.0035)
    spanwise(dn, 1.4, U_BEND, lambda u: at(u, 0.17), 0.0035)
    rear = [2.5, 4.9, 8.75, 12.0]
    for chart, d in ((up, [1.25, 1.18, 0.86, 0.52]), (dn, [1.08, 1.02, 0.73, 0.50])):
        start = 1.4 if chart is up else U_FLAP[0]  # the gear slot lies further inboard
        spanwise(chart, start, U_BEND, lambda u: float(w.te(u)) - np.interp(u, rear, d), 0.0035)
    # joints around the nose: a hairline at the landing light, a frame at the navigation light
    for u, hw in [(u, 0.0011) for u in U_LAMP] + [(u, 0.004) for u in U_NAV]:
        k = np.sqrt(lay.lead(u)) * np.linspace(-1, 1, 41)
        n = w.nrm(u, k)
        edge = [w.pt(u + e, k) + n * 0.0008 for e in (-hw, hw)]
        a.grid(np.stack(edge), np.stack([n, n]), DARK)
    u = U_FLAP[0]
    line(a, dn, [(u, float(w.te(u)) - 1.08), (u, float(w.te(u) - lay.lower(u)))], 0.0035)
    for u in (5.0, 8.9, U_BEND):
        line(a, up, [(u, at(u, float(lay.lead(u)))), (u, float(w.te(u) - lay.upper(u)))], 0.0035)
        line(a, dn, [(u, at(u, float(lay.lead(u)))), (u, float(w.te(u) - lay.lower(u)))], 0.0035)
    line(a, up, [(U_BEND, float(w.te(U_BEND) - lay.upper(U_BEND))), (U_BEND, float(w.te(U_BEND)) - 0.004)], 0.0035)
    line(a, dn, [(U_BEND, float(w.te(U_BEND) - lay.lower(U_BEND))), (U_BEND, float(w.te(U_BEND)) - 0.004)], 0.0035)

    # fuel tank access panels with a fastener ring, underside
    u = 2.72
    while u < 11.2:
        k = np.interp(u, [2.9, 11.2], [1.0, 0.62])
        for frac in ((0.32, 0.52) if u < 5.6 else (0.40,)):
            x = at(u, frac)
            line(a, dn, ellipse(u, x, 0.27 * k, 0.45 * k), 0.0045, True)
            for q in g.superellipse(u, x, 0.215 * k, 0.395 * k, 2.0, 16):
                line(a, dn, ellipse(*q, 0.004, 0.004, 8), 0.004, True, step=0.01)
        u += 0.66
    # gravity fuel filler, upper side
    for r, wd in ((0.13, 0.004), (0.085, 0.003)):
        line(a, up, ellipse(9.75, at(9.75, 0.36), r, r, 28), wd, True)
    # over-wing walkway next to the hatches, one corner cut
    walk = [(1.68, 9.0), (2.12, 9.0), (2.44, 9.42), (2.44, 11.95), (1.68, 11.95)]
    line(a, up, walk, 0.028, True, 0.0009, BLACK)
    return a


def tinted_lens():
    """Half-mirrored cover that continues the polished leading edge over the landing lights."""
    m = M.custom("wing_lens_tinted", (0.30, 0.33, 0.37), 0.08, 1.0, alpha_glass=0.92)
    m.node_tree.nodes["Principled BSDF"].inputs["Base Color"].default_value = (0.84, 0.85, 0.87, 1)
    return m


def build_lamps(w, lay, coll):
    """Landing light bay in the root and the navigation light bay at the winglet base."""
    for (u0, u1), name in ((U_LAMP, "landing_light"), (U_NAV, "nav_light")):
        s = np.linspace(u0, u1, 9)
        x = np.sqrt(lay.lead(s))
        lens, bay = Acc(), Acc()
        w.patch(lens, s, -x, x, 25)
        lens.both(f"wings_{name}_lens", coll, [tinted_lens() if name == "landing_light" else M.mat("light_lens")])
        back_u, back_l = w.pt(s, x), w.pt(s, -x)
        bay.wall(back_u, back_l, (-1, 0, 0), 0)
        for u, sgn in ((u0, 1), (u1, -1)):
            k = np.linspace(0, float(np.sqrt(lay.lead(u))), 14)
            uu = np.full(14, u)
            bay.wall(w.pt(uu, k), w.pt(uu, -k), (0, sgn, 0), 0)
        bay.both(f"wings_{name}_bay", coll, [M.mat("aluminium" if name == "landing_light" else "plastic_black")])

    # three sealed-beam lamps looking forward
    uc = np.linspace(U_LAMP[0] + 0.085, U_LAMP[1] - 0.085, 3)
    prof = [(0.062, 0.0), (0.060, 0.016), (0.045, 0.036), (0.020, 0.054), (0.0, 0.0625), (-0.004, 0.0665), (0.0, 0.070),
            (0.030, 0.070), (0.070, 0.030), (0.075, 0.0)]
    first = None
    for i, u in enumerate(uc):
        c = w(u)
        f = float(lay.lead(u))
        mid = w.pt(np.array([u, u]), np.array([1.0, -1.0]) * math.sqrt(f)).mean(axis=0)
        x = mid[0] - 0.085
        for side, tag in ((1, "R"), (-1, "L")):
            loc = (x, side * float(c[2]), mid[2])
            nm = f"wings_landing_lamp{i + 1}_{tag}"
            if first is None:
                first = (g.revolve(nm, prof, coll, M.mat("chrome"), seg=32),
                         g.revolve(nm + "_led", [(0.034, 0.0), (0.037, 0.010), (0.044, 0.020), (0.056, 0.022)], coll,
                                   M.mat("light_white"), seg=24))
                for ob in first:
                    ob.location = loc
            else:
                g.instance(first[0], nm, coll, loc)
                g.instance(first[1], nm + "_led", coll, loc)

    # coloured light and strobe behind the clear tip lens; dimmer than the shared lights so that the hue survives
    green = M.custom("nav_green", (0.0, 0.36, 0.07), 0.2, emit=1.1)
    red = M.custom("nav_red", (0.55, 0.003, 0.003), 0.2, emit=1.3)
    for (u0, u1), cols, item in (((U_NAV[0] + 0.012, U_NAV[0] + 0.205), (green, red), "nav_lamp"),
                                 ((U_NAV[0] + 0.222, U_NAV[1] - 0.012), [M.mat("light_white")] * 2, "strobe")):
        a = Acc()
        s = np.linspace(u0, u1, 7)
        x = np.sqrt(lay.lead(s)) * 0.86
        q, n = w.patch(a, s, -x, x, 21, 0, -0.007)
        a.wall(q[:, 0], q[:, -1], (1, 0, 0), 0)
        for k, sgn in ((0, -1), (-1, 1)):
            a.wall(q[k, :11], q[k, ::-1][:11], (0, sgn, 0), 0)
        a.emit(f"wings_{item}_R", coll, [cols[0]], 1)
        a.emit(f"wings_{item}_L", coll, [cols[1]], -1)

    # rear strobe on the trailing edge of the tip
    p = w.pt(np.array([U_NAV[0] + 0.1]), np.array([1.0]))[0]
    a = [(-0.03, 0.007), (0.0, 0.0085), (0.012, 0.0075), (0.02, 0.0045), (0.023, 0.0)]
    ob = g.revolve("wings_strobe_aft_R", a, coll, M.mat("light_white"), seg=20)
    ob.location = p
    g.instance(ob, "wings_strobe_aft_L", coll, (p[0], -p[1], p[2]))


def wick_mesh(name, coll, loc):
    """Static discharge wick pointing aft, with a small metal base."""
    rod = g.tube(name, [(0, 0, 0), (0.03, 0, 0), (0.034, 0, 0), (0.125, 0, -0.004)], [0.0042, 0.0042, 0.0022, 0.0014],
                 coll, M.mat("composite_black"), seg=8)
    rod.data.materials.append(M.mat("aluminium"))
    for p in rod.data.polygons:
        if p.center.x < 0.033:
            p.material_index = 1
    rod.location = loc
    return rod


def build_small(w, lay, coll):
    base = None
    spots = [("aileron", u) for u in (9.6, 10.25, 10.85, 11.4)] + [("tip", U_BEND + 0.06)]
    spots += [("winglet", w.u1 - d) for d in (0.62, 0.38, 0.17)]
    for i, (kind, u) in enumerate(spots):
        p = (w.pt(np.array([u]), np.array([1.0]))[0] + w.pt(np.array([u]), np.array([-1.0]))[0]) / 2
        p[0] -= 0.012
        for side, tag in ((1, "R"), (-1, "L")):
            loc = (p[0], side * p[1], p[2])
            nm = f"wings_wick_{kind}{i + 1}_{tag}"
            if base is None:
                base = wick_mesh(nm, coll, loc)
            else:
                g.instance(base, nm, coll, loc)

    # stall strip: a small wedge on the inboard leading edge
    a = Acc()
    s = np.linspace(3.62, 3.94, 9)
    lo, hi, tip = w.pt(s, -0.052), w.pt(s, 0.004), w.pt(s, -0.024) + w.nrm(s, -0.024) * 0.011
    for A, B in ((lo, tip), (tip, hi)):
        n = unit(np.cross(np.gradient(A, axis=0), B - A))
        n = n * np.sign(np.einsum("ij,ij->i", n, w.nrm(s, -0.024)))[:, None]
        a.grid(np.stack([A, B]), np.stack([n, n]), 0)
    for k, sgn in ((0, -1), (-1, 1)):
        a.wall(np.stack([lo[k], hi[k]]), np.stack([tip[k], tip[k]]), (0, sgn, 0), 0)
    a.both("wings_stall_strip", coll, [M.mat("aluminium")])

    # vortex generators ahead of the aileron
    a = Acc()
    for i, u in enumerate(np.linspace(9.2, 11.45, 13)):
        c = w(u)
        ang = math.radians(16)
        x = float(c[0] + 0.42 * c[1])
        L, h, t = 0.045, 0.014, 0.0009
        d = np.array([math.sin(ang), math.cos(ang)]) * L
        q = np.array([math.cos(ang), -math.sin(ang)]) * t
        o = np.array([u, x])
        foot = np.array([o + q, o + d + q, o + d - q, o - q])
        b, n = w.chart(foot, 1, -0.002)
        crest = b + n * (h + 0.002)
        crest[[0, 3]] = b[[0, 3]] * 0.45 + b[[1, 2]] * 0.55 + n[[0, 3]] * (h + 0.002)
        cen = b.mean(axis=0)
        for j in range(4):
            k = (j + 1) % 4
            a.wall(b[[j, k]], crest[[j, k]], (b[j] + b[k]) / 2 - cen, 0)
        a.wall(crest[[0, 1]], crest[[3, 2]], n[0], 0)
    a.both("wings_vortex_generators", coll, [M.mat("aluminium")])

    # fuel vent: flush NACA scoop on the underside
    u, x = 11.05, float(w(11.05)[0] + 0.40 * w(11.05)[1])
    half = [(0.0, 0.004), (0.05, 0.008), (0.10, 0.017), (0.15, 0.028), (0.19, 0.034), (0.205, 0.035)]
    loop = [(u + b, x + a) for a, b in half] + [(u - b, x + a) for a, b in half[::-1]]
    chart = lambda p, off=0.0: w.chart(p, -1, off)  # noqa: E731
    a = Acc()
    L = np.array([(u + b, x + q) for q, b in half])
    R = np.array([(u - b, x + q) for q, b in half])
    A, na = chart(L, off=0.0012)
    B, _ = chart(R, off=0.0012)
    a.grid(np.stack([A, B]), np.stack([na, na]), DARK)
    line(a, chart, loop, 0.006, True, 0.002, WHITE, 0.02)
    a.wall(chart(L[-2:], off=0.0)[0], chart(L[-2:], off=0.007)[0], (0, 1, 0), WHITE)
    a.both("wings_fuel_vent", coll, materials())


def build(coll):
    w = wing_blade()
    lay = Layout(w)
    mats = materials()
    brk = [0.6, U_ROOT, 1.25, *U_LAMP, *U_FLAP, *U_AIL, *[e for s in U_SPOILERS for e in s], U_BEND, *U_NAV,
           U_BEND + w.bend_len, w.u1 - 0.13]
    us = stations(w.u1, brk, lambda u: 0.035 if u >= U_AIL[1] else 0.11, 0.024)
    build_skin(w, lay, us).both("wings_skin", coll, mats)
    build_leading_edge(w, lay, us).both("wings_leading_edge", coll, mats)
    for i, (u0, u1) in enumerate(U_SPOILERS):
        build_spoiler(w, lay, us, u0, u1).both(f"wings_spoiler{i + 1}", coll, mats)
    build_flap(w, lay, us, U_FLAP[0] + GAP, U_FLAP[1] - GAP / 2).both("wings_flap_inboard", coll, mats)
    build_flap(w, lay, us, U_FLAP[1] + GAP / 2, U_FLAP[2] - GAP).both("wings_flap_outboard", coll, mats)
    build_aileron(w, lay, us).both("wings_aileron", coll, mats)
    for i, (u, ln, dp) in enumerate(((3.62, 1.75, 0.135), (6.0, 1.55, 0.125), (8.0, 1.35, 0.110))):
        build_track_fairing(w, lay, u, ln, dp).both(f"wings_track_fairing{i + 1}", coll, mats)
    build_lines(w, lay).both("wings_lines", coll, mats)
    build_lamps(w, lay, coll)
    build_small(w, lay, coll)
