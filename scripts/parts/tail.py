"""Tail: fin with rudder and base fillet, bullet fairing, all-moving tailplane with elevators, livery and lights.

Fin points are addressed by (xi, z) with xi = +-sqrt(chord fraction), positive to starboard; decals on the fin and
bullet use the side view (x, z).
"""
import math

import numpy as np
from mathutils import Vector

import g4lib as g
import materials as M
import params as P
from parts.wings import (Acc, Blade, Table, body, half_thickness, line, quintic, ring_from, ring_normals, round_tip, sstep, stations,
                         unit, wick_mesh)

WHITE, DARK, BARE, NAVY, GREY, RUBBER = range(6)
GAP = 0.008
LEAD = 0.055                     # chord fraction of the polished strip
RUDDER_TOP = 3.765
STUB = 0.10                      # height of the fixed root strip under the rudder
BARE_Z = 1.88                    # the polished strip starts above the dorsal ramp
RAMP_X, RAMP_TOP = 16.0, 0.72    # front end of the ramp on the crown, height of its upper end above the crown
PILL_X, PILL_L = 17.3, 0.30
BARE_TOP = 3.90
ELEV_OUT = 4.60
NOSE_X, FIN_AFT = P.FIN_LE[6][0], P.FIN_TE[-1][0]  # front and rear of the fin where it meets the bullet
LOWER_AFT = (FIN_AFT + 0.73, 3.90)  # end of the fixed fairing under the bullet
TOP_ROWS = 20                    # mesh rows in each half of the blend between fin and bullet
CLEARANCE = 0.011                # gap between that fairing and the moving bullet
TEXT = "G400"
TEXT_C, TEXT_Z, TEXT_H, TEXT_W, TEXT_GAP, STROKE = 0.64, 2.0, 0.55, 0.475, 0.095, 0.046  # TEXT_C: chord fraction


def materials():
    return [M.mat("paint_white"), M.mat("gap"), M.mat("polished"), M.mat("paint_navy"), M.mat("paint_grey"),
            M.mat("rubber")]


def along(k):
    """Station on the bullet: 0..1 runs from the fin nose to the fin trailing edge, 1..2 on to the aft point."""
    return np.interp(k, [0, 1, 2], [NOSE_X, FIN_AFT, P.BULLET_AFT[0]])


def x_on(outline, z):
    return float(np.interp(z, [p[1] for p in outline], [p[0] for p in outline]))


def livery_z(x):
    """Lower edge of the navy fin top: z 3.0 at the leading edge, 3.3 at the trailing edge."""
    a, b = x_on(P.FIN_LE, 3.0), x_on(P.FIN_TE, 3.3)
    return 3.0 + (np.asarray(x) - a) * 0.3 / (b - a)


def smooth(y, sigma):
    """Gaussian smoothing of evenly spaced samples that keeps both end values."""
    n = 4 * sigma
    k = np.exp(-0.5 * (np.arange(-n, n + 1) / sigma) ** 2)
    pad = np.concatenate([2 * y[0] - y[n:0:-1], y, 2 * y[-1] - y[-2:-n - 2:-1]])
    return np.convolve(pad, k / k.sum(), "valid")


def front_contour():
    """Side view (x, z) of the fin leading edge and the bullet top as one smooth curve.

    The swept part is a cubic fit, the roll-over follows P.FIN_LE; the joints are rounded over the arc length.
    """
    low = [p for p in P.FIN_LE if p[1] < 4.0]
    fit = np.polyfit([p[1] for p in low], [p[0] for p in low], 3)
    zs = np.linspace(0.2, 3.80, 60)
    pts = [(float(np.polyval(fit, z)), float(z)) for z in zs] + [p for p in P.FIN_LE if p[1] > 3.9]
    pts += [(along(k), z) for k, z in ((0.648, 4.955), (0.914, 4.885), (1.429, 4.765), (1.825, 4.672))]
    pts.append((P.BULLET_AFT[0] - 0.014, P.BULLET_AFT[1] + 0.016))
    q = np.array(pts, float)
    d = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(q, axis=0), axis=1))])
    e = np.arange(0, d[-1], 0.004)
    x, z = (smooth(np.array([f(v) for v in e]), 24) for f in (g.Pchip(d, q[:, 0]), g.Pchip(d, q[:, 1])))
    z += (P.FIN_TOP_Z - z.max()) * sstep(4.3, 4.8, z)
    return x, z


# ---------------------------------------------------------------- bullet fairing
class Pod:
    """Closed streamlined body on the centreline, from X0 to X1, with superelliptic cross-sections.

    width(x): half width; top, low: functions of x or lists of (x, z).
    """
    N = 2.15

    def __init__(self, x0, x1, width, top, low, sigma):
        self.X0, self.X1 = x0, x1
        t = np.linspace(0, math.sqrt(x1 - x0), 1200)
        cols = [width(x0 + t * t)]
        for k in (top, low):
            if callable(k):
                cols.append(k(x0 + t * t))
                continue
            f = g.Pchip([math.sqrt(p[0] - x0) for p in k], [p[1] for p in k])
            cols.append(smooth(np.array([f(q) for q in t]), sigma))
        self.t1 = t[-1]
        self.tab = Table(t, np.array(cols).T)

    def dims(self, x):
        """Half width, half height and centre height at x."""
        c = self.tab(np.sqrt(np.clip(np.asarray(x, float) - self.X0, 0, None)))
        return np.maximum(c[..., 0], 1e-5), np.maximum((c[..., 1] - c[..., 2]) / 2, 1e-5), (c[..., 1] + c[..., 2]) / 2

    def pt(self, t, th):
        w, h, zm = self.dims(self.X0 + t * t)
        s, c = np.sin(th), np.cos(th)
        r = (np.abs(s) ** self.N + np.abs(c) ** self.N) ** (-1 / self.N)
        return np.stack([self.X0 + t * t, w * r * s, zm + h * r * c], -1)

    def nrm(self, t, th, e=2e-3):
        t = np.maximum(t, 0.012)
        n = np.cross(self.pt(t, th + e) - self.pt(t, th - e), self.pt(np.minimum(t + e, self.t1), th) - self.pt(t - e, th))
        n = unit(n)
        w, h, zm = self.dims(self.X0 + t * t)
        out = self.pt(t, th)
        out = out - np.stack([out[..., 0], out[..., 1] * 0, zm + 0 * out[..., 1]], -1)
        return n * np.where(np.einsum("...i,...i->...", n, out) < 0, -1, 1)[..., None]

    def dist(self, x, y, z):
        """Approximate signed distance to the fairing, measured in the cross-section."""
        w, h, zm = self.dims(x)
        a, b, n = np.abs(y) / w, np.abs(z - zm) / h, self.N
        r = np.maximum((a ** n + b ** n) ** (1 / n), 1e-6)
        grad = r ** (1 - n) * np.hypot(a ** (n - 1) / w, b ** (n - 1) / h)
        d = (r - 1) / np.maximum(grad, 1e-6)
        ahead = np.sqrt((self.X0 - x) ** 2 + y * y + (z - zm) ** 2)
        return np.where(x > self.X0 + 1e-3, np.where(x < self.X1, d, 1.0), ahead)

    def half(self, x, z):
        """Half width at a side-view position (0 outside the outline)."""
        w, h, zm = self.dims(x)
        q = np.clip(1 - (np.abs(z - zm) / h) ** self.N, 0, 1) ** (1 / self.N) * w
        return np.where((x > self.X0) & (x < self.X1), q, 0)


class Bullet(Pod):
    """Upper fairing, moves with the tailplane. Its nose lies inside the fin, on the common front contour."""
    NOSE_Z = 3.60

    def __init__(self):
        cx, cz = self.contour = front_contour()
        up = cz.argmax()
        x0, x1, ze = float(np.interp(self.NOSE_Z, cz[:up], cx[:up])), P.BULLET_AFT[0] - 0.014, P.BULLET_AFT[1]
        low = [(x0, self.NOSE_Z)] + [(along(k), z) for k, z in (
            (0.030, 3.78), (0.116, 3.832), (0.282, 3.835), (0.615, 3.832), (0.847, 3.85), (1.0, 3.905), (1.27, 3.99),
            (1.548, 4.135), (1.786, 4.315), (1.921, 4.465))] + [(x1, ze - 0.016)]

        def top(x):  # a little below the polished strip, flush with the contour above it
            z = np.interp(x, cx, cz)
            return np.maximum(z - 0.007 * (1 - sstep(BARE_TOP, BARE_TOP + 0.08, z)), self.NOSE_Z)

        def width(x):
            aft = np.clip((x - along(0.545)) / (x1 - along(0.545)), 0, 1)
            return 0.21 * (1 - np.exp(-((x - x0) / 0.5) ** 2)) * (1 - 0.933 * aft ** 2.2)

        super().__init__(x0, x1, width, top, low, 40)


class LowerFairing(Pod):
    """Fixed cone behind the rudder top; its upper side is hollowed out to clear the moving bullet."""

    def __init__(self, bullet):
        (xe, ze), x0 = LOWER_AFT, FIN_AFT - 1.26
        top, low = ([(x0, za)] + [(FIN_AFT + d, z) for d, z in rest] + [(xe, ze + e)] for za, rest, e in (
            (3.92, ((-0.66, 4.0), (0.04, 4.05), (0.30, 4.035), (0.51, 3.985)), 0.008),
            (3.86, ((-0.66, 3.82), (-0.06, 3.80), (0.30, 3.808), (0.51, 3.838)), -0.008)))

        def width(x):
            q = np.clip((x - x0) / (xe - x0), 0, 1)
            return 0.135 * np.sqrt(1 - (1 - np.minimum(q / 0.55, 1)) ** 2) * (1 - 0.95 * np.clip((q - 0.5) / 0.5, 0, 1) ** 1.9)

        super().__init__(x0, xe, width, top, low, 30)
        self.bullet = bullet

    def pt(self, t, th):
        p = super().pt(t, th)
        lo, hi = np.full(p.shape[:-1], 3.5), np.full(p.shape[:-1], 4.35)
        for _ in range(30):  # underside of the bullet, lowered by the clearance
            z = (lo + hi) / 2
            out = self.bullet.dist(p[..., 0], p[..., 1], z) > CLEARANCE
            lo, hi = np.where(out, z, lo), np.where(out, hi, z)
        p[..., 2] = np.minimum(p[..., 2], lo)
        return p


# ---------------------------------------------------------------- fin
class Fin:
    def __init__(self, bullet, lower):
        self.b, self.low = bullet, lower
        cx, cz = bullet.contour
        zs = np.linspace(0.3, 4.5, 700)  # just inside the bullet where the two share the contour
        self._le = Table(zs, (np.interp(zs, cz[:cz.argmax()], cx[:cz.argmax()]) + 0.002 * sstep(3.95, 4.05, zs))[:, None])
        self._te = np.polyfit([p[1] for p in P.FIN_TE], [p[0] for p in P.FIN_TE], 2)
        (xa, za), (xb, zb) = P.RUDDER_HINGE
        self._h = (xa, za, (xb - xa) / (zb - za))
        xs = np.linspace(P.FUS.x0, P.FUS.x1, 1500)[600:]
        self._sk = Table(xs, np.array([P.FUS.section(x) for x in xs]))
        x = np.linspace(FIN_AFT - 0.66, FIN_AFT + 0.24, 60)
        lo, hi = lower.dims(x)[2], bullet.dims(x)[2]
        for _ in range(40):
            z = (lo + hi) / 2
            out = bullet.half(x, z) < lower.half(x, z)
            lo, hi = np.where(out, z, lo), np.where(out, hi, z)
        x = np.concatenate([np.linspace(P.FIN_LE[0][0], FIN_AFT - 0.76, 60), x])
        self._crease = Table(x, np.concatenate([np.full(60, lo[0]), smooth(lo, 5)])[:, None])

    def le(self, z):
        return self._le(np.asarray(z, float))[..., 0]

    def te(self, z):
        return np.polyval(self._te, z)

    def hinge(self, z):
        return self._h[0] + (z - self._h[1]) * self._h[2]

    def skin(self, x, y=0.0):
        """Height of the fuselage crown."""
        c = self._sk(np.asarray(x, float))
        w, zt, zm, n = c[..., 0], c[..., 1], c[..., 3], c[..., 4]
        return zm + (zt - zm) * np.clip(1 - (np.abs(y) / w) ** n, 0, 1) ** (1 / n)

    def xi_at(self, x, z):
        le = self.le(z)
        return np.sqrt(np.clip((x - le) / (self.te(z) - le), 0, 1))

    def foil(self, r, z):
        tc = np.interp(z, [0.8, 2.5], [0.102, 0.110]) * (1 - 0.35 * sstep(3.98, 4.12, z))  # sinks into the bullet
        return (self.te(z) - self.le(z)) * half_thickness(r, tc)

    def fused(self, x, r, z):
        """Half thickness including the concave blend into the bullet."""
        f = self.foil(r, z)
        if np.max(z) < 3.5:
            return f
        w, h, zm = self.b.dims(x)
        _, h2, z2 = self.low.dims(x)
        up = z - np.minimum(zm - h, np.where(x > self.low.X0, z2 - h2, 9.0))
        near = z > 3.5
        k = np.maximum((0.15 - 0.09 * sstep(FIN_AFT - 1.06, FIN_AFT - 0.26, x)) * (1 - sstep(0.03, 0.24, up)) * sstep(0.0, 0.34, r), 1e-4)
        lo, hi = np.zeros_like(f), np.full_like(f, 0.45)
        for _ in range(34):
            y = (lo + hi) / 2
            a, b = y - f, np.minimum(self.b.dist(x, y, z), Pod.dist(self.low, x, y, z))
            q = np.maximum(k - np.abs(a - b), 0) / k
            inside = np.minimum(a, b) - q * q * k / 4 < 0
            lo, hi = np.where(inside, y, lo), np.where(inside, hi, y)
        y = (lo + hi) / 2
        return np.where(near, y - np.minimum(0.002 * sstep(0.10, 0.2, up), 0.4 * y), f)

    def crease(self, x):
        """Height at which the lower fairing (or the fin ahead of it) meets the underside of the bullet."""
        return self._crease(np.asarray(x, float))[..., 0]

    def pt(self, xi, z):
        xi, z = np.broadcast_arrays(np.asarray(xi, float), np.asarray(z, float))
        le = self.le(z)
        x = le + xi * xi * (self.te(z) - le)
        return np.stack([x, np.sign(xi) * self.fused(x, np.abs(xi), z), z], -1)

    def nrm(self, xi, z, e=1.5e-3):
        xi, z = np.broadcast_arrays(np.asarray(xi, float), np.asarray(z, float))
        dx = self.pt(np.minimum(xi + e, 1), z) - self.pt(np.maximum(xi - e, -1), z)
        dz = self.pt(xi, z + e) - self.pt(xi, z - e)
        n = unit(np.cross(dz, dx))
        if np.max(z) < BARE_TOP:
            return n
        # share the normals of the bullet where the two surfaces run into each other
        p = self.pt(xi, z)
        x, y, h = p[..., 0], p[..., 1], np.eye(3) * 5e-4
        nb = unit(np.stack([self.b.dist(*np.moveaxis(p + d, -1, 0)) - self.b.dist(*np.moveaxis(p - d, -1, 0)) for d in h], -1))
        k = (1 - sstep(0.002, 0.016, self.b.dist(x, y, z))) * sstep(BARE_TOP, BARE_TOP + 0.03, z)
        return unit(n * (1 - k[..., None]) + nb * k[..., None])

    def lattice(self, xa, xb, cols, rows):
        """(xi, z) grid between two chordwise limits xa(z), xb(z) on rows z = R(x)."""
        t = np.asarray(cols)[None]
        z = np.full((len(rows), t.shape[1]), 2.0)
        for _ in range(40):
            xi = xa(z) * (1 - t) + xb(z) * t
            le = self.le(z)
            x = le + xi * xi * (self.te(z) - le)
            z = np.stack([r(x[i]) for i, r in enumerate(rows)])
        return xa(z) * (1 - t) + xb(z) * t, z

    def patch(self, acc, xa, xb, cols, rows, mat):
        xi, z = self.lattice(xa, xb, cols, rows)
        X, N = self.pt(xi, z), self.nrm(xi, z)
        if acc:
            acc.grid(X, N, mat)
        return X, N

    def x_at(self, frac, z):
        """x at a chord fraction."""
        return float(self.le(z) + frac * (self.te(z) - self.le(z)))

    def chart(self, p, side=1, off=0.0):
        """Side view (x, z) to the painted surface of the fin."""
        p = np.asarray(p, float)
        xi = side * self.xi_at(p[..., 0], p[..., 1])
        n = self.nrm(xi, p[..., 1])
        return self.pt(xi, p[..., 1]) + n * off, n


def const(z):
    return lambda x: np.full_like(x, z)


def between(a, b, n):
    """n rows after the row function a, up to and including b."""
    ks = np.linspace(0, 1, n + 1)[1:]
    return [lambda x, k=k: a(x) * (1 - k) + b(x) * k for k in ks]


def build_fin(f, coll, mats):
    base = lambda x: f.skin(x) - 0.14  # noqa: E731
    stub = lambda x: f.skin(x) + STUB  # noqa: E731
    g0, g1, nv = (lambda x, d=d: livery_z(x) - d for d in (0.105, 0.060, 0.0))
    # rows with their paint: (row functions, index of the paint between this and the previous row)
    rows, paint = [base], []
    for a, b, n, m in ((base, stub, 4, WHITE), (stub, const(BARE_Z), 14, WHITE), (const(BARE_Z), g0, 12, WHITE),
                       (g0, g1, 1, GREY), (g1, nv, 1, WHITE), (nv, const(3.62), 8, NAVY),
                       (const(3.62), const(RUDDER_TOP), 8, NAVY), (const(RUDDER_TOP), const(BARE_TOP), 12, NAVY),
                       (const(BARE_TOP), f.crease, TOP_ROWS, NAVY), (f.crease, lambda x: f.crease(x) + 0.14, TOP_ROWS, NAVY)):
        rows += between(a, b, n)
        paint += [m] * n
    paint = np.array(paint)[:, None]
    lead = lambda z: np.full_like(z, math.sqrt(LEAD))  # noqa: E731
    hinge = lambda z: f.xi_at(f.hinge(z), z)  # noqa: E731
    te = np.ones_like

    a = Acc()
    X, _ = f.patch(a, lead, hinge, np.linspace(0, 1, 34), rows, np.broadcast_to(paint, (len(paint), 33)))
    # fixed strips above and below the rudder
    k0, k1 = 5, len(rows) - 13 - 2 * TOP_ROWS
    cols = np.linspace(0, 1, 14)
    q, _ = f.patch(a, hinge, te, cols, rows[:k0], WHITE)
    s, _ = f.patch(a, hinge, te, cols, rows[k1:], NAVY)
    flip = np.array([1, -1, 1])
    for e, up in ((q[-1], 1), (s[0], -1)):
        a.wall(e, np.stack([e[:, 0], 0 * e[:, 1], e[:, 2]], 1), (0, 0, up), DARK)
    for e, m in ((q[:, -1], WHITE), (s[:, -1], NAVY)):
        a.wall(e, np.stack([e[:, 0], 0 * e[:, 1], e[:, 2]], 1), (1, 0, 0), m)
    w = X[k0 - 1:k1 + 1, -1]
    a.wall(w, np.stack([w[:, 0], 0 * w[:, 1], w[:, 2]], 1), (1, 0, 0), DARK)
    # webs that stop light passing through the rudder gaps
    zz = np.linspace(0.9, RUDDER_TOP, 20)
    a.grid(np.stack([np.stack([f.hinge(zz) + e, 0 * zz, zz], 1) for e in (-0.002, GAP + 0.012)]),
           np.array([0.0, 1.0, 0.0]), DARK)
    for e, s1 in ((q[-1], 1), (s[0], -1)):
        lo = np.stack([e[:, 0], 0 * e[:, 1], e[:, 2] - 0.002 * s1], 1)
        lo[-1, 0] -= 0.006
        a.grid(np.stack([lo, lo + [0, 0, (GAP + 0.014) * s1]]), np.array([0.0, 1.0, 0.0]), DARK)
    a.mirrored().emit("tail_fin", coll, mats)

    # leading edge strip, one piece around the nose
    a = Acc()
    m = np.where((np.array([r(np.array([P.FIN_LE[1][0]]))[0] for r in rows[1:]]) > BARE_Z + 1e-4)
                 & (np.arange(len(paint)) < len(paint) - 2 * TOP_ROWS), BARE, paint[:, 0])
    f.patch(a, lambda z: -lead(z), lead, np.linspace(0, 1, 49), rows, np.broadcast_to(m[:, None], (len(m), 48)))
    a.emit("tail_fin_leading_edge", coll, mats)

    # rudder
    bot, top = (lambda x: stub(x) + GAP), const(RUDDER_TOP - GAP)
    rr, rp = [bot], []
    for p, q_, n, c in ((bot, const(1.05), 5, WHITE), (const(1.05), g0, 14, WHITE), (g0, g1, 1, GREY), (g1, nv, 1, WHITE),
                        (nv, top, 7, NAVY)):
        rr += between(p, q_, n)
        rp += [c] * n
    front = lambda z: f.xi_at(f.hinge(z) + GAP, z)  # noqa: E731
    U, NU = f.patch(None, front, te, np.linspace(0, 1, 18), rr, 0)
    R = ring_from(U, U * flip, NU, NU * flip)
    a = Acc()
    body(a, R, np.broadcast_to(np.array(rp)[:, None], (len(rp), R.shape[1] - 1)))
    a.emit("tail_rudder", coll, mats)


def build_fillet(f, coll, mats):
    """Concave fairing between the fin root and the crown, drawn out forwards into a long, low dorsal ramp.

    Every strand is a cubic from the fin skin down to its foot on the crown. It is built in heights above the
    crown and is tangent to the surface at both ends.
    """
    k = np.linspace(-1, 1, 201)
    xi = 0.55 * np.sin(k * math.pi / 2) + 0.45 * k
    r = np.abs(xi)

    def point(z):
        le, c = f.le(z), f.te(z) - f.le(z)
        return le + xi * xi * c, np.sign(xi) * f.foil(r, z)

    # upper edge on the fin: high at the nose, low along the sides
    z = np.full(xi.shape, 1.2)
    for _ in range(40):
        x, y = point(z)
        side = 0.20 - 0.14 * sstep(P.FIN_LE[0][0] + 0.7, P.FIN_TE[0][0] - 0.1, x)
        z = 0.5 * z + 0.5 * (f.skin(x, y) + side + (RAMP_TOP - side) * np.exp(-(r / 0.27) ** 2))
    ht = z - f.skin(x, y)
    (xa, ya), (xb, yb) = point(z + 0.01), point(z - 0.01)
    slope = ((z + 0.01 - f.skin(xa, ya)) - (z - 0.01 - f.skin(xb, yb))) / 0.02
    cx, cy = x - ht * (xa - xb) / 0.02 / slope, y - ht * (ya - yb) / 0.02 / slope  # fin skin prolonged to the crown

    # foot on the crown: an offset of the root along the sides, a slender wedge ahead of the nose
    t = np.stack([np.gradient(cx, xi), np.gradient(cy, xi)], 1)
    m = unit(np.stack([-t[:, 1], t[:, 0]], 1))
    fx, fy = cx + m[:, 0] * side, cy + m[:, 1] * side
    q = r / 0.50
    j = int(np.argmin(np.abs(xi - 0.50)))
    mix = quintic((r - 0.34) / 0.22)
    fx = (RAMP_X + (fx[j] - RAMP_X) * q ** 2) * (1 - mix) + fx * mix
    fy = np.sign(xi) * abs(fy[j]) * q ** 1.9 * (1 - mix) + fy * mix

    s = 1 - np.linspace(1, 0, 41)[:, None] ** 1.25
    b = ((1 - s) ** 3, 3 * s * (1 - s) ** 2, 3 * s * s * (1 - s), s ** 3)
    a0, a1 = 0.86, 0.72
    X = b[0] * x + b[1] * (x + (cx - x) * a0) + b[2] * (fx + (cx - fx) * a1) + b[3] * fx
    Y = b[0] * y + b[1] * (y + (cy - y) * a0) + b[2] * (fy + (cy - fy) * a1) + b[3] * fy
    H = ht * (b[0] + (1 - a0) * b[1])
    G = np.stack([X, Y, f.skin(X, Y) + H], -1)
    n = unit(np.cross(np.gradient(G, axis=0), np.gradient(G, axis=1)))
    n = n * np.where(np.einsum("ijk,ijk->ij", n, np.stack([0 * X, np.sign(Y) * 0.3, 0 * X + 1], -1)) < 0, -1, 1)[..., None]
    G[-1, :, 2] -= 0.004
    G[0] -= n[0] * 0.002
    a = Acc()
    a.grid(G, n, WHITE)
    a.emit("tail_fin_fillet", coll, mats)

    # pill-shaped antenna on the ramp
    c = len(xi) // 2
    ridge = lambda q: float(f.skin(q) + np.interp(q, X[::-1, c], H[::-1, c]))  # noqa: E731
    rows = []
    dome = [(math.cos(v), 0.004 + 0.036 * math.sin(v)) for v in np.linspace(0, 1.45, 12)]
    for grow, up in [(1.0, -0.03)] + dome:
        w, ln = 0.047 * grow, PILL_L / 2 - 0.047 * (1 - grow)
        ring = []
        for i in range(64):
            v = 2 * math.pi * i / 64
            px = math.copysign(ln - 0.047, math.cos(v)) + w * math.cos(v) if abs(math.cos(v)) > 1e-9 else 0.0
            ring.append((PILL_X + px, w * math.sin(v), ridge(PILL_X + px) + up))
        rows.append(ring)
    g.loft("tail_dorsal_antenna", rows, coll, mats[WHITE], cap=(False, True), angle=60)


def build_bullet(f, b, coll, mats):
    a = Acc()
    t = np.concatenate([[0.0, 0.012, 0.03], np.linspace(0.05, 0.95, 130)[:-1], np.linspace(0.95, b.t1, 90)])
    th = np.linspace(-math.pi, math.pi, 161)
    T, H = np.meshgrid(t, th, indexing="ij")
    a.grid(b.pt(T, H), b.nrm(T, H), NAVY)
    a.emit("tail_bullet", coll, mats)

    # lower cone: starts inside the fin, the ring points crowd at the edge of the hollow top
    low = f.low
    a = Acc()
    x = np.concatenate([np.linspace(FIN_AFT - 0.05, LOWER_AFT[0] - 0.08, 52), LOWER_AFT[0] - 0.08 * (1 - np.sin(np.linspace(0.05, math.pi / 2, 14)))])
    T, H = np.meshgrid(np.sqrt(x - low.X0), np.linspace(-math.pi, math.pi, 161), indexing="ij")
    X = low.pt(T, H)
    N = ring_normals(X)
    N[:, 0] = N[:, -1] = unit(N[:, 0] + N[:, -1])
    X = X - N * (0.003 * (1 - sstep(FIN_AFT - 0.04, FIN_AFT + 0.04, X[..., :1])))
    a.grid(X, N, NAVY)
    a.wall(X[-1, :81], X[-1, ::-1][:81], (1, 0, 0), NAVY)
    a.emit("tail_lower_fairing", coll, mats)

    # the clearance continues forward as a parting line up to the tailplane
    a = Acc()

    def flank(p, off=0.0):
        q, n = f.chart(p, 1, 0.0)
        q[..., 1] = np.maximum(q[..., 1], b.half(p[..., 0], p[..., 1]))
        return q + n * off, n

    xe = FIN_AFT + 0.03  # here the line runs into the open gap above the hollow top
    t, th = np.full(600, math.sqrt(xe - low.X0)), np.linspace(0.1, 1.7, 600)
    rim, full = low.pt(t, th), Pod.pt(low, t, th)
    cut = rim[full[:, 2] - rim[:, 2] > 1e-4]
    step = float(cut[cut[:, 1].argmax(), 2]) + CLEARANCE / 2 - float(f.crease(xe))
    line(a, flank, [(q, float(f.crease(q) + step * sstep(xe - 0.3, xe, q))) for q in np.linspace(FIN_AFT - 0.71, xe, 40)],
         0.006, off=0.0016)
    a.mirrored().emit("tail_parting_line", coll, mats)

    # joint of the aft cap, tail light, beacon and forward looking camera
    a = Acc()
    for x in (FIN_AFT + 0.08, along(1.762)):
        k = np.linspace(-math.pi, math.pi, 81)
        tt = [np.full(81, math.sqrt(x + s - b.X0)) for s in (-0.002, 0.002)]
        nn = b.nrm(tt[0], k)
        a.grid(np.stack([b.pt(q, k) + nn * 0.0007 for q in tt]), np.stack([nn, nn]), DARK)
    a.emit("tail_bullet_lines", coll, mats)
    xe, ze = P.BULLET_AFT
    ob = g.revolve("tail_light_aft", [(-0.012, 0.0145), (0.0, 0.0155), (0.006, 0.0135), (0.011, 0.0085), (0.014, 0.0)],
                   coll, M.mat("light_white"), seg=28)
    ob.location = (b.X1, 0, ze)
    xb = float(along(0.797))
    crest = lambda x: float(b.dims(x)[1] + b.dims(x)[2])  # noqa: E731
    slope = math.degrees(math.atan2(crest(xb + 0.1) - crest(xb - 0.1), 0.2))
    for nm, prof, mat in (("tail_beacon_base", [(-0.012, 0.052), (0.004, 0.052), (0.006, 0.049), (0.006, 0.0)], M.mat("aluminium")),
                          ("tail_beacon", [(0.005, 0.043), (0.014, 0.042), (0.024, 0.034), (0.031, 0.018), (0.033, 0.0)],
                           M.custom("nav_red", (0.55, 0.003, 0.003), 0.2, emit=1.3))):
        ob = g.revolve(nm, prof, coll, mat, axis="Z", seg=36)
        ob.location, ob.rotation_euler = (xb, 0, crest(xb)), (0, -math.radians(slope), 0)

    p = np.array([math.sqrt(float(f.le(4.47)) - b.X0)])
    q, n = Vector(b.pt(p, np.zeros(1))[0]), Vector(b.nrm(p, np.zeros(1))[0])
    rot = n.to_track_quat("Z", "Y").to_euler()
    for nm, prof, mat in (("tail_camera_housing", [(-0.05, 0.034), (0.004, 0.034), (0.010, 0.031), (0.011, 0.024),
                                                   (0.006, 0.022)], "steel_dark"),
                          ("tail_camera_lens", [(0.005, 0.0225), (0.009, 0.017), (0.0115, 0.009), (0.012, 0.0)],
                           "screen_off")):
        ob = g.revolve(nm, prof, coll, M.mat(mat), axis="Z", seg=32)
        ob.location, ob.rotation_euler = q, rot


# ---------------------------------------------------------------- lettering
def stroke_poly(path, s):
    """Closed outline of an open centreline with mitred corners."""
    p = np.array(path, float)
    t = unit(np.diff(p, axis=0))
    n = np.stack([-t[:, 1], t[:, 0]], 1)
    a = np.vstack([n[:1], n])
    c = np.vstack([n, n[-1:]])
    m = unit(a + c)
    m = m / np.maximum(np.einsum("ij,ij->i", m, c), 0.3)[:, None] * s / 2
    return [tuple(q) for q in p + m] + [tuple(q) for q in (p - m)[::-1]]


def clip_half(poly, nx, nz, d):
    """Keep the part of a polygon with nx x + nz z <= d."""
    out = []
    for i, p in enumerate(poly):
        q = poly[(i + 1) % len(poly)]
        dp, dq = nx * p[0] + nz * p[1] - d, nx * q[0] + nz * q[1] - d
        if dp <= 0:
            out.append(p)
        if dp * dq < 0:
            k = dp / (dp - dq)
            out.append((p[0] + (q[0] - p[0]) * k, p[1] + (q[1] - p[1]) * k))
    return out


def glyph(ch):
    """(solid loops, hole loops) centred on the origin."""
    w, h, s = TEXT_W, TEXT_H, STROKE
    if ch == "0":
        return [g.superellipse(0, 0, w, h, 2.7, 96)], [g.superellipse(0, 0, w - 2 * s, h - 2 * s, 2.7, 96)]
    if ch == "G":
        full = g.superellipse(0, 0, w - s, h - s, 2.7, 144)
        path = full[13:] + [full[0], (0.06 * w, 0.0)]
        return [stroke_poly(path, s)], []
    xs, zb = 0.21 * w, -0.17 * h
    stem = [(xs - s / 2, -h / 2), (xs + s / 2, -h / 2), (xs + s / 2, h / 2), (xs - s / 2, h / 2)]
    left = (-w / 2 + s * 0.9, zb)
    d = unit(np.array([xs - left[0], h / 2 - zb]))
    arm = stroke_poly([(xs + d[0] * 0.1, h / 2 + d[1] * 0.1), left, (w / 2, zb)], s)
    return [stem, clip_half(clip_half(arm, 1, 0, max(xs + s / 2, w / 2)), 0, 1, h / 2)], []


def build_letters(f, coll):
    mat = M.mat("paint_navy")
    n = len(TEXT)
    pitch = TEXT_W + TEXT_GAP
    text_x = f.x_at(TEXT_C, TEXT_Z)
    for side, tag in ((1, "R"), (-1, "L")):
        surf = g.Surface(lambda x, z: f.chart((x, z), side)[0])
        surf.nrm = lambda x, z, e=0: Vector(f.chart((x, z), side)[1])
        for i, ch in enumerate(TEXT):
            # the text runs aft on the port side and forward on the starboard side
            cx = (i - (n - 1) / 2) * pitch
            place = lambda lp: [(text_x - side * (cx + p), TEXT_Z + q) for p, q in lp]  # noqa: E731
            solid, holes = ([place(lp) for lp in part] for part in glyph(ch))
            xs = [p[0] for lp in solid for p in lp]
            x0, x1, z0, z1 = min(xs), max(xs), TEXT_Z - TEXT_H / 2, TEXT_Z + TEXT_H / 2
            hz = np.linspace(z0 - 0.02, z1 + 0.02, 12)
            lim = (-0.002, GAP + 0.005)  # the letters are cut at the rudder gap
            cuts = [[(float(f.hinge(z)) + d, z) for z in hz] for d in lim] if x0 < f.hinge(TEXT_Z) + 0.2 and \
                x1 > f.hinge(TEXT_Z) - 0.2 else []

            def keep(x, z, solid=solid, holes=holes, cuts=cuts):
                if cuts and lim[0] < x - f.hinge(z) < lim[1]:
                    return False
                return any(g.in_poly((x, z), lp) for lp in solid) and not any(g.in_poly((x, z), lp) for lp in holes)

            pad = 0.03
            g.patch(f"tail_text{i + 1}_{tag}", surf, np.linspace(x0 - pad, x1 + pad, 15),
                    np.linspace(z0 - pad, z1 + pad, 15), coll, [mat], regions=[(lp, 0) for lp in solid + holes],
                    lines=cuts, off=0.0009, keep=keep)


# ---------------------------------------------------------------- tailplane
def stab_blade():
    y0, x0, c0 = P.STAB_ROOT
    y1, x1, c1 = P.STAB_TIP
    u = np.concatenate([np.linspace(0, y1 - 0.2, 900), np.linspace(y1 - 0.2, y1, 800)[1:]])
    t = (u - y0) / (y1 - y0)
    thin, back = round_tip(u, y1, 0.045, 0.24, 0.30)
    le, te = x0 + (x1 - x0) * t, x0 + c0 + (x1 + c1 - x0 - c0) * t
    o = np.zeros_like(u)
    return Blade(u, [le + back, te - le - back, u, o + P.STAB_Z, o, o, (0.102 - 0.012 * np.clip(t, 0, 1)) * thin],
                 -0.004)


def build_stab(w, b, coll, mats):
    hinge = lambda u: 0.30 * np.interp(u, [0, P.STAB_TIP[0]], w.chord(np.array([0.0, 4.7])))  # noqa: E731
    root = 0.04
    us = stations(w.u1, [root, ELEV_OUT, w.u1 - 0.24], lambda u: 0.11 if u < ELEV_OUT else 0.04, 0.045)
    us = us[us >= root - 1e-6]
    lead = np.full(len(us), math.sqrt(0.06))
    a = Acc()
    w.patch(a, us, lead, w.xi_te(us, hinge(us)), 30, WHITE)
    w.patch(a, us, -lead, w.xi_te(us, hinge(us), -1), 30, WHITE)
    s = us[us >= ELEV_OUT - 1e-6]
    q, _ = w.patch(a, s, w.xi_te(s, hinge(s)), 1, 14, WHITE)
    p, _ = w.patch(a, s, w.xi_te(s, hinge(s), -1), -1, 14, WHITE)
    a.wall(q[:, -1], p[:, -1], (1, 0, 0), WHITE)
    a.wall(q[0], p[0], (0, -1, 0), DARK)
    s = us[us <= ELEV_OUT + 1e-6]
    a.wall(w.pt(s, w.xi_te(s, hinge(s))), w.pt(s, w.xi_te(s, hinge(s), -1)), (1, 0, 0), DARK)
    a.both("tail_stabiliser", coll, mats)

    a = Acc()
    w.patch(a, us, -lead, lead, 29, BARE)
    a.both("tail_stabiliser_leading_edge", coll, mats)

    # elevator, its inner end follows the bullet
    s = np.concatenate([[0.0], np.linspace(0.012, 0.988, 40), [1.0]])[:, None]
    t = np.linspace(0, 1, 18)[None]
    U = np.full((len(s), t.shape[1]), 1.0)
    for _ in range(12):
        d = (hinge(U) - GAP) * (1 - t)
        x = w.te(U) - d
        inner = np.maximum(b.half(x[:1], P.STAB_Z), 0.05) + 0.016
        U = inner * (1 - s) + (ELEV_OUT - GAP) * s
    ends = []
    for side in (1, -1):
        X = w.xi_te(U, (hinge(U) - GAP) * (1 - t), side)
        ends += [w.pt(U, X), w.nrm(U, X)]
    a = Acc()
    body(a, ring_from(ends[0], ends[2], ends[1], ends[3]), WHITE)
    a.both("tail_elevator", coll, mats)

    # web in the hinge gap
    s = np.linspace(0.12, ELEV_OUT - 0.02, 40)
    d = np.stack([hinge(s) + 0.002, hinge(s) - GAP - 0.012])
    ss = np.stack([s, s])
    a = Acc()
    a.grid((w.pt(ss, w.xi_te(ss, d)) + w.pt(ss, w.xi_te(ss, d, -1))) / 2, np.array([0.0, 0.0, 1.0]), DARK)
    a.both("tail_elevator_gap_seal", coll, mats)

    # rubber seal where the tailplane enters the bullet
    a = Acc()
    k = np.linspace(-1, 1, 141) * math.sqrt(0.715)
    rows, nrm = [], []
    for out, lift in ((0.030, -0.001), (0.028, 0.0035), (0.004, 0.0035), (-0.004, 0.001)):
        u = np.full(len(k), 0.2)
        for _ in range(12):  # section where the swept tailplane really enters the bullet
            c = w(u)
            sec = np.stack([c[:, 0] + k * k * c[:, 1], P.STAB_Z + w.section(u, k)], 1)
            u = np.maximum(b.half(sec[:, 0], sec[:, 1]), 0.02)
        tn = unit(np.gradient(sec, axis=0))
        fade = 1 - sstep(0.80, 1.0, np.abs(k) / k[-1])  # runs out ahead of the elevator hinge
        sec = sec + np.stack([-tn[:, 1], tn[:, 0]], 1) * (out * fade)[:, None]
        rows.append(np.stack([sec[:, 0], b.half(sec[:, 0], sec[:, 1]) + (lift + 0.002) * fade - 0.002, sec[:, 1]], 1))
        nrm.append(np.tile([0.0, 1.0, 0.0], (len(k), 1)))
    a.grid(np.stack(rows), np.stack(nrm), RUBBER)
    a.both("tail_stabiliser_seal", coll, mats)

    # panel lines
    a = Acc()
    for side in (1, -1):
        chart = lambda p, off=0.0: w.chart(p, side, off)  # noqa: E731,B023

        def at(u, frac):
            q = w(u)
            return float(q[0] + frac * q[1])

        line(a, chart, [(u, at(u, 0.06)) for u in np.linspace(0.25, w.u1 - 0.05, 60)], 0.004)
        line(a, chart, [(u, at(u, 0.64)) for u in np.linspace(0.25, ELEV_OUT + 0.02, 30)], 0.003)
        for u in (1.25, 2.4, 3.5):
            line(a, chart, [(u, at(u, 0.06)), (u, at(u, 0.64))], 0.003)
        line(a, chart, [(ELEV_OUT + 0.02, at(ELEV_OUT + 0.02, 0.06)), (ELEV_OUT + 0.02, at(ELEV_OUT + 0.02, 0.69))], 0.0035)
        if side < 0:
            for u in (0.75, 1.8, 2.95, 4.0):
                line(a, chart, g.superellipse(u, at(u, 0.36), 0.16, 0.26, 2.0, 32), 0.004, True)
    a.both("tail_stabiliser_lines", coll, mats)


def build_details(f, b, w, coll, mats):
    # fin panel lines: strip seam, ribs, access covers
    a = Acc()
    chart = lambda p, off=0.0: f.chart(p, 1, off)  # noqa: E731
    seam = lambda z: float(f.le(z) + LEAD * (f.te(z) - f.le(z)))  # noqa: E731
    line(a, chart, [(seam(z), z) for z in np.linspace(BARE_Z, BARE_TOP, 50)], 0.004)
    for z in (2.62, 3.45):
        line(a, chart, [(seam(z), z), (float(f.hinge(z)) - 0.002, z)], 0.003)
    line(a, chart, [(float(f.hinge(z)) - 0.10, z) for z in np.linspace(1.0, 3.72, 30)], 0.003)
    for k, z in ((0.316, 1.72), (0.584, 1.36), (0.369, 2.78)):
        line(a, chart, g.superellipse(f.x_at(k, z), z, 0.24, 0.17, 2.2, 32), 0.0035, True)
    a.mirrored().emit("tail_fin_lines", coll, mats)
    # ends of the polished strip on the nose
    a = Acc()
    k = np.linspace(-1, 1, 33) * math.sqrt(LEAD)
    for z in (BARE_Z, BARE_TOP):
        n = f.nrm(k, z)
        a.grid(np.stack([f.pt(k, z + e) + n * 0.0008 for e in (-0.002, 0.002)]), np.stack([n, n]), DARK)
    a.emit("tail_fin_strip_ends", coll, mats)

    # VOR blades: small swept horizontal antennas, one per side
    z = 2.40
    u = np.linspace(0, 0.20, 300)
    thin, back = round_tip(u, 0.20, 0.007, 0.05, 0.06)
    x0 = f.x_at(0.468, z) - 0.20
    y0 = float(f.pt(f.xi_at(x0 + 0.2, z), z)[1]) - 0.035
    o = np.zeros_like(u)
    vor = Blade(u, [x0 + 0.62 * u + back, 0.40 - 0.95 * u - back, y0 + u, o + z, o, o, 0.075 * thin], 0.0)
    a = Acc()
    s = np.concatenate([np.linspace(0, 0.15, 6), 0.2 - 0.05 * (1 - np.sin(np.linspace(0.1, math.pi / 2, 14)))])
    q, _ = vor.patch(a, s, -1, 1, 41, WHITE)
    a.wall(q[:, 0], q[:, -1], (1, 0, 0), WHITE)
    a.both("tail_vor_antenna", coll, mats)

    # static wicks
    base = None
    spots = []
    for y in (2.7, 3.35, 3.95, 4.42, 4.82):
        p = (w.pt(y, 1.0) + w.pt(y, -1.0)) / 2
        spots += [("stab", (p[0] - 0.012, y, p[2])), ("stab", (p[0] - 0.012, -y, p[2]))]
    for zz in (2.6, 3.0, 3.4):
        spots.append(("rudder", (float(f.te(zz)) - 0.012, 0.0, zz)))
    for i, (kind, loc) in enumerate(spots):
        nm = f"tail_wick_{kind}_{i + 1}"
        if base is None:
            base = wick_mesh(nm, coll, loc)
        else:
            g.instance(base, nm, coll, loc)


def build(coll):
    mats = materials()
    b = Bullet()
    f = Fin(b, LowerFairing(b))
    w = stab_blade()
    build_fin(f, coll, mats)
    build_fillet(f, coll, mats)
    build_bullet(f, b, coll, mats)
    build_letters(f, coll)
    build_stab(w, b, coll, mats)
    build_details(f, b, w, coll, mats)
