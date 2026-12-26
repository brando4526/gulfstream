"""Flight deck display pages, drawn with numpy into packed images. Colours are sRGB 0-255."""
import math

import bpy
import numpy as np

# ---------------------------------------------------------------- stroke font
# polylines on a grid with cap height 6; also used by cockpit.py for the engraved legends
GLYPHS = {
    "A": "0,0 2,6 4,0|0.7,2 3.3,2", "B": "0,0 0,6 3,6 4,5 4,4 3,3.2 0,3.2|3,3.2 4,2.2 4,1 3,0 0,0",
    "C": "4,1 3,0 1,0 0,1 0,5 1,6 3,6 4,5", "D": "0,0 0,6 2.7,6 4,4.7 4,1.3 2.7,0 0,0",
    "E": "4,0 0,0 0,6 4,6|0,3.1 3.2,3.1", "F": "0,0 0,6 4,6|0,3.1 3.2,3.1",
    "G": "4,5 3,6 1,6 0,5 0,1 1,0 3,0 4,1 4,2.8 2.3,2.8", "H": "0,0 0,6|4,0 4,6|0,3.1 4,3.1",
    "I": "0.4,0 0.4,6", "J": "0,1 1,0 2.6,0 3.6,1 3.6,6", "K": "0,0 0,6|4,6 0,2.4|1.4,3.6 4,0",
    "L": "0,6 0,0 3.6,0", "M": "0,0 0,6 2.3,2.4 4.6,6 4.6,0", "N": "0,0 0,6 4,0 4,6",
    "O": "1,0 3,0 4,1 4,5 3,6 1,6 0,5 0,1 1,0", "P": "0,0 0,6 3,6 4,5 4,3.8 3,2.8 0,2.8",
    "Q": "1,0 3,0 4,1 4,5 3,6 1,6 0,5 0,1 1,0|2.5,1.6 4.2,-0.4",
    "R": "0,0 0,6 3,6 4,5 4,3.8 3,2.8 0,2.8|2,2.8 4,0",
    "S": "0,1 1,0 3,0 4,1 4,2.2 3,3.1 1,3.1 0,4 0,5 1,6 3,6 4,5", "T": "2,0 2,6|0,6 4,6",
    "U": "0,6 0,1 1,0 3,0 4,1 4,6", "V": "0,6 2,0 4,6", "W": "0,6 1.2,0 2.5,4.4 3.8,0 5,6",
    "X": "0,0 4,6|0,6 4,0", "Y": "0,6 2,3 4,6|2,3 2,0", "Z": "0,6 4,6 0,0 4,0",
    "0": "1,0 2.8,0 3.8,1 3.8,5 2.8,6 1,6 0,5 0,1 1,0", "1": "0.6,4.8 2.1,6 2.1,0",
    "2": "0,5 1,6 2.8,6 3.8,5 3.8,3.9 0,0 3.8,0",
    "3": "0,5 1,6 2.8,6 3.8,5 3.8,4 2.8,3.2 1.4,3.2|2.8,3.2 3.8,2.3 3.8,1 2.8,0 1,0 0,1",
    "4": "2.9,0 2.9,6 0,1.9 3.9,1.9", "5": "3.6,6 0.3,6 0.1,3.3 1,3.9 2.8,3.9 3.8,2.9 3.8,1 2.8,0 1,0 0,1",
    "6": "3.6,5.2 2.8,6 1,6 0,5 0,1 1,0 2.8,0 3.8,1 3.8,2.5 2.8,3.5 1,3.5 0,2.5", "7": "0,6 3.8,6 1.4,0",
    "8": "1,3.2 0,4 0,5 1,6 2.8,6 3.8,5 3.8,4 2.8,3.2 1,3.2 0,2.3 0,1 1,0 2.8,0 3.8,1 3.8,2.3 2.8,3.2",
    "9": "0.2,0.8 1,0 2.8,0 3.8,1 3.8,5 2.8,6 1,6 0,5 0,3.5 1,2.5 2.8,2.5 3.8,3.5",
    ".": "0.2,0.2 0.21,0.2", ",": "0.4,0.3 0,-1", ":": "0.2,1.2 0.21,1.2|0.2,4.2 0.21,4.2", "-": "0.4,3 3.4,3",
    "+": "0.3,3 3.5,3|1.9,1.4 1.9,4.6", "/": "0,-0.3 3,6.3", "=": "0.3,2.2 3.5,2.2|0.3,4 3.5,4",
    "%": "0,0 4,6|0.2,5.1 0.9,5.9 1.6,5.1 0.9,4.3 0.2,5.1|2.4,0.9 3.1,1.7 3.8,0.9 3.1,0.1 2.4,0.9",
    "*": "0,5.3 0.7,6 1.4,5.3 0.7,4.6 0,5.3",  # drawn as a degree sign
    "(": "1.2,6.5 0,4.8 0,1.2 1.2,-0.5", ")": "0,6.5 1.2,4.8 1.2,1.2 0,-0.5", "<": "3,5 0,3 3,1",
    ">": "0,5 3,3 0,1", "'": "0.3,6 0.3,4.6", "_": "0,-0.4 4,-0.4",
}
SPACING = 1.75


def strokes(ch):
    """(polylines, width) of a character on the 6-unit grid."""
    if ch not in GLYPHS:
        return [], 2.4
    ls = [[tuple(float(c) for c in p.split(",")) for p in s.split()] for s in GLYPHS[ch].split("|")]
    return ls, max(max(p[0] for p in s) for s in ls)


def layout(text, size, align="L"):
    """[(char, x offset)] and the total width; size is the cap height."""
    k, x, out = size / 6, 0.0, []
    for ch in text.upper():
        out.append((ch, x))
        x += (strokes(ch)[1] + SPACING) * k
    w = max(0.0, x - SPACING * k)
    d = {"L": 0.0, "C": -w / 2, "R": -w}[align]
    return [(c, o + d) for c, o in out], w


def _smooth(pl):
    """Round the bevelled corners of a glyph for large raster text."""
    closed = len(pl) > 3 and pl[0] == pl[-1]
    n, out = len(pl), []
    for i, p in enumerate(pl):
        if (i in (0, n - 1)) and not closed:
            out.append(p)
            continue
        a, b = pl[i - 1] if i else pl[-2], pl[i + 1] if i < n - 1 else pl[1]
        u, v = (p[0] - a[0], p[1] - a[1]), (b[0] - p[0], b[1] - p[1])
        lu, lv = math.hypot(*u), math.hypot(*v)
        if lu < 1e-6 or lv < 1e-6 or (u[0] * v[0] + u[1] * v[1]) / lu / lv < 0.6:
            out.append(p)
            continue
        q = 0.45 * min(lu, lv, 1.6)
        out += [(p[0] - u[0] / lu * q, p[1] - u[1] / lu * q), (p[0] + v[0] / lv * q, p[1] + v[1] / lv * q)]
    if closed:
        out.append(out[0])
    return out


_MASKS = {}


def _seg_dist(X, Y, a, b):
    dx, dy = b[0] - a[0], b[1] - a[1]
    L = dx * dx + dy * dy
    t = np.clip(((X - a[0]) * dx + (Y - a[1]) * dy) / L, 0, 1) if L > 1e-12 else 0.0
    return np.hypot(X - a[0] - t * dx, Y - a[1] - t * dy)


# ---------------------------------------------------------------- canvas
class Canvas:
    """RGB raster with the origin top left and anti-aliased primitives."""

    def __init__(self, w, h, bg=(0, 0, 0)):
        self.w, self.h = w, h
        self.px = np.empty((h, w, 3), np.float32)
        self.px[:] = bg
        self.clip = (0, 0, w, h)

    def _box(self, x0, y0, x1, y1):
        c = self.clip
        x0, y0 = max(int(math.floor(x0)), int(c[0])), max(int(math.floor(y0)), int(c[1]))
        x1, y1 = min(int(math.ceil(x1)), int(c[2])), min(int(math.ceil(y1)), int(c[3]))
        if x1 <= x0 or y1 <= y0:
            return None
        X, Y = np.meshgrid(np.arange(x0, x1) + 0.5, np.arange(y0, y1) + 0.5)
        return (slice(y0, y1), slice(x0, x1)), X, Y

    def _mix(self, sl, cov, col, alpha=1.0):
        a = (np.clip(cov, 0, 1) * alpha).astype(np.float32)[..., None]
        self.px[sl] = self.px[sl] * (1 - a) + np.asarray(col, np.float32) * a

    def line(self, x0, y0, x1, y1, col, w=2.0, alpha=1.0):
        m = w / 2 + 1
        b = self._box(min(x0, x1) - m, min(y0, y1) - m, max(x0, x1) + m, max(y0, y1) + m)
        if b:
            self._mix(b[0], w / 2 + 0.5 - _seg_dist(b[1], b[2], (x0, y0), (x1, y1)), col, alpha)

    def lines(self, pts, col, w=2.0, closed=False, dash=None):
        pts = list(pts) + ([pts[0]] if closed else [])
        if not dash:
            for a, b in zip(pts, pts[1:]):
                self.line(*a, *b, col, w)
            return
        on, off, s = dash[0], dash[1], 0.0
        for a, b in zip(pts, pts[1:]):
            L = math.hypot(b[0] - a[0], b[1] - a[1])
            t = -(s % (on + off))
            while t < L:
                p, q = max(t, 0) / L, min(t + on, L) / L
                if q > p:
                    self.line(a[0] + (b[0] - a[0]) * p, a[1] + (b[1] - a[1]) * p,
                              a[0] + (b[0] - a[0]) * q, a[1] + (b[1] - a[1]) * q, col, w)
                t += on + off
            s += L

    def poly(self, pts, col, alpha=1.0, edge=None, w=2.0):
        xs, ys = [p[0] for p in pts], [p[1] for p in pts]
        b = self._box(min(xs) - 1, min(ys) - 1, max(xs) + 1, max(ys) + 1)
        if b:
            sl, X, Y = b
            d, inside = np.full(X.shape, 1e9), np.zeros(X.shape, bool)
            for i, p in enumerate(pts):
                q = pts[i - 1]
                d = np.minimum(d, _seg_dist(X, Y, q, p))
                if p[1] != q[1]:
                    inside ^= ((p[1] > Y) != (q[1] > Y)) & (X < (q[0] - p[0]) * (Y - p[1]) / (q[1] - p[1]) + p[0])
            self._mix(sl, np.where(inside, d, -d) + 0.5, col, alpha)
        if edge is not None:
            self.lines(pts, edge, w, closed=True)

    def rect(self, x, y, w, h, col=None, r=0.0, alpha=1.0, edge=None, ew=2.0):
        b = self._box(x - ew, y - ew, x + w + ew, y + h + ew)
        if not b:
            return
        sl, X, Y = b
        dx, dy = abs(X - x - w / 2) - w / 2 + r, abs(Y - y - h / 2) - h / 2 + r
        d = np.hypot(np.maximum(dx, 0), np.maximum(dy, 0)) + np.minimum(np.maximum(dx, dy), 0) - r
        if col is not None:
            self._mix(sl, 0.5 - d, col, alpha)
        if edge is not None:
            self._mix(sl, ew / 2 + 0.5 - abs(d + ew / 2), edge)

    def disc(self, x, y, r, col, alpha=1.0):
        b = self._box(x - r - 1, y - r - 1, x + r + 1, y + r + 1)
        if b:
            self._mix(b[0], r + 0.5 - np.hypot(b[1] - x, b[2] - y), col, alpha)

    def arc(self, x, y, r, a0, a1, col, w=2.0):
        """Arc from a0 to a1 degrees, clockwise from 12 o'clock."""
        b = self._box(x - r - w, y - r - w, x + r + w, y + r + w)
        if b:
            d = abs(np.hypot(b[1] - x, b[2] - y) - r)
            ang = (np.degrees(np.arctan2(b[1] - x, y - b[2])) - a0) % 360
            self._mix(b[0], np.where(ang <= a1 - a0, w / 2 + 0.5 - d, 0), col)

    def ring(self, x, y, r, col, w=2.0):
        self.arc(x, y, r, 0, 360, col, w)

    def text(self, x, y, s, size, col=(255, 255, 255), align="C", bold=False, rot=0.0):
        """y is the middle of the capitals; rot in degrees clockwise."""
        lw = max(1.15, size * (0.17 if bold else 0.125))
        k, chars = size / 6, layout(s, size, align)[0]
        if rot:
            c, n = math.cos(math.radians(rot)), math.sin(math.radians(rot))
            for ch, o in chars:
                for pl in strokes(ch)[0]:
                    q = [(o + p[0] * k, size / 2 - p[1] * k) for p in pl]
                    self.lines([(x + a * c - b * n, y + a * n + b * c) for a, b in q], col, lw)
            return
        for ch, o in chars:
            if ch == " " or ch not in GLYPHS:
                continue
            fx = round((x + o) * 4) / 4
            ix, iy = int(math.floor(fx)), int(round(y - size / 2))
            key = (ch, size, lw, fx - ix)
            if key not in _MASKS:
                pls, w = strokes(ch)
                m = int(lw + 2)
                X, Y = np.meshgrid(np.arange(-m, int(w * k) + m + 2) + 0.5, np.arange(-m, int(size) + 2 * m) + 0.5)
                d = np.full(X.shape, 1e9)
                for pl in pls:
                    q = [(p[0] * k + fx - ix, size - p[1] * k) for p in (_smooth(pl) if size > 13 else pl)]
                    for a, b in zip(q, q[1:]):
                        d = np.minimum(d, _seg_dist(X, Y, a, b))
                _MASKS[key] = (m, np.clip(lw / 2 + 0.5 - d, 0, 1))
            m, cov = _MASKS[key]
            x0, y0 = ix - m, iy - m
            cx0, cy0 = max(x0, int(self.clip[0])), max(y0, int(self.clip[1]))
            cx1, cy1 = min(x0 + cov.shape[1], int(self.clip[2])), min(y0 + cov.shape[0], int(self.clip[3]))
            if cx1 > cx0 and cy1 > cy0:
                self._mix((slice(cy0, cy1), slice(cx0, cx1)), cov[cy0 - y0:cy1 - y0, cx0 - x0:cx1 - x0], col)

    def image(self, name):
        rgba = np.ones((self.h, self.w, 4), np.float32)
        rgba[..., :3] = np.clip(self.px[::-1], 0, 255) / 255
        im = bpy.data.images.new(name, self.w, self.h, alpha=False)
        im.pixels.foreach_set(rgba.ravel())
        im.update()
        im.pack()
        return im


WHITE, GREEN, CYAN, MAGENTA = (240, 242, 245), (40, 225, 80), (70, 205, 245), (240, 70, 235)
AMBER, RED, GREY, DIM = (250, 170, 30), (235, 40, 35), (130, 140, 150), (62, 70, 80)
PANEL, TILE = (14, 18, 24), (38, 48, 62)
# One scenario for every page: parked on the apron at Savannah, external power on, engines shut down.
HDG, ELEV, OAT = 10, 50, 18                  # degrees magnetic, feet, Celsius
SEL_SPD, SEL_HDG, SEL_ALT = 200, 96, 5000    # guidance panel, set for a runway 10 departure
QNH, CLOCK = "30.02 IN", "09:12Z"
LEGS = [("CHS", 56, 75.2, "FL180"), ("FLO", 12, 78.4, "FL330"), ("RDU", 28, 112, "FL410"), ("RIC", 30, 113, "FL410"),
        ("SBY", 62, 109, "FL410"), ("DIXIE", 41, 121, "FL240"), ("KTEB", 18, 52.6, "9 FT")]  # to, course, NM, altitude
RWY_TILT = 6                                 # runway 10 on the chart, degrees clockwise from east


def ground_vision(w, h, cx, horizon, ppd, eye=5.0):
    """Synthetic vision from the parking position: apron, taxiway and runway in true perspective."""
    ss = 3
    f, c = ppd * 180 / math.pi, Canvas(w, h)
    t = np.clip((horizon - np.arange(h)[:, None]) / max(horizon, 1), 0, 1) ** 0.75
    c.px[:] = np.array((150, 200, 238)) * (1 - t[..., None]) + np.array((22, 84, 190)) * t[..., None]
    n = int(h - horizon)
    dep = np.maximum((np.arange(n * ss) + 0.5) / ss, 0.02)[:, None]
    d = np.broadcast_to(f * eye / dep, (n * ss, w * 2))
    r = ((np.arange(w * 2) + 0.5) / 2 - cx)[None, :] * d / f
    a, b = math.radians(HDG), math.radians(RWY_TILT)
    E, N = r * math.cos(a) + d * math.sin(a), d * math.cos(a) - r * math.sin(a)
    X, Y = E * math.cos(b) - N * math.sin(b), E * math.sin(b) + N * math.cos(b)  # along runway 10, north of the stand
    lum = _ground(E / 420 + 60, 190 - N / 420)[1].mean(-1, keepdims=True) / 90
    near = _ground(E / 9 + 20, N / 9 + 90)[1].mean(-1, keepdims=True) / 90
    k = np.clip(d / 900, 0, 1)[..., None]
    col = np.array((74, 112, 50)) * (0.55 + 0.45 * (near * (1 - k) + lum * k))

    def put(mask, rgb):
        col[mask] = rgb

    def line(q, half):  # at least a pixel wide at any distance
        return abs(q) < np.maximum(half, 0.45 * d / f)

    put((d > 6200) & (d < 7600 + 500 * np.sin(E / 900)), (44, 84, 140))
    put(d > 21000, (58, 92, 66))
    slab = (np.floor(X / 7.6) * 7 + np.floor(Y / 7.6) * 13) % 5 * 2.2
    apron = (X > -534) & (X < 433) & (Y < 205)
    col[apron] = (np.array((122, 124, 121)) + slab[..., None])[apron]
    put(apron & (d < 95) & ((abs((X % 7.6) - 3.8) > 3.75) | (abs((Y % 7.6) - 3.8) > 3.75)), (82, 84, 84))
    put((abs(X - 21) < 13) & (Y >= 205) & (Y < 548), (84, 88, 92))
    twy = (X > -640) & (X < 2200)
    put((abs(Y - 275) < 13) & twy, (84, 88, 92))
    put(line(abs(Y - 275) - 12, 0.4) & twy, (190, 170, 50))
    put(line(r, 0.13) & (Y < 275), (236, 196, 40))
    put(line(Y - 275, 0.3) & twy, (236, 196, 40))
    for q, rgb in ((18, (225, 60, 40)), (24.5, (235, 235, 235))):  # stand boundary and hold line
        put(apron & line(Y - q, 0.14) & (abs(X) < 22), rgb)
    rw = (abs(Y - 570) < 23) & (X > -690) & (X < 2160)
    put(rw, (52, 54, 58))
    put(rw & line(abs(Y - 570) - 22, 0.9), (238, 238, 238))
    put(rw & line(Y - 570, 0.5) & (X % 60 < 36), (238, 238, 238))
    haze = (1 - np.exp(-d / 16000.0))[..., None] * 0.75
    col = col * (1 - haze) + np.array((140, 178, 205)) * haze
    c.px[h - n:] = col.reshape(n, ss, w, 2, 3).mean((1, 3))
    return c


# ---------------------------------------------------------------- terrain
_N, _CELL = 512, 220.0  # height map size and metres per cell


def _heights():
    rng = np.random.default_rng(400)
    f = np.hypot(np.fft.fftfreq(_N)[:, None], np.fft.fftfreq(_N)[None, :])
    f[0, 0] = 1

    def field(p, lo):
        spec = np.fft.fft2(rng.standard_normal((_N, _N))) * np.maximum(f, lo) ** -p
        spec[0, 0] = 0
        h = np.fft.ifft2(spec).real
        return h / h.std()

    ridges = 1 - np.abs(field(1.9, 0.008)) * 0.75
    h = 760 + 560 * field(2.1, 0.006) + 620 * ridges
    return np.clip(h, 60, 3400)


_H = None


def _ground(px, py, bright=1.0):
    """Height and shaded colour at map positions in cells."""
    global _H
    if _H is None:
        h = _heights()
        gy, gx = np.gradient(h, _CELL)
        sh = np.clip(0.78 + 0.95 * (gx * 0.75 - gy * 0.65), 0.28, 1.45)
        ramp = np.array([(0, 58, 104, 46), (500, 74, 116, 48), (1100, 122, 128, 62), (1700, 138, 108, 64),
                         (2300, 156, 124, 86), (2900, 190, 176, 156), (3400, 235, 235, 235)], float)
        c = np.stack([np.interp(h, ramp[:, 0], ramp[:, k]) for k in (1, 2, 3)], -1) * sh[..., None]
        c[h <= 75] = (30, 70, 120)
        _H = np.dstack([h, c]).astype(np.float32)
    x0, y0 = np.floor(px).astype(int), np.floor(py).astype(int)
    fx, fy = (px - x0)[..., None], (py - y0)[..., None]
    q = lambda i, j: _H[(y0 + j) % _N, (x0 + i) % _N]  # noqa: E731
    v = (q(0, 0) * (1 - fx) + q(1, 0) * fx) * (1 - fy) + (q(0, 1) * (1 - fx) + q(1, 1) * fx) * fy
    return v[..., 0], v[..., 1:] * bright


# ---------------------------------------------------------------- primary flight display
def pfd(name, copilot=False, W=1280, H=960):
    cx, cy, ppd = 560, 400, 25.0
    c = ground_vision(W, H, cx, cy, ppd)
    c.line(0, cy, W, cy, WHITE, 2.5)
    c.clip = (270, 130, 850, 640)
    for a in (-7.5, -5, -2.5, 2.5, 5, 7.5):
        y, n = cy - a * ppd, 58 if a % 5 == 0 else 26
        for dx, col, lw in ((1.5, (20, 30, 40), 5), (0, WHITE, 3)):
            c.line(cx - n + dx, y + dx, cx + n + dx, y + dx, col, lw)
        if a % 5 == 0:
            for s in (-1, 1):
                c.text(cx + s * (n + 26), y + 1.5, f"{abs(a):.0f}", 21, (20, 30, 40), bold=True)
                c.text(cx + s * (n + 26), y, f"{abs(a):.0f}", 21, WHITE)
    c.clip = (0, 0, W, H)
    # bank scale
    R = 268
    c.arc(cx, cy, R, -60, 60, WHITE, 2.5)
    for b in (10, 20, 30, 45, 60):
        for s in (-1, 1):
            t, L = math.radians(b * s), 26 if b in (30, 60) else 14
            c.line(cx + R * math.sin(t), cy - R * math.cos(t), cx + (R + L) * math.sin(t), cy - (R + L) * math.cos(t),
                   WHITE, 3)
    c.poly([(cx, cy - R), (cx - 13, cy - R - 23), (cx + 13, cy - R - 23)], WHITE)
    c.poly([(cx, cy - R + 3), (cx - 13, cy - R + 25), (cx + 13, cy - R + 25)], (15, 20, 28), 0.7, WHITE, 2.5)
    c.rect(cx - 13, cy - R + 29, 26, 7, WHITE)
    for s in (-1, 1):
        c.poly([(cx + s * 92, cy - 5), (cx + s * 178, cy - 5), (cx + s * 178, cy + 5), (cx + s * 102, cy + 5),
                (cx + s * 102, cy + 24), (cx + s * 92, cy + 24)], (8, 8, 8), 1, WHITE, 2.5)
    c.rect(cx - 6, cy - 6, 12, 12, (8, 8, 8), 0, 1, WHITE, 2.5)
    _tape(c, 96, 150, 118, 500, cy, 0, 10, 4.6, 20, "L")
    _tape(c, 912, 150, 132, 500, cy, ELEV, 100, 0.46, 500, "R")
    # speed and altitude captions
    for x, w, y, s, col, sz in ((96, 118, 108, str(SEL_SPD), MAGENTA, 25), (96, 118, 654, "GS 0", GREEN, 22),
                                (912, 132, 108, str(SEL_ALT), MAGENTA, 25), (912, 132, 654, QNH, CYAN, 20)):
        c.rect(x, y, w, 38, (8, 10, 14), 4)
        c.text(x + w / 2, y + 19, s, sz, col, bold=col == MAGENTA)
    c.rect(226, 560, 96, 128, (8, 10, 14), 6, 0.75)
    for i, (a, b) in enumerate((("V1", 118), ("VR", 122), ("V2", 129), ("VF", 178))):
        c.text(236, 578 + i * 31, a, 15, CYAN, "L")
        c.text(314, 578 + i * 31, str(b), 17, WHITE, "R")
    # vertical speed
    c.rect(1052, 190, 66, 420, (12, 16, 22), 10, 0.6)
    for v in range(-3, 4):
        y = cy - v * 62
        c.line(1056, y, 1072, y, WHITE, 3)
        if v:
            c.text(1086, y, str(abs(v)), 18, WHITE)
        if v < 3:
            c.line(1056, y - 31, 1065, y - 31, WHITE, 2)
    c.poly([(1058, cy), (1114, cy - 6), (1114, cy + 6)], GREEN)
    # mode annunciator: departure modes armed, nothing engaged
    c.rect(0, 0, W, 62, (6, 8, 12), 0, 0.92)
    for x, s, col in ((150, "TO", WHITE), (330, "LNAV", WHITE), (520, "TO", WHITE), (700, "VNAV", WHITE),
                      (1010, "AP", GREY),
                      (1130, "AT", GREY)):
        c.text(x, 31, s, 25, col, bold=True)
    for x in (240, 425, 612, 800, 940):
        c.line(x, 10, x, 52, GREY, 2)
    c.poly([(870, 31), (890, 18), (890, 44)] if not copilot else [(890, 31), (870, 18), (870, 44)], GREEN)
    _hsi(c, cx, 965, 232)
    # corner data blocks
    c.rect(18, 742, 250, 200, (10, 14, 20), 8, 0.82, DIM, 2)
    to, crs, nm, _ = LEGS[0]
    for i, (a, b, col) in enumerate((("FMS1", "KSAV", MAGENTA), (to, f"{crs:03d}*", WHITE), (f"{nm} NM", CLOCK, WHITE),
                                     ("GS 0", "TAS ---", GREEN), ("WIND", "---/--", CYAN))):
        c.text(32, 768 + i * 37, a, 16, col, "L")
        c.text(254, 768 + i * 37, b, 16, col, "R")
    c.rect(858, 742, 404, 200, (10, 14, 20), 8, 0.82, DIM, 2)
    for i, (a, b, d) in enumerate((("COM1", "121.900", "119.100"), ("COM2", "123.750", "120.400"),
                                   ("NAV1", "110.300", "113.500"), ("XPDR", "4021", "STBY"),
                                   ("SAT", f"+{OAT}*C", f"ISA+{OAT - 15}"))):
        c.text(876, 768 + i * 37, a, 19, GREY, "L")
        c.text(1068, 768 + i * 37, b, 20, GREEN if i < 4 else WHITE, "C")
        c.text(1246, 768 + i * 37, d, 19, WHITE, "R")
    c.rect(1140, 84, 122, 72, (10, 14, 20), 8, 0.8, DIM, 2)
    c.text(1201, 106, "MIN BARO", 14, GREY)
    c.text(1201, 135, "250", 23, CYAN)
    return c.image(name)


def _tape(c, x, y, w, h, cy, val, step, ppu, lab, side, fs=1.0):
    """Moving scale. side L: airspeed, R: altitude with the ground shown below the field elevation."""
    c.rect(x, y, w, h, (12, 16, 22), 0, 0.58)
    c.clip = (x, y, x + w, y + h)
    edge, s = (x + w, -1) if side == "L" else (x, 1)
    if side == "R":
        c.rect(x, cy, w, h, (112, 78, 30))
        for i in range(int(h / 14) + 10):
            c.line(x, cy + i * 14, x + w, cy + i * 14 - w * 0.6, (190, 150, 40), 2, 0.7)
        c.rect(x, y, w, cy - y, (26, 40, 58))
        c.line(x, cy, x + w, cy, (240, 200, 50), 4)
    for k in range(int(2 * h / ppu / step) + 2):
        v = k * step
        yy = cy - (v - val) * ppu
        c.line(edge, yy, edge + s * (22 if v % lab == 0 else 13), yy, WHITE, 2.5)
        if v % lab == 0 and (side == "L" or abs(yy - cy) > 40 * fs):
            c.text(edge + s * 32, yy, str(v), 20 * fs, WHITE, "R" if side == "L" else "L")
    c.clip = (0, 0, c.w, c.h)
    c.line(edge, y, edge, y + h, WHITE, 2.5)
    a, b = (x - 22 * fs, edge - 14) if side == "L" else (edge + 14, x + w + 8 * fs)
    tip = edge - 2 if side == "L" else edge + 2
    base = b if side == "L" else a
    c.rect(a, cy - 27 * fs, b - a, 54 * fs, (4, 5, 8), 3, 1, WHITE, 2.5)
    c.poly([(base, cy - 11), (tip, cy), (base, cy + 11)], WHITE)
    c.text(b - 14 * fs, cy, str(val), 30 * fs, WHITE, "R", bold=True)


def _hsi(c, x, y, r):
    c.disc(x, y, r + 6, (12, 16, 22), 0.62)
    c.ring(x, y, r, WHITE, 3)
    for a in range(0, 360, 5):
        t = math.radians(a - HDG)
        if math.cos(t) < -0.1:
            continue
        L = 20 if a % 10 == 0 else 11
        s, k = math.sin(t), math.cos(t)
        c.line(x + r * s, y - r * k, x + (r - L) * s, y - (r - L) * k, WHITE, 2.5)
        if a % 30 == 0:
            lab = {0: "N", 90: "E", 180: "S", 270: "W"}.get(a, str(a // 10))
            c.text(x + (r - 38) * s, y - (r - 38) * k, lab, 23, WHITE, rot=a - HDG, bold=lab in "NESW")
    # course needle to the first waypoint
    t = math.radians(LEGS[0][1] - HDG)
    s, k = math.sin(t), math.cos(t)
    at = lambda f, q: (x + f * s + q * k, y - 40 - f * k + q * s)  # noqa: E731, along and across the course
    for d in (-60, -30, 30, 60):
        c.ring(*at(0, d), 4, WHITE, 2)
    n = (r - 34) * 0.9
    c.line(*at(62, 0), *at(n - 18, 0), MAGENTA, 6)
    c.poly([at(n, 0), at(n - 26, -13), at(n - 26, 13)], MAGENTA)
    c.line(*at(-48, 0), *at(48, 0), MAGENTA, 6)
    c.poly([(x, y - 78), (x - 7, y - 52), (x - 40, y - 34), (x - 40, y - 26), (x + 40, y - 26), (x + 40, y - 34),
            (x + 7, y - 52)], WHITE)
    c.rect(x - 47, y - r - 48, 94, 40, (4, 5, 8), 3, 1, WHITE, 2.5)
    c.text(x, y - r - 28, f"{HDG:03d}*", 25, WHITE, bold=True)
    c.poly([(x, y - r + 2), (x - 9, y - r - 9), (x + 9, y - r - 9)], WHITE)


def standby(name, W=640, H=436, nav=False):
    if nav:
        c = Canvas(W, H, (6, 8, 12))
        _hsi(c, W / 2, H + 30, 290)
        to, crs, nm, _ = LEGS[0]
        for x, y, s, z, col, al in ((20, 26, f"CRS {crs:03d}", 20, GREEN, "L"),
                                    (W - 20, 26, f"{nm} NM", 20, MAGENTA, "R"),
                                    (20, 58, "GS 0", 18, WHITE, "L"), (W - 20, 58, "TO " + to, 18, MAGENTA, "R")):
            c.text(x, y, s, z, col, al)
        return c.image(name)
    cx, cy, ppd = W / 2, H / 2, 11.0
    c = Canvas(W, H, (30, 110, 210))
    c.rect(-4, cy, W + 8, H, (120, 76, 34))
    c.line(0, cy, W, cy, WHITE, 3)
    for a in (-15, -10, -5, 5, 10, 15):
        n = 44 if a % 10 == 0 else 24
        c.line(cx - n, cy - a * ppd, cx + n, cy - a * ppd, WHITE, 2.5)
        if a % 10 == 0:
            c.text(cx - n - 20, cy - a * ppd, str(abs(a)), 16, WHITE)
    c.arc(cx, cy, 138, -60, 60, WHITE, 2.5)
    c.poly([(cx, cy - 136), (cx - 9, cy - 120), (cx + 9, cy - 120)], WHITE)
    for s in (-1, 1):
        c.poly([(cx + s * 40, cy - 4), (cx + s * 92, cy - 4), (cx + s * 92, cy + 4), (cx + s * 48, cy + 4),
                (cx + s * 48, cy + 15), (cx + s * 40, cy + 15)], (250, 205, 40))
    c.rect(cx - 4, cy - 4, 8, 8, (250, 205, 40))
    _tape(c, 20, 0, 100, H, cy, 0, 10, 4.0, 20, "L", 0.95)
    _tape(c, W - 142, 0, 130, H, cy, ELEV, 100, 0.4, 500, "R", 0.95)
    c.rect(190, H - 38, W - 380, 32, (6, 8, 12), 4, 0.8)
    c.text(cx, H - 22, QNH, 18, CYAN)
    return c.image(name)


# ---------------------------------------------------------------- map and engine page
def _gauge(c, x, y, r, val, hi, amber, red, digits):
    """Round engine gauge from zero, 225 degrees of scale starting at 8 o'clock."""
    a = lambda v: -120 + 225 * v / hi  # noqa: E731
    c.arc(x, y, r, -120, 105, GREY, 3)
    c.arc(x, y, r, a(hi * 0.12), a(amber), GREEN, 7)
    c.arc(x, y, r, a(amber), a(red), AMBER, 7)
    c.arc(x, y, r, a(red), 105, RED, 7)
    for k in range(0, 11):
        t = math.radians(-120 + 22.5 * k)
        L = 13 if k % 2 == 0 else 8
        c.line(x + (r - 4) * math.sin(t), y - (r - 4) * math.cos(t), x + (r - 4 - L) * math.sin(t),
               y - (r - 4 - L) * math.cos(t), WHITE, 2)
    t = math.radians(a(val))
    c.line(x, y, x + (r - 10) * math.sin(t), y - (r - 10) * math.cos(t), WHITE, 5)
    c.disc(x, y, 6, WHITE)
    c.rect(x - 8, y + r * 0.34, r + 14, 36, (4, 5, 8), 3, 1, WHITE, 2)
    c.text(x + r / 2 - 1, y + r * 0.34 + 18, digits, 23, WHITE, bold=True)


def _engine_column(c, x, W, H):
    c.rect(x, 0, W, H, (7, 9, 13))
    c.line(x, 0, x, H, GREY, 2)
    c.rect(x, 0, W, 40, (26, 34, 46))
    c.text(x + W / 2, 20, "ENGINE / CAS", 18, WHITE)
    m = x + W / 2
    for s in (-1, 1):
        gx = m + s * 100 - 8
        _gauge(c, gx, 146, 72, 0, 110, 97, 101, "0.0")
        _gauge(c, gx, 324, 62, OAT, 950, 830, 880, str(OAT))
    c.text(m - 6, 72, "N1", 19, CYAN, bold=True)
    c.text(m - 6, 256, "TGT", 19, CYAN, bold=True)
    y = 430
    for lab, v in (("N2 %", "0.0"), ("FF PPH", "0"), ("OIL PSI", "0"), ("OIL *C", str(OAT)), ("VIB", ".00")):
        c.text(m, y, lab, 16, CYAN)
        c.text(m - 128, y, v, 22, WHITE)
        c.text(m + 128, y, v, 22, WHITE)
        y += 36
    c.line(x + 14, y - 10, x + W - 14, y - 10, DIM, 2)
    c.text(x + 20, y + 14, "FUEL LB", 16, CYAN, "L")
    c.text(x + W - 20, y + 14, "16 240", 23, GREEN, "R", bold=True)
    for i, s in enumerate(("8 110", "8 130")):
        bx = x + 20 + i * (W - 32) / 2
        c.rect(bx, y + 36, (W - 52) / 2, 24, (4, 5, 8), 2, 1, GREY, 2)
        c.rect(bx + 3, y + 39, (W - 58) / 2 * 0.68, 18, (24, 120, 50))
        c.text(bx + (W - 52) / 4, y + 48, s, 14, WHITE)
    y += 78
    c.line(x + 14, y, x + W - 14, y, DIM, 2)
    for i, (a, b) in enumerate((("FLAPS", "0*"), ("GEAR", "DOWN"), ("STAB", "-2.1"))):
        gx = x + W * (i + 0.5) / 3
        c.text(gx, y + 20, a, 14, CYAN)
        c.text(gx, y + 46, b, 21, GREEN, bold=True)
    y += 74
    c.rect(x + 12, y, W - 24, H - y - 12, (3, 4, 6), 4, 1, DIM, 2)
    for i, (s, col) in enumerate((("PARK BRAKE ON", CYAN), ("EXT POWER ON", CYAN), ("L ENGINE SHUT DOWN", WHITE),
                                  ("R ENGINE SHUT DOWN", WHITE), ("SATCOM CONNECTED", WHITE))):
        c.text(x + 26, y + 26 + i * 32, s, 16, col, "L")


def navigation(name, W=1280, H=960):
    mw = 880
    c = Canvas(W, H, (6, 8, 12))
    yy, xx = np.mgrid[0:H, 0:mw]
    ox, oy, R, rng = 440, 700, 400, 100  # own ship, compass radius in pixels and in nautical miles
    at = lambda brg, nm: (ox + nm * R / rng * math.sin(math.radians(brg - HDG)),  # noqa: E731
                          oy - nm * R / rng * math.cos(math.radians(brg - HDG)))
    # coastal plain and the Atlantic, coastline running north-east 14 NM off the field
    lum = _ground(xx / 7.5 + 60, yy / 7.5 + 190)[1].mean(-1, keepdims=True)
    fine = _ground(xx / 2.6 + 260, yy / 2.6 + 20)[0]
    t = math.radians(52 - HDG)
    kx, ky = at(142, 14)
    sea = (xx - kx) * math.cos(t) + (yy - ky) * math.sin(t) + (fine - 900) * 0.022
    c.px[:, :mw] = np.where(sea[..., None] > 0, np.array((9, 26, 50)) + np.clip(sea[..., None] * 0.02, 0, 8),
                            np.array((18, 42, 20)) * (0.45 + lum / 110))
    c.px[:, :mw][abs(sea) < 1.6] = (70, 120, 160)
    c.clip = (0, 0, mw, H)
    n = np.zeros((H, mw), np.float32)
    for i, (a, b, r) in enumerate(((800, 566, 44), (836, 618, 36), (768, 610, 30))):
        n += np.exp(-(((xx - a) * (1 + 0.12 * math.sin(i))) ** 2 + (yy - b) ** 2) / r ** 2)
    n += 0.16 * np.sin(xx / 13.0) * np.sin(yy / 11.0 + xx / 29.0)
    for lim, k in ((0.5, (24, 130, 44)), (0.98, (205, 190, 40))):
        c.px[:, :mw][n > lim] = k
    # rivers, state line, controlled airspace
    c.lines([(0, 520), (120, 560), (230, 640), (340, 660), (430, 706), (478, 742)], (60, 105, 160), 3)
    c.lines([(120, 70), (200, 300), (290, 470), (380, 610), (470, 700)], (150, 150, 150), 2, dash=(18, 8))
    for r in (20, 40):
        c.ring(ox, oy, r + 34, (90, 130, 235), 2)
    c.ring(ox, oy, R / 2, (190, 196, 204), 2)
    c.text(ox - R / 2 * 0.72 - 24, oy - R / 2 * 0.72 - 8, str(rng // 2), 20, WHITE)
    c.arc(ox, oy, R, -72, 72, WHITE, 3)
    for a in range(0, 360, 5):
        t = (a - HDG + 180) % 360 - 180
        if abs(t) > 71:
            continue
        s, k, L = math.sin(math.radians(t)), math.cos(math.radians(t)), 20 if a % 10 == 0 else 11
        c.line(ox + R * s, oy - R * k, ox + (R + L) * s, oy - (R + L) * k, WHITE, 2.5)
        if a % 30 == 0:
            c.text(ox + (R + 40) * s, oy - (R + 40) * k, {270: "W", 0: "N", 90: "E"}.get(a, str(a // 10)), 24, WHITE,
                   rot=t)
    # planned route from the field
    pts = [(ox, oy)]
    for _, crs, nm, _ in LEGS[:3]:
        d = at(crs, nm)
        pts.append((pts[-1][0] + d[0] - ox, pts[-1][1] + d[1] - oy))
    c.lines(pts, (40, 0, 40), 9)
    c.lines(pts[1:], WHITE, 4)
    c.line(*pts[0], *pts[1], MAGENTA, 5)
    for (x, y), (s, _, _, alt) in zip(pts[1:], LEGS):
        k = MAGENTA if s == LEGS[0][0] else WHITE
        c.poly([(x, y - 15), (x + 4, y - 4), (x + 15, y), (x + 4, y + 4), (x, y + 15), (x - 4, y + 4), (x - 15, y),
                (x - 4, y - 4)], k, 1, (10, 10, 10), 1.5)
        c.text(x + 24, y - 8, s, 20, k, "L", bold=True)
        c.text(x + 24, y + 16, alt, 15, GREEN, "L")
    for brg, nm, s in ((82, 26, "KHXD"), (318, 88, "KAGS"), (346, 116, "KCAE"), (272, 58, "KVDI")):
        x, y = at(brg, nm)
        c.ring(x, y, 9, CYAN, 3)
        for u, v in ((0, 1), (1, 0), (0, -1), (-1, 0)):
            c.line(x + 9 * u, y + 9 * v, x + 16 * u, y + 16 * v, CYAN, 3)
        c.text(x + 22, y + 2, s, 17, CYAN, "L")
    c.text(ox - 84, oy + 14, "KSAV", 17, CYAN, "R")
    c.poly([(ox, oy - 34), (ox + 7, oy - 12), (ox + 34, oy + 8), (ox + 34, oy + 15), (ox + 7, oy + 8),
            (ox + 5, oy + 24),
            (ox + 14, oy + 32), (ox - 14, oy + 32), (ox - 5, oy + 24), (ox - 7, oy + 8), (ox - 34, oy + 15),
            (ox - 34, oy + 8), (ox - 7, oy - 12)], WHITE, 1, (0, 0, 0), 1.5)
    c.rect(ox - 48, oy - R - 72, 96, 40, (4, 5, 8), 3, 1, WHITE, 2.5)
    c.text(ox, oy - R - 52, f"{HDG:03d}*", 25, WHITE, bold=True)
    # frames and tabs
    c.rect(0, 0, mw, 40, (26, 34, 46))
    for i, s in enumerate(("MAP", "PLAN", "VSD", "TRAFFIC", "WX", "TERRAIN")):
        c.rect(8 + i * 145, 4, 138, 34, (52, 92, 140) if i == 0 else (38, 48, 62), 5)
        c.text(77 + i * 145, 21, s, 16, WHITE)
    c.rect(14, 56, 230, 106, (6, 8, 12), 6, 0.85, DIM, 2)
    for i, (s, k) in enumerate((("GS 0  TAS ---", GREEN), ("WIND ---/--", CYAN), (f"RNG {rng} NM", WHITE))):
        c.text(26, 78 + i * 31, s, 16, k, "L")
    c.rect(mw - 222, 712, 208, 106, (6, 8, 12), 6, 0.85, DIM, 2)
    for i, (s, k) in enumerate(((f"TO {LEGS[0][0]}", MAGENTA), (f"{LEGS[0][2]} NM", WHITE), ("ETE --+--", WHITE))):
        c.text(mw - 210, 734 + i * 31, s, 16, k, "L")
    # vertical situation strip: planned climb from the field
    c.rect(0, 830, mw, 130, (5, 7, 11))
    c.line(0, 830, mw, 830, GREY, 2)
    q = _ground(np.linspace(118, 152, mw), np.linspace(282, 230, mw))[0]
    c.px[:, :mw][yy > 938 - q / 400] = (96, 80, 44)
    c.lines([(70, 928), (240, 894), (430, 866), (640, 850), (mw, 850)], MAGENTA, 4)
    c.poly([(70, 928), (48, 918), (48, 938)], WHITE)
    for x, s in ((240, "CHS"), (430, "FLO"), (700, "RDU")):
        c.line(x, 846, x, 936, (110, 110, 120), 1.5)
        c.text(x + 6, 922, s, 13, WHITE, "L")
    c.clip = (0, 0, W, H)
    _engine_column(c, mw, W - mw, H)
    return c.image(name)


# ---------------------------------------------------------------- airport chart and synoptic
def _rot(cx, cy, w, h, deg):
    a, s, k = math.radians(deg), w / 2, h / 2
    return [(cx + x * math.cos(a) - y * math.sin(a), cy + x * math.sin(a) + y * math.cos(a))
            for x, y in ((-s, -k), (s, -k), (s, k), (-s, k))]


def _chart(c, x, W, H):
    ink, tx, bld = (10, 11, 14), (126, 132, 138), (62, 66, 72)
    c.rect(x, 0, W, H, (172, 174, 168))
    c.rect(x + 12, 50, W - 24, H - 62, None, 0, 1, ink, 2.5)
    c.rect(x, 0, W, 40, (26, 34, 46))
    c.text(x + 18, 20, "CHARTS", 17, WHITE, "L")
    c.text(x + W - 18, 20, "KSAV 10-9", 17, CYAN, "R")
    c.text(x + 28, 78, "SAVANNAH / HILTON HEAD INTL", 19, ink, "L", bold=True)
    c.text(x + 28, 106, f"AIRPORT DIAGRAM   ELEV {ELEV} FT", 15, ink, "L")
    c.line(x + 12, 124, x + W - 12, 124, ink, 2)
    for i, (a, b) in enumerate((("ATIS", "123.75"), ("GND", "121.9"), ("TWR", "119.1"), ("DEP", "120.4"))):
        gx = x + 12 + (W - 24) * (i + 0.5) / 4
        c.text(gx, 140, a, 13, ink)
        c.text(gx, 162, b, 16, ink, bold=True)
    c.line(x + 12, 178, x + W - 12, 178, ink, 2)
    # laid out along runway 10-28: a towards the east end, b to the south
    mx, my, A, B = x + W / 2, 490, RWY_TILT, 13
    ca, sa = math.cos(math.radians(A)), math.sin(math.radians(A))
    at = lambda a, b: (mx + a * ca - b * sa, my + a * sa + b * ca)  # noqa: E731
    box = lambda a, b, w, h, t=0: _rot(*at(a, b), w, h, A + t)  # noqa: E731
    for p in (box(6, 58, 540, 17), box(-256, 29, 15, 60), box(-150, 29, 15, 60), box(190, 29, 15, 60),
              box(268, 29, 15, 60),
              box(-141, 80, 13, 50), box(150, 80, 13, 50), box(92, -30, 17, 480, B - A), box(70, 200, 70, 15, B - A),
              box(66, -226, 70, 15, B - A)):
        c.poly(p, tx)
    c.poly([at(-250, 74), at(-60, 74), at(-60, 176), at(-250, 176)], tx)
    c.poly([at(112, 74), at(268, 74), at(268, 184), at(112, 184)], tx)
    for p in (box(192, 158, 120, 34), box(240, 118, 34, 50), box(-206, 160, 72, 28), box(-108, 160, 76, 28),
              box(-232, 112, 24, 44)):
        c.poly(p, bld)
    r1, r2 = box(0, 0, 560, 24), box(24, -6, 24, 470, B - A)
    for p in (r2, r1):
        c.poly(p, ink)
    mid = lambda p, i, j: ((p[i][0] + p[j][0]) / 2, (p[i][1] + p[j][1]) / 2)  # noqa: E731
    c.lines([mid(r1, 0, 3), mid(r1, 1, 2)], (230, 230, 230), 2, dash=(16, 10))
    c.lines([mid(r2, 0, 1), mid(r2, 2, 3)], (230, 230, 230), 2, dash=(16, 10))
    for a, b, s, t, z in ((-262, -30, "10", A, 21), (262, -30, "28", A, 21), (-34, 214, "1", B, 21),
                          (24, -254, "19", B, 21),
                          (-130, -24, "9351 X 150", A, 14), (12, -130, "7002 X 150", B - 90, 14)):
        c.text(*at(a, b), s, z, ink, bold=z == 21, rot=t)
    for a, b, s in ((-60, 58, "A"), (62, 58, "A3"), (-228, 30, "B"), (100, -96, "C"), (190, 34, "E")):
        px, py = at(a, b)
        c.rect(px - 13, py - 11, 26, 22, (250, 215, 60), 3, 1, ink, 1.5)
        c.text(px, py, s, 12, ink, bold=True)
    c.text(*at(192, 158), "TERMINAL", 12, WHITE, rot=A)
    c.text(*at(-108, 160), "HANGARS", 11, WHITE, rot=A)
    # planned taxi route and own ship on the apron
    c.lines([at(-145, 106), at(-141, 58), at(-256, 58), at(-256, 8)], MAGENTA, 5)
    px, py = at(-145, 112)
    h = math.radians(HDG)
    p = [(0, -15), (4, -4), (16, 5), (4, 5), (0, 15), (-4, 5), (-16, 5), (-4, -4)]
    c.poly([(px + a * math.cos(h) - b * math.sin(h), py + a * math.sin(h) + b * math.cos(h)) for a, b in p],
           (200, 0, 200), 1, WHITE, 1.5)
    c.line(x + 50, 250, x + 50, 204, ink, 3)
    c.poly([(x + 50, 192), (x + 42, 212), (x + 58, 212)], ink)
    c.text(x + 50, 266, "N", 16, ink, bold=True)
    for k in range(5):
        c.line(x + 12, 260 + k * 130, x + 24, 260 + k * 130, ink, 2)
        c.line(x + W - 24, 260 + k * 130, x + W - 12, 260 + k * 130, ink, 2)
        c.line(x + 80 + k * 120, H - 24, x + 80 + k * 120, H - 12, ink, 2)
    c.line(x + 12, 800, x + W - 12, 800, ink, 2)
    for i, s in enumerate(("RWY 10-28  HIRL  CL  TDZ   PCN 84", "RWY 01-19  HIRL   PCN 62",
                           "TAKEOFF MIN  RVR 6   ALT MIN 600-2",
                           "HOT SPOTS  HS1  HS2")):
        c.text(x + 28, 824 + i * 29, s, 14, ink, "L")


def _synoptic(c, x, W, H):
    c.rect(x, 0, W, H, (7, 9, 13))
    c.line(x, 0, x, H, GREY, 2)
    c.rect(x, 0, W, 40, (26, 34, 46))
    for i, s in enumerate(("FUEL", "ELEC", "HYD", "ECS", "DOORS")):
        c.rect(x + 6 + i * (W - 8) / 5, 4, (W - 8) / 5 - 6, 34, (52, 92, 140) if i == 0 else (38, 48, 62), 5)
        c.text(x + 2 + (i + 0.5) * (W - 8) / 5, 21, s, 15, WHITE)
    m = x + W / 2
    # aircraft planform
    half = [(0, 66), (18, 90), (30, 140), (34, 220), (36, 330), (292, 520), (296, 566), (150, 520), (38, 500),
            (34, 640),
            (86, 640), (88, 760), (34, 770), (24, 830), (118, 890), (116, 916), (0, 900)]
    out = [(m + a, b) for a, b in half] + [(m - a, b) for a, b in reversed(half[1:-1])]
    c.poly(out, (24, 30, 39), 1, (98, 110, 124), 3)
    for s, q in ((-1, "8110"), (1, "8130")):
        t = [(m + s * 46, 356), (m + s * 252, 510), (m + s * 200, 516), (m + s * 46, 486)]
        c.poly(t, (18, 92, 44), 1, GREEN, 2.5)
        c.text(m + s * 98, 452, q, 21, WHITE, bold=True)
        c.text(m + s * 98, 478, "LB", 13, WHITE)
        # feed line with both pumps off, engine shut down
        c.lines([(m + s * 60, 486), (m + s * 60, 590), (m + s * 128, 590), (m + s * 128, 650)], GREY, 5)
        px = m + s * 60
        for yy in (530, 566):
            c.ring(px, yy, 15, WHITE, 4)
            c.disc(px, yy, 13, (7, 9, 13))
            c.line(px - 12, yy, px + 12, yy, WHITE, 4)
        c.rect(m + s * 128 - 42, 650, 84, 118, (30, 38, 48), 16, 1, GREY, 3)
        c.text(m + s * 128, 690, "ENG " + ("L" if s < 0 else "R"), 14, WHITE)
        c.text(m + s * 128, 716, "0", 18, WHITE)
        c.text(m + s * 128, 740, "PPH", 12, CYAN)
        c.text(m + s * 232, 600, f"+{OAT}*C", 17, GREEN)
        c.text(m + s * 232, 624, "TANK", 13, CYAN)
    c.line(m - 60, 612, m + 60, 612, GREY, 5)
    c.ring(m, 612, 15, WHITE, 4)
    c.disc(m, 612, 13, (7, 9, 13))
    c.line(m, 600, m, 624, WHITE, 4)
    c.text(m, 584, "XFLOW", 13, CYAN)
    c.lines([(m, 780), (m, 846)], GREY, 5)
    c.rect(m - 26, 806, 52, 34, (30, 38, 48), 6, 1, GREY, 2.5)
    c.text(m, 823, "APU", 14, GREY)
    for bx, a, b, d in ((x + 18, "TOTAL LB", "16 240", "USED 0"), (x + W - 194, "TRIP FUEL", "4 850", "RSV 2 000")):
        c.rect(bx, 60, 176, 104, (4, 5, 8), 6, 1, DIM, 2)
        c.text(bx + 14, 82, a, 14, CYAN, "L")
        c.text(bx + 162, 112, b, 26, GREEN, "R", bold=True)
        c.text(bx + 162, 146, d, 14, WHITE, "R")


def chart_systems(name, W=1280, H=960):
    c = Canvas(W, H)
    _chart(c, 0, 640, H)
    _synoptic(c, 640, 640, H)
    return c.image(name)


# ---------------------------------------------------------------- touch controllers
def _icon(c, k, x, y, s, col=WHITE):
    """Small line icons, s is the half size."""
    w = max(2.0, s * 0.13)
    P = lambda *q: [(x + a * s, y + b * s) for a, b in q]  # noqa: E731
    if k == "plane":
        c.poly(P((0, -1), (.17, -.4), (1, .2), (1, .42), (.17, .2), (.13, .66), (.4, .88), (.4, 1), (0, .9), (-.4, 1),
                 (-.4, .88), (-.13, .66), (-.17, .2), (-1, .42), (-1, .2), (-.17, -.4)), col)
    elif k == "radio":
        for r in (0.35, 0.65, 0.95):
            c.arc(x, y + s * 0.45, r * s, -48, 48, col, w)
        c.disc(x, y + s * 0.45, s * 0.14, col)
        c.line(x, y + s * 0.45, x, y + s, col, w)
    elif k == "map":
        c.lines(P((-1, -.6), (-.33, -.9), (.33, -.6), (1, -.9), (1, .6), (.33, .9), (-.33, .6), (-1, .9)), col, w, True)
        c.lines(P((-.33, -.9), (-.33, .6)), col, w)
        c.lines(P((.33, -.6), (.33, .9)), col, w)
    elif k == "chart":
        c.rect(x - .7 * s, y - .95 * s, 1.4 * s, 1.9 * s, None, 3, 1, col, w)
        for i in range(4):
            c.lines(P((-.4, -.5 + i * .33), (.4 if i % 2 == 0 else .15, -.5 + i * .33)), col, w)
    elif k == "check":
        c.rect(x - .85 * s, y - .85 * s, 1.7 * s, 1.7 * s, None, 4, 1, col, w)
        c.lines(P((-.45, 0), (-.1, .4), (.5, -.4)), GREEN, w * 1.5)
    elif k == "sun":
        c.ring(x, y, .42 * s, col, w)
        for i in range(8):
            a = math.radians(45 * i)
            c.lines(P((.62 * math.cos(a), .62 * math.sin(a)), (.95 * math.cos(a), .95 * math.sin(a))), col, w)
    elif k == "fuel":
        c.poly(P((0, -1), (.6, .1), (.62, .5), (.3, .9), (-.3, .9), (-.62, .5), (-.6, .1)), (24, 30, 39), 0, col, w)
        c.lines(P((-.55, .3), (.55, .3)), GREEN, w)
    elif k == "elec":
        c.poly(P((.2, -1), (-.55, .15), (-.05, .15), (-.25, 1), (.55, -.25), (.05, -.25)), (250, 205, 50))
    elif k == "gear":
        c.ring(x, y, .5 * s, col, w * 1.6)
        for i in range(8):
            a = math.radians(45 * i)
            c.line(x + .6 * s * math.cos(a), y + .6 * s * math.sin(a), x + .92 * s * math.cos(a),
                   y + .92 * s * math.sin(a), col, w * 2)
    elif k == "temp":
        c.rect(x - .2 * s, y - .95 * s, .4 * s, 1.3 * s, None, .2 * s, 1, col, w)
        c.disc(x, y + .55 * s, .36 * s, RED)
        c.line(x, y - .4 * s, x, y + .5 * s, RED, w * 1.4)
    elif k == "wx":
        for a, b, r in ((-.45, .1, .42), (.05, -.2, .52), (.5, .15, .38)):
            c.disc(x + a * s, y + b * s, r * s, col)
        for a in (-.5, 0, .5):
            c.lines(P((a, .65), (a - .15, 1)), CYAN, w)
    elif k == "cam":
        c.rect(x - .9 * s, y - .5 * s, 1.25 * s, s, None, 4, 1, col, w)
        c.poly(P((.42, -.1), (.95, -.45), (.95, .45), (.42, .1)), col)
    elif k == "traffic":
        c.poly(P((0, -.9), (.6, 0), (0, .9), (-.6, 0)), CYAN)
        c.ring(x, y, .97 * s, col, w)
    elif k == "door":
        c.rect(x - .55 * s, y - .95 * s, 1.1 * s, 1.9 * s, None, .3 * s, 1, col, w)
        c.disc(x + .25 * s, y, .1 * s, GREEN)
    elif k == "msg":
        c.rect(x - .95 * s, y - .65 * s, 1.9 * s, 1.3 * s, None, 4, 1, col, w)
        c.lines(P((-.9, -.55), (0, .15), (.9, -.55)), col, w)
    else:  # panel
        c.rect(x - .95 * s, y - .7 * s, 1.9 * s, 1.4 * s, None, 4, 1, col, w)
        c.line(x, y - .7 * s, x, y + .7 * s, col, w)
        c.line(x, y, x + .95 * s, y, col, w)


def _tc_frame(c, title, W, H):
    for i in range(H):
        c.px[i] = np.array((13, 17, 24)) * (1.35 - 0.6 * i / H)
    c.rect(0, 0, W, 78, (24, 32, 44))
    c.text(24, 40, title, 27, WHITE, "L", bold=True)
    c.text(W - 24, 40, CLOCK, 21, GREEN, "R")
    c.rect(0, H - 88, W, 88, (24, 32, 44))
    for i, s in enumerate(("BACK", "HOME", "FULL", "CLR")):
        w = (W - 20) / 4
        c.rect(14 + i * w, H - 76, w - 8, 64, (52, 92, 140) if i == 1 else TILE, 10, 1, (82, 98, 118), 2)
        c.text(10 + (i + .5) * w, H - 43, s, 19, WHITE)


def tc_home(name, items, title="HOME", active=0, W=600, H=1000):
    c = Canvas(W, H)
    _tc_frame(c, title, W, H)
    rows = len(items) // 3
    w, h = (W - 28) / 3, (H - 88 - 78 - 20) / rows
    for i, (k, s) in enumerate(items):
        x, y = 14 + (i % 3) * w, 88 + (i // 3) * h
        c.rect(x + 5, y + 5, w - 10, h - 10, (52, 92, 140) if i == active else TILE, 14, 1, (88, 104, 126), 2.5)
        c.rect(x + 9, y + 9, w - 18, h * 0.32, (255, 255, 255), 11, 0.05)
        _icon(c, k, x + w / 2, y + h * 0.42, min(h * 0.22, 38))
        c.text(x + w / 2, y + h * 0.80, s, 17, WHITE)
    return c.image(name)


def tc_radio(name, W=600, H=1000):
    c = Canvas(W, H)
    _tc_frame(c, "RADIOS", W, H)
    for i, (a, act, sby, on) in enumerate((("COM1", "121.900", "119.100", 1), ("COM2", "123.750", "120.400", 0),
                                           ("COM3", "DATA", "131.550", 0), ("XPDR", "4021", "STBY", 0))):
        y = 92 + i * 128
        c.rect(14, y, W - 28, 118, (30, 44, 62) if on else (26, 34, 45), 12, 1, GREEN if on else (82, 98, 118), 2.5)
        c.text(32, y + 28, a, 20, CYAN, "L", bold=True)
        c.text(32, y + 80, act, 40, GREEN, "L", bold=True)
        c.rect(336, y + 14, 236, 90, TILE, 10, 1, (82, 98, 118), 2)
        c.text(454, y + 36, "STBY" if i < 3 else "MODE", 15, GREY)
        c.text(454, y + 72, sby, 29, WHITE)
        c.poly([(296, y + 56), (312, y + 44), (312, y + 68)], WHITE)
        c.poly([(328, y + 56), (312, y + 44), (312, y + 68)], WHITE)
    keys = "123456789.0"
    for i in range(12):
        x, y = 14 + (i % 3) * 191, 612 + (i // 3) * 73
        c.rect(x + 3, y + 3, 184, 67, (62, 76, 96) if i < 11 else (36, 110, 60), 10, 1, (100, 116, 138), 2)
        c.text(x + 95, y + 37, keys[i] if i < 11 else "ENT", 30 if i < 11 else 23, WHITE, bold=True)
    return c.image(name)


def tc_flightplan(name, W=600, H=1000):
    c = Canvas(W, H)
    _tc_frame(c, "FLIGHT PLAN", W, H)
    c.rect(14, 90, W - 28, 66, (30, 40, 54), 10, 1, (82, 98, 118), 2)
    c.text(30, 123, "KSAV", 27, GREEN, "L", bold=True)
    c.poly([(262, 110), (290, 123), (262, 136)], WHITE)
    c.line(170, 123, 262, 123, WHITE, 4)
    c.text(W - 30, 123, LEGS[-1][0], 27, GREEN, "R", bold=True)
    for x, s in ((40, "FIX"), (236, "CRS"), (346, "DIST"), (470, "ALT")):
        c.text(x, 180, s, 16, CYAN, "L")
    for i, (fix, crs, nm, alt) in enumerate(LEGS):
        y = 200 + i * 76
        c.rect(14, y, W - 28, 70, (70, 26, 74) if i == 0 else (28, 36, 48), 8, 1, MAGENTA if i == 0 else (62, 76, 94),
               2)
        k = MAGENTA if i == 0 else WHITE
        for x, s, sz, q in ((34, fix, 26, k), (232, f"{crs:03d}*", 21, GREEN), (344, str(nm), 21, GREEN),
                            (466, alt, 21, CYAN)):
            c.text(x, y + 36, s, sz, q, "L", bold=x == 34)
    for i, s in enumerate(("DIRECT TO", "PROC", "ACTIVATE")):
        c.rect(14 + i * 191, 746, 184, 74, (36, 110, 60) if i == 2 else (62, 76, 96), 10, 1, (100, 116, 138), 2)
        c.text(106 + i * 191, 783, s, 20, WHITE, bold=True)
    c.text(24, 862, f"DIST {sum(q[2] for q in LEGS):.0f} NM", 22, GREEN, "L")
    c.text(W - 24, 862, "ETE 01+34", 22, GREEN, "R")
    return c.image(name)


# ---------------------------------------------------------------- overhead and glareshield
def overhead_main(name, W=1200, H=750):
    """Electrical page: external power feeds both buses, generators off."""
    c = Canvas(W, H, (8, 11, 16))
    c.rect(0, 0, W, 58, (24, 32, 44))
    for i, s in enumerate(("ELECTRICAL", "BLEED AIR", "FUEL", "HYDRAULIC", "PRESS", "LIGHTS")):
        c.rect(8 + i * 198, 6, 190, 48, (52, 92, 140) if i == 0 else TILE, 8, 1, (82, 98, 118), 2)
        c.text(103 + i * 198, 31, s, 18, WHITE)
    for x, s, v in ((150, "L GEN", "OFF"), (450, "APU GEN", "OFF"), (750, "EXT PWR", "ON 115V"),
                    (1050, "R GEN", "OFF")):
        on = v != "OFF"
        k = GREEN if on else GREY
        c.lines([(x, 190), (x, 300)], k, 7)
        c.rect(x - 100, 88, 200, 104, (22, 58, 36) if on else TILE, 14, 1, k, 3.5)
        c.text(x, 122, s, 23, WHITE, bold=True)
        c.text(x, 160, v, 21, k)
        c.ring(x, 246, 22, k, 4)
        c.disc(x, 246, 19, (8, 11, 16))
        c.line(*((x, 228, x, 264) if on else (x - 18, 246, x + 18, 246)), k, 5)
    c.line(540, 324, 660, 324, GREEN, 7)
    c.text(600, 300, "TIE", 15, GREEN)
    for x0, x1, s in ((60, 540, "L MAIN AC"), (660, 1140, "R MAIN AC")):
        c.rect(x0, 300, x1 - x0, 48, (22, 58, 36), 8, 1, GREEN, 3.5)
        c.text((x0 + x1) / 2, 325, s, 22, WHITE, bold=True)
    for x, s in ((180, "L TRU"), (420, "ESS TRU"), (780, "AUX TRU"), (1020, "R TRU")):
        c.line(x, 348, x, 500, GREEN, 7)
        c.rect(x - 78, 384, 156, 70, TILE, 10, 1, GREEN, 3)
        c.text(x, 406, s, 18, WHITE)
        c.text(x, 434, "28.2V 41A", 17, GREEN)
    for x0, x1, s in ((60, 300, "L MAIN DC"), (330, 870, "ESSENTIAL DC"), (900, 1140, "R MAIN DC")):
        c.rect(x0, 500, x1 - x0, 46, (22, 58, 36), 8, 1, GREEN, 3.5)
        c.text((x0 + x1) / 2, 524, s, 20, WHITE, bold=True)
    for x, s in ((450, "L BATT"), (750, "R BATT")):
        c.line(x, 546, x, 604, GREEN, 7)
        c.rect(x - 92, 604, 184, 66, TILE, 10, 1, GREEN, 3)
        c.text(x, 625, s, 18, WHITE)
        c.text(x, 652, "27.8V +2A", 17, GREEN)
    for x, s, on in ((170, "EMER PWR OFF", 0), (1030, "GALLEY PWR ON", 1)):
        c.rect(x - 130, 604, 260, 66, (52, 92, 140) if on else TILE, 12, 1, (110, 140, 180), 2.5)
        c.text(x, 638, s, 19, WHITE)
    c.rect(0, H - 52, W, 52, (24, 32, 44))
    c.text(24, H - 26, "EXTERNAL POWER ON", 20, GREEN, "L")
    c.text(W - 24, H - 26, "PAGE 1/3", 18, CYAN, "R")
    return c.image(name)


def overhead_small(name, title, items, W=960, H=600):
    """items: (label, state, on)."""
    c = Canvas(W, H, (8, 11, 16))
    c.rect(0, 0, W, 66, (24, 32, 44))
    c.text(26, 34, title, 28, WHITE, "L", bold=True)
    c.text(W - 26, 34, "ON GROUND", 22, CYAN, "R")
    w, h = (W - 16) / 4, (H - 80) / (len(items) // 4)
    for i, (a, b, on) in enumerate(items):
        x, y = 8 + (i % 4) * w, 73 + (i // 4) * h
        c.rect(x + 4, y + 4, w - 8, h - 8, (26, 62, 40) if on else TILE, 10, 1, GREEN if on else (82, 98, 118), 2.5)
        c.text(x + w / 2, y + h * 0.32, a, 20, WHITE)
        c.text(x + w / 2, y + h * 0.66, b, 28, GREEN if on else WHITE, bold=True)
    return c.image(name)


def windows(name, values, W=1024, H=96):
    """Row of guidance panel read-outs, equal width."""
    c = Canvas(W, H, (3, 4, 6))
    for i, (s, k) in enumerate(values):
        c.text((i + 0.5) * W / len(values), H / 2, s, 46, k, bold=True)
    return c.image(name)


HOME_FLIGHT = [("plane", "FLIGHT"), ("map", "MAP"), ("chart", "CHARTS"), ("radio", "RADIOS"), ("wx", "WEATHER"),
               ("traffic", "TRAFFIC"), ("check", "CHECKLIST"), ("msg", "DATALINK"), ("cam", "CAMERAS"),
               ("fuel", "PERF"),
               ("panel", "DISPLAYS"), ("gear", "SETUP")]
HOME_SYSTEMS = [("panel", "SYNOPTIC"), ("elec", "ELEC"), ("fuel", "FUEL"), ("temp", "ECS"), ("sun", "LIGHTS"),
                ("door", "DOORS"), ("gear", "HYD"), ("check", "TESTS"), ("cam", "HUD / EVS"), ("wx", "ANTI-ICE"),
                ("msg", "CABIN"), ("radio", "AUDIO")]
OVHD_FUEL = [("L BOOST 1", "OFF", 0), ("L BOOST 2", "OFF", 0), ("R BOOST 1", "OFF", 0), ("R BOOST 2", "OFF", 0),
             ("XFLOW", "SHUT", 0), ("INTERTANK", "SHUT", 0), ("HEAT RTN L", "OFF", 0), ("HEAT RTN R", "OFF", 0),
             ("APU FEED", "OFF", 0), ("REFUEL", "OFF", 0), ("BALANCE", "AUTO", 1), ("QTY TEST", "TEST", 0)]
OVHD_AIR = [("L PACK", "OFF", 0), ("R PACK", "OFF", 0), ("ISOLATION", "SHUT", 0), ("RAM AIR", "OFF", 0),
            ("CKPT", "20*C", 1), ("FWD CAB", "20*C", 1), ("AFT CAB", "20*C", 1), ("BAGGAGE", "18*C", 1),
            ("CAB ALT", "50", 1), ("DIFF PSI", "0.0", 1), ("LDG ELEV", "9", 1), ("OUTFLOW", "OPEN", 1)]
