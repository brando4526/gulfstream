"""Cabin interior shell: linings, windows, valances, ceiling, floor, bulkheads and lamps.

Monuments (closets, galley, lavatory, baggage) live in cabin_monuments.py; loose furniture in furniture.py.
"""
import math

import bpy
import numpy as np
from mathutils import Matrix, Vector

import g4lib as g
import materials as M
import params as P
from parts import cabin_monuments as K
from parts.cabin_monuments import (FZ, area, box, circle, cm, downlight_hole, frame, label, oak, place, plate, prism, rect,
                                   touch_panel, vy, vz, yl, zl)

L, F = P.LINER, P.FUS

# zone limits
T_CKPT = 0.05                               # cockpit partition thickness
XB = [(P.CABIN_X0, P.CABIN_X0 + T_CKPT), tuple(P.cx(d) for d in P.BULKHEAD_FWD), tuple(P.cx(d) for d in P.BULKHEAD_AFT),
      (P.CABIN_X1, P.CABIN_X1 + 0.04)]
FWD = (XB[0][1], XB[1][0])
MAIN = (XB[1][1], XB[2][0])
LAV = (XB[2][1], XB[3][0])
BAG = (XB[3][1], P.BAGGAGE_X1)
HEAD_CKPT = (0.962, 1.055)                  # doorway head: height at the sides and at the crown
HEAD_CABIN = (1.000, 1.028)                 # flatter, so that the sliding panels still fit under the liner when open
HEAD_REAR = (1.020, 1.055)
WIN_SEG = 96                                # shared by the wall openings and the reveals
OPEN_HW, OPEN_Z = 0.405, (0.585, 0.240, -0.040)  # window recess in the lining: half width; top, widest point, bottom

# valance section, starboard (y, z): lower lip and upper edge of the visible face
V0, V1 = Vector((0.930, 0.600)), Vector((0.690, 0.875))
VW = (V1 - V0).length                       # 0.365 m
VD = (V1 - V0).normalized()                 # up the slope
VN = Vector((-VD.y, VD.x))                  # towards the cabin
Y_SEAM = 0.80                               # sidewall and ceiling meet here, hidden behind the valance


# ---------------------------------------------------------------- linings
def _steps(a, b, step):
    return np.linspace(a, b, max(2, int(math.ceil((b - a) / step)) + 1))


def _ceiling_band(x0, x1, y):
    """Region of a shell inside +-y that is painted as ceiling."""
    xs = _steps(x0 - .01, x1 + .01, .1)
    return [(float(x), -vy(x, y)) for x in xs] + [(float(x), vy(x, y)) for x in xs[::-1]]


def _shell(name, x0, x1, v0, v1, coll, mat, holes=(), regions=()):
    """Lining skin facing the cabin, plus its back 9 mm outboard so cutaways show a solid panel."""
    keep = lambda u, v: v0 <= v <= v1 and x0 <= u <= x1  # noqa: E731
    g.patch(name, L, _steps(x0, x1, .10), _steps(v0, v1, .07), coll, mat, holes=holes, regions=regions, flip=True,
            keep=keep)
    g.patch(name + "_back", L, _steps(x0, x1, .2), _steps(v0, v1, .1), coll, cm("bag_lining"), holes=holes, off=.009, keep=keep)


def _shell_to_floor(name, x0, x1, z, coll, mat, holes=(), regions=()):
    """Shell over the whole section whose lower edges stay level at height z where the fuselage tapers."""
    ref = vz(x0, z)
    k = lambda u: vz(min(max(u, x0), x1), z) / ref  # noqa: E731
    S = g.Surface(lambda u, v: L.fn(u, v * k(u)))
    holes = [[(u, v / k(u)) for u, v in h] for h in holes]
    regions = [([(u, v / k(u)) for u, v in r], m) for r, m in regions]
    keep = lambda u, v: -ref <= v <= ref and x0 <= u <= x1  # noqa: E731
    g.patch(name, S, _steps(x0, x1, .10), _steps(-ref, ref, .07), coll, mat, holes=holes, regions=regions, flip=True,
            keep=keep)
    g.patch(name + "_back", S, _steps(x0, x1, .2), _steps(-ref, ref, .1), coll, cm("bag_lining"), holes=holes, off=.009, keep=keep)


def _joint(name, pts, coll, width=.0028, mat=None):
    g.panel_line(name, L, pts, coll, mat or cm("joint"), width=width, closed=False, off=-.0007)


def _door_hole(grow, v_floor):
    """Main door outline cut off at the floor edge v_floor(x)."""
    lp = [p for p in P.door_loop(grow) if p[1] > v_floor(p[0]) + .004]
    k = max(range(len(lp)), key=lambda i: math.dist(lp[i], lp[i - 1]))
    lp = lp[k:] + lp[:k]                    # start at the gap the cut left
    a, b = lp[0][0], lp[-1][0]
    return [(a, v_floor(a))] + lp + [(b, v_floor(b))]


def recess_loop(i, s):
    """Outline of the window recess on the liner: low sill, tall arch above the glass."""
    x = P.WIN_X[i]
    top, mid, bot = (vz(x, z) for z in OPEN_Z)
    out = []
    for k in range(WIN_SEG):
        t = 2 * math.pi * k / WIN_SEG
        c, q = (math.copysign(abs(f(t)) ** (2 / 2.25), f(t)) for f in (math.cos, math.sin))
        out.append((x + OPEN_HW * c, s * (mid + q * (bot - mid if q > 0 else mid - top))))
    return out


def linings(coll):
    lin, ceil = K.linen(), cm("ceiling")
    zb = FZ - .03
    vb = vz(8, zb)
    # forward zone, open at the main door
    hole = _door_hole(.045, lambda x: -vz(x, zb))
    yc = .72                                # the painted ceiling of the monument zones ends here
    _shell_to_floor("cabin_lining_fwd", *FWD, zb, coll, [lin, ceil], holes=[hole] + [downlight_hole(*p) for p in K.SPOTS_FWD],
                    regions=[(_ceiling_band(*FWD, yc), 1)])
    # main cabin
    vs = vy(8, Y_SEAM)
    for s, t in ((-1, "L"), (1, "R")):
        wins = [recess_loop(i, s) for i in range(5)]
        lo, hi = sorted((s * vs, s * vb))
        _shell(f"cabin_sidewall_{t}", *MAIN, lo, hi, coll, lin, holes=wins)
        xs = [(a + b) / 2 for a, b in zip(P.WIN_X, P.WIN_X[1:])] + [2 * P.WIN_X[-1] - (P.WIN_X[-1] + P.WIN_X[-2]) / 2]
        for i, x in enumerate(xs):
            _joint(f"cabin_sidewall_joint_{t}{i}", [(x, s * v) for v in np.linspace(vz(x, .70), vz(x, FZ), 16)], coll)
    _shell("cabin_ceiling", *MAIN, -vs, vs, coll, ceil)
    _shell("cabin_lining_lav", *LAV, -vb, vb, coll, [lin, ceil], holes=[downlight_hole(*p) for p in K.SPOTS_LAV],
           regions=[(_ceiling_band(*LAV, yc), 1)])
    _joint("cabin_lav_ceiling_joint", [(float(x), -vy(x, yc)) for x in _steps(P.cx(P.LAV[0]), LAV[1], .2)], coll)
    _shell_to_floor("cabin_lining_bag", *BAG, zb, coll, cm("bag_lining"), holes=[g.offset_loop(K.bag_door_loop(), .009)])
    for i, x in enumerate((BAG[0] + .45, BAG[0] + 1.35)):
        _joint(f"cabin_bag_joint_{i}", [(x, v) for v in np.linspace(-vz(x, FZ), vz(x, FZ), 48)], coll, .004, M.mat("plastic_grey"))


def door_jamb(coll):
    """Reveal from the lining to the inside of the outer skin, and the sill at floor level."""
    lp = P.door_loop(.03)
    n = len(lp)
    rows = []
    for o, t in ((.015, 0), (.0105, .004), (.004, .018), (0, .05), (0, .5), (0, .93)):
        q = g.offset_loop(lp, o) if o else lp
        rows.append([L.pt(u, v, -.0004).lerp(F.pt(u, v, -.004), t) for u, v in q])
    verts = [p for r in rows for p in r]
    faces = [(r * n + i, r * n + (i + 1) % n, (r + 1) * n + (i + 1) % n, (r + 1) * n + i)
             for r in range(len(rows) - 1) for i in range(n)]
    g.fix_normals(g.mesh_obj("cabin_door_jamb", verts, faces, coll, cm("reveal"), angle=50))
    # rubber seal at the skin
    rings = [[L.pt(u, v).lerp(F.pt(u, v, -.004), t) for u, v in (g.offset_loop(lp, o) if o else lp)]
             for o, t in ((.004, .90), (-.010, .90), (-.013, .93), (-.013, .97), (-.010, 1.0), (.004, 1.0))]
    g.loft("cabin_door_seal", rings, coll, M.mat("rubber"), wrap=True, angle=60)
    x0, x1 = P.DOOR_X - P.DOOR_W / 2 - .028, P.DOOR_X + P.DOOR_W / 2 + .028
    edge = [(float(x), .042 - F.halfwidth_at_z(x, FZ - .02)) for x in np.linspace(x0, x1, 9)]
    yo = max(y for _, y in edge)
    al = M.mat("aluminium")
    plate("cabin_door_sill", edge + [(x1, -.880), (x0, -.880)], [], frame((0, 0, FZ + .004), (0, 0, 1), up=(0, 1, 0)), .024, coll, al,
          .0015)
    g.join("cabin_door_sill_grip", [box("t", (x0 + .03, x1 - .03), (y, y + .008), (FZ + .0045, FZ + .0062), coll,
                                        M.mat("rubber"), .0005, 1) for y in np.arange(yo + .015, -.895, .018)])


# ---------------------------------------------------------------- windows
def windows(coll):
    """One window modelled at x = 0 on starboard; the constant section lets the other nine share it."""
    n, x0 = WIN_SEG, P.WIN_X[0]
    A = np.array([L.pt(u, v) for u, v in recess_loop(0, 1)])
    Nn = np.array([L.nrm(u, v) for u, v in recess_loop(0, 1)])
    D = np.array([F.pt(u, v, -.045) for u, v in P.window_loop(0, 1, 0.0, n)]) - A
    dn = np.einsum("ij,ij->i", D, Nn)[:, None]
    S = D - dn * Nn                            # across the wall towards the glass; dn is the depth
    Sn = S / np.linalg.norm(S, axis=1, keepdims=True)
    # small radius at the edge, then a scoop that starts square to the wall and flattens out towards the glass
    r0, end = .005, math.radians(78)
    pos, dr = [], []
    for a in np.linspace(0, math.pi / 2, 6):
        pos.append(A + Sn * r0 * math.sin(a) + Nn * r0 * (1 - math.cos(a)))
        dr.append(Sn * math.cos(a) + Nn * math.sin(a))
    for a in np.linspace(0, end, 20)[1:]:
        e, f = (S - Sn * r0) / (1 - math.cos(end)), Nn * (dn - r0) / math.sin(end)
        pos.append(A + Sn * r0 + Nn * r0 + e * (1 - math.cos(a)) + f * math.sin(a))
        dr.append(e * math.sin(a) + f * math.cos(a))
    pos, dr, rows = np.array(pos), np.array(dr), len(pos)
    nr = np.cross(np.roll(pos, -1, 1) - np.roll(pos, 1, 1), dr)
    nr /= np.linalg.norm(nr, axis=2, keepdims=True)
    if np.einsum("ij,ij->", nr[0], Nn) > 0:
        nr = -nr
    verts = pos.reshape(-1, 3) - (x0, 0, 0)
    faces = []
    for r in range(rows - 1):
        for i in range(n):
            j = (i + 1) % n
            f = (r * n + i, r * n + j, (r + 1) * n + j, (r + 1) * n + i)
            a, b, d = (Vector(verts[k]) for k in (f[0], f[1], f[3]))
            faces.append(f if (b - a).cross(d - a).dot(Vector(nr[r, i])) > 0 else f[::-1])
    reveal = g.mesh_obj("cabin_window_reveal_R0", verts, faces, coll, cm("reveal"), normals=nr.reshape(-1, 3))

    lp = [(u - x0, v) for u, v in P.window_loop(0, 1, 0.0, n)]
    S0 = g.Surface(lambda u, v: (u, *F.fn(u + x0, v)[1:]))
    S0.nrm = lambda u, v, e=1e-3: F.nrm(u + x0, v)
    ring = g.loop_frame("cabin_window_ring_R0", S0, lp,
                        [(.006, -.0442), (.006, -.0585), (.0045, -.0612), (.0005, -.0635), (-.005, -.0642), (-.0095, -.0628), (-.0115, -.060),
                         (-.0115, -.0555), (.002, -.0545), (.002, -.0442)], coll, cm("ring"), closed_profile=True, angle=60)
    pane = g.loop_fill("cabin_window_pane_R0", S0, g.offset_loop(lp, -.004), coll, cm("pane"), off=-.0578, step=.09)

    down = {(1, -1), (3, -1), (0, 1), (4, 1)}      # windows with the shade a third down
    shades = {}
    for nm, frac in (("up", .125), ("third", .37)):
        shades[nm] = _shade(f"cabin_window_shade_{nm}", S0, frac, coll)
    masters = {"reveal": reveal, "ring": ring, "pane": pane}
    used = set()
    for s, t in ((1, "R"), (-1, "L")):
        for i, x in enumerate(P.WIN_X):
            m = Matrix.Translation((x, 0, 0)) @ Matrix.Rotation(0 if s > 0 else math.pi, 4, "Z")
            shade = shades["third" if (i, s) in down else "up"]
            for nm, ob in list(masters.items()) + [("shade", shade)]:
                if ob not in used:
                    used.add(ob)
                    ob.name, ob.matrix_basis = f"cabin_window_{nm}_{t}{i}", m
                else:
                    place(ob, f"cabin_window_{nm}_{t}{i}", coll, m)
    # over-wing exits: joint of the removable lining panel, its upper edge hidden by the valance
    for s, t in ((1, "R"), (-1, "L")):
        for i in P.EXITS:
            x = P.WIN_X[i]
            v0, v1 = vz(x, .66), vz(x, -.13)
            lp = g.resample(g.rounded_rect(x, s * (v0 + v1) / 2, P.EXIT_W + .065, v1 - v0, .10, 12), .04)
            g.panel_line(f"cabin_exit_joint_{t}{i}", L, lp, coll, cm("joint"), width=.003, off=-.0007)


def _shade(name, S, frac, coll):
    """Pleated shade hanging from the top of the window with its hem rail at frac of the height."""
    vs = [p[1] for p in P.window_loop(0, 1, 0, 96)]
    vc, hh = (min(vs) + max(vs)) / 2, (max(vs) - min(vs)) / 2
    a = P.WIN_W / 2 - .002
    half = lambda v: a * max(0, 1 - abs((v - vc) / hh) ** P.WIN_N) ** (1 / P.WIN_N)  # noqa: E731
    v0, v1 = vc - hh + .0015, vc - hh + 2 * hh * frac
    k = max(6, 2 * int((v1 - v0) / (.0095 if frac > .2 else .0045) / 2))
    verts, faces = [], []
    for j in range(k + 1):
        v = g.lerp(v0, v1, j / k)
        w = half(v)
        for u in (-w, 0, w):
            verts.append(S.pt(u, v, -.0475 if j % 2 else -.0535))
        if j:
            b = 3 * j
            faces += [(b - 3 + i, b - 2 + i, b + 1 + i, b + i) for i in range(2)]
    pleats = g.mesh_obj("t", verts, faces, coll, K.shade_mat(), smooth=False)
    pr = [(0, -.0472), (.0015, -.0462), (.0115, -.0462), (.013, -.0472), (.013, -.0548), (.0115, -.0558), (.0015, -.0558),
          (0, -.0548)]
    rings = [[S.pt(g.lerp(-half(v1 + d), half(v1 + d), t), v1 + d, h) for d, h in pr] for t in (0, .25, .5, .75, 1)]
    hem = g.loft("t", rings, coll, cm("reveal"), angle=50)
    tab = g.loft("t", [[S.pt(u, v1 + d, h) for d, h in ((.0035, -.0556), (.0095, -.0556), (.009, -.0572), (.004, -.0572))]
                       for u in (-.045, .045)], coll, cm("ring"))
    return g.join(name, [pleats, hem, tab])


# ---------------------------------------------------------------- valance, coves
# openings of one service unit in the valance (u0, u1, half height): light strip, gasper, reading spot
PSU_CUTS = ((-.128, .024, .0135), (.043, .073, .0150), (.089, .119, .0150))
PSU_V = .060                                    # height on the panel, close to the lower lip


def _psu_master(coll):
    """Service unit above a seat. Local: u along the cabin, v up the slope, w into the cabin."""
    T = lambda w: Matrix.Translation((0, 0, w))  # noqa: E731
    bk, flat, ps = cm("black"), g.Surface(lambda u, v: (u, v, 0)), []
    for u0, u1, h in PSU_CUTS:                  # flush black frames, 4 mm on the panel, with a dark box behind
        ps.append(g.loop_frame("t", flat, rect(u0, u1, -h, h, .004), [
            (.0040, .0001), (.0034, .0013), (-.0030, .0013), (-.0040, .0005), (-.0040, -.0150), (-.0008, -.0150), (-.0008, .0001)],
            coll, bk, closed_profile=True))
        ps.append(box("t", (u0 - .004, u1 + .004), (-h - .004, h + .004), (-.024, -.0147), coll, bk, .001))
    (a, b, h), (c, d, k), (e, f, _) = PSU_CUTS
    ps.append(plate("t", rect(a + .0036, b - .0036, -h + .0036, h - .0036, .002), [], T(-.0035), .006, coll, cm("led_soft"), .0006))
    ps.append(plate("t", rect(c + .0036, d - .0036, -k + .0036, k - .0036, .002), [circle((c + d) / 2, 0, .0098, 28)], T(-.0010), .004,
                    coll, bk, .0006))
    ps.append(g.revolve("t", [(-.012, .0095), (-.003, .0092), (.0012, .0070), (.0022, .0045), (.0014, .0033), (-.008, .0028), (-.008, 0)],
                        coll, M.mat("nickel"), "Z", ((c + d) / 2, 0, 0), 28))
    ps.append(plate("t", rect(e + .0036, f - .0036, -k + .0036, k - .0036, .002), [circle((e + f) / 2, 0, .0075, 28)], T(-.0025), .004,
                    coll, bk, .0006))
    ps.append(g.revolve("t", [(-.0085, .0078), (-.0065, .0050), (-.0060, 0)], coll, cm("led_soft"), "Z", ((e + f) / 2, 0, 0), 24))
    return g.join("cabin_psu_0", ps)


def psu_places():
    """(x, side, facing) of every seated place, divan included."""
    out = [(P.cx(c) + f * .12, s, f) for c, f, s in P.SEATS]
    a, b, s = P.cx(P.DIVAN[0]) + .25, P.cx(P.DIVAN[1]) - .25, P.DIVAN[2]
    return out + [(a + (b - a) * (k + .5) / 3, s, 1) for k in range(3)]


def valance_frame(x, s, up=0.0):
    p = V0 + VD * up
    return frame((x, s * p.x, p.y), (0, s * VN.x, VN.y), up=(0, s * VD.x, VD.y))


def valances(coll):
    x0, x1 = MAIN[0] + .0005, MAIN[1] - .0005
    xm, hl = (x0 + x1) / 2, (x1 - x0) / 2
    psu = _psu_master(coll)
    first = True
    for i, (x, s, _) in enumerate(psu_places()):
        m = valance_frame(x, s, PSU_V)
        if first:
            psu.matrix_basis, first = m, False
        else:
            place(psu, f"cabin_psu_{i}", coll, m)
        area(f"cabin_lt_read_{i}", m @ Vector((sum(PSU_CUTS[0][:2]) / 2, 0, .004)), (0, -s * .10, -1), .13, .018, 0.9, spread=70)
    for s, t in ((-1, "L"), (1, "R")):
        sg = valance_frame(xm, s).col[0].x          # +1 when local u runs aft
        holes = [rect(sg * (x - xm) + a, sg * (x - xm) + b, PSU_V - h, PSU_V + h, .004)
                 for x, q, _ in psu_places() if q == s for a, b, h in PSU_CUTS]
        plate(f"cabin_valance_{t}", rect(-hl, hl, 0, VW), holes, valance_frame(xm, s), .014, coll, cm("valance"), .005, 4)
        for i, x in enumerate(np.linspace(x0, x1, 7)[1:-1]):
            if any(q == s and abs(x - px) < .17 for px, q, _ in psu_places()):
                x += .20
            plate(f"cabin_valance_joint_{t}{i}", rect(-.0012, .0012, .003, VW - .002), [],
                  valance_frame(x, s) @ Matrix.Translation((0, 0, .0006)), .0004, coll, cm("joint"), 0)
        P2 = lambda a, w: (s * (V1 + VD * a + VN * w).x, (V1 + VD * a + VN * w).y)  # noqa: E731
        prism(f"cabin_channel_{t}", [P2(.0006, 0), P2(.0030, 0), P2(.0030, -.011), P2(.0185, -.011), P2(.0185, 0),
                                     P2(.0215, 0), P2(.0215, -.0165), P2(.0006, -.0165)], "YZ", x0, x1, coll, cm("black"),
              .0004, 1)
        e = V1 + VD * .0215 - VN * .0165
        yo = .772
        prism(f"cabin_cove_tray_{t}", [(s * (e.x - .002), e.y - .001), (s * (e.x - .002), e.y - .007), (s * yo, .878),
                                       (s * yo, .884)], "YZ", x0, x1, coll, cm("ceiling"))
        box(f"cabin_cove_led_{t}", (x0 + .02, x1 - .02), (s * .728, s * .738), (.888, .892), coll, cm("led_soft"), .001)
        ys, zs = V0.x + .010, .648
        box(f"cabin_wash_rail_{t}", (x0 + .01, x1 - .01), (s * (ys - .008), s * (ys + .016)), (zs, zs + .010), coll,
            M.mat("aluminium"), .001)
        area(f"cabin_lt_cove_{t}", (xm, s * .742, .901), (0, -s * .86, .50), 2 * hl - .06, .018, 74)
        area(f"cabin_lt_wash_{t}", (xm, s * (ys + .004), zs - .003), (0, s * .30, -.95), 2 * hl - .06, .016, 27)


# ---------------------------------------------------------------- floor
def floors(coll):
    zones = [("fwd", XB[0][0], XB[1][0] + .05, K.carpet()), ("main", XB[1][0] + .05, XB[2][0] + .03, K.carpet()),
             ("lav", XB[2][0] + .03, XB[3][0] + .02, K.carpet()), ("bag", XB[3][0] + .02, P.BAGGAGE_X1, cm("bag_floor"))]
    flat = frame((0, 0, FZ), (0, 0, 1), up=(0, 1, 0))
    for nm, x0, x1, mt in zones:
        xs = _steps(x0 + .0004, x1 - .0004, .4 if nm in ("fwd", "bag") else 9)
        w = [yl(x, FZ) + .003 for x in xs]
        out = [(float(x), -q) for x, q in zip(xs, w)] + [(float(x), q) for x, q in zip(xs[::-1], w[::-1])]
        plate(f"cabin_floor_{nm}", out, [], flat, .032, coll, mt, .0005, 1)
    # threshold strips
    for i, (a, b) in enumerate(((XB[0][0], XB[0][1]), XB[1], XB[2], XB[3])):
        c, h = (a + b) / 2, max((b - a) / 2 + .006, .028)
        g.join(f"cabin_threshold_{i}", [
            plate("t", rect(c - h, c + h, -.2995, .2995), [], frame((0, 0, FZ + .0035), (0, 0, 1), up=(0, 1, 0)), .0032, coll,
                  M.mat("nickel"), .0015)]
            + [box("t", (c + d - .0012, c + d + .0012), (-.29, .29), (FZ + .003, FZ + .0040), coll, cm("black"), 0)
               for d in (-.012, 0, .012)])

# ---------------------------------------------------------------- bulkheads
def _arch(hw, z_side, z_mid, n=14):
    """Head of a doorway from +hw to -hw."""
    return [(hw * (1 - 2 * k / n), z_side + (z_mid - z_side) * (1 - (1 - 2 * k / n) ** 2)) for k in range(n + 1)]


def _section(x, notch, zb=None):
    """Liner section at x, a little oversize so it always closes, with a doorway notch (list of (y, z), +y first)."""
    zb = FZ - .004 if zb is None else zb
    a = vz(x, zb)
    pts = [L.pt(x, g.lerp(-a, a, k / 72), .008) for k in range(73)]
    pts = [(p.y, p.z) for p in pts]
    pts[0], pts[-1] = (pts[0][0], zb), (pts[-1][0], zb)
    return pts + [(notch[0][0], zb)] + notch + [(notch[-1][0], zb)]


def bulkhead(name, x0, x1, coll, mat, skin, leaf_out, leaf_t, head, split=False):
    """Oak partition with an arched doorway and a dark sliding door, shown open.

    The door is two telescoping panels in the starboard pocket or, with split, one panel to each side.
    Closed, the panels overlap by about 2 cm; leaf_out is how far they stand in the 0.60 m doorway now.
    """
    hw, (zs, zc) = P.AISLE_W / 2, head
    grow, xm = .014, (x0 + x1) / 2
    door = [(hw + grow, zs - .02)] + _arch(hw + grow, zs + grow, zc + grow) + [(-hw - grow, zs - .02)]
    outer = _section(xm, door)
    prism(f"{name}_front", outer, "YZ", x0, x0 + skin, coll, mat, .0015)
    prism(f"{name}_rear", outer, "YZ", x1 - skin, x1, coll, mat, .0015)
    ceil = lambda y: min(zc + .010, zl(xm, y) - .005)  # noqa: E731
    yo = .584 if split else .565
    pocket = [(float(y), ceil(y)) for y in np.linspace(yo, -yo if split else -hw - grow, 25)]
    prism(f"{name}_core", _section(xm, pocket), "YZ", x0 + skin, x1 - skin, coll, cm("black"))
    inner = [(hw, FZ + .0036), (hw, zs - .012)] + _arch(hw - .004, zs, zc) + [(-hw, zs - .012), (-hw, FZ + .0036)]
    rim = [(hw + grow + .001, FZ + .0036), (hw + grow + .001, zs - .012)] + _arch(hw + grow + .001, zs + grow + .001, zc + grow + .001)
    rim += [(-hw - grow - .001, zs - .012), (-hw - grow - .001, FZ + .0036)]
    for t, a, b in (("front", x0 - .004, x0 + skin + .0005), ("rear", x1 - skin - .0005, x1 + .004)):
        prism(f"{name}_trim_{t}", rim + inner[::-1], "YZ", a, b, coll, cm("black"), .0012)

    y0 = hw - leaf_out
    if split:                                   # the top follows the arch in the closed position
        q = np.linspace(.312, 0, 15)
        leaf = [(y0, FZ + .008), (y0 + .312, FZ + .008)] + [(float(y0 + a), zs + .006 + (zc - zs) * max(0, 1 - (a / hw) ** 2)) for a in q]
        leaves = [("R", leaf, xm, (-1, 1)), ("L", [(-y, z) for y, z in leaf], xm, (-1, 1))]
    else:
        c = leaf_t / 2 + .001
        leaves = [(t, [(a, FZ + .008), (.560, FZ + .008), (.560, zc + .003), (a, zc + .003)], xm + n * c, (n,))
                  for t, n, a in (("a", -1, y0 + .004), ("b", 1, y0))]
    for t, lp, x, faces in leaves:
        prism(f"{name}_door_{t}", lp, "YZ", x - leaf_t / 2, x + leaf_t / 2, coll, cm("door_dark"), .0012)
        yh = lp[0][0] + math.copysign(.018 if split else .030, lp[0][0])
        for n in faces:
            fr = frame((x + n * leaf_t / 2, yh, .22), (n, 0, 0))
            lh = rect(-.010, .010, -.075, .075, .0098, 6)
            g.join(f"{name}_handle_{t}{'fr'[n > 0]}", [
                plate("t", g.offset_loop(lh, .0035), [lh], fr @ Matrix.Translation((0, 0, .0009)), .0009, coll, M.mat("nickel"), .0003),
                plate("t", lh, [], fr @ Matrix.Translation((0, 0, .0004)), .0003, coll, cm("black"), 0)])


def _map_image():
    """Generated moving-map picture: relief coastlines, graticule and a great-circle route."""
    W, H = 1280, 720
    im = bpy.data.images.get("cabin_moving_map")
    if im:
        return im
    rng = np.random.default_rng(23)
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)

    def octave(cells):
        c = rng.random((int(cells * H / W) + 3, cells + 3)).astype(np.float32)
        gx, gy = xx / W * cells, yy / W * cells
        i, j = gx.astype(int), gy.astype(int)
        fx, fy = gx - i, gy - j
        fx, fy = fx * fx * (3 - 2 * fx), fy * fy * (3 - 2 * fy)
        return ((c[j, i] * (1 - fx) + c[j, i + 1] * fx) * (1 - fy) + (c[j + 1, i] * (1 - fx) + c[j + 1, i + 1] * fx) * fy)

    h = sum(octave(n) * a for n, a in ((4, 1.0), (8, .55), (17, .3), (36, .17), (75, .09), (150, .05)))
    h = (h - h.min()) / (h.max() - h.min())
    edge = np.abs(xx / W - .46) * 1.1                 # open ocean in the middle, land towards both sides
    h = h * .72 + edge * .62
    sea = np.quantile(h, .60)
    gy, gx = np.gradient(h)
    lit = np.clip(1 + (gx - gy) * 70, .55, 1.5)[..., None]
    d = np.clip((h - sea) / (h.max() - sea), 0, 1)[..., None]
    land = (np.array([.16, .27, .15]) * (1 - d) + np.array([.52, .44, .30]) * d) * lit
    deep = np.clip((sea - h) / sea, 0, 1)[..., None]
    water = np.array([.10, .27, .42]) * (1 - deep) + np.array([.02, .07, .16]) * deep
    img = np.where((h > sea)[..., None], land, water)
    coast = np.exp(-((h - sea) / .004) ** 2)[..., None]
    img = img * (1 - .5 * coast) + np.array([.65, .78, .82]) * .5 * coast
    for k in range(1, 9):
        img += .05 * np.exp(-((xx - k * W / 8.5 - 30) / 1.0) ** 2)[..., None]
    for k in range(1, 6):
        img += .05 * np.exp(-((yy - k * H / 5.6) / 1.0) ** 2)[..., None]
    a, b = np.array([.14, .42]), np.array([.86, .60])
    t = np.linspace(0, 1, 900)
    px = (a[0] + (b[0] - a[0]) * t) * W
    py = (a[1] + (b[1] - a[1]) * t + .20 * np.sin(math.pi * t)) * H
    here = int(.58 * len(t))
    for k in range(len(t)):
        done = k <= here
        if not done and (k // 14) % 2:
            continue
        x, y, r = int(px[k]), int(py[k]), 7
        s = np.s_[max(y - r, 0):y + r, max(x - r, 0):x + r]
        w = np.clip(2.6 - np.hypot(xx[s] - px[k], yy[s] - py[k]), 0, 1)[..., None]
        img[s] = img[s] * (1 - w) + np.array([1, .86, .45] if done else [.9, .93, .96]) * w
    for k in (0, -1):
        r = np.hypot(xx - px[k], yy - py[k])
        w = np.clip(9 - r, 0, 1)[..., None]
        img = img * (1 - w) + (np.where(r < 5, 1.0, .1))[..., None] * w
    # aircraft symbol, pointing along the track
    ang = math.atan2(py[here + 4] - py[here - 4], px[here + 4] - px[here - 4])
    ca, sa = math.cos(ang), math.sin(ang)
    lx, ly = (xx - px[here]) * ca + (yy - py[here]) * sa, np.abs(-(xx - px[here]) * sa + (yy - py[here]) * ca)
    plane = ((ly < 3.6) & (np.abs(lx) < 34)) | ((ly < 34) & (lx < 9 - ly * .55) & (lx > -5 - ly * .55)) | \
        ((ly < 13) & (lx < -22 - ly * .5) & (lx > -30 - ly * .5))
    halo = sum(np.roll(plane, q, (0, 1)) for q in ((3, 0), (-3, 0), (0, 3), (0, -3))) > 0
    img[halo] = (.02, .05, .1)
    img[plane] = (1, 1, 1)
    bar = yy < H * .17                                # data strip along the bottom
    img[bar] = img[bar] * .12 + np.array([.010, .018, .035])
    rgba = np.ones((H, W, 4), np.float32)
    rgba[..., :3] = np.clip(img, 0, 1)
    im = bpy.data.images.new("cabin_moving_map", W, H)
    im.pixels.foreach_set(rgba.ravel())
    im.update()
    im.pack()
    return im


def monitor(coll, name, fr, w=.56):
    """Thin wall monitor showing the moving map."""
    h = w * 9 / 16
    T = lambda z: fr @ Matrix.Translation((0, 0, z))  # noqa: E731
    # the screen comes first: joining keeps the UV layer of the first mesh
    ps = [K.quad_uv("t", T(.0226), w, h, coll, M.emissive_image("cabin_map_screen", _map_image(), 1.0)),
          plate("t", rect(-w / 2 - .012, w / 2 + .012, -h / 2 - .012, h / 2 + .012, .010), [], T(.022), .014, coll, cm("black"),
                .002, 3),
          plate("t", rect(-w / 2 + .03, w / 2 - .03, -h / 2 + .03, h / 2 - .03, .01), [], T(.0082), .008, coll, cm("black"), 0)]
    s = w / .56
    for u, a, b in ((-.21, "TIME TO DESTINATION", "2:46"), (-.07, "GROUND SPEED", "516 KT"), (.07, "ALTITUDE", "43,000 FT"),
                    (.21, "OUTSIDE AIR", "-56 \u00b0C")):
        ps.append(label("t", a, .0070 * s, fr, (u * s, -h / 2 + .040 * s, .0230), coll, cm("icon")))
        ps.append(label("t", b, .0165 * s, fr, (u * s, -h / 2 + .019 * s, .0230), coll, cm("icon")))
    return g.join(name, ps)


def exit_sign(coll, name, fr):
    T = lambda z: fr @ Matrix.Translation((0, 0, z))  # noqa: E731
    g.join(name, [plate("t", rect(-.072, .072, -.026, .026, .006), [], T(.012), .012, coll, cm("black"), .0015),
                  plate("t", rect(-.067, .067, -.021, .021, .004), [], T(.0126), .001, coll, cm("led_soft"), 0),
                  label("t", "EXIT", .038, fr, (0, 0, .0133), coll, cm("red"), bold=.0028)])


def handset(coll, name, fr):
    """Cabin phone in a recessed cradle."""
    bk, T = cm("black"), lambda z: fr @ Matrix.Translation((0, 0, z))  # noqa: E731
    ps = [plate("t", rect(-.040, .040, -.115, .115, .012), [rect(-.031, .031, -.106, .106, .010)], T(.005), .0052, coll, cm("ring"),
                .0015),
          plate("t", rect(-.0312, .0312, -.1062, .1062, .010), [], T(.0015), .0012, coll, bk, 0),
          plate("t", rect(-.023, .023, -.094, .094, .016, 6), [], T(.026), .023, coll, M.mat("plastic_black"), .007, 4),
          plate("t", rect(-.017, .017, .008, .052, .003), [], T(.0264), .001, coll, M.mat("screen_off"), 0)]
    for i in range(12):
        ps.append(plate("t", rect(-.0155 + .0115 * (i % 3), -.0075 + .0115 * (i % 3), -.066 + .015 * (i // 3), -.056 + .015 * (i // 3),
                                  .0025), [], T(.0272), .0016, coll, M.mat("plastic_grey"), .0004, 1))
    ps.append(plate("t", rect(-.010, .010, .074, .078, .0015), [], T(.0263), .001, coll, M.mat("plastic_grey"), 0))
    return g.join(name, ps)


def bulkheads(coll):
    oz = oak("Z")
    bulkhead("cabin_partition", *XB[0], coll, oz, .013, .035, .018, HEAD_CKPT, split=True)
    bulkhead("cabin_bulkhead_fwd", *XB[1], coll, oz, .028, .06, .019, HEAD_CABIN)
    bulkhead("cabin_bulkhead_aft", *XB[2], coll, oz, .014, .06, .013, HEAD_CABIN)
    # aft wall of the lavatory with the hinged baggage door
    x0, x1 = XB[3]
    hw, (zs, zc) = P.AISLE_W / 2, HEAD_REAR
    door = [(hw, zs - .02)] + _arch(hw, zs, zc) + [(-hw, zs - .02)]
    prism("cabin_rearwall", _section((x0 + x1) / 2, door), "YZ", x0, x1, coll, oz, .0015)
    f = [(hw - .001, FZ + .0036), (hw - .001, zs - .02)] + _arch(hw - .001, zs - .001, zc - .001) + [(-hw + .001, FZ + .0036)]
    i = [(hw - .012, FZ + .0036), (hw - .012, zs - .024)] + _arch(hw - .012, zs - .012, zc - .012) + [(-hw + .012, FZ + .0036)]
    prism("cabin_rearwall_trim", f + i[::-1], "YZ", x0 - .004, x1 + .004, coll, cm("black"), .0012)
    leaf = [(hw - .0145, FZ + .010), (hw - .0145, zs - .024)] + _arch(hw - .0145, zs - .0145, zc - .0145) \
        + [(-hw + .0145, FZ + .010)]
    prism("cabin_bagpass_door", leaf, "YZ", x0 + .003, x1 - .006, coll, oz, .002)
    for t, xf, n in (("fwd", x0 + .003, -1), ("aft", x1 - .006, 1)):
        fr = frame((xf, -.235, .10), (n, 0, 0))
        k = 1 if n > 0 else -1
        g.join(f"cabin_bagpass_handle_{t}", [
            plate("t", rect(-.018, .018, -.060, .060, .008), [], fr @ Matrix.Translation((0, 0, .005)), .005, coll, cm("black"), .0015),
            g.cyl("t", fr @ Vector((0, .018, .004)), fr @ Vector((0, .018, .040)), .008, coll, cm("black"), seg=20),
            plate("t", rect(*sorted((-.010 * k, .115 * k)), .009, .027, .008), [], fr @ Matrix.Translation((0, 0, .046)), .011, coll,
                  cm("black"), .003, 3)])
    g.join("cabin_bagpass_grille", [box("t", (x0 - .001, x0 + .004), (-.15, .15), (z, z + .006), coll, cm("black"), .001)
                                    for z in np.arange(FZ + .10, FZ + .21, .016)])

    # fittings on the two cabin faces
    fwd = lambda y, z: frame((XB[1][1], y, z), (1, 0, 0))  # noqa: E731
    aft = lambda y, z: frame((XB[2][0], y, z), (-1, 0, 0))  # noqa: E731
    monitor(coll, "cabin_monitor_fwd", fwd(.58, .585), .44)
    monitor(coll, "cabin_monitor_aft", aft(-.58, .585), .44)
    handset(coll, "cabin_handset_fwd", fwd(-.44, .36))
    touch_panel(coll, "cabin_thermostat_fwd", fwd(-.585, .39), text="21.5")
    handset(coll, "cabin_handset_aft", aft(.44, .36))
    touch_panel(coll, "cabin_thermostat_aft", aft(.585, .39), text="21.5")
    exit_sign(coll, "cabin_exit_sign_fwd", fwd(0, 1.112))
    exit_sign(coll, "cabin_exit_sign_aft", aft(0, 1.112))
    exit_sign(coll, "cabin_exit_sign_entry", frame((XB[1][0], 0, 1.112), (-1, 0, 0)))


def build(coll):
    g.collection("cabin_lights", coll)
    linings(coll)
    door_jamb(coll)
    windows(coll)
    valances(coll)
    floors(coll)
    bulkheads(coll)
    K.closets_fwd(coll)
    K.entry(coll)
    K.galley(coll)
    K.lavatory(coll)
    K.baggage(coll)
