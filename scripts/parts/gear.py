"""Landing gear, extended and loaded: twin-wheel nose gear and trailing-link main gear.

Everything rests on P.GROUND_Z. The port main leg is modelled and mirrored; wheels share their meshes.
"""
import math

import bpy
import numpy as np
from mathutils import Matrix, Vector

import g4lib as g
import materials as M
import params as P
from parts.engines import dots, grid

NG_SQUASH, MG_SQUASH = 0.008, 0.012         # static tyre deflection
NG_RIM, MG_RIM = 0.130, 0.229               # bead seat radii
NG_AXLE = Vector((P.NG_X, 0, P.GROUND_Z + P.NG_TYRE_R - NG_SQUASH))
MY = -P.MG_Y                                # port leg plane
PX, BX = P.MG_PIVOT_X, P.MAIN_BAY[0]        # main gear stations are given relative to these and to the axle
MG_AXLE = Vector((P.MG_X, MY, P.GROUND_Z + P.MG_TYRE_R - MG_SQUASH))


# ---------------------------------------------------------------- shapes
def lathe(name, p0, p1, prof, coll, mat, seg=32, angle=35):
    """Revolve (distance from p0, radius) about the line p0 -> p1."""
    p0 = Vector(p0)
    t = (Vector(p1) - p0).normalized()
    a = t.orthogonal().normalized()
    b = t.cross(a)
    rings = [[p0 + t * d + (a * math.cos(q) + b * math.sin(q)) * r
              for q in (2 * math.pi * i / seg for i in range(seg))] for d, r in prof]
    return g.weld(g.loft(name, rings, coll, mat, cap=(False, False), angle=angle))


def rod(name, p0, p1, r, coll, mat, seg=24, chamfer=None):
    n = (Vector(p1) - Vector(p0)).length
    c = min(r * 0.18 if chamfer is None else chamfer, n * 0.3)
    return lathe(name, p0, p1, [(0, 0), (0, r - c), (c, r), (n - c, r), (n, r - c), (n, 0)], coll, mat, seg)


def pin(name, centre, half, r, coll, mat, axis=(0, 1, 0), seg=24):
    c, a = Vector(centre), Vector(axis).normalized() * half
    return rod(name, c - a, c + a, r, coll, mat, seg)


def beam(name, stations, side, coll, mat, r=0.35):
    """Forging with rounded rectangular sections; stations are (point, width along side, depth)."""
    pts = [Vector(s[0]) for s in stations]
    rings = []
    for i, (p, (_, w, h)) in enumerate(zip(pts, stations)):
        t = (pts[min(i + 1, len(pts) - 1)] - pts[max(i - 1, 0)]).normalized()
        x = (Vector(side) - t * t.dot(Vector(side))).normalized()
        y = t.cross(x)
        rings.append([p + x * u + y * v for u, v in g.rounded_rect(0, 0, w, h, r * min(w, h), 4)])
    return g.loft(name, rings, coll, mat, angle=40)


def smooth(pts, n=8):
    """Catmull-Rom curve through the points."""
    p = [Vector(q) for q in pts]
    p = [p[0] * 2 - p[1]] + p + [p[-1] * 2 - p[-2]]
    out = []
    for i in range(1, len(p) - 2):
        a, b, c, d = p[i - 1:i + 3]
        for k in range(n):
            t = k / n
            out.append(0.5 * (2 * b + (c - a) * t + (2 * a - 5 * b + 4 * c - d) * t * t
                              + (3 * b - a - 3 * c + d) * t ** 3))
    return out + [p[-2]]


def hose(name, pts, r, coll, mat):
    return g.tube(name, smooth(pts), r, coll, mat, seg=10)


def bolts(name, centre, axis, radius, count, r, h, coll, mat, phase=0.0):
    """Ring of hexagon heads as one mesh."""
    c, t = Vector(centre), Vector(axis).normalized()
    a = t.orthogonal().normalized()
    b = t.cross(a)
    verts, faces = [], []
    for k in range(count):
        q = 2 * math.pi * (k + phase) / count
        o = c + (a * math.cos(q) + b * math.sin(q)) * radius
        n = len(verts)
        for d, s in ((0, 1.0), (h * 0.8, 1.0), (h, 0.85)):
            verts += [o + t * d + (a * math.cos(i * math.pi / 3) + b * math.sin(i * math.pi / 3)) * r * s
                      for i in range(6)]
        faces += [(n + j * 6 + i, n + j * 6 + (i + 1) % 6, n + j * 6 + 6 + (i + 1) % 6, n + j * 6 + 6 + i)
                  for j in range(2) for i in range(6)]
        faces.append(tuple(range(n + 12, n + 18)))
    return g.fix_normals(g.mesh_obj(name, verts, faces, coll, mat, angle=30))


def panel_xz(name, outline, y_fn, thick, coll, mat):
    """Door leaf: (x, z) outline, outer face at y_fn(x, z), thickness towards +y, rounded edges."""
    b = 0.004
    pts = g.resample(outline, 0.05)
    inner = g.offset_loop(pts, -b)
    f = lambda ps, d: [Vector((x, y_fn(x, z) + d, z)) for x, z in ps]  # noqa: E731
    rings = [f(inner, 0), f(pts, b), f(pts, thick - b), f(inner, thick)]
    rim = g.loft(name, rings, coll, mat, cap=(False, False), angle=50)
    out = [rim]
    xs, zs = [p[0] for p in inner], [p[1] for p in inner]
    for d, flip in ((0, False), (thick, True)):
        s = g.Surface(lambda u, v, d=d: (u, y_fn(u, v) + d, v))
        out.append(g.patch(name, s, [g.lerp(min(xs), max(xs), i / 12) for i in range(13)],
                           [g.lerp(min(zs), max(zs), i / 12) for i in range(13)], coll, mat,
                           regions=[(inner, 0)], keep=lambda u, v: g.in_poly((u, v), inner), flip=flip))
    return g.join(name, out)


def bay_paint():
    return M.custom("gear_bay", (0.60, 0.62, 0.60), 0.5, coat=0.2)


def bay_box(name, outline, z_skin, z_roof, coll):
    """Closed box over a skin cut-out: walls 1 mm inside the outline, rounded roof edge, 6 mm thick."""
    mat, r = bay_paint(), 0.02
    outer = g.offset_loop(outline, -0.001)
    inner = g.offset_loop(outer, -0.006)
    at = lambda lp, f, d: [Vector((x, y, f(x, y) + d)) for x, y in lp]  # noqa: E731
    rings = [at(outer, z_roof, 0.006), at(outer, z_skin, 0.002), at(inner, z_skin, 0.002), at(inner, z_roof, -r)]
    for a in (30, 60, 90):
        q = math.radians(a)
        lp = g.offset_loop(inner, -r * (1 - math.cos(q)))
        rings.append(at(lp, z_roof, -r * (1 - math.sin(q))))
    roof = g.Surface(lambda u, v: (u, v, z_roof(u, v)), flip=True)
    return g.join(name, [g.loft(name, rings, coll, mat, cap=(False, False), angle=40),
                         g.loop_fill(name, roof, lp, coll, mat, step=0.06),
                         g.loop_fill(name, roof, outer, coll, mat, off=-0.006, step=0.06)])


# bulkhead fitting where a line leaves a bay: height off the wall, radius
GROMMET = [(-0.002, 0.014), (0.004, 0.014), (0.005, 0.011), (0.014, 0.010), (0.015, 0.0045)]
# sealing flange over the cut edge: outset from the outline, height off the skin
FLANGE = [(0.017, -0.0015), (0.016, 0.0025), (0.002, 0.0042), (-0.004, 0.0038), (-0.0085, 0.0005), (-0.0085, -0.012),
          (-0.0062, -0.013)]


# ---------------------------------------------------------------- wheels (axle along Y, outer face at +Y)
def tyre(name, radius, width, rim, grooves, squash, coll, seg=144):
    """Tyre with circumferential grooves and a flat contact patch squash above the nominal radius."""
    n_exp, half = 2.7, width / 2
    r_c = rim + 0.50 * (radius - rim)
    top = lambda y: r_c + (radius - r_c) * (1 - abs(y / half) ** n_exp) ** (1 / n_exp)  # noqa: E731
    gw, gd = 0.0036, 0.007 * radius / 0.432 + 0.001
    side = []
    ys = {0.0} | {half * 0.62 * i / 7 for i in range(8)}
    ys = sorted(y for y in ys if all(abs(y - abs(q)) > gw + 0.002 for q in grooves))
    for q in {abs(q) for q in grooves}:
        for y, d in ((q - gw - 0.0007, 0), (q - gw, 0.0012), (q - gw * 0.7, gd), (q + gw * 0.7, gd), (q + gw, 0.0012),
                     (q + gw + 0.0007, 0)):
            if y >= 0:
                side.append((y, top(y) - d))
    side += [(y, top(y)) for y in ys]
    side.sort()
    if min(abs(q) for q in grooves) < 1e-6:
        side = [(0.0, top(0) - gd)] + [s for s in side if s[0] > 1e-6]
    for i in range(1, 15):
        t = math.radians(90) * i / 14
        y0 = half * 0.62
        y = y0 + (half - y0) * math.sin(t)
        side.append((y, top(min(y, half * 0.999999))))
    r_ridge = r_c + 0.30 * (radius - r_c)
    side = [(y + (0.0012 if abs(r - r_ridge) < 0.004 else 0), r) for y, r in side]
    for i in range(1, 11):
        t = math.radians(90) * i / 10
        side.append((half * (0.76 + 0.24 * math.cos(t)), r_c - (r_c - rim) * math.sin(t) ** 1.15))
    prof = [(-y, r) for y, r in side[::-1] if y > 1e-9] + side
    ob = g.revolve(name, prof, coll, M.mat("rubber"), axis="Y", seg=seg, angle=32)
    floor = -(radius - squash)
    for v in ob.data.vertices:
        z = v.co.z
        if z < 0:
            v.co.y *= 1 + 0.05 * g.smoothstep(0.80, 1.0, -z / radius) * g.smoothstep(0.45, 0.9, abs(v.co.y) / half)
        v.co.z = max(z, floor)
    ob.data.update()
    return ob


def disc_face(name, dish, r_out, holes, thick, coll, mat):
    """Wheel web y = dish(r) with real openings; the hole walls give it its thickness."""
    s = g.Surface(lambda u, v: (u * math.cos(v / r_out), dish(u), u * math.sin(v / r_out)), flip=True)
    us = [g.lerp(0.012, r_out, i / 30) for i in range(31)]
    vs = [2 * math.pi * r_out * i / 108 for i in range(109)]
    web = g.patch(name, s, us, vs, coll, mat, holes=[g.offset_loop(h, 0.003) for h in holes])
    walls = [g.loop_frame(name, s, h, [(0.003, 0), (0.0009, -0.0009), (0, -0.003), (0, -thick)], coll, mat)
             for h in holes]
    return g.join(name, [web] + walls)


def ring_holes(count, radius, radial, tang, r_out, n=2.4):
    """Openings around a wheel web as (radius, angle * r_out) loops."""
    k = r_out / radius
    return [g.superellipse(radius, 2 * math.pi * r_out * (i + 0.5) / count, radial, tang * k, n, 28)
            for i in range(count)]


def rim_barrel(name, rim, half, coll, mat):
    """Two-flange rim as a closed revolved section."""
    f = rim + 0.021
    prof = [(half, f - 0.004), (half - 0.003, f), (half - 0.008, f), (half - 0.012, f - 0.005),
            (half - 0.014, rim + 0.002),
            (half - 0.03, rim - 0.001), (0, rim - 0.012), (-half + 0.03, rim - 0.001), (-half + 0.014, rim + 0.002),
            (-half + 0.012, f - 0.005), (-half + 0.008, f), (-half + 0.003, f), (-half, f - 0.004),
            (-half, rim + 0.004), (-half + 0.006, rim - 0.008), (-half + 0.03, rim - 0.014), (0, rim - 0.022),
            (half - 0.03, rim - 0.014), (half - 0.006, rim - 0.008), (half, rim + 0.004)]
    return g.revolve(name, prof, coll, mat, axis="Y", seg=96, closed=True, angle=30)


def main_wheel(coll):
    silver, dark, steel = M.custom("wheel_silver", (0.66, 0.67, 0.69), 0.34, 0.85), M.mat("gap"), M.mat("aluminium")
    half = P.MG_TYRE_W * 0.40
    dish = g.Pchip([0, 0.066, 0.085, 0.105, 0.150, 0.190, 0.212, 0.222],
                   [0.066, 0.066, 0.056, 0.046, 0.040, 0.050, 0.076, 0.082])
    y = Vector((0, 1, 0))
    obs = [rim_barrel("gear_main_rim", MG_RIM, half, coll, silver),
           disc_face("gear_main_web", dish, 0.219, ring_holes(16, 0.158, 0.064, 0.021, 0.219, 3.0), 0.016, coll,
                     silver),
           bolts("gear_main_tie_bolts", y * 0.046, y, 0.112, 16, 0.0085, 0.011, coll, steel),
           bolts("gear_main_rim_bolts", y * 0.0565, y, 0.198, 16, 0.0055, 0.006, coll, steel),
           lathe("gear_main_hubcap", (0, 0, 0), y, [(0.058, 0.060), (0.070, 0.060), (0.074, 0.057), (0.084, 0.050),
                 (0.088, 0.044), (0.090, 0.024), (0.096, 0.022), (0.098, 0.018), (0.098, 0.0)], coll, silver, 48),
           bolts("gear_main_cap_bolts", y * 0.0855, y, 0.047, 8, 0.004, 0.004, coll, steel)]
    q = math.radians(11.25)
    v = Vector((0.176 * math.cos(q), 0.010, 0.176 * math.sin(q)))   # through a web opening
    obs.append(rod("gear_main_valve", v, v + Vector((0, 0.064, 0)), 0.0045, coll, steel, 10))
    # dark heat shield behind the web so that the openings read as depth
    obs.append(lathe("gear_main_shield", (0, 0, 0), y, [(0.012, 0.05), (0.012, 0.207), (-0.09, 0.210)], coll, dark,
                     64))
    return g.join("gear_main_wheel", obs)


def main_brake(coll):
    """Brake pack in the inboard side of the wheel, facing the leg (-Y in wheel axes)."""
    grey, dark = M.mat("steel_dark"), M.mat("composite_black")
    alu, white = M.mat("aluminium"), M.mat("gear_white")
    y = Vector((0, -1, 0))
    prof = [(0.0, 0.10)]
    for i in range(6):   # carbon stack
        a = 0.004 + 0.0125 * i
        prof += [(a, 0.176), (a, 0.199), (a + 0.0085, 0.199), (a + 0.0085, 0.176)]
    obs = [lathe("gear_brake_stack", (0, 0, 0), y, prof + [(0.079, 0.10)], coll, dark, 72, 30),
           lathe("gear_brake_housing", (0, 0, 0), y, [(0.079, 0.040), (0.079, 0.182), (0.081, 0.185), (0.089, 0.185),
                 (0.092, 0.182), (0.094, 0.150), (0.098, 0.146), (0.098, 0.082), (0.112, 0.072), (0.114, 0.050)],
                 coll, white, 72, 30)]
    for k in range(7):
        q = 2 * math.pi * (k + 0.5) / 7
        c = Vector((0.148 * math.cos(q), 0, 0.148 * math.sin(q)))
        obs.append(lathe("gear_brake_piston", c, c + y, [(0.09, 0.025), (0.106, 0.025), (0.109, 0.022),
                                                         (0.110, 0.014),
                         (0.114, 0.012), (0.115, 0)], coll, alu, 24))
    obs.append(bolts("gear_brake_bolts", y * 0.092, y, 0.170, 14, 0.005, 0.006, coll, grey))
    return g.join("gear_main_brake", obs)


def nose_wheel(coll):
    silver, steel = M.custom("wheel_silver", (0.66, 0.67, 0.69), 0.34, 0.85), M.mat("aluminium")
    half = P.NG_TYRE_W * 0.38
    y = Vector((0, 1, 0))
    dish = g.Pchip([0, 0.034, 0.048, 0.062, 0.095, 0.112, 0.125], [0.044, 0.044, 0.036, 0.028, 0.026, 0.040, 0.050])
    back = g.Pchip([0, 0.05, 0.095, 0.125], [-0.040, -0.040, -0.034, -0.046])
    obs = [rim_barrel("gear_nose_rim", NG_RIM, half, coll, silver),
           disc_face("gear_nose_web", dish, 0.1185, ring_holes(10, 0.082, 0.026, 0.032, 0.1185), 0.012, coll, silver),
           lathe("gear_nose_web_back", (0, 0, 0), y, [(back(r), r) for r in (0.02, 0.035, 0.05, 0.07, 0.09, 0.105,
                                                                             0.121)],
                 coll, silver, 64),
           lathe("gear_nose_core", (0, 0, 0), y, [(0.008, 0.02), (0.008, 0.118)], coll, M.mat("gap"), 48),
           bolts("gear_nose_tie_bolts", y * 0.0285, y, 0.057, 10, 0.006, 0.009, coll, steel, 0.5),
           bolts("gear_nose_back_bolts", y * -0.0345, -y, 0.098, 10, 0.006, 0.007, coll, steel, 0.5),
           lathe("gear_nose_hubcap", (0, 0, 0), y, [(0.036, 0.035), (0.050, 0.035), (0.054, 0.032), (0.062, 0.026),
                 (0.064, 0.016), (0.070, 0.014), (0.071, 0.010), (0.071, 0)], coll, silver, 40),
           bolts("gear_nose_cap_bolts", y * 0.0535, y, 0.0295, 6, 0.003, 0.004, coll, steel)]
    return g.join("gear_nose_wheel", obs)


# ---------------------------------------------------------------- nose gear
NG_TOP, NG_BOT = Vector((2.545, 0, -0.97)), Vector((2.43, 0, -2.42))
NB_X0, NB_X1, NB_Y = P.NOSE_BAY[0] + 0.007, P.NOSE_BAY[1] - 0.007, P.NOSE_BAY[2] - 0.007   # inner wall faces
KEEL = g.Surface(lambda u, w: P.FUS.fn(u, P.FUS.v(180) + w))   # w > 0 is port


def keel_w(x, y):
    """Keel surface parameter where the skin is y to port of the centreline."""
    lo, hi = 0.0, 1.2
    for _ in range(40):
        mid = (lo + hi) / 2
        if -P.FUS.fn(x, P.FUS.v(180) + mid)[1] < y:
            lo = mid
        else:
            hi = mid
    return (lo + hi) / 2


def keel_z(x, y):
    return P.FUS.fn(x, P.FUS.v(180) + keel_w(x, abs(y)))[2]


def nose_bay(c):
    """Wheel well with frames, stringers and lines, and the flange around the cut in the skin."""
    outline, roof = P.nose_bay_outline(), P.NOSE_BAY_Z
    bay_box("gear_nose_bay", outline, keel_z, lambda x, y: roof, c)
    loop = [(x, -math.copysign(keel_w(x, abs(y)), y)) for x, y in outline]
    g.loop_frame("gear_nose_bay_flange", KEEL, loop, FLANGE, c, M.mat("paint_white"))
    paint, alu, ti = bay_paint(), M.mat("aluminium"), M.mat("titanium")
    obs = []
    for x in (2.33, 2.74, 2.93, 3.12, 3.33):
        obs.append(g.rbox("gear_bay_rib", (x, 0, roof - 0.009), (0.022, 2 * NB_Y - 0.004, 0.022), c, paint, r=0.004))
        z = keel_z(x, NB_Y) + 0.075
        for s in (-1, 1):
            obs.append(g.rbox("gear_bay_rib", (x, s * (NB_Y - 0.007), (roof + z) / 2), (0.022, 0.018, roof - z), c,
                              paint, r=0.004))
    for s in (-1, 1):
        obs.append(beam("gear_bay_stringer", [(Vector((x, s * (NB_Y - 0.004), keel_z(x, NB_Y) + 0.050)), 0.012, 0.022)
                                              for x in grid(2.27, 3.35, 0.12)], (0, 1, 0), c, paint))
        obs.append(g.rbox("gear_bay_stringer", (2.81, s * 0.115, roof - 0.005), (1.10, 0.022, 0.014), c, paint,
                          r=0.004))
        for k, z in enumerate((-0.925, -0.945, -0.965)):
            y = s * (NB_Y - 0.022)
            pts = [(NB_X0, y, z), (2.45, y, z), (2.95, y, z), (NB_X1, y, z)]
            obs.append(g.tube("gear_bay_line", pts, 0.0042 if k else 0.0055, c, ti if k == 1 else alu, seg=10))
            for x in (NB_X0 + 0.008, NB_X1 - 0.008):
                obs.append(pin("gear_bay_union", (x, y, z), 0.009, 0.0085, c, alu, axis=(1, 0, 0), seg=6))
        for x in (2.43, 2.835, 3.225):
            obs.append(g.rbox("gear_bay_clip", (x, s * (NB_Y - 0.013), -0.945), (0.016, 0.028, 0.058), c, alu,
                              r=0.003))
    obs.append(g.rbox("gear_bay_box", (3.390, -0.02, -1.02), (0.05, 0.15, 0.11), c, M.mat("plastic_grey"), r=0.006))
    g.join("gear_nose_bay_structure", obs)


def nose_brace():
    """Drag brace stations: pick-up on the leg, folding joint, shaft in the bay, lock link anchor."""
    low = NG_TOP.lerp(NG_BOT, (-1.79 - NG_TOP.z) / (NG_BOT.z - NG_TOP.z)) + Vector((0.012, 0, 0))
    top = Vector((3.25, 0, -1.10))
    return low, low.lerp(top, 0.52) + Vector((0, 0, -0.008)), top, Vector((2.97, 0, -0.925))


def door_passage(p, q, y, r, room, th):
    """x range a rod of radius r from p to q needs through a closed door of thickness th, y off the centreline."""
    k = (q.x - p.x) / (q.z - p.z)
    x = p.x
    for _ in range(5):
        x = p.x + (keel_z(x, y) - p.z) * k
    e = r * math.sqrt(1 + k * k) + room
    return x - e, x + th * k + e


def nose_doors(c):
    """Side doors, closed again after extension: flush leaves with openings for the leg, braces and lock link."""
    white, inner, alu, dark = M.mat("paint_white"), M.mat("gear_white"), M.mat("aluminium"), M.mat("steel_dark")
    _, mid, top, lock = nose_brace()
    th, r, gap = 0.013, 0.0015, 0.0015
    xf, xl, xa = 2.36, 2.70, P.NOSE_BAY[1] - 0.0115      # front edge, aft end of the leg opening, aft edge
    yl, yo = 0.105, P.NOSE_BAY[2] - 0.0095               # half width of the leg opening, outer edge
    n0, n1 = door_passage(mid, lock, 0, 0.013, 0.014, th)
    b0, b1 = door_passage(mid, top, 0.088, 0.0185, 0.013, th)
    on_keel = lambda pts: [(x, keel_w(x, y)) for x, y in g.resample(pts, 0.02)]  # noqa: E731
    outline = on_keel(g.rounded_poly(
        [(xf, yl), (xf, yo), (xa, yo), (xa, gap), (n1, gap), (n1, 0.027), (n0, 0.027), (n0, gap), (xl, gap),
         (xl, yl)],
        [0.015, 0.02, P.NOSE_BAY_R - 0.0115, 0.004, 0.004, 0.012, 0.012, 0.004, 0.02, 0.05], 5))
    slot = on_keel(g.rounded_rect((b0 + b1) / 2, 0.088, b1 - b0, 0.063, 0.028, 6))
    edge, hole, nm = g.offset_loop(outline, -r), g.offset_loop(slot, r), "gear_nose_door_L"
    us, vs = grid(xf - 0.01, xa + 0.01, 0.05), grid(-0.01, max(w for _, w in outline) + 0.01, 0.04)
    leaf = [g.patch(nm, KEEL, us, vs, c, mat, holes=[hole], regions=[(edge, 0)], off=off, flip=flip,
                    keep=lambda u, v: g.in_poly((u, v), edge))
            for off, mat, flip in ((0.0, white, False), (-th, inner, True))]
    rubber = M.mat("composite_black")
    for lp, s in ((outline, 1), (slot, -1)):
        leaf.append(g.loop_frame(nm, KEEL, lp, [(-s * r, 0), (0, -r), (0, r - th), (-s * r, -th)], c, white))
        leaf.append(g.loop_frame(nm, KEEL, lp, [(-s * 0.002, -0.004), (s * 0.0014, -0.004), (s * 0.0014, -0.009),
                                                (-s * 0.002, -0.009)], c, rubber, closed_profile=True))
    pt = lambda x, y, h: KEEL.pt(x, keel_w(x, y), -th - h)  # noqa: E731  (h above the inner face)
    for x, y0, y1 in ((2.53, 0.115, 0.165), (2.78, 0.02, 0.165), (3.21, 0.02, 0.165), (3.365, 0.02, 0.150)):
        ys = [g.lerp(y0, y1, k / 6) for k in range(7)]
        leaf.append(g.loft(nm, [[pt(x + d, y, h) for d, row in ((-0.007, ys), (0.007, ys[::-1])) for y in row]
                                for h in (-0.001, 0.012)], c, inner, angle=40))
    # goose-neck hinges inside, knuckles in the outer gap, closing rod
    arms = []
    for x in (2.47, 2.84, 3.28):
        hub = Vector((x, -NB_Y + 0.022, keel_z(x, NB_Y) + 0.050))
        arms.append(g.rbox(nm, hub + Vector((0, -0.012, 0)), (0.040, 0.026, 0.030), c, alu, r=0.004))
        arms.append(beam(nm, [(hub, 0.018, 0.016), (hub + Vector((0, 0.014, -0.018)), 0.018, 0.014),
                              (pt(x, 0.150, 0.005), 0.018, 0.012), (pt(x, 0.128, 0.003), 0.018, 0.010)],
                         (1, 0, 0), c, alu))
        arms.append(pin(nm, hub, 0.026, 0.006, c, dark, axis=(1, 0, 0), seg=12))
        for k in (-1, 0, 1):
            ends = [KEEL.pt(q, keel_w(q, yo + 0.0016), 0.0004) for q in (x + 0.021 * k - 0.010,
                                                                         x + 0.021 * k + 0.010)]
            arms.append(rod(nm, *ends, 0.0040, c, alu, 12))
    p, q = pt(2.80, 0.120, 0.008), Vector((2.82, -NB_Y + 0.011, -1.10))
    arms += [rod(nm, p, q, 0.007, c, alu, 12)] + [pin(nm, e, 0.011, 0.0115, c, dark, axis=(1, 0, 0),
                                                      seg=16) for e in (p, q)]
    obs = [g.join(nm, leaf), g.join("gear_nose_door_hinges_L", arms),
           dots("gear_nose_door_screws_L", KEEL, g.offset_loop(outline, -0.014)[::3], 0.0025, c, alu)]
    for ob in obs:
        g.mirror_y(ob, coll=c)


def lamp(name, pos, aim, r, c):
    """Sealed-beam lamp: housing, bright reflector, bulb and lens."""
    p, t = Vector(pos), Vector(aim).normalized()
    q = p + t
    obs = [lathe(name, p, q, [(-0.050, 0), (-0.050, r * 0.35), (-0.035, r * 0.72), (-0.012, r), (0.012, r),
                              (0.014, r - 0.002),
                              (0.014, r - 0.006), (0.009, r - 0.007)], c, M.mat("gear_white"), 40),
           lathe(name, p, q, [(0.009, r - 0.007), (-0.006, r * 0.72), (-0.018, r * 0.38), (-0.022, 0)], c,
                 M.mat("chrome"), 40, 60),
           lathe(name, p, q, [(-0.022, 0.0025), (-0.013, 0.0035), (-0.010, 0.0025), (-0.009, 0)], c,
                 M.mat("light_white"), 16),
           lathe(name, p, q, [(0.0085, r - 0.0065), (0.0125, r * 0.7), (0.0145, r * 0.35), (0.015, 0)], c,
                 M.mat("light_lens"), 40, 60)]
    return obs


def nose_gear(c):
    white, chrome, alu = M.mat("gear_white"), M.mat("chrome"), M.mat("aluminium")
    rubber, white_p = M.mat("composite_black"), M.mat("paint_white")
    axis = (NG_BOT - NG_TOP).normalized()

    def on(z):
        return NG_TOP + axis * ((z - NG_TOP.z) / axis.z)

    def along(z):
        return (z - NG_TOP.z) / axis.z

    nose_bay(c)
    nose_doors(c)

    # oleo: outer cylinder with collars, polished piston, axle block
    d = along
    cyl = [(0, 0), (0, 0.050), (0.006, 0.056), (0.012, 0.058), (0.02, 0.074), (0.10, 0.074), (0.112, 0.064),
           (d(-1.31), 0.064), (d(-1.325), 0.056), (d(-1.70), 0.056), (d(-1.705), 0.060),
           (d(-1.72), 0.066),
           (d(-1.80), 0.066), (d(-1.812), 0.060), (d(-1.815), 0.057), (d(-1.875), 0.057), (d(-1.878), 0.064),
           (d(-1.885), 0.068), (d(-1.965), 0.068), (d(-1.975), 0.064), (d(-1.985), 0.055), (d(-2.0), 0.052),
           (d(-2.0), 0.03)]
    strut = [lathe("gear_nose_cylinder", NG_TOP, NG_BOT, cyl, c, white, 48),
             bolts("gear_nose_gland_bolts", on(-1.965), axis, 0.0605, 12, 0.004, 0.0055, c, alu)]
    piv = on(-1.03)
    strut.append(pin("gear_nose_trunnion", piv, NB_Y, 0.030, c, white, seg=32))
    for s in (-1, 1):   # trunnion bearings on the bay walls
        q = Vector((piv.x, s * NB_Y, piv.z))
        strut += [lathe("gear_nose_trunnion_bearing", q, q + Vector((0, -s, 0)), [(-0.002, 0.060), (0.012, 0.060),
                        (0.016, 0.056), (0.018, 0.044), (0.040, 0.042), (0.044, 0.038), (0.044, 0.029)], c, white,
                        40),
                  bolts("gear_nose_trunnion_bolts", q + Vector((0, -s * 0.0155, 0)), (0, -s, 0), 0.0505, 6, 0.0055,
                        0.006, c, alu)]
    g.join("gear_nose_strut", strut)
    # retraction actuator beside the lock link
    a0, a1 = Vector((3.05, 0.055, -0.915)), on(-1.17) + Vector((0.098, 0.055, 0))
    n = (a1 - a0).length
    g.join("gear_nose_actuator", [
        lathe("gear_nose_act", a0, a1, [(0.0, 0.012), (0.02, 0.022), (0.03, 0.026), (n * 0.62, 0.026),
                                        (n * 0.62 + 0.004, 0.030),
                                        (n * 0.62 + 0.024, 0.030), (n * 0.62 + 0.028, 0.026),
                                        (n * 0.62 + 0.028, 0.012)],
              c, white, 32),
        lathe("gear_nose_act_rod", a0, a1, [(n * 0.6, 0.0125), (n - 0.012, 0.0125)], c, chrome, 24),
        pin("gear_nose_act_eye", a0, 0.014, 0.020, c, white), pin("gear_nose_act_eye", a1, 0.014, 0.019, c, white),
        pin("gear_nose_act_pin", a0, 0.032, 0.008, c, alu, seg=16),
                                  pin("gear_nose_act_pin", a1, 0.032, 0.008, c, alu, seg=16)]
        + [beam("gear_nose_act_bracket", [(a0 + Vector((0, s * 0.021, 0.060)), 0.010, 0.075),
                                          (a0 + Vector((0, s * 0.021, 0)), 0.010, 0.046),
                                          (a0 + Vector((0, s * 0.021, -0.022)), 0.010, 0.022)], (0, 1, 0), c,
                white) for s in (-1, 1)]
        + [beam("gear_nose_act_lug", [(on(-1.17) + Vector((0.020, 0.025 + s * 0.021, 0)), 0.010, 0.080),
                                      (a1 + Vector((0, s * 0.021, 0)), 0.010, 0.042),
                                      (a1 + Vector((0.020, s * 0.021, 0)), 0.010, 0.020)],
                (0, 1, 0), c, white) for s in (-1, 1)])
    lathe("gear_nose_piston", NG_TOP, NG_BOT, [(d(-1.99), 0.040), (d(-2.36), 0.040)], c, chrome, 48)
    lathe("gear_nose_scraper", NG_TOP, NG_BOT, [(d(-1.998), 0.0405), (d(-1.998), 0.048), (d(-2.006), 0.048),
                                               (d(-2.010), 0.0405)], c, rubber, 40)
    ax = NG_AXLE
    fork = [lathe("gear_nose_fork", NG_TOP, NG_BOT, [(d(-2.318), 0.0405), (d(-2.318), 0.048), (d(-2.325), 0.052),
                                                    (d(-2.36), 0.053), (d(-2.40), 0.050), (d(-2.46), 0.046),
                                                     (d(-2.49), 0.036),
                                                    (d(-2.50), 0.0)], c, white, 40),
            beam("gear_nose_axle_block", [(on(-2.36) + Vector((0.0, 0, 0.0)), 0.06, 0.07),
                                          (on(-2.42) + Vector((0.012, 0, 0)), 0.09, 0.085),
                                          (ax + Vector((0, 0, 0.0)), 0.13, 0.092),
                                          (ax + Vector((0.004, 0, -0.045)), 0.12, 0.075),
                                          (ax + Vector((0.004, 0, -0.052)), 0.10, 0.055)], (0, 1, 0), c, white),
            pin("gear_nose_axle", ax, P.NG_TRACK / 2 + 0.03, 0.026, c, white)]
    for s in (-1, 1):
        fork.append(lathe("gear_nose_axle_collar", ax, ax + Vector((0, s, 0)),
                          [(0.06, 0.044), (0.072, 0.044), (0.078, 0.038),
                           (0.135, 0.036)], c, white, 32))
    # towing lug with pin and ring
    f = ax + Vector((-0.062, 0, 0.004))
    for s in (-1, 1):
        fork.append(beam("gear_nose_tow_lug", [(ax + Vector((-0.02, s * 0.026, 0.004)), 0.012, 0.055),
                                               (f + Vector((0.0, s * 0.026, 0)), 0.012, 0.046),
                                               (f + Vector((-0.02, s * 0.026, 0)), 0.012, 0.026)], (0, 1, 0), c,
                         white))
    g.join("gear_nose_axle", fork)
    ring = [f + Vector((-0.024 + 0.030 * math.cos(q) - 0.006, 0, 0.030 * math.sin(q) - 0.012))
            for q in (2 * math.pi * i / 28 for i in range(28))]
    g.join("gear_nose_tow_ring", [g.tube("gear_nose_tow_ring", ring, 0.0055, c, alu, seg=10, closed=True),
                                  pin("gear_nose_tow_pin", f, 0.042, 0.008, c, alu, seg=16)])

    # torque links ahead of the strut
    a, b = on(-1.925) + Vector((-0.082, 0, 0)), on(-2.375) + Vector((-0.070, 0, 0))
    k = (a + b) / 2 + Vector((-0.150, 0, -0.012))
    links = []
    for root, base, s in ((a, on(-1.925), 1), (b, on(-2.375), -1)):
        apex = k + Vector((0, 0, 0.0))
        for q in (-1, 1):
            links.append(beam("gear_nose_link", [(root + Vector((0, q * 0.040, 0)), 0.016, 0.034),
                                                 (root.lerp(apex, 0.5) + Vector((0, q * 0.028, 0)), 0.013, 0.027),
                                                 (apex + Vector((0, q * (0.012 if s > 0 else 0.027), 0)), 0.013,
                                                  0.024)],
                              (0, 1, 0), c, white))
            links.append(beam("gear_nose_link_lug", [(base + Vector((0, q * 0.022, 0)), 0.014, 0.05),
                                                     (root + Vector((0, q * 0.022, 0)), 0.014, 0.036),
                                                     (root + Vector((-0.017, q * 0.022, 0)), 0.014, 0.020)],
                              (0, 1, 0), c, white))
        m = root.lerp(apex, 0.45)
        links.append(beam("gear_nose_link_web", [(m + Vector((0, -0.030, 0)), 0.02, 0.012),
                                                 (m + Vector((0, 0.030, 0)), 0.02, 0.012)],
                          (apex - root).normalized(), c, white))
        links.append(pin("gear_nose_link_eye", root, 0.049, 0.0175, c, white))
        links.append(pin("gear_nose_link_pin", root, 0.056, 0.009, c, alu, seg=16))
    links += [pin("gear_nose_link_eye", k, 0.036, 0.0165, c, white),
              pin("gear_nose_link_pin", k, 0.044, 0.008, c, alu, seg=16)]
    g.join("gear_nose_torque_links", links)

    # steering collar actuators
    st = on(-1.76) + Vector((-0.082, 0, 0))
    steer = [beam("gear_nose_steer_block", [(on(-1.76), 0.10, 0.07), (st, 0.10, 0.068),
                                            (st + Vector((-0.024, 0, 0)), 0.085, 0.05)],
                  (0, 1, 0), c, white),
             lathe("gear_nose_steer_cyl", st + Vector((0, -0.165, 0)), st + Vector((0, 0.165, 0)),
                   [(0, 0), (0, 0.022), (0.004, 0.026), (0.03, 0.026), (0.034, 0.030), (0.12, 0.030), (0.21, 0.030),
                    (0.296, 0.030), (0.30, 0.026), (0.326, 0.026), (0.33, 0.022), (0.33, 0)], c, white, 32)]
    for s in (-1, 1):
        e = st + Vector((0, s * 0.10, 0.028))
        steer += [rod("gear_nose_steer_port", e, e + Vector((0, 0, 0.02)), 0.008, c, alu, 12),
                  bolts("gear_nose_steer_bolts", st + Vector((0, s * 0.164, 0)), (0, s, 0), 0.015, 5, 0.0035, 0.004,
                        c, alu)]
    g.join("gear_nose_steering", steer)

    # twin drag braces with a folding joint, cross tubes and the lock link
    brace = []
    low, mid, top, lk = nose_brace()
    for s in (-1, 1):
        o = Vector((0, s * 0.088, 0))
        for p, q in ((low, mid), (mid, top)):
            u = (q - p).normalized()
            n = (q - p).length
            brace.append(lathe("gear_nose_brace", p + o, q + o,
                               [(0, 0.012), (0.018, 0.013), (0.045, 0.0185), (n - 0.045, 0.0185),
                                                                (n - 0.018, 0.013), (n, 0.012)], c, white, 24))
            for e in (p + u * 0.0, q):
                brace.append(pin("gear_nose_brace_eye", e + o, 0.017, 0.024, c, white))
        brace.append(pin("gear_nose_brace_bolt", mid + o, 0.024, 0.010, c, alu, seg=16))
        # shaft bearing on the bay wall and a clevis from the roof beside each brace
        q = Vector((top.x, s * NB_Y, top.z))
        brace += [lathe("gear_nose_brace_bearing", q, q + Vector((0, -s, 0)),
                        [(-0.002, 0.044), (0.010, 0.044), (0.013, 0.041),
                        (0.014, 0.030), (0.030, 0.028), (0.032, 0.017)], c, white, 32),
                  bolts("gear_nose_brace_bearing_bolts", q + Vector((0, -s * 0.0125, 0)), (0, -s, 0), 0.036, 5, 0.004,
                        0.005,
                        c, alu)]
        e = top + Vector((0, s * 0.056, 0))
        brace.append(beam("gear_nose_brace_fitting", [(Vector((e.x + 0.02, e.y, P.NOSE_BAY_Z + 0.003)), 0.016, 0.16),
                                                      (e + Vector((0.012, 0, 0.12)), 0.016, 0.10),
                                                      (e, 0.016, 0.066), (e + Vector((0, 0, -0.032)), 0.016, 0.030)],
                          (0, 1, 0), c, white))
    brace.append(pin("gear_nose_brace_shaft", top, NB_Y, 0.015, c, alu))
    brace += [pin("gear_nose_brace_tube", low, 0.112, 0.016, c, white),
              pin("gear_nose_brace_tube", mid, 0.10, 0.013, c, white),
              pin("gear_nose_brace_bolt", low, 0.12, 0.009, c, alu, seg=16)]
    for s in (-1, 1):
        o = Vector((0, s * 0.020, 0))
        brace.append(beam("gear_nose_lock_bracket", [(lk + o + Vector((0, 0, 0.068)), 0.010, 0.07),
                                                     (lk + o, 0.010, 0.040),
                                                     (lk + o + Vector((0, 0, -0.020)), 0.010, 0.020)], (0, 1, 0), c,
                          white))
    brace += [pin("gear_nose_lock_eye", lk, 0.014, 0.019, c, white),
              pin("gear_nose_brace_bolt", lk, 0.030, 0.007, c, alu, seg=16)]
    brace += [rod("gear_nose_lock_link", mid, lk, 0.013, c, white),
              pin("gear_nose_lock_eye", mid, 0.022, 0.021, c, white)]
    m = low.lerp(mid, 0.5)
    brace.append(beam("gear_nose_brace_web", [(m + Vector((0, -0.088, 0)), 0.03, 0.012),
                                              (m + Vector((0, 0.088, 0)), 0.03, 0.012)],
                      (mid - low).normalized(), c, white))
    g.join("gear_nose_drag_brace", brace)

    # leg door ahead of the strut and the taxi lights below it
    rings, z0, z1, r = [], keel_z(2.31, 0) - 0.040, -1.545, 0.04
    for z in [g.lerp(z0, z1 + r, i / 9) for i in range(9)] + [z1 + r * (1 - math.sin(math.pi / 2 * i / 9)) for i in range(10)]:
        t = (z - z0) / (z1 - z0)
        half = 0.155 - 0.045 * t ** 2 - r * (1 - math.sqrt(1 - max(1 - (z - z1) / r, 0) ** 2))
        x = 2.31 - 0.028 * t
        w = [g.lerp(-1, 1, j / 16) for j in range(17)]
        f1 = [Vector((x + 0.045 * (half * q / 0.155) ** 2, half * q, z)) for q in w]
        f2 = [p + Vector((0.011, 0, 0)) for p in f1[::-1]]
        rings.append(f1 + f2)
    g.loft("gear_nose_leg_door", rings, c, white_p, angle=40)
    arms = []
    for z in (z0 - 0.075, -1.49):
        for s in (-1, 1):
            p = Vector((2.31 - 0.028 * (z - z0) / (z1 - z0) + 0.045 * 0.3 + 0.008, s * 0.075, z))
            arms.append(beam("gear_nose_leg_door_arm", [(on(z) + Vector((-0.02, s * 0.03, 0)), 0.010, 0.026),
                                                        (p, 0.010, 0.022)], (0, 1, 0), c, white))
    g.join("gear_nose_leg_door_arms", arms)
    lights = []
    y0 = on(-1.62) + Vector((-0.085, 0, 0))
    lights.append(beam("gear_nose_light_bar", [(y0 + Vector((0.012, -0.12, 0)), 0.014, 0.03),
                                               (y0 + Vector((0.012, 0.12, 0)), 0.014, 0.03)],
                       (1, 0, 0), c, white))
    lights.append(beam("gear_nose_light_arm", [(on(-1.62), 0.05, 0.03), (y0 + Vector((0.012, 0, 0)), 0.04, 0.026)],
                       (0, 1, 0), c, white))
    lights.append(lathe("gear_nose_light_clamp", NG_TOP, NG_BOT,
                        [(d(-1.60), 0.055), (d(-1.60), 0.061), (d(-1.64), 0.061),
                                                                 (d(-1.64), 0.055)], c, alu, 40))
    for s in (-1, 1):
        lights += lamp("gear_nose_taxi_light", y0 + Vector((-0.040, s * 0.085, 0)), (-1, s * 0.05, -0.07), 0.056, c)
    g.join("gear_nose_taxi_lights", lights)

    # hydraulic and electrical lines
    h = []
    for s in (-1, 1):
        e = st + Vector((0, s * 0.10, 0.045))
        h.append(hose("gear_nose_hose", [e, e + Vector((0.005, s * 0.004, 0.05)),
                                         on(-1.60) + Vector((0.02, s * 0.068, 0)),
                                         on(-1.45) + Vector((0.03, s * 0.062, 0)),
                                         on(-1.33) + Vector((0.045, s * 0.07, 0)),
                                         on(-1.22) + Vector((0.064, s * 0.077, 0)),
                                         on(-1.15) + Vector((0.085, s * 0.086, 0)),
                                         Vector((2.67, s * 0.130, -1.08)), Vector((2.70, s * (NB_Y - 0.004), -1.02))],
                      0.0062, c, rubber))
    h.append(hose("gear_nose_hose", [Vector((2.70, -0.05, P.NOSE_BAY_Z - 0.004)), Vector((2.67, -0.045, -0.95)),
                                     on(-1.12) + Vector((0.080, -0.022, 0)), on(-1.30) + Vector((0.070, 0.005, 0)),
                                     on(-1.5) + Vector((0.061, 0.02, 0)),
                                     on(-1.72) + Vector((0.071, 0.02, 0)), on(-1.9) + Vector((0.075, 0.025, 0)),
                                     on(-2.08) + Vector((0.105, 0.03, 0)), on(-2.24) + Vector((0.085, 0.03, 0)),
                                     on(-2.36) + Vector((0.056, 0.02, 0)), ax + Vector((0.045, 0.02, 0.01))], 0.0045,
                  c, rubber))
    h.append(lathe("gear_nose_grommet", (2.70, -0.05, P.NOSE_BAY_Z), (2.70, -0.05, -1), GROMMET, c, alu, 20))
    for s in (-1, 1):
        q = Vector((2.70, s * NB_Y, -1.02))
        h.append(lathe("gear_nose_grommet", q, q + Vector((0, -s, 0)), GROMMET, c, alu, 20))
    for z in (-1.40, -1.55, -1.67):
        p = on(z)
        h.append(lathe("gear_nose_clamp", p - axis * 0.006, p + axis,
                       [(0, 0.055), (0, 0.0595), (0.012, 0.0595), (0.012, 0.055)], c, alu, 32))
    g.join("gear_nose_hoses", h)
    # red towing limit bands and the data plate
    red = M.custom("gear_red", (0.55, 0.02, 0.02), 0.4)
    lathe("gear_nose_tow_band", NG_TOP, NG_BOT, [(d(-1.846), 0.0572), (d(-1.846), 0.0577), (d(-1.862), 0.0577),
                                                 (d(-1.862), 0.0572)],
          c, red, 40)


# ---------------------------------------------------------------- main gear
def wing_z(x, y, upper=False):
    """Belly and wing height from the parameters, used when those parts are not in the scene."""
    y = abs(y)
    if y < 1.3 and not upper:
        return g.Pchip(*zip(*P.BELLY))(x)
    for a, b in zip(P.WING, P.WING[1:]):
        if a[0] <= y <= b[0]:
            t = (y - a[0]) / (b[0] - a[0])
            _, le, ch, z, inc, tc = (g.lerp(p, q, t) for p, q in zip(a, b))
    f = min(max((x - le) / ch, 0.0), 1.0)
    pts = g.airfoil(40, tc)
    pts = pts[40::-1] if upper else pts[40:]
    for p, q in zip(pts, pts[1:]):
        if p[0] <= f <= q[0]:
            h = g.lerp(p[1], q[1], (f - p[0]) / max(q[0] - p[0], 1e-9))
            break
    return z - math.sin(math.radians(inc)) * (x - le) + h * ch


def probe(deps, x, y, upper=False):
    """Skin height at (x, y), from below or above: the built wing or fuselage if present, otherwise the parameters."""
    lift = -P.GROUND_Z   # finished parts already sit on the lifted root
    z, d = (-0.7, -1.0) if upper else (-2.4, 1.0)
    ok, loc, _, _, ob, _ = bpy.context.scene.ray_cast(deps, Vector((x, y, z + lift)), Vector((0, 0, d)), distance=1.6)
    if ok and ob.name.startswith(("wing", "fuselage")):
        return loc.z - lift
    return wing_z(x, y, upper)


def skin_heights():
    """Height functions of the port underside and of the wing's upper side around the main gear.

    Rays pass through the leg slot, so the underside there is a smooth fit through the wing skin around it.
    """
    deps, h, ni, nj = bpy.context.evaluated_depsgraph_get(), 0.02, 108, 140
    xs, ys = [PX - 0.4 + h * i for i in range(ni)], [0.02 - h * j for j in range(nj)]
    low = np.array([[probe(deps, x, y) for y in ys] for x in xs])
    high = np.array([[probe(deps, x, y, True) if y < -1.3 else 0.0 for y in ys] for x in xs])
    slot = P.main_bay_outline(-1, 0.03)
    cx, cy = P.MAIN_BAY[0], -P.MAIN_BAY[1]
    base = lambda x, y: [(x - cx) ** a * (y - cy) ** b for a in range(4) for b in range(3)]  # noqa: E731
    ring = [(i, j) for i, x in enumerate(xs) for j, y in enumerate(ys)
            if abs(x - cx) < 0.42 and abs(y - cy) < 0.44 and not g.in_poly((x, y), slot)]
    for _ in range(2):   # second pass without fittings that stand off the skin
        fit = np.linalg.lstsq(np.array([base(xs[i], ys[j]) for i, j in ring]), np.array([low[i, j] for i, j in ring]),
                              rcond=None)[0]
        ring = [(i, j) for i, j in ring if abs(np.dot(base(xs[i], ys[j]), fit) - low[i, j]) < 0.0015]
    for i, x in enumerate(xs):
        for j, y in enumerate(ys):
            if g.in_poly((x, y), slot):
                low[i, j] = np.dot(base(x, y), fit)

    def sampler(tab):
        def f(x, y):
            a, b = min(max((x - xs[0]) / h, 0), ni - 1.001), min(max((ys[0] - y) / h, 0), nj - 1.001)
            i, j = int(a), int(b)
            return float(g.lerp(g.lerp(tab[i, j], tab[i + 1, j], a - i),
                                g.lerp(tab[i, j + 1], tab[i + 1, j + 1], a - i),
                                b - j))
        return f
    return sampler(low), sampler(high)


def main_bay(c, zw, roof):
    """Leg slot in the wing root: box, frames, lines and the flange around the cut."""
    x0, y0, sx, sy, _ = P.MAIN_BAY
    outline = P.main_bay_outline(-1)
    under = g.Surface(lambda u, v: (u, v, zw(u, v)), flip=True)
    bay_box("gear_main_bay_L", outline, zw, roof, c)
    g.loop_frame("gear_main_bay_flange_L", under, outline, FLANGE, c, M.mat("paint_white"))
    paint, alu = bay_paint(), M.mat("aluminium")
    ya, yb = -y0 - sy / 2 + 0.007, -y0 + sy / 2 - 0.007     # outboard and inboard wall
    xa, xb = x0 - sx / 2 + 0.007, x0 + sx / 2 - 0.007
    obs = []
    for x in (x0 - 0.12, x0 + 0.05, x0 + 0.20):
        obs.append(beam("gear_main_bay_rib", [(Vector((x, y, roof(x, y) - 0.005)), 0.016, 0.018)
                                              for y in grid(ya + 0.012, yb - 0.012, 0.08)], (1, 0, 0), c, paint))
        for y in (ya + 0.004, yb - 0.004):
            z0, z1 = zw(x, y) + 0.016, roof(x, y) - 0.016
            obs.append(g.rbox("gear_main_bay_rib", (x, y, (z0 + z1) / 2), (0.016, 0.014, z1 - z0), c, paint, r=0.003))
    for y in (-2.20, -1.86, -1.70):
        obs.append(beam("gear_main_bay_stringer", [(Vector((x, y, roof(x, y) - 0.003)), 0.018, 0.012)
                                                   for x in grid(xa + 0.012, xb - 0.012, 0.08)], (0, 1, 0), c, paint))
    for k in range(3):
        y = yb - 0.030 - 0.016 * k
        obs.append(g.tube("gear_main_bay_line", [(x, y, roof(x, y) - 0.022) for x in grid(xa, xb, 0.06)],
                          0.0042, c, alu if k != 1 else M.mat("titanium"), seg=10))
    for x in (x0 - 0.04, x0 + 0.12):
        obs.append(g.rbox("gear_main_bay_clip", (x, yb - 0.046, roof(x, yb - 0.046) - 0.014), (0.014, 0.052, 0.030),
                          c, alu,
                          r=0.003))
    g.join("gear_main_bay_structure_L", obs)


def main_gear(c, zw, zu):
    """Port leg. zw(x, y) is the wing underside, zu(x, y) the upper side."""
    roof = lambda x, y: min(zw(x, y) + P.MAIN_BAY_DEPTH, zu(x, y) - 0.024)  # noqa: E731
    main_bay(c, zw, roof)
    white, chrome, alu, dark = M.mat("gear_white"), M.mat("chrome"), M.mat("aluminium"), M.mat("steel_dark")
    rubber, V = M.mat("composite_black"), Vector
    ax = MG_AXLE
    top, knee = V((P.MG_PIVOT_X, MY, zw(P.MG_PIVOT_X, MY) + 0.062)), V((PX + 0.23, MY, -2.215))
    t = (knee - top).normalized()
    side = V((0, 1, 0))
    fore = side.cross(t)
    fore = fore if fore.x < 0 else -fore

    def on(z):
        return top + t * ((z - top.z) / t.z)

    def d(z):
        return (z - top.z) / t.z

    # leg: trunnion, barrel with collars, clevis at the knee
    leg = [rod("gear_main_trunnion", V((BX - 0.252, MY, top.z)), V((BX + 0.252, MY, top.z)), 0.040, c, white, 32),
           lathe("gear_main_barrel", top, knee, [(-0.03, 0.05), (-0.03, 0.082), (-0.02, 0.092), (d(-1.44), 0.092),
                                                 (d(-1.465), 0.078), (d(-1.50), 0.074),
                 (d(-1.505), 0.080), (d(-1.515), 0.083), (d(-1.60), 0.083), (d(-1.61), 0.080), (d(-1.615), 0.074),
                 (d(-1.80), 0.071), (d(-1.805), 0.077), (d(-1.815), 0.080), (d(-1.885), 0.080), (d(-1.895), 0.077),
                 (d(-1.90), 0.070), (d(-2.04), 0.068), (d(-2.09), 0.055), (d(-2.10), 0.0)], c, white, 48)]
    for s in (-1, 1):   # trunnion bearings hanging from the slot roof, end caps on the walls
        q = top + V((s * 0.165, 0, 0))
        leg.append(lathe("gear_main_bearing", q, q + V((1, 0, 0)),
                         [(-0.030, 0.039), (-0.030, 0.054), (-0.026, 0.058), (0.026, 0.058), (0.030, 0.054),
                          (0.030, 0.039)],
                         c, white, 40))
        zr = min(roof(q.x + 0.025, MY + k * 0.1) for k in (-1, 0, 1))
        leg.append(beam("gear_main_bearing_block", [(V((q.x, MY, zr + 0.004)), 0.046, 0.22),
                                                    (V((q.x, MY, zr - 0.012)), 0.046, 0.21),
                                                    (V((q.x, MY, zr - 0.0135)), 0.044, 0.135),
                                                    (q + V((0, 0, 0.02)), 0.046, 0.115), (q, 0.046, 0.108)],
                        (1, 0, 0), c, white))
        leg += [bolts("gear_main_bearing_bolts", V((q.x, MY + k * 0.088, zr - 0.013)), (0, 0, -1), 0.0, 1, 0.010,
                      0.009, c, alu)
                for k in (-1, 1)]
        e = V((BX + s * 0.2525, MY, top.z))
        leg.append(lathe("gear_main_trunnion_cap", e, e + V((-s, 0, 0)),
                         [(0, 0.052), (0.008, 0.052), (0.011, 0.049), (0.012, 0.041)],
                         c, white, 32))
    leg.append(pin("gear_main_knee_bush", knee, 0.0615, 0.048, c, alu))
    for s in (-1, 1):
        o = V((0, s * 0.076, 0))
        leg.append(beam("gear_main_cheek", [(on(-1.97) + V((0, s * 0.030, 0)), 0.05, 0.10),
                                            (on(-2.05) + V((0, s * 0.060, 0)), 0.034, 0.118),
                                            (on(-2.12) + o, 0.028, 0.124), (knee + o, 0.028, 0.120),
                                            (knee + o + t * 0.045, 0.028, 0.092),
                                            (knee + o + t * 0.062, 0.026, 0.05)],
                        side, c, white))
        leg.append(pin("gear_main_knee_boss", knee + V((0, s * 0.093, 0)), 0.006, 0.042, c, white))
        leg.append(bolts("gear_main_knee_nut", knee + V((0, s * 0.105, 0)), (0, s, 0), 0.0, 1, 0.022, 0.012, c, alu))
    leg.append(pin("gear_main_knee_pin", knee, 0.106, 0.027, c, alu))
    g.join("gear_main_leg_L", leg)

    # trailing arm: a curved forging with a shock lug and the axle eye
    lug = V((PX + 0.725, MY, -2.125))
    arm = [beam("gear_main_arm", [(knee + V((-0.045, 0, 0.004)), 0.080, 0.075),
                                  (knee + V((-0.02, 0, 0.002)), 0.094, 0.115),
                                  (knee + V((0.05, 0, -0.012)), 0.096, 0.130),
                                  (knee + V((0.16, 0, -0.045)), 0.092, 0.120),
                                  (V((PX + 0.52, MY, -2.300)), 0.092, 0.124),
                                  (V((PX + 0.66, MY, -2.325)), 0.098, 0.142),
                                  (V((MG_AXLE.x - 0.2, MY, -2.335)), 0.104, 0.146),
                                  (V((MG_AXLE.x - 0.08, MY, ax.z)), 0.112, 0.140),
                                  (ax + V((0.03, 0, 0)), 0.112, 0.128), (ax + V((0.075, 0, 0)), 0.104, 0.092),
                                  (ax + V((0.088, 0, 0)), 0.09, 0.06)], side, c, white, r=0.3)]
    for s in (-1, 1):   # lightening pockets, shown as raised borders on the arm flanks
        o = V((0, s * 0.0455, 0))
        flank = [V((PX + 0.4, MY, -2.281)), V((PX + 0.52, MY, -2.300)), V((PX + 0.62, MY, -2.318))]
        for dz in (0.034, -0.034):
            arm.append(beam("gear_main_arm_rib", [(p + o + V((0, 0, dz)), 0.012, 0.012) for p in flank], side, c,
                            white))
        arm.append(beam("gear_main_shock_lug", [(V((PX + 0.715, MY + s * 0.036, -2.30)), 0.020, 0.13),
                                                (lug + V((-0.002, s * 0.036, -0.05)), 0.020, 0.10),
                                                (lug + V((0, s * 0.036, 0)), 0.020, 0.074),
                                                (lug + V((0, s * 0.036, 0.034)), 0.020, 0.036)],
                        side, c, white))
    arm += [pin("gear_main_axle", ax, P.MG_TRACK / 2 + 0.055, 0.040, c, white, seg=32),
            pin("gear_main_axle_eye", ax, 0.066, 0.078, c, white, seg=40),
            pin("gear_main_lug_pin", lug, 0.056, 0.017, c, alu)]
    # jacking dome
    arm.append(lathe("gear_main_jack", ax, ax + V((0, 0, -1)),
                     [(0.05, 0.030), (0.080, 0.028), (0.086, 0.022), (0.090, 0.010), (0.091, 0)],
                     c, alu, 24))
    g.join("gear_main_arm_L", arm)

    # shock absorber between the arm and the upper leg
    up = on(-1.555) + V((0.125, 0, 0.0))
    n = (up - lug).length
    shock = [lathe("gear_main_shock", up, lug, [(0.0, 0.020), (0.012, 0.030), (0.040, 0.044), (0.050, 0.052),
                                                (0.058, 0.055), (0.42, 0.055),
                   (0.424, 0.060), (0.46, 0.060), (0.466, 0.056), (0.468, 0.040)], c, white, 40),
             pin("gear_main_shock_eye", up, 0.030, 0.033, c, white),
             pin("gear_main_shock_eye", lug, 0.024, 0.030, c, white),
             lathe("gear_main_shock_foot", up, lug, [(n - 0.085, 0.036), (n - 0.085, 0.045), (n - 0.075, 0.047),
                                                     (n - 0.045, 0.040),
                                                     (n - 0.02, 0.026), (n - 0.01, 0.02)], c, white, 32),
             bolts("gear_main_shock_bolts", up.lerp(lug, 0.466 / n), lug - up, 0.050, 10, 0.004, 0.005, c, alu)]
    for s in (-1, 1):
        shock.append(beam("gear_main_shock_bracket", [(on(-1.555) + V((0.04, s * 0.043, 0)), 0.018, 0.095),
                                                      (up + V((0, s * 0.043, 0)), 0.018, 0.066),
                                                      (up + V((0.032, s * 0.043, 0)), 0.018, 0.034)], side, c, white))
    shock.append(pin("gear_main_shock_pin", up, 0.060, 0.015, c, alu))
    vp = up.lerp(lug, 0.10 / n) + V((0.045, 0, 0.035))
    shock.append(rod("gear_main_shock_valve", vp, vp + V((0.018, 0, 0.018)), 0.008, c, alu, 12))
    g.join("gear_main_shock_L", shock)
    lathe("gear_main_shock_piston_L", up, lug, [(0.45, 0.037), (n - 0.08, 0.037)], c, chrome, 40)
    lathe("gear_main_shock_seal_L", up, lug, [(0.466, 0.0375), (0.466, 0.046), (0.474, 0.045), (0.478, 0.0375)], c,
          rubber, 32)

    # folding side brace towards the belly fairing, with lock springs, and the retraction actuator
    b0, b1 = on(-1.85) + V((0, 0.09, 0)), V((PX + 0.07, -1.42, zw(PX + 0.07, -1.42) - 0.045))
    bm = b0.lerp(b1, 0.48) + V((0, 0, -0.012))
    brace = [beam("gear_main_brace_lug", [(on(-1.85) + V((0, 0.04, 0)), 0.075, 0.085), (b0, 0.070, 0.050),
                                          (b0 + V((0, 0.024, 0.010)), 0.066, 0.026)],
                  (1, 0, 0), c, white),
             beam("gear_main_brace_root", [(b1 + V((0, 0, 0.09)), 0.052, 0.13), (b1 + V((0, 0, 0.028)), 0.052, 0.10),
                                           (b1, 0.050, 0.056), (b1 + V((0, 0, -0.026)), 0.048, 0.030)], (1, 0, 0), c,
                  white)]
    for p, q, w in ((b0, bm, 0.050), (bm, b1, 0.058)):
        u = (q - p).normalized()
        for s in (-1, 1):
            o = V((s * w * 0.62, 0, 0))
            brace.append(beam("gear_main_brace_bar", [(p + o - u * 0.022, 0.012, 0.022), (p + o, 0.014, 0.046),
                                                      (p.lerp(q, 0.2) + o, 0.014, 0.034),
                                                      (p.lerp(q, 0.8) + o, 0.014, 0.034), (q + o, 0.014, 0.046),
                                                      (q + o + u * 0.022, 0.012, 0.022)],
                              (1, 0, 0), c, white))
        for k in (0.30, 0.70):
            m = p.lerp(q, k)
            brace.append(pin("gear_main_brace_spacer", m, w * 0.62, 0.009, c, white, axis=(1, 0, 0), seg=16))
        brace.append(pin("gear_main_brace_pin", p, w * 0.62 + 0.016, 0.012, c, alu, axis=(1, 0, 0), seg=16))
    brace.append(pin("gear_main_brace_hub", bm, 0.028, 0.026, c, white, axis=(1, 0, 0)))
    g.join("gear_main_side_brace_L", brace)
    s0, s1 = bm + V((0.0, -0.01, 0.03)), on(-1.62) + V((0, 0.085, 0))
    k = (s1 - s0).length
    act = [lathe("gear_main_lock_act", s1, s0, [(0, 0.012), (0.02, 0.020), (0.03, 0.022), (k * 0.6, 0.022),
                                                (k * 0.6 + 0.006, 0.018),
                                               (k * 0.6 + 0.006, 0.010)], c, white, 24),
           lathe("gear_main_lock_rod", s1, s0, [(k * 0.55, 0.010), (k, 0.010)], c, chrome, 16),
           pin("gear_main_lock_eye", s0, 0.018, 0.016, c, white, axis=(1, 0, 0)),
           pin("gear_main_lock_eye", s1, 0.020, 0.019, c, white, axis=(1, 0, 0)),
           pin("gear_main_lock_pin", s0, 0.037, 0.006, c, alu, axis=(1, 0, 0), seg=12),
           pin("gear_main_lock_pin", s1 + V((0, 0, -0.008)), 0.037, 0.006, c, alu, axis=(1, 0, 0), seg=12)]
    for s in (-1, 1):
        p, q = s0 + V((s * 0.033, 0, 0)), s1 + V((s * 0.033, 0, -0.008))
        u = (q - p).normalized()
        e1 = u.orthogonal().normalized()
        e2 = u.cross(e1)
        n_t, m = 15, (q - p).length
        coil = [p + u * (m * (0.12 + 0.62 * i / (n_t * 10))) + (e1 * math.cos(i * math.pi / 5) + e2 * math.sin(i * math.pi / 5)) * 0.0085
                for i in range(n_t * 10 + 1)]
        act.append(g.tube("gear_main_lock_spring", [p] + coil + [q], 0.0017, c, dark, seg=6))
    g.join("gear_main_lock_L", act)

    # retraction actuator from the leg head to the inboard end of the slot
    a0, a1 = V((PX, -1.615, zw(PX, -1.615) + 0.095)), on(-1.43) + V((0, 0.118, 0))
    n = (a1 - a0).length
    g.join("gear_main_actuator_L", [
        lathe("gear_main_act", a0, a1, [(0, 0.014), (0.016, 0.026), (0.026, 0.030), (n * 0.60, 0.030),
                                        (n * 0.60 + 0.004, 0.034),
                                        (n * 0.60 + 0.024, 0.034), (n * 0.60 + 0.028, 0.028),
                                        (n * 0.60 + 0.028, 0.014)], c, white, 32),
        lathe("gear_main_act_rod", a0, a1, [(n * 0.58, 0.0145), (n - 0.012, 0.0145)], c, chrome, 24),
        pin("gear_main_act_eye", a0, 0.018, 0.022, c, white, axis=(1, 0, 0)),
        pin("gear_main_act_eye", a1, 0.018, 0.022, c, white, axis=(1, 0, 0)),
        pin("gear_main_act_pin", a0, 0.040, 0.009, c, alu, axis=(1, 0, 0), seg=16),
        pin("gear_main_act_pin", a1, 0.040, 0.009, c, alu, axis=(1, 0, 0), seg=16)]
        + [beam("gear_main_act_bracket", [(a0 + V((s * 0.027, 0.040, 0.004)), 0.012, 0.080),
                                          (a0 + V((s * 0.027, 0, 0)), 0.012, 0.050),
                                          (a0 + V((s * 0.027, -0.022, -0.002)), 0.012, 0.026)], (1, 0, 0), c,
                white) for s in (-1, 1)]
        + [beam("gear_main_act_lug", [(on(-1.43) + V((s * 0.027, 0.070, 0)), 0.012, 0.085),
                                      (a1 + V((s * 0.027, 0, 0)), 0.012, 0.050),
                                      (a1 + V((s * 0.027, 0.022, 0)), 0.012, 0.024)], (1, 0, 0), c,
                white) for s in (-1, 1)])

    # brake hoses and wiring down the leg, over the knee and along the arm
    lines = []
    for i, (dx, dy) in enumerate(((0.052, 0.070), (0.068, 0.058))):
        off = V((dx, dy, 0))
        lines.append(hose("gear_main_hose", [V((PX + 0.14 + 0.03 * i, -1.66,
                                                roof(PX + 0.14 + 0.03 * i, -1.66) + 0.002)),
                                             V((PX + 0.14 + 0.03 * i, -1.74, -1.285)),
                                             V((PX + 0.125 + 0.025 * i, -1.90, -1.315)),
                                             on(-1.37) + off * 1.5, on(-1.48) + off * 1.12, on(-1.60) + off * 1.03,
                                             on(-1.72) + off,
                                             on(-1.86) + off * 1.02, on(-1.98) + off * 1.25,
                                             on(-2.08) + off * 1.35 + V((0.016, 0.004, 0)),
                                             knee + V((0.070 + 0.016 * i, 0.076, 0.080 + 0.012 * i)),
                                             V((PX + 0.42, MY + 0.060, -2.246 + 0.013 * i)),
                                             V((PX + 0.58, MY + 0.058, -2.276 + 0.013 * i)),
                                             V((PX + 0.74, MY + 0.066, -2.282 + 0.013 * i)),
                                             V((MG_AXLE.x - 0.12, MY + 0.066, -2.276 + 0.013 * i))], 0.0052, c,
                          rubber))
    off = V((-0.045, 0.062, 0))
    lines.append(hose("gear_main_sensor_line", [V((PX - 0.14, -1.76, roof(PX - 0.14, -1.76) + 0.002)),
                                                V((PX - 0.13, -1.82, -1.26)),
                                                V((PX - 0.09, -1.93, -1.33)), on(-1.42) + off * 1.45,
                                                on(-1.55) + off * 1.1, on(-1.72) + off,
                                                on(-1.80) + off * 1.02,
                                               on(-1.83) + off * 1.12, on(-1.85) + off * 0.9], 0.0036, c, dark))
    lines.append(g.rbox("gear_main_sensor", on(-1.85) + off * 1.03, (0.024, 0.024, 0.034), c, dark, r=0.004))
    for x, y in ((PX + 0.14, -1.66), (PX + 0.17, -1.66), (PX - 0.14, -1.76)):
        q = V((x, y, roof(x, y)))
        lines.append(lathe("gear_main_grommet", q, q + V((0, 0, -1)), GROMMET, c, alu, 20))
    for s in (-1, 1):
        lines.append(hose("gear_main_brake_hose", [V((MG_AXLE.x - 0.14, MY + 0.064, -2.262)),
                                                   V((MG_AXLE.x - 0.1, MY + 0.030 * s + 0.03, -2.235)),
                                                   V((MG_AXLE.x - 0.05, MY + s * 0.075, -2.215)),
                                                   V((MG_AXLE.x - 0.03, MY + s * 0.112, -2.205)),
                                                   V((MG_AXLE.x - 0.025, MY + s * 0.128, -2.190))], 0.0052, c,
                          rubber))
        lines.append(pin("gear_main_brake_port", V((MG_AXLE.x - 0.024, MY + s * 0.128, -2.188)), 0.012, 0.010, c, alu,
                         seg=12))
    for z in (-1.68, -1.76, -1.96):
        p = on(z)
        r = 0.0735 if z > -1.9 else 0.071
        lines.append(lathe("gear_main_clamp", p - t * 0.007, p + t,
                           [(0, r - 0.004), (0, r + 0.003), (0.014, r + 0.003), (0.014, r - 0.004)], c, alu, 40))
    lines.append(g.rbox("gear_main_hose_clip", (PX + 0.5, MY + 0.056, -2.262), (0.022, 0.024, 0.06), c, alu, r=0.004))
    lines.append(g.rbox("gear_main_hose_clip", (PX + 0.77, MY + 0.064, -2.284), (0.022, 0.024, 0.06), c, alu,
                        r=0.004))
    g.join("gear_main_lines_L", lines)

    main_doors(c, zw, on, knee)


def main_doors(c, zw, on, knee):
    """Leg door outboard of the leg and the wide lower door that slopes down and outboard past the wheels."""
    white, alu, paint = M.mat("gear_white"), M.mat("aluminium"), M.mat("paint_white")
    V = Vector
    y0 = MY - 0.185
    z_low = -2.085
    face = lambda x, z: y0 - 0.020 * (1 - ((x - PX - 0.14) / 0.42) ** 2) - 0.018 * (z - z_low)  # noqa: E731
    outline = g.rounded_poly([(PX - 0.3, zw(PX - 0.3, y0) - 0.03), (PX - 0.16, z_low + 0.03),
                              (PX + 0.52, z_low + 0.03),
                              (PX + 0.42, zw(PX + 0.42, y0) - 0.03)],
                             [0.05, 0.09, 0.05, 0.05], 6)
    th = 0.018
    door = [panel_xz("gear_main_leg_door", outline, face, th, c, paint)]
    lean = lambda x, z: x + 0.18 * (-1.75 - z)  # noqa: E731
    heads = g.resample(g.offset_loop(outline, -0.022), 0.045)
    for z in (-1.52, -1.74, -1.98):
        xs = [g.lerp(lean(PX - 0.18, z), lean(PX + 0.4, z), i / 8) for i in range(9)]
        door.append(beam("gear_main_door_rib", [(V((x, face(x, z) + th + 0.010, z)), 0.024, 0.022) for x in xs],
                         (0, 1, 0), c, white))
        heads += g.resample([(xs[0], z), (xs[-1], z)], 0.045, closed=False)
    for x0 in (PX - 0.13, PX + 0.35):
        door.append(beam("gear_main_door_rib", [(V((lean(x0, z), face(lean(x0, z), z) + th + 0.007, z)), 0.016, 0.018)
                                                for z in [g.lerp(-1.47, -2.03, i / 5) for i in range(6)]], (0, 1, 0),
                         c, white))
    g.join("gear_main_leg_door_L", door)
    dots("gear_main_door_screws_L", g.Surface(lambda u, v: (u, face(u, v), v)), heads, 0.0032, c, alu)
    rods = []
    for z, dz in ((-1.55, 0.0), (-1.85, 0.0)):
        for dx in (-0.11, 0.11):
            p = on(z) + V((dx * 0.35, -0.066, 0))
            x = on(z).x + dx
            q = V((x, face(x, z + dz) + th + 0.018, z + dz))
            rods += [rod("gear_main_door_strut", p, q, 0.011, c, white, 16),
                     g.rbox("gear_main_door_foot", q, (0.05, 0.016, 0.05), c, white, r=0.004)]
    # lower door: clear of the outer tyre, 35 degrees from the vertical, stiffened on the hidden side
    zt, zb, tilt = -2.02, -2.30, math.tan(math.radians(35))
    slope = lambda x, z: -2.455 - (zt - z) * tilt  # noqa: E731
    ty = 0.020
    shape = g.rounded_poly([(PX - 0.2, zt), (PX + 0.95, zt), (PX + 0.91, zb), (PX - 0.15, zb)],
                           [0.05, 0.05, 0.08, 0.08], 6)
    leaf = [panel_xz("gear_main_lower_door", shape, slope, ty, c, paint)]
    inner = lambda x, z, h=0.0: V((x, slope(x, z) + ty + h, z - h * tilt))  # noqa: E731
    for x in (PX - 0.06, PX + 0.18, PX + 0.42, PX + 0.66, PX + 0.85):
        leaf.append(beam("gear_main_lower_rib", [(inner(x, z, 0.005), 0.020, 0.016) for z in grid(zt - 0.035,
                                                                                                  zb + 0.03, 0.05)],
                         (1, 0, 0), c, white))
    for z in (zt - 0.05, zb + 0.05):
        leaf.append(beam("gear_main_lower_rib", [(inner(x, z, 0.004), 0.018, 0.014) for x in grid(PX - 0.11,
                                                                                                  PX + 0.87,
                                                                                                  0.12)],
                         (0, 0, 1), c, white))
    g.join("gear_main_lower_door_L", leaf)
    heads = g.resample(g.offset_loop(shape, -0.020), 0.045)
    dots("gear_main_lower_door_screws_L", g.Surface(lambda u, v: (u, slope(u, v), v)), heads, 0.0032, c, alu)
    for x in (PX - 0.06, PX + 0.18, PX + 0.42):   # hinge arms from the leg door
        a, b = V((x, face(x, -2.03) + th + 0.008, -2.02)), inner(x, zt - 0.085, 0.006)
        rods += [beam("gear_main_lower_arm", [(a, 0.026, 0.016), (V((x, a.y, -2.062)), 0.026, 0.018),
                                              (V((x, a.y - 0.035, -2.092)), 0.024, 0.020),
                                              (V((x, b.y + 0.06, b.z + 0.004)), 0.022, 0.020),
                                              (b, 0.022, 0.024)], (1, 0, 0), c, white),
                 pin("gear_main_lower_hinge", b + V((0, 0.012, 0)), 0.026, 0.011, c, alu, axis=(1, 0, 0), seg=16)]
    for k, x in enumerate((PX + 0.12, PX + 0.32)):   # stays from the knee
        p, q = V((knee.x - 0.03 + 0.06 * k, MY - 0.100, knee.z + 0.012)), inner(x, zb + 0.075, 0.012)
        rods += [rod("gear_main_lower_stay", p, q, 0.0095, c, alu, 16),
                 pin("gear_main_lower_eye", q, 0.013, 0.015, c, white, axis=(1, 0, 0)),
                 pin("gear_main_lower_eye", p, 0.013, 0.016, c, white, axis=(1, 0, 0))]
    g.join("gear_main_door_fittings_L", rods)


def belly_doors(c, zw):
    """Wheel doors, closed again after extension: a flush leaf outlined by a dark gap, hinges at the keel."""
    gap, alu = M.mat("gap"), M.mat("aluminium")
    under = g.Surface(lambda u, v: (u, v, zw(u, v)), flip=True)
    lp = g.resample(g.rounded_rect(PX + 0.78, -0.55, 1.36, 0.80, 0.07, 6), 0.05)
    obs = [g.loop_frame("gear_belly_door_gap", under, lp, [(-0.004, 0.0014), (0.004, 0.0014)], c, gap)]
    mid = [(PX + 0.78, g.lerp(-0.16, -0.94, i / 16)) for i in range(17)]
    obs.append(g.panel_line("gear_belly_door_gap", under, mid, c, gap, width=0.004, closed=False, off=0.0014))
    g.join("gear_belly_door_gap_L", obs)
    hin = []
    for x in (PX + 0.25, PX + 0.6, PX + 0.96, PX + 1.30):
        p = under.pt(x, -0.150, 0.0)
        hin.append(g.rbox("gear_belly_hinge", p, (0.09, 0.022, 0.012), c, alu, r=0.005))
    g.join("gear_belly_hinges_L", hin)


# ---------------------------------------------------------------- assembly
def build(coll):
    nose = g.collection("gear_nose", coll)
    port, star = g.collection("gear_main_port", coll), g.collection("gear_main_starboard", coll)

    zw, zu = skin_heights()   # sampled before new objects can get in the way of the rays
    nose_gear(nose)
    main_gear(port, zw, zu)
    belly_doors(port, zw)
    for ob in list(port.objects):
        g.mirror_y(ob, coll=star)

    n_tyre = tyre("gear_nose_tyre", P.NG_TYRE_R, P.NG_TYRE_W, NG_RIM, (-0.034, 0.0, 0.034), NG_SQUASH, nose, seg=112)
    m_tyre = tyre("gear_main_tyre", P.MG_TYRE_R, P.MG_TYRE_W, MG_RIM, (-0.056, -0.019, 0.019, 0.056), MG_SQUASH, port)
    first = set()

    def place(ob, name, c, loc, rot):
        if ob in first:
            ob = g.instance(ob, name, c)
        first.add(ob)
        ob.name, ob.location, ob.rotation_euler = name, loc, (0, 0, math.radians(rot))

    n_wheel, m_wheel, brake = nose_wheel(nose), main_wheel(port), main_brake(port)
    for k, s in enumerate((-1, 1)):
        loc, rot, tag = NG_AXLE + Vector((0, s * P.NG_TRACK / 2, 0)), 0 if s > 0 else 180, "LR"[k]
        place(n_tyre, f"gear_nose_tyre_{tag}", nose, loc, 0)
        place(n_wheel, f"gear_nose_wheel_{tag}", nose, loc, rot)
    for tag, c, y in (("L", port, MY), ("R", star, -MY)):
        for k, s in enumerate((-1, 1)):
            loc, rot = Vector((MG_AXLE.x, y + s * P.MG_TRACK / 2, MG_AXLE.z)), 0 if s > 0 else 180
            place(m_tyre, f"gear_main_tyre_{tag}_{k + 1}", c, loc, 0)
            place(m_wheel, f"gear_main_wheel_{tag}_{k + 1}", c, loc, rot)
            place(brake, f"gear_main_brake_{tag}_{k + 1}", c, loc, rot)
