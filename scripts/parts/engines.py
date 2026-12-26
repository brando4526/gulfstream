"""Two Pratt & Whitney PW812GA nacelles: inlet, fan, mixed exhaust, reverser outline and pylons.

The port engine is modelled, the starboard one is a mirrored copy. Angle phi on a nacelle is 0 at the top
and +90 deg on the inboard side; the cowl surface uses (u, v) = (x, phi * RV).
"""
import math

import bpy
from mathutils import Vector

import g4lib as g
import materials as M
import params as P

X0, X1 = P.ENG_X0, P.ENG_X1     # lip plane, end of the painted sleeve
CY, CZ = -P.ENG_Y, P.ENG_Z
LIP_R, MAX_R, EXIT_R = P.ENG_LIP_R, P.ENG_R, 0.46
D_MAX = 1.75                    # distance of the fullest section behind the lip
THROAT_R, LIP_IN = 0.60, 0.27   # inlet throat radius and its distance behind the lip
CASE_R = P.FAN_R + 0.004
FAN_X = 15.58                   # blade stacking line
NOZZLE_X = X1 - 0.06            # the core nozzle ends inside the sleeve
TE_RING = 0.032                 # bare metal trailing edge
RV = 0.8
SEG = 144
J_LIP, J_FAN, J_SLEEVE = X0 + 0.25, 15.74, 18.32   # circumferential joints
BLADES, VANES, LOBES = 20, 38, 16


# ---------------------------------------------------------------- nacelle surface
def warp(x, r, phi):
    """Nacelle point with the drooped, toed inlet plane and the slanted exhaust plane blended in."""
    k = 1 - g.smoothstep(X0, FAN_X - 0.12, x)
    a = g.smoothstep(X1 - 0.9, X1, x)
    c, s = math.cos(phi), math.sin(phi)
    return Vector((x + k * (0.015 * s - 0.04 * c) + a * 0.035 * c, CY + r * s, CZ + r * c - 0.012 * k))


def cowl_r(x):
    d = max(x - X0, 0.0)
    if d < D_MAX:
        return LIP_R + (MAX_R - LIP_R) * (1 - (1 - d / D_MAX) ** 2) ** (1 / 2.2)
    return MAX_R - (MAX_R - EXIT_R) * ((d - D_MAX) / (X1 - X0 - D_MAX)) ** 2.1


def inlet_r(x):
    d = min(max(x - X0, 0.0), LIP_IN)
    return LIP_R - (LIP_R - THROAT_R) * math.sqrt(1 - (1 - d / LIP_IN) ** 2)


COWL = g.Surface(lambda u, v: warp(u, cowl_r(u), v / RV))


def on_cowl(x, deg):
    return x, math.radians(deg) * RV


def cowl_rows(name, rows, coll, mat, seg=SEG):
    """Skin from (u, offset along the cowl normal) rows."""
    vs = [2 * math.pi * RV * i / seg for i in range(seg)]
    return g.loft(name, [[COWL.pt(u, v, o) for v in vs] for u, o in rows], coll, mat,
                  cap=(False, False), angle=40)


def body(name, prof, coll, mat, seg=SEG, closed=False, angle=35):
    """Revolved (x, r) profile that follows the nacelle warp."""
    rings = [[warp(x, r, 2 * math.pi * i / seg) for i in range(seg)] for x, r in prof]
    return g.loft(name, rings, coll, mat, cap=(False, False), angle=angle, wrap=closed)


def grid(a, b, step):
    n = max(2, int(round((b - a) / step)))
    return [a + (b - a) * i / n for i in range(n + 1)]


def edge(u, d):
    """Rows of a rounded skin edge at u, the skin lying on side d (+1 aft, -1 forward)."""
    return [(u, -0.012), (u, -0.0026), (u + d * 0.0008, -0.0008), (u + d * 0.0026, 0.0), (u + d * 0.007, 0.0)]


def dots(name, surf, uvs, r, coll, mat, h=0.0005, seg=12):
    """Flush fastener heads as one mesh."""
    verts, faces = [], []
    for u, v in uvs:
        b = len(verts)
        verts += [surf.pt(u + r * math.cos(t), v + r * math.sin(t), h)
                  for t in (2 * math.pi * i / seg for i in range(seg))]
        faces.append(tuple(range(b, b + seg)))
    ob = g.mesh_obj(name, verts, faces, coll, mat, smooth=False)
    return ob


def plate(name, surf, loop, h, coll, mat, step=0.05):
    """Thin raised plate following a surface."""
    loop = g.resample(loop, 0.02)
    top = g.loop_fill(name, surf, g.offset_loop(loop, -h * 0.6), coll, mat, off=h, step=step)
    rim = g.loop_frame(name + "_rim", surf, loop, [(0, -0.001), (0, h * 0.5), (-h * 0.6, h)], coll, mat)
    return g.join(name, [top, rim])


def scoop(name, surf, u0, v0, length, w, h, coll, mat, wall=0.004):
    """Forward-facing scoop that rises from a surface and fades out aft, with a hollow dark throat."""
    n = 24

    def arc(u, ww, hh, sink):
        out = []
        for i in range(n + 1):
            t = math.pi * i / n
            c, s = math.cos(t), math.sin(t)
            out.append(surf.pt(u, v0 - ww / 2 * math.copysign(abs(c) ** 0.7, c), hh * s ** 0.6 - sink))
        return out

    outer = []
    for i in range(17):
        t = i / 16
        k = (1 - t ** 1.7) * (0.86 + 0.14 * g.smoothstep(0, 0.25, t))
        outer.append(arc(u0 + length * t, w * (0.35 + 0.65 * math.sqrt(1 - t * t * 0.98)), h * k + 0.0015, 0.0025))
    front = [arc(u0 - 0.0015, w * 1.0 - wall, h * 0.86 - wall * 0.35, 0.0025)]
    inner = [arc(u0 + d, w - 2 * wall, h * 0.86 - wall, 0.0025) for d in (0.0005, 0.03)]
    a = g.loft(name, inner[::-1] + front + outer, coll, mat, closed=False, angle=50)
    b = g.loft(name + "_throat", [arc(u0 + 0.03, w - 2 * wall, h * 0.86 - wall, 0.0025),
                                  arc(u0 + 0.10, w - 3 * wall, h * 0.35, 0.0025),
                                  arc(u0 + 0.13, w * 0.5, 0.001, 0.0025)], coll, M.mat("gap"), closed=False)
    floor = g.loop_fill(name + "_floor", surf, g.resample(
        g.rounded_rect(u0 + 0.057, v0, 0.11, w - 2 * wall, 0.004, 2), 0.01), coll, M.mat("gap"), off=0.0012,
                        step=0.012)
    return [a, b, floor]


# ---------------------------------------------------------------- materials
def liner_material():
    """Perforated acoustic face sheet: a staggered hole pattern driven by a metre-scaled UV map."""
    name = "engine_liner"
    if name in bpy.data.materials:
        return bpy.data.materials[name]
    m = M.custom(name, (0.6, 0.61, 0.62), 0.45, 0.2)
    N, L = m.node_tree.nodes, m.node_tree.links
    bsdf = N["Principled BSDF"]
    uv = N.new("ShaderNodeUVMap")
    uv.uv_map = "UVMap"
    vor = N.new("ShaderNodeTexVoronoi")
    vor.inputs["Scale"].default_value = 125
    vor.inputs["Randomness"].default_value = 0.0
    shear = N.new("ShaderNodeMapping")
    shear.inputs["Rotation"].default_value = (0, 0, math.radians(45))
    ramp = N.new("ShaderNodeValToRGB")
    ramp.color_ramp.elements[0].position, ramp.color_ramp.elements[1].position = 0.24, 0.32
    ramp.color_ramp.elements[0].color = (0.035, 0.035, 0.04, 1)
    ramp.color_ramp.elements[1].color = (0.6, 0.61, 0.62, 1)
    bump = N.new("ShaderNodeBump")
    bump.inputs["Strength"].default_value, bump.inputs["Distance"].default_value = 0.5, 0.001
    L.new(uv.outputs[0], shear.inputs["Vector"])
    L.new(shear.outputs[0], vor.inputs["Vector"])
    L.new(vor.outputs["Distance"], ramp.inputs[0])
    L.new(ramp.outputs[0], bsdf.inputs["Base Color"])
    L.new(ramp.outputs[0], bump.inputs["Height"])
    L.new(bump.outputs[0], bsdf.inputs["Normal"])
    return m


# ---------------------------------------------------------------- nacelle
def build_cowl(c):
    white, gap, alu = M.mat("paint_white"), M.mat("gap"), M.mat("aluminium")
    n = 22
    d_in = [LIP_IN * 0.96 * (i / n) ** 2 for i in range(n, 0, -1)]
    d_out = [0.247 * (i / n) ** 2 for i in range(1, n)]
    vs = [2 * math.pi * i / SEG for i in range(SEG)]
    rings = [[warp(X0 + d, inlet_r(X0 + d), p) for p in vs] for d in d_in]
    rings.append([warp(X0, LIP_R, p) for p in vs])
    rings += [[warp(X0 + d, cowl_r(X0 + d), p) for p in vs] for d in d_out]
    rings += [[COWL.pt(u, p * RV, o) for p in vs] for u, o in edge(J_LIP - 0.002, -1)[::-1]]
    g.loft("engines_lip_L", rings, c, M.mat("polished"), cap=(False, False), angle=50)

    cowl_rows("engines_cowl_inlet_L", edge(J_LIP + 0.002, 1) + [(u, 0) for u in grid(J_LIP + 0.03, J_FAN - 0.03,
                                                                                     0.03)]
              + edge(J_FAN - 0.002, -1)[::-1], c, white)
    cowl_rows("engines_cowl_fan_L", edge(J_FAN + 0.002, 1) + [(u, 0) for u in grid(J_FAN + 0.04, J_SLEEVE - 0.04,
                                                                                   0.05)]
              + edge(J_SLEEVE - 0.003, -1)[::-1], c, white)
    j_te = X1 - TE_RING
    cowl_rows("engines_cowl_sleeve_L", edge(J_SLEEVE + 0.003, 1)
              + [(u, 0) for u in grid(J_SLEEVE + 0.04, j_te - 0.03, 0.05)] + edge(j_te - 0.001, -1)[::-1], c, white)
    te = [(X1 - 0.006, 0), (X1 - 0.003, -0.0004), (X1 - 0.0008, -0.002), (X1, -0.0045), (X1, -0.0075),
          (X1 - 0.001, -0.0105), (X1 - 0.005, -0.012), (X1 - 0.05, -0.016)]
    cowl_rows("engines_sleeve_ring_L", edge(j_te + 0.001, 1) + te, c, M.mat("polished"))
    cowl_rows("engines_sleeve_liner_L", [te[-1], (X1 - 0.2, -0.026), (X1 - 0.6, -0.050)], c, M.mat("steel_dark"))
    for k, (u, w) in enumerate(((J_LIP, 0.02), (J_FAN, 0.02), (J_SLEEVE, 0.02), (j_te, 0.008))):
        cowl_rows(f"engines_joint_{k}_L", [(u - w, -0.0095), (u + w, -0.0095)], c, gap)

    # inlet duct: perforated liner, splices, fan case with an abradable strip
    x_l = X0 + LIP_IN * 0.96
    prof = [(x, g.lerp(THROAT_R, CASE_R, g.smoothstep(x_l, 15.40, x))) for x in grid(x_l + 0.003, 15.40, 0.03)]
    liner = body("engines_liner_L", prof, c, liner_material(), seg=SEG)
    uv = liner.data.uv_layers.new(name="UVMap")
    for poly in liner.data.polygons:
        ang = [math.atan2(liner.data.vertices[i].co.y - CY, liner.data.vertices[i].co.z - CZ) for i in poly.vertices]
        wrap = max(ang) - min(ang) > math.pi
        for li, i, a in zip(poly.loop_indices, poly.vertices, ang):
            uv.data[li].uv = ((a + 2 * math.pi if wrap and a < 0 else a) * THROAT_R, liner.data.vertices[i].co.x)
    body("engines_liner_seal_L", [(x_l - 0.004, THROAT_R + 0.004), (x_l - 0.004, THROAT_R + 0.0012),
                                  (x_l + 0.008, THROAT_R + 0.0012)], c, gap)
    body("engines_fan_case_L", [(15.402, CASE_R + 0.006), (15.402, CASE_R + 0.001), (15.404, CASE_R), (15.47, CASE_R),
                                (15.472, CASE_R + 0.003), (15.70, CASE_R + 0.003), (15.702, CASE_R), (15.80, CASE_R),
                                (16.30, CASE_R + 0.012)], c, alu, angle=30)
    body("engines_rub_strip_L", [(15.474, CASE_R + 0.002), (15.698, CASE_R + 0.002)], c, M.mat("composite_black"))


def build_cowl_details(c):
    gap, alu, white = M.mat("gap"), M.mat("aluminium"), M.mat("paint_white")
    line = []

    def seam(pts, w=0.003):
        line.append(g.panel_line("engines_seam", COWL, pts, c, gap, width=w, closed=False))

    def panel(x, deg, w, h, r=0.03, fasteners=0):
        u, v = on_cowl(x, deg)
        lp = g.resample(g.rounded_rect(u, v, w, h, r, 5), 0.05)
        line.append(g.panel_line("engines_seam", COWL, lp, c, gap, width=0.0026))
        if fasteners:
            screws.extend(g.resample(g.rounded_rect(u, v, w - 0.03, h - 0.03, r * 0.6, 2), fasteners))

    screws = []
    for deg in (-90, 180):
        v = math.radians(deg) * RV
        seam([(u, v) for u in grid(J_FAN + 0.006, J_SLEEVE - 0.006, 0.08)], 0.0036)
    for deg in (70, 124):   # hinge and slider beams beside the pylon
        v = math.radians(deg) * RV
        seam([(u, v) for u in grid(J_FAN + 0.006, X1 - TE_RING - 0.006, 0.08)])
    # the horizontal split carries on behind the sleeve joint, one step lower
    v = math.radians(-93.5) * RV
    seam([(u, v) for u in grid(J_SLEEVE + 0.006, X1 - TE_RING - 0.006, 0.08)], 0.0036)
    vs = [math.radians(t) * RV for t in range(-236, 71, 3)]
    for u in (17.10, J_SLEEVE - 0.16):   # fan cowl / reverser fixed structure
        seam([(u, v) for v in vs], 0.003)
    panel(16.35, -62, 0.34, 0.26, 0.04, 0.05)
    panel(16.55, -118, 0.42, 0.30, 0.04, 0.055)
    panel(17.55, -70, 0.24, 0.18, 0.03, 0.05)
    panel(17.62, -128, 0.30, 0.20, 0.03, 0.05)
    panel(16.2, 25, 0.30, 0.24, 0.04, 0.05)
    panel(17.6, 30, 0.24, 0.18, 0.03, 0.05)
    panel(18.62, -45, 0.20, 0.14, 0.025, 0.045)
    panel(18.62, -135, 0.20, 0.14, 0.025, 0.045)
    panel(18.62, 25, 0.20, 0.14, 0.025, 0.045)
    panel(15.38, 180, 0.22, 0.16, 0.03, 0.045)
    for x, step in ((J_LIP - 0.018, 2.5), (J_LIP + 0.018, 2.5), (J_FAN - 0.02, 2.5), (J_FAN + 0.02, 5)):
        k = int(round(360 / step))
        degs = [-180 + step * (i + 0.5) for i in range(k)]
        screws += [on_cowl(x, q) for q in degs if x < J_LIP + 0.1 or not 82 < q < 112]   # clear of the pylon
    lip = [s for s in screws if s[0] < J_LIP]
    g.join("engines_panel_lines_L", line)
    dots("engines_screws_L", COWL, [s for s in screws if s[0] > J_LIP], 0.0035, c, alu)
    dots("engines_lip_screws_L", COWL, lip, 0.003, c, M.mat("steel_dark"))

    # flush latches across the split lines
    parts, dark = [], []
    for deg, xs in ((-90, (16.0, 16.62, 17.42, 17.92)), (180, (15.95, 16.4, 16.85, 17.4, 17.9))):
        for x in xs:
            u, v = on_cowl(x, deg)
            lp = g.rounded_rect(u, v, 0.032, 0.085, 0.006, 3)
            parts.append(plate("engines_latch", COWL, lp, 0.0022, c, alu, step=0.03))
            dark.append(g.loop_frame("engines_latch_gap", COWL, lp, [(0, 0.0007), (0.003, 0.0007)], c, gap))
            lp = g.rounded_rect(u, v + 0.012, 0.014, 0.030, 0.004, 3)
            dark.append(g.loop_fill("engines_latch_key", COWL, lp, c, gap, off=0.0030, step=0.02))
    g.join("engines_latches_L", parts)
    g.join("engines_latch_gaps_L", dark)

    # louvred compartment vent, low on the outboard side
    u, v = on_cowl(17.62, -155)
    slots = [g.loop_fill("engines_louvre", COWL, g.resample(
        g.rounded_rect(u + 0.035 * (i - 2.5), v, 0.014, 0.12, 0.006, 3), 0.015), c, gap, off=0.0008, step=0.03)
        for i in range(6)]
    hoods = []
    for i in range(6):
        hoods += [plate("engines_louvre_hood", COWL,
                        g.rounded_rect(u + 0.035 * (i - 2.5) - 0.012, v, 0.012, 0.126, 0.005, 3), 0.004, c, white,
                        0.03)]
    g.join("engines_louvres_L", slots)
    g.join("engines_louvre_hoods_L", hoods)
    u, v = on_cowl(16.75, -30)
    _, b, f = scoop("engines_vent_scoop_L", COWL, u, v, 0.24, 0.10, 0.035, c, white)
    g.join("engines_vent_throat_L", [b, f])

    # strake: thin swept vane standing on the cowl
    v = math.radians(-48) * RV
    secs = []
    for i, h in enumerate((-0.008, 0.0, 0.004, 0.012, 0.03, 0.06, 0.085, 0.094, 0.0965)):
        t = max(h, 0) / 0.0965
        lead, trail = 15.86 + 0.62 * t ** 0.8, 16.80 - 0.05 * t
        thick = 0.007 - 0.004 * t + 0.010 * max(0, 1 - max(h, 0) / 0.012) ** 2
        thick *= 0.35 if i == 8 else 1
        up = [(g.lerp(lead, trail, s), thick * (4 * s * (1 - s)) ** 0.4) for s in [k / 24 for k in range(25)]]
        loop = up + [(x, -y) for x, y in up[1:-1]][::-1]
        secs.append([COWL.pt(x, v + y, h) for x, y in loop])
    g.loft("engines_strake_L", secs, c, white, angle=40)

    # drain mast under the cowl
    secs = []
    for i, (h, ch) in enumerate(((-0.01, 0.15), (0.0, 0.13), (0.012, 0.105), (0.05, 0.095), (0.10, 0.085),
                                 (0.112, 0.08))):
        x0 = 17.22 + 0.35 * max(h, 0)
        loop = [(x0 + ch * x, 0.9 * ch * z) for x, z in g.airfoil(14, 0.26, 0.0, te=0.03)]
        secs.append([COWL.pt(x, math.pi * RV + 0.10 + y, h) for x, y in loop])
    g.loft("engines_drain_mast_L", secs, c, white, angle=40)
    tubes = []
    for i in range(3):
        b = COWL.pt(17.275 + 0.022 * i, math.pi * RV + 0.10, 0.108)
        tubes.append(g.cyl("engines_drain_tube", b, b + Vector((0.006, 0, -0.018)), 0.006, c, alu, seg=12))
    g.join("engines_drain_tubes_L", tubes)


# ---------------------------------------------------------------- fan and core (origin at the fan centre)
def blade_section(r, chord, stagger, camber, thick, shift, n=11):
    """Closed ring of a blade section wrapped on the cylinder of radius r. Positive stagger leads in +phi."""
    c, s = math.cos(math.radians(stagger)), math.sin(math.radians(stagger))
    out = []
    for x, z in g.airfoil(n, thick, camber, 0.45, te=0.008):
        a = ((x - 0.5) * c - z * s) * chord + shift
        q = (-(x - 0.5) * s - z * c) * chord / r
        out.append(Vector((a, r * math.sin(q), r * math.cos(q))))
    return out


def fan_blade(c):
    r0, r1, rows = 0.166, P.FAN_R - 0.002, 20
    chord = g.Pchip([0, 0.5, 0.85, 1], [0.170, 0.235, 0.255, 0.235])
    stag = g.Pchip([0, 0.3, 0.6, 1], [16, 34, 48, 61])
    camb = g.Pchip([0, 0.5, 1], [0.13, 0.055, 0.02])
    thick = g.Pchip([0, 0.4, 1], [0.10, 0.05, 0.028])
    sweep = g.Pchip([0, 0.55, 0.82, 1], [0.0, -0.024, -0.012, 0.022])
    secs = []
    for i in range(rows + 1):
        t = i / rows
        secs.append(blade_section(g.lerp(r0, r1, t), chord(t), stag(t), camb(t), thick(t), sweep(t)))
    metal = M.custom("engine_blade", (0.60, 0.61, 0.63), 0.36, 0.75)
    return g.loft("engines_fan_blade", secs, c, metal, angle=50)


def vane_ring(name, count, x, r0, r1, chord, stagger, c, mat, thick=0.09):
    verts, faces = [], []
    for k in range(count):
        a = 2 * math.pi * k / count
        rings = [blade_section(g.lerp(r0, r1, i / 3), chord, stagger, 0.06, thick, x, n=7) for i in range(4)]
        n = len(rings[0])
        b = len(verts)
        for ring in rings:
            verts += [Vector((p.x, p.y * math.cos(a) + p.z * math.sin(a), p.z * math.cos(a) - p.y * math.sin(a)))
                      for p in ring]
        faces += [(b + r * n + i, b + r * n + (i + 1) % n, b + (r + 1) * n + (i + 1) % n, b + (r + 1) * n + i)
                  for r in range(3) for i in range(n)]
    return g.fix_normals(g.mesh_obj(name, verts, faces, c, mat, angle=50))


def spinner_r(x):
    """Radius of the coni-elliptic spinner, x from the tip."""
    return 0.166 * max(x / 0.335, 0.0) ** 0.62


def build_fan(c):
    """Rotor and stators once at the origin of the port engine, then linked copies for starboard."""
    obs = []
    tip = -0.43
    prof = [(tip + 0.335 * (i / 28) ** 1.6, spinner_r(0.335 * (i / 28) ** 1.6)) for i in range(29)]
    obs.append(g.revolve("engines_spinner", prof + [(tip + 0.336, 0.162)], c, M.custom(
        "engine_spinner", (0.03, 0.032, 0.036), 0.25, coat=0.6), seg=96))
    surf = g.Surface(lambda u, v: (tip + u, spinner_r(u) * math.sin(v), spinner_r(u) * math.cos(v)))
    left, right, n = [], [], 110
    for i in range(n + 1):
        t = i / n
        u, v = 0.012 + 0.25 * t, 2 * math.pi * 1.15 * t ** 0.8
        w = 0.004 + 0.015 * t ** 0.7
        w *= math.sqrt(max(1 - max((t - 0.93) / 0.07, 0) ** 2, 0.0004))
        left.append(surf.pt(u - w, v, 0.0009))
        right.append(surf.pt(u + w, v, 0.0009))
    m = n + 1
    obs.append(g.mesh_obj("engines_spiral", left + right,
                          [(i, i + 1, m + i + 1, m + i) for i in range(n)], c, M.mat("paint_white")))
    obs.append(g.revolve("engines_fan_hub", [(tip + 0.340, 0.155), (tip + 0.340, 0.166), (tip + 0.343, 0.1685),
                                             (0.02, 0.183), (0.13, 0.203), (0.135, 0.203), (0.135, 0.18)],
                         c, M.mat("titanium"), seg=96))
    obs.append(g.revolve("engines_core_lip", [(0.60, 0.325), (0.40, 0.312), (0.30, 0.305), (0.262, 0.300),
                                              (0.25, 0.294),
                                              (0.256, 0.287), (0.29, 0.281), (0.40, 0.272), (0.60, 0.26)],
                         c, M.mat("aluminium"), seg=96))
    obs.append(g.revolve("engines_core_hub", [(0.139, 0.18), (0.139, 0.203), (0.30, 0.215), (0.60, 0.22)],
                         c, M.mat("steel_dark"), seg=96))
    obs.append(vane_ring("engines_guide_vanes", VANES, 0.42, 0.306, CASE_R + 0.008, 0.13, -12, c, M.mat("aluminium")))
    obs.append(vane_ring("engines_core_vanes", 44, 0.34, 0.21, 0.283, 0.05, -20, c, M.mat("aluminium")))
    obs.append(g.revolve("engines_core_dark", [(0.58, 0.0), (0.58, 0.30), (0.62, 0.40), (0.62, CASE_R + 0.03)],
                         c, M.mat("gap"), seg=64))
    centre = Vector((FAN_X, CY, CZ))
    for ob in obs:
        ob.location = centre
        name = ob.name
        ob.name = name + "_L"
        g.instance(ob, name + "_R", c, (FAN_X, -CY, CZ))
    blade = fan_blade(c)
    for side, y in (("L", CY), ("R", -CY)):
        for k in range(BLADES):
            ob = blade if side == "L" and k == 0 else g.instance(blade, "tmp", c)
            ob.name = f"engines_fan_blade_{side}_{k:02d}"
            ob.location = (FAN_X, y, CZ)
            ob.rotation_euler = (2 * math.pi * (k + 0.3) / BLADES, 0, 0)


# ---------------------------------------------------------------- exhaust
def build_exhaust(c):
    metal = M.custom("engine_nozzle", (0.42, 0.41, 0.40), 0.33, 1.0)
    hot = M.custom("engine_hot_metal", (0.40, 0.36, 0.32), 0.45, 0.6)
    xe = NOZZLE_X
    out = g.Pchip([xe - 0.60, xe - 0.30, xe], [0.505, 0.483, 0.447])
    inn = g.Pchip([18.2, 18.7, xe - 0.60, xe - 0.30, xe], [0.508, 0.505, 0.497, 0.475, 0.439])
    prof = [(x, out(x)) for x in grid(xe - 0.60, xe - 0.006, 0.035)]
    prof += [(xe - 0.002, out(xe) - 0.0002), (xe, out(xe) - 0.002), (xe, inn(xe) + 0.002), (xe - 0.002, inn(xe))]
    body("engines_nozzle_L", prof, c, metal)
    body("engines_nozzle_inner_L", [(xe - 0.002, inn(xe))] + [(x, inn(x)) for x in grid(xe - 0.02, 18.2, 0.05)], c,
         hot)

    # lobed mixer, a closed double skin
    seg, x_m0, x_m1 = LOBES * 26, 18.50, 19.14

    def lobe(x, p, off):
        t = (x - x_m0) / (x_m1 - x_m0)
        w = math.cos(LOBES * p)
        w = math.tanh(1.7 * w) / math.tanh(1.7)
        k = g.smoothstep(0.05, 1.0, t)
        mean, amp = g.lerp(0.350, 0.335, t), 0.098 * k
        r = mean + amp * w + off
        q = p + off * 9 * k * math.sin(LOBES * p)   # keeps the wall thickness on the lobe flanks
        return Vector((x - 0.05 * k * (0.5 - 0.5 * w), CY + r * math.sin(q), CZ + r * math.cos(q)))

    xs = grid(x_m0, x_m1, 0.04)
    ang = [2 * math.pi * i / seg for i in range(seg)]
    rings = [[lobe(x, p, 0.0022) for p in ang] for x in xs] + [[lobe(x, p, -0.0022) for p in ang] for x in xs[::-1]]
    g.loft("engines_mixer_L", rings, c, hot, cap=(False, False), angle=50)

    # centre plug, turbine exit struts and the dark end walls
    o = (0, CY, CZ)
    plug = [(18.45, 0.215), (18.70, 0.212), (18.84, 0.200), (18.98, 0.176), (19.12, 0.142), (19.27, 0.104),
            (19.41, 0.064), (19.49, 0.040), (19.52, 0.024), (19.528, 0.0)]
    r_p = g.Pchip([p[0] for p in plug], [p[1] for p in plug])
    g.revolve("engines_plug_L", [(x, r_p(x)) for x in grid(18.45, 19.50, 0.035)]
              + [(19.515, r_p(19.515)), (19.524, 0.012), (19.528, 0.0)], c, hot, origin=o, seg=72)
    struts = vane_ring("engines_exit_struts_L", 14, 18.64, 0.20, 0.352, 0.15, 0, c, hot, thick=0.16)
    struts.location = o
    g.revolve("engines_turbine_dark_L", [(18.50, 0.0), (18.50, 0.36)], c, M.mat("gap"), origin=o, seg=64)
    g.revolve("engines_bypass_dark_L", [(18.42, 0.34), (18.24, 0.36), (18.24, 0.53)], c, M.mat("gap"), origin=o,
              seg=64)


# ---------------------------------------------------------------- pylon
# x fwd, x aft, z, droop of the aft end and trailing edge / maximum thickness, at the fuselage and nacelle end
PYL_F, PYL_N = (15.84, 20.10, 0.645, 0.045, 0.045), (15.72, 19.14, 0.665, 0.0, 0.10)
PYL_H, PYL_FILLET, PYL_NOSE = 0.122, 0.10, 0.30


def pylon_half(q, te):
    """Half thickness at chord fraction q."""
    if q < PYL_NOSE:
        return PYL_H * (1 - (1 - q / PYL_NOSE) ** 2.3) ** (1 / 2.1)
    return PYL_H * (1 - (1 - te) * ((q - PYL_NOSE) / (1 - PYL_NOSE)) ** 2.0)


def pylon_z(end, q):
    return end[2] - end[3] * g.smoothstep(0.45, 1.0, q)


def pylon_loop(end, n=22):
    x0, x1, te = end[0], end[1], end[4]
    r = pylon_half(1, te)
    # even arcs around the nose, then a cosine spacing to the trailing edge
    cs = [PYL_NOSE * (1 - math.cos(math.pi / 2 * i / n) ** (2 / 2.3)) for i in range(n)]
    cs += [g.lerp(PYL_NOSE, 1, math.sin(math.pi / 2 * i / n)) for i in range(n + 1)]
    up = [(g.lerp(x0, x1 - r, q), pylon_z(end, q) + pylon_half(q, te)) for q in cs]
    lo = [(g.lerp(x0, x1 - r, q), pylon_z(end, q) - pylon_half(q, te)) for q in cs]
    z = pylon_z(end, 1)
    tip = [(x1 - r + r * math.sin(t), z + r * math.cos(t)) for t in (math.pi * i / 6 for i in range(1, 6))]
    return up[::-1] + lo[1:] + tip[::-1]


def skin_fus(x, z):
    return Vector((x, -P.FUS.halfwidth_at_z(x, z), z))


def skin_nac(x, z):
    return Vector((x, CY + math.sqrt(max(cowl_r(x) ** 2 - (z - CZ) ** 2, 0)), z))


def bezier(a, b, c, n):
    return [a * (1 - t) ** 2 + b * (2 * t * (1 - t)) + c * t * t for t in (i / n for i in range(n + 1))]


def build_pylon(c):
    white, gap, alu = M.mat("paint_white"), M.mat("gap"), M.mat("aluminium")
    lf, ln = pylon_loop(PYL_F), pylon_loop(PYL_N)

    def fillet(loop, end):
        """Fillet width per outline point, half as wide at the thin trailing edge, and the offset outline."""
        w = [PYL_FILLET * (1 - 0.55 * g.smoothstep(0.55, 1.0, (x - end[0]) / (end[1] - end[0]))) for x, _ in loop]
        far = g.offset_loop(loop, PYL_FILLET)
        return w, [tuple(g.lerp(a, b, k / PYL_FILLET) for a, b in zip(p, q)) for p, q, k in zip(loop, far, w)]

    (wf, of), (wn, on) = fillet(lf, PYL_F), fillet(ln, PYL_N)
    cols = []
    for pf, pn, qf, qn, kf, kn in zip(lf, ln, of, on, wf, wn):
        cf, cn = skin_fus(*pf), skin_nac(*pn)
        d = (cn - cf).normalized()
        bf, bn = skin_fus(*qf), skin_nac(*qn)
        nf = P.FUS.nrm(*P.FUS.uv_at_z(*qf, -1))
        nn = Vector((0, bn.y - CY, bn.z - CZ)).normalized()
        a, b = cf + d * kf, cn - d * kn
        col = [bf - nf * 0.07, bf + nf * 0.0008] + bezier(bf + nf * 0.0008, cf, a, 9)[1:]
        col += [a.lerp(b, i / 6) for i in range(1, 6)] + bezier(b, cn, bn + nn * 0.0008, 9)
        col.append(bn - nn * 0.05)
        cols.append(col)
    g.loft("engines_pylon_L", [list(r) for r in zip(*cols)], c, white, cap=(False, False), angle=50)

    # detail surfaces on the upper and lower face: u along the chord, v across the span
    ch, sp = 3.5, 0.7
    cs = [i / 40 for i in range(41)]

    def face(sign):
        zf = lambda q: pylon_z(PYL_F, q) + sign * pylon_half(q, PYL_F[4])  # noqa: E731
        zn = lambda q: pylon_z(PYL_N, q) + sign * pylon_half(q, PYL_N[4])  # noqa: E731
        yf = g.Pchip(cs, [skin_fus(g.lerp(PYL_F[0], PYL_F[1], q), zf(q)).y for q in cs])
        yn = g.Pchip(cs, [skin_nac(g.lerp(PYL_N[0], PYL_N[1], q), zn(q)).y for q in cs])

        def fn(u, v):
            q, t = min(max(u / ch, 0), 1), v / sp
            return (g.lerp(g.lerp(PYL_F[0], PYL_F[1], q), g.lerp(PYL_N[0], PYL_N[1], q), t),
                    g.lerp(yf(q), yn(q), t), g.lerp(zf(q), zn(q), t))
        return g.Surface(fn, flip=sign > 0)

    def inset(s, u):
        """Span parameters where the fillets end at chord position u."""
        k = 0.115 / max((s.pt(u, sp) - s.pt(u, 0)).length, 0.3)
        return sp * k, sp * (1 - k)

    seams, screws = [], []
    top, low = face(1), face(-1)
    for s in (top, low):
        us = grid(0.40, 3.30, 0.08)
        lines = [[(u, inset(s, u)[k]) for u in us] for k in (0, 1)]
        for u in (0.40, 1.75, 2.75, 3.30):
            v0, v1 = inset(s, u)
            lines.append([(u, g.lerp(v0, v1, i / 8)) for i in range(9)])
        seams += [g.panel_line("engines_pylon_seam", s, ln, c, gap, width=0.003, closed=False) for ln in lines]
        for u, w, v0, v1 in ((1.36, 0.50, 0.34, 0.66), (2.25, 0.62, 0.24, 0.50), (2.25, 0.50, 0.58, 0.76)):
            lp = g.resample(g.rounded_rect(u, sp * (v0 + v1) / 2, w, sp * (v1 - v0), 0.03, 5), 0.06)
            seams.append(g.panel_line("engines_pylon_seam", s, lp, c, gap, width=0.0026))
            screws.append(dots("engines_pylon_screw", s, g.resample(
                g.rounded_rect(u, sp * (v0 + v1) / 2, w - 0.03, sp * (v1 - v0) - 0.03, 0.02, 2), 0.05), 0.003, c,
                               alu))
    g.join("engines_pylon_seams_L", seams)
    g.join("engines_pylon_screws_L", screws)
    a, b, f = scoop("engines_precooler_scoop_L", top, 0.52, sp * 0.5, 0.42, 0.13, 0.05, c, white)
    g.join("engines_precooler_throat_L", [b, f])

    # drain mast on the lower face
    secs = []
    for h, k in ((-0.01, 0.10), (0.0, 0.09), (0.01, 0.07), (0.06, 0.062), (0.075, 0.056)):
        loop = [(2.62 + 0.3 * max(h, 0) + k * x, 0.33 + k * z) for x, z in g.airfoil(12, 0.26, 0.0, te=0.03)]
        secs.append([low.pt(u, v, h) for u, v in loop])
    g.loft("engines_pylon_drain_L", secs, c, white, angle=40)


def build(coll):
    port = g.collection("engines_port", coll)
    star = g.collection("engines_starboard", coll)
    build_cowl(port)
    build_cowl_details(port)
    build_exhaust(port)
    build_pylon(port)
    for ob in list(port.objects):
        g.mirror_y(ob, coll=star)
    build_fan(g.collection("engines_fans", coll))
