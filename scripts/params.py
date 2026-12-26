"""Every shared dimension and position, in metres. Single source of truth for all parts.

Axes: +X aft (nose tip x=0), +Y starboard, +Z up, z=0 fuselage reference line. Port (door side) is -Y.

Confidence tags
  [C] published by Gulfstream for the G400 (preliminary data)
  [P] measured on a side-on photo of the G600 (Wikimedia Commons, N766GD, DSC02961), whose nose, cross-section
      and tail are assumed to be shared with the G400. The camera was solved from the seven cabin windows and the
      published G600 length; repeatable to about 5 cm. Tail stations are taken from the tail end.
  [F] published for the sibling G500
  [R] estimate that a review compared with official G400 renders or the 11-passenger floorplan, about 0.1 m
  [E] estimate
"""
import math

import g4lib as g

# ---------------------------------------------------------------- overall
LENGTH = 26.29          # [C] nose tip to stabiliser tip trailing edge
SPAN = 26.31            # [C] over the winglets
HEIGHT = 7.72           # [C]
GROUND_Z = -2.75        # [E] the photo gives -2.54 (7.25 m overall); stretched to the published height
FIN_TOP_Z = GROUND_Z + HEIGHT  # 4.97, top of the bullet fairing

# ---------------------------------------------------------------- fuselage [P] profile, [E] planform
# x, half width, z top, z bottom, z of max width, exponent top, exponent bottom
FUS_ROWS = [
    (0.00, 0.000, -0.577, -0.577, -0.577, 2.0, 2.0),
    (0.05, 0.075, -0.492, -0.640, -0.566, 2.0, 2.0),
    (0.20, 0.185, -0.368, -0.716, -0.548, 2.0, 2.0),
    (0.45, 0.325, -0.222, -0.814, -0.515, 2.0, 2.0),
    (0.78, 0.475, -0.054, -0.912, -0.472, 2.0, 2.0),
    (1.12, 0.615, 0.092, -1.005, -0.428, 2.0, 2.0),
    (1.45, 0.735, 0.224, -1.083, -0.385, 2.0, 2.0),
    (1.88, 0.870, 0.378, -1.147, -0.325, 2.02, 2.0),
    (2.12, 0.935, 0.573, -1.172, -0.280, 2.04, 2.0),
    (2.45, 1.010, 0.815, -1.197, -0.215, 2.06, 2.0),
    (2.78, 1.075, 1.005, -1.218, -0.158, 2.08, 2.0),
    (3.12, 1.130, 1.117, -1.237, -0.110, 2.08, 2.0),
    (3.45, 1.175, 1.190, -1.255, -0.070, 2.06, 2.0),
    (3.78, 1.210, 1.232, -1.270, -0.040, 2.05, 2.0),
    (4.45, 1.255, 1.278, -1.290, -0.010, 2.05, 2.0),
    (5.20, 1.280, 1.290, -1.290, 0.000, 2.05, 2.0),
    (10.0, 1.280, 1.290, -1.290, 0.000, 2.05, 2.0),
    (15.8, 1.280, 1.290, -1.290, 0.000, 2.05, 2.0),
    (17.05, 1.235, 1.275, -1.170, 0.050, 2.05, 2.0),
    (18.12, 1.130, 1.215, -0.970, 0.120, 2.03, 2.0),
    (19.19, 0.970, 1.105, -0.755, 0.180, 2.0, 2.0),
    (20.20, 0.780, 0.960, -0.530, 0.220, 2.0, 2.0),
    (21.20, 0.560, 0.790, -0.300, 0.250, 2.0, 2.0),
    (22.20, 0.320, 0.580, -0.060, 0.260, 2.0, 2.0),
    (22.77, 0.160, 0.410, 0.090, 0.250, 2.0, 2.0),
]
FUS = g.Fuselage(FUS_ROWS)
TAILCONE_X = 22.77      # [P] APU exhaust end of the tail cone

# inner trim surface: 2.31 m wide and 1.18 m above the reference line at the ceiling [C]
LINER = g.Fuselage([(x, w - 0.125, zt - 0.11, zb + 0.11, zm, nt, nb)
                    for x, w, zt, zb, zm, nt, nb in FUS_ROWS if x >= 1.4])

# belly fairing silhouette [E]: x, z of the lowest point (blends out flush at both ends)
BELLY = [(5.60, -1.29), (6.20, -1.37), (6.80, -1.56), (7.50, -1.75), (8.50, -1.87), (9.50, -1.89),
         (12.6, -1.87), (13.8, -1.76), (15.0, -1.54), (16.2, -1.30), (16.9, -1.18)]
BELLY_HALF_W = 1.50     # [E] at the wing root, z about -1.2

# ---------------------------------------------------------------- windows
WIN_X = [6.80, 8.15, 9.50, 10.85, 12.20]  # [R] five per side [C]; pitch 1.32-1.33 in the photo
WIN_Z = 0.232           # [P]
WIN_W, WIN_H = 0.714, 0.523  # [F] horizontal oval
WIN_N = 2.15            # superellipse exponent of the outline
EXITS = [2, 3]          # [R] windows 3 and 4 are over-wing hatches
EXIT_W, EXIT_H, EXIT_R = 0.90, 0.74, 0.20  # [P]


def window_loop(i, side, grow=0.0, seg=56, surf=None):
    """(u, v) outline of cabin window i (0..4). side -1 port, +1 starboard. grow enlarges it."""
    s = surf or FUS
    u, v = s.uv_at_z(WIN_X[i], WIN_Z, side)
    return g.superellipse(u, v, WIN_W + 2 * grow, WIN_H + 2 * grow, WIN_N, seg)


def exit_loop(i, side, grow=0.0):
    u, v = FUS.uv_at_z(WIN_X[i], WIN_Z, side)
    return g.rounded_rect(u, v, EXIT_W + 2 * grow, EXIT_H + 2 * grow, EXIT_R + grow, 8)


# ---------------------------------------------------------------- main door, port forward [R]
# the photo gives centre 4.87, width 0.85, z -0.95 to 1.03 along the painted outline
DOOR_X, DOOR_W = 4.92, 0.90
DOOR_Z0, DOOR_Z1 = -1.03, 1.09  # hinge (bottom) and top, on the skin
DOOR_R = 0.10


def door_loop(grow=0.0):
    v0 = FUS.uv_at_z(DOOR_X, DOOR_Z1, -1)[1]
    v1 = FUS.uv_at_z(DOOR_X, DOOR_Z0, -1)[1]
    return g.resample(g.rounded_rect(DOOR_X, (v0 + v1) / 2, DOOR_W + 2 * grow, abs(v1 - v0) + 2 * grow,
                                     DOOR_R + grow, 6), 0.08)


# baggage door, port aft, below the engine pylon [E]
BAG_X, BAG_Z, BAG_W, BAG_H = 15.95, -0.22, 0.75, 0.85

# ---------------------------------------------------------------- cockpit glazing [P]
GLZ_Z0, GLZ_Z1 = 0.41, 0.77          # lower and upper sill lines of the visible glass
GLZ_POST = ((2.35, 2.49), (2.71, 2.83))  # side post: (fwd x, aft x) at the lower / upper sill
GLZ_AFT = (3.22, 3.51)               # aft edge of the side pane at the lower / upper sill
GLZ_CENTRE_TH = 3.2                  # half width of the centre post in degrees


def _x_at(th, z):
    lo, hi = 1.5, 4.5
    for _ in range(50):
        mid = (lo + hi) / 2
        if FUS.fn(mid, FUS.v(th))[2] < z:
            lo = mid
        else:
            hi = mid
    return (lo + hi) / 2


def pane_loop(kind, side, grow=0.0, seg=14):
    """(u, v) outline of a cockpit pane. kind 'front' or 'side'."""
    th = lambda x, z: FUS.th_at_z(x, z, 1)  # noqa: E731
    if kind == "front":
        a0, a1 = GLZ_CENTRE_TH, th(GLZ_POST[0][0], GLZ_Z0)
        b0, b1 = GLZ_CENTRE_TH, th(GLZ_POST[1][0], GLZ_Z1)
    else:
        a0, a1 = th(GLZ_POST[0][1], GLZ_Z0), th(GLZ_AFT[0], GLZ_Z0)
        b0, b1 = th(GLZ_POST[1][1], GLZ_Z1), th(GLZ_AFT[1], GLZ_Z1)
    base = [(_x_at(t, GLZ_Z0), FUS.v(t)) for t in (g.lerp(a0, a1, k / seg) for k in range(seg + 1))]
    top = [(_x_at(t, GLZ_Z1), FUS.v(t)) for t in (g.lerp(b1, b0, k / seg) for k in range(seg + 1))]
    lp = g.rounded_poly(base + top, 0.035, 5)
    if grow:
        lp = g.offset_loop(lp, grow)
    return [(u, side * v) for u, v in lp]


# ---------------------------------------------------------------- wing [E], low mounted; official renders agree to 0.3-0.5 m
# per station: y, leading edge x, chord, z of the leading edge, incidence (deg, + nose up), t/c
WING = [
    (0.00, 6.95, 7.05, -1.30, 1.5, 0.125),
    (1.25, 7.35, 6.45, -1.23, 1.5, 0.125),
    (4.90, 10.10, 3.55, -1.04, 0.0, 0.110),
    (12.40, 15.75, 1.55, -0.65, -2.0, 0.095),
]
WINGLET_H = 1.55        # [E] rise above the wing tip; outer tip reaches y = SPAN / 2
WINGLET_TIP = (SPAN / 2, 17.95, 0.55, 0.90)  # y, leading edge x, chord, z

# ---------------------------------------------------------------- tail [P], heights stretched by 7 % to the published overall height
# fin outline in side view (x, z)
FIN_LE = [(18.49, 1.24), (18.96, 1.62), (19.21, 1.86), (19.62, 2.37), (20.11, 2.95), (20.59, 3.61),
          (20.84, 3.96), (20.95, 4.32), (21.03, 4.58), (21.16, 4.72), (21.41, 4.87), (21.73, 4.94), (22.06, 4.97)]
FIN_TE = [(22.62, 0.48), (23.74, 3.29), (23.97, 3.87)]
RUDDER_HINGE = [(21.50, 0.78), (23.09, 3.60)]
BULLET_AFT = (25.35, 4.60)
STAB_Z = 4.12           # chord plane of the tailplane
STAB_ROOT = (0.20, 21.24, 3.20)   # y, leading edge x, chord
STAB_TIP = (5.00, 25.10, 1.19)    # [E] span; tip trailing edge at x = LENGTH

# ---------------------------------------------------------------- engines, PW812GA
ENG_Y, ENG_Z = 2.40, 0.77         # [P] nacelle axis
ENG_X0, ENG_X1 = 14.75, 19.65     # [P] inlet lip plane and cowl exit (photo 14.68, 19.53); the nozzle is recessed inside
ENG_R = 0.85                      # [E] max cowl radius (0.88 on the G600, which has larger engines)
ENG_LIP_R = 0.71                  # [E] highlight radius of the inlet lip
FAN_R = 0.559                     # [C] fan diameter 1.118

# ---------------------------------------------------------------- landing gear: tyres [F], stations [P], rest [E]
NG_X, NG_TYRE_R, NG_TYRE_W, NG_TRACK = 2.45, 0.267, 0.184, 0.36
MG_X, MG_Y, MG_TYRE_R, MG_TYRE_W, MG_TRACK = 13.95, 2.05, 0.432, 0.241, 0.46  # twin wheels, trailing link
MG_PIVOT_X = 12.95

# ---------------------------------------------------------------- interior [C] envelope, [R] layout
FLOOR_Z = -0.70
CEIL_Z = 1.18
CABIN_X0, CABIN_X1 = 3.96, 15.03   # cockpit bulkhead, aft lavatory rear wall (11.07 m [C])
BAGGAGE_X1 = 16.89                 # 12.93 m total interior length [C]
AISLE_W = 0.60


def cx(d):
    """Cabin distance (metres aft of the cockpit bulkhead) to aircraft x."""
    return CABIN_X0 + d


# 11-passenger layout, compared with the official floorplan in review: (x0, x1) in metres aft of the cockpit bulkhead.
CLOSET_FWD = (0.00, 0.46)        # both sides
GALLEY = (0.46, 2.05)            # starboard; tall unit 0.61-1.00, counter 1.00-2.05 with the sink aft
ENTRY = (0.49, 1.43)             # port, airstair
CLOSET_ENTRY = (1.50, 2.05)      # port
BULKHEAD_FWD = (2.05, 2.15)      # sliding pocket door to the main cabin
# seats: (centre, facing, side) facing +1 looks aft, -1 looks forward; side -1 port, +1 starboard
SEATS = [
    (2.71, 1, -1), (2.71, 1, 1), (4.36, -1, -1), (4.36, -1, 1),   # forward club four
    (5.40, 1, -1), (7.05, -1, -1),                                # port pair opposite the divan
    (8.53, -1, -1), (8.53, -1, 1),                                # aft pair
]
SEAT_L, SEAT_W = 0.88, 0.66      # upright footprint
SEAT_Y = 0.665                   # seat centreline offset from the aircraft centreline
LEDGE_W = 0.15                   # side ledge width at the sidewall
TABLES = [(3.20, 3.86, -1), (3.20, 3.86, 1), (5.89, 6.55, -1), (7.66, 8.04, -1), (7.66, 8.04, 1)]
DIVAN = (4.96, 7.55, 1)          # three-place, starboard, including the end tables (0.25 each)
CREDENZA = (9.06, 9.62)          # both sides
BULKHEAD_AFT = (9.62, 9.68)      # sliding door to the lavatory
LAV_CLOSET = (9.68, 10.20)       # both sides, faces angled towards the door
LAV = (10.20, 11.07)             # vanity starboard, toilet port

# ---------------------------------------------------------------- open gear bays
# The skins are cut along these outlines; gear.py builds the boxes, frames and doors that fill them.
NOSE_BAY = (2.20, 3.42, 0.19)       # x0, x1, half width at the keel; box roof at NOSE_BAY_Z
NOSE_BAY_R = 0.06
NOSE_BAY_Z = -0.86                  # stays clear of the cockpit floor
MAIN_BAY = (12.99, 1.93, 0.52, 0.72, 0.06)  # centre x, centre |y|, size x, size y, corner radius
MAIN_BAY_DEPTH = 0.20               # above the wing underside, below the upper skin


def nose_bay_outline(grow=0.0):
    """Closed (x, y) outline of the nose gear bay seen from below."""
    x0, x1, hw = NOSE_BAY
    return g.resample(g.rounded_rect((x0 + x1) / 2, 0, x1 - x0 + 2 * grow, 2 * hw + 2 * grow,
                                     NOSE_BAY_R + grow, 5), 0.05)


def main_bay_outline(side, grow=0.0):
    """Closed (x, y) outline of the main leg slot in the wing underside."""
    x, y, sx, sy, r = MAIN_BAY
    return g.resample(g.rounded_rect(x, side * y, sx + 2 * grow, sy + 2 * grow, r + grow, 5), 0.05)
