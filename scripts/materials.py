"""Named procedural material library. Use mat("name"); every part shares these."""
import bpy

_P = {}


def _def(name, color, rough=0.5, metal=0.0, **kw):
    _P[name] = dict(color=color, rough=rough, metal=metal, **kw)


# exterior
_def("paint_white", (0.86, 0.87, 0.88), 0.22, coat=1.0)
_def("paint_navy", (0.005, 0.0075, 0.016), 0.2, coat=1.0)
_def("paint_grey", (0.33, 0.35, 0.38), 0.24, coat=1.0)
_def("paint_silver", (0.55, 0.57, 0.6), 0.25, 0.7, coat=1.0)
_def("paint_gold", (0.55, 0.36, 0.13), 0.25, 0.8, coat=1.0)
_def("polished", (0.88, 0.89, 0.9), 0.09, 1.0)
_def("aluminium", (0.7, 0.71, 0.73), 0.32, 1.0)
_def("titanium", (0.34, 0.31, 0.28), 0.34, 1.0)
_def("steel_dark", (0.16, 0.16, 0.17), 0.4, 1.0)
_def("chrome", (0.95, 0.95, 0.95), 0.04, 1.0)
_def("gap", (0.02, 0.02, 0.022), 0.8)
_def("gear_white", (0.78, 0.79, 0.8), 0.35, coat=0.5)
_def("rubber", (0.018, 0.018, 0.019), 0.82, bump=("noise", 60, 0.08))
_def("composite_black", (0.02, 0.021, 0.024), 0.42)
_def("fan_blade", (0.42, 0.43, 0.45), 0.22, 1.0)
_def("acoustic_liner", (0.4, 0.41, 0.42), 0.5, 0.6)
_def("glass_cabin", (0.82, 0.88, 0.92), 0.02, alpha_glass=0.12)
_def("glass_cockpit", (0.55, 0.62, 0.66), 0.02, alpha_glass=0.3)
_def("light_red", (0.8, 0.02, 0.02), 0.1, emit=6)
_def("light_green", (0.02, 0.8, 0.15), 0.1, emit=6)
_def("light_white", (1, 0.98, 0.94), 0.1, emit=8)
_def("light_lens", (0.9, 0.93, 0.95), 0.05, alpha_glass=0.25)
# interior
_def("leather_cream", (0.66, 0.58, 0.47), 0.48, bump=("leather", 260, 0.12), sheen=0.15)
_def("leather_tan", (0.36, 0.2, 0.1), 0.46, bump=("leather", 260, 0.14), sheen=0.15)
_def("leather_grey", (0.22, 0.225, 0.235), 0.48, bump=("leather", 260, 0.14), sheen=0.1)
_def("leather_black", (0.022, 0.022, 0.025), 0.45, bump=("leather", 260, 0.12))
_def("stitch", (0.75, 0.7, 0.6), 0.8)
_def("fabric_divan", (0.46, 0.42, 0.37), 0.9, bump=("weave", 420, 0.25), sheen=0.4)
_def("fabric_accent", (0.05, 0.1, 0.17), 0.9, bump=("weave", 420, 0.25), sheen=0.4)
_def("headliner", (0.8, 0.77, 0.72), 0.85, bump=("weave", 500, 0.06))
_def("sidewall", (0.7, 0.66, 0.6), 0.7, bump=("weave", 500, 0.05))
_def("carpet", (0.3, 0.27, 0.24), 0.97, bump=("carpet", 330, 0.6), sheen=0.5)
_def("carpet_dark", (0.09, 0.09, 0.1), 0.97, bump=("carpet", 330, 0.6), sheen=0.4)
_def("wood_dark", (0.11, 0.05, 0.025), 0.16, coat=1.0, wood=(0.23, 0.115, 0.055))
_def("wood_light", (0.33, 0.21, 0.12), 0.18, coat=1.0, wood=(0.5, 0.34, 0.2))
_def("stone", (0.6, 0.58, 0.55), 0.12, coat=0.6, marble=(0.24, 0.22, 0.21))
_def("lacquer_ivory", (0.76, 0.72, 0.65), 0.15, coat=1.0)
_def("nickel", (0.72, 0.69, 0.64), 0.2, 1.0)
_def("gold_trim", (0.72, 0.5, 0.24), 0.2, 1.0)
_def("plastic_black", (0.02, 0.02, 0.022), 0.38)
_def("plastic_grey", (0.12, 0.125, 0.135), 0.5)
_def("plastic_light", (0.55, 0.55, 0.54), 0.5)
_def("cockpit_panel", (0.055, 0.06, 0.068), 0.6, bump=("noise", 500, 0.05))
_def("ceramic", (0.85, 0.85, 0.83), 0.06, coat=1.0)
_def("mirror", (0.95, 0.95, 0.95), 0.01, 1.0)
_def("screen_off", (0.004, 0.004, 0.005), 0.06)
_def("led_warm", (1.0, 0.78, 0.52), 0.5, emit=9)
_def("led_cool", (0.75, 0.88, 1.0), 0.5, emit=6)
_def("led_amber", (1.0, 0.45, 0.08), 0.5, emit=5)
_def("glassware", (0.95, 0.97, 0.98), 0.01, alpha_glass=0.15)
_def("linen", (0.8, 0.79, 0.76), 0.95, bump=("weave", 500, 0.2), sheen=0.3)
_def("shade_fabric", (0.78, 0.74, 0.66), 0.9, bump=("weave", 500, 0.12))
_def("ground", (0.24, 0.24, 0.245), 0.75, bump=("noise", 25, 0.15))


def names():
    return sorted(_P)


def mat(name):
    m = bpy.data.materials.get(name)
    return m if m else _build(name, _P[name])


def custom(name, color, rough=0.5, metal=0.0, **kw):
    """Define or fetch an extra material without touching the shared list."""
    if name not in _P:
        _def(name, color, rough, metal, **kw)
    return mat(name)


def emissive_image(name, image, strength=1.6):
    """Screen material that shows an image through UVs."""
    m = bpy.data.materials.get(name)
    if m:
        return m
    m = bpy.data.materials.new(name)
    m.use_nodes = True
    nt = m.node_tree
    b = nt.nodes["Principled BSDF"]
    t = nt.nodes.new("ShaderNodeTexImage")
    t.image = image
    b.inputs["Base Color"].default_value = (0.004, 0.004, 0.005, 1)
    b.inputs["Roughness"].default_value = 0.08
    b.inputs["Emission Strength"].default_value = strength
    nt.links.new(t.outputs["Color"], b.inputs["Emission Color"])
    return m


def _build(name, p):
    m = bpy.data.materials.new(name)
    m.use_nodes = True
    nt = m.node_tree
    N, L = nt.nodes, nt.links
    b = N["Principled BSDF"]
    col = (*p["color"], 1)
    b.inputs["Base Color"].default_value = col
    b.inputs["Roughness"].default_value = p["rough"]
    b.inputs["Metallic"].default_value = p["metal"]
    m.diffuse_color, m.roughness, m.metallic = col, p["rough"], p["metal"]
    if p.get("coat"):
        b.inputs["Coat Weight"].default_value = p["coat"]
        b.inputs["Coat Roughness"].default_value = 0.03
    if p.get("sheen"):
        b.inputs["Sheen Weight"].default_value = p["sheen"]
    if p.get("emit"):
        b.inputs["Emission Color"].default_value = col
        b.inputs["Emission Strength"].default_value = p["emit"]
    if "alpha_glass" in p:
        # thin glazing: mostly transparent plus a glossy reflection, so no refraction noise
        a = p["alpha_glass"]
        b.inputs["Roughness"].default_value = p["rough"]
        b.inputs["Base Color"].default_value = (0.002, 0.002, 0.002, 1)  # a lighter base veils the interior
        tr, mix, fr = N.new("ShaderNodeBsdfTransparent"), N.new("ShaderNodeMixShader"), N.new("ShaderNodeLayerWeight")
        tr.inputs["Color"].default_value = col
        fr.inputs["Blend"].default_value = 0.5
        mx = N.new("ShaderNodeMath")
        mx.operation, mx.use_clamp = "MULTIPLY_ADD", True
        mx.inputs[1].default_value, mx.inputs[2].default_value = 0.8, a
        # Schlick falloff from Facing: the Fresnel output turns into a mirror when seen from inside
        pw = N.new("ShaderNodeMath")
        pw.operation = "POWER"
        pw.inputs[1].default_value = 5.0
        L.new(fr.outputs["Facing"], pw.inputs[0])
        L.new(pw.outputs[0], mx.inputs[0])
        L.new(mx.outputs[0], mix.inputs[0])
        L.new(tr.outputs[0], mix.inputs[1])
        L.new(b.outputs[0], mix.inputs[2])
        L.new(mix.outputs[0], N["Material Output"].inputs["Surface"])
        m.diffuse_color = (*p["color"], 0.3)
    if any(k in p for k in ("wood", "marble", "bump")):
        co = N.new("ShaderNodeTexCoord").outputs["Object"]
    if "wood" in p:
        mp = N.new("ShaderNodeMapping")
        mp.inputs["Scale"].default_value = (1.2, 14, 14)
        L.new(co, mp.inputs["Vector"])
        w = N.new("ShaderNodeTexNoise")
        w.inputs["Scale"].default_value, w.inputs["Detail"].default_value = 2.2, 9
        w.inputs["Distortion"].default_value = 1.4
        r = N.new("ShaderNodeValToRGB")
        r.color_ramp.elements[0].position, r.color_ramp.elements[1].position = 0.32, 0.68
        r.color_ramp.elements[0].color, r.color_ramp.elements[1].color = col, (*p["wood"], 1)
        L.new(mp.outputs[0], w.inputs["Vector"])
        L.new(w.outputs[0], r.inputs[0])
        L.new(r.outputs[0], b.inputs["Base Color"])
    if "marble" in p:
        w = N.new("ShaderNodeTexNoise")
        w.inputs["Scale"].default_value, w.inputs["Detail"].default_value = 5, 12
        w.inputs["Distortion"].default_value = 2.5
        r = N.new("ShaderNodeValToRGB")
        r.color_ramp.elements[0].position, r.color_ramp.elements[1].position = 0.47, 0.54
        r.color_ramp.elements[0].color, r.color_ramp.elements[1].color = (*p["marble"], 1), col
        L.new(co, w.inputs["Vector"])
        L.new(w.outputs[0], r.inputs[0])
        L.new(r.outputs[0], b.inputs["Base Color"])
    if "bump" in p:
        kind, scale, strength = p["bump"]
        t = N.new("ShaderNodeTexVoronoi" if kind == "leather" else "ShaderNodeTexNoise")
        t.inputs["Scale"].default_value = scale
        out = t.outputs[0]
        if kind == "weave":
            wa, wb, ad = N.new("ShaderNodeTexWave"), N.new("ShaderNodeTexWave"), N.new("ShaderNodeMath")
            wa.bands_direction, wb.bands_direction = "X", "Z"
            for q in (wa, wb):
                q.inputs["Scale"].default_value = scale * 0.6
                L.new(co, q.inputs["Vector"])
            L.new(wa.outputs[1], ad.inputs[0])
            L.new(wb.outputs[1], ad.inputs[1])
            out = ad.outputs[0]
        L.new(co, t.inputs["Vector"])
        bp = N.new("ShaderNodeBump")
        bp.inputs["Strength"].default_value = strength
        bp.inputs["Distance"].default_value = 0.002 if kind != "carpet" else 0.004
        L.new(out, bp.inputs["Height"])
        L.new(bp.outputs[0], b.inputs["Normal"])
    return m
