"""Presentation set-up saved with the aircraft: ramp, daylight and named cameras (collection `stage`)."""
import bpy

import g4lib as g
import render as R

CAMERAS = {  # name: (camera, target, lens), aircraft axes
    "cam_hero": ((-15.5, -19.5, 0.4), (13.6, -1.8, 0.5), 36),
    "cam_rear": ((42.0, -21.0, 4.2), (15.2, 0, 0.7), 40),
    "cam_nose": ((-3.6, -4.6, 1.6), (2.9, 0, 0.1), 45),
    "cam_cabin_aft": ((6.35, 0.05, 0.5), (13.0, 0, -0.05), 20),
    "cam_cabin_fwd": ((13.3, 0, 0.5), (6.0, 0, 0), 20),
    "cam_galley": ((5.55, -0.28, 0.62), (5.1, 1.0, 0.0), 15),
    "cam_flight_deck": ((3.78, 0, 0.62), (2.2, 0, 0.1), 18),
}


def setup():
    sc = bpy.context.scene
    before = set(bpy.data.objects)
    R.environment("apron")
    st = g.collection("stage")
    for o in set(bpy.data.objects) - before:
        for c in list(o.users_collection):
            c.objects.unlink(o)
        st.objects.link(o)
    for name, (loc, tgt, lens) in CAMERAS.items():
        cd = bpy.data.cameras.new(name)
        cd.lens, cd.clip_start, cd.clip_end = lens, 0.02, 5000
        cam = bpy.data.objects.new(name, cd)
        st.objects.link(cam)
        R.aim(cam, loc, tgt)
    sc.camera = bpy.data.objects["cam_hero"]
    sc.render.engine = "CYCLES"
    sc.cycles.samples, sc.cycles.use_denoising = 128, True
    sc.cycles.transparent_max_bounces, sc.cycles.max_bounces = 24, 10
    sc.render.resolution_x, sc.render.resolution_y = 1920, 1080
    sc.view_settings.view_transform = "AgX"
    for screen in bpy.data.screens:
        for area in screen.areas:
            if area.type == "VIEW_3D":
                v = area.spaces.active
                v.clip_start, v.clip_end = 0.02, 1000
                v.shading.type = "MATERIAL"
                v.region_3d.view_perspective = "CAMERA"
