"""Assemble the aircraft.

blender -b --factory-startup -P scripts/build.py -- [--only cabin,fuselage] [--out file.blend]
"""
import argparse
import importlib
import os
import sys
import time
import traceback

import bpy

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
PARTS = ["fuselage", "wings", "tail", "engines", "gear", "cabin", "furniture", "cockpit"]


def main():
    argv = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", default="")
    ap.add_argument("--out", default=os.path.join(HERE, "..", "model", "gulfstream_g400.blend"))
    a = ap.parse_args(argv)
    todo = [p for p in a.only.split(",") if p] or PARTS

    for ob in list(bpy.data.objects):
        bpy.data.objects.remove(ob)
    for c in list(bpy.data.collections):
        bpy.data.collections.remove(c)
    sc = bpy.context.scene
    sc.unit_settings.system = "METRIC"

    import g4lib as g
    import params as P
    root_c = g.collection("G400")
    root = g.empty("G400_ROOT", (0, 0, -P.GROUND_Z), root_c)
    failed = []
    for part in todo:
        t = time.time()
        c = g.collection(part, root_c)
        try:
            importlib.import_module("parts." + part).build(c)
        except Exception:
            traceback.print_exc()
            failed.append(part)
        obs = list(c.all_objects)
        for ob in obs:
            if ob.parent is None:
                ob.parent = root
        polys = sum(len(o.data.polygons) for o in obs if o.type == "MESH")
        print(f"PART {part}: {len(obs)} objects, {polys} polygons, {time.time() - t:.1f}s")
    if not a.only:
        import stage
        stage.setup()
    out = os.path.abspath(a.out)
    os.makedirs(os.path.dirname(out), exist_ok=True)
    bpy.ops.wm.save_as_mainfile(filepath=out, compress=True)
    print("SAVED", out)
    if failed:
        print("FAILED PARTS:", failed)
        sys.exit(1)


main()
