#!/usr/bin/env python3
"""Headless Blender Curve-to-Hair-Card + @kensyouen_Y NPR Custom-Normal Transfer Script.

Usage:
    blender --background --python import_haircard_ir_blender.py -- \
        --ir_json Anima_SampleA_rlvr_v2_ir.json --out_blend hair_cards.blend --out_glb hair_cards.glb
"""
import argparse
import json
import math
import sys
import bpy
from mathutils import Vector


def build_bevel_profile(name="HairCard_ArchedV_Bevel", closed=False):
    curve_data = bpy.data.curves.new(name, type="CURVE")
    curve_data.dimensions = "2D"
    sp = curve_data.splines.new("POLY")
    if closed:
        pts = [(-1.0, 0.0, 0.0, 1.0), (0.0, 0.32, 0.0, 1.0), (1.0, 0.0, 0.0, 1.0), (0.0, -0.25, 0.0, 1.0)]
        sp.use_cyclic_u = True
    else:
        pts = [(-1.0, -0.08, 0.0, 1.0), (-0.5, 0.16, 0.0, 1.0), (0.0, 0.28, 0.0, 1.0), (0.5, 0.16, 0.0, 1.0), (1.0, -0.08, 0.0, 1.0)]
        sp.use_cyclic_u = False
    sp.points.add(len(pts) - 1)
    for i, p in enumerate(pts):
        sp.points[i].co = p
    obj = bpy.data.objects.new(name, curve_data)
    bpy.context.collection.objects.link(obj)
    return obj


def main():
    argv = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
    ap = argparse.ArgumentParser()
    ap.add_argument("--ir_json", required=True)
    ap.add_argument("--out_blend", default="hair_cards.blend")
    ap.add_argument("--out_glb", default="hair_cards.glb")
    args = ap.parse_args(argv)

    bpy.ops.wm.read_factory_settings(use_empty=True)
    ir = json.loads(open(args.ir_json, "r", encoding="utf-8").read())
    hc = Vector(ir["head_center_m"])
    sr = ir["skull_radii_m"]

    bev_open = build_bevel_profile("Bevel_OpenRibbon", closed=False)
    bev_closed = build_bevel_profile("Bevel_ClosedDiamond", closed=True)

    # Smooth ellipsoid proxy for @kensyouen_Y NPR outer normal transfer
    bpy.ops.mesh.primitive_uv_sphere_add(segments=32, ring_count=20, radius=1.0, location=hc)
    proxy = bpy.context.active_object
    proxy.name = "NPR_Normal_Transfer_Proxy"
    proxy.scale = (sr[0] * 1.18, sr[1] * 1.18, sr[2] * 1.18)
    bpy.ops.object.shade_smooth()
    proxy.hide_render = True

    created_objs = []
    for card in ir["cards"]:
        cid = card["card_id"]
        cd = bpy.data.curves.new(f"HairCard_{cid:03d}", type="CURVE")
        cd.dimensions = "3D"
        cd.resolution_u = 6
        cd.bevel_mode = "OBJECT"
        cd.bevel_object = bev_closed if card["cross_section"] == "closed_diamond" else bev_open
        cd.use_fill_caps = (card["cross_section"] == "closed_diamond")

        sp = cd.splines.new("NURBS")
        centers = card["centers_m"]
        wl = card["w_left_m"]
        wr = card["w_right_m"]
        sp.points.add(len(centers) - 1)
        for i, c in enumerate(centers):
            sp.points[i].co = (c[0], c[1], c[2], 1.0)
            half_w = max(0.001, 0.5 * (wr[i] - wl[i]))
            sp.points[i].radius = half_w
        sp.use_endpoint_u = True

        obj = bpy.data.objects.new(f"HairCard_{cid:03d}_{card['zone']}_{card['tier']}", cd)
        bpy.context.collection.objects.link(obj)
        created_objs.append(obj)

    # Convert curves to meshes and transfer smooth NPR custom normals (blended 35% per SiroinoSotai prior)
    bpy.ops.object.select_all(action="DESELECT")
    for obj in created_objs:
        obj.select_set(True)
        bpy.context.view_layer.objects.active = obj
        bpy.ops.object.convert(target="MESH")
        mod = obj.modifiers.new("NPR_DataTransfer", type="DATA_TRANSFER")
        mod.object = proxy
        mod.use_loop_data = True
        mod.data_types_loops = {"CUSTOM_NORMAL"}
        mod.loop_mapping = "POLYINTERP_NEAREST"
        mod.mix_factor = 0.35
        bpy.ops.object.modifier_apply(modifier=mod.name)
        obj.select_set(False)

    bpy.data.objects.remove(proxy, do_unlink=True)
    bpy.ops.wm.save_as_mainfile(filepath=args.out_blend)
    bpy.ops.export_scene.gltf(filepath=args.out_glb, export_format="GLB")
    print(f"Exported {len(created_objs)} Blender Curve+Bevel hair cards -> {args.out_glb}")


if __name__ == "__main__":
    main()
