---
name: forma-modeling
description: Model new solids and assemblies with Forma-Pipe. Load when the user asks to use Forma, or needs dimensioned geometry with cutouts, repeated parts, or several pieces assembled in Blender.
compatibility: InfHeartOS with the native Forma tools available
allowed-tools: prepare_forma_model apply_forma_model verify_scene_contract get_object_detail_summary get_clean_view3d_as_image
metadata:
  display_name: Forma modeling
  short_description: Build dimensioned parts and named assemblies
  author: InfHeartOS
  category: modeling
---

# Forma modeling

1. **Draft the assembly together.** Choose units, Z-up coordinates, overall dimensions and contact points. Give each editable solid a named assignment and prefix temporary meshes with `_`. Call `prepare_forma_model` with one complete Forma-Pipe script and every exported name in `expected_parts`.
2. **Check the draft.** Use the part bounds and preview to verify size and silhouette. Add targeted queries to the same script. Use `section(part,z)` to check hole loops, `features(part)` to inspect bores, mounting faces or wall thickness, and `clearance(a,b)` to verify contact or a required gap. Use the reported usage hint or failure location to repair the operation, then resubmit the complete script. Use literal profiles and placements when a generated list fails.
3. **Apply the accepted draft.** Pass its ID to `apply_forma_model` and keep the receipt. If the assembly needs another geometry revision, prepare a new draft and pass the previously applied ID as `replace_draft_id` to update the same assembly. Use the receipt's measured world bounds for dimensions and ground contact, and its Blender material names for material checks. Group remaining checks in one `verify_scene_contract` call with the returned `collection` and `object_type: MESH` for part counts. Use the draft preview for a modeling handoff. Set up Blender lighting or renders when presentation is part of the brief.

## Forma-Pipe 0.4.6

- Write `name = shape | operation(...)`. Use scalars for shared dimensions and `def name(args) = expression` for macros. For lists, use literal tuples, or `[expr for i in range(n)]` and compute each coordinate from the scalar index.
- Set units explicitly, for example `units("mm")`. Primitives start centered. Set the center with `at=(x,y,z)` or the base with `z0=Z`. Use finite numbers and an unquoted `x`, `y` or `z` for primitive axes, as in `cyl(r,h,axis=y,segs=32)`. Build from in-script geometry and give each editable copy its own assignment, such as `pin_left = _pin | move(x,y,z)`.
- Make through-cutters extend past both faces and overlap solids before fusing them with `add`. Use `shell(t,open_top=true)` for a top opening and a hollowing cutter that extends below the solid for a bottom opening. Loft with `loft([(z,[(x,y),...]),...])`, keeping points in matching order across sections. Finish a mesh with `| mat("name",color=(r,g,b),metallic=0,roughness=0.5)`.
- For print-ready geometry, work in millimetres and design mating faces, bores and their clearances first. Use `segs=64` for cylinders whose fit matters. Add cosmetic bevels after the functional geometry.

```forma
units("mm")
def hole_centers(n, pitch, x0=0) = [(x0 + i*pitch, 0, 0) for i in range(n)]
rail = box(80, 24, 6) | cut(cyl(3, 12, segs=64), at=hole_centers(3, 20, -20))
section(rail, 0)
features(rail)
```

Read `references/forma-pipe.md` with `skill_read_resource` for fit diagnostics, loft profiles, bevel and shell order, or translucent materials.

## Passenger cars

Use X for length, Y for width and Z = 0 for the ground. Publish the body, four tires and two seats unless the brief specifies a different layout. Center the wheels symmetrically at tire radius above the ground. Cut wells with cylinders along Y, slightly larger than the tires and extending past the body width. Check each tire against the body with `clearance` and confirm all four tire bottoms meet the ground in the draft.

Use tapered loft sections for the body and cabin. Keep a cavity for the seats, use transparent glazing or an open roof, recess the wheel hubs, and seat the lamps in the body. Check the silhouette and joins in the draft's three-quarter preview.
