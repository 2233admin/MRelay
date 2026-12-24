# Forma-Pipe 0.4.6 reference

This guidance follows the pinned upstream skill and the language specification used by the bundled CLI. [Forma Skill](https://github.com/wrong-nebula/forma/blob/48d3a9879a6b3662c47b7647edee0e91d1ef3d6c/SKILL.md) · [Forma-Pipe specification](https://github.com/wrong-nebula/forma/blob/48d3a9879a6b3662c47b7647edee0e91d1ef3d6c/crates/forma-lang/src/lib.rs)

## Profiles and closed solids

- `extrude2d([(x,y),...], z0, z1)` extrudes a closed outline. `revolve([(r,z),...], segs=32)` rotates a profile about Z. Use `pipe(ro,ri,h)` for a hollow cylinder.
- Use `bevel(vertical,w,segs=3)` on vertical edges and `top_rim`, `bottom_rim` or `outer_rim` for rims. Bevel before hollowing with `shell(t,open_top=true)`. Use `smooth(angle=35)` for curved surfaces with sharp edges.
- `gear(teeth,module=1.0,h=1.0,bore=0)` makes a spur gear. `thread(r0,r1,pitch,turns)` creates a screw thread. `tube([(x,y,z),...],r=0.08)` sweeps a round section along a path.

This loft reuses the same expression macro for three matching profiles. Change the scalar half-extents to taper or slope the solid.

```forma
units("mm")
def outline(a, b) = [(a,b),(-a,b),(-a,-b),(a,-b)]
cover = loft([(0,outline(40,25)),(12,outline(40,25)),(20,outline(36,21))])
section(cover, 10)
```

## Measuring fit

- `features(part)` reports detected planes and cylinders. Use the bore or boss axis, diameter and center to check alignment. Review the estimated wall thickness when present. Use model units for these measurements, and confirm required openings with `section(part,z)` at the relevant height.
- `clearance(a,b)` reports `CLEAR` for a gap, `CONTACT` for touching surfaces or `INTERSECTING` for overlap. Use the reported status when the distance is zero. For a design that needs a gap, compare `min_dist` with the specified clearance.
- Keep independently editable parts as separate named meshes. Here the base and pin stay separate, with the foot of the pin meeting the top of the base at Z = 5 mm.

```forma
units("mm")
base = box(40, 30, 5, z0=0)
pin = cyl(2, 10, z0=5, segs=64)
clearance(base, pin)
```

## Surface finish

Apply `mat(...)` as an operation on the mesh. Colors are sRGB values between 0 and 1. Use `alpha=0.30` for tint or `transmission=0.85, ior=1.45` for refractive glass. Set `double_sided=true` when the surface should be visible from both sides. Use `emissive=(r,g,b), emissive_strength=1.0` for lit lenses. Use `bevel` for edges that need a highlight and `smooth` for curved faces.
