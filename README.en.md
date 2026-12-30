<div align="center">

# MRelay

### Turn your AI agent into a modeler, a patternmaker and an FX artist in Blender

One picture, one sentence. The agent does the work. The tools measure it, catch the mistakes and keep every version.

[![License](https://img.shields.io/badge/license-GPL--3.0-blue)](LICENSE)
[![Blender](https://img.shields.io/badge/Blender-5.3+-orange?logo=blender&logoColor=white)](https://www.blender.org/)
[![Tests](https://github.com/2233admin/MRelay/actions/workflows/unit.yml/badge.svg)](https://github.com/2233admin/MRelay/actions/workflows/unit.yml)
[![Stars](https://img.shields.io/github/stars/2233admin/MRelay?style=social)](https://github.com/2233admin/MRelay/stargazers)

[中文](README.md) · **English**

[Install](#install) · [Clothes from a picture](#clothes-from-a-picture) · [Bubbles and yogurt](#bubbles-yogurt-and-silk) · [Everything it does](#everything-it-does)

![Bubbles crowd together and share flat walls; yogurt drops in and shoves them aside](docs/media/bubbles.webp)

<sub>Every bubble is simulated: they crowd, pop and drift away. Claude Opus 5.6 wrote the solver. All of it runs inside Blender.</sub>

</div>

## Clothes from a picture

**Most AI generators hand you one fused lump of mesh. This one drafts patterns: it reads the picture, draws the pieces, sews them, dresses the body and lets the cloth fly.**

| Maid dress: pattern → dressed → spinning | School uniform: every pleat comes from the pattern |
|:---:|:---:|
| ![Maid dress](docs/media/maid.webp) | ![School uniform](docs/media/school.webp) |

It works in the order a real garment is made: **measure → block → draft → check → paper pattern → sew → simulate → move**.

- **You can really cut it.** The same pieces export as a 1:1 PDF, as A4 pages for a home printer, and as DXF for garment CAD, with seam allowance, notches and grain lines.
- **Checked before it is sewn.** Do both sides of a seam match? Do the dart legs match? Will the neckline end in a spike? The program measures first.
- **No clipping when it moves.** Both clips above were checked on all 60 frames: 0 points of cloth inside the body, 1.07x stretch at most.
- **The pattern is the UV map.** Paint prints straight onto the pieces. Nothing to unwrap.

<details>
<summary>From drawing to pattern to dressed body, step by step</summary>

![Drawing, 2D pattern pieces, dressed result (labels in Chinese)](research/garment/result.png)

</details>

It solves on the GPU: [ZOZO's contact solver](https://github.com/st-tech/ppf-contact-solver) handles sewing and shape, [Newton](https://github.com/newton-physics/newton) handles motion. Both are installed separately. How it works: [garment guide](research/garment/README.md) (Chinese).

## Bubbles, yogurt and silk

| Yogurt: squirts, sticks, slides, strings and snaps | Knitting: every stitch is a real loop, not a texture |
|:---:|:---:|
| ![Yogurt](docs/media/yogurt.webp) | ![Wool sock](docs/media/knit.webp) |

- **`lookdev.squirt`**: squirt or drip yogurt and honey onto any model. 144 frames take 6 to 20 seconds on a CPU, then you just scrub the timeline.
- **Soap bubbles**: where two press together they share one flat wall, like real soap. The colors come from thin-film interference, not a texture.
- **`lookdev.knit`**: white silk, black silk, cotton socks and sweaters, knitted stitch by stitch onto the model, and they move with it.
- **Also**: footprints in snow, socks soaked by melting snow, wet footprints out of the bathroom, and stockings that come off.

## Scenes from a reference

| Phone: glossy plastic, glass, plush | Manhole: cast iron relief, puddles, paving |
|:---:|:---:|
| ![Phone](evals/lookdev/phone.webp) | ![Manhole](evals/lookdev/manhole.webp) |

Both are built from scratch by scripts in this repo and rendered in EEVEE. No retouching. One command renders them again.

## From concept art to character

![Top: concept art. Bottom: the hair built from it](docs/media/hair.webp)

Split the sheet → body → face → hair → clothes → rig → shading. Every step is laid over the drawing and must pass its check before the next one starts. This part is improving fast; the picture shows where it really is today.

## Install

You need [Blender 5.3](https://www.blender.org/download/) or newer.

```
git clone https://github.com/2233admin/MRelay
cd MRelay
blender --command extension build --source-dir src/mrelay
blender --command extension install-file -r user_default --enable mrelay-0.2.0.zip
```

If `blender` is not found, use the full path to the program. You can also install the zip from inside Blender: Edit → Preferences → Get Extensions → the menu at the top right → Install from Disk.

In the 3D viewport, press <kbd>Alt</kbd> + <kbd>&#96;</kbd> (the key above Tab) to open the workbench. If you have an older `MRelay` or `MRelayStudio`, disable it first.

Platforms: Windows x64, Linux x64, macOS 11+ (Apple silicon). On Linux, text input in the workbench and some shader effects do not work yet.

## How to use it

**With Claude Code or another agent**: turn on the local service on the MRelay page in Preferences, copy the client configuration, paste it into your agent, then just ask:

> Knit white silk over this ball, pile big soap bubbles on top, then drip some yogurt on it.

> Draft a pleated school uniform from this picture, put it on the body and spin it around.

**Without a window**: the agent can start a headless Blender by itself and hand you a picture when it is done. See the [MCP guide](docs/MCP.md) (Chinese).

**Inside Blender**: the workbench has chat, approvals and previews. Bring your own model.

The names in the interface and many presets are in Chinese for now. Your agent reads them fine.

## Everything it does

| Area | What it can do | Main operations |
|---|---|---|
| Clothes | Draft from a picture, paper patterns, sew and dress, find clipping, move with the body | `tailor.*` |
| Effects | Yogurt, bubbles, knitting, snow, wet footprints, stockings on and off | `lookdev.squirt` `knit` `snow_field` `wet_prints` `stocking` |
| Toon | Cel shading and a physically lit toon style, outlines with varying width, pencil, brush and hatching | `lookdev.toon_apply` `pencil_lines` `toon_film` |
| Reading pictures | Recover the camera from a reference, trace it flat, report where the render differs | `lookdev.picture_*` |
| Modeling | Step by step with a check at every step; booleans, arrays, scattering | `model.*` `geometry.*` |
| Characters | 7 body types, heads, hair, rigging, checked against the drawing | `character.*` `groom.*` |
| Procedural | Recipes with parameters, a whole batch at once | `recipe.*` |
| Textures | Seamless textures, environment panoramas, relief meshes | `lookdev.make_texture` `make_environment` |
| Shots | Cameras, depth of field, cuts, video | `shots.*` |
| Delivery | FBX, USD, GLB, DNA, PSD and EXR, with a check report | `delivery.*` |

More than 460 operations in all. **Not yet**: general fluids such as pouring a glass of water, general keyframe animation (head turns, expressions, zooms), and fog. Progress is in [issue 76](https://github.com/2233admin/MRelay/issues/76).

## Why it exists

Models will keep getting better at drawing and scripting. Some things still will not go away, and those are what MRelay does:

- **Rulers**: a program decides whether the work is good, not the model's own word. Holes, clipping and render differences come with numbers and places.
- **Hands**: every operation has fixed parameters and results. It can be undone and replayed, and the same input gives the same picture.
- **Standard parts**: bodies, recipes, materials and benchmark scenes are reusable. Start a character today, finish it with another model tomorrow.
- **Safety**: offline by default, and online only to hosts you allow. It asks before every send that carries content, unless you gave that host standing permission, and keeps a record.

Whether the tools help is tested, not claimed: the same job with them and without them, in [ablation](evals/ablation/README.md) (Chinese).

## Credits

- The effects were inspired by work [@Sakura_Rabbiter](https://x.com/Sakura_Rabbiter) has shown in public. The code is our own; none of their project files were used.
- Cloth solving: [ZOZO ppf-contact-solver](https://github.com/st-tech/ppf-contact-solver) and [Newton](https://github.com/newton-physics/newton).
- [qinglong-CPP3Dmodeling-skills](https://github.com/sdbds/qinglong-CPP3Dmodeling-skills) by @sdbds, AGPL-3.0. The hair workflow learned its acceptance rules from this project, and its face check is included unchanged with its own license.
- The full lists: [hair tools](docs/借物表.md) and [toon rendering and lines](docs/手册.md#卡通渲染) (Chinese).

## License

[GPL-3.0-only](LICENSE). See also the [third-party notices](src/mrelay/infheart/THIRD_PARTY_NOTICES.md).

<div align="center">

**If you like where this is going, leave a ⭐.**

</div>
