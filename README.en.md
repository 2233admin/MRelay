<div align="center">

<img src="docs/media/hero.webp" width="100%" alt="MRelay: bubbles, a maid dress, a school uniform, yogurt and knitting, all simulated in Blender">

<h1>Your coding agent is a VFX studio now</h1>

**Give it one picture and one sentence. It drafts patterns, sews clothes, blows bubbles and knits silk, in Blender.**<br>
The tools measure the work, catch the mistakes and keep every version. Claude Opus 5.6 wrote the bubble and yogurt solvers. All open source.

[![Blender 5.3+](https://img.shields.io/badge/Blender-5.3+-F5792A?style=for-the-badge&logo=blender&logoColor=white)](https://www.blender.org/)
[![Claude Code](https://img.shields.io/badge/Claude_Code-ready-D97757?style=for-the-badge&logo=claude&logoColor=white)](docs/MCP.md)
[![Tests](https://img.shields.io/github/actions/workflow/status/2233admin/MRelay/unit.yml?style=for-the-badge&label=tests)](https://github.com/2233admin/MRelay/actions/workflows/unit.yml)
[![GPL-3.0](https://img.shields.io/badge/license-GPL--3.0-4c8bf5?style=for-the-badge)](LICENSE)

[中文](README.md) · **English**

[Start with one paste](#-start-with-one-paste) · [Clothes from a picture](#-clothes-from-a-picture) · [Bubbles and yogurt](#-bubbles-yogurt-and-silk) · [Everything it does](#-everything-it-does) · [Download](https://github.com/2233admin/MRelay/releases/latest)

| **460+** | **0 points** | **6 to 20 s** | **1:1** |
|:---:|:---:|:---:|:---:|
| operations your agent can call | through the body, 60 frames checked | for 144 frames of yogurt, on a CPU | paper patterns you can print and cut |

</div>

## 🚀 Start with one paste

Install [Blender 5.3](https://www.blender.org/download/), then paste this into Claude Code:

```
Install https://github.com/2233admin/MRelay for me.
Follow "Install by hand" in README.en.md to download and install the Blender extension,
then connect its MCP server to yourself. Tell me what each step does before you run it.
```

Restart Claude Code, then just ask:

> Knit white silk over this ball, pile big soap bubbles on top, then drip some yogurt on it.

> Draft a pleated school uniform from this picture, put it on the body and spin it around.

No need to open Blender. The agent starts it in the background by itself. Clothes also need a GPU and two solvers, see [Clothes from a picture](#-clothes-from-a-picture).

<details>
<summary><b>Install by hand</b></summary>

**1. Install the extension.** Download [the package](https://github.com/2233admin/MRelay/releases/latest/download/mrelay-0.2.0.zip) (79 MB) and drag it into the Blender window without unzipping it. Or use the command line (if `blender` is not found, use the full path to the program):

```
curl -L -o mrelay-0.2.0.zip https://github.com/2233admin/MRelay/releases/latest/download/mrelay-0.2.0.zip
blender --command extension install-file -r user_default --enable mrelay-0.2.0.zip
```

**2. Connect Claude Code.** Replace the three paths with yours: project folder, Blender program, extension folder.

```
claude mcp add mrelay -e MRELAY_PROJECT="D:/MyProject" -e BLENDER_PATH="C:/Program Files/Blender Foundation/Blender 5.3/blender.exe" -- "C:/Users/<you>/AppData/Roaming/Blender Foundation/Blender/5.3/extensions/user_default/mrelay/bin/windows-x64/rust-blender-mcp.exe"
```

On Linux use `bin/linux-x64/rust-blender-mcp`. For other agents see the [MCP guide](docs/MCP.md) (Chinese).

**Or chat inside Blender:** in the 3D viewport press <kbd>Alt</kbd> + <kbd>&#96;</kbd> (the key above Tab) to open the workbench, with chat, approvals and previews. Bring your own model. If you have an older `MRelay` or `MRelayStudio`, disable it first. The interface is in Chinese for now; your agent reads it fine.

Platforms: Windows x64, Linux x64, macOS 11+ (Apple silicon). On Linux, text input in the workbench and some shader effects do not work yet.

</details>

## 🧵 Clothes from a picture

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

## 🫧 Bubbles, yogurt and silk

![Bubbles crowd together and share flat walls; yogurt drops in and shoves them aside](docs/media/bubbles.webp)

| Yogurt: squirts, sticks, slides, strings and snaps | Knitting: every stitch is a real loop, not a texture |
|:---:|:---:|
| ![Yogurt](docs/media/yogurt.webp) | ![Wool sock](docs/media/knit.webp) |

- **`lookdev.squirt`**: squirt or drip yogurt and honey onto any model. 144 frames take 6 to 20 seconds on a CPU, then you just scrub the timeline.
- **Soap bubbles**: where two press together they share one flat wall, like real soap. The colors come from thin-film interference, not a texture.
- **`lookdev.knit`**: white silk, black silk, cotton socks and sweaters, knitted stitch by stitch onto the model, and they move with it.
- **`lookdev.showcase`**: lights, backdrop and camera set up in one call, sized to your model. Take it down and your scene is back as it was.
- **Also**: footprints in snow, socks soaked by melting snow, wet footprints out of the bathroom, and stockings that come off.

## 🏙️ Scenes from a reference

| Phone: glossy plastic, glass, plush | Manhole: cast iron relief, puddles, paving |
|:---:|:---:|
| ![Phone](evals/lookdev/phone.webp) | ![Manhole](evals/lookdev/manhole.webp) |

Both are built from scratch by scripts in this repo and rendered in EEVEE. No retouching. One command renders them again.

## 🎎 From concept art to character

![Top: concept art. Bottom: the hair built from it](docs/media/hair.webp)

Split the sheet → body → face → hair → clothes → rig → shading. Every step is laid over the drawing and must pass its check before the next one starts. This part is improving fast; the picture shows where it really is today.

## ⚔️ Compared with letting AI write Blender scripts

| | AI writes a script each time | MRelay |
|---|---|---|
| Clothes | A mesh shaped like clothes | Real pattern pieces, sewn, ready to print and cut |
| Is it right? | The model says "done" | A program measures clipping and tearing, with numbers and places |
| Fluids, cloth, bubbles | Written from zero every time | Solvers ready to call |
| One change | Often a full rewrite | Fixed parameters, undo, replay |

## 🧰 Everything it does

More than 460 operations, and your agent can call every one.

<details>
<summary><b>Show the full table</b></summary>

| Area | What it can do | Main operations |
|---|---|---|
| Clothes | Draft from a picture, paper patterns, sew and dress, find clipping, move with the body | `tailor.*` |
| Effects | Yogurt, bubbles, knitting, snow, wet footprints, stockings on and off | `lookdev.squirt` `knit` `showcase` `snow_field` `wet_prints` `stocking` |
| Toon | Cel shading and a physically lit toon style, outlines with varying width, pencil, brush and hatching | `lookdev.toon_apply` `pencil_lines` `toon_film` |
| Reading pictures | Recover the camera from a reference, trace it flat, report where the render differs | `lookdev.picture_*` |
| Modeling | Step by step with a check at every step; booleans, arrays, scattering | `model.*` `geometry.*` |
| Characters | 7 body types, heads, hair, rigging, checked against the drawing | `character.*` `groom.*` |
| Procedural | Recipes with parameters, a whole batch at once | `recipe.*` |
| Textures | Seamless textures, environment panoramas, relief meshes | `lookdev.make_texture` `make_environment` |
| Shots | Cameras, depth of field, cuts, video | `shots.*` |
| Delivery | FBX, USD, GLB, DNA, PSD and EXR, with a check report | `delivery.*` |

</details>

**Not yet**: general fluids such as pouring a glass of water, general keyframe animation (head turns, expressions, zooms), and fog. Progress is in [issue 76](https://github.com/2233admin/MRelay/issues/76).

## 💡 Why it exists

Models will keep getting better at drawing and scripting. Some things still will not go away, and those are what MRelay does:

- **Rulers**: a program decides whether the work is good, not the model's own word. Holes, clipping and render differences come with numbers and places.
- **Hands**: every operation has fixed parameters and results. It can be undone and replayed, and the same input gives the same picture.
- **Standard parts**: bodies, recipes, materials and benchmark scenes are reusable. Start a character today, finish it with another model tomorrow.
- **Safety**: offline by default, and online only to hosts you allow. It asks before every send that carries content, unless you gave that host standing permission, and keeps a record.

Whether the tools help is tested, not claimed: the same job with them and without them, in [ablation](evals/ablation/README.md) (Chinese).

## 🙏 Credits

- The effects were inspired by work [@Sakura_Rabbiter](https://x.com/Sakura_Rabbiter) has shown in public. The code is our own; none of their project files were used.
- Cloth solving: [ZOZO ppf-contact-solver](https://github.com/st-tech/ppf-contact-solver) and [Newton](https://github.com/newton-physics/newton).
- [qinglong-CPP3Dmodeling-skills](https://github.com/sdbds/qinglong-CPP3Dmodeling-skills) by @sdbds, AGPL-3.0. The hair workflow learned its acceptance rules from this project, and its face check is included unchanged with its own license.
- [Toon rendering and lines](docs/手册.md#卡通渲染): the full list (Chinese).

## 📄 License

[GPL-3.0-only](LICENSE). Files marked `see NOTICE` ask you to [keep the attribution](NOTICE) when you pass them on, changed or not; the models you make are yours and need none. In a paper, please [cite it](CITATION.cff). See also the [third-party notices](src/mrelay/infheart/THIRD_PARTY_NOTICES.md).

<div align="center">

### Welcome to the era of agents that make their own VFX

**Leave a ⭐ and watch what it makes next.**

</div>
