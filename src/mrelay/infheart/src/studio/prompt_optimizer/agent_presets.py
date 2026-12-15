"""Built-in Agent presets seeded once into the user's preset library.

They land in the built-in Agent group as ordinary presets, so the user can
edit, reorder or delete them; deleting one does not bring it back.
"""

from __future__ import annotations

AGENT_PRESET_GROUP = "agent"
# Off until the feature is polished: no composer button, no seeding, no Agent chip in the library.
AGENT_PRESETS_ENABLED = True
AGENT_PRESET_SEED_KEY = "agent_presets_v1"

# (title, text) pairs in English; callers translate them when seeding.
BUILTIN_AGENT_PRESETS: tuple[tuple[str, str], ...] = (
    (
        "Plan first",
        "Before doing anything, make a step-by-step plan for the task below, list the tools you "
        "will use, and wait for my confirmation. Task: ",
    ),
    (
        "Scene check",
        "Inspect the current Blender scene: list its objects, materials, lights and cameras, point "
        "out problems such as missing textures, unapplied scale or overlapping objects, and suggest "
        "fixes. Do not change anything yet.",
    ),
    (
        "Tidy the scene",
        "Tidy the scene: sort objects into collections by type, give objects and materials clear "
        "names, and remove unused data. Tell me what you will change before you start.",
    ),
    (
        "Idea to 3D model",
        "Turn this idea into a 3D asset: first generate a front-view concept image on a plain "
        "background, then convert it into a 3D model and place it at the 3D cursor. Idea: ",
    ),
    (
        "Light and frame",
        "Set up three-point lighting and a camera for the selected object, frame it well, and "
        "render a preview image.",
    ),
    (
        "Style variations",
        "Generate 4 style variations of the image described below, keep the subject consistent, "
        "and show them side by side for comparison. Description: ",
    ),
    (
        "Story to storyboard",
        "Split the story below into a 6-shot storyboard. For each shot give the framing, the camera "
        "move and a generation prompt, then generate a key frame for every shot. Story: ",
    ),
)
