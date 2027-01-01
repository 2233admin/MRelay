# SPDX-License-Identifier: GPL-3.0-only
import json
from pathlib import Path

from . import backend, convert, motion, rig

STATIC = {".obj", ".gltf", ".glb", ".fbx"}
MODEL = {".pmd", ".pmx"} | STATIC
MOTION = {".vpd", ".vmd"}
PRESETS = {"MMD": "MMD 原生", "BLENDER": "Blender 原生", "HYBRID": "混合绑定"}
PHYS = {
    "MMD": "原始刚体",
    "DAMPED": "高阻尼",
    "SPRING": "弹簧",
    "CLOTH": "布料",
    "PROXY": "代理",
    "OFF": "关闭",
}
OPTIONS = {
    "mode": ("绑定方案", PRESETS),
    "weight": ("模型权重", {"KEEP": "原始权重", "AUTO": "自动权重", "ENV": "骨骼封套"}),
    "material": ("材质", {"MMD": "MMD", "PBR": "PBR", "TOON": "Toon · Cycles"}),
    "face": ("表情", {"KEYS": "形态键", "MMD": "MMD 联动", "FACE": "面部控制器"}),
    "skirt": ("裙子", PHYS),
    "hair": ("头发", PHYS),
    "bust": ("胸部", {k: v for k, v in PHYS.items() if k not in ("CLOTH", "PROXY")}),
    "ribbon": ("飘带 / 披风", PHYS),
    "other": ("其他刚体", {k: v for k, v in PHYS.items() if k in ("MMD", "OFF", "DAMPED")}),
    "fit": ("动作 / 镜头", {"ORIGINAL": "保留比例", "HEIGHT": "适配身高", "NATIVE": "原生镜头"}),
    "timing": ("帧率", {"TIME": "按秒同步", "FRAME": "保留帧号"}),
    "layer": ("已有动画", {"NEW": "备份后替换", "LAYER": "保留为底层"}),
}
DEFAULTS = {k: next(iter(v)) for k, (_, v) in OPTIONS.items()}
DEFAULTS.update(
    wait_ai=False,
    detail=True,
    seam_fix=True,
    trial=True,
    gpu=False,
    compact=False,
    motion_fx=True,
    raw=False,
    mode="HYBRID",
    soft=True,
    fill_missing=False,
    simulate=False,
    collision=True,
    remember=False,
)


def preset(opts, mode):
    for k in ("weight", "face", "material", "skirt", "hair", "bust", "ribbon", "other"):
        opts[k] = DEFAULTS[k]
    opts.update(
        wait_ai=False,
        mode=mode,
        fill_missing=mode == "BLENDER",
        face="MMD" if mode == "MMD" else "KEYS",
        simulate=mode == "MMD",
    )
    if mode == "BLENDER":
        opts.update(skirt="PROXY", hair="SPRING", material="PBR", simulate=True)


def validated(values):
    opts = DEFAULTS.copy()
    for k, v in values.items():
        if (k in OPTIONS and isinstance(v, str) and v in OPTIONS[k][1]) or (
            k
            in (
                "wait_ai",
                "detail",
                "seam_fix",
                "trial",
                "gpu",
                "compact",
                "motion_fx",
                "raw",
                "simulate",
                "collision",
                "remember",
                "soft",
                "fill_missing",
            )
            and type(v) == bool
        ):
            opts[k] = v
    if "fill_missing" not in values:
        opts["fill_missing"] = opts["mode"] == "BLENDER"
    return opts


def paths(op):
    paths = (
        [(Path(op.directory) if op.directory else Path(op.filepath).parent) / f.name for f in op.files]
        if op.files
        else [Path(op.filepath)]
    )
    for p in paths:
        if not p.is_file() or p.suffix.lower() not in MODEL | MOTION:
            raise ValueError("文件无法读取或不支持 " + p.name)
    return paths


def run(context, files, opts, target=None, entries=None, progress=None):
    if context.mode != "OBJECT":
        raise ValueError("请切换到物体模式")
    models = [p for p in files if p.suffix.lower() in MODEL]
    if entries is None:
        entries = [motion.parse(p) for p in files if p.suffix.lower() in MOTION]
    needs = any(set(labels) & {"动作", "姿势", "表情", "显示与 IK"} for _, labels in entries)
    if opts["fit"] == "HEIGHT" and not models and not target:
        target = motion.find_root(context.active_object)
    if needs and not models and not target:
        target = motion.find_root(context.active_object)
        if not target and len(motion.roots(context)) == 1:
            target = motion.roots(context)[0]
        if not target:
            raise ValueError("请先选中要应用动作的 MMD 角色")
    if needs and len(models) > 1 and target not in models:
        raise ValueError("请从导入窗口选择动作目标")
    notes = []
    selected = context.active_object
    from . import autobind

    for index, path in enumerate(models):

        def update(fraction, label):
            if progress:
                progress(0.95 * (index + fraction) / len(models), label)

        update(0.025, "读取角色网格")
        static = path.suffix.lower() in STATIC
        settings = opts.copy()
        if settings.get("wait_ai") and not static:
            preset(settings, "MMD")
            settings.update(simulate=False, soft=False, face="KEYS", wait_ai=True)
        if static:
            root, selected = autobind.load_static(context, path, notes, raw=opts.get("raw", False))
            if root is None:
                if entries:
                    raise ValueError("该文件无法自动绑定，请将动作单独导入")
                continue
            settings.update(material="MMD", weight="KEEP", face="KEYS", mode="BLENDER")
        else:
            root = backend.model(path, notes)
        update(0.09, "检查已有骨架和权重")
        if autobind.fit(root, notes, update, static):
            settings.update(weight="KEEP", mode="BLENDER")
        root["mr_mode"] = settings["mode"]
        root["mr_settings"] = json.dumps(settings)
        from .studio import init

        init(root, settings)
        if (
            settings.get("seam_fix")
            and not settings.get("wait_ai")
            and settings["mode"] != "MMD"
            and settings["weight"] == "KEEP"
        ):
            from .assistant import fix_weights

            update(0.73, "核对断边、权重与表情")
            try:
                changed = fix_weights(
                    root, lambda x, s: update(0.73 + 0.025 * x, s), repair=False, seams=True
                )
                if changed["seam_repaired"]:
                    root["mr_seam_count"] = changed["seam_repaired"]
                    notes.append("接缝权重已对齐 " + str(changed["seam_repaired"]) + " 个顶点，可对比原权重")
            except (ValueError, RuntimeError) as exc:
                notes.append("保留原接缝 · " + str(exc)[:100])
        update(0.76, "识别网格分区和物理骨链")
        convert.configure(root, settings, notes)
        update(0.87, "生成动画控制器")
        rig.controls(root, settings["mode"], notes)
        if static and root.get("mr_autobind"):
            from . import bind_review

            update(0.92, "识别手指分叉并复核权重")
            bind_review.add_hands(root)
        if not root.get("mr_rig"):
            root["mr_mode"] = "MMD"
        if settings["face"] == "FACE":
            from . import face

            if face.target(root):
                face.build(root)
            else:
                notes.append("无表情可绑定")
        selected = root.get("mr_rig") or root
        if path == target or len(models) == 1:
            target = root
    if needs and isinstance(target, Path):
        raise ValueError("未匹配到目标角色")
    for entry in entries:
        motion.apply(context, entry, target, notes, opts["timing"], opts["layer"], opts["fit"])
    if selected and models:
        rig.activate(selected)
    if progress:
        progress(1.0, "导入完成")
    return notes
