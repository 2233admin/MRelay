# SPDX-License-Identifier: GPL-3.0-only
"""UE 5.6 Editor: attach a file to a new USD Stage Actor, no asset import."""

from pathlib import Path


def attach(path):
    import unreal

    file = Path(path).expanduser().resolve(strict=True)
    if (
        not file.is_file()
        or file.suffix.lower() not in (".usd", ".usda", ".usdc")
        or any(p.endswith(".partial") for p in file.parts)
    ):
        raise ValueError("请选择完整的 USD 文件")
    if not hasattr(unreal, "UsdStageActor"):
        raise RuntimeError("请先启用 USD Importer 和 Python Editor Script Plugin")
    editor = unreal.get_editor_subsystem(unreal.EditorActorSubsystem)
    before = editor.get_selected_level_actors()
    with unreal.ScopedEditorTransaction("MRelay USD Stage"):
        actor = None
        try:
            actor = editor.spawn_actor_from_class(unreal.UsdStageActor, unreal.Vector(0, 0, 0))
            if not actor:
                raise RuntimeError("当前关卡无法创建 USD Stage Actor")
            actor.set_actor_label("MRelay USD " + file.stem)
            actor.set_root_layer(file.as_posix())
            if not actor.get_editor_property("root_layer").file_path:
                raise RuntimeError("Stage Actor 未接受根图层，请检查输出日志")
            return actor
        except Exception:
            if actor:
                editor.destroy_actor(actor)
            raise
        finally:
            editor.set_selected_level_actors(before)
