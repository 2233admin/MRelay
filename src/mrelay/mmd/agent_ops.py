# SPDX-License-Identifier: GPL-3.0-only
"""Register in the native MRelay action catalog used by its AI, UI and MCP."""

from ..core.ops import REGISTRY, Operation, Param, Result
from . import assistant as api


def _perform(ctx, params, action):
    try:
        data = api.dispatch(action=action, **params)
        return Result(data.get("completed", True), api.brief(data), data)
    except (ValueError, RuntimeError) as exc:
        return Result(False, str(exc))


def register():
    target = Param("name", "str", "角色根对象名或其子对象名", default="")
    for op in (
        Operation(
            id="mmd.clip_check",
            label="抽检当前角色动画",
            description="Sample evaluated mesh deformation on the current preview range. Restores playhead. Report limitations.",
            params=(Param("name", "str", "角色名", required=True),),
            effect="readonly",
            undo=False,
            run=lambda c, p: _perform(c, p, "clip_check"),
        ),
        Operation(
            id="mmd.kawaii",
            label="烘焙 Kawaii 发束与裙摆骨链",
            description="Only on explicit request after inspection. Bake hair or skirt bone dynamics with body capsules on a separate NLA track over 4–720 animated preview or scene frames. Preserves the action. May generate weighted chains on an auto-rig and mute legacy secondary keys. Check skipped parts and remaining contacts.",
            params=(
                Param("name", "str", "检查结果中的角色根对象名", required=True),
                Param("part", "enum", "发束和裙摆、仅发束或仅裙摆", choices=api.KAWAII_PARTS, default="BOTH"),
                Param("level", "enum", "轻柔、标准或强烈", choices=api.KAWAII_LEVELS, default="NORMAL"),
                Param(
                    "support",
                    "enum",
                    "自动判断、虚拟裙撑或普通裙摆",
                    choices=api.KAWAII_SUPPORT,
                    default="AUTO",
                ),
            ),
            effect="undoable",
            run=lambda c, p: _perform(c, p, "kawaii"),
        ),
        Operation(
            id="mmd.secondary",
            label="烘焙形态键近似回摆",
            description="Only on explicit request for legacy shape-key inertia on one auto-bound mesh. No collision solver. Never combine with Kawaii.",
            params=(Param("name", "str", "角色名", required=True),),
            run=lambda c, p: _perform(c, p, "secondary"),
        ),
        Operation(
            id="mmd.prepare",
            label="为动画准备角色",
            description="Prepare one inspected character for animation on explicit request. Create a Rigify copy of a single unrigged humanoid, or keep the existing rig and fix safe weight defects. Includes hand and hard-part checks on new bindings and combined pose validation. Report unresolved risks.",
            params=(Param("name", "str", "已检查的单个网格或角色名", required=True),),
            run=lambda c, p: _perform(c, p, "prepare"),
        ),
        Operation(
            id="mmd.inspect",
            label="检查 MMD 角色",
            description="Local read-only PMX/PMD or MRelay auto-rig check. Empty name uses selected character. Read before editing. Detailed adds local visual region analysis without uploading.",
            params=(target, Param("detailed", "bool", "检查轮廓和小部件", default=False)),
            effect="readonly",
            undo=False,
            run=lambda c, p: _perform(c, p, "inspect"),
        ),
        Operation(
            id="mmd.bind",
            label="为静态角色创建绑定副本",
            description="Create a Rigify skinned copy of a named upright unrigged mesh. Keeps original hidden. Inspect before use.",
            params=(Param("name", "str", "静态网格对象名", required=True),),
            run=lambda c, p: _perform(c, p, "bind"),
        ),
        Operation(
            id="mmd.mouth",
            label="创建基础嘴部形态键",
            description="Only on explicit request after detailed inspection confirms mouth candidates. Create three mouth shape keys on an unkeyed MRelay auto-rig. Preserves the original mesh.",
            params=(Param("name", "str", "检查过的自动绑定角色名", required=True),),
            run=lambda c, p: _perform(c, p, "mouth"),
        ),
        Operation(
            id="mmd.expression",
            label="修复表情误动点",
            description="After detailed inspection and explicit request only. Repair isolated body vertices accidentally moved by eligible facial keys. Keeps the original displacements for restore.",
            params=(
                Param("name", "str", "检查结果中的角色名", required=True),
                Param("restore", "bool", "恢复原始表情", default=False),
            ),
            run=lambda c, p: _perform(c, p, "expression"),
        ),
        Operation(
            id="mmd.animate",
            label="角色动作与镜头",
            description="Animate a named MRelay role with local editable gestures and one optional camera. Validate completed before claiming success. No render, no external service.",
            params=(
                Param("name", "str", "已检查的角色名", required=True),
                Param(
                    "beats",
                    "str",
                    "1–12 comma separated LOOK_LEFT,LOOK_RIGHT,CENTER,NOD,SHAKE,TILT_LEFT,TILT_RIGHT,BOW,BLINK,WAIT",
                    required=True,
                ),
                Param("seconds", "int", "时长（整秒）", default=5, min=2, max=30),
                Param(
                    "camera",
                    "enum",
                    "新建镜头",
                    choices=("KEEP", "FULL", "MID", "PUSH", "PULL", "MID_PUSH"),
                    default="KEEP",
                ),
                Param("repair", "bool", "生成前保守修复权重和接缝", default=True),
            ),
            run=lambda c, p: _perform(c, p, "animate"),
        ),
        Operation(
            id="mmd.finish",
            label="一键整理角色",
            description="Run local character checks, conservative weight and seam correction and verify comparable motion probes. Preserve existing physics unless requested.",
            params=(
                Param("name", "str", "检查结果中的角色名", required=True),
                Param("dynamics", "bool", "需要重建裙摆和头发物理", default=False),
                Param("mode", "enum", "切换控制器", choices=api.MODES, default="KEEP"),
            ),
            run=lambda c, p: _perform(c, p, "finish"),
        ),
        Operation(
            id="mmd.apply",
            label="调整 MMD 角色",
            description="Adjust an inspected MRelay character locally. BLENDER uses Rigify. PROXY is fitted skirt cloth. SPRING for hair. Preserve shape keys. Keep unspecified parts. Changing physics resets unbaked simulation.",
            params=(
                Param("name", "str", "检查结果中的角色根对象名", required=True),
                Param("mode", "enum", "控制器", choices=api.MODES, default="KEEP"),
                Param("skirt", "enum", "裙摆", choices=api.SKIRTS, default="KEEP"),
                Param("hair", "enum", "头发", choices=api.HAIRS, default="KEEP"),
                Param("repair", "bool", "修复高把握的权重异常", default=False),
                Param("seams", "bool", "只对齐可信接缝权重，保留 UV 与形态键", default=False),
            ),
            run=lambda c, p: _perform(c, p, "apply"),
        ),
    ):
        try:
            existing = REGISTRY.get(op.id)
        except KeyError:
            REGISTRY.add(op)
        else:
            if existing.run.__module__ != __name__:
                raise RuntimeError("MRelay operation name conflict")
