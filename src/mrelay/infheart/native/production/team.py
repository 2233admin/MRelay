# SPDX-License-Identifier: GPL-3.0-only
"""Bind the original dispatch engine to MRelay's approved scene operations."""

import json
import re

if __package__:
    from .squad_plan import (
        _ZH_QUANTITY,
        _counted,
        _number,
        copy_plan,
        crew_plan,
        is_solo_request,
        wants_team,
    )
    from .dispatch_plan import (
        SceneObject,
        SceneSummary,
        analysis_messages,
        parse_plan,
        plan_shares,
        rules_plan,
        share_duty,
    )
else:
    from squad_plan import (
        _ZH_QUANTITY,
        _counted,
        _number,
        copy_plan,
        crew_plan,
        is_solo_request,
        wants_team,
    )
    from dispatch_plan import (
        SceneObject,
        SceneSummary,
        analysis_messages,
        parse_plan,
        plan_shares,
        rules_plan,
        share_duty,
    )


def _subject(goal):
    # Keep part counts in later specifications out of the subject count.
    return re.split(r"[。；;\n]", goal, maxsplit=1)[0]


def team_enabled(goal, enabled):
    return not is_solo_request(goal) and bool(enabled or wants_team(goal) or copy_plan(_subject(goal)))


def scene_summary(observation):
    return SceneSummary(
        tuple(
            SceneObject(ob["name"], ob["type"], selected=True, faces=ob.get("faces", 0))
            for ob in observation.get("selection", ())
            if ob.get("name") and ob.get("type")
        )
    )


def divide(crew, goal, observation):
    """The original counted-copy rules take precedence over a model's interpretation."""
    if re.search(r"选中|选区|不要创建|删除|不要新建|禁止新建|不新增|沿[XYZ]|间距|中心距", goal, re.I):
        return []
    copies = copy_plan(_subject(goal))
    if not copies and not re.search(
        r"做|建|生成|制作|创建|搭|绘制|设计|create|build|make|model", goal, re.I
    ):
        return []
    if crew._literal_model(goal):
        return []
    text = (
        _subject(goal).replace("几个", "三个", 1).replace("几把", "三把", 1).replace("几张", "三张", 1)
    )
    count, noun = (copies.copies, copies.noun) if copies else _counted(text)
    if count > 8:
        return []
    if count >= 2 and not re.search(r"一[个把张件座台辆].*(?:带|有|含|配|用)", text):
        shares = crew_plan(text, count, chinese=True)
        if len(shares) == count and all(p.placed and len(p.prefixes) == 1 for p in shares):
            match = next((m for m in _ZH_QUANTITY.finditer(text) if _number(m["n"]) == count), None)
            subject = text[match.start("noun") :] if match else noun
            subject = re.split(r"[。；;]|(?:，|并)(?:使用|添加|镜头|灯光|相机|打光)", subject)[0]
            subject = re.sub(r"[，,]?每人一[个把张件座台辆]", "", subject) + goal[len(_subject(goal)) :]
            return [f"制作一个{subject[:140]} · {share.prefixes[0][:30]}" for share in shares]
    if not re.search(r"分别|和一|与一|、|以及|各做| and (?:a|one) ", goal, re.I):
        return []
    scene = scene_summary(observation)
    system, user = analysis_messages(goal, scene, 8, chinese=True)
    field = dict(type="string", maxLength=120)
    shape = crew.obj(
        shape=crew.options("parts none"),
        shares=dict(type="array", maxItems=8, items=crew.obj(label=field, prefix=field, duty=field)),
    )
    raw = crew._complete(
        "dispatch",
        shape,
        system["content"]
        + "\n仅把确实独立的新主体拆为 parts。每个 duty 保留颜色、数量、尺寸和造型。共用部件、单个物体的零件用 none。",
        user["content"],
        1400,
    )
    result = plan_shares(parse_plan(json.dumps(raw), scene), 8, chinese=True)
    if result.shape == "parts" and len(result.shares) >= 2:
        return [s.duty for s in result.shares]
    return []


def object_plan(goal, observation, selection):
    """Only edit explicitly selected objects. Never expand to the whole file."""
    if len(selection) < 2 or not re.search("选中|选区|selected", goal, re.I):
        return []
    if re.search("不要|禁止|无需|跳过|排除|取消|移除|删除|不加|不要|不做|除了|除外|仅对|只对", goal):
        return []
    tools = []
    if "倒角" in goal:
        tools.append("BEVEL")
    if "细分" in goal:
        tools.append("SUBSURF")
    if "平滑着色" in goal:
        tools.append("SMOOTH")
    if not tools:
        return []
    scene = scene_summary(observation)
    if sorted(o.name for o in scene.objects) != sorted(selection) or any(
        o.type != "MESH" for o in scene.objects
    ):
        raise ValueError("分组修改需要仅选择网格对象，最多 160 件")
    shares = rules_plan(goal, scene, 8, chinese=True)
    if shares.shape != "objects":
        return []
    return [
        dict(
            agent_name=f"建模{i}",
            task_name=share_duty(share, shares, chinese=True)[:160],
            objects=list(share.objects),
            tools=tools.copy(),
        )
        for i, share in enumerate(shares.shares, 1)
    ]


def validate_work(plan, names=None):
    if "object_work" not in plan:
        return
    rows = plan["object_work"]
    if (
        not plan.get("team")
        or plan["model"]["source"] != "selection"
        or not isinstance(rows, list)
        or not 2 <= len(rows) <= 8
        or plan.get("assignments")
    ):
        raise ValueError("场景分工不合法")
    seen = set()
    for i, row in enumerate(rows, 1):
        if (
            not isinstance(row, dict)
            or row.get("agent_name") != f"建模{i}"
            or not isinstance(row.get("task_name"), str)
            or not isinstance(row.get("objects"), list)
            or not row["objects"]
            or not isinstance(row.get("tools"), list)
            or not row["tools"]
            or any(t not in ("BEVEL", "SUBSURF", "SMOOTH") for t in row["tools"])
            or len(set(row["tools"])) != len(row["tools"])
        ):
            raise ValueError("无效的工具或对象分配")
        for name in row["objects"]:
            if not isinstance(name, str) or not name or name in seen:
                raise ValueError("重复或无效的目标")
            seen.add(name)
    if names is not None and seen != set(names):
        raise ValueError("分工与实际选区不同，请重新规划")
