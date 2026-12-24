# SPDX-License-Identifier: GPL-3.0-only
"""Independent, read-only model assignments. Only the host can apply the merged plan."""

from functools import partial
import json
import math
import re


if __package__:
    from .coordinator import Coordinator, SubagentResult
else:
    from coordinator import Coordinator, SubagentResult


def split(goal):
    if not goal.startswith("并排分工："):
        return []
    items = [item.strip() for item in goal[5:].split("|")]
    if not 2 <= len(items) <= 6 or any(not item or len(item) > 160 for item in items):
        raise ValueError("并排分工需要 2 至 6 个目标，每个 1 至 160 字，用 | 分开")
    return items


def validate(plan):
    if "assignments" not in plan:
        return
    rows = plan["assignments"]
    if (
        not plan.get("team")
        or plan["model"]["source"] != "create"
        or not isinstance(rows, list)
        or not 2 <= len(rows) <= 8
    ):
        raise ValueError("无效的分工计划")
    end = 0
    for i, row in enumerate(rows, 1):
        if (
            not isinstance(row, dict)
            or row.get("agent_name") != f"建模{i}"
            or row.get("agent_id") != f"model-{i}"
            or row.get("status") != "completed"
            or not isinstance(row.get("task_name"), str)
            or not 1 <= len(row["task_name"]) <= 160
            or not isinstance(row.get("result"), str)
            or len(row["result"]) > 160
            or type(row.get("start")) is not int
            or row["start"] != end
            or type(row.get("end")) is not int
            or row["end"] <= end
            or type(row.get("offset")) not in (int, float)
            or not math.isfinite(row["offset"])
        ):
            raise ValueError("分工记录与部件不匹配")
        end = row["end"]
    if end != len(plan["model"]["parts"]):
        raise ValueError("分工未覆盖全部部件")


def _axial_stack(crew, model, goal):
    """Solve a dimensioned cap, post and foot. Never infer an arbitrary layout."""
    parts = model["parts"]
    if not 2 <= len(parts) <= 3 or any(p["shape"] != "cylinder" or any(p["rotation"]) for p in parts):
        return False
    if re.search(r"位置|偏移|旋转|倾斜|多根|坐标|中空", goal):
        return False
    number = r"\s*(\d+(?:\.\d+)?)\s*(毫米|厘米|米|mm|cm|m)"

    def size(text, field):
        match = re.search(field + number, text)
        return float(match[1]) * crew._unit(match[2]) if match else None

    groups = {}
    for clause in re.split(r"[,，、;；]", goal):
        key = (
            "base"
            if re.search("底座|底盘|底板", clause)
            else "post"
            if re.search("支柱|立柱|中心柱|支撑杆", clause)
            else "cap"
            if re.search("顶板|顶盖|台面|桌面|顶盘", clause)
            else None
        )
        if key:
            if key in groups:
                return False
            groups[key] = (size(clause, "直径"), size(clause, "(?:厚度?|高度?)"))
    if set(groups) != {"base", "post", "cap"} or any(not h for _, h in groups.values()):
        return False
    if not groups["base"][0] or not groups["cap"][0]:
        return False
    if len({tuple(p["color"]) for p in parts}) != 1:
        return False
    z = 0.0
    stack = []
    for key in ("base", "post", "cap"):
        diameter, height = groups[key]
        if not diameter:
            diameter = min(groups["base"][0], groups["cap"][0]) * 0.25
        stack.append(
            dict(parts[0], size=[diameter, diameter, height], position=[0.0, 0.0, z + height * 0.5])
        )
        z += height
    model["parts"] = stack
    return True


def build(crew, items, info, progress, previous=None, target=None, change=""):
    """One independent plan per asset, in parallel. Merge in input order."""

    def work(i):
        goal = items[i]
        payload = dict(
            goal=goal,
            scene=info.get("scene", {}),
            reference=info.get("reference", ""),
            instruction="只制作 goal 这一件主体。所有位置和尺寸的单位是米，1 厘米=0.01 米。按真实比例，底部贴地 Z=0。逐个列出不同位置的部件。保持所有部件接合。不要加入其他主体。",
        )
        if previous:
            old = previous["assignments"][i]
            parts = previous["model"]["parts"][old["start"] : old["end"]]
            if target is not None and target != i:
                return parts, old["result"], old["offset"]
            local = [
                dict(part, position=[part["position"][0] - old["offset"], *part["position"][1:]])
                for part in parts
            ]
            payload.update(current=crew._compact(dict(source="create", parts=local)), change=change)
        exact = crew._literal_model(goal) if not previous else None
        if exact:
            model, note = exact, "按指定几何参数生成"
        else:
            try:
                model, note = crew._observe("model", json.dumps(payload, ensure_ascii=False), "create")
            except ValueError as exc:
                # Retry only the rejected read-only proposal. Never retry a scene write.
                payload["correction"] = (
                    str(exc)[:120] + "。请逐件列出，每件 count=1，分别给出各自的位置。"
                )
                model, note = crew._observe("model", json.dumps(payload, ensure_ascii=False), "create")
        crew.validate("model", model)
        if model["source"] != "create":
            raise ValueError("未生成模型")
        if not previous and _axial_stack(crew, model, goal):
            note = "按标注尺寸对齐底座、立柱和顶部。未指定的柱径按较小盘径的四分之一估算。"
        elif not previous and crew._panel_assembly(model, goal):
            note = "按标注对齐支撑与面板。板厚按宽度的 1/12 为上限，后板高度按支撑高度估算。"
        elif not previous and crew._fit_supports(model, goal):
            note = "已按承托结构对齐支撑件与顶板。" + note[:125]
        if not re.search("悬空|坐标|位置|偏移|高度为负|离地", goal + change) and not any(
            any(b["rotation"]) for b in model["parts"]
        ):
            floor = min(b["position"][2] - b["size"][2] / 2 for b in model["parts"])
            for b in model["parts"]:
                b["position"][2] = round(b["position"][2] - floor, 6)
        return model["parts"], note, None

    results = {}

    def execute(i):
        try:
            return work(i)
        except Exception as exc:
            raise ValueError(f"建模{i + 1} 规划失败 · {exc}") from exc

    with Coordinator(max_workers=min(4, len(items))) as pool:
        for i, task in enumerate(items):
            pool.spawn(str(i), task, partial(execute, i), agent_name=f"建模{i + 1}")
        for key, value in pool.wait():
            i = int(key)
            results[i] = value
            progress(f"建模{i + 1} · {len(results[i][0])} 件    {len(results)} / {len(items)}")
    parts, rows = [], []
    edge = 0.0
    for i, goal in enumerate(items):
        batch, note, offset = results[i]
        # A bounding sphere also encloses oblique parts.
        if offset is None:
            left = min(b["position"][0] - math.hypot(*b["size"]) / 2 for b in batch)
            offset = previous["assignments"][i]["offset"] if previous else edge - left
            batch = [
                dict(b, position=[round(b["position"][0] + offset, 6), *b["position"][1:]])
                for b in batch
            ]
        edge = max(b["position"][0] + math.hypot(*b["size"]) / 2 for b in batch) + 0.15
        row = SubagentResult(f"model-{i + 1}", goal, f"建模{i + 1}", "completed", note, "").to_dict()
        rows.append(dict(row, start=len(parts), end=len(parts) + len(batch), offset=offset))
        parts.extend(batch)
    if not previous:
        shift = (edge - 0.15) / 2
        for row in rows:
            row["offset"] -= shift
        for part in parts:
            part["position"][0] = round(part["position"][0] - shift, 6)
    model = dict(source="create", parts=parts)
    crew.validate("model", model)
    return model, rows


def review(result):
    """Call out scale conflicts and cross-agent intersections before any write."""
    ranges = []
    sizes = []
    for row in result["assignments"]:
        parts = result["model"]["parts"][row["start"] : row["end"]]

        def extent(b):
            return (math.hypot(*b["size"]) if any(b["rotation"]) else b["size"][0]) / 2

        ranges.append(
            (
                min(b["position"][0] - extent(b) for b in parts),
                max(b["position"][0] + extent(b) for b in parts),
            )
        )
        sizes.append(max(max(b["size"]) for b in parts))
    reason = ""
    if any(a[1] >= b[0] for a, b in zip(ranges, ranges[1:])):
        reason = "分工主体的水平范围发生重叠，请核对尺寸和间距。"
    elif max(sizes) > min(sizes) * 8:
        reason = "各主体的最大部件尺寸相差超过 8 倍，请核对单位和比例。"
    if reason:
        result["review"] = dict(decision="check", reason=(reason + result["review"]["reason"])[:120])


def addressed(change, rows):
    match = re.match(r"^@建模(\d+)\s*[:：,，]?\s*(.*)$", change.strip(), re.S)
    if not match:
        return None, change
    index = int(match[1]) - 1
    if not 0 <= index < len(rows) or not match[2].strip():
        raise ValueError("请指定有效的建模成员和修改意见")
    return index, match[2].strip()
