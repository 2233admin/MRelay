# SPDX-License-Identifier: GPL-3.0-only
"""Route an authorized preparation goal to local operators with one undo boundary."""

from . import assistant, diagnostics


def run(name, notify):
    owner, meshes, is_mmd = diagnostics.target(name)
    static = not is_mmd and owner.type == "MESH"
    if static:
        before = diagnostics.generic(owner, meshes, progress=lambda p, s: notify(0.15 * p, s))
        if not before.get("recognition", {}).get("ready"):
            raise ValueError(before.get("recognition", {}).get("summary") or "未确认适合绑定的单个人形")
        report = diagnostics.bind(name=owner.name, progress=lambda p, s: notify(0.15 + 0.85 * p, s))
        route = "新建绑定副本"
    else:
        report = assistant.finish(name, progress=notify)
        route = "保留骨架，检查并复核蒙皮"
    return summary(report, route)


def summary(report, route):
    fit = report.get("initial_fit", {})
    hands = fit.get("fingers", {})
    hard = fit.get("rigid_parts", {})
    stress = report.get("stress", {})
    quality = stress.get("quality", {})
    combo = stress.get("combo", {})
    lines = [route]
    if hands.get("applied"):
        lines.append(f"手指 {hands['fingers']} 根，控制骨 {hands['controls']} 根")
    elif hands.get("reason"):
        lines.append(hands["reason"])
    if hard.get("candidates"):
        lines.append(hard["summary"])
    if fit.get("collar", {}).get("corrected"):
        lines.append(fit["collar"]["summary"])
    if report.get("comparison"):
        lines.append(report["comparison"]["summary"])
    if quality:
        lines.append(quality["summary"])
    if combo:
        lines.append(combo["summary"])
    issues = list(dict.fromkeys(combo.get("warnings", [])[:1] + report.get("issues", [])))
    incomplete = report.get("incomplete", False) or quality.get("poses", 0) < 11 or combo.get("poses", 0) < 6
    if incomplete:
        issues.append("部分验收未覆盖，请检查试姿范围。")
    if issues:
        lines.append("需复核 · " + issues[0])
    if combo.get("tips"):
        lines.append(combo["tips"][0])
    # Only bounded, relevant measurements go to the chat service.
    return dict(
        name=report["name"],
        summary="\n".join(lines),
        route=route,
        completed=not report.get("incomplete", False),
        result="需复核" if issues else report.get("result", "已检查"),
        issues=issues[:5],
        recommendations=report.get("recommendations", [])[:4],
        fingers=hands,
        parts_corrected=hard.get("corrected", 0),
        parts_to_review=hard.get("review", 0),
        single_poses=quality.get("poses", 0),
        combined_poses=combo.get("poses", 0),
        combined_contacts=combo.get("counts", {}).get("contact"),
        mouth=report.get("mouth", {}),
        repaired=report.get("repaired", 0),
        rollback=report.get("comparison", {}).get("rollback", False),
        scope="静止蒙皮估算。未改原动作、物理或表情。",
    )
