# SPDX-License-Identifier: GPL-3.0-only
"""One-time validation passes on newly generated skins, shared by both import routes."""

import json

from .backend import Model


def fit_parts(root, *, collar=False):
    from . import assistant, collar_fit, rigid_parts, strain

    model = Model(root)
    arm = model.armature()
    meshes = list(model.meshes())
    baseline = {}

    def before():
        baseline["stress"] = strain.evaluate(arm, meshes)

    def accept():
        after = {"stress": strain.evaluate(arm, meshes)}
        a, b = assistant._quality(baseline), assistant._quality(after)
        if not a["poses"] or a["surface_poses"] == 0:
            return False
        if any(b[k] < a[k] for k in ("poses", "surface_poses", "contact_tests")):
            return False
        if any(b[k] > a[k] for k in ("stretch", "contacts", "collapsed", "expanded")):
            return False
        if assistant._combo_regressed(baseline, after):
            return False
        stats = after["stress"].get("by_pose", {})
        return all(
            key in stats and stats[key] <= n for key, n in baseline["stress"].get("by_pose", {}).items()
        )

    module = collar_fit if collar else rigid_parts
    return module.apply(root, before=before, accept=accept)


def add_hands(root):
    from . import fingers, skinning

    if not root.get("mr_autobind") or not root.get("mr_rig"):
        return
    report = json.loads(root["mr_skin_report"])
    if "fingers" in report:
        return
    report["fingers"] = hands = fingers.apply(root)
    if hands["applied"]:
        audit = skinning.audit(root)
        if audit["unweighted"] or audit["invalid"] or audit["unnormalized"]:
            raise ValueError("手部绑定复核失败，已取消创建副本")
    root["mr_skin_report"] = json.dumps(report, ensure_ascii=False)
