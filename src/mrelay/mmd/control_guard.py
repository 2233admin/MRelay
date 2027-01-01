# SPDX-License-Identifier: GPL-3.0-only
"""Restore operator state when a requested controller switch or subsequent rebuild fails."""

import bpy

from . import backend


class Controls:
    def __init__(self, root):
        from . import snapshot

        self.root = root
        self.arm = backend.Model(root).armature()
        self.ctrl = root.get("mr_rig")
        self.props = {
            k: root.get(k)
            for k in (
                "mr_mode",
                "mr_rig",
                "mr_leg_ik",
                "mr_control_kind",
                "mr_saved_MMD",
                "mr_saved_HYBRID",
                "mr_saved_BLENDER",
            )
        }
        self.selected = list(bpy.context.selected_objects)
        self.active = bpy.context.view_layer.objects.active
        self.layer = bpy.context.view_layer.active_layer_collection
        self.hidden = {obj: obj.hide_get() for obj in (self.ctrl, self.arm) if obj}
        self.mutes = {}
        for owner in (self.arm, *self.arm.pose.bones):
            self.mutes[owner.name, owner == self.arm] = {
                c.name: c.mute for c in owner.constraints if c.type == "IK" or c.name.startswith("MRelay •")
            }
        if self.ctrl:
            anim = self.ctrl.animation_data
            self.action = anim.action if anim else None
            self.slot = anim.action_slot if anim else None
            self.had_anim = bool(anim)
            self.pose = {
                b.name: (b.rotation_mode, b.matrix_basis.copy(), b.get("IK_FK")) for b in self.ctrl.pose.bones
            }
        self.before = snapshot()
        self.created = None

    def checkpoint(self):
        from . import snapshot

        self.created = snapshot() - self.before

    def revert(self):
        from . import snapshot, staging

        ctx = bpy.context
        if ctx.mode != "OBJECT":
            bpy.ops.object.mode_set(mode="OBJECT")
        ctx.view_layer.active_layer_collection = self.layer
        for owner in (self.arm, *self.arm.pose.bones):
            old = self.mutes.get((owner.name, owner == self.arm), {})
            for c in list(owner.constraints):
                if c.name in old:
                    c.mute = old[c.name]
                elif c.name.startswith("MRelay •") and c.target == self.root.get("mr_rig"):
                    owner.constraints.remove(c)
        for k, v in self.props.items():
            if v is None:
                self.root.pop(k, None)
            else:
                self.root[k] = v
        if self.ctrl:
            if self.had_anim:
                anim = self.ctrl.animation_data_create()
                anim.action = self.action
                if self.slot:
                    anim.action_slot = self.slot
            else:
                self.ctrl.animation_data_clear()
            for name, (mode, matrix, ik) in self.pose.items():
                b = self.ctrl.pose.bones[name]
                b.rotation_mode = mode
                b.matrix_basis = matrix
                if ik is not None:
                    b["IK_FK"] = ik
        fresh = snapshot() - self.before
        if self.created is not None:
            fresh.intersection_update(self.created)
        staging.discard(ctx, fresh)
        for obj, state in self.hidden.items():
            obj.hide_set(state)
        for obj in ctx.selected_objects:
            obj.select_set(False)
        for obj in self.selected:
            obj.select_set(True)
        ctx.view_layer.objects.active = self.active
        ctx.view_layer.update()
