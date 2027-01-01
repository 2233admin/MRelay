# SPDX-License-Identifier: GPL-3.0-only
"""Classify deforming regions in armature rest space, without changing any names."""

import json
import re
import unicodedata
from collections import Counter, defaultdict

import numpy as np

from .convert import part
from .rig import map_body


def _coverage(xy):
    """Number of occupied angular sectors, with respect to the pelvis."""
    if not len(xy):
        return 0
    angle = np.arctan2(xy[:, 1], xy[:, 0])
    return len(np.unique(np.floor(angle * (8 / np.pi)).astype(int) % 16))


def _mesh_data(obj, arm):
    data = obj.data
    co = np.empty((len(data.vertices), 3), dtype=np.float32)
    edges = np.empty((len(data.edges), 2), dtype=np.int32)
    data.vertices.foreach_get("co", co.ravel())
    data.edges.foreach_get("vertices", edges.ravel())
    transform = np.asarray(arm.matrix_world.inverted_safe() @ obj.matrix_world, dtype=np.float32)
    return co @ transform[:3, :3].T + transform[:3, 3], edges


def _open_borders(mesh, edges):
    """Real face boundaries only. Neither a loose edge nor a material split is a cut."""
    loops = np.empty(len(mesh.loops), dtype=np.int32)
    mesh.loops.foreach_get("edge_index", loops)
    border = edges[np.bincount(loops, minlength=len(edges)) == 1]
    adjacent = defaultdict(list)
    for i, j in border.tolist():
        adjacent[i].append(j)
        adjacent[j].append(i)
    return adjacent


def _flared_rings(points, component, adjacent):
    """Follow a sloping hem past side slits, requiring one waist and one lower opening."""
    remaining = {i for i in component if i in adjacent}
    rings = []
    while remaining:
        start = remaining.pop()
        path = [start]
        for i in path:
            links = adjacent[i]
            if len(links) != 2:
                return False
            j = links[0] if len(path) == 1 or links[0] != path[-2] else links[1]
            if j == start:
                break
            if j not in remaining:
                return False
            remaining.remove(j)
            path.append(j)
        if len(path) < 12 or len(rings) >= 2:
            return False
        loop = points[path]
        xy = loop[:, :2]
        if _coverage(xy) < 12:
            return False
        # Both openings must wind around the pelvis. A pair of trouser legs,
        # even when joined at the waist, cannot satisfy this condition.
        x, y = xy.T
        u, v = np.roll(xy, -1, axis=0).T
        angles = np.arctan2(x * v - y * u, x * u + y * v)
        if abs(abs(angles.sum()) - 2 * np.pi) > 0.05 or np.max(np.abs(angles)) > 1.18:
            return False
        rings.append((np.median(loop[:, 2]), np.hypot(x, y)))
    if len(rings) != 2:
        return False
    (low, hem), (high, waist) = sorted(rings, key=lambda row: row[0])
    return (
        low < -0.018
        and high > -0.015
        and high - low > 0.065
        and np.percentile(hem, 10) > 0.052
        and np.median(hem) > 0.081
        and 0.035 < np.median(waist) < 0.135
        and np.median(hem) > 1.20 * np.median(waist)
    )


def _arm_branches(body, bones, low, height):
    """Protect hands and sleeves, even below hip height on a numbered rig."""
    head = body.get("spine.006")
    hair = set(head.children_recursive) if head else set()
    roots = {b for k, b in body.items() if k.startswith(("upper_arm.", "forearm.", "hand."))}
    center = head.head_local.x if head else 0.0
    # A lateral shoulder or elbow with a branching hand far down the chain.
    # A lone hanging ribbon at shoulder height is insufficient evidence.
    for b in bones:
        if b in hair or b == head or not b.children:
            continue
        x = (b.head_local.x - center) / height
        z = (b.head_local.z - low) / height
        if 0.018 < abs(x) < 0.32 and 0.61 < z < 0.86:
            if any(
                len(c.children) >= 3 and (c.head_local.x - center) * np.sign(x) > 0.115 * height
                for c in b.children_recursive
            ):
                roots.add(b)
    return roots | {c for b in roots for c in b.children_recursive}


class Recognition:
    """One result per import or rebuild. Share it across cloth, spring and rigid bodies."""

    def __init__(self, arm, meshes, bodies, opts):
        self.body = map_body(arm)
        self.labels = {}
        self.influenced = None
        self.extra = defaultdict(set)
        self.inferred = {}
        self.blocked = set()
        self.uncertain = {}
        for pb in arm.pose.bones:
            meta = getattr(pb, "mmd_bone", None)
            names = (pb.name, getattr(meta, "name_j", ""), getattr(meta, "name_e", ""))
            self.labels[pb.name] = next((k for s in names if s and (k := part(s)) != "other"), "other")
        if not meshes or all(opts[k] == "MMD" for k in ("skirt", "hair")):
            return
        dynamic = {o.mmd_rigid.bone for o in bodies if o.mmd_rigid.type != "0"}
        self._scan(arm, meshes, dynamic, opts)

    def kind(self, name):
        return self.labels[name] if name in self.labels else part(name)

    def mask(self, obj, kind):
        ids = {g.index for g in obj.vertex_groups if self.kind(g.name) == kind}
        mask = (
            {
                v.index: min(1.0, w)
                for v in obj.data.vertices
                if (w := sum(g.weight for g in v.groups if g.group in ids)) > 0.015
            }
            if ids
            else {}
        )
        if kind == "skirt":
            mask.update(dict.fromkeys(self.extra.get(obj, ()), 1.0))
        return mask

    def report(self, root):
        details = {
            "inferred": self.inferred,
            "uncertain": self.uncertain,
            "skirt_surface": {o.name: len(v) for o, v in self.extra.items() if v},
        }
        root["mr_recognition"] = json.dumps(details, ensure_ascii=False)
        if self.inferred or details["skirt_surface"]:
            print(
                "MRelay MMD • inferred bones",
                dict(Counter(self.inferred.values())),
                "skirt surface vertices",
                sum(details["skirt_surface"].values()),
            )

    def _mark(self, names, kind):
        for name in names:
            if self.labels[name] == "other":
                self.labels[name] = kind
                self.inferred[name] = kind

    def _protect(self, bones, reason):
        """Do not let a copied label or a rigid body's name override a veto."""
        for b in bones:
            n = b.name
            self.blocked.add(n)
            self.core.add(b)
            if self.labels[n] in ("hair", "skirt"):
                self.labels[n] = "other"
            if self.labels[n] == "other":
                self.uncertain[n] = reason

    def _scan(self, arm, meshes, dynamic, opts):
        bones = arm.data.bones
        chunks, links, ranges = [], [], []
        ids = defaultdict(list)
        start = 0
        for obj in meshes:
            co, edges = _mesh_data(obj, arm)
            chunks.append(co)
            links.append(edges + start)
            ranges.append((obj, start, len(co), edges))
            names = {g.index: g.name for g in obj.vertex_groups if g.name in self.labels}
            for v in obj.data.vertices:
                for g in v.groups:
                    if g.weight >= 0.12 and g.group in names:
                        ids[names[g.group]].append(start + v.index)
            start += len(co)
        if opts.get("_inspection"):
            # This index is only shared by consumers of one read-only scan.
            self.influenced = dict(ids)
        if start < 12:
            return
        points = np.concatenate(chunks)
        edges = np.concatenate(links)
        if not len(edges) or not np.isfinite(points).all():
            return
        # Geometry percentiles reject isolated helpers and unusually tall ornaments.
        low, top = np.percentile(points[:, 2], [0.3, 99.7])
        height = top - low
        if height < 1e-6:
            return
        self._landmarks(bones, ids, points, low, height)
        head = self.body.get("spine.006")
        thighs = [self.body.get("thigh." + s) for s in "LR"]
        if all(thighs):
            hip = np.mean([b.head_local[:] for b in thighs], axis=0)
        else:
            hip = np.r_[np.median(points[:, :2], axis=0), low + 0.54 * height]
            if head:
                hip[:2] = head.head_local[:2]
        if head and all(thighs):
            trunk = head.head_local.z - hip[2]
            if trunk > 1e-6 and not 0.18 < trunk / height < 0.48:
                height = trunk / 0.3
        xyz = (points - hip) / height
        pos = {b.name: (np.array(b.head_local[:]) - hip) / height for b in bones}
        self.core = set(self.body.values())
        self.core.update(p for b in tuple(self.core) for p in b.parent_recursive)
        # Names can be copied from a template. Keep anatomical helpers and
        # attachments out of the solver, even if their English alias says Skirt.
        head_children = set(head.children_recursive) if head else set()
        arms = _arm_branches(self.body, bones, low, top - low)
        # A broken exporter can put the same prefix on entire limbs. When
        # names systematically contradict anatomy, recover from geometry only.
        prior = {n for n in ids if self.labels[n] in ("hair", "skirt")}
        conflicts = {
            n
            for n in prior
            if bones[n] in arms
            or bones[n] in self.core
            or (bones[n] in head_children and self.labels[n] == "skirt")
        }
        unreliable = len(conflicts) >= 3 and len(conflicts) >= 0.12 * len(prior)
        if unreliable:
            for n in self.labels:
                if self.labels[n] in ("hair", "skirt"):
                    self.labels[n] = "other"
        leg_joints = [
            pos[b.name] for k, b in self.body.items() if k.startswith(("foot.", "thigh.", "shin.", "toe."))
        ]
        for b in bones:
            n = b.name
            label = unicodedata.normalize("NFKC", n).lower()
            is_helper = re.search(
                r"足首|つま先|足先|ひざ|膝|(?:足|腕)D$|目光|眼球|まぶた|眉|睫|眼鏡|腰飾|腰饰|髪飾|发饰|(?:^|[._ -])(?:eye|ankle|toe|foot|shoe|heel|eyebrow|eyelid)(?:[._ -]|$)",
                label,
                re.I,
            )
            near_leg = n not in dynamic and any(np.linalg.norm(pos[n] - q) < 0.006 for q in leg_joints)
            # Also catch duplicated IK/deform feet on entirely anonymized rigs.
            foot = False
            if n in ids and pos[n][2] < -0.27 and n not in dynamic:
                local = xyz[ids[n]]
                foot = np.percentile(local[:, 2], 12) < -0.415 and np.ptp(local[:, 0]) < 0.115
            if (
                b in self.core
                or b in arms
                or is_helper
                or foot
                or near_leg
                or re.match(r"^[左右]?目(?:先|戻|光|ハイライト)?$", label)
            ):
                self.blocked.add(n)
                self.core.add(b)
                if self.labels[n] in ("hair", "skirt"):
                    self.labels[n] = "other"
            elif b in head_children and self.labels[n] == "skirt":
                self.labels[n] = "other"
            elif self.labels[n] == "hair" and b not in head_children and pos[n][2] < 0.12:
                if not any(pos[parent.name][2] > 0.18 for parent in b.parent_recursive):
                    self.labels[n] = "other"
        if head and all(thighs):
            self._attachments(bones, ids, xyz, pos, head, head_children)
        # Only use surface patches whose vertices are actually linked by mesh edges.
        # A shared weight across UV seams can provide evidence for multiple patches.
        left, right = edges.T
        selected = np.zeros(len(points), dtype=bool)

        def patch(names):
            indices = np.unique([i for n in names for i in ids.get(n, ())]).astype(np.int32)
            if len(indices) < 6:
                return None
            selected[indices] = True
            inside = selected[left] & selected[right]
            selected[indices] = False
            if np.count_nonzero(inside) < 0.7 * len(indices):
                return None
            linked = np.unique(edges[inside])
            if len(linked) < 0.7 * len(indices):
                return None
            return xyz[linked]

        if head:
            # Learn shared surface membership from confident strands. Slot numbers
            # are local to each mesh and never interpreted as semantic names.
            slots = defaultdict(set)
            for obj, first, count, local_edges in ranges:
                slot = np.full(count, -1, dtype=np.int32)
                data = obj.data
                if not data.polygons:
                    continue
                loop_ids = np.empty(len(data.loops), dtype=np.int32)
                materials = np.empty(len(data.polygons), dtype=np.int32)
                lengths = np.empty_like(materials)
                data.loops.foreach_get("vertex_index", loop_ids)
                data.polygons.foreach_get("material_index", materials)
                data.polygons.foreach_get("loop_total", lengths)
                slot[loop_ids] = np.repeat(materials, lengths)
                for n, vi in ids.items():
                    if pos[n][2] < pos[head.name][2] - 0.1:
                        continue
                    samples = [int(slot[i - first]) for i in vi if first <= i < first + count]
                    if samples:
                        dominant, size = Counter(samples).most_common(1)[0]
                        if dominant >= 0 and size > len(samples) * 0.55:
                            slots[n].add((obj.name, dominant))
            self._hair(bones, ids, pos, head, dynamic, patch, slots)
        self._skirt(bones, ids, pos, dynamic, patch)
        self._extend_panels(bones, ids, xyz, edges)
        if unreliable:
            self._protect(
                (bones[n] for n in prior - self.blocked if self.kind(n) == "other"),
                "名称和骨架冲突，缺少独立的网格证据",
            )
        # No dedicated skirt weights: only accept an independent flared shell.
        if opts["skirt"] in ("CLOTH", "PROXY") and not any(self.kind(n) == "skirt" for n in ids):
            for obj, first, count, local_edges in ranges:
                self._shell(obj, xyz[first : first + count], local_edges)

    def _landmarks(self, bones, ids, points, low, height):
        """Recover anchors even when the main skeleton is numbered too."""
        # The armature's local origin may be at the prop or scene origin.
        # Estimate the midline from the trunk before testing the head, then
        # refine it with the skeleton. Use a translation-invariant estimate.
        trunk = points[(points[:, 2] > low + 0.59 * height) & (points[:, 2] < low + 0.76 * height)]
        center = np.median(trunk[:, 0] if len(trunk) else points[:, 0])
        if "spine.006" not in self.body:
            scores = []
            for n, vi in ids.items():
                b = bones[n]
                if not b.children or len(vi) < 12:
                    continue
                p = points[vi]
                level = (b.head_local.z - low) / height
                if (
                    0.72 < level < 0.96
                    and abs(b.head_local.x - center) < 0.08 * height
                    and np.median(p[:, 2]) > low + height * 0.81
                    and np.ptp(p[:, 0]) > 0.055 * height
                ):
                    scores.append((len(vi) * (1 + min(6, len(b.children))), n))
            if scores:
                self.body["spine.006"] = bones[max(scores)[1]]
        head = self.body.get("spine.006")
        if head:
            center = head.head_local.x
        # Long ponytails can have more weighted vertices than either thigh.
        excluded = set(head.children_recursive) if head else set()
        for side, sign in [("L", 1), ("R", -1)]:
            key = "thigh." + side
            if key in self.body:
                continue
            # Require two consecutive long, descending links ending near the feet.
            pairs = []
            for b in bones:
                if b in excluded:
                    continue
                h = b.head_local
                if not (0.39 < (h.z - low) / height < 0.66 and 0.008 < sign * (h.x - center) / height < 0.13):
                    continue
                for c in b.children:
                    if not (0.125 < (h.z - c.head_local.z) / height < 0.38):
                        continue
                    if any(
                        (c.head_local.z - d.head_local.z) / height > 0.12
                        and (d.head_local.z - low) / height < 0.16
                        for d in c.children
                    ):
                        pairs.append((len(ids.get(b.name, ())) + len(ids.get(c.name, ())), b.name, c.name))
            if pairs:
                _, upper, lower = max(pairs)
                self.body[key] = bones[upper]
                self.body.setdefault("shin." + side, bones[lower])

    def _attachments(self, bones, ids, xyz, pos, head, head_children):
        """Veto whole, weighted accessory branches, never arbitrary hair tips."""
        origin = pos[head.name]
        for b in bones:
            if b in self.core or (b.parent and b.parent not in self.core):
                continue
            if b.parent != head and b in head_children:
                continue
            x, y, z = pos[b.name]
            if b.parent != head and not (-0.03 < z < 0.36):
                continue
            branch = [node for node in (b, *b.children_recursive) if node not in self.core]
            active = [node for node in branch if node.name in ids]
            if not active:
                continue
            vi = [i for node in active for i in ids[node.name]]
            if len(vi) < 6:
                continue
            patch = xyz[vi]
            if b.parent == head:
                patch = patch - origin
                lo, hi = patch.min(axis=0), patch.max(axis=0)
                width, depth, drop = hi - lo
                # Bow wings sit entirely above the crown and extend sideways.
                # A narrow upright cowlick must remain eligible.
                if (
                    abs(x - origin[0]) < 0.036
                    and -0.055 < y - origin[1] < 0.012
                    and -0.04 < z - origin[2] < 0.068
                    and lo[2] > -0.03
                    and hi[2] < 0.075
                    and max(abs(lo[0]), abs(hi[0])) < 0.050
                    and hi[1] < 0.005
                ):
                    self._protect(branch, "面部内部小片或眼部控制")
                elif (
                    len(active) == 1
                    and lo[2] > 0.10
                    and width > 0.055
                    and width > 1.1 * drop
                    and depth > 0.035
                ):
                    self._protect(branch, "头顶横向饰物")
                elif (
                    lo[0] < -0.05
                    and hi[0] > 0.05
                    and abs(x - origin[0]) < 0.018
                    and lo[2] > -0.05
                    and lo[1] < -0.015
                    and hi[1] < 0.045
                    and (
                        hi[2] < 0.11
                        or (len(active) <= 2 and width > 0.14 and abs(lo[0] + hi[0]) < 0.01 and depth < 0.085)
                    )
                ):
                    self._protect(branch, "耳机或镜框类横向附件")
                continue
            lo, hi = patch.min(axis=0), patch.max(axis=0)
            # Never accept a skirt label on a narrow chain hanging from the
            # shoulders. Keep real strands parented to a neck helper eligible.
            narrow = hi[0] - lo[0] < 0.13 and hi[1] - lo[1] < 0.08
            if (
                z > 0.19
                and hi[2] > 0.18
                and narrow
                and hi[2] < origin[2] + 0.015
                and all(self.labels[node.name] != "hair" for node in active)
            ):
                self._protect(branch, "从上身悬垂的窄附件")
            elif lo[2] > 0.005 and hi[2] < 0.26 and z > 0.06 and max(abs(lo[0]), abs(hi[0])) < 0.12:
                self._protect(branch, "仅覆盖腰线上方的附件")
            elif (
                len(active) == 1
                and np.min(np.abs(patch[:, 0])) > 0.05
                and lo[2] > -0.07
                and hi[2] - lo[2] < 0.067
                and abs(y) < 0.025
            ):
                self._protect(branch, "单侧短腰饰")

    def _hair(self, bones, ids, pos, head, dynamic, patch, slots):
        surface_votes = Counter()
        tentative = []
        origin = pos[head.name]
        for first in bones:
            if first in self.core or not first.use_deform or self.kind(first.name) not in ("other", "hair"):
                continue
            direct = first.parent == head
            if not direct and first.parent and first.parent not in self.core:
                continue
            x, y, z = pos[first.name] - origin
            if not (-0.065 < z < 0.22 and np.hypot(x, y) < 0.19):
                continue
            branch = [first]
            for parent in branch:
                branch.extend(
                    b
                    for b in parent.children
                    if b not in self.core and b.use_deform and self.kind(b.name) in ("other", "hair")
                )
            names = {b.name for b in branch}
            weighted = names & ids.keys()
            if not weighted:
                continue
            points = patch(weighted)
            if points is None:
                continue
            lo, hi = np.percentile(points - origin, [2, 98], axis=0)
            width, depth, drop = hi - lo
            physics = bool(names & dynamic)
            chain = len(weighted) >= 2
            # Reject the mid-face, eyes, tongue, flat glasses and ear-to-ear headsets.
            if max(abs(x), abs(y)) < 0.024 and z < 0.045:
                continue
            # Narrow patches close to the face with no physics are usually eye
            # highlights. A broad nape can be hair when it extends behind the head.
            if not physics and max(width, depth, drop) < 0.032 and z < 0.08:
                continue
            nape = direct and y > 0.035 and (lo[1] > -0.03 or chain) and hi[2] < z + 0.075
            if (
                lo[0] < -0.05
                and hi[0] > 0.05
                and drop < 0.19
                and not (nape or (direct and chain and y > 0.03))
            ):
                continue
            # A short, narrow tuft may be controlled by a single weighted bone.
            crown = (
                direct
                and z > 0.10
                and abs(x) < 0.042
                and -0.02 < y < 0.075
                and len(points) >= 12
                and lo[2] > 0.085
                and hi[2] > z + 0.012
                and 0.017 < drop < 0.052
                and max(width, depth) < 0.039
            )
            if direct and z > 0.14 and lo[2] > 0.105 and not (chain or crown):
                continue
            if not direct and not (z > 0.035 and (chain or physics) and drop > 0.065):
                continue
            fringe = direct and y < -0.048 and z > 0.025 and chain and drop > 0.015
            if not (z > 0.05 or abs(x) > 0.036 or y > 0.026 or fringe):
                continue
            tuft = crown or (z > 0.083 and chain and max(width, depth, drop) > 0.022)
            strand = drop > 0.029 and drop > 0.49 * max(width, depth)
            confident = (
                tuft
                or (strand and (physics or chain or drop > 0.065 or z > 0.10))
                or (nape and drop > 0.031 and (physics or chain or lo[2] < 0.005))
                or (fringe and physics)
            )
            if not confident and not ((strand or fringe) and direct and len(points) >= 12):
                continue
            # Mark only branches that lead to real weighted deformation.
            active = set()
            for name in weighted:
                b = bones[name]
                while b and b.name in names and b.name not in active:
                    active.add(b.name)
                    b = b.parent
            surfaces = set().union(*(slots[n] for n in weighted))
            if confident:
                self._mark(active, "hair")
                surface_votes.update(surfaces)
            else:
                tentative.append((active, surfaces))
        for active, surfaces in tentative:
            if any(surface_votes[s] >= 2 for s in surfaces):
                self._mark(active, "hair")

    def _skirt(self, bones, ids, pos, dynamic, patch):
        candidates = []
        for n in ids:
            b = bones[n]
            if b in self.core or not b.use_deform or self.kind(n) not in ("other", "skirt"):
                continue
            x, y, z = pos[n]
            if not (-0.48 < z < 0.17 and np.hypot(x, y) < 0.29):
                continue
            if any(self.kind(p.name) in ("hair", "ribbon", "bust") for p in b.parent_recursive):
                continue
            # Eliminate ties and long pendants extending down from the chest.
            if any(
                p not in self.core and p.name in ids and pos[p.name][2] > 0.185 for p in b.parent_recursive
            ):
                continue
            p = patch([n])
            if p is None:
                continue
            lo, hi = np.percentile(p, [2, 98], axis=0)
            r = np.hypot(p[:, 0], 1.2 * p[:, 1])
            if lo[2] > 0.012 or hi[2] > 0.19 or hi[2] - lo[2] < 0.024:
                continue
            # Reject limbs and close-fitting trousers, including duplicate twist bones.
            if np.median(r) < 0.054 or np.percentile(r, 15) < 0.032:
                continue
            if abs(y) < 0.028 and abs(x) < 0.067 and z < 0.035 and n not in dynamic:
                continue
            if np.median(r) > 0.26:
                continue
            # One-sided waist ornaments often share height with the skirt,
            # but occupy a short strip completely on the outside of one thigh.
            if (
                np.min(np.abs(p[:, 0])) > 0.05
                and lo[2] > -0.07
                and hi[2] - lo[2] < 0.067
                and abs(y) < 0.025
                and not any(c.name in ids for c in b.children)
                and (not b.parent or b.parent in self.core)
            ):
                continue
            candidates.append((n, p, lo[2], hi[2]))
        # Require a skirt-like shared cross section. A lone tail, tie or hip pouch
        # cannot supply front, back and side panels at the same height.
        groups = {n for n, *_ in candidates}
        roots = {n for n in groups if not bones[n].parent or bones[n].parent.name not in groups}
        # Two lateral coat flaps do not establish a continuous skirt. A single
        # independent flared shell can still be recovered by the surface pass.
        if len(roots) == 2 and not any(self.kind(n) == "skirt" for n in groups):
            if all(abs(pos[n][1]) < 0.04 for n in roots):
                # A fitted upper section can fail the radius test. Carry the
                # veto up just one weighted link, never into a pelvis anchor.
                flaps = {bones[n] for n in groups}
                for n in roots:
                    b = bones[n].parent
                    if b and b not in self.core and b.name in ids and self.kind(b.name) == "other":
                        x, y, z = pos[b.name]
                        if abs(y) < 0.04 and x * pos[n][0] > 0 and -0.07 < z < 0.10:
                            flaps.add(b)
                self._protect(flaps, "仅有两侧衣摆，缺少腰围证据")
                return
        for n, p, low, high in candidates:
            band = [q for _, q, a, b in candidates if min(high, b) - max(low, a) > 0.008]
            if not band:
                continue
            ring = np.concatenate(band)
            ring = ring[(ring[:, 2] >= low - 0.01) & (ring[:, 2] <= high + 0.01)]
            if len(ring) < 24 or _coverage(ring) < 11:
                continue
            if np.ptp(ring[:, 0]) < 0.13 or np.ptp(ring[:, 1]) < 0.082:
                continue
            if (
                high < -0.16
                and n not in dynamic
                and np.median(np.abs(p[:, 1])) < 0.028
                and np.median(np.abs(p[:, 0])) < 0.069
            ):
                continue
            self._mark([n], "skirt")

    def _extend_panels(self, bones, ids, xyz, edges):
        # A short upper panel can end above the hips. Follow the same garment
        # only across an actual mesh seam or a row of blended vertex weights.
        queue = [bones[n] for n in ids if self.kind(n) == "skirt"]
        if not queue:
            return
        seen = {b.name for b in queue}
        selected = np.zeros(len(xyz), dtype=bool)
        for bone in queue:
            neighbors = list(bone.children)
            if bone.parent:
                neighbors.append(bone.parent)
            options = [
                b
                for b in neighbors
                if b.name not in seen
                and b not in self.core
                and b.use_deform
                and self.kind(b.name) == "other"
                and len(ids.get(b.name, ())) >= 3
            ]
            if not options:
                continue
            selected[ids[bone.name]] = True
            boundary = edges[selected[edges[:, 0]] ^ selected[edges[:, 1]]]
            adjacent = np.unique(boundary)
            selected[adjacent] = True
            for b in options:
                vi = ids[b.name]
                tip = b.parent == bone and bone.parent and self.kind(bone.parent.name) == "skirt"
                if np.count_nonzero(selected[vi]) < (1 if tip else 3):
                    continue
                p = xyz[vi]
                radial = np.hypot(p[:, 0], p[:, 1])
                if not (0.048 < np.median(radial) < 0.25 and (np.ptp(p[:, 2]) >= 0.012 or tip)):
                    continue
                if np.max(p[:, 2]) > 0.15 or np.min(p[:, 2]) < -0.55:
                    continue
                if np.ptp(p[:, 0]) > 0.23 or np.ptp(p[:, 2]) > 0.24:
                    continue
                seen.add(b.name)
                self._mark([b.name], "skirt")
                queue.append(b)
            selected[ids[bone.name]] = False
            selected[adjacent] = False

    def _shell(self, obj, points, edges):
        """Open, connected hem around both legs, including meshes bound to hips only."""
        if len(points) < 32 or not len(edges):
            return
        radial = np.hypot(points[:, 0], points[:, 1])
        valid = (points[:, 2] < 0.18) & (points[:, 2] > -0.58) & (radial < 0.36)
        if not np.any(valid):
            return
        # Do not cut the body at the waist to manufacture a false garment boundary.
        adjacency = defaultdict(list)
        nearby = edges[valid[edges[:, 0]] | valid[edges[:, 1]]]
        for a, b in nearby.tolist():
            adjacency[a].append(b)
            adjacency[b].append(a)
        visited = set()
        borders = None
        for start in np.flatnonzero(valid):
            if start in visited:
                continue
            component = [int(start)]
            visited.add(start)
            closed = True
            for i in component:
                for j in adjacency.get(i, ()):
                    if not valid[j]:
                        closed = False
                    elif j not in visited:
                        visited.add(j)
                        component.append(j)
            if not closed or len(component) < 32:
                continue
            patch = points[component]
            low, high = patch[:, 2].min(), patch[:, 2].max()
            if high < -0.025 or low > -0.035 or high - low < 0.075:
                continue
            if _coverage(patch[:, :2]) >= 13:
                if borders is None:
                    borders = _open_borders(obj.data, edges)
                if _flared_rings(points, component, borders):
                    self.extra[obj].update(component)
                    continue
            hem = patch[patch[:, 2] < low + (high - low) * 0.24]
            waist = patch[patch[:, 2] > high - (high - low) * 0.24]
            if _coverage(hem) < 13 or _coverage(waist) < 11:
                continue
            radius = np.hypot(hem[:, 0], hem[:, 1])
            if np.percentile(radius, 10) < 0.065 or np.median(radius) < 0.086:
                continue
            if np.median(radius) < 1.17 * np.median(np.hypot(waist[:, 0], waist[:, 1])):
                continue
            # Require a connected lower band spanning left and right (not two cuffs).
            bottom = {i for i in component if points[i, 2] < low + (high - low) * 0.24}
            todo = [min(bottom, key=lambda i: points[i, 0])]
            seen = set(todo)
            for i in todo:
                for j in adjacency[i]:
                    if j in bottom and j not in seen:
                        seen.add(j)
                        todo.append(j)
            if _coverage(points[todo]) >= 12:
                self.extra[obj].update(component)
