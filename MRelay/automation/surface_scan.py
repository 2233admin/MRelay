"""World-space diagnostics on evaluated triangles. No changes to the scene."""
from mathutils.bvhtree import BVHTree


def islands(mesh):
    # Count components joined by a shared edge. Ignore loose geometry here.
    owners = {}
    parent = list(range(len(mesh.polygons)))

    def root(x):
        while x != parent[x]:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for face in mesh.polygons:
        for edge in face.edge_keys:
            other = owners.setdefault(edge, face.index)
            parent[root(face.index)] = root(other)
    sizes = {}
    for i in range(len(parent)):
        k = root(i)
        sizes[k] = sizes.get(k, 0) + 1
    return sorted(sizes.values(), reverse=True)


def cuts(a, b):
    normal = (a[1]-a[0]).cross(a[2]-a[0])
    distance = [normal.dot(p-a[0]) for p in b]
    eps = max(map(abs, distance)) * 1e-6
    return min(distance) < -eps and max(distance) > eps


# The crossing budget only counts tested pairs. A fan of skinny triangles
# can also return a quadratic number of neighbours before that filter.
_MAX_NEIGHBOURS = 2_000_000
_MAX_PAIRS = 50_000


def _overlap(a, b, na, nb, gap, eps):
    for tri, other, normal in ((a, b, na), (b, a, nb)):
        offsets = [normal.dot(p - tri[0]) for p in other]
        if max(offsets) - min(offsets) > eps or max(map(abs, offsets)) > gap + eps:
            return False
        # Each edge must have some of the other triangle on its inside.
        # Strict inequality excludes neighbours that only touch at a seam.
        for i, p in enumerate(tri):
            inward = normal.cross(tri[(i + 1) % 3] - p)
            if max(inward.dot(q - p) for q in other) <= eps * inward.length:
                return False
    return True


def _depth_risks(rows, duplicates, gap, issue):
    # BVHTree.overlap omits coplanar triangles. An enclosing sphere expanded
    # by the gap also reaches surfaces over any part of the triangle.
    verts = [p for row in rows for p in row[3]]
    indices = [(i, i + 1, i + 2) for i in range(0, len(verts), 3)]
    tree = BVHTree.FromPolygons(verts, indices, all_triangles=True)
    shapes = []
    for _, _, _, (a, b, c) in rows:
        center = (a + b + c) / 3
        radius = max((p - center).length for p in (a, b, c))
        shapes.append((center, radius, (b - a).cross(c - a).normalized()))

    seen = {tuple(pair) for pair in duplicates}
    risks = []
    candidates = tested = 0
    for i, (center, radius, normal) in enumerate(shapes):
        if not normal.length_squared:
            continue
        hits = tree.find_nearest_range(center, radius + gap + min(radius * 1e-6, gap * .001))
        candidates += len(hits)
        if candidates > _MAX_NEIGHBOURS:
            break
        a = rows[i]
        shared = set(a[2])
        for _, _, j, _ in hits:
            if j <= i:
                continue
            b = rows[j]
            pair = (a[:2], b[:2])
            if pair[0] == pair[1] or pair in seen:
                continue
            _, other_radius, other_normal = shapes[j]
            if normal.dot(other_normal) < 1 - 1e-6:
                continue
            if a[0] == b[0] and not shared.isdisjoint(b[2]):
                continue
            tested += 1
            if tested > _MAX_PAIRS:
                break
            eps = min(radius * 1e-6, other_radius * 1e-6, gap * .001)
            if _overlap(a[3], b[3], normal, other_normal, gap, eps):
                seen.add(pair)
                risks.append(list(pair))
        if tested > _MAX_PAIRS:
            break
    if candidates > _MAX_NEIGHBOURS or tested > _MAX_PAIRS:
        issue('*', 'pair_limit', 'scene', ['z_fighting_risk'], False)
    return risks


def analyze(rows, issue, gap=.001):
    # Bound the pair list even for pathological stacks of identical geometry.
    batches = []
    seen = {}
    duplicates = []
    for i, (_, _, _, pts) in enumerate(rows):
        key = tuple(sorted(tuple(p) for p in pts))
        if key in seen:
            duplicates.append([rows[seen[key]][:2], rows[i][:2]])
        else:
            seen[key] = i
    issue('*', 'coincident', 'polygon_pair', duplicates)
    for start in range(0, len(rows), 384):
        verts = [v for row in rows[start:start+384] for v in row[3]]
        triangles = [(i,i+1,i+2) for i in range(0,len(verts),3)]
        batches.append((start, BVHTree.FromPolygons(verts, triangles, all_triangles=True)))
    inner, outer = [], []
    tested = 0
    for idx, (start, tree) in enumerate(batches):
        for offset, other in batches[idx:]:
            for i, j in tree.overlap(other):
                if start+i >= offset+j:
                    continue
                a, b = rows[start+i], rows[offset+j]
                same = a[0] == b[0]
                if same and (a[1] == b[1] or set(a[2]).intersection(b[2])):
                    continue
                tested += 1
                if tested > _MAX_PAIRS:
                    issue('*', 'pair_limit', 'scene', ['incomplete'])
                    break
                if cuts(a[3], b[3]) and cuts(b[3], a[3]):
                    (inner if same else outer).append([a[:2], b[:2]])
            if tested > _MAX_PAIRS:
                break
        if tested > _MAX_PAIRS:
            break
    issue('*', 'self_crossing', 'triangle_pair', inner)
    issue('*', 'part_crossing', 'triangle_pair', outer, False)
    if len(rows) > 1 and tested <= _MAX_PAIRS:
        issue('*', 'z_fighting_risk', 'polygon_pair', _depth_risks(rows, duplicates, gap, issue), False)
