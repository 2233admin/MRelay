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


def analyze(rows, issue):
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
                if tested > 50000:
                    issue('*', 'pair_limit', 'scene', ['incomplete'])
                    break
                if cuts(a[3], b[3]) and cuts(b[3], a[3]):
                    (inner if same else outer).append([a[:2], b[:2]])
            if tested > 50000:
                break
        if tested > 50000:
            break
    issue('*', 'self_crossing', 'triangle_pair', inner)
    issue('*', 'part_crossing', 'triangle_pair', outer, False)
