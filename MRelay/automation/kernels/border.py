# SPDX-License-Identifier: GPL-3.0-only
import math

def border(faces):
    """
    Given a list of consistently oriented polygon faces (each a sequence of vertex IDs),
    return a list of boundary cycles (each a list of vertex IDs in order).
    Raises ValueError for non‑manifold edges or invalid input.
    """
    if not hasattr(faces, '__iter__'):
        raise ValueError("faces must be iterable")
    edge_count = {}
    edge_dir = {}
    for face in faces:
        if not hasattr(face, '__iter__') or len(face) < 3:
            raise ValueError("each face must be an iterable of at least 3 vertex IDs")
        prev = None
        n = len(face)
        for i, v in enumerate(face):
            if not isinstance(v, int):
                raise ValueError("vertex IDs must be integers")
            a = face[i]
            b = face[(i + 1) % n]
            if a == b:
                raise ValueError("degenerate edge with repeated vertex")
            key = (a, b) if a < b else (b, a)
            edge_count[key] = edge_count.get(key, 0) + 1
            if key not in edge_dir:
                edge_dir[key] = (a, b)    # store orientation from first occurrence
            if edge_count[key] > 2:
                raise ValueError("non‑manifold edge detected")
    # collect boundary edges (appearing exactly once)
    successors={}
    for k,count in edge_count.items():
        if count==1:
            a,b=edge_dir[k]
            if a in successors:raise ValueError('Boundary branches')
            successors[a]=b
    if set(successors)!=set(successors.values()):raise ValueError('Open chain')
    cycles=[]
    while successors:
        first=next(iter(successors))
        v=first
        cycle=[]
        while True:
            cycle.append(v)
            v=successors.pop(v)
            if v==first:break
        cycles.append(cycle)
    return cycles
