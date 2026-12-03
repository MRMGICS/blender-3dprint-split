"""Plan and machine paired blind bores in the existing numbered mesh files."""

from collections import defaultdict
from functools import cache
from itertools import combinations
import json
import math
import os
from pathlib import Path
import sys

import bmesh
import bpy
import numpy as np
from mathutils import Vector
from mathutils.bvhtree import BVHTree

sys.path.insert(0, str(Path(__file__).resolve().parent))
from pin_geometry import (BETWEEN_BORES, DEPTH, DIAMETER, MIN_WALL, PAIR_MIN_DISTANCE,
                          PREFERRED_WALL)

WORK = Path(os.environ["LABEL_WORK"])
RADIUS = DIAMETER / 2
SEGMENTS = 96
AXES = np.eye(3)
MIN_PATH_GAP = DIAMETER + BETWEEN_BORES + .025
EPS = .008


def cylinder(center, direction, radius, start, end, segments, enclosing=False, phase=0.0):
    axis = int(np.argmax(np.abs(direction)))
    tangents = [i for i in range(3) if i != axis]
    angles = np.arange(segments) * (2 * math.pi / segments) + phase
    if enclosing:
        radius /= math.cos(math.pi / segments)
    ring = np.zeros((segments, 3))
    ring[:, tangents] = np.column_stack((np.cos(angles), np.sin(angles))) * radius
    vertices = np.vstack((ring + center + start * direction, ring + center + end * direction))
    faces = []
    for i in range(segments):
        nxt = (i + 1) % segments
        faces.extend([(i, nxt, nxt + segments), (i, nxt + segments, i + segments)])
    for i in range(1, segments - 1):
        faces.extend([(0, i + 1, i), (segments, segments + i, segments + i + 1)])
    if direction[axis] * (end - start) * (-1 if axis == 1 else 1) < 0:
        faces = [f[::-1] for f in faces]
    return vertices, np.array(faces, dtype=np.int32)


def bvh(vertices, faces):
    return BVHTree.FromPolygons(vertices.tolist(), faces.tolist(), all_triangles=True)


def directions(contact):
    outward = AXES[contact["axis"]] * contact["sign_a"]
    return {contact["a"]: -outward, contact["b"]: outward}


def center_at(contact, uv):
    p = np.empty(3)
    axis = contact["axis"]
    p[axis] = contact["cut"]
    p[[i for i in range(3) if i != axis]] = uv
    return p


class Parts:
    def __init__(self, rows):
        self.meshes = {}
        self.shells = {}
        for row in rows:
            pid = row["id"]
            with np.load(WORK / f"{pid:03d}.npz") as part:
                v, f, anchor = (part[k] for k in ("vertices", "triangles", "anchor"))
            self.meshes[pid] = (v, f, anchor, anchor - row["shift"])

    def shell(self, pid, axis, cut):
        key = (pid, axis, cut)
        if key not in self.shells:
            v, f, _, offset = self.meshes[pid]
            p = v.astype(float) + offset
            shell_faces = np.max(np.abs(p[f, axis] - cut), axis=1) > .0005
            self.shells[key] = bvh(p, f[shell_faces])
        return self.shells[key]

    def permits(self, contact, p, wall, segments=24):
        axis = contact["axis"]
        for pid, direction in directions(contact).items():
            shell = self.shell(pid, axis, contact["cut"])
            # Fast interior ray before the full, conservatively circumscribed cylinder.
            origin = Vector(p + direction * .003)
            normal = Vector(direction)
            if shell.ray_cast(origin, normal, DEPTH + wall)[0] is not None:
                return False
            probe = cylinder(p, direction, RADIUS + wall + EPS, -.06, DEPTH + wall + EPS,
                             segments, enclosing=True)
            if shell.overlap(bvh(*probe)):
                return False
        return True


def sample_sites(parts, contact, path, spacing):
    tangents = [i for i in range(3) if i != contact["axis"]]
    axis = np.array(contact["along"])
    targets = np.array(contact["targets"])
    sites = {}

    def scan(grid, wall):
        for uv in grid:
            p = center_at(contact, uv)
            key = tuple(np.round(uv / .85).astype(int))
            previous = sites.get(key)
            if previous is not None and previous[3] >= wall:
                continue
            if parts.permits(contact, p, wall):
                sites[key] = [*p, wall, uv @ axis]

    with np.load(path) as proposed:
        scan(proposed["normal"], PREFERRED_WALL)
        scan(proposed["thin"], MIN_WALL)
        quick = np.array(list(sites.values())).reshape(-1, 5)
        if len(positions(contact, quick, spacing)) < 2 or any(
                min(abs(r[4] - target) for r in sites.values()) > 8 for target in targets):
            scan(proposed["dense"], MIN_WALL)

    # Promote useful thin candidates whose full probe actually has more wall than the minimum.
    for key, site in sites.items():
        if site[3] != MIN_WALL:
            continue
        for wall in (PREFERRED_WALL, 1.8, 1.6, 1.45):
            if parts.permits(contact, np.array(site[:3]), wall, segments=32):
                site[3] = wall
                break
    candidates = np.array(list(sites.values())).reshape(-1, 5)
    # A 64-sided probe checks every shortlisted location later. The coarser
    # circumscribed probes here enclose the same circular envelope.
    assert all(abs(site[4] - site[:3][tangents] @ axis) < 1e-8 for site in candidates)
    return candidates


def path_boxes(centers, direction):
    ends = centers + direction * DEPTH
    return np.minimum(centers, ends), np.maximum(centers, ends)


def path_gaps(lo, hi, other_lo, other_hi):
    gap = np.maximum(np.maximum(other_lo - hi, lo - other_hi), 0.)
    return np.einsum("ij,ij->i", gap, gap)


def positions(contact, candidates, spacing):
    if not len(candidates):
        return candidates
    targets = np.array(contact["targets"])
    p, wall, along = candidates[:, :3], candidates[:, 3], candidates[:, 4]
    penalty = (PREFERRED_WALL - wall) * 5
    cost_low = abs(along - targets[0]) + penalty
    cost_high = abs(along - targets[1]) + penalty
    # Process scores in blocks so a broad cut does not allocate a quadratic array.
    best = (math.inf, None)
    for start in range(0, len(p), 128):
        stop = start + 128
        delta = p[start:stop, None] - p[None, :]
        ok = np.einsum("ijk,ijk->ij", delta, delta) >= max(spacing, MIN_PATH_GAP)**2
        ok &= along[start:stop, None] <= along[None, :]
        scores = cost_low[start:stop, None] + cost_high
        scores[~ok] = np.inf
        i, k = np.unravel_index(np.argmin(scores), scores.shape)
        if scores[i, k] < best[0]:
            best = float(scores[i, k]), (start + i, k)
    if best[1] is not None:
        return candidates[list(best[1])]
    return candidates[[int(np.argmin(abs(along - targets.mean()) + penalty))]]


def allocate(contacts, candidates, spacing):
    possible = {i: len(positions(c, candidates[i], spacing)) for i, c in enumerate(contacts)}
    by_sites = sorted(range(len(contacts)), key=lambda i: (len(candidates[i]), contacts[i]["area"]))
    by_need = sorted(by_sites, key=lambda i: -possible[i])

    def place(order):
        occupied = defaultdict(list)
        chosen = {}
        for i in order:
            contact = contacts[i]
            sites = candidates[i]
            mask = np.ones(len(sites), dtype=bool)
            for pid, direction in directions(contact).items():
                lo, hi = path_boxes(sites[:, :3], direction)
                for a, b in occupied[pid]:
                    mask &= path_gaps(lo, hi, a, b) >= MIN_PATH_GAP**2
            selected = positions(contact, sites[mask], spacing)
            chosen[i] = selected
            for pid, direction in directions(contact).items():
                lo, hi = path_boxes(selected[:, :3], direction)
                occupied[pid].extend(zip(lo, hi))
        return chosen

    def rank(plan):
        count = [len(plan[i]) for i in range(len(contacts))]
        error = sum(abs(p[:, 4] - contacts[i]["targets"]).sum()
                    for i, p in plan.items() if len(p) == 2)
        return sum(n == 2 for n in count), sum(bool(n) for n in count), -error

    best = max((place(order) for order in (by_sites, by_need, by_need[::-1])), key=rank)
    for i in by_sites:
        if len(best[i]) < possible[i]:
            trial = place([i, *(j for j in by_need if j != i)])
            if rank(trial) > rank(best):
                best = trial
    return best, possible


def mesh_object(name, points, faces):
    mesh = bpy.data.meshes.new(name)
    mesh.from_pydata(points.tolist(), [], faces.tolist())
    if mesh.validate():
        raise ValueError(f"Invalid mesh for {name}")
    mesh.update()
    obj = bpy.data.objects.new(name, mesh)
    bpy.context.collection.objects.link(obj)
    return obj


def mesh_arrays(mesh):
    mesh.calc_loop_triangles()
    v = np.empty((len(mesh.vertices), 3), np.float32)
    f = np.empty((len(mesh.loop_triangles), 3), np.int32)
    mesh.vertices.foreach_get("co", v.ravel())
    mesh.loop_triangles.foreach_get("vertices", f.ravel())
    return v, f


def volume(v, f):
    p = v[f].astype(float)
    return np.einsum("ij,ij->", p[:, 0], np.cross(p[:, 1], p[:, 2])) / 6


def _has_zero_area(v, f):
    pts = v[f].astype(float)
    norms = np.linalg.norm(np.cross(pts[:, 1] - pts[:, 0], pts[:, 2] - pts[:, 0]), axis=1)
    return bool(np.any(norms <= 0))


def _mesh_is_manifold(v, f):
    bm = bmesh.new()
    try:
        verts = [bm.verts.new(co) for co in v.tolist()]
        for ids in f:
            bm.faces.new([verts[i] for i in ids])
        return (all(e.is_manifold and e.is_contiguous for e in bm.edges)
                and all(p.is_manifold for p in bm.verts))
    except ValueError:
        return False
    finally:
        bm.free()


def machine_part(pid, source, bores):
    v, f, anchor, offset = source
    if not bores:
        return len(f)
    theoretical = len(bores) * DEPTH * RADIUS**2 * (SEGMENTS / 2) * math.sin(2*math.pi/SEGMENTS)
    vol_before = volume(v, f)
    vol_tol = max(.2, .05*len(bores))
    bounds_before = np.array([v.min(0), v.max(0)])
    phases = (0.0, 0.37 * (2 * math.pi / SEGMENTS), 0.71 * (2 * math.pi / SEGMENTS))
    for attempt, phase in enumerate(phases):
        obj = mesh_object(f"Part {pid:03d}", v, f)
        vertices, faces = [], []
        start = 0
        for world, direction in bores:
            points, triangles = cylinder(world - offset, direction, RADIUS, -.5, DEPTH, SEGMENTS, phase=phase)
            vertices.append(points)
            faces.append(triangles + start)
            start += len(points)
        tool = mesh_object("Dowel cutters", np.vstack(vertices), np.vstack(faces))
        bpy.context.view_layer.objects.active = obj
        mod = obj.modifiers.new("Wood dowel bores", "BOOLEAN")
        mod.operation = "DIFFERENCE"
        mod.solver = "MANIFOLD"
        mod.object = tool
        bpy.ops.object.modifier_apply(modifier=mod.name)
        after_v, after_f = mesh_arrays(obj.data)
        cleaned = False
        if _has_zero_area(after_v, after_f):
            bm = bmesh.new()
            try:
                bm.from_mesh(obj.data)
                bmesh.ops.remove_doubles(bm, verts=bm.verts, dist=1e-6)
                bmesh.ops.triangulate(bm, faces=bm.faces, quad_method="BEAUTY", ngon_method="BEAUTY")
                bm.normal_update()
                bm.to_mesh(obj.data)
                obj.data.update()
            finally:
                bm.free()
            after_v, after_f = mesh_arrays(obj.data)
            cleaned = True
        ok = (not _has_zero_area(after_v, after_f)
              and abs(vol_before - volume(after_v, after_f) - theoretical) < vol_tol
              and np.allclose(bounds_before, [after_v.min(0), after_v.max(0)], atol=.0001, rtol=0)
              and (not cleaned or _mesh_is_manifold(after_v, after_f)))
        if ok or attempt == len(phases) - 1:
            assert not _has_zero_area(after_v, after_f), (pid, "zero area")
            assert abs(vol_before - volume(after_v, after_f) - theoretical) < vol_tol, pid
            assert np.allclose(bounds_before, [after_v.min(0), after_v.max(0)], atol=.0001, rtol=0), pid
            if cleaned:
                assert _mesh_is_manifold(after_v, after_f), (pid, "non-manifold after cleanup")
            wall = bvh(after_v, after_f)
            for world, direction in bores:
                p = world - offset
                probe = cylinder(p, direction, RADIUS - .015, -.05, DEPTH - .01, SEGMENTS, enclosing=True)
                assert not wall.overlap(bvh(*probe)), (pid, "obstructed bore", world)
                direction_v = Vector(direction)
                _, normal, _, distance = wall.ray_cast(Vector(p - .06*direction), direction_v, DEPTH + .1)
                assert distance is not None and abs(distance - DEPTH - .06) < .006, (pid, "bore depth", distance)
                assert normal.dot(direction_v) < -.999, (pid, "bore bottom")
            np.savez_compressed(WORK / f"{pid:03d}.npz", vertices=after_v, triangles=after_f, anchor=anchor)
            for item in (obj, tool):
                mesh = item.data
                bpy.data.objects.remove(item, do_unlink=True)
                bpy.data.meshes.remove(mesh)
            return len(after_f)
        for item in (obj, tool):
            mesh = item.data
            bpy.data.objects.remove(item, do_unlink=True)
            bpy.data.meshes.remove(mesh)


def build_sequence(rows, contacts):
    source = {r["id"]: r for r in rows}

    @cache
    def group(ids):
        if len(ids) == 1:
            return [], []
        seams = [c for c in contacts if c["a"] in ids and c["b"] in ids]
        # Independent components can be handled separately.
        adjacency = defaultdict(set)
        for c in seams:
            adjacency[c["a"]].add(c["b"])
            adjacency[c["b"]].add(c["a"])
        component = {min(ids)}
        todo = list(component)
        while todo:
            related = adjacency[todo.pop()] - component
            component.update(related)
            todo.extend(related)
        if component != ids:
            a, au = group(frozenset(component))
            b, bu = group(ids - component)
            return a + b, au + bu

        planes = []
        for axis, cut in sorted({(c["axis"], c["cut"]) for c in seams}):
            lo = {pid for pid in ids if source[pid]["hi"][axis] <= cut + .001}
            hi = {pid for pid in ids if source[pid]["lo"][axis] >= cut - .001}
            if lo and hi and not lo.intersection(hi) and lo | hi == ids:
                cross = [c for c in seams if (c["a"] in lo) != (c["b"] in lo)]
                if cross and all(c["axis"] == axis and abs(c["cut"]-cut) < .001 for c in cross):
                    planes.append((max(len(lo), len(hi)), axis, cut, lo, hi, cross))
        best = ([], [sorted(ids)])
        for _, axis, cut, lo, hi, cross in sorted(planes, key=lambda p: p[:3]):
            a, au = group(frozenset(lo))
            b, bu = group(frozenset(hi))
            step = dict(fixed=sorted(lo), moving=sorted(hi), axis=axis, cut=cut,
                        pins=sum(len(c["holes"]) for c in cross))
            unresolved = au + bu
            if not unresolved:
                return a + b + [step], []
            if sum(map(len, unresolved)) < sum(map(len, best[1])):
                best = (a + b, unresolved + [sorted(ids)])
        return best

    return group(frozenset(source))


def main():
    rpath = WORK / "labels.json"
    rows = json.loads(rpath.read_text(encoding="utf-8"))
    contacts = json.loads((WORK / "pin-contacts.json").read_text(encoding="utf-8"))
    spacing = float(os.environ["LABEL_PIN_SPACING"])
    parts = Parts(rows)
    candidates = {}
    for i, contact in enumerate(contacts):
        candidates[i] = sample_sites(parts, contact, WORK / f"pin-sites-{i}.npz", spacing)
    chosen, possible = allocate(contacts, candidates, spacing)
    by_part = defaultdict(list)
    for i, contact in enumerate(contacts):
        selected = chosen[i]
        if len(selected) == 2:
            assert np.linalg.norm(selected[1, :3] - selected[0, :3]) >= spacing
        contact["holes"] = []
        for x, y, z, wall, _ in selected:
            p = np.array([x, y, z])
            assert parts.permits(contact, p, wall, segments=64)
            contact["holes"].append(dict(center=p.tolist(), wall_mm=wall))
            for pid, direction in directions(contact).items():
                by_part[pid].append((p, direction))
        expected = possible[i]
        if len(selected) == 2:
            contact["status"] = "paired"
        elif expected == 0:
            with np.load(WORK / f"pin-sites-{i}.npz") as region:
                contact["status"] = "depth" if len(region["dense"]) else "mouth"
        elif len(selected) < expected:
            contact["status"] = "conflict"
        else:
            contact["status"] = "spacing"
    for pid, bores in by_part.items():
        for (p, d), (q, e) in combinations(bores, 2):
            lo, hi = path_boxes(p[None, :], d)
            qlo, qhi = path_boxes(q, e)
            assert path_gaps(lo, hi, qlo, qhi)[0] >= MIN_PATH_GAP**2, (pid, p, q)
    for row in rows:
        pid = row["id"]
        row["new_faces"] = machine_part(pid, parts.meshes[pid], by_part[pid])
        row["dowel_holes"] = len(by_part[pid])
    steps, unresolved = build_sequence(rows, contacts)
    rpath.write_text(json.dumps(rows, ensure_ascii=False, indent=2), encoding="utf-8")
    result = dict(contacts=contacts, steps=steps, unresolved=unresolved, spacing=spacing)
    (WORK / "pin-results.json").write_text(json.dumps(result, ensure_ascii=False), encoding="utf-8")
    print(f"{sum(len(c['holes']) for c in contacts)} dowels across {len(contacts)} cut contacts", flush=True)


if __name__ == "__main__":
    main()

