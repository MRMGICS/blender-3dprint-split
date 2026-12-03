import bpy
import math
import json
import os
import struct
import time
import numpy as np

from collections import Counter
from itertools import permutations
from pathlib import Path
from mathutils.bvhtree import BVHTree

T0 = time.monotonic()
WORK = Path(os.environ["STL_SPLIT_WORK"])
config = json.loads((WORK / "config.json").read_text(encoding="utf-8"))
INPUT = config["input"]
OUT = WORK / "exploded.stl"
LIMITS = {machine["name"]: np.array(machine["xyz"]) for machine in config["machines"]}
PRIMARY = config["machines"][0]["name"]
SECONDARY = config["machines"][-1]["name"]
PRIMARY_SORTED = np.sort(LIMITS[PRIMARY])
SECONDARY_SORTED = np.sort(LIMITS[SECONDARY])
SCALE = max(max(box) for box in LIMITS.values()) / 250
MIN_SPAN = config["min_part_span"]
AXES = "XYZ"
stats = Counter()


def fit_box(dims, machine):
    """Return a right-angle axis order for the bed, preferring original Z up."""
    orders = sorted(permutations(range(3)), key=lambda p: (p[2] != 2, dims[p[2]], p))
    for order in orders:
        if np.all(dims[list(order)] <= LIMITS[machine]):
            return "".join(AXES[i] for i in order)
    return None


def mesh_arrays(mesh):
    v = np.empty(len(mesh.vertices) * 3, dtype=np.float32)
    mesh.vertices.foreach_get("co", v)
    mesh.calc_loop_triangles()
    tri = np.empty(len(mesh.loop_triangles) * 3, dtype=np.int32)
    mesh.loop_triangles.foreach_get("vertices", tri)
    return v.reshape(-1, 3), tri.reshape(-1, 3)


def make_mesh(v, tri, name="Section"):
    mesh = bpy.data.meshes.new(name)
    mesh.from_pydata(v.tolist(), [], tri.tolist())
    return mesh


def bounds(v):
    return v.min(axis=0), v.max(axis=0)


def volume(v, tri):
    a, b, c = v[tri].astype(np.float64).transpose(1, 0, 2)
    return float(np.einsum("ij,ij->", a, np.cross(b, c)) / 6.)


class Part:
    def __init__(self, v, tri, vol=None, mesh=None, clip_lo=None, clip_hi=None, isolated=True):
        self.v = v
        self.tri = tri
        self.lo, self.hi = bounds(v)
        self.dims = self.hi - self.lo
        self.vol = volume(v, tri) if vol is None else vol
        self.mesh = mesh
        self.cavities = []
        self.clip_lo = clip_lo
        self.clip_hi = clip_hi
        self.isolated = isolated

    def machine(self):
        dims = np.sort(self.dims)
        for name, limit in LIMITS.items():
            if np.all(dims <= np.sort(limit)):
                return name
        return None

    def small(self):
        # Prefer moving a cut over producing a small or low-volume offcut.
        return max(self.dims) < MIN_SPAN or (
            self.vol < 110000 * SCALE**3 or
            (max(self.dims) < 105 * SCALE and self.vol < 240000 * SCALE**3)
        )


def topology(v, tri):
    edges = np.concatenate([tri[:, [0, 1]], tri[:, [1, 2]], tri[:, [2, 0]]])
    directed = np.sign(edges[:, 1] - edges[:, 0]).astype(np.int32)
    edges.sort(axis=1)
    order = np.lexsort((edges[:, 1], edges[:, 0]))
    edges, directed = edges[order], directed[order]
    starts = np.flatnonzero(np.r_[True, np.any(edges[1:] != edges[:-1], axis=1)])
    counts = np.diff(np.r_[starts, len(edges)])
    bad = np.count_nonzero((counts != 2) | (np.add.reduceat(directed, starts) != 0))
    flats = np.count_nonzero(np.all(np.cross(v[tri[:, 1]] - v[tri[:, 0]], v[tri[:, 2]] - v[tri[:, 0]]) == 0, axis=1))
    return edges[starts], int(bad), int(flats)


def component_labels(edges, n):
    parent = np.arange(n, dtype=np.int32)
    while True:
        a, b = parent[edges[:, 0]], parent[edges[:, 1]]
        if np.array_equal(a, b):
            return parent
        np.minimum.at(parent, np.maximum(a, b), np.minimum(a, b))
        while True:
            ancestor = parent[parent]
            if np.array_equal(ancestor, parent):
                break
            parent = ancestor


def components(v, tri, mesh):
    edges, bad, flats = topology(v, tri)
    if bad or flats:
        raise ValueError(f"Mesh has {bad} open or misoriented edges and {flats} zero-area triangles")
    labels = component_labels(edges, len(v))
    group_ids = labels[tri[:, 0]]
    keys = np.unique(group_ids)
    if len(keys) == 1:
        part = Part(v, tri, mesh=mesh)
        if part.vol <= 0:
            raise ValueError("Expected an outward-facing solid with positive volume")
        return [part]
    shell_faces = [tri[group_ids == key] for key in keys]
    shell_volume = [volume(v, faces) for faces in shell_faces]
    shell_bounds = [bounds(v[np.unique(faces)]) for faces in shell_faces]
    positives = [i for i, vol in enumerate(shell_volume) if vol > 0]
    groups = {i: [i] for i in positives}
    for i, vol in enumerate(shell_volume):
        if vol > 0:
            continue
        lo, hi = shell_bounds[i]
        hosts = [k for k in positives
                 if np.all(shell_bounds[k][0] <= lo + .001)
                 and np.all(shell_bounds[k][1] >= hi - .001)]
        if not hosts:
            raise ValueError(f"Uncontained inward-facing surface ({vol})")
        host = min(hosts, key=lambda k: shell_volume[k])
        groups[host].append(i)
    if len(positives) == 1:
        part = Part(v, tri, vol=sum(shell_volume), mesh=mesh)
        part.cavities = [shell_bounds[i] for i, val in enumerate(shell_volume) if val < 0]
        return [part]
    parts = []
    for group in groups.values():
        faces = np.concatenate([shell_faces[i] for i in group])
        indices, remap = np.unique(faces, return_inverse=True)
        part = Part(v[indices], remap.reshape(-1, 3), sum(shell_volume[i] for i in group))
        if part.vol <= 0:
            raise ValueError("Inner shell consumes the outer solid volume")
        part.cavities = [shell_bounds[i] for i in group[1:]]
        parts.append(part)
    return parts


def strip_noise_cavities(v, tri, min_vol=50.0 * SCALE**3, min_span=8.0 * SCALE):
    """Drop tiny closed inward-facing noise bubbles so they do not trigger extra cuts."""
    edges, bad, flats = topology(v, tri)
    if bad or flats:
        raise ValueError(f"Mesh has {bad} open or misoriented edges and {flats} zero-area triangles")
    labels = component_labels(edges, len(v))
    group_ids = labels[tri[:, 0]]
    keys = np.unique(group_ids)
    if len(keys) <= 1:
        return v, tri
    kept = []
    dropped = 0
    for key in keys:
        faces = tri[group_ids == key]
        vol = volume(v, faces)
        span = float(np.ptp(v[np.unique(faces)], axis=0).max())
        if vol < 0 and abs(vol) < min_vol and span < min_span:
            dropped += 1
            continue
        kept.append(faces)
    if not dropped or not kept:
        return v, tri
    print(f"Filtered {dropped} tiny noise cavity shell(s) (<{min_vol:g} mm^3 and <{min_span:g} mm).", flush=True)
    combined = np.concatenate(kept, axis=0)
    used_idx, inverse = np.unique(combined, return_inverse=True)
    return v[used_idx], inverse.reshape(-1, 3)


if "MANIFOLD" not in bpy.types.BooleanModifier.bl_rna.properties["solver"].enum_items.keys():
    raise RuntimeError("This workflow needs Blender 4.5 or later with the Manifold boolean solver")
bpy.ops.wm.stl_import(filepath=INPUT, use_mesh_validate=True)
source = bpy.context.object
if source is None or source.type != "MESH" or not len(source.data.polygons):
    raise ValueError("The input STL has no triangles")
source_mesh = source.data
source_v, source_tri = mesh_arrays(source_mesh)
if not np.isfinite(source_v).all():
    raise ValueError("Input coordinates must be finite")
source_lo, source_hi = bounds(source_v)
source_dims = (source_hi - source_lo).tolist()
# Move the working coordinates near zero before cutting. This is a translation only.
origin_grid = 50 * SCALE
ORIGIN = np.rint((source_lo.astype(float) + source_hi) / (2 * origin_grid)) * origin_grid
local_v = (source_v.astype(float) - ORIGIN).astype(np.float32)
filtered_v, filtered_tri = strip_noise_cavities(local_v, source_tri)
if len(filtered_tri) != len(source_tri):
    old_source_mesh = source_mesh
    source_mesh = make_mesh(filtered_v, filtered_tri, "Filtered source")
    source.data = source_mesh
    bpy.data.meshes.remove(old_source_mesh)
    local_v, source_tri = filtered_v, filtered_tri
else:
    source_mesh.vertices.foreach_set("co", local_v.ravel())
    source_mesh.update()
root_parts = components(local_v, source_tri, source_mesh)
local_lo, local_hi = bounds(local_v)
base_lo = local_lo.astype(float) - 15 * SCALE
base_hi = local_hi.astype(float) + 15 * SCALE
for p in root_parts:
    p.clip_lo = base_lo.copy()
    p.clip_hi = base_hi.copy()
    p.isolated = (len(root_parts) == 1)
source_volume = sum(part.vol for part in root_parts)
print("Source dimensions (mm):", source_dims, "solid volume (mm^3):", source_volume, flush=True)


cutter = bpy.data.objects.new("Cutting box", bpy.data.meshes.new("Initial cutting box"))
bpy.context.scene.collection.objects.link(cutter)
mod = source.modifiers.new("Cut", "BOOLEAN")
mod.operation = "INTERSECT"
mod.solver = "MANIFOLD"
mod.object = cutter
box_faces = [(0, 3, 2, 1), (4, 5, 6, 7), (0, 1, 5, 4),
             (1, 2, 6, 5), (2, 3, 7, 6), (3, 0, 4, 7)]


def _set_cutter_box(lo, hi):
    x0, y0, z0 = lo
    x1, y1, z1 = hi
    verts = [(x0, y0, z0), (x1, y0, z0), (x1, y1, z0), (x0, y1, z0),
             (x0, y0, z1), (x1, y0, z1), (x1, y1, z1), (x0, y1, z1)]
    box = bpy.data.meshes.new("Cutting box")
    box.from_pydata(verts, [], box_faces)
    old_box = cutter.data
    cutter.data = box
    if old_box is not None:
        bpy.data.meshes.remove(old_box)


def _point_inside_bvh(bvh, point):
    direction = (1.0, 0.37139067, 0.1931245)
    origin = tuple(float(x) for x in point)
    hits = 0
    while True:
        loc, _, _, _ = bvh.ray_cast(origin, direction)
        if loc is None:
            return (hits % 2) == 1
        hits += 1
        origin = (loc[0] + direction[0] * 1e-3,
                  loc[1] + direction[1] * 1e-3,
                  loc[2] + direction[2] * 1e-3)


def _chunk_belongs_to_part(chunk, part, child_lo, child_hi):
    tol = 0.05 * SCALE
    if np.any(chunk.hi < part.lo - tol) or np.any(chunk.lo > part.hi + tol):
        return False
    bvh = getattr(part, "_bvh", None)
    if bvh is None:
        bvh = BVHTree.FromPolygons(part.v.tolist(), part.tri.tolist(), all_triangles=True)
        part._bvh = bvh
    centers = chunk.v[chunk.tri].mean(axis=1)
    cap_tol = 1e-2 * SCALE
    on_cap = np.zeros(len(centers), dtype=bool)
    for ax in range(3):
        on_cap |= (np.abs(centers[:, ax] - child_lo[ax]) < cap_tol) | (np.abs(centers[:, ax] - child_hi[ax]) < cap_tol)
    non_cap = centers[~on_cap]
    if len(non_cap):
        idx = np.linspace(0, len(non_cap) - 1, min(32, len(non_cap)), dtype=int)
        dists = [bvh.find_nearest(tuple(float(x) for x in pt))[3] for pt in non_cap[idx]]
        return float(np.median(dists)) < tol
    return _point_inside_bvh(bvh, (chunk.lo + chunk.hi) * 0.5)


def _run_boolean_clip(mesh_data, lo, hi):
    _set_cutter_box(lo, hi)
    source.data = mesh_data
    depsgraph = bpy.context.evaluated_depsgraph_get()
    obj = source.evaluated_get(depsgraph)
    mesh = obj.to_mesh()
    v, tri = mesh_arrays(mesh)
    obj.to_mesh_clear()
    stats["boolean"] += 1
    if len(tri) == 0:
        return []
    return components(v, tri, None)


def clip(part, axis, plane, upper, from_source=False):
    child_lo = part.clip_lo.copy()
    child_hi = part.clip_hi.copy()
    if upper:
        child_lo[axis] = max(child_lo[axis], plane)
    else:
        child_hi[axis] = min(child_hi[axis], plane)
    if not from_source:
        lo, hi = part.lo.astype(float) - 15 * SCALE, part.hi.astype(float) + 15 * SCALE
        if upper:
            lo[axis] = plane
        else:
            hi[axis] = plane
        if part.mesh is None:
            part.mesh = make_mesh(part.v, part.tri)
        try:
            chunks = _run_boolean_clip(part.mesh, lo, hi)
            now_isolated = part.isolated and len(chunks) == 1
            for c in chunks:
                c.clip_lo = child_lo.copy()
                c.clip_hi = child_hi.copy()
                c.isolated = now_isolated
            return chunks
        except ValueError:
            pass
    stats["source_fallback"] += 1
    raw_chunks = _run_boolean_clip(source_mesh, child_lo, child_hi)
    if part.isolated:
        matched = raw_chunks
        now_isolated = len(raw_chunks) == 1
    else:
        matched = [c for c in raw_chunks if _chunk_belongs_to_part(c, part, child_lo, child_hi)]
        now_isolated = len(raw_chunks) == 1 and len(matched) == 1
    for c in matched:
        c.clip_lo = child_lo.copy()
        c.clip_hi = child_hi.copy()
        c.isolated = now_isolated
    return matched


def clip_pair(part, axis, plane):
    chunks = clip(part, axis, plane, False) + clip(part, axis, plane, True)
    if len(chunks) < 2:
        return chunks, False
    delta = abs(sum(x.vol for x in chunks) - part.vol)
    tol = max(.001 * SCALE**3, part.vol * 0.000025)
    if delta > tol:
        chunks = clip(part, axis, plane, False, from_source=True) + clip(part, axis, plane, True, from_source=True)
        if len(chunks) < 2:
            return chunks, False
        delta = abs(sum(x.vol for x in chunks) - part.vol)
        if delta > tol:
            raise ValueError(f"Cut volume drift {delta:.2f} mm^3")
    return chunks, True


def approx_boxes(dims):
    dims = np.maximum(dims, SCALE)
    boxes = np.ceil(dims / (LIMITS[SECONDARY] - .20 * SCALE))
    return float(np.prod(boxes))


def propose(part):
    lo, hi, sizes = part.lo, part.hi, part.dims
    sample = part.v[::max(1, len(part.v)//14000)]
    proposed = []
    for axis in range(3):
        span = float(sizes[axis])
        if span < min(PRIMARY_SORTED[0], SECONDARY_SORTED[0]) * .77:
            continue
        upper = LIMITS[SECONDARY][axis] - .25 * SCALE
        n = max(2, math.ceil(span / upper))
        width_choices = [span*k/n for k in range(1, n)]
        for k in range(1, n):
            width_choices.extend([upper*k, span-upper*k])
            primary_width = (LIMITS[PRIMARY][axis] - .25 * SCALE) * k
            if abs(primary_width - upper * k) > 1e-7:
                width_choices.extend([primary_width, span-primary_width])
        if n > 2:
            width_choices += [span*.5]
        points = set()
        for width in width_choices:
            for delta in (0, -8, 8, -20, 20, -36, 36):
                cut = round((float(lo[axis])+width)/SCALE+delta+0.0123, 2)*SCALE
                if cut-lo[axis] > min(80.*SCALE, .26*span) and hi[axis]-cut > min(80.*SCALE, .26*span):
                    points.add(cut)
        for cut in points:
            a = sample[sample[:,axis] < cut]
            b = sample[sample[:,axis] >= cut]
            if not len(a) or not len(b):
                continue
            da, db = np.ptp(a, axis=0), np.ptp(b, axis=0)
            da[axis], db[axis] = cut-lo[axis], hi[axis]-cut
            na, nb = approx_boxes(da), approx_boxes(db)
            if np.all(np.sort(da) <= SECONDARY_SORTED-.07*SCALE):
                na = 1
            if np.all(np.sort(db) <= SECONDARY_SORTED-.07*SCALE):
                nb = 1
            secondary_cost = ((na == 1 and np.any(np.sort(da) > PRIMARY_SORTED-.07*SCALE)) or
                              (nb == 1 and np.any(np.sort(db) > PRIMARY_SORTED-.07*SCALE)))
            crowd = np.mean(np.abs(sample[:,axis]-cut) <= 12.*SCALE)
            balance = abs(len(a)-len(b))/len(sample)
            preferred_height = LIMITS[PRIMARY][2] - .20 * SCALE
            height_cost = (max(0, da[2]-preferred_height) + max(0, db[2]-preferred_height)) / SCALE if axis == 2 else 0
            score = (na+nb + .17*max(na,nb) + .32*balance + 1.35*crowd
                     + .24*secondary_cost + .035*(axis != 2)
                     + .0012*height_cost
                     + .34*max(0., .15-min(len(a),len(b))/len(sample))/.15)
            proposed.append((score, axis, cut))
    return sorted(proposed)


def cut_part(part):
    best = None
    seen = []
    for estimate, axis, point in propose(part):
        if any(axis == other and abs(point-q) < 6*SCALE for other, q in seen):
            continue
        seen.append((axis, point))
        try:
            chunks, ok = clip_pair(part, axis, point)
            if not ok:
                continue
        except ValueError as err:
            stats["retry"] += 1
            if stats["retry"] < 15:
                print("Retry", AXES[axis], point, err, flush=True)
            continue
        small = [x for x in chunks if x.small()]
        score = (len(small), sum(1/max(x.vol, 1) for x in small), estimate + .32*(len(chunks)-2))
        if best is None or score < best[0]:
            best = score, chunks, axis, point
        if not small and len(chunks) == 2:
            break
        if len(seen) >= 14 and best is not None:
            break
    if best is None:
        raise ValueError(f"No valid cut for {part.dims}, {part.lo}, {part.hi}")
    stats["cuts"] += 1
    if part.mesh is not None and part.mesh != source_mesh:
        source.data = source_mesh
        bpy.data.meshes.remove(part.mesh)
    part._bvh = None
    _, chunks, axis, point = best
    if stats["cuts"] % 10 == 0:
        print(f"{stats['cuts']} cuts, {stats['boolean']} booleans, {time.monotonic()-T0:.1f}s", flush=True)
    return chunks


leaves = []
pending = list(root_parts)
while pending:
    part = pending.pop()
    if part.machine() is None:
        pending.extend(cut_part(part))
    elif part.cavities:
        lo, hi = part.cavities[0]
        choices = []
        for axis in range(3):
            for fraction in (.5, .36, .64, .24, .76):
                plane = float(lo[axis]+(hi[axis]-lo[axis])*fraction)
                plane = round(plane / SCALE, 2) * SCALE
                try:
                    pieces, ok = clip_pair(part, axis, plane)
                    if not ok or sum(len(p.cavities) for p in pieces) >= len(part.cavities):
                        continue
                    score = (sum(p.small() for p in pieces), len(pieces), -min(p.vol for p in pieces), axis != 2)
                    choices.append((score, pieces, axis, plane))
                except ValueError:
                    continue
        if not choices:
            raise ValueError(f"No safe way to expose cavity: {lo}, {hi}")
        _, pieces, axis, plane = min(choices, key=lambda item:item[0])
        print("Enclosed cavity opened at cut", AXES[axis], plane, [p.vol for p in pieces], flush=True)
        stats["cavity_cuts"] += 1
        if part.mesh is not None and part.mesh != source_mesh:
            source.data = source_mesh
            bpy.data.meshes.remove(part.mesh)
        part._bvh = None
        pending.extend(pieces)
    else:
        leaves.append(part)

parts = sorted(leaves, key=lambda p: (round((p.lo[2]+p.hi[2])/2/(70*SCALE)), p.lo[1], p.lo[0]))
print("Proposed parts:", dict(Counter(p.machine() for p in parts)),
      "possible offcuts:", sum(p.small() for p in parts), flush=True)

F32 = np.dtype([("normal", "<f4", 3), ("v", "<f4", (3, 3)), ("attribute", "<u2")])


def printable_export(part, nominal):
    rng = np.random.default_rng(987)
    trial_moves = [np.round(nominal, 3), np.round(nominal / SCALE) * SCALE]
    trial_moves += [nominal + rng.uniform(-.075,.075,3)*SCALE for _ in range(60)]
    for move in trial_moves:
        verts = (part.v.astype(np.float64) + move).astype(np.float32)
        w, remap = np.unique(verts, axis=0, return_inverse=True)
        tri = remap[part.tri]
        tri = tri.reshape(-1,3)
        good = (tri[:,0] != tri[:,1]) & (tri[:,1] != tri[:,2]) & (tri[:,2] != tri[:,0])
        tri = tri[good]
        edges, bad, flat = topology(w.astype(np.float64),tri)
        if bad or flat or len(np.unique(component_labels(edges, len(w)))) != 1:
            continue
        if fit_box(np.ptp(w.astype(float), axis=0), part.machine()) is None:
            continue
        drift = abs(volume(w,tri)-part.vol)
        if drift > max(.001*SCALE**3,1e-5*part.vol):
            continue
        return w, tri, move
    raise ValueError(f"No topologically valid float32 export for {part.dims} with requested shift {nominal}")


meta = []
buffers = []
for i,p in enumerate(parts,1):
    center = (p.lo+p.hi)/2
    verts, tri, movement = printable_export(p, center * config["explode"])
    data = np.zeros(len(tri), dtype=F32)
    data["v"] = verts[tri]
    v64 = data["v"].astype(np.float64)
    cross = np.cross(v64[:,1]-v64[:,0], v64[:,2]-v64[:,0])
    lengths = np.linalg.norm(cross, axis=1)
    assert np.all(lengths > 0)
    data["normal"] = cross/lengths[:,None]
    buffers.append(data)
    machine = p.machine()
    glo, ghi = bounds(verts)
    exported_dims = ghi.astype(float) - glo
    order = fit_box(exported_dims, machine)
    meta.append(dict(id=i, machine=machine, rotate=order[2]!="Z", axis_z=order[2], axis_order=order,
                     print_dims=[float(exported_dims[AXES.index(axis)]) for axis in order],
                     lo=p.lo.tolist(), hi=p.hi.tolist(), shift=movement.tolist(),
                     exported_lo=glo.tolist(), exported_hi=ghi.tolist(),
                     volume=p.vol, faces=len(tri), small=bool(p.small())))
with open(OUT, "wb") as f:
    f.write(b"Blender - exploded print sections - millimeters".ljust(80, bytes(1)))
    f.write(struct.pack("<I", sum(map(len,buffers))))
    for data in buffers:
        data.tofile(f)
with open(WORK / "parts.json","w", encoding="utf-8") as f:
    json.dump(dict(parts=meta, origin=ORIGIN.tolist(), input_volume=source_volume, input_dimensions=source_dims, machines=config["machines"],
                   stats=stats, seconds=time.monotonic()-T0), f, indent=2)
print("Export:",len(meta),sum(map(len,buffers)),time.monotonic()-T0,flush=True)
