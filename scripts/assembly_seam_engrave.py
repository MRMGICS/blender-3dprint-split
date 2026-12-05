"""Engrave recessed self/neighbor IDs (and optional model code) onto cut seam faces."""

from collections import defaultdict
import json
import os
from pathlib import Path
import sys
import time

import bmesh
import bpy
from mathutils import Vector
from mathutils.bvhtree import BVHTree
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from pin_geometry import DEPTH, DIAMETER

WORK = Path(os.environ["LABEL_WORK"])
ENGRAVE_DEPTH = 0.8
OUTER_PROTRUSION = 0.6
BACKING_WALL = 1.5
RADIUS = DIAMETER / 2.0
SEGMENTS = 96


def mesh_volume(v, f):
    p = v[f].astype(float)
    return float(np.einsum("ij,ij->", p[:, 0], np.cross(p[:, 1], p[:, 2])) / 6.0)


def cross2(a, b):
    return a[..., 0] * b[..., 1] - a[..., 1] * b[..., 0]


def has_zero_area(v, f):
    pts = v[f].astype(float)
    norms = np.linalg.norm(np.cross(pts[:, 1] - pts[:, 0], pts[:, 2] - pts[:, 0]), axis=1)
    return bool(np.any(norms <= 0))


def is_single_manifold(v, f):
    bm = bmesh.new()
    try:
        verts = [bm.verts.new(co) for co in v.tolist()]
        for ids in f:
            bm.faces.new([verts[i] for i in ids])
        if not (all(e.is_manifold and e.is_contiguous for e in bm.edges)
                and all(p.is_manifold for p in bm.verts)):
            return False
        remaining = set(bm.verts)
        if not remaining:
            return False
        stack = [remaining.pop()]
        while stack:
            pt = stack.pop()
            for edge in pt.link_edges:
                other = edge.other_vert(pt)
                if other in remaining:
                    remaining.remove(other)
                    stack.append(other)
        return not remaining and bm.calc_volume(signed=True) > 0
    except ValueError:
        return False
    finally:
        bm.free()


def bvh_tree(v, f):
    return BVHTree.FromPolygons(v.tolist(), f.tolist(), all_triangles=True)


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


def cylinder(center, direction, radius, start, end, segments, enclosing=False):
    axis = int(np.argmax(np.abs(direction)))
    tangents = [i for i in range(3) if i != axis]
    angles = np.arange(segments) * (2 * np.pi / segments)
    if enclosing:
        radius /= np.cos(np.pi / segments)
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
        faces = [face[::-1] for face in faces]
    return vertices, np.array(faces, dtype=np.int32)


class GlyphFactory:
    def __init__(self, font_path):
        font = bpy.data.fonts.load(font_path) if font_path else None
        self.curve = bpy.data.curves.new("SeamGlyph", "FONT")
        if font is not None:
            self.curve.font = font
        self.curve.body = "000"
        self.curve.resolution_u = 4
        self.curve.fill_mode = "BOTH"
        self.obj = bpy.data.objects.new("SeamGlyphObj", self.curve)
        bpy.context.collection.objects.link(self.obj)
        self.cache = {}

    def planar(self, text):
        if text in self.cache:
            return self.cache[text]
        self.curve.body = text
        depsgraph = bpy.context.evaluated_depsgraph_get()
        mesh = bpy.data.meshes.new_from_object(self.obj.evaluated_get(depsgraph))
        bm = bmesh.new()
        bm.from_mesh(mesh)
        bmesh.ops.remove_doubles(bm, verts=list(bm.verts), dist=1e-6)
        bmesh.ops.triangulate(bm, faces=list(bm.faces))
        bm.verts.index_update()
        v = np.array([vert.co[:2] for vert in bm.verts], dtype=float)
        tri = np.array([[vert.index for vert in face.verts] for face in bm.faces], dtype=np.int32)
        bm.free()
        bpy.data.meshes.remove(mesh)
        assert np.all(cross2(v[tri[:, 1]] - v[tri[:, 0]], v[tri[:, 2]] - v[tri[:, 0]]) > 0)
        v -= (v.min(axis=0) + v.max(axis=0)) / 2.0
        v /= np.ptp(v[:, 1])
        self.cache[text] = (v, tri)
        return v, tri

    def compose(self, pid, cand):
        kind = cand["kind"]
        if kind == "pair":
            sv, sf = self.planar(f"{pid:03d}")
            pv, pf = self.planar(f"{cand['peer']:03d}")
            big_h = float(cand["self_height"])
            small_h = float(cand["peer_height"])
            gap = float(cand["gap"])
            sv = sv * big_h
            pv = pv * small_h
            if cand["layout"] == "stacked":
                sv = sv.copy()
                pv = pv.copy()
                sv[:, 1] -= sv[:, 1].min()
                pv[:, 1] -= pv[:, 1].min()
                sv[:, 1] += small_h + gap
                total_h = big_h + gap + small_h
                sv[:, 1] -= total_h / 2.0
                pv[:, 1] -= total_h / 2.0
            else:
                # Side-by-side: big self-ID on left, small peer-ID on right, bottom baseline aligned.
                sv = sv.copy()
                pv = pv.copy()
                sw = float(np.ptp(sv[:, 0]))
                pw = float(np.ptp(pv[:, 0]))
                sv[:, 0] -= sv[:, 0].min()
                sv[:, 1] -= sv[:, 1].min()
                pv[:, 0] += sw + gap - pv[:, 0].min()
                pv[:, 1] -= pv[:, 1].min()
                total_w = sw + gap + pw
                sv[:, 0] -= total_w / 2.0
                pv[:, 0] -= total_w / 2.0
                sv[:, 1] -= big_h / 2.0
                pv[:, 1] -= big_h / 2.0
            return np.vstack((sv, pv)), np.vstack((sf, pf + len(sv)))
        if kind == "self_only":
            tv, tf = self.planar(f"{pid:03d}")
            return tv * float(cand["self_height"]), tf.copy()
        if kind == "model":
            tv, tf = self.planar(str(cand["text"]))
            return tv * float(cand["height"]), tf.copy()
        raise ValueError(f"Unknown engraving kind: {kind}")


def build_cutter(pts2d, tris, center_local, normal, right, up, depth=ENGRAVE_DEPTH):
    surface = center_local[None, :] + pts2d[:, 0:1] * right[None, :] + pts2d[:, 1:2] * up[None, :]
    base = surface - normal[None, :] * depth
    cap = surface + normal[None, :] * OUTER_PROTRUSION
    count = len(pts2d)
    boundary = np.concatenate([tris[:, [0, 1]], tris[:, [1, 2]], tris[:, [2, 0]]])
    keys = np.sort(boundary, axis=1)
    _, ids, seen = np.unique(keys, axis=0, return_index=True, return_counts=True)
    faces = [list(x) for x in tris[:, ::-1]] + [list(x) for x in tris + count]
    for a, b in boundary[ids[seen == 1]]:
        faces.append([int(a), int(b), int(b + count)])
        faces.append([int(a), int(b + count), int(a + count)])
    verts = np.vstack((base, cap))
    return surface, verts, np.array(faces, dtype=np.int32)


def verify_surface_and_backing(surface_pts, normal, part_tree, depth=ENGRAVE_DEPTH):
    """Ensure every glyph vertex lies cleanly on the flat cut face with solid material behind."""
    n_vec = Vector(normal.tolist())
    probe_dist = depth + BACKING_WALL
    # Check all glyph vertices (which cover every stroke outline and inner hole).
    for pt in surface_pts:
        p = Vector(pt.tolist())
        hit, hit_n, _, dist = part_tree.ray_cast(p + n_vec * 0.4, -n_vec, 0.8)
        if hit is None or abs(dist - 0.4) > 0.02 or hit_n.dot(n_vec) < 0.999:
            return False
        back_hit, _, _, _ = part_tree.ray_cast(p - n_vec * 0.02, -n_vec, probe_dist)
        if back_hit is not None:
            return False
    return True


def apply_engrave(v, f, cutter_v, cutter_f, expected_removed, bounds_before):
    vol_before = mesh_volume(v, f)
    obj = mesh_object("SeamPart", v, f)
    tool = mesh_object("SeamCutter", cutter_v, cutter_f)
    try:
        bpy.context.view_layer.objects.active = obj
        mod = obj.modifiers.new("Seam engrave", "BOOLEAN")
        mod.operation = "DIFFERENCE"
        mod.solver = "MANIFOLD"
        mod.object = tool
        bpy.ops.object.modifier_apply(modifier=mod.name)
        after_v, after_f = mesh_arrays(obj.data)
        if has_zero_area(after_v, after_f):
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
        if not len(after_f) or has_zero_area(after_v, after_f):
            return None
        if not np.allclose(bounds_before, [after_v.min(0), after_v.max(0)], atol=0.0005, rtol=0):
            return None
        removed = vol_before - mesh_volume(after_v, after_f)
        tol = max(expected_removed * 0.08, 0.05)
        if abs(removed - expected_removed) > tol:
            return None
        if not is_single_manifold(after_v, after_f):
            return None
        return after_v, after_f, removed
    finally:
        for item in (obj, tool):
            mesh = item.data
            bpy.data.objects.remove(item, do_unlink=True)
            bpy.data.meshes.remove(mesh)


def verify_bores_clear(pid, v, f, offset, bores):
    if not bores:
        return
    wall = bvh_tree(v, f)
    for world, direction in bores:
        p = world - offset
        probe = cylinder(p, direction, RADIUS - 0.015, -0.05, DEPTH - 0.01, SEGMENTS, enclosing=True)
        assert not wall.overlap(bvh_tree(*probe)), (pid, "engraving obstructed bore", world.tolist())
        dir_v = Vector(direction.tolist())
        _, normal, _, distance = wall.ray_cast(Vector((p - 0.06 * direction).tolist()), dir_v, DEPTH + 0.1)
        assert distance is not None and abs(distance - DEPTH - 0.06) < 0.006, (pid, "bore depth altered", distance)
        assert normal.dot(dir_v) < -0.999, (pid, "bore bottom altered")


def main():
    t0 = time.monotonic()
    plan_path = WORK / "seam-plan.json"
    if not plan_path.is_file():
        return
    plan = json.loads(plan_path.read_text(encoding="utf-8"))
    if not plan.get("parts"):
        return

    depth = float(plan.get("depth_mm", ENGRAVE_DEPTH))
    labels_path = WORK / "labels.json"
    rows = json.loads(labels_path.read_text(encoding="utf-8"))
    by_id = {r["id"]: r for r in rows}

    # Load drilled dowel bores for final post-engraving clearance assertion.
    part_bores = defaultdict(list)
    pin_results_path = WORK / "pin-results.json"
    if pin_results_path.is_file():
        pin_results = json.loads(pin_results_path.read_text(encoding="utf-8"))
        for contact in pin_results.get("contacts", []):
            outward = np.zeros(3, dtype=float)
            outward[contact["axis"]] = float(contact["sign_a"])
            dirs = {contact["a"]: -outward, contact["b"]: outward}
            for hole in contact.get("holes", []):
                c = np.array(hole["center"], dtype=float)
                for pid, direction in dirs.items():
                    part_bores[pid].append((c, direction))

    factory = GlyphFactory(os.environ.get("LABEL_FONT"))
    engraved_parts = 0
    total_pairs = 0
    total_self_only = 0
    total_models = 0

    for pid_str, part_plan in plan["parts"].items():
        pid = int(pid_str)
        row = by_id[pid]
        with np.load(WORK / f"{pid:03d}.npz") as npz:
            v, f, anchor = (npz[k] for k in ("vertices", "triangles", "anchor"))
        offset = anchor - np.array(row["shift"], dtype=float)
        bounds_before = np.array([v.min(0), v.max(0)], dtype=float)

        placed_marks = []
        skipped_seams = []

        def try_candidates(cand_list):
            nonlocal v, f
            part_tree = bvh_tree(v, f)
            for cand in cand_list:
                pts2d, tris = factory.compose(pid, cand)
                fill_area = float(cross2(pts2d[tris[:, 1]] - pts2d[tris[:, 0]],
                                         pts2d[tris[:, 2]] - pts2d[tris[:, 0]]).sum() / 2.0)
                center_local = np.array(cand["center"], dtype=float) - offset
                normal = np.array(cand["normal"], dtype=float)
                right = np.array(cand["right"], dtype=float)
                up = np.array(cand["up"], dtype=float)
                surface, cutter_v, cutter_f = build_cutter(pts2d, tris, center_local, normal, right, up, depth)
                if not verify_surface_and_backing(surface, normal, part_tree, depth):
                    continue
                res = apply_engrave(v, f, cutter_v, cutter_f, fill_area * depth, bounds_before)
                if res is not None:
                    v, f, removed = res
                    return cand, removed
            return None, 0.0

        # 1. Engrave every effective seam contact with big self-ID + small peer-ID.
        for sp in part_plan.get("seams", []):
            cands = sp.get("candidates", [])
            if not cands:
                skipped_seams.append(dict(
                    peer=sp["peer"], axis=sp["axis"], cut=sp["cut"], sign=sp["sign"],
                    area=sp["area"], reason="insufficient_seam_space",
                ))
                continue
            chosen, removed = try_candidates(cands)
            if chosen is not None:
                total_pairs += 1
                placed_marks.append(dict(
                    kind="pair",
                    peer=sp["peer"],
                    axis=sp["axis"],
                    cut=sp["cut"],
                    sign=sp["sign"],
                    area=sp["area"],
                    self_height=chosen["self_height"],
                    peer_height=chosen["peer_height"],
                    layout=chosen["layout"],
                    rotated=chosen["rotated"],
                    zone=chosen["zone"],
                    depth_mm=depth,
                    center=chosen["center"],
                    normal=chosen["normal"],
                    removed_volume_mm3=round(float(removed), 3),
                ))
            else:
                skipped_seams.append(dict(
                    peer=sp["peer"], axis=sp["axis"], cut=sp["cut"], sign=sp["sign"],
                    area=sp["area"], reason="3d_clearance_or_boolean",
                ))

        # 2. Fallback: if zero pairs fit on any seam of this part, place a single large self-ID.
        if not placed_marks and part_plan.get("self_only"):
            for sp in part_plan["self_only"]:
                chosen, removed = try_candidates(sp.get("candidates", []))
                if chosen is not None:
                    total_self_only += 1
                    placed_marks.append(dict(
                        kind="self_only",
                        peer=sp["peer"],
                        axis=sp["axis"],
                        cut=sp["cut"],
                        sign=sp["sign"],
                        area=sp["area"],
                        self_height=chosen["self_height"],
                        peer_height=0.0,
                        layout="single",
                        rotated=chosen["rotated"],
                        zone=chosen["zone"],
                        depth_mm=depth,
                        center=chosen["center"],
                        normal=chosen["normal"],
                        removed_volume_mm3=round(float(removed), 3),
                    ))
                    break

        # 3. Optional model code on the single widest available seam face.
        model_plan = part_plan.get("model_mark")
        if model_plan and not row.get("model_mark"):
            chosen, removed = try_candidates(model_plan.get("candidates", []))
            if chosen is not None:
                total_models += 1
                row["model_mark"] = dict(
                    text=chosen["text"],
                    mode="seam_engrave",
                    height=chosen["height"],
                    depth_mm=depth,
                    rotated=chosen["rotated"],
                    axis=model_plan["axis"],
                    cut=model_plan["cut"],
                    sign=model_plan["sign"],
                    peer=model_plan["peer"],
                    center=chosen["center"],
                    normal=chosen["normal"],
                    removed_volume_mm3=round(float(removed), 3),
                )

        if placed_marks or (row.get("model_mark") and row["model_mark"].get("mode") == "seam_engrave"):
            verify_bores_clear(pid, v, f, offset, part_bores[pid])
            np.savez_compressed(WORK / f"{pid:03d}.npz", vertices=v, triangles=f, anchor=anchor)
            row["new_faces"] = len(f)

        row["seam_marks"] = placed_marks
        row["skipped_seam_marks"] = skipped_seams
        if placed_marks:
            engraved_parts += 1
            first = placed_marks[0]
            row["label_mode"] = "seam_engrave"
            row.pop("unplaced_reason", None)
            row["label_height"] = max(m["self_height"] for m in placed_marks)
            row["label_depth_mm"] = depth
            row["label_normal"] = first["normal"]
            row["label_center"] = first["center"]
            row["label_volume_mm3"] = round(-sum(m["removed_volume_mm3"] for m in placed_marks), 3)

        print(
            f"{pid:03d} seam_engrave {len(placed_marks)}/{len(part_plan.get('seams', []))} "
            f"(skip {len(skipped_seams)})"
            + (f" + model {row['model_mark']['text']}@{row['model_mark']['height']:g}mm"
               if row.get("model_mark") and row["model_mark"].get("mode") == "seam_engrave" else "")
            + f" ({time.monotonic() - t0:.1f}s)",
            flush=True,
        )

    labels_path.write_text(json.dumps(rows, ensure_ascii=False, indent=2), encoding="utf-8")
    print(
        f"Seam-engraved {engraved_parts}/{len(plan['parts'])} parts: "
        f"{total_pairs} pairs, {total_self_only} self-only fallbacks, {total_models} model marks "
        f"({time.monotonic() - t0:.1f}s)",
        flush=True,
    )


if __name__ == "__main__":
    main()
