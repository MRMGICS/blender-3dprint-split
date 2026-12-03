"""Emboss an optional short ASCII/pinyin model code onto each part's inner wall."""

import json
import os
from pathlib import Path
import sys
import time

from mathutils import Vector
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from assembly_labels import (
    indexed,
    mesh_volume,
    meta,
    planar_glyph,
    raw,
    recover,
    search,
    set_mesh,
    stamp_geometry,
    t0,
    target,
    tree,
    plan,
    cross2,
)


def main():
    model_name = os.environ.get("LABEL_MODEL_NAME", "").strip()
    if not model_name:
        return
    work = Path(os.environ["LABEL_WORK"])
    parts = json.loads((work / "labels.json").read_text(encoding="utf-8"))
    machine_boxes = {
        m["name"]: m["xyz"]
        for m in meta.get("machines", [{"name": "A1", "xyz": [250, 250, 220]}, {"name": "P2S", "xyz": [250, 250, 245]}])
    }
    glyph = planar_glyph(model_name)
    heights = (10.0, 8.5, 7.0)
    stamps = {}
    for h in heights:
        pts, tri = stamp_geometry(glyph, h, False)
        area = cross2(pts[tri[:, 1]] - pts[tri[:, 0]], pts[tri[:, 2]] - pts[tri[:, 0]]).sum() / 2
        radius = float(np.max(np.linalg.norm(pts, axis=1)))
        stamps[h] = (pts, tri, area * 0.75, radius)

    offset = 0
    placed = 0
    for row in parts:
        pid = row["id"]
        seg = raw["v"][offset : offset + row["faces"]]
        offset += row["faces"]

        with np.load(work / f"{pid:03d}.npz") as mesh:
            v, f, anchor = (mesh[k] for k in ("vertices", "triangles", "anchor"))
        rebased = Vector(anchor - np.array(row["shift"]))
        axis_z = "XYZ".index(row["axis_z"])
        limit = np.sort(machine_boxes[row["machine"]])
        own_volume = mesh_volume(v, f)

        # Sample candidate spots on the original cut part's inner-wall faces.
        src_v, src_f = indexed((seg.astype(float) - anchor).astype(np.float32))
        src_tris = src_v[src_f].astype(float)
        points = src_tris.mean(axis=1)
        normal_vec = np.cross(src_tris[:, 1] - src_tris[:, 0], src_tris[:, 2] - src_tris[:, 0])
        areas = np.linalg.norm(normal_vec, axis=1)
        normals = normal_vec / np.maximum(areas[:, None], 1e-12)
        pool = search(points, normals, areas, rebased)

        self_center = Vector(np.array(row["label_center"]) - np.array(rebased)) if row.get("label_center") else None
        occupied = []
        if self_center is not None:
            occupied.append((self_center, max(12.0, float(row.get("label_height", 14)) * 1.5)))
        for mark in row.get("adjacent_marks", []):
            occupied.append((Vector(mark["center"]) - rebased, max(8.0, float(mark.get("height", 8)) * 1.6)))

        if self_center is not None:
            pool = sorted(pool, key=lambda item: (item[0] - self_center).length)

        base_tree = tree(v, f)
        set_mesh(target, v, f.tolist())
        chosen = None
        for h in heights:
            pts, tri, expect, stamp_r = stamps[h]
            clear_pool = [
                cand for cand in pool
                if all((cand[0] - occ_c).length >= occ_r + stamp_r + 3.0 for occ_c, occ_r in occupied)
            ]
            if not clear_pool:
                continue
            candidates = plan(clear_pool, pts, "inner", False, 6.0, 2.0, base_tree, rebased, axis_z, max_results=12)
            if self_center is not None and len(candidates) > 1:
                candidates = sorted(candidates, key=lambda rec: rec[0] + 0.008 * (rec[1] - self_center).length)
            for plane in candidates:
                result = recover(v, tri, pts, plane, "inner", base_tree, rebased, limit)
                if result is None:
                    continue
                v_out, f_out, c, n = result
                delta = mesh_volume(v_out, f_out) - own_volume
                if abs(delta - expect) > abs(expect) * 0.27 + 0.025:
                    continue
                chosen = (v_out, f_out, c, n, h, delta)
                break
            if chosen is not None:
                break

        if chosen is None:
            row["model_mark"] = None
            print(f"{pid:03d}: model mark {model_name} skipped (insufficient inner space)", flush=True)
            continue

        v_out, f_out, c, n, h, delta = chosen
        placed += 1
        np.savez(work / f"{pid:03d}.npz", vertices=v_out, triangles=f_out, anchor=anchor)
        row["new_faces"] = len(f_out)
        row["model_mark"] = dict(
            text=model_name,
            height=h,
            center=(c + np.array(rebased)).tolist(),
            normal=n.tolist(),
            added=delta,
        )
        print(f"{pid:03d} model {model_name} {h:g}mm dV {delta:.3f}; {time.monotonic()-t0:.1f}s", flush=True)

    (work / "labels.json").write_text(json.dumps(parts, indent=2), encoding="utf-8")
    print(f"{placed}/{len(parts)} parts stamped with model mark {model_name} ({time.monotonic()-t0:.1f}s)", flush=True)


if __name__ == "__main__":
    main()
