"""Plan 2D safe zones and candidate placements for recessed seam-face numbering."""

from collections import defaultdict
import json
import math
import os
from pathlib import Path

import numpy as np
from PIL import ImageFont
import shapely
from shapely.geometry import LineString, Point, Polygon, box

from pin_geometry import DEPTH, DIAMETER

WORK = Path(os.environ["LABEL_WORK"])
ENGRAVE_DEPTH = 0.8
EXTERIOR_MARGIN = 5.0
INTERNAL_MARGIN_STRICT = 5.0
INTERNAL_MARGIN_RELAXED = 2.0
SAME_FACE_BORE_CLEARANCE = 3.5
CROSS_BORE_CLEARANCE = 1.5
BACKING_WALL = 1.5
MODEL_MARK_GAP = 4.0
BOX_PAD = 0.4

# (self_height, peer_height, stacked_v_gap, side_h_gap)
PAIR_TIERS = (
    (15.0, 8.5, 4.5, 4.0),
    (12.0, 7.0, 3.5, 3.2),
    (10.0, 6.0, 3.0, 2.8),
    (8.5, 5.0, 2.5, 2.4),
    (7.5, 4.5, 2.0, 2.0),
)
SELF_ONLY_HEIGHTS = (14.0, 12.0, 10.0, 8.0, 6.5)
MODEL_HEIGHTS = (10.0, 8.5, 7.0)


def load_font(font_path):
    if font_path and Path(font_path).is_file():
        return ImageFont.truetype(str(font_path), 400)
    return None


def text_aspect(text, pil_font):
    if pil_font is not None:
        x0, y0, x1, y1 = pil_font.getbbox(text)
        return max(1, x1 - x0) / max(1, y1 - y0)
    return 0.62 * len(text)


def polygons_from_rings(rings_list):
    polys = [Polygon(ext, ints) for ext, *ints in rings_list if len(ext) >= 3]
    if not polys:
        return Polygon()
    merged = shapely.union_all(polys)
    if not merged.is_valid:
        merged = shapely.make_valid(merged)
    return merged


def seam_basis(axis, sign, print_z_idx):
    """Return right-handed (right, up, normal, is_horizontal) viewing cut from outside."""
    n = np.zeros(3, dtype=float)
    n[axis] = float(sign)
    if axis != print_z_idx:
        up = np.zeros(3, dtype=float)
        up[print_z_idx] = 1.0
        is_horizontal = False
    else:
        up_ax = 1 if axis != 1 else 2
        up = np.zeros(3, dtype=float)
        up[up_ax] = 1.0
        is_horizontal = True
    right = np.cross(up, n)
    right /= np.linalg.norm(right)
    return right, up, n, is_horizontal


def rotated_basis(right, up):
    """Rotate text 90 deg CCW in the cut plane while keeping right x up == normal."""
    return up.copy(), -right.copy()


def block_size_pair(self_aspect, peer_aspect, tier, layout):
    big_h, small_h, v_gap, h_gap = tier
    big_w = self_aspect * big_h
    small_w = peer_aspect * small_h
    if layout == "stacked":
        return max(big_w, small_w), big_h + v_gap + small_h, v_gap
    return big_w + h_gap + small_w, big_h, h_gap


def bore_exclusions_for_seam(pid, axis, cut, sign, part_bores):
    """Build 2D exclusion geometry on plane (axis=cut) for same-face and cross-face bores."""
    tangents = [i for i in range(3) if i != axis]
    exclusions = []
    same_r = DIAMETER / 2.0 + SAME_FACE_BORE_CLEARANCE
    cross_r = DIAMETER / 2.0 + CROSS_BORE_CLEARANCE
    pocket_lo = min(cut, cut - sign * (ENGRAVE_DEPTH + BACKING_WALL))
    pocket_hi = max(cut, cut - sign * (ENGRAVE_DEPTH + BACKING_WALL))

    for bore_axis, bore_cut, center, direction in part_bores:
        if bore_axis == axis and abs(bore_cut - cut) < 0.05:
            exclusions.append(Point(center[tangents]).buffer(same_r, quad_segs=32))
        elif bore_axis != axis:
            # Cross-plane bore runs parallel to this cut plane at coordinate center[axis].
            c_ax = center[axis]
            if c_ax + cross_r >= pocket_lo and c_ax - cross_r <= pocket_hi:
                p0 = center[tangents]
                p1 = (center + direction * DEPTH)[tangents]
                exclusions.append(LineString([p0, p1]).buffer(cross_r, quad_segs=16))

    if not exclusions:
        return Polygon()
    merged = shapely.union_all(exclusions)
    if not merged.is_valid:
        merged = shapely.make_valid(merged)
    return merged


def build_safe_zones(contact_poly, slice_poly, bore_union):
    exterior_safe = slice_poly.buffer(-EXTERIOR_MARGIN, quad_segs=24)
    if exterior_safe.is_empty:
        return Polygon(), Polygon()
    strict = contact_poly.buffer(-INTERNAL_MARGIN_STRICT, quad_segs=24).intersection(exterior_safe)
    relaxed = contact_poly.buffer(-INTERNAL_MARGIN_RELAXED, quad_segs=24).intersection(exterior_safe)
    if not bore_union.is_empty:
        strict = strict.difference(bore_union)
        relaxed = relaxed.difference(bore_union)
    return strict, relaxed


def box_half_extents(width, height, right_2d, up_2d, pad=BOX_PAD):
    hx = (abs(right_2d[0]) * width + abs(up_2d[0]) * height) / 2.0 + pad
    hy = (abs(right_2d[1]) * width + abs(up_2d[1]) * height) / 2.0 + pad
    return hx, hy


def find_box_placements(safe_zone, hx, hy, target_center, max_candidates=6):
    """Find best centered positions where axis-aligned box(cx, cy, hx, hy) fits inside safe_zone."""
    if safe_zone.is_empty:
        return []
    parts = [g for g in shapely.get_parts(safe_zone) if g.geom_type == "Polygon" and g.area >= 4 * hx * hy]
    if not parts:
        return []

    boundary = safe_zone.boundary
    candidates = []

    for poly in parts:
        x0, y0, x1, y1 = poly.bounds
        if (x1 - x0) < 2 * hx - 1e-6 or (y1 - y0) < 2 * hy - 1e-6:
            continue
        ax0, ax1 = x0 + hx, x1 - hx
        ay0, ay1 = y0 + hy, y1 - hy
        span_x, span_y = max(0.0, ax1 - ax0), max(0.0, ay1 - ay0)
        nx = 1 if span_x < 1e-4 else min(24, max(7, int(math.ceil(span_x / 2.5)) + 1))
        ny = 1 if span_y < 1e-4 else min(24, max(7, int(math.ceil(span_y / 2.5)) + 1))
        xs = np.linspace(ax0, ax1, nx)
        ys = np.linspace(ay0, ay1, ny)
        gx, gy = np.meshgrid(xs, ys)
        pts = np.column_stack((gx.ravel(), gy.ravel()))

        # Also include exact midpoint and clamped representative point.
        rp = poly.representative_point()
        extra = np.array([
            [(ax0 + ax1) / 2.0, (ay0 + ay1) / 2.0],
            [np.clip(rp.x, ax0, ax1), np.clip(rp.y, ay0, ay1)],
            [np.clip(target_center[0], ax0, ax1), np.clip(target_center[1], ay0, ay1)],
        ])
        pts = np.vstack((pts, extra))

        boxes = np.array([box(cx - hx, cy - hy, cx + hx, cy + hy) for cx, cy in pts], dtype=object)
        inside = shapely.contains(poly, boxes)
        if not np.any(inside):
            continue
        valid_pts = pts[inside]
        valid_boxes = boxes[inside]
        clearances = shapely.distance(valid_boxes, boundary)
        dists = np.hypot(valid_pts[:, 0] - target_center[0], valid_pts[:, 1] - target_center[1])
        scores = np.minimum(clearances, 10.0) - 0.08 * dists

        # Refine around top 2 coarse hits for crisp centering.
        top_idx = np.argsort(-scores)[:2]
        refine_pts = []
        step_x = span_x / max(1, nx - 1) if nx > 1 else 0.0
        step_y = span_y / max(1, ny - 1) if ny > 1 else 0.0
        if step_x > 0.6 or step_y > 0.6:
            for idx in top_idx:
                bx, by = valid_pts[idx]
                rx0, rx1 = max(ax0, bx - step_x), min(ax1, bx + step_x)
                ry0, ry1 = max(ay0, by - step_y), min(ay1, by + step_y)
                rxs = np.linspace(rx0, rx1, 5) if rx1 > rx0 + 1e-4 else np.array([rx0])
                rys = np.linspace(ry0, ry1, 5) if ry1 > ry0 + 1e-4 else np.array([ry0])
                rgx, rgy = np.meshgrid(rxs, rys)
                refine_pts.append(np.column_stack((rgx.ravel(), rgy.ravel())))
        if refine_pts:
            rpts = np.vstack(refine_pts)
            rboxes = np.array([box(cx - hx, cy - hy, cx + hx, cy + hy) for cx, cy in rpts], dtype=object)
            r_in = shapely.contains(poly, rboxes)
            if np.any(r_in):
                r_valid_pts = rpts[r_in]
                r_valid_boxes = rboxes[r_in]
                r_clear = shapely.distance(r_valid_boxes, boundary)
                r_dists = np.hypot(r_valid_pts[:, 0] - target_center[0], r_valid_pts[:, 1] - target_center[1])
                r_scores = np.minimum(r_clear, 10.0) - 0.08 * r_dists
                valid_pts = np.vstack((valid_pts, r_valid_pts))
                clearances = np.concatenate((clearances, r_clear))
                scores = np.concatenate((scores, r_scores))

        order = np.argsort(-scores)
        for idx in order:
            candidates.append((float(scores[idx]), float(clearances[idx]),
                               float(valid_pts[idx, 0]), float(valid_pts[idx, 1])))

    candidates.sort(key=lambda item: -item[0])
    chosen = []
    min_sep = max(2.0, min(hx, hy) * 0.4)
    for item in candidates:
        if all(math.hypot(item[2] - c[2], item[3] - c[3]) >= min_sep for c in chosen):
            chosen.append(item)
            if len(chosen) >= max_candidates:
                break
    return chosen


def search_schedule(is_horizontal):
    """Return ordered list of (tier_index, layout, rotated)."""
    if is_horizontal:
        order = []
        for idx in range(len(PAIR_TIERS)):
            for rot in (False, True):
                for layout in ("stacked", "side"):
                    order.append((idx, layout, rot))
        return order

    # Vertical print walls: prefer upright comfortable sizes (15/12/10) before 90-deg rotation;
    # allow 90-deg rotation along narrow tall strips before dropping below 10/6.
    order = []
    for idx in (0, 1, 2):
        for layout in ("stacked", "side"):
            order.append((idx, layout, False))
    for idx in (0, 1, 2):
        for layout in ("side", "stacked"):
            order.append((idx, layout, True))
    for idx in (3, 4):
        for layout in ("stacked", "side"):
            order.append((idx, layout, False))
        for layout in ("side", "stacked"):
            order.append((idx, layout, True))
    return order


def make_candidate_entry(axis, cut, sign, uv, right, up, zone_name, clearance, **extra):
    tangents = [i for i in range(3) if i != axis]
    center = [0.0, 0.0, 0.0]
    center[axis] = float(cut)
    center[tangents[0]] = float(uv[0])
    center[tangents[1]] = float(uv[1])
    entry = dict(
        center=center,
        uv=[float(uv[0]), float(uv[1])],
        right=right.tolist(),
        up=up.tolist(),
        normal=[float(sign if i == axis else 0.0) for i in range(3)],
        zone=zone_name,
        clearance_mm=round(float(clearance), 3),
    )
    entry.update(extra)
    return entry


def plan_seam_pair(pid, peer, seam, safe_strict, safe_relaxed, right0, up0, is_horizontal,
                   self_aspect, peer_aspect):
    tangents = [i for i in range(3) if i != seam["axis"]]
    contact_poly = polygons_from_rings(seam["rings"])
    centroid = contact_poly.centroid
    target_center = (float(centroid.x), float(centroid.y))
    right90, up90 = rotated_basis(right0, up0)

    candidates = []
    matched_tiers = 0
    for tier_idx, layout, rot in search_schedule(is_horizontal):
        tier = PAIR_TIERS[tier_idx]
        right, up = (right90, up90) if rot else (right0, up0)
        r2, u2 = right[tangents], up[tangents]
        width, height, gap = block_size_pair(self_aspect, peer_aspect, tier, layout)
        hx, hy = box_half_extents(width, height, r2, u2)

        tier_hits = []
        for zone_name, zone_poly in (("strict", safe_strict), ("relaxed", safe_relaxed)):
            hits = find_box_placements(zone_poly, hx, hy, target_center, max_candidates=4)
            if hits:
                for _, clearance, cx, cy in hits:
                    tier_hits.append(make_candidate_entry(
                        seam["axis"], seam["cut"], seam["sign"], (cx, cy), right, up,
                        zone_name, clearance,
                        kind="pair", peer=peer, self_height=tier[0], peer_height=tier[1],
                        gap=gap, layout=layout, rotated=rot, width=width, height=height,
                        box_hx=hx, box_hy=hy,
                    ))
                break
        if tier_hits:
            candidates.extend(tier_hits)
            matched_tiers += 1
            if matched_tiers >= 2:
                break
    return candidates


def plan_self_only(pid, seam, safe_strict, safe_relaxed, right0, up0, is_horizontal, self_aspect):
    tangents = [i for i in range(3) if i != seam["axis"]]
    contact_poly = polygons_from_rings(seam["rings"])
    centroid = contact_poly.centroid
    target_center = (float(centroid.x), float(centroid.y))
    right90, up90 = rotated_basis(right0, up0)

    candidates = []
    for h in SELF_ONLY_HEIGHTS:
        w = self_aspect * h
        for rot in (False, True):
            right, up = (right90, up90) if rot else (right0, up0)
            r2, u2 = right[tangents], up[tangents]
            hx, hy = box_half_extents(w, h, r2, u2)
            for zone_name, zone_poly in (("strict", safe_strict), ("relaxed", safe_relaxed)):
                hits = find_box_placements(zone_poly, hx, hy, target_center, max_candidates=4)
                if hits:
                    for _, clearance, cx, cy in hits:
                        candidates.append(make_candidate_entry(
                            seam["axis"], seam["cut"], seam["sign"], (cx, cy), right, up,
                            zone_name, clearance,
                            kind="self_only", peer=seam["peer"], self_height=h, peer_height=0.0,
                            gap=0.0, layout="single", rotated=rot, width=w, height=h,
                            box_hx=hx, box_hy=hy,
                        ))
                    return candidates
    return candidates


def plan_model_mark(model_name, seam_records, pil_font):
    """Plan model code engraving on the single most spacious seam face of a part."""
    aspect = text_aspect(model_name, pil_font)
    # Sort seams by largest remaining safe area after subtracting primary planned seam mark.
    ranked = []
    for rec in seam_records:
        safe_strict = rec["safe_strict"]
        safe_relaxed = rec["safe_relaxed"]
        if rec["pair_candidates"]:
            top = rec["pair_candidates"][0]
            cx, cy = top["uv"]
            excl = box(cx - top["box_hx"] - MODEL_MARK_GAP, cy - top["box_hy"] - MODEL_MARK_GAP,
                       cx + top["box_hx"] + MODEL_MARK_GAP, cy + top["box_hy"] + MODEL_MARK_GAP)
            safe_strict = safe_strict.difference(excl)
            safe_relaxed = safe_relaxed.difference(excl)
        area_key = (safe_strict.area, safe_relaxed.area, rec["seam"]["area"])
        ranked.append((area_key, rec, safe_strict, safe_relaxed))
    ranked.sort(key=lambda item: item[0], reverse=True)

    for _, rec, rem_strict, rem_relaxed in ranked:
        seam = rec["seam"]
        tangents = [i for i in range(3) if i != seam["axis"]]
        right0, up0 = rec["right0"], rec["up0"]
        right90, up90 = rotated_basis(right0, up0)
        contact_poly = polygons_from_rings(seam["rings"])
        centroid = contact_poly.centroid
        target_center = (float(centroid.x), float(centroid.y))
        for h in MODEL_HEIGHTS:
            w = aspect * h
            for rot in (False, True):
                right, up = (right90, up90) if rot else (right0, up0)
                r2, u2 = right[tangents], up[tangents]
                hx, hy = box_half_extents(w, h, r2, u2)
                for zone_name, zone_poly in (("strict", rem_strict), ("relaxed", rem_relaxed)):
                    hits = find_box_placements(zone_poly, hx, hy, target_center, max_candidates=4)
                    if hits:
                        return dict(
                            axis=seam["axis"], cut=seam["cut"], sign=seam["sign"], peer=seam["peer"],
                            area=seam["area"],
                            candidates=[
                                make_candidate_entry(
                                    seam["axis"], seam["cut"], seam["sign"], (cx, cy), right, up,
                                    zone_name, clearance,
                                    kind="model", text=model_name, height=h, width=w,
                                    rotated=rot, box_hx=hx, box_hy=hy,
                                )
                                for _, clearance, cx, cy in hits
                            ],
                        )
    return None


def main():
    labels = json.loads((WORK / "labels.json").read_text(encoding="utf-8"))
    unplaced = [r for r in labels if r.get("label_mode") == "unplaced"]
    if not unplaced:
        (WORK / "seam-plan.json").write_text(json.dumps({"parts": {}}, indent=2), encoding="utf-8")
        print("Seam engraving skipped: all parts already have inner-wall labels", flush=True)
        return

    seam_geom = json.loads((WORK / "seam-geometry.json").read_text(encoding="utf-8"))
    slices = {key: polygons_from_rings(rings) for key, rings in seam_geom["slices"].items()}
    by_part_seams = defaultdict(list)
    for edge in seam_geom["contacts"]:
        for here, there, sgn in ((edge["a"], edge["b"], edge["sign_a"]),
                                 (edge["b"], edge["a"], -edge["sign_a"])):
            by_part_seams[here].append(dict(edge, peer=there, sign=sgn))

    # Load drilled dowel bores if wood dowels are enabled.
    part_bores = defaultdict(list)
    pin_results_path = WORK / "pin-results.json"
    if pin_results_path.is_file():
        pin_results = json.loads(pin_results_path.read_text(encoding="utf-8"))
        for contact in pin_results.get("contacts", []):
            axis = contact["axis"]
            cut = contact["cut"]
            outward = np.zeros(3, dtype=float)
            outward[axis] = float(contact["sign_a"])
            dirs = {contact["a"]: -outward, contact["b"]: outward}
            for hole in contact.get("holes", []):
                c = np.array(hole["center"], dtype=float)
                for pid, direction in dirs.items():
                    part_bores[pid].append((axis, cut, c, direction))

    pil_font = load_font(os.environ.get("LABEL_FONT"))
    model_name = os.environ.get("LABEL_MODEL_NAME", "").strip()
    aspect_cache = {}

    def aspect_of(text):
        if text not in aspect_cache:
            aspect_cache[text] = text_aspect(text, pil_font)
        return aspect_cache[text]

    plan = {"depth_mm": ENGRAVE_DEPTH, "exterior_margin_mm": EXTERIOR_MARGIN, "parts": {}}
    total_pairs, total_skipped = 0, 0

    for row in unplaced:
        pid = row["id"]
        print_z_idx = "XYZ".index(row["axis_z"])
        seams = sorted(by_part_seams[pid], key=lambda s: -s["area"])
        self_asp = aspect_of(f"{pid:03d}")

        seam_records = []
        seam_plans = []
        for seam in seams:
            axis, cut, sign = seam["axis"], seam["cut"], seam["sign"]
            slice_key = seam.get("slice_key") or f"{axis}:{round(cut, 2):.2f}"
            contact_poly = polygons_from_rings(seam["rings"])
            slice_poly = slices.get(slice_key, contact_poly)
            bore_union = bore_exclusions_for_seam(pid, axis, cut, sign, part_bores[pid])
            safe_strict, safe_relaxed = build_safe_zones(contact_poly, slice_poly, bore_union)
            right0, up0, _, is_horizontal = seam_basis(axis, sign, print_z_idx)
            peer_asp = aspect_of(f"{seam['peer']:03d}")

            pair_cands = plan_seam_pair(
                pid, seam["peer"], seam, safe_strict, safe_relaxed,
                right0, up0, is_horizontal, self_asp, peer_asp,
            )
            seam_records.append(dict(
                seam=seam, safe_strict=safe_strict, safe_relaxed=safe_relaxed,
                right0=right0, up0=up0, is_horizontal=is_horizontal,
                pair_candidates=pair_cands,
            ))
            seam_plans.append(dict(
                peer=seam["peer"], axis=axis, cut=cut, sign=sign, area=seam["area"],
                candidates=pair_cands,
            ))
            if pair_cands:
                total_pairs += 1
            else:
                total_skipped += 1

        # Fallback: if no seam on this part fits a pair, try engraving a single large self-ID
        # on the widest available seam face.
        self_only_plan = []
        if not any(sp["candidates"] for sp in seam_plans):
            for rec in seam_records:
                cands = plan_self_only(
                    pid, rec["seam"], rec["safe_strict"], rec["safe_relaxed"],
                    rec["right0"], rec["up0"], rec["is_horizontal"], self_asp,
                )
                if cands:
                    self_only_plan.append(dict(
                        peer=rec["seam"]["peer"], axis=rec["seam"]["axis"],
                        cut=rec["seam"]["cut"], sign=rec["seam"]["sign"],
                        area=rec["seam"]["area"], candidates=cands,
                    ))
                    break

        model_plan = None
        if model_name and not row.get("model_mark"):
            model_plan = plan_model_mark(model_name, seam_records, pil_font)

        plan["parts"][str(pid)] = dict(
            seams=seam_plans,
            self_only=self_only_plan,
            model_mark=model_plan,
        )

    (WORK / "seam-plan.json").write_text(json.dumps(plan, indent=2), encoding="utf-8")
    print(f"Planned seam engravings for {len(unplaced)} parts: {total_pairs} seam pairs, {total_skipped} tight seams skipped", flush=True)


if __name__ == "__main__":
    main()
