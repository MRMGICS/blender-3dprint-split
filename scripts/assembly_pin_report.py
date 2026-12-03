"""Draw and describe the bores that were machined into the numbered 3MF."""

from collections import Counter
import json
import math
import os
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from pin_geometry import (DEPTH, DIAMETER, DOWEL_DIAMETER, DOWEL_LENGTH,
                          MIN_WALL, PREFERRED_WALL)

WORK = Path(os.environ["LABEL_WORK"])
MODEL_NAME = os.environ.get("LABEL_MODEL_NAME", "").strip()
REASONS = {
    "mouth": "有效接触带放不下孔口和保留边",
    "depth": f"{DEPTH:g} mm 孔道内的壳体余料不足",
    "conflict": "避开其他接缝孔道后，可用孔位不足",
    "spacing": "可用区内放不下满足最小中心距的双销",
}


def ids(parts):
    return "、".join(f"{p:03d}" for p in parts)


def name(seam):
    return f"{seam['a']:03d}–{seam['b']:03d}"


def separation(seam):
    points = [hole["center"] for hole in seam["holes"]]
    return float(np.linalg.norm(np.subtract(*points))) if len(points) == 2 else None


def _fleet_lines():
    report_path = os.environ.get("LABEL_REPORT")
    if not report_path or not Path(report_path).is_file():
        return []
    doc = json.loads(Path(report_path).read_text(encoding="utf-8"))
    machines = doc.get("machines", [])
    parts = doc.get("parts", [])
    if not machines or not parts:
        return []
    fleet_desc = "、".join(
        f"{m['name']}（{'×'.join(f'{v:g}' for v in m['xyz'])} mm）"
        + (f"× {m['count']} 台" if m.get("count") else "")
        for m in machines
    )
    lines = ["## 机型配额与派单建议", "", f"- 配置机群：{fleet_desc}。"]
    primary = machines[0]
    secondary = machines[1] if len(machines) > 1 else None
    p_parts = [p["id"] for p in parts if p["machine"] == primary["name"]]
    s_parts = [p["id"] for p in parts if secondary and p["machine"] == secondary["name"]]
    if secondary:
        lines.append(
            f"- 切分原则：优先按 {primary['name']}（{primary['xyz'][2]:g} mm 限高）切分；"
            f"少数再切会导致碎块过小的整块留给 {secondary['name']}（{secondary['xyz'][2]:g} mm 限高）。"
        )
        s_list = ids(s_parts) if s_parts else "无"
        lines.append(f"- {secondary['name']} 专属块（必发往 {secondary['name']}，共 {len(s_parts)} 块）：{s_list}。")
        lines.append(f"- {primary['name']} 兼容块（{primary['name']} 与 {secondary['name']} 均可打印，共 {len(p_parts)} 块）。")
        c1, c2 = primary.get("count"), secondary.get("count")
        if c1 and c2:
            target_p = min(len(p_parts), round(len(parts) * c1 / (c1 + c2)))
            overflow = len(p_parts) - target_p
            lines.append(
                f"- 按 {c1}:{c2} 机台比例建议派单：{primary['name']} 打印 {target_p} 块兼容块，"
                f"{secondary['name']} 打印 {len(s_parts) + overflow} 块（含 {len(s_parts)} 块专属块 + {overflow} 块兼容块分流）。"
            )
    else:
        lines.append(f"- 全模共 {len(parts)} 块，均按 {primary['name']} 打印。")
    lines.append("")
    return lines


def report(data):
    seams = data["contacts"]
    count = Counter(len(c["holes"]) for c in seams)
    n = 2 * count[2] + count[1]
    if DOWEL_DIAMETER is not None and DOWEL_LENGTH is not None:
        bore_line = (
            f"使用 Ø{DOWEL_DIAMETER:g} × {DOWEL_LENGTH:g} mm 木销。两侧的共轴盲孔均为 "
            f"Ø{DIAMETER:g} × {DEPTH:g} mm，合拢后两侧合计留 {2*DEPTH-DOWEL_LENGTH:g} mm 轴向余量。"
        )
    else:
        bore_line = (
            f"两侧的共轴盲孔均为 Ø{DIAMETER:g} × {DEPTH:g} mm"
            f"（双侧总孔深 {2*DEPTH:g} mm，请按实配木销预留轴向余量）。"
        )
    unplaced_note = []
    model_note = []
    labels_path = WORK / "labels.json"
    if labels_path.is_file():
        label_rows = json.loads(labels_path.read_text(encoding="utf-8"))
        unplaced = [f"{r['id']:03d}" for r in label_rows if r.get("label_mode") == "unplaced"]
        if unplaced:
            unplaced_note = [f"以下零件因实心或内壁过窄未铸入实体本件号（请打印后人工贴标）：{'、'.join(unplaced)}。", ""]
        if MODEL_NAME and any("model_mark" in r for r in label_rows):
            stamped = [r for r in label_rows if r.get("model_mark")]
            skipped = [f"{r['id']:03d}" for r in label_rows if not r.get("model_mark")]
            line = f"内壁模型代号 `{MODEL_NAME}` 已铸入 {len(stamped)}/{len(label_rows)} 件"
            if skipped:
                line += f"（以下实心/窄壁零件已跳过：{'、'.join(skipped)}）"
            model_note = [line + "。", ""]
    heading = f"# 木销孔验收与装配｜{MODEL_NAME}" if MODEL_NAME else "# 木销孔验收与装配"
    text = [
        heading, "",
        bore_line, "",
        f"双销优先在接缝长向的 1/3、2/3 处布置，中心距至少 {data['spacing']:g} mm。"
        f"孔侧和孔底优先保留 {PREFERRED_WALL:g} mm 余料，允许局部自动使用至少 {MIN_WALL:g} mm 的余料。", "",
        f"共 {len(seams)} 条实际接缝。双销 {count[2]} 条、单销 {count[1]} 条、无销 {count[0]} 条，"
        f"需要 {n} 根木销。", "",
        *unplaced_note,
        *model_note,
        *_fleet_lines(),
        "## 按接缝核对", "",
        "坐标为分块报告的装配坐标，单位 mm。两件共用相同的孔口中心。", "",
        "| 相邻零件 | 法向轴 | 木销数 | 中心 (X, Y, Z) | 中心距或减孔原因 | 孔侧及孔底核验余料 mm |",
        "|---|:---:|---:|---|---|---|",
    ]
    for seam in seams:
        holes = seam["holes"]
        centers = " / ".join("(" + ", ".join(f"{p:.2f}" for p in h["center"]) + ")" for h in holes) or "—"
        walls = " / ".join(f"{h['wall_mm']:g}" for h in holes) or "—"
        span = separation(seam)
        status = f"{span:.2f} mm" if span is not None else REASONS[seam["status"]]
        text.append(f"| {name(seam)} | {'XYZ'[seam['axis']]} | {len(holes)} | {centers} | {status} | {walls} |")
    text.extend(["", "## 分组装配顺序", "",
                 "先完成小组，再按顺序将移动侧沿所示方向平推到固定侧。"
                 "无销段先临时固定对齐。实际打印后先干装确认孔口、同步插入和贴缝，再做玻璃钢硬化。", "",
                 "| 步骤 | 固定侧 | 移动侧 | 推入方向 | 同时入孔的木销 |", "|---:|---|---|:---:|---:|"])
    for i, step in enumerate(data["steps"], 1):
        text.append(f"| {i} | {ids(step['fixed'])} | {ids(step['moving'])} | −{'XYZ'[step['axis']]} | {step['pins']} |")
    for group in data["unresolved"]:
        text.extend(["", f"零件 {ids(group)} 未找到已验证的直线合拢顺序。开印前检查多方向接口、"
                          "销钉避让与减孔方案。"])
    text.extend(["", "以上为模型几何验收。实际打印配合与支撑情况以切片、试装为准。", ""])
    (WORK / "pin-report.md").write_text("\n".join(text), encoding="utf-8")


def diagram(data):
    seams = data["contacts"]
    count = Counter(len(c["holes"]) for c in seams)
    font_path = Path(os.environ.get("WINDIR", "C:/Windows")) / "Fonts" / "msyh.ttc"
    font = lambda size: ImageFont.truetype(str(font_path), size) if font_path.is_file() else ImageFont.load_default(size=size)
    cols, rows_per_page, cw, ch, margin, head = 4, 8, 300, 197, 24, 108
    per_page = cols * rows_per_page
    pages = [seams[i:i + per_page] for i in range(0, max(1, len(seams)), per_page)]
    total_pages = len(pages)
    width = cols * cw + margin * 2
    for page_idx, page_seams in enumerate(pages, 1):
        num_rows = max(1, math.ceil(len(page_seams) / cols))
        image = Image.new("RGB", (width, num_rows * ch + head + margin), "#f1f5f5")
        draw = ImageDraw.Draw(image)
        base_title = f"木销孔位图｜{MODEL_NAME}" if MODEL_NAME else "木销孔位图"
        title = base_title if total_pages == 1 else f"{base_title}（第 {page_idx}/{total_pages} 页）"
        draw.text((margin, 18), title, font=font(32), fill="#182633")
        subtitle = (f"共 {len(seams)} 条接缝  /  双销 {count[2]}、单销 {count[1]}、无销 {count[0]}"
                    f"  /  孔径 Ø{DIAMETER:g} × 深 {DEPTH:g} mm  /  最小中心距 {data['spacing']:g} mm")
        draw.text((margin, 69), subtitle, font=font(17), fill="#40545f")
        for i, seam in enumerate(page_seams):
            x, y = margin + (i % cols) * cw, head + (i // cols) * ch
            draw.rounded_rectangle((x, y, x + cw - 10, y + ch - 10), radius=10, fill="white", outline="#cbd7d8")
            draw.text((x + 12, y + 7), name(seam), font=font(20), fill="#182633")
            span = separation(seam)
            note = f"{span:.1f} mm" if span is not None else f"{len(seam['holes'])} 孔"
            draw.text((x + cw - 22, y + 9), note, anchor="ra", font=font(17), fill="#006e67")
            all_pts = np.concatenate([np.array(rings[0]) for rings in seam["rings"]])
            lo, hi = all_pts.min(0), all_pts.max(0)
            scale = min((cw - 44) / max(hi[0] - lo[0], 1e-6), (ch - 76) / max(hi[1] - lo[1], 1e-6))

            def project(uv):
                return (np.asarray(uv) - (lo + hi) / 2) * [scale, -scale] + [x + (cw - 10) / 2, y + 102]

            for rings in seam["rings"]:
                for k, ring in enumerate(rings):
                    pixels = [tuple(p) for p in project(ring)]
                    draw.polygon(pixels, fill="#dce4e5" if k == 0 else "white", outline="#8c9ea3")
            tangents = [k for k in range(3) if k != seam["axis"]]
            for hole in seam["holes"]:
                a, b = project(np.array(hole["center"])[tangents])
                r = max(3.5, DIAMETER / 2 * scale)
                draw.ellipse((a - r, b - r, a + r, b + r), fill="#006e67", outline="white")
            draw.text((x + 12, y + ch - 36), f"法向 {'XYZ'[seam['axis']]}", fill="#40545f", font=font(15))
        out_name = "pin-map.png" if total_pages == 1 else f"pin-map-{page_idx}.png"
        image.save(WORK / out_name, optimize=True)


data = json.loads((WORK / "pin-results.json").read_text(encoding="utf-8"))
report(data)
diagram(data)

