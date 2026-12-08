
from pathlib import Path
from collections import Counter
from dataclasses import dataclass
from functools import lru_cache
import io
import os
import numpy as np
from PIL import Image, ImageDraw
from pypdfium2 import PdfDocument
from scipy import ndimage
from reportlab.pdfgen.canvas import Canvas
from reportlab.lib.pagesizes import A4, landscape
from reportlab.lib.units import mm
from reportlab.lib.utils import ImageReader
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from pypdf import PdfReader
import re

import math
from itertools import combinations
import json

work=Path(os.environ["LABEL_WORK"])
doc=json.loads(Path(os.environ["LABEL_REPORT"]).read_text(encoding="utf-8"))
rows=doc["parts"]
count=len(rows)
assert [r["id"] for r in rows]==list(range(1,count+1))
dtype=np.dtype([("n","<f4",3),("v","<f4",(3,3)),("a","<u2")])
stl=np.fromfile(os.environ["LABEL_SPLIT"],dtype=dtype,offset=84)
triangles,normals=stl["v"],stl["n"]
part_ids=np.repeat([r["id"] for r in rows],[r["faces"] for r in rows])
assert len(stl)==len(part_ids)
offset=0
for row in rows:
    vertices=triangles[offset:offset+row["faces"]].reshape(-1,3)
    if not (np.array_equal(vertices.min(axis=0),row["exported_lo"]) and
            np.array_equal(vertices.max(axis=0),row["exported_hi"])):
        raise ValueError(f"The split STL and report disagree on part {row['id']:03d}")
    offset+=row["faces"]
frame="#ffffff"
def camera(az,el):
    az,el = map(math.radians, (az,el))
    forward = np.array([math.cos(az)*math.cos(el),math.sin(az)*math.cos(el),math.sin(el)])
    right = np.array([-math.sin(az),math.cos(az),0])
    up = np.cross(forward,right)
    return np.array([right,up,forward], dtype=np.float32).T


def render(tri, nml, ids, cam, size, groups, detail=None):
    w,h = size
    front = nml@cam[:,2] > .0005
    tri,nml,ids = tri[front],nml[front],ids[front]
    proj = tri@cam
    if detail is None:
        lo,hi = proj[:,:,:2].min(axis=(0,1)),proj[:,:,:2].max(axis=(0,1))
        scale = .94*min(w/(hi[0]-lo[0]),h/(hi[1]-lo[1]))
        center = (hi+lo)/2
    else:
        center,scale = detail
    pts = np.rint((proj[:,:,:2]-center)*[scale,-scale]+[w/2,h/2]).astype(int)
    direction = cam @ [-.32,.55,.77]
    light = np.clip(np.rint((nml@direction+.10)*80), 0, 96).astype(int)
    colors = np.array([[244,244,244],[191,191,191],[191,191,191]], dtype=float)
    palette = [np.clip(np.rint(color*(.74+.31*np.arange(97)[:,None]/96)),0,255).astype(int)
               for color in colors]
    palette = [[tuple(rgb) for rgb in color] for color in palette]
    group = groups[ids]
    depth = np.argsort(proj[:,:,2].mean(axis=1),kind="stable")
    canvas = Image.new("RGB",size,frame)
    mask = Image.new("I",size,0)
    d,m = ImageDraw.Draw(canvas),ImageDraw.Draw(mask)
    for polygon,pid,shade,category in zip(pts[depth].reshape(-1,6).tolist(),ids[depth].tolist(),
                                          light[depth].tolist(),group[depth].tolist()):
        d.polygon(polygon,fill=palette[category][shade])
        m.polygon(polygon,fill=pid)
    return canvas, np.asarray(mask)



front=float(os.environ.get("LABEL_FRONT_AZIMUTH","225"))
# Try opposite faces first, with alternatives for occluded seams and the underside.
angles=[(0,20),(180,20),(90,12),(-90,12),(45,17),(135,17),(-135,17),(-45,17),
        (0,58),(180,58),(0,-60),(180,-60)]
uncolored=np.zeros(count+1,dtype=int)
cn=Path(os.environ.get("WINDIR","C:/Windows"))/"Fonts"/"msyhbd.ttc"
if cn.is_file():
    pdfmetrics.registerFont(TTFont("AssemblyCJK",str(cn),subfontIndex=0))
    heading_font="AssemblyCJK"
    names=["正面","背面","侧面一","侧面二","正面斜视一","背面斜视一","背面斜视二","正面斜视二",
           "正面俯视","背面俯视","正面仰视","背面仰视"]
else:
    heading_font="Helvetica-Bold"
    names=["Front","Back","Side A","Side B","Front oblique A","Rear oblique A","Rear oblique B","Front oblique B",
           "Front top","Rear top","Front bottom","Rear bottom"]
views=[(name,front+az,el) for name,(az,el) in zip(names,angles)]
measurements=[]
for _,az,el in views:
    _,mask=render(triangles,normals,part_ids,camera(az,el),(450,450),uncolored)
    measurements.append(np.bincount(mask.ravel(),minlength=count+1)[1:])
visibility=np.array(measurements)
best=visibility.max(axis=0)
visible_zone=best>=60

def select_views():
    # Require both an absolute visible patch and a share of that part's best view.
    # Among equivalent view counts, favor larger patches before balancing callouts.
    visible_ids=np.flatnonzero(visible_zone)+1
    fractions=visibility[:,visible_zone]/best[visible_zone]
    clear=(fractions>=.45)&(visibility[:,visible_zone]>=60)
    if not clear.shape[1]:
        return
    for view_count in range(1, min(len(views), 6)+1):
        layouts=[]
        for subset in combinations(range(len(views)),view_count):
            shown=clear[list(subset)]
            if not np.all(shown.any(axis=0)):
                continue
            quality=np.where(shown,fractions[list(subset)],0)
            score=np.log(quality.max(axis=0)).sum()
            assignments=[[] for _ in subset]
            for index in sorted(range(quality.shape[1]),key=lambda k:(shown[:,k].sum(),-quality[:,k].max())):
                eligible=np.flatnonzero(shown[:,index])
                selected=max(eligible,key=lambda k:math.log(quality[k,index])-.065*len(assignments[k]))
                assignments[selected].append(int(visible_ids[index]))
            if any(not ids for ids in assignments):
                continue
            layouts.append((score-.05*max(map(len,assignments)),list(zip(subset,assignments))))
        for _,assigned in sorted(layouts,key=lambda choice:choice[0],reverse=True)[:4]:
            yield tuple(j for j, _ in assigned)

numbers_font="Helvetica-Bold"
font_path=os.environ.get("LABEL_FONT")
if font_path:
    pdfmetrics.registerFont(TTFont("AssemblyNumbers",font_path))
    numbers_font="AssemblyNumbers"

def intervals(anchors, limit_lo, limit_hi, spacing):
    # Project the preferred y positions onto equally spaced ordered slots.
    groups=[]
    for i,y in enumerate(anchors):
        groups.append([i,i,y-i*spacing])
        while len(groups)>1 and groups[-2][2]>groups[-1][2]:
            a,b=groups[-2:]
            wa,wb=a[1]-a[0]+1,b[1]-b[0]+1
            groups[-2:]=[[a[0],b[1],(a[2]*wa+b[2]*wb)/(wa+wb)]]
    slots=np.empty(len(anchors))
    upper=limit_hi-spacing*(len(anchors)-1)
    for a,b,y in groups:
        slots[a:b+1]=np.clip(y,limit_lo,upper)+spacing*np.arange(a,b+1)
    assert not len(slots) or (min(slots)>=limit_lo and max(slots)<=limit_hi+1e-8)
    return slots

def intersection(a,b,c,d):
    def side(p,q,v):
        return (q[0]-p[0])*(v[1]-p[1])-(q[1]-p[1])*(v[0]-p[0])
    return side(a,b,c)*side(a,b,d)<-1e-6 and side(c,d,a)*side(c,d,b)<-1e-6

W, H = landscape(A4)
XM = YM = 8 * mm
HEAD = 20
NUMBER = 11.4
DARK = .07
SAMPLE = 4
code = os.environ.get("LABEL_MODEL_NAME", "").strip()
if heading_font == "AssemblyCJK":
    title = f"模型代号：{code}（共 {count} 块）" if code else f"共 {count} 块"
else:
    title = f"Model: {code} ({count} parts)" if code else f"{count} parts"
groups = np.ones(count + 1, dtype=int)
number_sample = "0" * max(3, len(str(count)))
marker_sizes = tuple((size, max(8.2, math.hypot(pdfmetrics.stringWidth(number_sample, numbers_font, size)/2, size*.365) + 1.8))
                     for size in (NUMBER, 10.4, 9.6, 8.8))


@dataclass
class Patch:
    pid: int
    x: np.ndarray
    y: np.ndarray
    distance: np.ndarray
    area: float

    def clear(self, max_area):
        width = self.distance.max()
        share = self.area / max_area
        return (width >= 5.2 or
                (width >= 2.6 and self.area >= 35 and share >= .23) or
                (width >= 1.5 and self.area >= 38 and share >= .48))

    def prominence(self):
        return self.distance.max() * math.sqrt(self.area)

    def circle(self):
        idx = int(self.distance.argmax())
        for size, radius in marker_sizes:
            if self.distance[idx] >= radius + .9:
                return self.x[idx], self.y[idx], size, radius
        return None

    def options(self, rail):
        # Several good landing points give the leader room to avoid circled labels.
        xx = self.x
        yy = self.y
        preferred = np.flatnonzero(self.distance >= max(.45, min(1.8, self.distance.max()*.70)))
        if not len(preferred):
            preferred = np.flatnonzero(self.distance == self.distance.max())
        distance_cost = np.abs(xx[preferred]-rail) - 2.1*self.distance[preferred]
        result = []
        for y in np.quantile(yy[preferred], [.05, .15, .25, .40, .50, .60, .75, .85, .95]):
            idx = preferred[np.argmin(distance_cost + 1.35*np.abs(yy[preferred]-y))]
            tip = (xx[idx], yy[idx])
            if tip not in result:
                result.append(tip)
        return result


def classify(mask, px, py, iw, ih):
    sx, sy = iw/mask.shape[1], ih/mask.shape[0]
    for pid, box in enumerate(ndimage.find_objects(mask, max_label=count), 1):
        if box is None:
            continue
        owned = mask[box] == pid
        iy, ix = np.nonzero(owned)
        distance = ndimage.distance_transform_edt(np.pad(owned, 1), sampling=(sy, sx))
        depth = distance[iy+1, ix+1]
        labels, _ = ndimage.label(owned, structure=np.ones((3,3)))
        component = labels[iy, ix]
        areas = np.bincount(component)
        widths = np.zeros(len(areas))
        np.maximum.at(widths, component, depth)
        chosen = int(np.argmax(np.sqrt(areas)*widths))
        member = component == chosen
        iy, ix, depth = iy[member], ix[member], depth[member]
        x = px + (box[1].start + ix + .5)*sx
        y = py + ih - (box[0].start + iy + .5)*sy
        yield Patch(pid, x, y, depth, len(ix)*sx*sy)


def circle_clearance(start, tip, circle):
    x, y, _, radius = circle
    dx, dy = tip[0]-start[0], tip[1]-start[1]
    fraction = max(0., min(1., ((x-start[0])*dx + (y-start[1])*dy)/max(dx*dx+dy*dy, 1e-12)))
    return math.hypot(x-start[0]-fraction*dx, y-start[1]-fraction*dy) - radius


class LeaderLayoutFull(ValueError):
    pass


def leader_layout(patches, circles, xx, yy, width, height, px, iw):
    rails = (px-1, px+iw+1)
    band_bottom = yy+13
    band_top = yy+height-31
    spacing = (NUMBER+1.4)
    capacity = 1+int((band_top-band_bottom)/spacing)
    brackets = [[], []]
    by_side = {}
    for patch in patches:
        options = [patch.options(rail) for rail in rails]
        middle = float(np.median(patch.y))
        costs = [min(abs(tip[0]-rail) + .45*abs(tip[1]-middle)
                     + 108*sum(circle_clearance((rail, tip[1]), tip, ring)<1.3 for ring in circles.values())
                     for tip in possibilities)
                 for rail, possibilities in zip(rails, options)]
        by_side[patch.pid] = (costs, options, middle)
    for pid, (costs, options, middle) in sorted(by_side.items(), key=lambda pair: -abs(pair[1][0][1]-pair[1][0][0])):
        eligible = [side for side in range(2) if len(brackets[side]) < capacity]
        if not eligible:
            raise LeaderLayoutFull("Too many leaders for this layout")
        side = min(eligible, key=costs.__getitem__)
        brackets[side].append((pid, options[side], middle))

    rendered = []
    # Assign ordered slots. Optimize the tip within the actual visible region for each slot.
    for side, labels in enumerate(brackets):
        rail = rails[side]
        labels.sort(key=lambda label: label[2])
        slots = intervals([middle for _,_,middle in labels], band_bottom, band_top, spacing)
        edge = xx+8 if side==0 else xx+width-8
        for index, ((pid, options, middle), y) in enumerate(zip(labels, slots)):
            lower = band_bottom if index == 0 else rendered[-1][0][1]+spacing
            upper = band_top if index+1 == len(slots) else slots[index+1]-spacing
            candidates = {float(y)}
            if upper-lower > .2:
                candidates.update(np.linspace(lower,upper,7))
                candidates.update(tip[1] for tip in options if lower <= tip[1] <= upper)

            def rank(choice):
                start, tip = choice
                overlaps = sum(circle_clearance(start, tip, ring)<1.3 for ring in circles.values())
                crossings = sum(intersection(start, tip, existing[0], existing[1]) for existing in rendered)
                travel = abs(tip[0]-rail)+1.8*abs(tip[1]-start[1])+.75*abs(start[1]-middle)
                return (overlaps, crossings, travel)

            start, tip = min((((rail, yy), tip) for yy in sorted(candidates) for tip in options), key=rank)
            span = pdfmetrics.stringWidth(f"{pid:03d}", numbers_font, NUMBER)+4
            end = edge+span if side==0 else edge-span
            rendered.append((start, tip, pid, edge, end))
    return rendered


def shift_covered_circles(circles, patches, leaders):
    segments = [(np.array(start), np.array(tip)) for start,tip,_,_,_ in leaders]
    for patch in patches:
        ring = circles.get(patch.pid)
        if ring is None or not any(circle_clearance(start,tip,ring)<1.3 for start,tip in segments):
            continue
        x,y,size,radius = ring
        fits = patch.distance >= radius+.9
        positions = np.column_stack((patch.x[fits],patch.y[fits]))
        clear = np.ones(len(positions), dtype=bool)
        for start,tip in segments:
            direction = tip-start
            length2 = np.dot(direction,direction)
            fraction = np.clip((positions-start)@direction/max(length2,1e-12), 0, 1)
            distances2 = np.sum((positions-start-fraction[:,None]*direction)**2, axis=1)
            clear &= distances2 >= (radius+1.35)**2
        positions = positions[clear]
        if len(positions):
            cx,cy = positions[np.argmin(np.sum((positions-[x,y])**2,axis=1))]
            circles[patch.pid] = (cx,cy,size,radius)


@lru_cache(maxsize=6)
def panel_data(j, iw, ih):
    _, az, el = views[j]
    return render(triangles, normals, part_ids, camera(az,el), (int(iw*SAMPLE), int(ih*SAMPLE)), groups)


def prepare_panel(j, xx, yy, width, height):
    rail = max(33.5, pdfmetrics.stringWidth(number_sample, numbers_font, NUMBER)+19)
    iw, ih = width-2*rail, height-32
    px, py = xx+rail, yy+5
    model, mask = panel_data(j, iw, ih)
    return model, mask, (px, py, iw, ih), list(classify(mask, px, py, iw, ih))


def draw_panel(c, j, xx, yy, width, height, panel, patches):
    name = views[j][0]
    model, mask, (px, py, iw, ih), _ = panel
    active = np.zeros(count+1, dtype=bool)
    active[0] = True
    active[[patch.pid for patch in patches]] = True
    visible = np.asarray(model.convert("L"))
    pale = np.minimum(247, (visible.astype(np.uint16)*244+95)//191)
    picture = Image.fromarray(np.where(active[mask], visible, pale).astype(np.uint8))
    c.drawImage(ImageReader(picture), px, py, iw, ih)
    first_row = np.flatnonzero(np.any(mask>0, axis=1))[0]
    top = py+ih*(1-first_row/mask.shape[0])
    c.setFont(heading_font, 13)
    c.setFillGray(.13)
    c.drawCentredString(xx+width/2, min(yy+height-14, top+10), name)
    circles = {}
    fallback = []
    for patch in patches:
        circle = patch.circle()
        if circle:
            circles[patch.pid] = circle
        else:
            fallback.append(patch)
    leaders = leader_layout(fallback, circles, xx, yy, width, height, px, iw)
    shift_covered_circles(circles, patches, leaders)
    marked = list(circles) + [pid for _, _, pid, _, _ in leaders]
    assert sorted(marked) == sorted(patch.pid for patch in patches)
    for p, q in combinations(circles.values(), 2):
        assert math.hypot(p[0]-q[0], p[1]-q[1]) > p[3]+q[3], (p, q)

    # Leaders may cross shell surfaces. Break them underneath unrelated circled labels.
    c.saveState()
    clip = c.beginPath()
    clip.rect(xx, yy, width, height)
    for x,y,_,radius in circles.values():
        clip.circle(x, y, radius+1.25)
    c.clipPath(clip, stroke=0, fill=0, fillMode=0)
    for gray, stroke in ((1,1.75), (.14,.64)):
        c.setStrokeGray(gray)
        c.setLineWidth(stroke)
        for (rail_x,y), (tip_x,tip_y), _, _, end in leaders:
            path = c.beginPath()
            path.moveTo(end,y)
            path.lineTo(rail_x,y)
            path.lineTo(tip_x,tip_y)
            c.drawPath(path)
    c.restoreState()
    c.setFont(numbers_font, NUMBER)
    c.setFillGray(DARK)
    c.setStrokeGray(1)
    c.setLineWidth(.5)
    for (_,y), (tip_x,tip_y), pid, edge, end in leaders:
        c.circle(tip_x,tip_y,1.23,stroke=1,fill=1)
        draw_number = c.drawString if edge<end else c.drawRightString
        draw_number(edge, y-NUMBER*.35, f"{pid:03d}")
    c.setStrokeGray(0)
    c.setFillGray(0)
    c.setLineWidth(.9)
    for pid,(x,y,size,radius) in circles.items():
        c.circle(x,y,radius,stroke=1,fill=0)
        c.setFont(numbers_font, size)
        c.drawCentredString(x,y-size*.35,f"{pid:03d}")
    report = {"view": name, "circle": sorted(circles), "leader": sorted(p.pid for p in fallback),
              "leader_circle_crossings": sum(
                  circle_clearance(start, tip, ring)<1.3
                  for start,tip,_,_,_ in leaders for ring in circles.values())}
    return report


def draw_header(c):
    c.setFont(heading_font, 12.5)
    c.setFillGray(.1)
    c.drawString(XM, H-YM-13, title)
    c.setStrokeGray(.82)
    c.setLineWidth(.5)
    c.line(XM, H-YM-HEAD+3, W-XM, H-YM-HEAD+3)


def make_page(panels, columns):
    stream = io.BytesIO()
    c = Canvas(stream, pagesize=(W,H), pageCompression=1)
    draw_header(c)
    lines = math.ceil(len(panels)/columns)
    w,h = (W-2*XM)/columns,(H-2*YM-HEAD)/lines
    geometry = []
    for i,j in enumerate(panels):
        line,col = divmod(i, columns)
        row_count = min(columns, len(panels)-line*columns)
        x = XM+(col+(columns-row_count)/2)*w
        y = H-YM-HEAD-(line+1)*h
        geometry.append((j,x,y,col,row_count,line,prepare_panel(j,x,y,w,h)))

    max_area = {}
    best = {}
    for j,*_,panel in geometry:
        for patch in panel[-1]:
            max_area[patch.pid] = max(max_area.get(patch.pid, 0.), patch.area)
            quality = patch.prominence()
            if patch.pid not in best or quality > best[patch.pid][0]:
                best[patch.pid] = (quality, j)
    clear_ids = {
        patch.pid for *_,panel in geometry for patch in panel[-1]
        if patch.clear(max_area[patch.pid]) or patch.circle()
    }

    audit = []
    for j,x,y,col,row_count,line,panel in geometry:
        patches = [p for p in panel[-1] if p.clear(max_area[p.pid]) or p.circle()
                   or (p.pid not in clear_ids and best[p.pid][1] == j)]
        audit.append(draw_panel(c,j,x,y,w,h,panel,patches))
        c.setStrokeGray(.84)
        c.setLineWidth(.4)
        if col<row_count-1:
            c.line(x+w,y+11,x+w,y+h-11)
        if line<lines-1:
            c.line(x+5,y,x+w-5,y)
    c.showPage()
    c.save()
    return stream.getvalue(), audit


def choose_page():
    required = set(range(1,count+1))
    best = None
    missing_ids = sorted(required)
    for angles in select_views():
        if best and len(angles) > best[0][0]:
            break
        for columns in range(1, len(angles)+1):
            rows = math.ceil(len(angles)/columns)
            if (W-2*XM)/columns < 180 or (H-2*YM-HEAD)/rows < 155:
                continue
            try:
                data, audit = make_page(angles, columns)
            except LeaderLayoutFull:
                continue
            placements = Counter(pid for view in audit for style in ("circle","leader") for pid in view[style])
            absent = sorted(required - placements.keys())
            if absent:
                if len(absent) < len(missing_ids):
                    missing_ids = absent
                continue
            circles = sum(len(view["circle"]) for view in audit)
            leaders = sum(len(view["leader"]) for view in audit)
            crossings = sum(view["leader_circle_crossings"] for view in audit)
            score = (len(angles), crossings, -circles, leaders)
            if best is None or score < best[0]:
                best = score,data,audit,placements
    if best is None:
        detail = "" if len(missing_ids) == count else " Check parts " + ", ".join(f"{pid:03d}" for pid in missing_ids) + "."
        raise ValueError("Could not fit a complete readable assembly map on one A4 page. "
                         "Try a different --front-azimuth or review the layout with the user." + detail)
    return best[1:]


pdf, audit, expected = choose_page()
reader = PdfReader(io.BytesIO(pdf))
assert len(reader.pages) == 1
page = reader.pages[0]
assert title in page.extract_text()
found = Counter(
    int(str(operands[0]))
    for operands, operation in page.get_contents().operations
    if operation == b"Tj" and re.fullmatch(r"\d{3,}", str(operands[0]))
)
assert found == expected, (found-expected, expected-found)
proof = PdfDocument(pdf)
image = proof[0].render(scale=300/72).to_pil().convert("L")
assert image.size == (3508,2481)
output = work/"assembly.jpg"
image.save(output,"JPEG",dpi=(300,300),quality=97,optimize=True)
with Image.open(output) as exported:
    exported.load()
    assert exported.size == image.size and exported.mode == "L" and exported.info["dpi"] == (300,300)
print(f"{count} distinct part IDs on one A4 page: {sum(expected.values())} labels", flush=True)
for view in audit:
    print(f'{view["view"]}: {len(view["circle"])} circles, {len(view["leader"])} leaders', flush=True)
