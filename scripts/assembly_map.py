
from pathlib import Path
from collections import Counter
import os
import numpy as np
from PIL import Image, ImageDraw
from reportlab.pdfgen.canvas import Canvas
from reportlab.lib.pagesizes import A4, landscape
from reportlab.lib.units import mm
from reportlab.lib.utils import ImageReader
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from pypdf import PdfReader
import re

import math
from itertools import combinations, product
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
missing=np.flatnonzero(~visible_zone)+1

def select_views():
    # Require both an absolute visible patch and a share of that part's best view.
    # Among equivalent view counts, favor larger patches before balancing callouts.
    visible_ids=np.flatnonzero(visible_zone)+1
    fractions=visibility[:,visible_zone]/best[visible_zone]
    clear=(fractions>=.45)&(visibility[:,visible_zone]>=60)
    if not clear.shape[1]:
        return
    for view_count in range(1,len(views)+1):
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
            yield assigned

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

def optimize(labels, band_bottom, band_top, spacing):
    # For nearby tips, try swapping the two lanes when it removes a crossing.
    labels=sorted(labels,key=lambda t:t["y"])
    if not labels:
        return []
    xbase=labels[0]["knee"]
    def layout(items):
        yy=intervals([t["y"] for t in items],band_bottom,band_top,spacing)
        lines=[((xbase,y),(t["x"],t["y"])) for y,t in zip(yy,items)]
        crosses=sum(intersection(a,b,c,d) for j,(a,b) in enumerate(lines) for c,d in lines[:j])
        travel=sum(abs(t["y"]-y) for t,y in zip(items,yy))
        return (crosses,travel),yy
    score,_=layout(labels)
    for _ in range(20):
        changed=False
        for j in range(len(labels)-1):
            alt=labels[:]
            alt[j],alt[j+1]=alt[j+1],alt[j]
            next_score,_=layout(alt)
            if next_score<score:
                labels,score=alt,next_score
                changed=True
        if not changed:
            break
    _,locs=layout(labels)
    return list(zip(labels,locs))

def callout_points(mask, ids, px, py, iw, ih, left, right):
    brackets=[[],[]]
    ph,pw=mask.shape
    for pid in ids:
        yy,xx=np.nonzero(mask==pid)
        if not len(xx):
            raise ValueError(f"Part {pid:03d} cannot be located in this view; try a different front azimuth")
        centroid_x=float(np.median(xx))
        centroid_y=float(np.median(yy))
        side=int(centroid_x>pw/2)
        near_x=np.quantile(xx,.22 if side==0 else .78)
        idx=np.argmin((xx-near_x)**2+(yy-centroid_y)**2*2.7)
        x=px+(xx[idx]+.5)*iw/pw
        y=py+(ph-yy[idx]-.5)*ih/ph
        kx=left if side==0 else right
        brackets[side].append(dict(pid=pid,x=x,y=y,knee=kx))
    return brackets

def draw_panel(c,j,ids,xx,yy,width,height,observed):
    name,az,el=views[j]
    font_size=min(18,max(11.4,min(width,height)/22))
    spacing=font_size*1.35
    rail=font_size*3.05
    iw,ih=width-2*rail,height-34
    px=xx+rail
    py=yy+5
    group=uncolored.copy()
    group[ids]=1
    model,mask=render(triangles,normals,part_ids,camera(az,el),(int(iw*4),int(ih*4)),group)
    sides=callout_points(mask,ids,px,py,iw,ih,px-1,px+iw+1)
    if any(len(labels)>1+int((height-52)/spacing) for labels in sides):
        return False
    c.drawImage(ImageReader(model.convert("L")),px,py,iw,ih)
    first_row=np.flatnonzero(np.any(mask>0,axis=1))[0]
    model_top=py+ih*(1-first_row/mask.shape[0])
    c.setFont(heading_font,min(15,font_size))
    c.setFillGray(.13)
    c.drawCentredString(xx+width/2,min(yy+height-15,model_top+13),name)
    rendered=[]
    for side,labels in enumerate(sides):
        for t,y in optimize(labels,yy+13,yy+height-39,spacing):
            edge=xx+9 if side==0 else xx+width-9
            label_width=pdfmetrics.stringWidth(f'{t["pid"]:03d}',numbers_font,font_size)
            end=edge+label_width+5 if side==0 else edge-label_width-5
            rendered.append((t,y,edge,end))
    for tone,stroke in ((1,1.75),(.18,.63)):
        c.setStrokeGray(tone)
        c.setLineWidth(stroke)
        for t,y,edge,end in rendered:
            path=c.beginPath()
            path.moveTo(end,y)
            path.lineTo(t["knee"],y)
            path.lineTo(t["x"],t["y"])
            c.drawPath(path)
    for t,y,edge,end in rendered:
        c.setFillGray(.09)
        c.setStrokeGray(1)
        c.setLineWidth(.5)
        c.circle(t["x"],t["y"],1.35,stroke=1,fill=1)
        c.setFont(numbers_font,font_size)
        c.setFillGray(0)
        num=f'{t["pid"]:03d}'
        if edge<end:
            c.drawString(edge,y-font_size*.345,num)
        else:
            c.drawRightString(edge,y-font_size*.345,num)
        observed.append(t["pid"])
    return True


W,H=landscape(A4)
XM=YM=8*mm
MODEL_NAME=os.environ.get("LABEL_MODEL_NAME","").strip()
HEAD=20 if MODEL_NAME else 0


def page_shapes(n):
    shapes=[]
    for columns in range(1,n+1):
        lines=math.ceil(n/columns)
        w,h=(W-2*XM)/columns,(H-2*YM-HEAD)/lines
        if w>=180 and h>=155:
            # Favor the layout that leaves the largest usable square for each model.
            shapes.append((min(w-80,h-34),columns,lines))
    return sorted(shapes,reverse=True)


def draw_views(c,assigned,shape,observed):
    _,columns,lines=shape
    w,h=(W-2*XM)/columns,(H-2*YM-HEAD)/lines
    for i,(j,ids) in enumerate(assigned):
        line,col=divmod(i,columns)
        in_row=min(columns,len(assigned)-line*columns)
        x=XM+(col+(columns-in_row)/2)*w
        y=H-YM-HEAD-(line+1)*h
        if not draw_panel(c,j,ids,x,y,w,h,observed):
            return False
        c.setStrokeGray(.84)
        c.setLineWidth(.4)
        if col<in_row-1:
            c.line(x+w,y+11,x+w,y+h-11)
        if line<lines-1:
            c.line(x+5,y,x+w-5,y)
    return True


def draw_details(c,observed):
    columns=min(6,max(1,math.ceil(math.sqrt(len(missing)*W/H))))
    lines=math.ceil(len(missing)/columns)
    w,h=(W-2*XM)/columns,(H-2*YM-HEAD)/lines
    if h<83:
        raise ValueError("Too many hidden parts for a readable detail sheet, choose additional views manually")
    for i,pid in enumerate(missing):
        x=XM+(i%columns)*w
        y=H-YM-HEAD-(i//columns+1)*h
        j=int(np.argmax(visibility[:,pid-1]))
        _,az,el=views[j]
        keep=part_ids==pid
        picture,_=render(triangles[keep],normals[keep],part_ids[keep],camera(az,el),
                         (int((w-14)*4),int((h-28)*4)),uncolored)
        c.drawImage(ImageReader(picture.convert("L")),x+7,y+3,w-14,h-28)
        c.setFillGray(0)
        c.setFont(numbers_font,min(18,max(11.4,h/15)))
        c.drawCentredString(x+w/2,y+h-17,f"{pid:03d}")
        observed.append(pid)


def draw_header(c,page_no,total_pages):
    if not MODEL_NAME:
        return
    c.setFont(heading_font,12.5)
    c.setFillGray(.1)
    label=f"模型代号：{MODEL_NAME}" if heading_font=="AssemblyCJK" else f"Model: {MODEL_NAME}"
    c.drawString(XM,H-YM-13,label)
    if total_pages>1:
        page_label=f"第 {page_no}/{total_pages} 页" if heading_font=="AssemblyCJK" else f"Page {page_no}/{total_pages}"
        c.drawRightString(W-XM,H-YM-13,page_label)
    c.setStrokeGray(.82)
    c.setLineWidth(.5)
    c.line(XM,H-YM-HEAD+3,W-XM,H-YM-HEAD+3)


def render_pages(output,pages,shapes):
    c=Canvas(str(output),pagesize=(W,H),pageCompression=1)
    observed=[]
    total_pages=len(pages)+(1 if len(missing) else 0)
    page_no=1
    for assigned,shape in zip(pages,shapes):
        draw_header(c,page_no,total_pages)
        if not draw_views(c,assigned,shape,observed):
            return False
        c.showPage()
        page_no+=1
    if len(missing):
        draw_header(c,page_no,total_pages)
        draw_details(c,observed)
        c.showPage()
    c.save()
    assert sorted(observed)==list(range(1,count+1))
    return True


pdf=work/"assembly-a4.pdf"

def choose_layout():
    if not np.any(visible_zone):
        return render_pages(pdf,[],[])
    candidates=[]
    for assigned in select_views():
        candidates.append(assigned)
        options=page_shapes(len(assigned))
        if not options:
            break
        for shape in options:
            if render_pages(pdf,(assigned,),(shape,)):
                print("Selected views:",[(views[j][0],len(ids)) for j,ids in assigned],flush=True)
                return True
    if not len(missing):
        for assigned in candidates:
            if len(assigned)<2:
                continue
            mid=(len(assigned)+1)//2
            pages=(assigned[:mid],assigned[mid:])
            for shapes in product(*(page_shapes(len(items)) for items in pages)):
                if render_pages(pdf,pages,shapes):
                    print("Selected views:",[(views[j][0],len(ids)) for j,ids in assigned],flush=True)
                    return True

    return False

if not choose_layout():
    raise ValueError("Labels need more space: try another orientation or prepare a detail view")
from pypdfium2 import PdfDocument
reader=PdfReader(pdf)
assert 1<=len(reader.pages)<=2
page_texts=[]
for p in reader.pages:
    txt=p.extract_text()
    if MODEL_NAME:
        txt=txt.replace(f"模型代号：{MODEL_NAME}","").replace(f"Model: {MODEL_NAME}","")
    page_texts.append(txt)
nums=re.findall(r"(?<!\d)\d{3,}(?!\d)"," ".join(page_texts))
assert Counter(nums)==Counter(f"{i:03d}" for i in range(1,count+1))
proof=PdfDocument(pdf)
for idx in range(len(proof)):
    page=proof[idx]
    image=page.render(scale=300/72).to_pil().convert("L")
    assert image.size==(3508,2481)
    name="assembly.jpg" if len(proof)==1 else f"assembly-{idx+1}.jpg"
    image.save(work/name,"JPEG",dpi=(300,300),quality=97,optimize=True)
    with Image.open(work/name) as exported:
        exported.load()
        assert exported.size==image.size and exported.mode=="L" and exported.info["dpi"]==(300,300)
print(f"{count} unique labels across {len(proof)} A4 JPG page(s)",flush=True)


