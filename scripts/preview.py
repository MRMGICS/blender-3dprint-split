import itertools
import json
import math
import os
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

work=Path(os.environ['STL_SPLIT_WORK'])
doc=json.loads((work/'parts.json').read_text(encoding='utf-8'))
rows=doc['parts']
primary=doc['machines'][0]['name']
primary_count=doc['machines'][0].get('count')
secondary=doc['machines'][1]['name'] if len(doc['machines'])>1 else None
secondary_count=doc['machines'][1].get('count') if len(doc['machines'])>1 else None
dt=np.dtype([('normal','<f4',3),('v','<f4',(3,3)),('attr','<u2')])
with (work/'exploded.stl').open('rb') as f:
    f.seek(84)
    data=np.fromfile(f,dt)
verts=data['v']
normals=data['normal'].copy()
part_ids=np.repeat([p['id'] for p in rows],[p['faces'] for p in rows]).astype('int32')
is_ps=np.isin(part_ids,[p['id'] for p in rows if p['machine']==secondary])
ps_rows=[p for p in rows if p['machine']==secondary]
cmap=np.zeros((2,100,3),dtype=int)
for cat, color in enumerate(((169,187,208),(232,154,54))):
    for lum in range(100):
        cmap[cat,lum]=np.clip(np.rint(np.array(color)*(.46+.70*lum/99)),0,255)
pal=[[tuple(c) for c in group] for group in cmap]
font_path=Path(os.environ.get("WINDIR", "C:/Windows"))/"Fonts"/"msyh.ttc"
bold_path=font_path.with_name("msyhbd.ttc")
zh=font_path.exists()

def font(s,bold=False):
    if zh:
        return ImageFont.truetype(str(bold_path if bold and bold_path.exists() else font_path),s)
    return ImageFont.load_default(size=s)

def render(vts, nml, ids, p2, az, el, size, overscan=.93):
    az,el=math.radians(az),math.radians(el)
    toward=np.array([math.cos(az)*math.cos(el),math.sin(az)*math.cos(el),math.sin(el)],dtype=np.float32)
    right=np.array([-math.sin(az),math.cos(az),0],dtype=np.float32)
    top=np.cross(toward,right)
    basis=np.stack([right,top,toward],axis=1)
    # Keep outward-facing triangles. Every printed component is closed.
    keep = nml@toward>.0005
    pv=vts[keep]@basis
    vmin=pv.min(axis=(0,1))
    vmax=pv.max(axis=(0,1))
    w,h=size
    zoom=overscan*min(w/(vmax[0]-vmin[0]),h/(vmax[1]-vmin[1]))
    shift=(vmin+vmax)/2
    coords=np.rint((pv[:,:,:2]-shift[:2])*[zoom,-zoom]+[w/2,h/2]).astype('int32')
    shade_direction=.54*toward-.38*right+.74*top
    lum=np.clip(np.rint((nml[keep]@shade_direction)*95),10,99).astype('int32')
    z=np.argsort(pv[:,:,2].mean(axis=1),kind='stable')
    canvas=Image.new('RGB',size,'#edf1f6')
    masks=Image.new('I',size,0)
    draw=ImageDraw.Draw(canvas)
    md=ImageDraw.Draw(masks)
    for xy, lid, light, category in zip(coords[z].reshape(-1,6).tolist(),
                                       ids[keep][z].tolist(),lum[z].tolist(),p2[keep][z].tolist()):
        draw.polygon(xy,fill=pal[category][light])
        md.polygon(xy,fill=lid)
    return canvas, np.asarray(masks)

W,H=515,535
angles=[(a,14 if i%2==0 else -9) for i,a in enumerate(range(0,360,45))]
results=[]
for az,el in angles:
    pic, mask=render(verts,normals,part_ids,is_ps,az,el,(W,H))
    visible=np.bincount(mask.reshape(-1),minlength=int(part_ids.max())+1)
    results.append((az,el,pic,mask,np.array([visible[r['id']] for r in ps_rows])))
def select(indices):
    cover=np.vstack([results[i][4] for i in indices])
    spread=min(min(abs(results[i][0]-results[j][0]),360-abs(results[i][0]-results[j][0])) for i,j in itertools.combinations(indices,2))
    return (int((cover.max(axis=0)>=100).sum()), np.sqrt(cover.max(axis=0)).sum()+.15*spread)
choice=max(itertools.combinations(range(len(results)),3),key=select)
gap=18
columns=min(6,len(ps_rows))
card_rows=math.ceil(len(ps_rows)/6)
height=665+(40+240*card_rows if card_rows else 0)
out=Image.new('RGB',(3*W+gap*4,height),'#f8fafc')
d=ImageDraw.Draw(out)
d.text((22,14),'模型拆解图' if zh else 'Exploded view',font=font(37,True),fill='#172635')
count_ps=len(ps_rows)
p_label=f"{primary}（{primary_count}台）" if primary_count else primary
s_label=f"{secondary}（{secondary_count}台）" if secondary_count else secondary
legend=(f'{len(rows)} 块  ·  蓝灰色 {p_label}（{len(rows)-count_ps} 块）' if zh else
        f'{len(rows)} parts   |   Blue gray {primary} ({len(rows)-count_ps})')
if count_ps:
    legend+=(f'  ·  橙色 {s_label}（{count_ps} 块）' if zh else f'   |   Orange {secondary} ({count_ps})')
d.text((25,66),legend,font=font(22),fill='#30475d')
label_font=font(19,True)
for pos, idx in enumerate(choice):
    az,el,pic,mask,visible=results[idx]
    dx=gap+pos*(W+gap)
    out.paste(pic,(dx,102))
    overlay=ImageDraw.Draw(out)
    view_label = '视角' if zh else 'View'
    overlay.text((dx+13,113),f'{view_label} {"ABC"[pos]}',font=font(17,True),fill='#32475c')
    placed=[]
    for r,num_visible in zip(ps_rows,visible):
        if num_visible<100:
            continue
        y,x=np.nonzero(mask==r['id'])
        # Choose a visible pixel near the median of the projected region.
        near=np.argmin((x-np.median(x))**2+(y-np.median(y))**2)
        x0,y0=int(x[near])+dx,int(y[near])+102
        possible=[(x0,y0),(x0+23,y0-16),(x0-24,y0-16),(x0+23,y0+16),(x0-24,y0+16),
                  (x0+36,y0),(x0-36,y0),(x0,y0-27),(x0,y0+27)]
        for x1,y1 in possible:
            if not (dx+18<x1<dx+W-19 and 120<y1<620):
                continue
            if any(abs(x1-k)<36 and abs(y1-l)<29 for k,l in placed):
                continue
            if (x1,y1)!=(x0,y0):
                overlay.line((x0,y0,x1,y1), fill='#673709',width=2)
            half_width=max(17,int(overlay.textlength(str(r['id']),font=label_font)/2)+7)
            overlay.rounded_rectangle((x1-half_width,y1-13,x1+half_width,y1+13),radius=7,fill='#fff7e9',outline='#904b07',width=2)
            overlay.text((x1,y1),str(r['id']),font=label_font,fill='#642e06',anchor='mm')
            placed.append((x1,y1))
            break
d=ImageDraw.Draw(out)
if columns:
    d.text((23,652),f'{secondary} 分块尺寸（底面 × 底面 × 高，mm）' if zh else
           f'{secondary} dimensions (width × depth × height, mm)',font=font(22,True),fill='#172635')
    cell=min(264,(out.width-2*gap)//columns)
    for i,r in enumerate(ps_rows):
        x=gap+(i%columns)*cell
        y=694+(i//columns)*240
        lm=r['id']
        select_part=part_ids==lm
        az=r['lo'][0]+r['hi'][0]
        ay=r['lo'][1]+r['hi'][1]
        a=int(math.degrees(math.atan2(ay,az)))
        pic,_=render(verts[select_part],normals[select_part],part_ids[select_part],is_ps[select_part],a,22,(cell-12,166),.87)
        out.paste(pic,(x,y))
        d.text((x+12,y+9),str(lm),font=font(20,True),fill='#673709')
        d.text((x+12,y+174),' × '.join(f'{v:.1f}' for v in r['print_dims']),font=font(17,True),fill='#172635')
        if r['axis_order']!='XYZ':
            axis=r['axis_z']
            text=(f'{axis} 轴朝上，按需转底面' if zh else f'{axis} up; turn bed orientation to fit')
            d.text((x+12,y+204),text,font=font(16),fill='#4c6073')
out.save(work/'preview.png')
