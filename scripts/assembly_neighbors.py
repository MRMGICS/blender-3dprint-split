
import json, os, time, numpy as np
from pathlib import Path
from collections import Counter, defaultdict
from mathutils import Vector
import warnings
warnings.filterwarnings("ignore", category=DeprecationWarning)
old = Path(os.environ["LABEL_WORK"])
out = old
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))

from assembly_labels import (basis, cross2, exact_hit, indexed, interior, mesh_volume,
                             meta, planar_glyph, raw, recover, set_mesh, t0, target, tree)

machine_boxes = {m["name"]:m["xyz"] for m in meta.get("machines",[{"name":"A1","xyz":[250,250,220]},{"name":"P2S","xyz":[250,250,245]}])}
parts = json.loads((old/"labels.json").read_text(encoding="utf-8"))
pairs = json.loads((old/"contacts.json").read_text(encoding="utf-8"))
contacts = defaultdict(list)
for edge in pairs:
    for here,there,sgn in ((edge["a"],edge["b"],edge["sign_a"]),
                           (edge["b"],edge["a"],-edge["sign_a"])):
        contacts[here].append(dict(edge,peer=there,sign=sgn))
glyphs = {row["id"]:planar_glyph(row["id"]) for row in parts}
event = Counter()


def glyph_arrow(pid,height,direction):
    v,f = glyphs[pid]
    v=v*height
    # The smaller neighboring number is accompanied by a pointer aimed at its seam.
    arrow=np.array([[-.75,-2.65],[.75,-2.65],[.75,0],[2.1,0],[0,2.65],[-2.1,0],[-.75,0]])
    tangent=np.array([direction[1],-direction[0]])
    arrow=arrow@np.stack([tangent,direction])
    # Find a point outside the rectangle without laying the arrow over the digits.
    extent=np.array([max(abs(v[:,0])),max(abs(v[:,1]))])
    ray_to_side = np.min(np.divide(extent,abs(direction),out=np.full(2,np.inf),where=abs(direction)>1e-6))
    arrow+=direction*(ray_to_side+4.35)
    offset=len(v)
    at=np.array([[0,1,2],[0,2,6],[5,6,4],[6,2,4],[2,3,4]])+offset
    v=np.vstack((v,arrow))
    f=np.vstack((f,at))
    pts=v.tolist()
    midpoint={}
    def half(a,b):
        key=tuple(sorted((a,b)))
        if key not in midpoint:
            midpoint[key]=len(pts)
            pts.append(((v[a]+v[b])/2).tolist())
        return midpoint[key]
    faces=[]
    for a,b,c in f:
        ab,bc,ca=half(a,b),half(b,c),half(c,a)
        faces.extend(((a,ab,ca),(ab,b,bc),(ca,bc,c),(ab,bc,ca)))
    return np.array(pts),np.array(faces)


def hull_distance(points,hull):
    e=hull[1:]-hull[:-1]
    d=points[:,None,:]-hull[:-1][None,:,:]
    norm=np.einsum("ij,ij->i",e,e)
    norm=np.maximum(norm,1e-12)
    param=np.clip((d*e[None,:,:]).sum(axis=2)/norm[None,:],0,1)
    near=d-param[:,:,None]*e
    distance=np.sqrt(np.min((near**2).sum(axis=2),axis=1))
    signs=cross2(e[None,:,:],d)
    distance[(np.all(signs>-.05,axis=1)) | (np.all(signs<.05,axis=1))] = 0
    return distance


def rim_points(v,faces,edge,rebased):
    ax,cut,sgn=edge["axis"],edge["cut"],edge["sign"]
    d=np.delete(np.arange(3),ax)
    b=np.array(rebased,dtype=float)
    cap=faces[np.all(np.abs(v[faces,ax]+b[ax]-cut)<.003,axis=1)]
    if not len(cap):
        return []
    ed=cap[:,[0,1,1,2,2,0]].reshape(-1,2)
    ed=np.sort(ed,axis=1)
    distinct,mult=np.unique(ed,axis=0,return_counts=True)
    rim=v[distinct[mult==1]].astype(float)
    positions=[]
    for a,bpt in rim:
        n=max(1,int(np.linalg.norm(bpt-a)/5))
        positions.extend(a+(bpt-a)*t for t in np.linspace(0,1,n+1))
    if not positions:
        return []
    pos=np.unique(np.round(positions,4),axis=0)
    contour=pos[:,d]+b[d]
    near=hull_distance(contour,np.array(edge["hull"]))
    packed=[]
    taken=set()
    for i in np.flatnonzero(near<2.3):
        p=pos[i]
        key=tuple(np.round(p/4))
        if key in taken:
            continue
        q,n,_,dist=interior.find_nearest(Vector(p)+rebased,.18)
        if n is None:
            continue
        taken.add(key)
        packed.append((Vector(p),n, np.linalg.norm(contour[i]-edge["center"])))
    return packed


def spots(edge,rim,rebased,base,existing,occupied,minimum_gap=4.0):
    ax,cut,sgn=edge["axis"],edge["cut"],edge["sign"]
    axis=Vector((0,0,0))
    axis[ax]=sgn
    plane=cut-rebased[ax]
    result=[]
    tried=set()
    for p,n0,closeness in rim:
        across=axis-n0*axis.dot(n0)
        if across.length<.20:
            continue
        across.normalize()
        for step in (17,23,30,38,47,56):
            start=p-across*step
            c,n,_,_=base.ray_cast(start+n0*6,-n0,12)
            if c is None or n.dot(n0)<.68:
                continue
            too_close=False
            for marked,radius in occupied:
                if (c-marked).length<radius+13+minimum_gap:
                    too_close=True
                    break
            if too_close or (c-existing).length<31:
                continue
            q,qn,_,_=interior.find_nearest(c+rebased,.05)
            if q is None or qn.dot(n)<.88:
                continue
            r,u,_=basis(n)
            key=tuple(round(a/3) for a in c)
            if key in tried:
                continue
            tried.add(key)
            side=(plane-c[ax])*sgn
            if side<7 or side>56:
                continue
            direction=np.array([axis.dot(r),axis.dot(u)])
            size=np.linalg.norm(direction)
            if size<.23:
                continue
            direction/=size
            # Prefer positions close to the measured inner seam and near its centerline.
            cost=.45*abs(side-19)+.14*closeness+.2*abs(step-22)
            result.append((cost,c,n,r,u,direction,plane))
    return sorted(result,key=lambda item:item[0])


def fits_patch(pts,c,n,r,u,edge,plane,base,rebased):
    checks=np.array([pts.min(axis=0), pts.max(axis=0)])
    cx=np.linspace(checks[0,0]-1.8,checks[1,0]+1.8,5)
    cy=np.linspace(checks[0,1]-1.8,checks[1,1]+1.8,4)
    heights=[]
    for x in cx:
        for y in cy:
            hit=exact_hit(c,n,r,u,(x,y),6,base)
            if hit is None:
                return False
            p,pn=hit
            if (plane-p[edge["axis"]])*edge["sign"]<3.7:
                return False
            q,qn,_,_=interior.find_nearest(p+rebased,.055)
            if q is None or qn.dot(pn)<.86:
                return False
            heights.append((p-c).dot(n))
    return max(heights)-min(heights)<5.3


index=0
for row in parts:
    pid=row["id"]
    seg=raw["v"][index:index+row["faces"]]
    index+=row["faces"]
    with np.load(old/f"{pid:03d}.npz") as mesh:
        v,f,anchor = (mesh[k] for k in ("vertices","triangles","anchor"))
    rebased=Vector(anchor-np.array(row["shift"]))
    src_v,src_f=indexed((seg.astype(float)-anchor).astype(np.float32))
    base=tree(src_v,src_f)
    self_center = Vector(np.array(row["label_center"])-np.array(rebased)) if row["label_center"] else Vector((1e9,0,0))
    marks=[]
    occupied=[]
    limit=np.sort(machine_boxes[row["machine"]])
    own_volume=mesh_volume(v,f)
    all_edges=sorted(contacts[pid],key=lambda e:-e["area"])
    per_seam={}
    for edge in all_edges:
        key=(edge["axis"],edge["cut"],edge["sign"])
        per_seam.setdefault(key,edge["peer"])
    desired=[
        e for e in all_edges if
        (e["area"]>=1600 and e["long"]>=49) or
        (e["area"]>=850 and e["long"]>=35 and
         per_seam[(e["axis"],e["cut"],e["sign"])]==e["peer"])
    ]
    if max(np.array(row["hi"])-row["lo"])>=float(os.environ.get("LABEL_LARGE_PART_MM","137")):
        for edge in desired:
            rim=rim_points(src_v,src_f,edge,rebased)
            candidates=spots(edge,rim,rebased,base,self_center,occupied,2.6)
            found=None
            for height in (8.0,6.6):
                tested=0
                for score,c,n,r,u,direction,plane in candidates[:82]:
                    pts,tri=glyph_arrow(edge["peer"],height,direction)
                    if not fits_patch(pts,c,n,r,u,edge,plane,base,rebased):
                        continue
                    # Make the pointer face the actual shared edge, with a
                    # different size from the existing central part number.
                    set_mesh(target,v,f.tolist())
                    merged=recover(v,tri,pts,(score,c,n,r,u),"inner",base,rebased,limit)
                    tested+=1
                    if merged is None:
                        if tested>=12:
                            break
                        continue
                    new_v,new_f,_,_=merged
                    expected=cross2(pts[tri[:,1]]-pts[tri[:,0]],pts[tri[:,2]]-pts[tri[:,0]]).sum()/2*.75
                    new_volume=mesh_volume(new_v,new_f)
                    added=new_volume-own_volume
                    if abs(added-expected)>expected*.23+.03:
                        continue
                    v,f=new_v,new_f
                    own_volume=new_volume
                    radius = np.max(np.linalg.norm(pts,axis=1))
                    occupied.append((c,radius))
                    found=dict(peer=edge["peer"],center=(np.array(c)+np.array(rebased)).tolist(),
                               normal=list(n),arrow=(np.array(r)*direction[0]+np.array(u)*direction[1]).tolist(),
                               cut=edge["cut"],axis=edge["axis"],sign=edge["sign"],
                               area=edge["area"],height=height,added=added)
                    break
                if found is not None:
                    break
            if found:
                marks.append(found)
            else:
                event["miss"]+=1
    event["marks"]+=len(marks)
    if marks: event["parts"]+=1
    row["adjacent_marks"]=marks
    row["new_faces"]=len(f)
    row["known_adjacencies"]=[dict(peer=e["peer"],area=e["area"],axis=e["axis"],cut=e["cut"],sign=e["sign"])
                              for e in all_edges]
    np.savez(out/f"{pid:03d}.npz",vertices=v,triangles=f,anchor=anchor)
    print(f'{pid:03d} {len(marks)}/{len(desired)} {[m["peer"] for m in marks]} ({time.monotonic()-t0:.1f}s)',flush=True)
(out/"labels.json").write_text(json.dumps(parts,indent=2),encoding="utf-8")
print(dict(event), "seconds",time.monotonic()-t0,flush=True)


