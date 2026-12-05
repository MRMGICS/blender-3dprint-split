
import json, os, numpy as np
from pathlib import Path
from collections import defaultdict
from itertools import combinations
import shapely

work=Path(os.environ["LABEL_WORK"])
data=json.loads(Path(os.environ["LABEL_REPORT"]).read_text(encoding="utf-8"))
dt=np.dtype([("n","<f4",3),("v","<f4",(3,3)),("a","<u2")])
raw=np.fromfile(os.environ["LABEL_SPLIT"],dtype=dt,offset=84)
caps=defaultdict(list)
i=0
rows={r["id"]:r for r in data["parts"]}
for r in rows.values():
    segment=raw["v"][i:i+r["faces"]]
    if len(segment)!=r["faces"]:
        raise ValueError(f"Wrong facet count for part {r['id']:03d}")
    flat=segment.reshape(-1,3)
    if not np.array_equal([flat.min(0),flat.max(0)],[r["exported_lo"],r["exported_hi"]]):
        raise ValueError(f"Split STL and report disagree on part {r['id']:03d}")
    tri=segment.astype(float)-r["shift"]
    i+=r["faces"]
    for ax in range(3):
        dims=np.delete(np.arange(3),ax)
        for k,sgn in (("lo",-1),("hi",1)):
            plane=float(r[k][ax])
            on=np.all(np.abs(tri[:,:,ax]-plane)<.002,axis=1)
            if on.sum()<2:
                continue
            subtri=tri[on][:,:,dims]
            polys=shapely.polygons(subtri)
            good=shapely.area(polys)>.000002
            shape=shapely.union_all(polys[good],grid_size=.002)
            if shape.area>=1:
                caps[(ax,round(plane,2))].append((r["id"],sgn,plane,shape))
if i!=len(raw):
    raise ValueError("Split STL and report have different total facet counts")
pairs=[]
pin_contacts=[]
seam_slices={}
seam_contacts=[]
plan_pins=os.environ.get("LABEL_WOOD_DOWELS")=="1"


def _to_rings(geom):
    polygons=[g for g in shapely.get_parts(geom) if g.geom_type=="Polygon" and g.area>1e-4]
    return [[list(g.exterior.coords),*[list(r.coords) for r in g.interiors]] for g in polygons]


for (ax,plane_key),faces in caps.items():
    slice_key=f"{ax}:{plane_key:.2f}"
    slice_geom=shapely.union_all([g for _,_,_,g in faces],grid_size=.002)
    seam_slices[slice_key]=_to_rings(slice_geom)
    for (a,sa,pa,ga),(b,sb,pb,gb) in combinations(faces,2):
        if sa==sb or abs(pa-pb)>.002:
            continue
        shared=ga.intersection(gb,grid_size=.002)
        area=shared.area
        if plan_pins and area>0.01:
            pin_contacts.append(dict(a=a,b=b,axis=ax,cut=(pa+pb)/2,sign_a=sa,area=area,
                                     rings=_to_rings(shared)))
        if area < 40:
            continue
        shapes=[shared] if shared.geom_type=="Polygon" else [g for g in shared.geoms if g.geom_type=="Polygon"]
        major = max(shapes,key=lambda x:x.area)
        center = np.array(major.centroid.coords[0])
        hull=np.array(major.convex_hull.exterior.coords)
        length=np.ptp(hull,axis=0)
        cut_val=(pa+pb)/2
        pairs.append(dict(a=a,b=b,axis=ax,cut=cut_val,sign_a=sa,area=round(area,2),center=center.tolist(),
                          hull=hull.tolist(),long=float(max(length))))
        seam_contacts.append(dict(a=a,b=b,axis=ax,cut=cut_val,sign_a=sa,area=round(area,2),
                                  slice_key=slice_key,rings=_to_rings(shared)))
pairs.sort(key=lambda p:(p["a"],p["b"],p["axis"]))
seam_contacts.sort(key=lambda p:(p["a"],p["b"],p["axis"],p["cut"]))
(work/"contacts.json").write_text(json.dumps(pairs,indent=1),encoding="utf-8")
(work/"seam-geometry.json").write_text(json.dumps(dict(slices=seam_slices,contacts=seam_contacts)),encoding="utf-8")
print(f"{len(pairs)} shared-cut contacts of at least 40 mm²",flush=True)
if plan_pins:
    pin_contacts.sort(key=lambda p:(p["a"],p["b"],p["axis"],p["cut"]))
    (work/"pin-contacts.json").write_text(json.dumps(pin_contacts),encoding="utf-8")

