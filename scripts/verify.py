import bpy
import bmesh
import json
import numpy as np
import os
import struct
from collections import Counter
from mathutils.bvhtree import BVHTree

work=os.environ["STL_SPLIT_WORK"]
stl=os.path.join(work,"exploded.stl")
meta=json.load(open(os.path.join(work,"parts.json"),encoding="utf-8"))
rows=meta["parts"]
limits={m["name"]: m["xyz"] for m in meta["machines"]}
bpy.ops.wm.stl_import(filepath=stl, use_mesh_validate=False)
bm=bmesh.new()
bm.from_mesh(bpy.context.object.data)
assert all(e.is_manifold and e.is_contiguous for e in bm.edges), "Open edge or inconsistent orientation"
assert all(v.is_manifold for v in bm.verts), "Nonmanifold vertex"
flat_faces=[f for f in bm.faces if f.calc_area() == 0]
print("BMesh reported tiny faces",len(flat_faces),flush=True)
if flat_faces:
    tris64=np.array([[tuple(v.co) for v in f.verts] for f in flat_faces],dtype=np.float64)
    diffs=tris64[:,[1,2,0]]-tris64
    edges=np.linalg.norm(diffs,axis=2)
    cross=np.linalg.norm(np.cross(diffs[:,0],-diffs[:,2]),axis=1)
    print("Smallest edges",np.quantile(edges.min(axis=1),[0,.25,.5,.75,1]),
          "longest edges",np.quantile(edges.max(axis=1),[0,.5,1]),
          "double areas",np.quantile(cross,[0,.25,.5,.75,1]),flush=True)
    assert np.all(cross>0)
pending=set(bm.verts)
observed=[]
while pending:
    v=pending.pop()
    stack=[v]
    verts=[tuple(v.co)]
    faces=0
    while stack:
        v=stack.pop()
        faces+=len(v.link_faces)
        for e in v.link_edges:
            w=e.other_vert(v)
            if w in pending:
                pending.remove(w)
                stack.append(w)
                verts.append(tuple(w.co))
    xyz=np.array(verts)
    observed.append((xyz.min(axis=0), xyz.max(axis=0), faces//3))
planned=[(np.array(row["exported_lo"]),np.array(row["exported_hi"]),row["faces"]) for row in rows]
assert len(observed)==len(planned), (len(observed),len(planned))
for exp in planned:
    assert sum(np.array_equal(obs[0],exp[0]) and np.array_equal(obs[1],exp[1]) and obs[2]==exp[2] for obs in observed)==1
bm.free()
dt=np.dtype([("normal","<f4",3),("v","<f4",(3,3)),("attr","<u2")])
with open(stl,"rb") as f:
    f.read(80)
    n=struct.unpack("<I", f.read(4))[0]
    raw=np.fromfile(f,dtype=dt)
assert len(raw)==n==sum(row["faces"] for row in rows)
start=0
bvh={}
solid_vol=0
for row in rows:
    tri=raw['v'][start:start+row['faces']]
    start+=row["faces"]
    a,b,c=tri.astype(float).transpose(1,0,2)
    vol=np.einsum('ij,ij->',a,np.cross(b,c))/6
    assert vol>0
    solid_vol+=vol
    row["volume_after_export"]=float(vol)
    dims=np.ptp(tri.reshape(-1,3).astype(float),axis=0)
    order=["XYZ".index(axis) for axis in row["axis_order"]]
    assert sorted(order)==[0,1,2]
    assert np.all(dims[order]<=limits[row["machine"]]), (row["id"],dims[order])
    assert np.array_equal(dims[order],row["print_dims"])
    row["checked_dims"]=dims.tolist()
    row["tri"]=tri
close_pairs=0
min_gaps=[]
for i,row in enumerate(rows):
    separation=[]
    for other in rows[i+1:]:
        sep=np.maximum(np.array(row['exported_lo'])-other['exported_hi'],
                       np.array(other['exported_lo'])-row['exported_hi'])
        if np.max(sep)>0:
            separation.append(float(np.max(sep)))
            continue
        close_pairs+=1
        for item in (row,other):
            if item["id"] not in bvh:
                uv, idx=np.unique(item["tri"].reshape(-1,3),axis=0,return_inverse=True)
                bvh[item["id"]]=BVHTree.FromPolygons(uv.tolist(),idx.reshape(-1,3).tolist(),all_triangles=True)
        assert not bvh[row['id']].overlap(bvh[other['id']]), (row['id'],other['id'],"overlap")
    if separation:
        min_gaps.append(min(separation))
delta=solid_vol-meta["input_volume"]
assert abs(delta)<max(.001,2e-6*meta["input_volume"]),(delta,solid_vol)
print("VERIFIED",Counter(row['machine'] for row in rows), "components",len(observed),"triangles",n,
      "volume drift mm^3",round(delta,3), "least positive axis gap",round(min(min_gaps),3) if min_gaps else None,
      "overlapping box pairs",close_pairs, flush=True)
summary = {
    "parts": len(observed),
    "counts": dict(Counter(row["machine"] for row in rows)),
    "triangles": int(n),
    "solid_volume_delta_mm3": float(delta),
    "minimum_longest_edge_mm": min(max(r["checked_dims"]) for r in rows),
    "possible_offcuts": [r["id"] for r in rows if r["small"]],
    "orientation_changes": dict(Counter(r["machine"] for r in rows if r["axis_order"] != "XYZ")),
}
for row in rows:
    del row["tri"]
meta["verification"] = summary
with open(os.path.join(work,"parts.json"),"w",encoding="utf-8") as f:
    json.dump(meta,f,ensure_ascii=False,indent=2)
