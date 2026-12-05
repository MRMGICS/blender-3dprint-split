
import json
import os
from pathlib import Path
from itertools import combinations
import bmesh
import numpy as np
from mathutils.bvhtree import BVHTree

work=Path(os.environ["LABEL_WORK"])
rows=json.loads((work/"labels.json").read_text(encoding="utf-8"))
report=json.loads(Path(os.environ["LABEL_REPORT"]).read_text(encoding="utf-8"))
limits={m["name"]:m["xyz"] for m in report.get("machines",[
    {"name":"A1","xyz":[250,250,220]},{"name":"P2S","xyz":[250,250,245]}])}
sources={r["id"]:r for r in rows}
objects={}
for row in rows:
    pid=row["id"]
    with np.load(work/f"{pid:03d}.npz") as part:
        v,f,anchor=(part[k] for k in ("vertices","triangles","anchor"))
    assert np.isfinite(v).all() and len(f)==row["new_faces"]
    pts=v[f].astype(float)
    normal=np.cross(pts[:,1]-pts[:,0],pts[:,2]-pts[:,0])
    assert np.all(np.linalg.norm(normal,axis=1)>0),(pid,"zero area")
    box=np.array([v.min(axis=0),v.max(axis=0)],dtype=float)+anchor
    assert np.max(np.abs(box-[row["exported_lo"],row["exported_hi"]]))<.001,(pid,"bounds changed")
    if "axis_order" in row:
        axes=["XYZ".index(ax) for ax in row["axis_order"]]
        assert np.all(np.ptp(box,axis=0)[axes]<=np.array(limits[row["machine"]])+.0001),pid
    else:
        assert np.all(np.sort(np.ptp(box,axis=0))<=np.sort(limits[row["machine"]])+.0001),pid
    mesh=bmesh.new()
    try:
        vert=[mesh.verts.new(co) for co in v.tolist()]
        for ids in f:
            mesh.faces.new([vert[i] for i in ids])
        assert all(e.is_manifold and e.is_contiguous for e in mesh.edges),pid
        assert all(p.is_manifold for p in mesh.verts),pid
        remaining=set(mesh.verts)
        stack=[remaining.pop()]
        while stack:
            point=stack.pop()
            for edge in point.link_edges:
                other=edge.other_vert(point)
                if other in remaining:
                    remaining.remove(other)
                    stack.append(other)
        assert not remaining and mesh.calc_volume(signed=True)>0,pid
    finally:
        mesh.free()
    keys={(m["peer"],m["axis"],m["cut"],m["sign"]) for m in row["known_adjacencies"]}
    for mark in row["adjacent_marks"]:
        peer,ax,cut,sign=(mark[k] for k in ("peer","axis","cut","sign"))
        assert (peer,ax,cut,sign) in keys and peer!=pid,pid
        assert any(m["peer"]==pid and m["axis"]==ax and m["cut"]==cut and m["sign"]==-sign
                   for m in sources[peer]["known_adjacencies"]),pid
        assert mark["arrow"][ax]*sign>.23 and (cut-mark["center"][ax])*sign>6,pid
        assert mark["added"]>0,pid
    for mark in row.get("seam_marks",[]):
        peer,ax,cut,sign=(mark[k] for k in ("peer","axis","cut","sign"))
        assert (peer,ax,cut,sign) in keys and peer!=pid,pid
        assert any(m["peer"]==pid and m["axis"]==ax and m["cut"]==cut and m["sign"]==-sign
                   for m in sources[peer]["known_adjacencies"]),pid
        assert abs(mark["center"][ax]-cut)<.01,(pid,"seam mark off cut plane")
        assert mark["removed_volume_mm3"]>0 and mark["depth_mm"]>0 and mark["self_height"]>0,pid
    objects[pid]=(box,anchor)
trees={}
for (a,(ab,aa)),(b,(bb,ba)) in combinations(objects.items(),2):
    if max(np.maximum(ab[0]-bb[1],bb[0]-ab[1]))>0:
        continue
    for pid,anchor in ((a,aa),(b,ba)):
        if pid not in trees:
            with np.load(work/f"{pid:03d}.npz") as mesh:
                trees[pid]=BVHTree.FromPolygons((mesh["vertices"].astype(float)+anchor).tolist(),
                                              mesh["triangles"].tolist(),all_triangles=True)
    assert not trees[a].overlap(trees[b]),(a,b,"overlapping solids")
print(f"{len(rows)} closed, separately connected objects with valid printer envelopes",flush=True)


