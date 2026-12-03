
import bpy
import bmesh
import json
import math
import numpy as np
import os
import struct
import time
from collections import Counter
from pathlib import Path
from mathutils import Vector
from mathutils.bvhtree import BVHTree

work = Path(os.environ["LABEL_WORK"])
meta = json.loads(Path(os.environ["LABEL_REPORT"]).read_text(encoding="utf-8"))
inputs = meta["parts"]
origin = np.array(meta["origin"], dtype=float)
DT = np.dtype([("normal", "<f4", 3), ("v", "<f4", (3, 3)), ("attr", "<u2")])
raw = np.fromfile(os.environ["LABEL_SPLIT"], dtype=DT, offset=84)

t0 = time.monotonic()
RNG = np.random.default_rng(551)
Z = Vector((0, 0, 1))


def indexed(tris):
    v, inverse = np.unique(tris.reshape(-1, 3), axis=0, return_inverse=True)
    return v, inverse.reshape(-1, 3)


def edges_for(tri):
    edges = tri[:, [0, 1, 1, 2, 2, 0]].reshape(-1, 2)
    signed = np.sign(edges[:, 1] - edges[:, 0])
    edges.sort(axis=1)
    order = np.lexsort((edges[:, 1], edges[:, 0]))
    edges, signed = edges[order], signed[order]
    uniq = np.flatnonzero(np.r_[True, np.any(edges[1:] != edges[:-1], axis=1)])
    counts = np.diff(np.r_[uniq, len(edges)])
    return edges[uniq], int(np.count_nonzero((counts != 2) | (np.add.reduceat(signed, uniq) != 0)))


def groups(edges, vertex_count):
    seeds = np.arange(vertex_count, dtype=np.int32)
    while True:
        lo, hi = seeds[edges[:,0]], seeds[edges[:,1]]
        if np.array_equal(lo, hi):
            return seeds
        np.minimum.at(seeds, np.maximum(lo, hi), np.minimum(lo, hi))
        while not np.array_equal(seeds, seeds[seeds]):
            seeds = seeds[seeds]


def mesh_volume(v, tri):
    a, b, c = v[tri].astype(float).transpose(1,0,2)
    return float(np.einsum("ij,ij->", a, np.cross(b,c))/6)


def tree(v, tri):
    return BVHTree.FromPolygons(v.tolist(), tri.tolist(), all_triangles=True)


bpy.ops.wm.stl_import(filepath=os.environ["LABEL_SOURCE"], use_mesh_validate=True)
source_mesh = bpy.context.object.data
source_v = np.empty(len(source_mesh.vertices)*3,dtype=np.float32)
source_mesh.vertices.foreach_get("co",source_v)
source_v = (source_v.reshape(-1,3).astype(float)-origin).astype(np.float32)
source_mesh.calc_loop_triangles()
source_tri = np.empty(len(source_mesh.loop_triangles)*3,dtype=np.int32)
source_mesh.loop_triangles.foreach_get("vertices",source_tri)
source_tri = source_tri.reshape(-1,3)
source_edges, source_bad = edges_for(source_tri)
if source_bad:
    raise ValueError("Original source must be closed and consistently oriented")
source_groups = groups(source_edges, len(source_v))[source_tri[:,0]]
inner_faces = []
for key in np.unique(source_groups):
    faces = source_tri[source_groups == key]
    if mesh_volume(source_v, faces) < 0:
        inner_faces.append(faces)


class NoInnerWall:
    def find_nearest(self, *_args):
        return None, None, None, None


interior = tree(source_v, np.concatenate(inner_faces)) if inner_faces else NoInnerWall()
print("Input solids and void surfaces identified", flush=True)

font_path = os.environ.get("LABEL_FONT")
font = bpy.data.fonts.load(font_path) if font_path else None
font_curve = bpy.data.curves.new("ID", "FONT")
if font is not None:
    font_curve.font = font
font_curve.body = "000"
font_curve.resolution_u = 4
font_curve.fill_mode = "BOTH"
font_obj = bpy.data.objects.new("Glyph", font_curve)
bpy.context.collection.objects.link(font_obj)

target = bpy.data.objects.new("Section", bpy.data.meshes.new("Empty section"))
tool = bpy.data.objects.new("Stamp", bpy.data.meshes.new("Empty stamp"))
bpy.context.collection.objects.link(target)
bpy.context.collection.objects.link(tool)
modifier = target.modifiers.new("Print label", "BOOLEAN")
modifier.object = tool
modifier.operation = "UNION"
modifier.solver = "MANIFOLD"


def cross2(a,b):
    return a[...,0]*b[...,1]-a[...,1]*b[...,0]


def planar_glyph(identifier):
    font_curve.body = identifier if isinstance(identifier, str) else f"{identifier:03d}"
    depsgraph = bpy.context.evaluated_depsgraph_get()
    mesh = bpy.data.meshes.new_from_object(font_obj.evaluated_get(depsgraph))
    bm = bmesh.new()
    bm.from_mesh(mesh)
    bmesh.ops.remove_doubles(bm, verts=list(bm.verts), dist=1e-6)
    bmesh.ops.triangulate(bm, faces=list(bm.faces))
    bm.verts.index_update()
    v = np.array([v.co[:2] for v in bm.verts], dtype=float)
    tri = np.array([[v.index for v in face.verts] for face in bm.faces])
    bm.free()
    bpy.data.meshes.remove(mesh)
    assert np.all(cross2(v[tri[:,1]]-v[tri[:,0]], v[tri[:,2]]-v[tri[:,0]]) > 0)
    v -= (v.min(axis=0)+v.max(axis=0))/2
    v /= np.ptp(v[:,1])
    return v, tri


def stamp_geometry(glyph, height, arrow):
    v, f = glyph
    v, f = v*height, f.copy()
    if arrow:
        arrow_verts = np.array([[-1.25,-5],[1.25,-5],[1.25,0],[4,0],[0,5],[-4,0],[-1.25,0]])
        arrow_verts[:,0] += v[:,0].max()+8
        extra_tri = np.array([[0,1,2],[0,2,6],[5,6,4],[6,2,4],[2,3,4]])+len(v)
        v = np.vstack([v,arrow_verts])
        f = np.vstack([f,extra_tri])
        v -= (v.min(axis=0)+v.max(axis=0))/2
    # One midpoint subdivision makes the stamp follow curvature along its longest edges.
    points = v.tolist()
    mids = {}
    def midpoint(a, b):
        edge = tuple(sorted((a,b)))
        if edge not in mids:
            mids[edge] = len(points)
            points.append(((v[a]+v[b])/2).tolist())
        return mids[edge]
    tris = []
    for a,b,c in f:
        ab,bc,ca = midpoint(a,b),midpoint(b,c),midpoint(c,a)
        tris.extend([(a,ab,ca),(ab,b,bc),(ca,bc,c),(ab,bc,ca)])
    return np.array(points), np.array(tris)


def basis(n):
    up = Z-n*n.z
    alignment = up.length
    if alignment < .23:
        seed = Vector((-.7,-.7,0))
        up = seed - n * seed.dot(n)
    up.normalize()
    return up.cross(n).normalized(), up, alignment


def set_mesh(obj, verts, faces):
    mesh = bpy.data.meshes.new(obj.name)
    mesh.from_pydata(verts.tolist(), [], faces)
    old = obj.data
    obj.data = mesh
    if old is not None:
        bpy.data.meshes.remove(old)


def exact_hit(c, n, r, u, pt, radius, part_tree):
    hit, normal, _, _ = part_tree.ray_cast(c+r*float(pt[0])+u*float(pt[1])+n*radius, -n, 2*radius)
    if hit is None or normal.dot(n) < .72:
        return None
    return hit, normal


def search(points, normals, areas, rebased):
    inner_pool = []
    npoints = len(points)
    # Face centroids span the two source cavity surfaces and any existing cutting planes.
    for i in range(npoints):
        n = Vector(normals[i])
        p = Vector(points[i])
        if n.length < .99:
            continue
        q, qn, _, dist = interior.find_nearest(p+rebased, .045)
        if q is not None and qn.dot(n) > .90:
            inner_pool.append((i, areas[i]))

    def make_candidates(pool):
        if not pool:
            return []
        pool.sort(key=lambda item: -item[1])
        ordered = pool[:40]
        rest = pool[40:]
        if rest:
            ordered += [rest[i] for i in RNG.choice(len(rest), min(180,len(rest)), replace=False)]
        candidates = []
        grid = set()
        for i,a in ordered:
            key = tuple(round(float(c)/4) for c in points[i])
            if key in grid:
                continue
            grid.add(key)
            c = Vector(points[i])
            n = Vector(normals[i])
            r,u,alignment = basis(n)
            candidates.append((c,n,r,u,alignment,a))
        return candidates

    return make_candidates(inner_pool)


def plan(candidates, glyph_points, mode, arrow, radius, margin, part_tree, rebased, axis_z, max_results=8):
    width = np.ptp(glyph_points,axis=0)[0]
    height = np.ptp(glyph_points,axis=0)[1]
    dx,dy = width/2+margin,height/2+margin
    grid = [(x*dx,y*dy) for x,y in [(0,0),(-1,-1),(-1,1),(1,-1),(1,1),(0,-1),(0,1),(-1,0),(1,0),
            (-.5,-.5),(.5,.5),(-.5,.5),(.5,-.5),(-.5,1),(.5,-1),(-1,.5),(1,-.5)]]
    good = []
    for c,n,r,u,align,area in candidates:
        if arrow and align < .43:
            continue
        depths=[]
        for xy in grid:
            result = exact_hit(c,n,r,u,xy,radius,part_tree)
            if result is None:
                break
            hit, normal=result
            if mode=="inner":
                q, qn, _, _ = interior.find_nearest(hit+rebased,.055)
                if q is None or qn.dot(normal) < .87:
                    break
            elif abs((hit-c).dot(n)) > .02 or normal.dot(n) < .99999:
                break
            depths.append((hit-c).dot(n))
        else:
            spread=max(depths)-min(depths)
            if spread > radius - .5:
                continue
            # Prefer legible, nearly flat areas and surfaces that can face up when printing.
            flat_cost = spread+.17*(depths[0]-min(depths))
            up_cost = .23*max(0.0,.3-abs(n[axis_z]))
            score=flat_cost+up_cost-.003*math.log1p(area)
            good.append((score,c,n,r,u))
    return sorted(good,key=lambda record:record[0])[:max_results]


def recover(v, tri, pts, plane, mode, part_tree, rebased, primary_limit):
    _,c,n,r,u = plane
    top, bottom = (.75, -.96) if mode == "inner" else (.95, -.65)
    face_points=[]
    for pt in pts:
        result = exact_hit(c,n,r,u,pt,6.,part_tree)
        if result is None:
            return None
        hit, normal=result
        if mode=="inner":
            q,qn,_,_ = interior.find_nearest(hit+rebased,.055)
            if q is None or qn.dot(normal) < .87:
                return None
        elif abs((hit-c).dot(n)) > .02:
            return None
        face_points.append(hit)
    base = np.array([list(p+n*bottom) for p in face_points])
    cap = np.array([list(p+n*top) for p in face_points])
    count = len(pts)
    boundary=np.concatenate([tri[:,[0,1]],tri[:,[1,2]],tri[:,[2,0]]])
    keys=np.sort(boundary,axis=1)
    _, ids, seen=np.unique(keys,axis=0,return_index=True,return_counts=True)
    faces=[list(x) for x in tri[:,::-1]] + [list(x) for x in tri+count]
    for a,b in boundary[ids[seen==1]]:
        faces.append([a,b,b+count,a+count])
    set_mesh(tool, np.vstack([base,cap]), faces)
    modifier.operation = "UNION" if mode=="inner" else "DIFFERENCE"
    modifier.solver = "MANIFOLD"
    dg=bpy.context.evaluated_depsgraph_get()
    evaluated=target.evaluated_get(dg)
    output=evaluated.to_mesh()
    try:
        out_v=np.empty(len(output.vertices)*3,dtype=np.float32)
        output.vertices.foreach_get("co",out_v)
        out_v=out_v.reshape(-1,3)
        output.calc_loop_triangles()
        out_f=np.empty(len(output.loop_triangles)*3,dtype=np.int32)
        output.loop_triangles.foreach_get("vertices",out_f)
        out_f=out_f.reshape(-1,3)
    finally:
        evaluated.to_mesh_clear()
    if not len(out_f):
        return None
    e, bad=edges_for(out_f)
    if bad or len(np.unique(groups(e,len(out_v))))!=1:
        return None
    fverts=out_v[out_f].astype(float)
    if not np.all(np.linalg.norm(np.cross(fverts[:,1]-fverts[:,0], fverts[:,2]-fverts[:,0]),axis=1)>0):
        return None
    width=np.ptp(out_v.astype(float),axis=0)
    if np.any(np.sort(width)-primary_limit > 1e-5):
        return None
    if np.max(np.abs(out_v.min(axis=0)-v.min(axis=0))) > .001 or np.max(np.abs(out_v.max(axis=0)-v.max(axis=0))) > .001:
        return None
    return out_v,out_f,np.array(c),np.array(n)


def main():
    machine_boxes = {m["name"]:m["xyz"] for m in meta.get("machines",[{"name":"A1","xyz":[250,250,220]},{"name":"P2S","xyz":[250,250,245]}])}
    offset = 0
    result_rows=[]
    for row in inputs:
        identifier=row["id"]
        segment=raw["v"][offset:offset+row["faces"]]
        offset+=row["faces"]
        assert np.array_equal(segment.reshape(-1,3).min(axis=0),row["exported_lo"])
        assert np.array_equal(segment.reshape(-1,3).max(axis=0),row["exported_hi"])
        anchor=np.rint((segment.reshape(-1,3).min(axis=0).astype(float)+segment.reshape(-1,3).max(axis=0))/2)
        rebased=Vector(anchor-np.array(row["shift"]))
        v,faces=indexed((segment.astype(float)-anchor).astype(np.float32))
        part_lo,part_hi=v.min(axis=0),v.max(axis=0)
        axis_z="XYZ".index(row["axis_z"])
        machine_limit=np.sort(machine_boxes[row["machine"]])
        original_volume=mesh_volume(v,faces)
        base_tree=tree(v,faces)
        tris=v[faces].astype(float)
        points=tris.mean(axis=1)
        normal_vec=np.cross(tris[:,1]-tris[:,0],tris[:,2]-tris[:,0])
        areas=np.linalg.norm(normal_vec,axis=1)
        normals=normal_vec/areas[:,None]
        inside=search(points, normals, areas, rebased)
        set_mesh(target,v,faces.tolist())
        glyph=planar_glyph(identifier)
        solution=None
        shape_modes = [
            ("inner", inside, 14, True, 4.5),
            ("inner", inside, 14, False, 4.5),
            ("inner", inside, 12, True, 2.3),
            ("inner", inside, 12, False, 2.3),
            ("inner", inside, 10, False, 1.7),
            ("inner", inside, 9, False, 1.3),
        
        ]
        for mode, pool, height, arrow, margin in shape_modes:
            if not pool:
                continue
            glyph_v,glyph_tri=stamp_geometry(glyph,height,arrow)
            fill_area=cross2(glyph_v[glyph_tri[:,1]]-glyph_v[glyph_tri[:,0]],glyph_v[glyph_tri[:,2]]-glyph_v[glyph_tri[:,0]]).sum()/2
            candidates=plan(pool,glyph_v,mode,arrow,6.,margin,base_tree,rebased,axis_z)
            for plane in candidates:
                result=recover(v,glyph_tri,glyph_v,plane,mode,base_tree,rebased,machine_limit)
                if result is None:
                    continue
                v_out,f_out,c,n=result
                delta=mesh_volume(v_out,f_out)-original_volume
                expect=fill_area*(.75 if mode=="inner" else -.65)
                if abs(delta-expect)>abs(expect)*.27+.025:
                    continue
                solution=(v_out,f_out,c,n,height,mode,arrow,delta)
                break
            if solution is not None:
                break
        if solution is None:
            reason = "no_inner_wall" if not inside else "insufficient_inner_space"
            print(f"{identifier:03d}: no verified inner patch for the part number ({reason})",flush=True)
            np.savez(work/f"{identifier:03d}.npz",vertices=v,triangles=faces,anchor=anchor)
            row.update(label_mode="unplaced",unplaced_reason=reason,label_height=0,label_arrow=False,
                       label_normal=None,label_center=None,new_faces=len(faces),label_volume_mm3=0)
            result_rows.append(row)
            continue
        v_out,f_out,c,n,height,mode,arrow,delta=solution
        print(f"{identifier:03d} {mode} {height}mm arrow {arrow} dV {delta:.3f}, {len(f_out)} triangles; {time.monotonic()-t0:.1f}s",flush=True)
        np.savez(work/f"{identifier:03d}.npz",vertices=v_out,triangles=f_out,anchor=anchor)
        row.update(label_mode=mode,label_height=height,label_arrow=arrow,label_normal=n.tolist(),
                   label_center=(c+np.array(rebased)).tolist(),
                   new_faces=len(f_out),label_volume_mm3=delta)
        result_rows.append(row)
    assert offset==len(raw)
    (work/"labels.json").write_text(json.dumps(result_rows,indent=2),encoding="utf-8")


if __name__ == "__main__":
    main()
