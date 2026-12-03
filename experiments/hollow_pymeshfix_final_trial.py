from __future__ import annotations

import mapbox_earcut
import numpy as np
import pyvista as pv
import trimesh
from scipy.ndimage import binary_fill_holes, distance_transform_edt, label
from shapely.geometry import Polygon

from dental_model_builder.pipeline import _boundary_edges, _boundary_loops, _signed_area_xy


def polydata(mesh: trimesh.Trimesh) -> pv.PolyData:
    packed = np.column_stack([np.full(len(mesh.faces), 3, dtype=np.int64), mesh.faces]).ravel()
    return pv.PolyData(np.asarray(mesh.vertices), packed).triangulate()


def normalized_breaks(points: np.ndarray) -> np.ndarray:
    lengths = np.linalg.norm(np.roll(points, -1, axis=0) - points, axis=1)
    return np.concatenate([[0.0], np.cumsum(lengths) / max(float(lengths.sum()), 1e-12)])


def zipper(first_ids, first_points, second_ids, second_points):
    a = normalized_breaks(first_points); b = normalized_breaks(second_points)
    faces=[]; i=0; j=0
    while i < len(first_ids) or j < len(second_ids):
        na = a[i+1] if i < len(first_ids) else float('inf')
        nb = b[j+1] if j < len(second_ids) else float('inf')
        ai=int(first_ids[i % len(first_ids)]); bj=int(second_ids[j % len(second_ids)])
        if na <= nb:
            faces.append([ai,int(first_ids[(i+1)%len(first_ids)]),bj]); i+=1
        else:
            faces.append([ai,int(second_ids[(j+1)%len(second_ids)]),bj]); j+=1
    return faces


def resample(points: np.ndarray, count: int=128) -> np.ndarray:
    lengths=np.linalg.norm(np.roll(points,-1,axis=0)-points,axis=1); total=float(lengths.sum())
    br=np.concatenate([[0.0],np.cumsum(lengths)])/max(total,1e-12); t=np.arange(count)/count
    k=np.clip(np.searchsorted(br,t,side='right')-1,0,len(points)-1); u=(t-br[k])/np.maximum(br[k+1]-br[k],1e-12)
    return points[k]+u[:,None]*(points[(k+1)%len(points)]-points[k])


def main():
    outer=trimesh.load_mesh('make_solid_trial/new_pymeshfix_solid.stl',process=True)
    scan=trimesh.load_mesh('new_trimmed_diagnostic.stl',process=True)
    final_bottom=float(scan.bounds[0,2]-4.0); pitch=0.35; wall=3.0
    mask=polydata(outer).voxelize_binary_mask(spacing=(pitch,pitch,pitch),foreground_value=1,background_value=0)
    occ=np.asarray(mask.point_data.active_scalars).reshape(mask.dimensions,order='F').astype(bool)
    occ=np.pad(occ,2,mode='constant',constant_values=False)
    dist=distance_transform_edt(occ,sampling=pitch); core=occ & (dist>=wall)
    labels,count=label(core)
    if count>1:
        sizes=np.bincount(labels.ravel()); sizes[0]=0; core=labels==int(np.argmax(sizes))
    # Preserve the anatomical inner ceiling, but extend every valid cavity
    # column downward so the final plane intersects one stable U-shaped loop.
    footprint=binary_fill_holes(np.any(core,axis=2))
    footprint_labels,footprint_count=label(footprint)
    if footprint_count>1:
        footprint_sizes=np.bincount(footprint_labels.ravel()); footprint_sizes[0]=0
        footprint=footprint_labels==int(np.argmax(footprint_sizes))
    z_indices=np.arange(core.shape[2],dtype=np.int32)[None,None,:]
    highest=np.where(core & footprint[:,:,None],z_indices,-1).max(axis=2)
    cavity=occ & footprint[:,:,None] & (highest[:,:,None]>=0) & (z_indices<=highest[:,:,None])
    origin=np.asarray(mask.origin)-np.asarray(mask.spacing)*2.0
    grid=pv.ImageData(dimensions=cavity.shape,spacing=mask.spacing,origin=tuple(origin))
    grid.point_data['core']=cavity.astype(np.uint8).ravel(order='F')
    surf=grid.contour([0.5],scalars='core').triangulate().smooth_taubin(n_iter=18,pass_band=0.10,boundary_smoothing=False,feature_smoothing=False).triangulate()
    sf=np.asarray(surf.faces,dtype=np.int64).reshape((-1,4))[:,1:4]
    inner=trimesh.Trimesh(np.asarray(surf.points),sf,process=False)
    outer_cut=outer.slice_plane([0,0,final_bottom],[0,0,1],cap=False)
    inner_cut=inner.slice_plane([0,0,final_bottom],[0,0,1],cap=False)
    for mesh in (outer_cut,inner_cut):
        mesh.merge_vertices(digits_vertex=7); mesh.remove_unreferenced_vertices()
    outer_parts=outer_cut.split(only_watertight=False)
    inner_parts=inner_cut.split(only_watertight=False)
    outer_cut=max(outer_parts,key=lambda q:len(q.faces))
    inner_cut=max(inner_parts,key=lambda q:len(q.faces))
    outer_cut.remove_unreferenced_vertices(); inner_cut.remove_unreferenced_vertices()
    outer_loops=_boundary_loops(outer_cut); inner_loops=_boundary_loops(inner_cut)
    print('cut loops',len(outer_loops),len(inner_loops),flush=True)
    if len(outer_loops) != 1 or len(inner_loops) != 1:
        raise RuntimeError('final cut must contain exactly one outer and one inner loop')
    ol=max(outer_loops,key=lambda q:abs(_signed_area_xy(outer_cut.vertices[q]))).copy()
    il=max(inner_loops,key=lambda q:abs(_signed_area_xy(inner_cut.vertices[q]))).copy()
    ov=np.asarray(outer_cut.vertices,dtype=float).copy(); iv=np.asarray(inner_cut.vertices,dtype=float).copy(); ov[ol,2]=final_bottom; iv[il,2]=final_bottom
    oxy=ov[ol,:2]; ixy=iv[il,:2]
    op=Polygon(oxy); ip=Polygon(ixy)
    print('polygons',op.is_valid,ip.is_valid,'nested',op.buffer(1e-5).contains(ip),flush=True)
    if not op.is_valid or not ip.is_valid or not op.buffer(1e-5).contains(ip): raise RuntimeError('unsafe contours')
    if _signed_area_xy(oxy) < 0:
        ol=ol[::-1]; oxy=oxy[::-1]
    if _signed_area_xy(ixy) > 0:
        il=il[::-1]; ixy=ixy[::-1]
    annulus=Polygon(oxy,[ixy])
    if not annulus.is_valid or annulus.area <= 1e-8:
        raise RuntimeError('invalid annular bottom')
    offset=len(ov); vertices=np.vstack([ov,iv])
    ring_xy=np.vstack([oxy,ixy])
    ring_ends=np.asarray([len(oxy),len(oxy)+len(ixy)],dtype=np.uint32)
    local_faces=mapbox_earcut.triangulate_float64(ring_xy,ring_ends).reshape((-1,3))
    ring_ids=np.concatenate([ol,il+offset])
    rim_faces=ring_ids[local_faces]
    z_cross=np.cross(vertices[rim_faces[:,1]]-vertices[rim_faces[:,0]],vertices[rim_faces[:,2]]-vertices[rim_faces[:,0]])[:,2]
    if float(np.median(z_cross)) > 0:
        rim_faces=rim_faces[:,::-1]
    faces=np.vstack([np.asarray(outer_cut.faces),np.asarray(inner_cut.faces)[:,::-1]+offset,rim_faces])
    result=trimesh.Trimesh(vertices,faces,process=False); result.merge_vertices(digits_vertex=7); result.update_faces(result.nondegenerate_faces(height=1e-9)); result.update_faces(result.unique_faces()); result.remove_unreferenced_vertices(); trimesh.repair.fix_normals(result,multibody=True)
    print('result faces',len(result.faces),'components',len(result.split(only_watertight=False)),'watertight',result.is_watertight,'winding',result.is_winding_consistent,'edges',len(_boundary_edges(result)),flush=True)
    result.export('make_solid_trial/new_pymeshfix_hollow_final_trial.stl')

if __name__=='__main__': main()