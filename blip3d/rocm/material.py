"""A native-extension-free GLB baker. Each triangle receives a small independent PBR tile."""
import itertools
import math
import numpy as np
import torch
from PIL import Image
import trimesh

from .ops import Index, sample_material


def export(mw, path):
    if not mw.faces.numel() or not mw.attrs.numel():
        raise ValueError("cannot export a textured mesh without faces and voxel materials")
    out = trimesh.Scene()
    idx = Index(mw.coords, mw.voxel_shape[-3:])
    # A 4x4 tile has sample corners at (1,1), (2,1), (1,2); the outer ring
    # duplicates edge values to reduce bilinear bleed. Tile atlas, not UV remeshing.
    tile, per_side = 4, 256
    colors = []
    for v in mw.vertices.split(32768):
        colors.append(sample_material(mw, v, idx).clamp(0,1).cpu().numpy())
    attrs = np.concatenate(colors)
    verts = mw.vertices.detach().cpu().numpy()[:, [0,2,1]].copy()
    verts[:,2] *= -1
    faces = mw.faces.detach().cpu().numpy()
    for first in range(0,len(faces),per_side**2):
        page = faces[first:first+per_side**2]
        n=len(page)
        width=min(per_side,max(1,math.ceil(math.sqrt(n))))
        height=math.ceil(n/width)
        ix, iy = np.arange(n)%width, np.arange(n)//width
        ts=(height*tile,width*tile)
        rgba=np.zeros((*ts,4),dtype=np.uint8)
        mr=np.zeros((*ts,3),dtype=np.uint8)
        vals=attrs[page]
        for y,x in itertools.product(range(tile), repeat=2):
            b,c=np.clip([x-1,y-1],0,1).astype(np.float32)
            if b+c>1: b,c=0.5,0.5
            s=np.rint(255*((1-b-c)*vals[:,0]+b*vals[:,1]+c*vals[:,2])).astype(np.uint8)
            u,v=iy*tile+y,ix*tile+x
            rgba[u,v,:3]=s[:,mw.layout["base_color"]]
            rgba[u,v,3:4]=s[:,mw.layout["alpha"]]
            mr[u,v,1:2]=s[:,mw.layout["roughness"]]
            mr[u,v,2:3]=s[:,mw.layout["metallic"]]
        uv=np.stack([ix*tile,iy*tile],axis=1)[:,None,:]+np.array([[1.5,1.5],[2.5,1.5],[1.5,2.5]])
        uv=uv/[ts[1],ts[0]]
        uv[:,:,1]=1-uv[:,:,1]
        material=trimesh.visual.material.PBRMaterial(baseColorTexture=Image.fromarray(rgba),
            metallicRoughnessTexture=Image.fromarray(mr), metallicFactor=1., roughnessFactor=1.,
            alphaMode="BLEND" if np.any(vals[:,:,mw.layout["alpha"]]<0.98) else "OPAQUE", doubleSided=True)
        m=trimesh.Trimesh(vertices=verts[page].reshape(-1,3),faces=np.arange(3*n).reshape(-1,3),
            process=False,visual=trimesh.visual.TextureVisuals(uv=uv.reshape(-1,2),material=material))
        out.add_geometry(m,geom_name=f"surface_{first}")
    out.export(path,file_type="glb")
    return path
