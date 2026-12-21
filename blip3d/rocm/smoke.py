"""We exercise real operator dispatch and the public Pipeline.export, not a checkpoint-backed generation."""
from pathlib import Path
from types import SimpleNamespace
import torch
from torch.nn import functional as F


def smoke(dev, out):
    from blip3d.utils import backend
    backend.setup("eval")
    from trellis2.modules import sparse as sp
    from trellis2.representations import Mesh
    from trellis2.models.sc_vaes.fdg_vae import FlexiDualGridVaeDecoder, flexible_dual_grid_to_mesh
    from blip3d.infer.pipeline import Pipeline
    from blip3d.infer.export import Latents
    from .ops import dual_mesh, Index
    assert flexible_dual_grid_to_mesh is dual_mesh and sp.config.CONV=="portable" and sp.config.ATTN=="sdpa"
    torch.manual_seed(7)
    # An asymmetric, two-batch fixture detects axis reversal and false wrap at coordinate boundaries.
    coords=torch.tensor([[0,0,0,0],[0,0,0,1],[0,0,1,1],[0,0,1,0],[0,2,0,1],[1,0,0,0]],device=dev,dtype=torch.int32)
    feat=torch.randn(len(coords),3,device=dev)
    s=sp.SparseTensor(feat,coords)
    layer=sp.SparseConv3d(3,4,3,bias=True).to(dev)
    outsp=layer(s).feats
    dense=torch.zeros(2,3,3,2,2,device=dev)
    for v,c in zip(feat,coords.tolist()): dense[c[0],:,c[1],c[2],c[3]]=v
    ref=F.conv3d(dense,layer.weight.permute(0,4,1,2,3).contiguous(),layer.bias,padding=1)
    truth=torch.stack([ref[c[0],:,c[1],c[2],c[3]] for c in coords.tolist()])
    torch.testing.assert_close(outsp,truth,rtol=1e-4,atol=1e-5)
    # Unequal sequence lengths test that batch B cannot leak any value to batch A.
    q=torch.randn(5,2,4,device=dev); k=torch.randn(7,2,4,device=dev); v=torch.randn(7,2,4,device=dev)
    a=sp.VarLenTensor(q,[slice(0,2),slice(2,5)])
    b=sp.VarLenTensor(torch.stack([k,v],1),[slice(0,5),slice(5,7)])
    y=sp.sparse_scaled_dot_product_attention(a,b).feats
    ref=torch.cat([F.scaled_dot_product_attention(x.transpose(0,1),u.transpose(0,1),w.transpose(0,1)).transpose(0,1)
                   for x,u,w in zip(q.split([2,3]),k.split([5,2]),v.split([5,2]))])
    torch.testing.assert_close(y,ref,rtol=1e-4,atol=1e-5)
    # Release loader substitute only at the decoder weights boundary, never for GLB IO.
    c=coords[:4]
    # Test the original texels at the exact centres of their material voxels.
    shape=torch.full((4,3),0.5,device=dev)
    flags=torch.zeros(4,3,device=dev,dtype=torch.bool); flags[0,0]=True;flags[-1,1]=True
    weights=torch.tensor([[2],[1],[2],[1]],device=dev)
    class Shape:
        def set_resolution(self,n): self.n=n
        def __call__(self,x,return_subs=True):
            verts,faces=dual_mesh(x.coords[:,1:],x.feats,flags,weights,[[-.5]*3,[.5]*3],grid_size=self.n)
            torch.testing.assert_close(faces.long(),c.new_tensor([[0,1,2],[0,2,3]]).long())
            return [Mesh(verts,faces)],None
    # Four distinct ground-truth RGBA/M/R values, in decoder's [-1,1] domain.
    pbr=torch.tensor([[1.,0.,0.,.1,.9,1.],[0.,1.,0.,.2,.8,.6],[0.,0.,1.,.3,.7,1.],[1.,1.,0.,.4,.6,1.]],device=dev)
    class Texture:
        def __call__(self,x,guide_subs): return x
    pipe=Pipeline.__new__(Pipeline)
    pipe.dec=SimpleNamespace(shape=Shape(),tex=Texture())
    lat=Latents(c,shape,pbr*2-1,{},2)
    with torch.no_grad(): names=pipe.export(lat,str(out))
    assert lat.info["n_faces"]==2 and all(Path(p).exists() for p in names.values())
    # Real reduced-size flow blocks with the production RoPE layout, plus trained-model decoder
    # classes with deterministic test weights. Not a semantic object-generation benchmark.
    from trellis2.models.sparse_structure_flow import SparseStructureFlowModel
    from trellis2.models.structured_latent_flow import SLatFlowModel
    from trellis2.models.sc_vaes.sparse_unet_vae import SparseUnetVaeDecoder
    args=dict(resolution=2,in_channels=3,out_channels=3,model_channels=32,cond_channels=16,
              num_blocks=1,num_heads=2,share_mod=True,qk_rms_norm=True,qk_rms_norm_cross=True,
              pe_mode="rope",dtype="float32")
    t=torch.rand(1,device=dev); cond=torch.randn(1,3,16,device=dev)
    with torch.no_grad():
        for flow_cls in (SparseStructureFlowModel,SLatFlowModel):
            flow=flow_cls(**args).to(dev).eval()
            torch.nn.init.normal_(flow.out_layer.weight,std=.02)
            if flow_cls is SparseStructureFlowModel:
                g=torch.randn(1,3,2,2,2,device=dev)
                z=flow(g,t,cond)
            else:
                z=flow(sp.SparseTensor(torch.randn(4,3,device=dev),c),t,[cond[0]]).feats
            assert torch.isfinite(z).all() and z.norm()>0
        cfg=dict(model_channels=[8],latent_channels=3,num_blocks=[1],block_type=["SparseConvNeXtBlock3d"],
                 block_args=[{}],up_block_type=[])
        sd=FlexiDualGridVaeDecoder(2,**cfg).to(dev).eval()
        td=SparseUnetVaeDecoder(6,pred_subdiv=False,**cfg).to(dev).eval()
        # Guarantee one connected quad independent of generator/library version.
        sd.output_layer.weight.zero_()
        sd.output_layer.bias.copy_(sd.output_layer.bias.new_tensor([0,0,0,1,-1,-1,1]))
        pipe.dec=SimpleNamespace(shape=sd,tex=td)
        l2=Latents(c,torch.randn(4,3,device=dev),torch.randn(4,3,device=dev),{},2)
        from .recovery import write_latents, read_latents
        from blip3d.infer.pipeline import export_decoded
        write_latents(l2, out/"fixture-latents.safetensors")
        saved = read_latents(out/"fixture-latents.safetensors", dev)
        for field in ("coords","shape_raw","tex_raw"):
            torch.testing.assert_close(getattr(saved,field),getattr(l2,field))
        export_decoded(pipe.dec,saved,str(out/"tiny-model"))
        l2=saved
        assert l2.info["n_faces"]==2
