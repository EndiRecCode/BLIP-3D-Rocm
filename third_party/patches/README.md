# TRELLIS.2 patch

`third_party/TRELLIS.2` is the upstream [microsoft/TRELLIS.2](https://github.com/microsoft/TRELLIS.2)
repository (MIT) pinned at `5565d24`. `trellis2-blip3d.patch` holds the BLIP-3D changes on top of it;
`tools/setup_third_party.sh` checks out the submodule and applies the patch.

What the patch changes:

- `trellis2/modules/...`, `trellis2/models/sparse_structure_flow.py`: attention-mask plumbing for
  variable-length VLM cross-attention conditioning, and the fused norm-modulate / gate-residual kernels
  (`FUSED_MODULATE=1`).
- `data_toolkit/...`: data-pipeline changes used by `data_toolkit/` (see its README).
- `o-voxel/`: build tweak, and `alphaMode BLEND` on GLB export when the predicted alpha is translucent.

The separate `trellis2-rocm.patch` adds inference-only dispatch adapters for portable sparse convolution, attention, and mesh decoding. Apply with `bash tools/setup_third_party.sh --portable`. It does not modify the pinned submodule or original BLIP patch in Git. See [ROCm guide](../../docs/ROCM.md).
