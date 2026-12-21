# ROCm validation: decode, mesh, materials

Use [the ROCm setup guide](ROCM.md) for the launcher and cache. Keep the NVIDIA
path and the current portable ROCm exporter as controls. A GLB that opens is not
evidence of parity. CPU fixtures exercise the code covered by the test, not the
MI300X driver, real decoder checkpoints, or visual quality.

## Replay the portable export on MI300X

Use the **same saved latent file** for the baseline and candidate. Keep the
decoder manifest, checkpoint revisions and hashes, PyTorch/HIP versions, and all
options fixed. Use separate output directories and capture `run.log`,
`stages.jsonl`, and `status.json` before an ephemeral session closes.

```bash
python tools/rocm.py preflight
python tools/rocm.py run \
  --paths "$DECODER_MANIFEST" --resume-latents "$LATENTS" --out "$OUTPUT"
```

This replays decoding and export, not latent sampling. Do not mix 1024³ v1.0 and
v1.1 checkpoints in a comparison attributed to the exporter. For an end-to-end
CUDA/ROCm comparison, use matching checkpoint revisions, inputs, sampler
settings and noise (save it if possible; a seed alone does not guarantee
identical random tensors across backends).

Inspect `shape.glb` first. Count triangles, boundary edges (one incident face),
nonmanifold edges (more than two), and inconsistent winding on two-face edges.
When comparing GLBs with material-driven vertex duplication, measure topology
on the same raw pre-export indices, or document exactly how you weld duplicates.
Compare a fixed set of opaque silhouette views. Then compare material channels
at the same positions and UV/bake settings. Do not infer closed geometry from
the textured view, or diagnose a material change as a geometry repair.

The pinned O-Voxel CPU control can be run after `tools/setup_third_party.sh --portable` with
`python -m unittest discover -s tests -p test_rocm_ovoxel_parity.py`. It compares
exact vertices and oriented face rows on synthetic grids, substituting a CPU
dictionary for native hash operations. It does not validate the GPU decoder.

## Candidate native dependencies (not enabled by this guide)

- **[FlexGEMM #18](https://github.com/JeffreyXiang/FlexGEMM/pull/18):** merged ROCm
  support. The PR reports MI300X coverage for four sparse-convolution algorithms
  and data structure operations. Do not extend that result to every algorithm,
  sparse grid sampling, or the full BLIP-3D pipeline. Compare against the portable
  convolution on the same captured coordinates, features and weights, then
  replay identical latents with the same exporter. Test sparse material sampling
  separately on a fixed grid, including voxel centers and missing neighbors.
- **[CuMesh #36](https://github.com/JeffreyXiang/CuMesh/pull/36):** HIP port
  candidate. Before testing hole filling, run the mesh initialization and readback
  with the **same** vertices and oriented faces on CUDA and ROCm. Compare entire
  arrays, including their tails, on a representative large mesh; matching shapes
  or a lack of exceptions is not enough. Keep the original buffers. Only after
  readback agrees, compare hole filling, remeshing, reduction, and UV generation
  as separate stages. [CuMesh #35](https://github.com/JeffreyXiang/CuMesh/pull/35)
  is a separate copy-path change, not part of this test by default.

When trying either dependency, record the exact Git revision and build stack.
Change one backend at a time; keep the portable path available. Neither branch
coverage reported by a dependency nor a synthetic fixture substitutes for a
paired run on the target AMD hardware and the original CUDA reference.
