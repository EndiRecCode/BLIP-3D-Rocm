# Group a raw portable GLB without changing its mesh data

    python tools/rocm_group_raw_glb.py full.glb --out full.grouped.glb

This optional CPU utility reshapes the **scene**, not the surface. The original exporter places each page/material primitive in its own mesh node; this utility puts those primitives into a single glTF mesh and one node. It keeps primitive traversal order, accessor and buffer-view indices, normals, UVs, textures, materials, and every BIN byte unchanged. Its JSON summary includes exact triangle and primitive counts and the BIN SHA-256. It does not merge vertices, simplify or repair geometry, rebake textures, or meaningfully reduce file size. Transparent primitive sorting and how many editable objects appear after import are up to the viewer/editor; identical BIN data is not a guarantee of identical renderer output or CAD compatibility.

Only the original raw portable scene structure is supported: a single untransformed parent and untransformed leaves with distinct indexed mesh references, one embedded buffer, ordinary triangle primitives, and no glTF extensions, external URIs, morphs, skinning, or animations. Unsupported structures are refused instead of being flattened speculatively. This is not a general glTF validator. The output path must be new, in an existing directory on a filesystem that supports hard links (used to publish the complete file without overwriting anything). In a temporary AMD session, export the grouped file before the session ends if you need it.

This is a reconstructed optional tool, not a byte-for-byte recovery of the earlier private postprocessing bundle. Neither it nor the opt-in shape cap tool changes the default portable or NVIDIA paths.
