# Inspecting open edges in shape.obj

Use the original **untextured** `shape.obj` from BLIP-3D. Neither command modifies it or reads model weights. These self-contained CPU operations only need NumPy from the regular BLIP environment.

    python tools/rocm_repair_shape.py path/to/shape.obj --out shape-check

The report counts edges incident to one face (boundary), more than two faces (nonmanifold), and pairs of faces that traverse a shared edge in the same direction. A boundary edge is not a hole count. Intentional openings, coincident but separate sheets, and areas close enough to touch visually are not welded.

An experimental opt-in cap comparison for a 1024³ generation:

    python tools/rocm_repair_shape.py path/to/shape.obj --out shape-caps --repair --resolution 1024

Use the actual generation resolution. The new directory receives `report.json` and, only if at least one cap is added, `shape.repaired.obj`. Original vertices and faces remain at the start of the exported file, unchanged. Only reverse-wound faces across tiny, near-planar convex rims are added; the default limit is two voxels across (at most eight loop vertices). Branches, mixed winding, nonmanifold edges, disconnected vertex fans, pre-existing diagonals, warped rims and back sides are rejected. Compare the output before using it. Do not equate fewer boundary edges with faithful reconstruction or fully watertight geometry: intentional openings can be closed and distant surface intersections are not tested.

This geometry-only tool is not the original CuMesh repair/remesh, does not fill larger holes, and does not change `shape.glb`, `full.glb` or the inference defaults. Use the raw extraction diagnostic separately to find whether the port introduces extra openings before postprocessing. These bounded caps are a reconstructed experimental subset, not the earlier full private quality capsule.
