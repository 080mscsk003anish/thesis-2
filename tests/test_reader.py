#Day 5 IV

# tests/test_reader.py
from pathlib import Path
import numpy as np
from src.io_gmsh import read_mesh, concat_cells, gmsh_summary
from src.electrodes import auto_find_electrodes

E = 16
MESH = Path("mesh/leg_elliptical.msh")

def main():
    mesh = read_mesh(MESH)
    gmsh_summary(mesh)
    tets = concat_cells(mesh, "tetra")
    tris = concat_cells(mesh, "triangle")
    assert tets.size > 0, "❌ No tetra cells; check meshing step."
    assert tris.size > 0, "❌ No boundary triangles; needed for CEM."

    tri_groups, labels = auto_find_electrodes(
        mesh, E, RX=0.06, RY=0.04, Z_CENTER=0.125, PAD_HEIGHT=0.010, prefer_names=True
    )
    assert len(tri_groups) == E and all(len(g) > 0 for g in tri_groups), "❌ Electrode detection failed."
    # Light area sanity (nonzero and not wildly imbalanced)
    from src.forward_with_mapping import plot_electrode_area_bar
    points = mesh.points[:, :3]
    # crude area: count triangles per electrode as proxy
    counts = [len(g) for g in tri_groups]
    print("Electrode triangle counts:", counts)
    assert min(counts) > 5, "❌ Some electrodes have too few triangles; widen PAD_HEIGHT or refine mesh."
    plot_electrode_area_bar(np.array(counts), labels, "figs/electrode_area_bar.png")
    print("✅ test_reader passed.")
if __name__ == "__main__":
    main()
