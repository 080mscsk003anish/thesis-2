# Day 5 I
# src/io_gmsh.py
from pathlib import Path
import numpy as np, meshio

def read_mesh(path):
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"Mesh file not found: {p}")
    return meshio.read(str(p))

def concat_cells(mesh, ctype):
    blocks = [c.data for c in mesh.cells if c.type == ctype]
    return np.vstack(blocks) if blocks else np.empty((0, 0), dtype=int)

def get_cell_tags(mesh, ctype, key="gmsh:physical"):
    """Concatenate cell_data tags for cell type (e.g., 'triangle')."""
    out = []
    for c in mesh.cells:
        if c.type == ctype:
            # mesh.cell_data is a dict of lists aligned with mesh.cells
            for k, lst in mesh.cell_data.items():
                if k == key:
                    out.append(lst[mesh.cells.index(c)])
    return np.concatenate(out) if out else np.array([], dtype=int)

def phys_tag_to_name_map(mesh):
    """Invert mesh.field_data {name: (dim, tag)} -> {tag: name}."""
    tag2name = {}
    for name, (dim, tag) in getattr(mesh, "field_data", {}).items():
        tag2name[int(tag)] = str(name)
    return tag2name

def gmsh_summary(mesh):
    tets = concat_cells(mesh, "tetra")
    tris = concat_cells(mesh, "triangle")
    print(f"Points: {mesh.points.shape[0]:,}")
    print(f"Tetra blocks: {sum(1 for c in mesh.cells if c.type=='tetra')}, total tets: {tets.shape[0]:,}")
    print(f"Tri blocks  : {sum(1 for c in mesh.cells if c.type=='triangle')}, total tris: {tris.shape[0]:,}")
    if hasattr(mesh, "field_data"):
        print(f"Physical groups: {len(mesh.field_data)} (names available)")
