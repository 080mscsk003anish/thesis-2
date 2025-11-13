#Day 1 II
# qa_mesh.py
import numpy as np, meshio
from pathlib import Path

MESH = Path("mesh/leg_elliptical.msh")

# ---- Electrode band + count ----
E = 16
Z_CENTER = 0.125     # m (mid-height if H=0.25)
PAD_HEIGHT = 0.010   # m (10 mm band)
RX, RY = 0.06, 0.04  # must match make_leg_mesh.py

# ---- Helpers ----
def concat_cells_and_data(mesh, want_type):
    """Collect all blocks of a given cell type into one array and aligned cell-data dict."""
    tris, data = [], {}
    for bi, block in enumerate(mesh.cells):
        if block.type == want_type:
            tris.append(block.data)
            # Pull across *each* cell_data field if present for this block index
            for key, lst in mesh.cell_data_dict.items():
                # lst is a dict: {cell_type: [arrays per block-of-this-type]}
                # We only care about our want_type; collect in parallel
                arrs = lst.get(block.type, [])
                if len(arrs) > 0:
                    data.setdefault(key, []).append(arrs[len(data.get(key, []))])
    tri = np.vstack(tris) if len(tris) else np.empty((0, 3), dtype=int)
    for k in list(data.keys()):
        data[k] = np.concatenate(data[k], axis=0) if len(data[k]) else np.empty((0,))
    return tri, data

def ellipse_angle(x, y, rx, ry):
    """Return parameter t in [0, 2π) for ellipse param x=rx*cos t, y=ry*sin t."""
    t = np.arctan2(y/ry, x/rx)  # range [-π, π]
    t[t < 0] += 2*np.pi
    return t

# ---- Load mesh and basic checks ----
mesh = meshio.read(MESH)
pts  = mesh.points[:, :3]

# 3D cells present?
tet_blocks = [c for c in mesh.cells if c.type.startswith("tetra")]
if not tet_blocks:
    raise RuntimeError("❌ No tetra cells found. Did meshing generate only a surface?")

# Surface triangles (may come in multiple blocks)
tri, _ = concat_cells_and_data(mesh, "triangle")
if tri.size == 0:
    raise RuntimeError("❌ No boundary triangles (triangle) found in mesh.")

# Triangle centroids
p0, p1, p2 = pts[tri[:,0]], pts[tri[:,1]], pts[tri[:,2]]
cent = (p0 + p1 + p2) / 3.0

# Select z-band
zmin, zmax = Z_CENTER - PAD_HEIGHT/2, Z_CENTER + PAD_HEIGHT/2
band_mask = (cent[:,2] >= zmin) & (cent[:,2] <= zmax)
band_idx  = np.where(band_mask)[0]
if band_idx.size == 0:
    raise RuntimeError("❌ No boundary triangles found inside electrode z-band. Adjust PAD_HEIGHT/Z_CENTER.")

# Assign electrode IDs by ellipse angle
t = ellipse_angle(cent[band_idx,0], cent[band_idx,1], RX, RY)
sector = (t / (2*np.pi/E)).astype(int)   # 0..E-1
sector[sector == E] = 0

# Stats
counts = np.bincount(sector, minlength=E)
print("✅ Triangle counts per electrode (z-band):")
for k, c in enumerate(counts, start=1):
    print(f"  E{k:02d}: {int(c)} triangles")
assert (counts > 0).all(), "❌ Some electrodes have zero triangles. Check geometry/band."

# Write a VTU for visual QA: only the z-band triangles, colored by 'electrode_id'
band_tris = tri[band_idx]
band_pts, remap = np.unique(band_tris.flatten(), return_inverse=True)
band_tris_remap = remap.reshape(band_tris.shape)

surf_mesh = meshio.Mesh(
    points=pts[band_pts],
    cells=[("triangle", band_tris_remap)],
    cell_data={"electrode_id": [sector.astype(np.int32)]},
)

OUT = Path("figs"); OUT.mkdir(exist_ok=True)
vtu_out = OUT / "surface_electrodes_band.vtu"
meshio.write(vtu_out, surf_mesh)
print(f"✅ Wrote {vtu_out} — open in ParaView and color by 'electrode_id'.")

# Quick 3D sanity numbers
print(f"Total tetra blocks: {len(tet_blocks)}")
ntet = sum(b.data.shape[0] for b in tet_blocks)
print(f"Total tets: {ntet:,}")
