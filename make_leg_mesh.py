#Day 1 I
# make_leg_mesh.py
# Creates an elliptical-cylinder "leg" volume and saves a 3D tet mesh.

import gmsh, meshio, numpy as np
from pathlib import Path

# ------------ Parameters ------------
RX = 0.06          # ellipse radius along x  (m)  e.g., 60 mm
RY = 0.04          # ellipse radius along y  (m)  e.g., 40 mm
H  = 0.25          # height (m)               e.g., 250 mm

GLOBAL_H = 0.0012  # target global element size (m) ~1.2 mm

OUT = Path("mesh")
OUT.mkdir(exist_ok=True)

# ------------ Build geometry ------------
gmsh.initialize(["-v", "2"])
gmsh.model.add("lower_leg")

# Ellipse on z=0
ellipse = gmsh.model.occ.addEllipse(0.0, 0.0, 0.0, RX, RY)
wire    = gmsh.model.occ.addWire([ellipse])
face    = gmsh.model.occ.addPlaneSurface([wire])

# Extrude the face along +z to get a 3D volume
_ = gmsh.model.occ.extrude([(2, face)], 0, 0, H)  # returns created entities (we'll fetch by dim later)
gmsh.model.occ.synchronize()

# Physical groups
vols = [tag for (dim, tag) in gmsh.model.getEntities(dim=3)]
assert len(vols) == 1, f"Expected 1 volume, got {len(vols)}"
gmsh.model.addPhysicalGroup(3, vols, tag=1)
gmsh.model.setPhysicalName(3, 1, "Tissue")

# Mesh sizing (simple global target)
gmsh.option.setNumber("Mesh.CharacteristicLengthMin", GLOBAL_H)
gmsh.option.setNumber("Mesh.CharacteristicLengthMax", GLOBAL_H)
gmsh.option.setNumber("Mesh.Optimize", 1)
gmsh.option.setNumber("Mesh.Algorithm3D", 4)  # Delaunay; feel free to try 10 (HXT) if available

# Generate tetra mesh
gmsh.model.mesh.generate(3)

# Save MSH 4.x
msh_path = OUT / "leg_elliptical.msh"
gmsh.write(str(msh_path))
gmsh.finalize()

# Optional: also write VTU for easy viewing
mesh = meshio.read(msh_path)
vtu_path = OUT / "leg_elliptical.vtu"
meshio.write(vtu_path, mesh)
print(f"✅ Wrote: {msh_path} and {vtu_path}")
