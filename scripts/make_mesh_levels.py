#Day 6 I
# scripts/make_mesh_levels.py
# Creates coarse/mid/fine 3D tet meshes with extra refinement in an electrode z-band.

import gmsh, meshio
from pathlib import Path

# Geometry (match previous days)
RX, RY, H = 0.06, 0.04, 0.25
Z_CENTER, PAD_HEIGHT = 0.125, 0.010  # band centered at mid-height

OUT = Path("mesh"); OUT.mkdir(exist_ok=True)

# (global_size, band_size) in meters
LEVELS = {
    "coarse": (0.0020, 0.0012),   # ~2.0 mm global, ~1.2 mm in band
    "mid":    (0.0012, 0.0008),   # ~1.2 mm global, ~0.8 mm band
    "fine":   (0.0009, 0.0006),   # ~0.9 mm global, ~0.6 mm band
}

def build(level, gsize, bsize):
    gmsh.initialize(["-v", "1"])
    gmsh.model.add(f"leg_{level}")

    # Ellipse -> plane -> extrude
    e = gmsh.model.occ.addEllipse(0, 0, 0, RX, RY)
    w = gmsh.model.occ.addWire([e])
    s = gmsh.model.occ.addPlaneSurface([w])
    gmsh.model.occ.extrude([(2, s)], 0, 0, H)
    gmsh.model.occ.synchronize()

    # --- sizing fields ---
    # Global background
    gmsh.option.setNumber("Mesh.CharacteristicLengthMin", gsize)
    gmsh.option.setNumber("Mesh.CharacteristicLengthMax", gsize)

    # Box field to refine a z-band centered at Z_CENTER
    f_box = gmsh.model.mesh.field.add("Box")
    gmsh.model.mesh.field.setNumber(f_box, "VIn",  bsize)
    gmsh.model.mesh.field.setNumber(f_box, "VOut", gsize)
    gmsh.model.mesh.field.setNumber(f_box, "XMin", -RX*1.1)
    gmsh.model.mesh.field.setNumber(f_box, "XMax",  RX*1.1)
    gmsh.model.mesh.field.setNumber(f_box, "YMin", -RY*1.1)
    gmsh.model.mesh.field.setNumber(f_box, "YMax",  RY*1.1)
    gmsh.model.mesh.field.setNumber(f_box, "ZMin", Z_CENTER - PAD_HEIGHT*0.75)
    gmsh.model.mesh.field.setNumber(f_box, "ZMax", Z_CENTER + PAD_HEIGHT*0.75)

    # Use min of background & box (box dominates inside band)
    f_min = gmsh.model.mesh.field.add("Min")
    gmsh.model.mesh.field.setNumbers(f_min, "FieldsList", [f_box])
    gmsh.model.mesh.field.setAsBackgroundMesh(f_min)

    gmsh.option.setNumber("Mesh.Optimize", 1)
    gmsh.option.setNumber("Mesh.Algorithm3D", 4)  # Delaunay

    gmsh.model.mesh.generate(3)
    msh = OUT / f"leg_{level}.msh"
    gmsh.write(str(msh))
    gmsh.finalize()

    # Quick VTU for viewing
    mesh = meshio.read(msh)
    meshio.write(OUT / f"leg_{level}.vtu", mesh)
    print(f"✅ Wrote mesh: {msh}")

if __name__ == "__main__":
    for lvl, (g, b) in LEVELS.items():
        build(lvl, g, b)
