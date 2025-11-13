#Day 5 III

# src/forward_with_mapping.py
from pathlib import Path
import numpy as np, matplotlib.pyplot as plt
from scipy.sparse.linalg import spsolve
from .io_gmsh import read_mesh, concat_cells
from .electrodes import auto_find_electrodes
# reuse your Day-2 assembly utilities from src/fem_cem.py
from .fem_cem import assemble_bulk_stiffness, assemble_electrode_terms, build_block_system

def solve_forward_cem_mapped(
    mesh_path,
    I_pattern,                   # length E, sum==0
    E=16, sigma=1.0, zc=0.02,
    RX=0.06, RY=0.04, H=0.25,
    Z_CENTER=0.125, PAD_HEIGHT=0.010,
    prefer_names=True, add_zero_mean=True
):
    mesh = read_mesh(mesh_path)
    points = mesh.points[:, :3]
    tets = concat_cells(mesh, "tetra")
    tris = concat_cells(mesh, "triangle")
    if tets.size == 0: raise RuntimeError("No tetrahedra; generate a 3D tet mesh first.")
    if tris.size == 0: raise RuntimeError("No boundary triangles; needed for CEM.")

    tri_groups, labels = auto_find_electrodes(mesh, E, RX, RY, Z_CENTER, PAD_HEIGHT, prefer_names=prefer_names)
    assert len(tri_groups) == E and len(labels) == E

    # Assemble
    A = assemble_bulk_stiffness(points, tets, sigma=sigma)
    B_list, L_list, area_list = assemble_electrode_terms(points, tris, tri_groups, points.shape[0])
    zc_list = np.full(E, float(zc))
    # Block
    S = build_block_system(A, B_list, L_list, area_list, zc_list, add_zero_mean=add_zero_mean)
    # RHS
    I_pattern = np.asarray(I_pattern, float).reshape(-1)
    if I_pattern.shape[0] != E: raise ValueError(f"I_pattern must have length {E}.")
    if abs(I_pattern.sum()) > 1e-14: raise ValueError("I_pattern must sum to zero.")
    rhs = np.concatenate([np.zeros(points.shape[0]), I_pattern, np.zeros(1 if add_zero_mean else 0)])
    # Solve
    sol = spsolve(S, rhs)
    N = points.shape[0]
    u = sol[:N]
    U = sol[N:N+E]
    inv_z = 1.0/zc_list
    I_recovered = np.array([invz*(L@u) - (area*invz)*Ue for invz, L, area, Ue in zip(inv_z, L_list, area_list, U)])
    meta = dict(points=points, tets=tets, tris=tris, tri_groups=tri_groups,
                labels=labels, area_list=area_list, I_recovered=I_recovered)
    return u, U, meta

def plot_electrode_area_bar(area_list, labels, outfile):
    plt.figure(figsize=(8,3))
    x = np.arange(len(area_list))
    plt.bar(x, area_list)
    plt.xticks(x, labels, rotation=0)
    plt.ylabel("Area (m²)")
    plt.title("Electrode areas (surface coverage)")
    plt.tight_layout()
    Path(outfile).parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(outfile, dpi=160)
    plt.close()
