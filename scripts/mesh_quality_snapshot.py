# Day 6 III
# scripts/mesh_quality_snapshot.py
import numpy as np, meshio
from pathlib import Path
import matplotlib.pyplot as plt

def tet_edge_lengths(pts, tet):
    X = pts[tet, :3]
    idx = [(0,1),(0,2),(0,3),(1,2),(1,3),(2,3)]
    return np.array([np.linalg.norm(X[i]-X[j]) for (i,j) in idx])

def edge_ratio_quality(pts, tets):
    # q = (max edge) / (min edge) per tet (>=1). Lower is better.
    qs = []
    for T in tets:
        L = tet_edge_lengths(pts, T)
        mn, mx = L.min(), L.max()
        qs.append((mx / max(1e-15, mn)))
    return np.array(qs)

def snap(mesh_path, label):
    m = meshio.read(mesh_path)
    tets = np.vstack([c.data for c in m.cells if c.type=="tetra"])
    qs = edge_ratio_quality(m.points, tets)
    print(f"{label:6s}  tets={tets.shape[0]:7d}  median q={np.median(qs):.2f}  95%={np.percentile(qs,95):.2f}  max={qs.max():.2f}")
    plt.figure()
    plt.hist(qs, bins=50)
    plt.title(f"Edge-ratio quality — {label}")
    plt.xlabel("max_edge / min_edge (≥1; lower is better)")
    plt.ylabel("count")
    plt.tight_layout()
    Path("figs").mkdir(exist_ok=True)
    plt.savefig(Path("figs")/f"quality_edge_ratio_{label}.png", dpi=160)
    plt.close()

if __name__ == "__main__":
    snap("mesh/leg_coarse.msh", "coarse")
    snap("mesh/leg_mid.msh",    "mid")
    snap("mesh/leg_fine.msh",   "fine")
