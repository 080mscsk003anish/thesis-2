#Day 5 V

# scripts/smoke_day5.py
import numpy as np
from pathlib import Path
from src.forward_with_mapping import solve_forward_cem_mapped, plot_electrode_area_bar
from src.io_gmsh import read_mesh
from src.electrodes import auto_find_electrodes

MESH = Path("mesh/leg_elliptical.msh")
E = 16
I = 1e-3

def pattern(pos, neg, E=16, I=1e-3):
    v = np.zeros(E); v[pos]=+I; v[neg]=-I; return v

def run_normal():
    print("\n--- NORMAL RUN ---")
    u, U, meta = solve_forward_cem_mapped(
        MESH, pattern(0,1), E=E, sigma=1.0, zc=0.02,
        RX=0.06, RY=0.04, Z_CENTER=0.125, PAD_HEIGHT=0.010,
        prefer_names=True, add_zero_mean=True
    )
    rec = meta["I_recovered"]
    err = np.linalg.norm(rec - pattern(0,1)) / (np.linalg.norm(pattern(0,1))+1e-15)
    print(f"Recovered current rel. error: {err:.2e}")
    assert err < 1e-8, "Flux mismatch too large."
    print(f"Mean(u): {u.mean():+.2e} (should be ≈0)")
    plot_electrode_area_bar(meta["area_list"], meta["labels"], "figs/electrode_area_bar.png")
    print("✅ normal run ok")

def run_broken_sum():
    print("\n--- INTENTIONAL FAILURE: nonzero-sum pattern ---")
    try:
        solve_forward_cem_mapped(MESH, np.eye(E)[0]*I, E=E)  # +I but no return electrode
    except Exception as e:
        print(f"Expected error: {e}")

def run_broken_gauge():
    print("\n--- INTENTIONAL FAILURE: no gauge (may be singular) ---")
    try:
        # remove gauge; some meshes will still factor due to rank structure, but this should warn/fail on many
        solve_forward_cem_mapped(MESH, pattern(0,1), E=E, add_zero_mean=False)
        print("Warning: system solved without gauge; keep add_zero_mean=True in real runs.")
    except Exception as e:
        print(f"Expected singular/failure: {e}")

def run_missing_band():
    print("\n--- INTENTIONAL FAILURE: too-thin band ---")
    try:
        solve_forward_cem_mapped(MESH, pattern(0,1), E=E, PAD_HEIGHT=1e-6)  # absurdly thin
    except Exception as e:
        print(f"Expected error: {e}")

if __name__ == "__main__":
    run_normal()
    run_broken_sum()
    run_broken_gauge()
    run_missing_band()
    print("\n✅ Day 5 smoke finished.")
