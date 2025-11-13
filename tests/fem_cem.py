# Day 2 II

# tests/test_cem.py
import numpy as np
from pathlib import Path
from src.fem_cem import solve_forward_cem

MESH = Path("mesh/leg_elliptical.msh")  # from Day 1
E = 16
I = 1e-3  # 1 mA drive

def make_adjacent_pattern(e, E=16, I=1e-3):
    pat = np.zeros(E)
    pat[e % E] = +I
    pat[(e+1) % E] = -I
    return pat

def main():
    # Single adjacent pattern
    u, U, meta = solve_forward_cem(
        MESH, RX=0.06, RY=0.04, H=0.25,
        Z_CENTER=0.125, PAD_HEIGHT=0.010,
        E=E, sigma=1.0, zc=0.02,
        I_pattern=make_adjacent_pattern(0, E, I)
    )

    # Checks
    I_cmd = make_adjacent_pattern(0, E, I)
    I_rec = meta["I_recovered"]
    rel_err = np.linalg.norm(I_cmd - I_rec, ord=2) / max(1e-12, np.linalg.norm(I_cmd, ord=2))
    print(f"Assigned currents  : {I_cmd}")
    print(f"Recovered currents : {I_rec}")
    print(f"Relative current error: {rel_err:.2e}")
    assert rel_err < 1e-6, "Electrode-integrated flux does not match assigned current."

    # Gauge sanity
    mean_u = u.mean()
    print(f"Mean(u): {mean_u:+.3e} (should be ~ 0 due to zero-mean gauge)")
    assert abs(mean_u) < 1e-10

    # Metal potentials exist and look finite
    print(f"Electrode potentials U[0:4]: {U[:4]}  (in Volts, reference-free)")

if __name__ == "__main__":
    main()
