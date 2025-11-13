# Day 6 II

# scripts/run_convergence.py
# Solves all patterns on coarse/mid/fine meshes, compares to fine, times runs,
# and saves plots + a JSON summary. Uses your Day-5 robust forward wrapper.

import json, time
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt

from src.forward_with_mapping import solve_forward_cem_mapped

E = 16
I = 1e-3
ZC, PADH = 0.125, 0.010
RX, RY, H = 0.06, 0.04, 0.25
ZCEM = 0.02

MESHES = {
    "coarse": Path("mesh/leg_coarse.msh"),
    "mid":    Path("mesh/leg_mid.msh"),
    "fine":   Path("mesh/leg_fine.msh"),
}

OUTD = Path("data"); OUTD.mkdir(exist_ok=True)
FIGD = Path("figs"); FIGD.mkdir(exist_ok=True)

def adj_pairs(E):   return [(i, (i+1)%E) for i in range(E)]
def skip4_pairs(E): return [(i, (i+4)%E) for i in range(E)]

def pattern_vec(E, a, b, I):
    v = np.zeros(E); v[a]=+I; v[b]=-I
    assert abs(v.sum()) < 1e-15 and np.count_nonzero(v)==2
    return v

def build_T(mesh_path, pairs):
    """Return transfer matrix T (P x M) with P=M=len(pairs) using U differences / I."""
    U_list = []
    t0 = time.perf_counter()
    for (a,b) in pairs:
        _, U, meta = solve_forward_cem_mapped(
            mesh_path,
            pattern_vec(E, a, b, I),
            E=E, sigma=1.0, zc=ZCEM,
            RX=RX, RY=RY, H=H, Z_CENTER=ZC, PAD_HEIGHT=PADH,
            prefer_names=True, add_zero_mean=True
        )
        # sanity: recovered currents match assigned
        rec = meta["I_recovered"]
        assert np.linalg.norm(rec - pattern_vec(E,a,b,I)) / (np.linalg.norm(rec)+1e-15) < 1e-8
        U_list.append(U)
    elapsed = time.perf_counter() - t0

    # Build T using same pair list for measurement
    P = len(pairs)
    T = np.empty((P, P), float)
    for p, U in enumerate(U_list):
        for m, (i,j) in enumerate(pairs):
            T[p, m] = (U[i] - U[j]) / I
    return T, elapsed

def rel_err(A, B):
    num = np.linalg.norm(A - B)
    den = max(1e-15, np.linalg.norm(B))
    return float(num/den)

def main():
    # Use both adjacent and skip-4 for robustness
    suites = {"adjacent": adj_pairs(E), "skip4": skip4_pairs(E)}
    summary = {}
    for name, pairs in suites.items():
        print(f"\n=== Suite: {name} ===")
        T = {}
        tsec = {}
        for lvl, path in MESHES.items():
            T[lvl], tsec[lvl] = build_T(path, pairs)
            print(f"  {lvl:6s}  time: {tsec[lvl]:6.2f}s  ||T||={np.linalg.norm(T[lvl]):.3e}")

        # Errors vs fine
        err_coarse = rel_err(T["coarse"], T["fine"])
        err_mid    = rel_err(T["mid"],    T["fine"])
        print(f"  rel_err(coarse,fine) = {err_coarse:.4%}")
        print(f"  rel_err(mid,fine)    = {err_mid:.4%}")

        # Save plot: runtime vs error
        xs = [tsec["coarse"], tsec["mid"], tsec["fine"]]
        ys = [err_coarse, err_mid, 0.0]
        labels = ["coarse","mid","fine"]
        plt.figure()
        plt.scatter(xs, ys)
        for x,y,lbl in zip(xs,ys,labels):
            plt.annotate(lbl, (x,y), xytext=(5,5), textcoords="offset points")
        plt.xlabel("Total solve time (s) for all patterns")
        plt.ylabel("Relative error vs fine (Frobenius)")
        plt.title(f"Mesh convergence — {name}")
        plt.grid(True)
        plt.tight_layout()
        plt.savefig(FIGD / f"mesh_convergence_{name}.png", dpi=160)
        plt.close()

        summary[name] = {
            "runtime_sec": tsec,
            "norms": {lvl: float(np.linalg.norm(T[lvl])) for lvl in T},
            "rel_err_vs_fine": {"coarse": err_coarse, "mid": err_mid}
        }

        # Also save the T matrices for record/reuse
        np.savez(OUTD / f"T_{name}_coarse_mid_fine.npz",
                 pairs=np.array(pairs, int),
                 T_coarse=T["coarse"], T_mid=T["mid"], T_fine=T["fine"])

    # Pick default by adjacent suite (primary), fall back to skip-4 if tie
    crit = summary["adjacent"]["rel_err_vs_fine"]["mid"]
    spdup = summary["adjacent"]["runtime_sec"]["coarse"] / max(1e-9, summary["adjacent"]["runtime_sec"]["mid"])
    pick = "mid" if (crit <= 0.005 and spdup >= 1.6) else ("fine" if crit > 0.005 else "mid")
    print(f"\n>>> Default pick = {pick} (adjacent err_mid={crit:.3%}, speedup_vs_coarse≈{spdup:.2f}×)")

    # Write JSON summary + create a convenience symlink/copy
    with open(OUTD / "mesh_convergence_summary.json", "w") as f:
        json.dump({"summary": summary, "default_pick": pick}, f, indent=2)

    default_src = MESHES[pick]
    default_dst = Path("mesh/leg_default.msh")
    try:
        if default_dst.exists() or default_dst.is_symlink():
            default_dst.unlink()
        default_dst.symlink_to(default_src.name)  # relative link inside /mesh
        print(f"🔗 Linked mesh/leg_default.msh -> {default_src.name}")
    except Exception:
        # On filesystems without symlink perms, just copy bytes
        import shutil
        shutil.copy2(default_src, default_dst)
        print(f"📄 Copied default to {default_dst}")

if __name__ == "__main__":
    main()
