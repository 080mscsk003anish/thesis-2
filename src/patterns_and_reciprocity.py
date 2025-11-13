# Day 3

# src/patterns_and_reciprocity.py
# Builds adjacent / skip-4 drive patterns, solves with CEM, computes transfer-impedance
# matrices and reciprocity errors, and saves NPZ datasets + quick plots.

from pathlib import Path
import numpy as np
import json
import matplotlib.pyplot as plt

from src.fem_cem import solve_forward_cem

MESH = Path("mesh/leg_elliptical.msh")  # from Day 1
OUTD = Path("data"); OUTD.mkdir(exist_ok=True)
FIGD = Path("figs"); FIGD.mkdir(exist_ok=True)

# ----------------- pattern generators -----------------
def make_adjacent_pairs(E):
    return [(i, (i+1) % E) for i in range(E)]

def make_skipk_pairs(E, k):
    return [(i, (i+k) % E) for i in range(E)]

def pattern_vector(E, pos_idx, neg_idx, I=1e-3):
    v = np.zeros(E, dtype=float)
    v[pos_idx] = +I
    v[neg_idx] = -I
    # sanity
    assert abs(v.sum()) < 1e-15, "Currents must sum to zero."
    assert (np.count_nonzero(v) == 2), "Exactly two non-zeros (+I, -I)."
    return v

# ----------------- measurement helpers -----------------
def build_transfer_matrix(U_list, I_list, meas_pairs):
    """
    U_list: list of length P (patterns), each is (E,) electrode potentials
    I_list: list of length P (patterns), each is magnitude of drive current (I>0)
    meas_pairs: list of M tuples (m, n) for voltage difference V_mn = U[m]-U[n]
    Returns: T (P x M) where T[p, m] = (U_m - U_n) / I_drive
    """
    P = len(U_list); M = len(meas_pairs)
    T = np.empty((P, M), dtype=float)
    for p, U in enumerate(U_list):
        dI = float(I_list[p])
        assert dI > 0, "Drive magnitude must be positive."
        for j, (m, n) in enumerate(meas_pairs):
            T[p, j] = (U[m] - U[n]) / dI
    return T

def reciprocity_stats(T, drive_pairs, meas_pairs):
    """
    Reciprocity: Z_{mn,ab} == Z_{ab,mn}
    Here we restrict to symmetric subspace where drive_pairs == meas_pairs (same set & orientation).
    Returns dict with per-entry absolute/relative errors, and summary stats.
    """
    # Map pair -> index
    dmap = {tuple(p): i for i, p in enumerate(drive_pairs)}
    mmap = {tuple(p): j for j, p in enumerate(meas_pairs)}
    # Require same set & orientation for symmetry test
    shared = [p for p in drive_pairs if tuple(p) in mmap]
    if not shared:
        return {"ok": False, "reason": "No shared pair orientation between drives and measurements."}
    errs = []
    rels = []
    for (a,b) in shared:
        i = dmap[(a,b)]          # row index (drive)
        j = mmap[(a,b)]          # col index (measure)
    # Build square submatrix with same ordering
    idx_rows = np.array([dmap[(a,b)] for (a,b) in shared], dtype=int)
    idx_cols = np.array([mmap[(a,b)] for (a,b) in shared], dtype=int)
    S = T[np.ix_(idx_rows, idx_cols)]
    # Compare to its transpose
    diff = S - S.T
    abs_err = np.abs(diff)
    with np.errstate(divide="ignore", invalid="ignore"):
        rel_err = abs_err / (np.maximum(1e-15, np.abs(S)))
    # Summaries
    return {
        "ok": True,
        "N": S.size,
        "abs_median": float(np.median(abs_err)),
        "abs_max": float(np.max(abs_err)),
        "rel_median": float(np.median(rel_err)),
        "rel_95pct": float(np.percentile(rel_err, 95.0)),
        "rel_max": float(np.max(rel_err)),
    }

# ----------------- main experiment -----------------
def run_suite(
    mesh_path=MESH, E=16, I=1e-3, zc=0.02,
    RX=0.06, RY=0.04, H=0.25, Z_CENTER=0.125, PAD_HEIGHT=0.010
):
    # A) Adjacent patterns & measurements
    adj_pairs = make_adjacent_pairs(E)                 # orientation: i -> i+1
    U_adj = []
    I_adj = []
    for (a, b) in adj_pairs:
        Ivec = pattern_vector(E, a, b, I=I)
        u, U, meta = solve_forward_cem(
            mesh_path, RX=RX, RY=RY, H=H, Z_CENTER=Z_CENTER, PAD_HEIGHT=PAD_HEIGHT,
            E=E, sigma=1.0, zc=zc, I_pattern=Ivec
        )
        # sanity check recovered currents
        rec = meta["I_recovered"]
        if np.linalg.norm(rec - Ivec) / max(1e-15, np.linalg.norm(Ivec)) > 1e-8:
            raise RuntimeError("Recovered electrode currents do not match commanded pattern.")
        U_adj.append(U)
        I_adj.append(I)
    T_adj = build_transfer_matrix(U_adj, I_adj, adj_pairs)  # P x M

    # B) Skip-4 patterns & measurements
    skip = 4
    sk4_pairs = make_skipk_pairs(E, skip)
    U_sk4 = []
    I_sk4 = []
    for (a, b) in sk4_pairs:
        Ivec = pattern_vector(E, a, b, I=I)
        u, U, meta = solve_forward_cem(
            mesh_path, RX=RX, RY=RY, H=H, Z_CENTER=Z_CENTER, PAD_HEIGHT=PAD_HEIGHT,
            E=E, sigma=1.0, zc=zc, I_pattern=Ivec
        )
        rec = meta["I_recovered"]
        if np.linalg.norm(rec - Ivec) / max(1e-15, np.linalg.norm(Ivec)) > 1e-8:
            raise RuntimeError("Recovered electrode currents do not match commanded pattern.")
        U_sk4.append(U)
        I_sk4.append(I)
    T_sk4 = build_transfer_matrix(U_sk4, I_sk4, sk4_pairs)

    # C) Reciprocity stats (each set against itself)
    stats_adj = reciprocity_stats(T_adj, adj_pairs, adj_pairs)
    stats_sk4 = reciprocity_stats(T_sk4, sk4_pairs, sk4_pairs)

    # D) Save datasets
    np.savez(OUTD / "adjacent_dataset.npz",
             U=np.array(U_adj), T=T_adj, pairs=np.array(adj_pairs, dtype=int),
             I=I, E=E, zc=zc, meta=dict(kind="adjacent"))
    np.savez(OUTD / "skip4_dataset.npz",
             U=np.array(U_sk4), T=T_sk4, pairs=np.array(sk4_pairs, dtype=int),
             I=I, E=E, zc=zc, meta=dict(kind="skip4", skip=4))

    # E) Print & plot quick summaries
    print("\n=== Reciprocity (ADJACENT) ===")
    print(json.dumps(stats_adj, indent=2))
    print("\n=== Reciprocity (SKIP-4) ===")
    print(json.dumps(stats_sk4, indent=2))

    # Histograms of |S - S^T| for each set
    for label, Tmat, pairs in [("adjacent", T_adj, adj_pairs), ("skip4", T_sk4, sk4_pairs)]:
        # square submatrix (already aligned in reciprocity_stats)
        idx = np.arange(len(pairs))
        S = Tmat[np.ix_(idx, idx)]
        err = np.abs(S - S.T).ravel()
        plt.figure()
        plt.hist(err, bins=30)
        plt.xlabel("|Z - Z^T| (Ohms)")
        plt.ylabel("Count")
        plt.title(f"Reciprocity absolute error — {label}")
        plt.tight_layout()
        plt.savefig(FIGD / f"reciprocity_abs_{label}.png", dpi=160)

        # relative
        with np.errstate(divide="ignore", invalid="ignore"):
            rel = err / np.maximum(1e-15, np.abs(S).ravel())
        plt.figure()
        plt.hist(rel, bins=30)
        plt.xlabel("Relative reciprocity error (unitless)")
        plt.ylabel("Count")
        plt.title(f"Reciprocity relative error — {label}")
        plt.tight_layout()
        plt.savefig(FIGD / f"reciprocity_rel_{label}.png", dpi=160)

if __name__ == "__main__":
    run_suite()
