#Day 4

# src/multifreq_and_noise.py
# Produce clean & noisy electrode-pair transfer data at 50/200 kHz
# and their differences (Δ). Reuses Day-2 CEM solver.

from pathlib import Path
import numpy as np
from src.fem_cem import solve_forward_cem

MESH = Path("mesh/leg_elliptical.msh")
OUTD = Path("data"); OUTD.mkdir(exist_ok=True)

# ---------- patterns (match Day 3) ----------
def make_adjacent_pairs(E): return [(i, (i+1) % E) for i in range(E)]
def make_skipk_pairs(E, k): return [(i, (i+k) % E) for i in range(E)]
def pattern_vector(E, pos_idx, neg_idx, I=1e-3):
    v = np.zeros(E, dtype=float); v[pos_idx]=+I; v[neg_idx]=-I
    assert (np.count_nonzero(v)==2) and abs(v.sum())<1e-15
    return v

# ---------- helpers ----------
def build_transfer_matrix(U_list, I_mag, meas_pairs):
    P, M = len(U_list), len(meas_pairs)
    T = np.empty((P, M), float)
    for p, U in enumerate(U_list):
        for j, (m, n) in enumerate(meas_pairs):
            T[p, j] = (U[m] - U[n]) / I_mag
    return T

def add_noise_to_T(T, snr_db, rng):
    # Treat T as the "signal" vector (all entries). Add iid Gaussian to reach target SNR (20*log10(||S||/||N||))
    S = T.reshape(-1)
    sig_norm = np.linalg.norm(S)
    if sig_norm == 0.0:
        # If signal is (near) zero (e.g., identical conductivities at both freqs), add tiny epsilon to avoid NaN
        sig_norm = 1e-15
    target = sig_norm / (10.0**(snr_db/20.0))
    noise = rng.normal(0.0, 1.0, size=S.shape)
    noise = noise / (np.linalg.norm(noise) + 1e-15) * target
    return (S + noise).reshape(T.shape), noise.reshape(T.shape)

def measure_snr_db(clean, noisy):
    s = clean.reshape(-1); n = (noisy - clean).reshape(-1)
    snr = 20.0*np.log10( (np.linalg.norm(s) + 1e-15) / (np.linalg.norm(n) + 1e-15) )
    return float(snr)

def simulate_T_for_pairs(mesh_path, pairs, sigma, I=1e-3, zc=0.02,
                         RX=0.06, RY=0.04, H=0.25, Z_CENTER=0.125, PAD_HEIGHT=0.010, E=16):
    # Drive and measure on the SAME pair list (classic frame)
    U_list = []
    for (a, b) in pairs:
        Ivec = pattern_vector(E, a, b, I=I)
        _, U, meta = solve_forward_cem(
            mesh_path, RX=RX, RY=RY, H=H, Z_CENTER=Z_CENTER, PAD_HEIGHT=PAD_HEIGHT,
            E=E, sigma=float(sigma), zc=zc, I_pattern=Ivec
        )
        # safety: exact current recovery (from Day-2) was already checked in solver meta
        U_list.append(U)
    T = build_transfer_matrix(U_list, I, pairs)   # shape: (P x M)
    return T, np.array(U_list)

def save_npz(base, **arrays):
    np.savez(OUTD / f"{base}.npz", **arrays)
    print(f"💾 saved: data/{base}.npz")

# ---------- main pipeline ----------
def main():
    # Config
    E = 16; I = 1e-3; zc = 0.02
    f1_label, f2_label = "50k", "200k"
    # For Day-4 plumbing, keep sigma identical across freqs (Δ≈0 clean). If you want a tiny demo difference, set use_dispersion=True.
    use_dispersion = False
    sigma_f1 = 0.50    # S/m
    sigma_f2 = 0.55 if use_dispersion else 0.50

    rng = np.random.default_rng(2025)

    # Two measurement sets
    adj_pairs = make_adjacent_pairs(E)
    sk4_pairs = make_skipk_pairs(E, 4)

    # ---- Simulate CLEAN T for each frequency & set
    T_adj_f1, U_adj_f1 = simulate_T_for_pairs(MESH, adj_pairs, sigma_f1, I=I, zc=zc)
    T_adj_f2, U_adj_f2 = simulate_T_for_pairs(MESH, adj_pairs, sigma_f2, I=I, zc=zc)
    T_sk4_f1, U_sk4_f1 = simulate_T_for_pairs(MESH, sk4_pairs, sigma_f1, I=I, zc=zc)
    T_sk4_f2, U_sk4_f2 = simulate_T_for_pairs(MESH, sk4_pairs, sigma_f2, I=I, zc=zc)

    # ---- Δ (clean)
    dT_adj_clean = T_adj_f2 - T_adj_f1
    dT_sk4_clean = T_sk4_f2 - T_sk4_f1

    # Save CLEAN
    save_npz(f"adj_{f1_label}_clean", T=T_adj_f1, U=U_adj_f1, pairs=np.array(adj_pairs, int), E=E, I=I, zc=zc, sigma=float(sigma_f1))
    save_npz(f"adj_{f2_label}_clean", T=T_adj_f2, U=U_adj_f2, pairs=np.array(adj_pairs, int), E=E, I=I, zc=zc, sigma=float(sigma_f2))
    save_npz(f"adj_dT_clean", dT=dT_adj_clean, pairs=np.array(adj_pairs, int), E=E, I=I, zc=zc)

    save_npz(f"sk4_{f1_label}_clean", T=T_sk4_f1, U=U_sk4_f1, pairs=np.array(sk4_pairs, int), E=E, I=I, zc=zc, sigma=float(sigma_f1))
    save_npz(f"sk4_{f2_label}_clean", T=T_sk4_f2, U=U_sk4_f2, pairs=np.array(sk4_pairs, int), E=E, I=I, zc=zc, sigma=float(sigma_f2))
    save_npz(f"sk4_dT_clean", dT=dT_sk4_clean, pairs=np.array(sk4_pairs, int), E=E, I=I, zc=zc)

    # ---- Add NOISE at multiple SNRs (40/50/60 dB)
    for snr in (40, 50, 60):
        # adjacent
        T_adj_f1_noisy, _ = add_noise_to_T(T_adj_f1, snr, rng)
        T_adj_f2_noisy, _ = add_noise_to_T(T_adj_f2, snr, rng)
        dT_adj_noisy = T_adj_f2_noisy - T_adj_f1_noisy
        # sanity SNR checks
        s1 = measure_snr_db(T_adj_f1, T_adj_f1_noisy)
        s2 = measure_snr_db(T_adj_f2, T_adj_f2_noisy)
        print(f"[adjacent] target {snr} dB -> f1 SNR={s1:.1f} dB, f2 SNR={s2:.1f} dB")
        save_npz(f"adj_{f1_label}_SNR{snr}", T=T_adj_f1_noisy, pairs=np.array(adj_pairs, int), E=E, I=I, zc=zc, snr=snr)
        save_npz(f"adj_{f2_label}_SNR{snr}", T=T_adj_f2_noisy, pairs=np.array(adj_pairs, int), E=E, I=I, zc=zc, snr=snr)
        save_npz(f"adj_dT_SNR{snr}", dT=dT_adj_noisy, pairs=np.array(adj_pairs, int), E=E, I=I, zc=zc, snr=snr)

        # skip-4
        T_sk4_f1_noisy, _ = add_noise_to_T(T_sk4_f1, snr, rng)
        T_sk4_f2_noisy, _ = add_noise_to_T(T_sk4_f2, snr, rng)
        dT_sk4_noisy = T_sk4_f2_noisy - T_sk4_f1_noisy
        s1 = measure_snr_db(T_sk4_f1, T_sk4_f1_noisy)
        s2 = measure_snr_db(T_sk4_f2, T_sk4_f2_noisy)
        print(f"[skip-4]   target {snr} dB -> f1 SNR={s1:.1f} dB, f2 SNR={s2:.1f} dB")
        save_npz(f"sk4_{f1_label}_SNR{snr}", T=T_sk4_f1_noisy, pairs=np.array(sk4_pairs, int), E=E, I=I, zc=zc, snr=snr)
        save_npz(f"sk4_{f2_label}_SNR{snr}", T=T_sk4_f2_noisy, pairs=np.array(sk4_pairs, int), E=E, I=I, zc=zc, snr=snr)
        save_npz(f"sk4_dT_SNR{snr}", dT=dT_sk4_noisy, pairs=np.array(sk4_pairs, int), E=E, I=I, zc=zc, snr=snr)

if __name__ == "__main__":
    main()
