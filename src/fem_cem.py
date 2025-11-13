# Day 2


# src/fem_cem.py
# Complete Electrode Model (CEM) forward solver for linear tetrahedral FEM.
# - Reads a 3D tet mesh from meshio (MSH/VTU)
# - Detects 16 pad electrodes in a z-band at mid-height (same logic as Day 1)
# - Assembles: A (bulk), {B_e, L_e, |E_e|} electrode terms
# - Builds & solves the block system with a zero-mean voltage gauge (Lagrange multiplier)
#
# Outputs: node voltages u (len N), electrode metal potentials U (len E)

from pathlib import Path
import numpy as np
import meshio
from scipy.sparse import coo_matrix, bmat, csc_matrix
from scipy.sparse.linalg import spsolve

# ---------- geometry / electrode detection (match Day 1) ----------
def ellipse_angle(x, y, rx, ry):
    t = np.arctan2(y/ry, x/rx)
    t[t < 0] += 2*np.pi
    return t

def detect_electrodes(points, tri, E, RX, RY, Z_CENTER, PAD_HEIGHT):
    """Return: list of triangle index arrays per electrode (0..E-1)."""
    p0, p1, p2 = points[tri[:,0]], points[tri[:,1]], points[tri[:,2]]
    cent = (p0 + p1 + p2) / 3.0
    zmin, zmax = Z_CENTER - PAD_HEIGHT/2, Z_CENTER + PAD_HEIGHT/2
    band = np.where((cent[:,2] >= zmin) & (cent[:,2] <= zmax))[0]
    if band.size == 0:
        raise RuntimeError("No boundary triangles in the electrode z-band; adjust Z_CENTER/PAD_HEIGHT.")
    t = ellipse_angle(cent[band,0], cent[band,1], RX, RY)
    sector = (t / (2*np.pi/E)).astype(int)
    sector[sector == E] = 0
    groups = [band[sector == k] for k in range(E)]
    if any(len(g) == 0 for g in groups):
        raise RuntimeError("Some electrodes have zero triangles; widen PAD_HEIGHT or re-mesh.")
    return groups

# ---------- mesh helpers ----------
def collect_cells(mesh, ctype):
    datas = [c.data for c in mesh.cells if c.type == ctype]
    if not datas:
        return np.empty((0, 0), dtype=int)
    return np.vstack(datas)

# ---------- volume stiffness (linear tet) ----------
def tet_local_gradients(coords):
    """
    coords: (4,3) array of (x,y,z) for the tet nodes in global numbering order
    Returns:
      grads: (4,3) gradients of shape functions φ1..φ4
      vol:   element volume (>0)
    """
    M = np.ones((4,4))
    M[:,1:] = coords
    detM = np.linalg.det(M)
    vol = detM / 6.0
    if vol <= 0:
        raise RuntimeError("Inverted or zero-volume tetrahedron detected.")
    Minv = np.linalg.inv(M)  # rows i give [α_i, β_i, γ_i, δ_i]
    grads = Minv[:,1:]       # gradient = [β, γ, δ]
    return grads, vol

def assemble_bulk_stiffness(points, tets, sigma=1.0):
    N = points.shape[0]
    rows, cols, vals = [], [], []
    for tet in tets:
        coords = points[tet, :3]
        grads, vol = tet_local_gradients(coords)
        # Local K_ij = σ * vol * (∇φ_i · ∇φ_j)
        Ke = sigma * vol * (grads @ grads.T)  # (4x4)
        for a_local, a_global in enumerate(tet):
            for b_local, b_global in enumerate(tet):
                rows.append(a_global)
                cols.append(b_global)
                vals.append(Ke[a_local, b_local])
    return coo_matrix((vals, (rows, cols)), shape=(N, N)).tocsr()

# ---------- electrode surface matrices ----------
def triangle_area(a, b, c):
    return 0.5 * np.linalg.norm(np.cross(b - a, c - a))

def assemble_electrode_terms(points, tri, tri_groups, N):
    """
    For each electrode e:
      B_e (N x N) : surface "mass" over electrode (∫ φ_i φ_j dS)
      L_e (N)     : electrode load vector (∫ φ_i dS)
      area_e      : |E_e|
    """
    B_list, L_list, A_list = [], [], []
    # local triangle mass for linear shape functions:
    #   M_loc = (A/12) * [[2,1,1],[1,2,1],[1,1,2]]
    for g in tri_groups:
        rows, cols, vals = [], [], []
        L = np.zeros(N)
        area_e = 0.0
        for tid in g:
            n = tri[tid]                 # (n0, n1, n2)
            a, b, c = points[n, :3]
            Atri = triangle_area(a, b, c)
            area_e += Atri
            # local mass matrix
            m = (Atri / 12.0) * np.array([[2,1,1],
                                          [1,2,1],
                                          [1,1,2]], dtype=float)
            # assemble into B
            for i in range(3):
                for j in range(3):
                    rows.append(n[i]); cols.append(n[j]); vals.append(m[i, j])
            # assemble L: ∫ φ_i dS = A/3 for each vertex
            for i in range(3):
                L[n[i]] += Atri / 3.0
        B = coo_matrix((vals, (rows, cols)), shape=(N, N)).tocsr()
        B_list.append(B)
        L_list.append(L)
        A_list.append(area_e)
    return B_list, L_list, np.array(A_list)

# ---------- block system build ----------
def build_block_system(A, B_list, L_list, area_list, zc_list, add_zero_mean=True):
    """
    Build sparse block for unknowns x = [u (N); U (E); lambda] if add_zero_mean else [u; U]
    Equations:
      A u + sum_e (1/zc_e) B_e u - sum_e (1/zc_e) L_e U_e + λ*1 = 0
      (1/zc_e) L_e^T u - (|E_e|/zc_e) U_e = I_e
      1^T u = 0  (gauge)
    """
    N = A.shape[0]
    E = len(B_list)
    inv_z = np.array([1.0/z for z in zc_list], dtype=float)

    # Top-left: A + Σ (1/zc) B_e
    A_top = A.copy().tocsr()
    for invz, B in zip(inv_z, B_list):
        A_top = A_top + (invz * B)

    # Top-right blocks: columns for U_e:  -(1/zc_e) * L_e
    Ucols = []
    for invz, L in zip(inv_z, L_list):
        Ucols.append(coo_matrix((-invz * L, (np.arange(N), np.zeros(N))), shape=(N,1)).tocsr())
    A_uU = Ucols  # list of N×1

    # Bottom-left blocks (per-electrode constraint rows): (1/zc_e) * L_e^T
    A_Uu = [coo_matrix((invz * L, (np.zeros(N), np.arange(N))), shape=(1, N)).tocsr()
            for invz, L in zip(inv_z, L_list)]

    # Bottom-right (U-U) block: diagonal with -(area_e/zc_e)
    diag_vals = -area_list * inv_z
    A_UU = coo_matrix((diag_vals, (np.arange(E), np.arange(E))), shape=(E, E)).tocsr()

    # Gauge using Lagrange multiplier with 1^T u = 0
    if add_zero_mean:
        one = coo_matrix((np.ones(N), (np.arange(N), np.zeros(N))), shape=(N,1)).tocsr()
        # Assemble full block matrix
        top_row = [A_top,            bmat(A_uU, format="csr"), one]
        mid_rows = []
        for e in range(E):
            row_blocks = [A_Uu[e],   A_UU.getrow(e).tocsc(),  None]
            mid_rows.append(row_blocks)
        # placeholder zeros for lambda column in mid rows
        lambda_col = coo_matrix((E,1))
        mid_rows = [[rb if j!=2 else lambda_col.getrow(i).T for j,rb in enumerate(r)] for i,r in enumerate(mid_rows)]
        bottom_row = [one.T,         coo_matrix((1, E)),       coo_matrix((1,1))]
        S = bmat([top_row] + mid_rows + [bottom_row], format="csc")
    else:
        top_row = [A_top, bmat(A_uU, format="csr")]
        mid_rows = [[A_Uu[e], A_UU.getrow(e).tocsc()] for e in range(E)]
        S = bmat([top_row] + mid_rows, format="csc")

    return S

# ---------- top-level convenience ----------
def solve_forward_cem(
    mesh_path,
    RX=0.06, RY=0.04, H=0.25,
    Z_CENTER=0.125, PAD_HEIGHT=0.010,
    E=16, sigma=1.0, zc=0.02,
    I_pattern=None,
):
    """
    mesh_path: path to Day-1 mesh (msh or vtu). Use the *same* RX/RY/H/Z_CENTER/PAD_HEIGHT.
    I_pattern: (E,) array of electrode currents (+I on drive, -I on return, others 0). Sum must be 0.
    Returns: u (N,), U (E,), meta dict
    """
    mesh = meshio.read(str(mesh_path))
    points = mesh.points[:, :3]
    tets = collect_cells(mesh, "tetra")
    tri  = collect_cells(mesh, "triangle")
    if tets.size == 0:
        raise RuntimeError("No tetrahedra in mesh; generate a 3D tet mesh first.")
    if tri.size == 0:
        raise RuntimeError("No boundary triangles in mesh; needed for CEM boundary terms.")

    # Electrode groups
    tri_groups = detect_electrodes(points, tri, E, RX, RY, Z_CENTER, PAD_HEIGHT)

    # Assemble system pieces
    A = assemble_bulk_stiffness(points, tets, sigma=sigma)
    B_list, L_list, area_list = assemble_electrode_terms(points, tri, tri_groups, points.shape[0])
    zc_list = np.full(E, float(zc), dtype=float)

    # Build block matrix
    S = build_block_system(A, B_list, L_list, area_list, zc_list, add_zero_mean=True)

    # RHS
    N = points.shape[0]
    if I_pattern is None:
        raise ValueError("Provide I_pattern (length E) with sum == 0 and exactly two non-zeros ±I.")
    I_pattern = np.asarray(I_pattern, dtype=float).reshape(-1)
    assert I_pattern.shape[0] == E, "I_pattern length must equal number of electrodes E."
    if abs(I_pattern.sum()) > 1e-14:
        raise ValueError("I_pattern must sum to zero (Kirchhoff).")
    # RHS layout: [0_N; I(1..E); 0]  (last 0 for gauge)
    rhs = np.concatenate([np.zeros(N), I_pattern, np.zeros(1)])

    # Solve
    sol = spsolve(S, rhs)
    u = sol[:N]
    U = sol[N:N+E]
    # lambda = sol[-1]

    # Quick current check from constraints: (1/zc) L^T u - (area/zc) U
    inv_z = 1.0 / zc_list
    I_recovered = np.array([invz * (L @ u) - (area * invz) * Ue
                            for invz, L, area, Ue in zip(inv_z, L_list, area_list, U)])

    meta = dict(
        points=points, tets=tets, tri=tri, tri_groups=tri_groups,
        area_list=area_list, L_list=L_list, zc_list=zc_list,
        I_recovered=I_recovered
    )
    return u, U, meta
