#Day 5 II
# src/electrodes.py

import re, numpy as np
from .io_gmsh import concat_cells, get_cell_tags, phys_tag_to_name_map

def _ellipse_angle(x, y, rx, ry):
    t = np.arctan2(y/ry, x/rx)
    t[t < 0] += 2*np.pi
    return t

def _band_sector_groups(points, tri, E, RX, RY, Z_CENTER, PAD_HEIGHT):
    p0, p1, p2 = points[tri[:,0]], points[tri[:,1]], points[tri[:,2]]
    cent = (p0 + p1 + p2) / 3.0
    zmin, zmax = Z_CENTER - PAD_HEIGHT/2, Z_CENTER + PAD_HEIGHT/2
    band = np.where((cent[:,2] >= zmin) & (cent[:,2] <= zmax))[0]
    if band.size == 0:
        raise RuntimeError("No boundary triangles in electrode z-band; increase PAD_HEIGHT or re-mesh.")
    t = _ellipse_angle(cent[band,0], cent[band,1], RX, RY)
    sector = (t / (2*np.pi/E)).astype(int)
    sector[sector == E] = 0
    groups = [band[sector == k] for k in range(E)]
    if any(len(g) == 0 for g in groups):
        raise RuntimeError("Some electrodes got zero triangles from band/sector; widen PAD_HEIGHT or refine mesh.")
    labels = [f"E{k+1:02d}" for k in range(E)]
    return groups, labels

def _name_based_groups(mesh, E, tri):
    tri_tags = get_cell_tags(mesh, "triangle", key="gmsh:physical")
    if tri_tags.size == 0:
        return None
    tag2name = phys_tag_to_name_map(mesh)
    # Pick triangle tags whose names look like E01..E16 (or e01..)
    pat = re.compile(r"^[Ee](\d{2})$")
    picks = []
    for tag in np.unique(tri_tags):
        name = tag2name.get(int(tag), "")
        m = pat.match(name)
        if m:
            idx = int(m.group(1)) - 1
            if 0 <= idx < E:
                picks.append((idx, tag))
    if len(picks) != E:
        return None  # not all present
    groups = [np.where(tri_tags == tag)[0] for (idx, tag) in sorted(picks)]
    labels = [f"E{k+1:02d}" for k, _ in sorted(picks)]
    if any(len(g) == 0 for g in groups):
        return None
    return groups, labels

def auto_find_electrodes(mesh, E, RX, RY, Z_CENTER, PAD_HEIGHT, prefer_names=True):
    """
    Returns (tri_groups, labels). Tries Physical-Name mapping first, then falls back to band/sector.
    """
    points = mesh.points[:, :3]
    tri = concat_cells(mesh, "triangle")
    if tri.size == 0:
        raise RuntimeError("No boundary triangles in mesh; CEM needs surface tris.")
    if prefer_names:
        named = _name_based_groups(mesh, E, tri)
        if named is not None:
            return named
    return _band_sector_groups(points, tri, E, RX, RY, Z_CENTER, PAD_HEIGHT)
