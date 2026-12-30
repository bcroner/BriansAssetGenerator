"""
IUCr .cif (Crystallographic Information File) Parser & BDB1 Manifold Exporter
Parses unit-cell parameters, symmetry operations, and fractional atom sites from real .cif files,
generates supercells with covalent/coordination bond struts, and exports Z-tagged .bdb archives.
"""

import math
import os
import re
import sys
from typing import Dict, List, Sequence, Tuple
from bag.ddg_exporter import Vec3, Tri, compute_ddg_manifold, export_ddg_to_bdb
from bag.crystal_unit_cells import _add_octahedron, _add_bond_prism

# Periodic Table lookup: Symbol -> (Atomic Number Z, Covalent Radius in Angstroms)
ELEMENTS: Dict[str, Tuple[int, float]] = {
    "H": (1, 0.31), "He": (2, 0.28), "Li": (3, 1.28), "Be": (4, 0.96),
    "B": (5, 0.84), "C": (6, 0.76), "N": (7, 0.71), "O": (8, 0.66),
    "F": (9, 0.57), "Na": (11, 1.66), "Mg": (12, 1.41), "Al": (13, 1.21),
    "Si": (14, 1.11), "P": (15, 1.07), "S": (16, 1.05), "Cl": (17, 1.02),
    "K": (19, 2.03), "Ca": (20, 1.76), "Sc": (21, 1.70), "Ti": (22, 1.60),
    "V": (23, 1.53), "Cr": (24, 1.39), "Mn": (25, 1.39), "Fe": (26, 1.32),
    "Co": (27, 1.26), "Ni": (28, 1.24), "Cu": (29, 1.32), "Zn": (30, 1.22),
    "Ga": (31, 1.22), "Ge": (32, 1.20), "As": (33, 1.19), "Se": (34, 1.20),
    "Br": (35, 1.20), "Rb": (37, 2.20), "Sr": (38, 1.95), "Y": (39, 1.90),
    "Zr": (40, 1.75), "Nb": (41, 1.64), "Mo": (42, 1.54), "Ru": (44, 1.46),
    "Rh": (45, 1.42), "Pd": (46, 1.39), "Ag": (47, 1.45), "Cd": (48, 1.44),
    "In": (49, 1.42), "Sn": (50, 1.39), "Sb": (51, 1.39), "Te": (52, 1.38),
    "I": (53, 1.39), "Cs": (55, 2.44), "Ba": (56, 2.15), "La": (57, 2.07),
    "Ce": (58, 2.04), "W": (74, 1.62), "Pt": (78, 1.36), "Au": (79, 1.36),
    "Hg": (80, 1.32), "Pb": (82, 1.46), "Bi": (83, 1.48),
}

def _parse_float(token: str, default: float = 0.0) -> float:
    clean = re.sub(r"\([^)]*\)", "", token.strip())
    try:
        return float(clean)
    except ValueError:
        return default

def _clean_symbol(raw: str) -> str:
    m = re.match(r"^([A-Za-z]{1,2})", raw.strip())
    if not m:
        return "C"
    sym = m.group(1).capitalize()
    return sym if sym in ELEMENTS else sym[0]

def _frac_to_cart_matrix(a: float, b: float, c: float, alpha: float, beta: float, gamma: float):
    ar, br, gr = map(math.radians, (alpha, beta, gamma))
    ca, cb, cg = math.cos(ar), math.cos(br), math.cos(gr)
    sg = max(1e-6, math.sin(gr))
    vol_factor = math.sqrt(max(1e-8, 1.0 - ca*ca - cb*cb - cg*cg + 2.0*ca*cb*cg))
    m00 = a
    m01 = b * cg
    m02 = c * cb
    m11 = b * sg
    m12 = c * (ca - cb * cg) / sg
    m22 = c * vol_factor / sg
    return ((m00, m01, m02), (0.0, m11, m12), (0.0, 0.0, m22))

def _apply_symop(expr: str, x: float, y: float, z: float) -> Tuple[float, float, float]:
    parts = [p.strip().lower() for p in expr.strip("'\"").split(",")]
    if len(parts) != 3:
        return (x, y, z)
    env = {"x": x, "y": y, "z": z}
    out = []
    for p in parts:
        if re.fullmatch(r"[xyz0-9.+\-*/ ()]+", p):
            out.append(float(eval(p, {"__builtins__": None}, env)))
        else:
            out.append(0.0)
    return (out[0], out[1], out[2])

def parse_cif(cif_path: str):
    with open(cif_path, "r", encoding="utf-8", errors="ignore") as f:
        raw_lines = [ln.split("#")[0].strip() for ln in f]

    scalars: Dict[str, str] = {}
    loops: List[Tuple[List[str], List[List[str]]]] = []
    i = 0
    while i < len(raw_lines):
        ln = raw_lines[i]
        if not ln:
            i += 1
            continue
        if ln.lower() == "loop_":
            i += 1
            headers: List[str] = []
            while i < len(raw_lines) and raw_lines[i].startswith("_"):
                headers.append(raw_lines[i].split()[0].lower())
                i += 1
            rows: List[List[str]] = []
            while i < len(raw_lines):
                rl = raw_lines[i]
                if not rl:
                    i += 1
                    continue
                if rl.lower() == "loop_" or rl.startswith("_") or rl.lower().startswith("data_"):
                    break
                tokens = re.findall(r"'[^']*'|\"[^\"]*\"|\S+", rl)
                if len(tokens) >= len(headers) and headers:
                    rows.append([t.strip("'\"") for t in tokens[:len(headers)]])
                i += 1
            loops.append((headers, rows))
        elif ln.startswith("_"):
            parts = ln.split(None, 1)
            if len(parts) == 2:
                scalars[parts[0].lower()] = parts[1].strip("'\"")
            i += 1
        else:
            i += 1

    a = _parse_float(scalars.get("_cell_length_a", "5.0"), 5.0)
    b = _parse_float(scalars.get("_cell_length_b", "5.0"), 5.0)
    c = _parse_float(scalars.get("_cell_length_c", "5.0"), 5.0)
    alpha = _parse_float(scalars.get("_cell_angle_alpha", "90.0"), 90.0)
    beta  = _parse_float(scalars.get("_cell_angle_beta", "90.0"), 90.0)
    gamma = _parse_float(scalars.get("_cell_angle_gamma", "90.0"), 90.0)

    symops: List[str] = ["x,y,z"]
    atom_sites: List[Tuple[str, float, float, float]] = []

    for headers, rows in loops:
        for sym_tag in ("_space_group_symop_operation_xyz", "_symmetry_equiv_pos_as_xyz"):
            if sym_tag in headers:
                idx = headers.index(sym_tag)
                symops = [r[idx] for r in rows if len(r) > idx]
        if "_atom_site_fract_x" in headers and "_atom_site_fract_y" in headers and "_atom_site_fract_z" in headers:
            ix = headers.index("_atom_site_fract_x")
            iy = headers.index("_atom_site_fract_y")
            iz = headers.index("_atom_site_fract_z")
            isym = headers.index("_atom_site_type_symbol") if "_atom_site_type_symbol" in headers else (
                headers.index("_atom_site_label") if "_atom_site_label" in headers else -1
            )
            for r in rows:
                sym = _clean_symbol(r[isym]) if isym >= 0 else "C"
                atom_sites.append((sym, _parse_float(r[ix]), _parse_float(r[iy]), _parse_float(r[iz])))

    return (a, b, c, alpha, beta, gamma), symops, atom_sites

def cif_to_bdb(cif_path: str, out_bdb_path: str, supercell: Tuple[int, int, int] = (1, 1, 1)) -> str:
    (a, b, c, alpha, beta, gamma), symops, atom_sites = parse_cif(cif_path)
    mat = _frac_to_cart_matrix(a, b, c, alpha, beta, gamma)

    # Expand symmetry-equivalent positions + periodic cell boundary images
    unique_frac: List[Tuple[str, float, float, float]] = []
    for sym, fx0, fy0, fz0 in atom_sites:
        for op in symops:
            nx, ny, nz = _apply_symop(op, fx0, fy0, fz0)
            nx, ny, nz = nx % 1.0, ny % 1.0, nz % 1.0
            for dx in (0.0, 1.0) if nx < 1e-3 else (0.0,):
                for dy in (0.0, 1.0) if ny < 1e-3 else (0.0,):
                    for dz in (0.0, 1.0) if nz < 1e-3 else (0.0,):
                        cand = (nx + dx, ny + dy, nz + dz)
                        if not any(abs(cand[0]-ux) < 1e-3 and abs(cand[1]-uy) < 1e-3 and abs(cand[2]-uz) < 1e-3 for _, ux, uy, uz in unique_frac):
                            unique_frac.append((sym, cand[0], cand[1], cand[2]))

    na, nb, nc = supercell
    atoms_cart: List[Tuple[str, int, float, Vec3]] = []
    for ia in range(na):
        for ib in range(nb):
            for ic in range(nc):
                for sym, fx, fy, fz in unique_frac:
                    ux, uy, uz = fx + ia, fy + ib, fz + ic
                    cx = mat[0][0]*ux + mat[0][1]*uy + mat[0][2]*uz
                    cy = mat[1][0]*ux + mat[1][1]*uy + mat[1][2]*uz
                    cz = mat[2][0]*ux + mat[2][1]*uy + mat[2][2]*uz
                    if not any(math.dist((cx, cy, cz), p[3]) < 0.15 for p in atoms_cart):
                        z_num, cov_r = ELEMENTS.get(sym, (6, 0.76))
                        atoms_cart.append((sym, z_num, cov_r, (cx, cy, cz)))

    verts: List[Vec3] = []
    faces: List[Tri] = []
    z_tags: List[int] = []

    for sym, z_num, cov_r, pos in atoms_cart:
        vis_r = max(0.24, min(0.58, cov_r * 0.34))
        _add_octahedron(verts, faces, z_tags, pos, vis_r, z_num)

    for i, (_, _, r0, p0) in enumerate(atoms_cart):
        for _, _, r1, p1 in atoms_cart[i + 1:]:
            d = math.dist(p0, p1)
            if 0.2 < d <= (r0 + r1 + 0.45):
                _add_bond_prism(verts, faces, z_tags, p0, p1, radius=0.065)

    manifold = compute_ddg_manifold(verts, faces)
    os.makedirs(os.path.dirname(os.path.abspath(out_bdb_path)), exist_ok=True)
    export_ddg_to_bdb(manifold, out_bdb_path, atomic_numbers=z_tags)
    print(f"[CIF -> BDB1] {os.path.basename(cif_path)} -> {out_bdb_path} | Atoms={len(atoms_cart)} | Verts={len(verts)} | Faces={len(faces)}")
    return out_bdb_path

if __name__ == "__main__":
    if len(sys.argv) < 3:
        print("Usage: PYTHONPATH=. python3 bag/cif_importer.py <input.cif> <output.bdb> [na nb nc]")
        sys.exit(1)
    sc = (int(sys.argv[3]), int(sys.argv[4]), int(sys.argv[5])) if len(sys.argv) >= 6 else (1, 1, 1)
    cif_to_bdb(sys.argv[1], sys.argv[2], supercell=sc)
