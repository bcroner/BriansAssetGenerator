"""
Crystallographic Unit-Cell & Supercell Manifold Generator (BDB1 + Per-Vertex Atomic Numbers Z)
"""
import argparse
import math
import os
from typing import List, Optional, Sequence, Tuple

from bag.ddg_exporter import Vec3, Tri, compute_ddg_manifold, export_ddg_to_bdb

def _add_octahedron(verts: List[Vec3], faces: List[Tri], z_tags: List[int], center: Vec3, r: float, z_num: int) -> None:
    base = len(verts)
    cx, cy, cz = center
    verts.extend([
        (cx + r, cy, cz), (cx - r, cy, cz),
        (cx, cy + r, cz), (cx, cy - r, cz),
        (cx, cy, cz + r), (cx, cy, cz - r),
    ])
    z_tags.extend([z_num] * 6)
    for a, b, c in ((0,2,4),(2,1,4),(1,3,4),(3,0,4),(2,0,5),(1,2,5),(3,1,5),(0,3,5)):
        faces.append((base + a, base + b, base + c))

def _add_bond_prism(verts: List[Vec3], faces: List[Tri], z_tags: List[int], p0: Vec3, p1: Vec3, radius: float = 0.065) -> None:
    dx, dy, dz = p1[0] - p0[0], p1[1] - p0[1], p1[2] - p0[2]
    L = math.sqrt(dx*dx + dy*dy + dz*dz)
    if L < 1e-6: return
    ux, uy, uz = dx/L, dy/L, dz/L
    ref = (0.0, 1.0, 0.0) if abs(uy) < 0.9 else (1.0, 0.0, 0.0)
    vx, vy, vz = uy*ref[2] - uz*ref[1], uz*ref[0] - ux*ref[2], ux*ref[1] - uy*ref[0]
    vn = math.sqrt(vx*vx + vy*vy + vz*vz)
    vx, vy, vz = vx/vn, vy/vn, vz/vn
    wx, wy, wz = uy*vz - uz*vy, uz*vx - ux*vz, ux*vy - uy*vx
    base = len(verts)
    for k in range(3):
        ang = 2.0 * math.pi * k / 3.0
        ox = (math.cos(ang)*vx + math.sin(ang)*wx) * radius
        oy = (math.cos(ang)*vy + math.sin(ang)*wy) * radius
        oz = (math.cos(ang)*vz + math.sin(ang)*wz) * radius
        verts.append((p0[0]+ox, p0[1]+oy, p0[2]+oz))
        verts.append((p1[0]+ox, p1[1]+oy, p1[2]+oz))
    z_tags.extend([0] * 6)  # Z = 0 denotes covalent/ionic bond strut
    for k in range(3):
        kn = (k + 1) % 3
        a0, a1, b0, b1 = base + 2*k, base + 2*k + 1, base + 2*kn, base + 2*kn + 1
        faces.extend([(a0, b0, b1), (a0, b1, a1)])
    # End caps, so every strut is a closed surface and its curvature is defined at the rims
    faces.extend([(base, base + 4, base + 2), (base + 1, base + 3, base + 5)])

def build_zncl2_network():
    v, f, z = [], [], []
    zn = (0.0, 0.0, 0.0)
    _add_octahedron(v, f, z, zn, 0.42, 30)  # Zn (Z=30)
    d = 1.32
    for cl in ((d, d, d), (d, -d, -d), (-d, d, -d), (-d, -d, d)):
        _add_octahedron(v, f, z, cl, 0.50, 17)  # Cl (Z=17)
        _add_bond_prism(v, f, z, zn, cl, 0.07)
    return v, f, z

def build_cdi2_layers():
    v, f, z = [], [], []
    for layer_y in (-1.7, 1.7):
        cd = (0.0, layer_y, 0.0)
        _add_octahedron(v, f, z, cd, 0.46, 48)  # Cd (Z=48)
        for k in range(6):
            ang = math.pi * k / 3.0
            dy = 0.82 if (k % 2 == 0) else -0.82
            iod = (2.1 * math.cos(ang), layer_y + dy, 2.1 * math.sin(ang))
            _add_octahedron(v, f, z, iod, 0.56, 53)  # I (Z=53)
            _add_bond_prism(v, f, z, cd, iod, 0.07)
    return v, f, z

def build_hgcl2_crystal():
    v, f, z = [], [], []
    for z_off in (-1.45, 1.45):
        hg = (0.0, 0.0, z_off)
        _add_octahedron(v, f, z, hg, 0.48, 80)  # Hg (Z=80)
        for sx in (-1.0, 1.0):
            cl = (sx * 2.25, 0.0, z_off)
            _add_octahedron(v, f, z, cl, 0.46, 17)  # Cl (Z=17)
            _add_bond_prism(v, f, z, hg, cl, 0.075)
    return v, f, z

def build_nacl_rocksalt():
    v, f, z = [], [], []
    a, sites = 2.82, []
    for ix in (-1, 0, 1):
        for iy in (-1, 0, 1):
            for iz in (-1, 0, 1):
                is_cl = ((ix + iy + iz) % 2 != 0)
                pos = (ix * a, iy * a, iz * a)
                _add_octahedron(v, f, z, pos, 0.56 if is_cl else 0.36, 17 if is_cl else 11)  # Cl=17, Na=11
                sites.append((ix, iy, iz, pos))
    for i, (x0, y0, z0, p0) in enumerate(sites):
        for x1, y1, z1, p1 in sites[i+1:]:
            if abs(x0-x1) + abs(y0-y1) + abs(z0-z1) == 1:
                _add_bond_prism(v, f, z, p0, p1, 0.07)
    return v, f, z

def build_diamond_cubic():
    v, f, z = [], [], []
    a = 3.567
    basis = [
        (0,0,0),(1,0,0),(0,1,0),(0,0,1),(1,1,0),(1,0,1),(0,1,1),(1,1,1),
        (0.5,0.5,0),(0.5,0,0.5),(0,0.5,0.5),(0.5,0.5,1),(0.5,1,0.5),(1,0.5,0.5),
        (0.25,0.25,0.25),(0.75,0.75,0.25),(0.75,0.25,0.75),(0.25,0.75,0.75)
    ]
    atoms = [((fx-0.5)*a, (fy-0.5)*a, (fz-0.5)*a) for fx, fy, fz in basis]
    for pos in atoms:
        _add_octahedron(v, f, z, pos, 0.34, 6)  # Carbon (Z=6)
    cutoff = a * (math.sqrt(3.0) / 4.0) * 1.08
    for i, p0 in enumerate(atoms):
        for p1 in atoms[i+1:]:
            if 0.1 < math.dist(p0, p1) <= cutoff:
                _add_bond_prism(v, f, z, p0, p1, 0.075)
    return v, f, z

def build_hexagonal_ice_ih():
    v, f, z = [], [], []
    oxygens = []
    for layer in (-1, 1):
        zb = layer * 1.85
        for k in range(6):
            ang = math.pi * k / 3.0
            oxygens.append((2.60 * math.cos(ang), zb + (0.36 if k % 2 == 0 else -0.36), 2.60 * math.sin(ang)))
    for o_pos in oxygens:
        _add_octahedron(v, f, z, o_pos, 0.42, 8)  # Oxygen (Z=8)
    for i, o0 in enumerate(oxygens):
        for o1 in oxygens[i+1:]:
            if 1.0 < math.dist(o0, o1) < 3.9:
                hp = tuple(o0[d] + 0.36 * (o1[d] - o0[d]) for d in range(3))
                _add_octahedron(v, f, z, hp, 0.22, 1)  # Hydrogen (Z=1)
                _add_bond_prism(v, f, z, o0, hp, 0.065)
                _add_bond_prism(v, f, z, hp, o1, 0.045)
    return v, f, z

def build_cubic_perovskite():
    v, f, z = [], [], []
    h = 1.95
    b_site = (0.0, 0.0, 0.0)
    _add_octahedron(v, f, z, b_site, 0.44, 22)  # Ti (Z=22)
    x_sites = [(h,0,0),(-h,0,0),(0,h,0),(0,-h,0),(0,0,h),(0,0,-h)]
    for xp in x_sites:
        _add_octahedron(v, f, z, xp, 0.38, 8)  # O (Z=8)
        _add_bond_prism(v, f, z, b_site, xp, 0.075)
    for i, x0 in enumerate(x_sites):
        for x1 in x_sites[i+1:]:
            if math.dist(x0, x1) < h * 1.5:
                _add_bond_prism(v, f, z, x0, x1, 0.045)
    for sx in (-1, 1):
        for sy in (-1, 1):
            for sz in (-1, 1):
                _add_octahedron(v, f, z, (sx*h, sy*h, sz*h), 0.52, 20)  # Ca (Z=20)
    return v, f, z

def export_all_crystals(out_dir: str) -> None:
    os.makedirs(out_dir, exist_ok=True)
    specs = [
        ("zncl2_network.bdb", build_zncl2_network),
        ("cdi2_layers.bdb", build_cdi2_layers),
        ("hgcl2_crystal.bdb", build_hgcl2_crystal),
        ("nacl_rocksalt.bdb", build_nacl_rocksalt),
        ("diamond_cubic.bdb", build_diamond_cubic),
        ("ice_ih_hexagonal.bdb", build_hexagonal_ice_ih),
        ("perovskite_catio3.bdb", build_cubic_perovskite),
    ]
    for fname, fn in specs:
        verts, faces, z_tags = fn()
        m = compute_ddg_manifold(verts, faces)
        out_path = os.path.join(out_dir, fname)
        export_ddg_to_bdb(m, out_path, atomic_numbers=z_tags)
        print(f"[BriansAssetGenerator] Exported {fname} | Verts={len(verts)} | Z_Tags={len(z_tags)} (flag 0x0004)")

def main(argv: Optional[Sequence[str]] = None) -> int:
    engine_dir = os.path.expanduser("~/Documents/GitHub/BriansGameEngine/Sandbox/Crystals")
    parser = argparse.ArgumentParser(prog="bag-crystals", description="Write the built-in crystal set as .bdb archives")
    parser.add_argument("out_dir", nargs="?", default=engine_dir if os.path.isdir(engine_dir) else "crystals")
    export_all_crystals(parser.parse_args(argv).out_dir)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
