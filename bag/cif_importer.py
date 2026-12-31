"""
IUCr .cif (Crystallographic Information File) Parser & BDB1 Manifold Exporter
Parses unit-cell parameters, symmetry operations, and fractional atom sites from real .cif files,
generates supercells with covalent/coordination bond struts, and exports Z-tagged .bdb archives.
"""

import argparse
import math
import os
import re
import sys
from typing import Dict, Iterator, List, Optional, Sequence, Tuple

if __package__ in (None, ""):  # run as a script, which is how BriansGameEngine calls it
    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from bag.crystal_unit_cells import _add_bond_prism, _add_octahedron
from bag.ddg_exporter import Tri, Vec3, compute_ddg_manifold, export_ddg_to_bdb

# Symbol -> (Atomic Number Z, Covalent Radius in Angstroms)
_RADII = """
H .31 He .28 Li 1.28 Be .96 B .84 C .76 N .71 O .66 F .57 Ne .58 Na 1.66 Mg 1.41 Al 1.21 Si 1.11
P 1.07 S 1.05 Cl 1.02 Ar 1.06 K 2.03 Ca 1.76 Sc 1.70 Ti 1.60 V 1.53 Cr 1.39 Mn 1.39 Fe 1.32 Co 1.26
Ni 1.24 Cu 1.32 Zn 1.22 Ga 1.22 Ge 1.20 As 1.19 Se 1.20 Br 1.20 Kr 1.16 Rb 2.20 Sr 1.95 Y 1.90 Zr 1.75
Nb 1.64 Mo 1.54 Tc 1.47 Ru 1.46 Rh 1.42 Pd 1.39 Ag 1.45 Cd 1.44 In 1.42 Sn 1.39 Sb 1.39 Te 1.38 I 1.39
Xe 1.40 Cs 2.44 Ba 2.15 La 2.07 Ce 2.04 Pr 2.03 Nd 2.01 Pm 1.99 Sm 1.98 Eu 1.98 Gd 1.96 Tb 1.94 Dy 1.92
Ho 1.92 Er 1.89 Tm 1.90 Yb 1.87 Lu 1.87 Hf 1.75 Ta 1.70 W 1.62 Re 1.51 Os 1.44 Ir 1.41 Pt 1.36 Au 1.36
Hg 1.32 Tl 1.45 Pb 1.46 Bi 1.48 Po 1.40 At 1.50 Rn 1.50 Fr 2.60 Ra 2.21 Ac 2.15 Th 2.06 Pa 2.00 U 1.96
Np 1.90 Pu 1.87 Am 1.80 Cm 1.69
""".split()
ELEMENTS: Dict[str, Tuple[int, float]] = {
    _RADII[i]: (i // 2 + 1, float(_RADII[i + 1])) for i in range(0, len(_RADII), 2)
}
ELEMENTS["D"] = ELEMENTS["T"] = ELEMENTS["H"]

BOND_TOLERANCE = 0.45


def _parse_float(token: str) -> float:
    """CIF numbers may carry a standard uncertainty: 5.4630(2)."""
    try:
        return float(re.sub(r"\([^)]*\)", "", token.strip()))
    except ValueError:
        raise ValueError(f"'{token}' is not a number") from None


def _clean_symbol(raw: str) -> str:
    """Element from a type symbol or site label: 'Ca2+', 'Fe1', 'OW', 'SI'."""
    m = re.match(r"^([A-Za-z]{1,2})", raw.strip())
    if m:
        sym = m.group(1).capitalize()
        for candidate in (sym, sym[0]):
            if candidate in ELEMENTS:
                return candidate
    raise ValueError(f"Unrecognised element in '{raw}'")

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

_SYMOP_TERM = re.compile(r"([+-]?)(?:(\d+(?:\.\d*)?|\.\d+)(?:/(\d+(?:\.\d*)?))?\*?)?([xyz]?)")


def _parse_symop(expr: str) -> List[Tuple[float, float, float, float]]:
    """'-y+1/2, x-y, z+1/3' -> one (x, y, z, constant) row per coordinate."""
    parts = expr.replace(" ", "").lower().split(",")
    if len(parts) != 3:
        raise ValueError(f"Symmetry operation '{expr}' does not have three parts")
    rows = []
    for part in parts:
        row = [0.0, 0.0, 0.0, 0.0]
        pos = 0
        while pos < len(part):
            m = _SYMOP_TERM.match(part, pos)
            sign, num, den, axis = m.groups()
            if m.end() == pos or not (num or axis) or (pos > 0 and not sign) or (den and float(den) == 0):
                raise ValueError(f"Cannot read symmetry operation '{expr}'")
            value = (float(num) if num else 1.0) / (float(den) if den else 1.0)
            row["xyz".index(axis) if axis else 3] += -value if sign == "-" else value
            pos = m.end()
        if not part:
            raise ValueError(f"Cannot read symmetry operation '{expr}'")
        rows.append(tuple(row))
    return rows


def _apply_symop(expr: str, x: float, y: float, z: float) -> Tuple[float, float, float]:
    r = _parse_symop(expr)
    return tuple(a * x + b * y + c * z + d for a, b, c, d in r)  # type: ignore[return-value]


_CIF_TOKEN = re.compile(r"""'(?:[^']|'(?=\S))*'(?=\s|$)|"(?:[^"]|"(?=\S))*"(?=\s|$)|\#.*|\S+""")


def _tokenize(text: str) -> Iterator[Tuple[str, bool]]:
    """Yield (token, was_quoted). Handles comments, quotes and semicolon text blocks."""
    lines = iter(text.splitlines())
    for line in lines:
        if line.startswith(";"):
            block = [line[1:]]
            for more in lines:
                if more.startswith(";"):
                    break
                block.append(more)
            yield "\n".join(block).strip(), True
            continue
        for tok in _CIF_TOKEN.findall(line):
            if tok[0] == "#":
                break
            quoted = len(tok) > 1 and tok[0] in "'\"" and tok[-1] == tok[0]
            yield (tok[1:-1] if quoted else tok), quoted


def parse_cif(cif_path: str):
    """Returns ((a, b, c, alpha, beta, gamma), symmetry operations, [(symbol, x, y, z)])."""
    with open(cif_path, "r", encoding="utf-8-sig", errors="ignore") as f:
        tokens = list(_tokenize(f.read()))

    def is_tag(i: int) -> bool:
        return tokens[i][0].startswith("_") and not tokens[i][1]

    def ends_values(i: int) -> bool:
        tok, quoted = tokens[i]
        return not quoted and (tok.startswith("_") or tok.lower() == "loop_" or tok.lower().startswith("data_"))

    def tag(i: int) -> str:
        return tokens[i][0].lower().replace(".", "_")

    scalars: Dict[str, str] = {}
    loops: List[Dict[str, List[str]]] = []
    i, n, blocks = 0, len(tokens), 0
    while i < n:
        tok, quoted = tokens[i]
        if not quoted and tok.lower().startswith("data_"):
            blocks += 1
            if blocks > 1 and any("_atom_site_fract_x" in lp for lp in loops):
                break  # one structure per file: the first block that has atoms
            scalars, loops = {}, []
            i += 1
        elif not quoted and tok.lower() == "loop_":
            i += 1
            headers = []
            while i < n and is_tag(i):
                headers.append(tag(i))
                i += 1
            values = []
            while i < n and not ends_values(i):
                values.append(tokens[i][0])
                i += 1
            if headers:
                if len(values) % len(headers):
                    raise ValueError(f"Loop starting with {headers[0]} has an incomplete row")
                loops.append({h: values[k::len(headers)] for k, h in enumerate(headers)})
        elif is_tag(i) and i + 1 < n and not ends_values(i + 1):
            scalars[tag(i)] = tokens[i + 1][0]
            i += 2
        else:
            i += 1

    cell = []
    for name in ("length_a", "length_b", "length_c", "angle_alpha", "angle_beta", "angle_gamma"):
        if f"_cell_{name}" not in scalars:
            raise ValueError(f"Missing _cell_{name}")
        cell.append(_parse_float(scalars[f"_cell_{name}"]))

    symops: List[str] = []
    atom_sites: List[Tuple[str, float, float, float]] = []
    for lp in loops:
        for sym_tag in ("_space_group_symop_operation_xyz", "_symmetry_equiv_pos_as_xyz"):
            if sym_tag in lp and not symops:
                symops = lp[sym_tag]
        if all(f"_atom_site_fract_{ax}" in lp for ax in "xyz"):
            names = lp.get("_atom_site_type_symbol") or lp.get("_atom_site_label")
            if names is None:
                raise ValueError("Atom sites have neither a type symbol nor a label")
            for name, *xyz in zip(names, *(lp[f"_atom_site_fract_{ax}"] for ax in "xyz")):
                if any(v in ("?", ".") for v in xyz):
                    continue  # site listed without a position
                atom_sites.append((_clean_symbol(name), *map(_parse_float, xyz)))
    if not symops:
        single = scalars.get("_space_group_symop_operation_xyz") or scalars.get("_symmetry_equiv_pos_as_xyz")
        symops = [single or "x,y,z"]
    if not atom_sites:
        raise ValueError("No atom sites with fractional coordinates")
    return tuple(cell), symops, atom_sites


def expand_cell(symops: Sequence[str], atom_sites, tol: float = 1e-3) -> List[Tuple[str, float, float, float]]:
    """Every distinct atom of one unit cell, with coordinates in [0, 1)."""
    ops = [_parse_symop(op) for op in symops]
    out: List[Tuple[str, float, float, float]] = []
    for sym, *site in atom_sites:
        for op in ops:
            frac = []
            for a, b, c, d in op:
                f = (a * site[0] + b * site[1] + c * site[2] + d) % 1.0
                frac.append(0.0 if f < tol or f > 1.0 - tol else f)
            # Compare around the cell edge too, so 0.9995 and 0.0005 are one atom
            if not any(all(abs((p - q + 0.5) % 1.0 - 0.5) < tol for p, q in zip(frac, o[1:])) for o in out):
                out.append((sym, *frac))
    return out


def _bonded_pairs(atoms) -> Iterator[Tuple[int, int]]:
    """Index pairs closer than their covalent radii plus tolerance, found through a cell grid."""
    size = 2.0 * max(a[2] for a in atoms) + BOND_TOLERANCE
    grid: Dict[Tuple[int, int, int], List[int]] = {}
    keys = [tuple(int(math.floor(c / size)) for c in a[3]) for a in atoms]
    for i, key in enumerate(keys):
        grid.setdefault(key, []).append(i)
    for i, (kx, ky, kz) in enumerate(keys):
        near = sorted(
            j for dx in (-1, 0, 1) for dy in (-1, 0, 1) for dz in (-1, 0, 1)
            for j in grid.get((kx + dx, ky + dy, kz + dz), ()) if j > i
        )
        for j in near:
            if 0.2 < math.dist(atoms[i][3], atoms[j][3]) <= atoms[i][2] + atoms[j][2] + BOND_TOLERANCE:
                yield i, j


def cif_to_bdb(cif_path: str, out_bdb_path: str, supercell: Tuple[int, int, int] = (1, 1, 1)) -> str:
    if len(supercell) != 3 or any(int(n) != n or n < 1 for n in supercell):
        raise ValueError("Supercell dimensions must be three whole numbers of at least 1")
    cell, symops, atom_sites = parse_cif(cif_path)
    mat = _frac_to_cart_matrix(*cell)

    # Atoms on a cell face also appear on the opposite outer face, which closes the drawn block
    atoms: List[Tuple[str, int, float, Vec3]] = []
    for sym, *frac in expand_cell(symops, atom_sites):
        spans = [range(int(n) + (1 if f == 0.0 else 0)) for f, n in zip(frac, supercell)]
        for ia in spans[0]:
            for ib in spans[1]:
                for ic in spans[2]:
                    u = (frac[0] + ia, frac[1] + ib, frac[2] + ic)
                    pos = tuple(sum(mat[r][k] * u[k] for k in range(3)) for r in range(3))
                    atoms.append((sym, *ELEMENTS[sym], pos))

    verts: List[Vec3] = []
    faces: List[Tri] = []
    z_tags: List[int] = []
    for _, z_num, cov_r, pos in atoms:
        _add_octahedron(verts, faces, z_tags, pos, max(0.24, min(0.58, cov_r * 0.34)), z_num)
    for i, j in _bonded_pairs(atoms):
        _add_bond_prism(verts, faces, z_tags, atoms[i][3], atoms[j][3], radius=0.065)

    manifold = compute_ddg_manifold(verts, faces)
    os.makedirs(os.path.dirname(os.path.abspath(out_bdb_path)), exist_ok=True)
    export_ddg_to_bdb(manifold, out_bdb_path, atomic_numbers=z_tags)
    print(f"[CIF -> BDB1] {os.path.basename(cif_path)} -> {out_bdb_path} | Atoms={len(atoms)} | Verts={len(verts)} | Faces={len(faces)}")
    return out_bdb_path


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(prog="bag-cif", description="Convert a .cif crystal structure to a Z-tagged .bdb")
    parser.add_argument("cif")
    parser.add_argument("bdb")
    parser.add_argument("supercell", nargs="*", type=int, metavar="N", help="na nb nc (default 1 1 1)")
    args = parser.parse_args(argv)
    if len(args.supercell) not in (0, 3):
        parser.error("give three supercell dimensions, or none")
    try:
        cif_to_bdb(args.cif, args.bdb, supercell=tuple(args.supercell) or (1, 1, 1))
    except (OSError, ValueError) as exc:
        print(f"[CIF -> BDB1] ERROR: {args.cif}: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
