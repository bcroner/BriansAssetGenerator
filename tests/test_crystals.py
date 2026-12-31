import math
import subprocess
import sys
from collections import Counter
from pathlib import Path

import pytest

from bag import crystal_unit_cells as cells
from bag.cif_importer import (
    ELEMENTS, _apply_symop, _clean_symbol, _frac_to_cart_matrix, cif_to_bdb, expand_cell, main, parse_cif,
)
from bag.ddg_exporter import load_bdb

ROOT = Path(__file__).resolve().parent.parent
MASS = {"Si": 28.085, "O": 15.999, "Ca": 40.078, "F": 18.998, "C": 12.011, "Ti": 47.867}


@pytest.mark.parametrize("name, contents, density", [
    ("alpha_quartz_sio2", {"Si": 3, "O": 6}, 2.65),
    ("cod_1000043_fluorite_caf2", {"Ca": 4, "F": 8}, 3.18),
    ("cod_1010928_calcite_caco3", {"Ca": 6, "C": 6, "O": 18}, 2.71),
    ("rutile_tio2", {"Ti": 2, "O": 4}, 4.25),
])
def test_samples_have_the_minerals_real_composition_and_density(name, contents, density):
    cell, ops, sites = parse_cif(str(ROOT / "samples_cif" / f"{name}.cif"))
    counts = Counter(a[0] for a in expand_cell(ops, sites))
    assert counts == contents
    m = _frac_to_cart_matrix(*cell)
    grams = sum(MASS[s] * n for s, n in counts.items()) * 1.66054
    assert grams / (m[0][0] * m[1][1] * m[2][2]) == pytest.approx(density, abs=0.02)


def test_elements():
    assert ELEMENTS["Nd"][0] == 60 and ELEMENTS["Cm"][0] == 96 and ELEMENTS["Au"] == (79, 1.36)
    assert [_clean_symbol(s) for s in ("Ca2+", "OW1", "SI", "Nd3+", "Cl1", "D")] == ["Ca", "O", "Si", "Nd", "Cl", "D"]
    with pytest.raises(ValueError):
        _clean_symbol("?")


def test_symmetry_operations():
    assert _apply_symop("-y+1/2, x-y, z+1/3", 0.1, 0.2, 0.3) == pytest.approx((0.3, -0.1, 0.3 + 1 / 3))
    assert _apply_symop("1/2+x,0.25-y,2/3*z", 0.1, 0.2, 0.3) == pytest.approx((0.6, 0.05, 0.2))
    for bad in ("x,y", "x,y,9**9", "x,y,__import__('os')", "x,y,", "x,y,z/0", "x,y,1/0"):
        with pytest.raises(ValueError):
            _apply_symop(bad, 0, 0, 0)


def test_cif_syntax(tmp_path):
    cif = tmp_path / "odd.cif"
    cif.write_text("""data_x  # comment
_title
;
_cell_length_a 99
loop_
;
_cell_length_a 4.0(2) _cell_length_b 4.0
_cell_length_c 4.0
_cell_angle_alpha 90 _cell_angle_beta 90 _cell_angle_gamma 90
loop_
_atom_site.label
_atom_site.note
_atom_site.fract_x
_atom_site.fract_y
_atom_site.fract_z
Nd1 'it's # quoted' 0.0 0.0
0.0
O1 "a b" 0.5 0.5 0.5
O2 none ? ? ?
""")
    cell, ops, sites = parse_cif(str(cif))
    assert cell[0] == 4.0 and ops == ["x,y,z"]
    assert sites == [("Nd", 0.0, 0.0, 0.0), ("O", 0.5, 0.5, 0.5)]
    # Nd sits on the corner of the cell: 8 copies close the box
    m = load_bdb(cif_to_bdb(str(cif), str(tmp_path / "o.bdb")))
    assert Counter(m["atomic_numbers"])[60] == 8 * 6 and Counter(m["atomic_numbers"])[8] == 6


def test_atoms_that_nearly_wrap_around_are_one_atom():
    assert len(expand_cell(["x,y,z", "-x,-y,-z"], [("O", 0.0004, 0.9996, 0.0)])) == 1


def test_bad_cif_reports_and_fails(tmp_path, capsys):
    bad = tmp_path / "bad.cif"
    bad.write_text("data_x\n_cell_length_a 4\n")
    assert main([str(bad), str(tmp_path / "o.bdb")]) == 1
    assert "Missing _cell_length_b" in capsys.readouterr().err
    assert not (tmp_path / "o.bdb").exists()


def test_engine_invocation_without_third_party_packages(tmp_path):
    out = tmp_path / "q.bdb"
    run = subprocess.run(
        [sys.executable, "-S", str(ROOT / "bag" / "cif_importer.py"),
         str(ROOT / "samples_cif" / "alpha_quartz_sio2.cif"), str(out), "2", "2", "2"],
        capture_output=True, text=True, cwd=tmp_path,
    )
    assert run.returncode == 0, run.stderr
    assert len(load_bdb(str(out))["atomic_numbers"]) > 0


@pytest.mark.parametrize("build", [
    cells.build_zncl2_network, cells.build_cdi2_layers, cells.build_hgcl2_crystal, cells.build_nacl_rocksalt,
    cells.build_diamond_cubic, cells.build_hexagonal_ice_ih, cells.build_cubic_perovskite,
])
def test_crystals_are_closed_and_face_outward(build):
    v, f, z = build()
    assert len(v) == len(z)
    directed = Counter((t[i], t[(i + 1) % 3]) for t in f for i in range(3))
    assert all(n == 1 and directed[(b, a)] == 1 for (a, b), n in directed.items())
    vol = sum(
        v[a][0] * (v[b][1] * v[c][2] - v[b][2] * v[c][1])
        + v[a][1] * (v[b][2] * v[c][0] - v[b][0] * v[c][2])
        + v[a][2] * (v[b][0] * v[c][1] - v[b][1] * v[c][0]) for a, b, c in f
    )
    assert vol > 0 and math.isfinite(vol)
