import numpy as np
import pytest

from bag import ddg_exporter as ddg
from bag.core.mesh_baker import extract_surface


def sphere(res=40, r=0.6):
    lin = np.linspace(-1, 1, res)
    x, y, z = np.meshgrid(lin, lin, lin, indexing="ij")
    return extract_surface(np.sqrt(x * x + y * y + z * z) - r)


def test_numpy_and_plain_python_agree():
    v, f = sphere(20)
    v, f = [tuple(p) for p in v.tolist()], [tuple(t) for t in f.tolist()]
    a, b = ddg._compute_python(v, f), ddg._compute_numpy(v, f)
    assert a["faces"] == b["faces"]
    assert np.allclose(a["dual_vertex_areas"], b["dual_vertex_areas"])
    assert np.allclose(a["mean_curvature"], b["mean_curvature"])
    assert np.allclose(a["cotan_edges"], b["cotan_edges"])


def test_sphere_area_and_mean_curvature():
    m = ddg.compute_ddg_manifold(*sphere(r=0.6))
    area = np.array(m["dual_vertex_areas"])
    assert area.sum() == pytest.approx(4 * np.pi * 0.36, rel=0.01)
    assert np.average(m["mean_curvature"], weights=area) == pytest.approx(1 / 0.6, rel=0.03)


def test_curvature_scales_down_to_small_meshes():
    v, f = sphere(20)
    big, small = ddg.compute_ddg_manifold(v, f), ddg.compute_ddg_manifold(v * 1e-3, f)
    assert np.allclose(np.array(small["mean_curvature"]) * 1e-3, big["mean_curvature"], rtol=1e-6)


def test_round_trip_does_not_drift(tmp_path):
    rng = np.random.default_rng(0)
    v = [tuple(p) for p in (rng.random((60_000, 3)) * 1000).tolist()]
    path = str(tmp_path / "m.bdb")
    m = {"vertices": v, "faces": [(0, 1, 2)], "cotan_edges": [(0, 1, 0.5)]}
    ddg.export_ddg_to_bdb(m, path, atomic_numbers=[8] * len(v))
    back = ddg.load_bdb(path)
    assert np.abs(np.array(back["vertices"]) - np.array(v)).max() < 2e-4
    assert back["faces"] == [(0, 1, 2)] and back["cotan_edges"] == [(0, 1, 0.5)]
    assert back["flags"] == 0x0007 and set(back["atomic_numbers"]) == {8}


def test_bad_archives(tmp_path):
    with pytest.raises(ValueError):
        ddg.export_ddg_to_bdb({"vertices": [(0, 0, 0)], "faces": [], "cotan_edges": []}, str(tmp_path / "x"), [1, 2])
    (tmp_path / "junk").write_bytes(b"\0" * 64)
    with pytest.raises(ValueError):
        ddg.load_bdb(str(tmp_path / "junk"))
