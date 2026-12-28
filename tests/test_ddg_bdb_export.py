import os
import struct
import tempfile
import numpy as np
from bag.core.mesh_baker import extract_and_bake_glb
from bag.ddg_exporter import BDB_DDG_MAGIC, STREAM_TYPE_DDG_MANIFOLD, compute_ddg_manifold, export_ddg_to_bdb

def test_ddg_and_bdb_export() -> None:
    verts = [
        (1.0,  1.0,  1.0),
        (1.0, -1.0, -1.0),
        (-1.0, 1.0, -1.0),
        (-1.0,-1.0,  1.0),
    ]
    faces = [(0, 1, 2), (0, 2, 3), (0, 3, 1), (1, 3, 2)]

    manifold = compute_ddg_manifold(verts, faces)
    assert len(manifold["cotan_edges"]) == 6
    assert all(k > 0.0 for k in manifold["mean_curvature"])

    with tempfile.NamedTemporaryFile(suffix=".bdb", delete=False) as tmp:
        tmp_path = tmp.name

    try:
        blob = export_ddg_to_bdb(manifold, tmp_path)
        magic, stype, flags, nv, nf, ne = struct.unpack("<IHHIII", blob[:20])
        assert magic == BDB_DDG_MAGIC
        assert stype == STREAM_TYPE_DDG_MANIFOLD
        assert flags == 0x0003
        assert (nv, nf, ne) == (4, 4, 6)
        print(f"[PASS] Tetrahedron DEC & BDB1 verified ({len(blob)} bytes).")
    finally:
        if os.path.exists(tmp_path):
            os.remove(tmp_path)

def test_sdf_to_glb_and_bdb_pipeline() -> None:
    lin = np.linspace(-1, 1, 24)
    x, y, z = np.meshgrid(lin, lin, lin, indexing="ij")
    sdf = np.sqrt(x**2 + y**2 + z**2) - 0.55
    colors = np.ones((24, 24, 24, 3), dtype=np.float32) * 0.75

    with tempfile.TemporaryDirectory() as tmpdir:
        glb_path = os.path.join(tmpdir, "sphere.glb")
        bdb_path = os.path.join(tmpdir, "sphere.bdb")
        extract_and_bake_glb(sdf, colors, glb_path, texture_size=128, bdb_output_path=bdb_path)

        assert os.path.exists(glb_path)
        assert os.path.exists(bdb_path)
        with open(bdb_path, "rb") as f:
            blob = f.read()
        magic, stype, flags, nv, nf, ne = struct.unpack("<IHHIII", blob[:20])
        assert magic == BDB_DDG_MAGIC
        assert stype == STREAM_TYPE_DDG_MANIFOLD
        assert nv > 100 and nf > 100 and ne > 100
        expected_size = 44 + (nv * 12) + (nf * 12) + (ne * 12)
        assert len(blob) == expected_size, f"Size mismatch: {len(blob)} != {expected_size}"
        print(f"[PASS] SDF -> GLB + BDB1 pipeline verified ({nv} verts, {nf} faces, {ne} cotan edges, {len(blob)} bytes).")

if __name__ == "__main__":
    test_ddg_and_bdb_export()
    test_sdf_to_glb_and_bdb_pipeline()
