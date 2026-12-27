import os
import struct
import tempfile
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
        print(f"[PASS] BriansAssetGenerator: DDG DEC manifold & BriansDB .bdb export verified ({len(blob)} bytes).")
    finally:
        if os.path.exists(tmp_path):
            os.remove(tmp_path)

if __name__ == "__main__":
    test_ddg_and_bdb_export()
