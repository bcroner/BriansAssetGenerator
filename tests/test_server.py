import subprocess
import sys
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from bag import config, server

SAMPLE = str(Path(__file__).resolve().parent.parent / "sample_concept.png")


@pytest.fixture
def client(monkeypatch, tmp_path):
    monkeypatch.setattr(server.app.state, "config", config.make_config("cpu", "low"), raising=False)
    monkeypatch.setattr(server.app.state, "pipeline", None, raising=False)
    monkeypatch.chdir(tmp_path)
    return TestClient(server.app, base_url="http://127.0.0.1:8420")


def test_health(client):
    body = client.get("/health").json()
    assert body["status"] == "ok" and body["platform"] == "cpu"


def test_generate_with_the_engines_payload(client, tmp_path):
    out = "Sandbox/GeneratedAssets/drone.glb"  # relative, in a folder that does not exist yet
    r = client.post("/generate", json={
        "image_path": SAMPLE, "output_path": out, "model": "offline",
        "auto_rig": True, "rig_type": "prop", "seed": 42, "export_bdb": True,
    })
    body = r.json()
    assert r.status_code == 200 and body["status"] == "completed"
    assert body["glb_path"] == out and body["auto_rigged"] is True and body["model_used"] == "offline"
    assert (tmp_path / out).exists() and (tmp_path / body["bdb_path"]).exists()


@pytest.mark.parametrize("payload, status", [
    ({}, 400),
    ({"image_path": "nope.png"}, 404),
    ({"image_path": SAMPLE, "model": "magic"}, 400),
    ({"image_path": SAMPLE, "output_path": "x.sh"}, 400),
    ({"image_path": SAMPLE, "seed": "many"}, 422),
])
def test_errors_are_plain_text(client, payload, status):
    r = client.post("/generate", json=payload)
    assert r.status_code == status and isinstance(r.json()["detail"], str)


def test_web_pages_are_refused(client):
    assert client.get("/health", headers={"Origin": "https://evil.example"}).status_code == 403
    assert client.get("/health", headers={"Host": "evil.example"}).status_code == 403
    assert client.get("/health", headers={"Origin": "http://localhost:3000"}).status_code == 200


def test_startup_does_not_import_the_heavy_libraries():
    code = "import sys, bag.server; print([m for m in ('rembg', 'diffusers', 'transformers', 'trimesh') if m in sys.modules])"
    assert subprocess.check_output([sys.executable, "-c", code], text=True).strip() == "[]"
