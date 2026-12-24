"""Exercise the HTTP boundary and real subprocess lifecycle without CUDA or weights."""
import hashlib
from pathlib import Path
import time

from fastapi.testclient import TestClient
import pytest

from h3_api import jobs
from h3_api.app import create_app
from h3_api.jobs import Config
from h3_api.schema import VideoRequest


@pytest.fixture
def config(tmp_path, monkeypatch):
    worker = tmp_path / "fake_worker.py"
    worker.write_text("""
import json, os, sys, time
from pathlib import Path
assert 'H3_API_KEY' not in os.environ
for line in sys.stdin:
    job = json.loads(line)
    path = Path(job['out'])
    print(json.dumps({'stage': 'sample'}), flush=True)
    prompt = job['request']['prompt']
    if prompt == 'wait':
        time.sleep(30)
    if prompt == 'fail':
        sys.exit(1)
    (path / 'output.mp4').write_bytes(b'video fixture')
    print(json.dumps({'result': {'pid': os.getpid(), 'reserve': sys.argv[4],
                                 'condition': job['request']}}), flush=True)
""")
    monkeypatch.setattr(jobs, "WORKER", worker)
    monkeypatch.setenv("H3_API_KEY", "test")
    return Config(tmp_path, tmp_path, tmp_path, tmp_path / "runs", max_pending=1)


def submit(client, **fields):
    response = client.post("/v1/videos", json=fields)
    assert response.status_code == 202, response.text
    return "/v1/videos/" + response.json()["id"]


def wait(client, path, status="completed", *, stage=None):
    deadline = time.monotonic() + 8
    while time.monotonic() < deadline:
        job = client.get(path).json()
        if job["status"] == status and (stage is None or job["stage"] == stage):
            return job
        time.sleep(0.01)
    pytest.fail(str(job))


def test_bearer_assets_and_job_contract(config):
    with TestClient(create_app(config, "test")) as client:
        assert client.get("/health").status_code == 401
        client.headers["Authorization"] = "Bearer test"
        assert client.get("/openapi.json").status_code == 200
        assert client.get("/v1/videos/no-such-id").status_code == 422
        assert client.get("/v1/videos/" + "0" * 32).status_code == 404
        assert client.post("/v1/assets", content=b"file").status_code == 415
        binary = {"Content-Type": "application/octet-stream"}
        assert client.post("/v1/assets", headers=binary, content=b"").status_code == 422
        upload = client.post("/v1/assets", headers=binary, content=b"frame")
        asset = upload.json()["id"]
        assert asset == hashlib.sha256(b"frame").hexdigest()
        path = submit(client, prompt="zoom", first_frame=asset, last_frame=asset,
                      guides=[{"frame_idx": 5, "audio": asset}],
                      references={"images": [asset], "videos": [{"path": asset, "audio": True}]})
        job = wait(client, path)
        assert job["settings"]["variant"] == "ref2va"
        assert job["settings"]["steps"] == 8
        cond = job["result"]["condition"]
        assert cond["guides"][0]["audio"] == cond["first_frame"] == cond["last_frame"]
        assert Path(cond["first_frame"]).read_bytes() == b"frame"
        assert cond["references"]["videos"][0]["audio"] is True
        assert client.get(job["content_url"]).content == b"video fixture"
        partial = client.get(path + "/content", headers={"Range": "bytes=0-4"})
        assert partial.status_code == 206 and partial.content == b"video"
        assert client.delete(path).status_code == 409
    with TestClient(create_app(config)) as client:
        assert client.get(path).json()["status"] == "completed"


@pytest.mark.parametrize("fields", [
    {"strategy": "auto"}, {"steps": 3}, {"seed": True}, {"width": 831}, {"duration": 0},
    {"duration": "nan"}, {"head_group": 7}, {"strategy": "stream", "head_group": 3},
    {"first_frame": "../secret"}, {"first_frame": "a" * 64}, {"reserve_vram": -1},
    {"references": {"images": ["../secret"]}}, {"references": {"audios": ["/file"]}},
    {"guides": [{"at_seconds": 1}]}, {"guides": [{"image": "a"*64}]},
    {"example": "nora"}, {"adapter": "x"}, {"lora_cache_mib": -1},
])
def test_invalid_request_never_reaches_the_gpu(config, fields):
    with TestClient(create_app(config)) as client:
        assert client.post("/v1/videos", json={"prompt": "test", **fields}).status_code == 422
        assert client.app.state.queue.gpu.process is None


def test_reuse_and_switch(config):
    with TestClient(create_app(config)) as client:
        a = wait(client, submit(client, example="nora"))
        b = wait(client, submit(client, prompt="hello", steps=8, lora_cache_mib=512))
        assert a["result"]["pid"] == b["result"]["pid"]
        assert a["result"]["reserve"] == "4.5"
        c = wait(client, submit(client, prompt="long", strategy="stream", duration=15, head_group=14))
        assert c["result"]["pid"] != b["result"]["pid"]
        assert c["result"]["reserve"] == "1.1"
        d = wait(client, submit(client, prompt="tune", strategy="stream", reserve_vram=0.0))
        assert d["result"]["reserve"] == "0.0"
        assert d["result"]["pid"] != c["result"]["pid"]


def test_cancellation_backpressure_and_recovery(config):
    with TestClient(create_app(config)) as client:
        current = submit(client, prompt="wait")
        wait(client, current, "running", stage="sample")
        assert client.get(current + "/content").status_code == 409
        queued = submit(client, prompt="queued")
        assert client.get(queued).json()["position"] == 1
        assert client.post("/v1/videos", json={"prompt": "overflow"}).status_code == 429
        assert client.delete(queued).json()["status"] == "cancelled"
        failing = submit(client, prompt="fail")
        client.delete(current)
        wait(client, current, "cancelled")
        job = wait(client, failing, "failed")
        assert job["stage"] == "sample" and job["settings"]["strategy"] == "fast"
        assert client.get(failing + "/content").status_code == 409
        wait(client, submit(client, prompt="recovered"))
        assert client.get("/health").json()["queued"] == 0


def test_native_geometry():
    assert VideoRequest(example="nora").geometry.native_frames == 124
    assert VideoRequest(prompt="long", duration=15).geometry.native_frames == 362
