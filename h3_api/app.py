"""HTTP control plane. One server instance owns a job directory."""
import asyncio
from contextlib import asynccontextmanager
import fcntl
from hashlib import sha256
import hmac
import shutil
import subprocess
from typing import Annotated
from uuid import uuid4

from fastapi import FastAPI, HTTPException, Path as PathParam, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import FileResponse, JSONResponse

from .jobs import Config, Queue
from .schema import VideoRequest

JobID = Annotated[str, PathParam(pattern=r"^[0-9a-f]{32}$")]
MAX_ASSET = 256 * 1024**2


def gpu_status():
    command = shutil.which("nvidia-smi")
    if not command:
        raise HTTPException(503, "nvidia-smi unavailable")
    fields = ["index", "name", "memory.used", "memory.total", "utilization.gpu"]
    try:
        result = subprocess.run([command, "--query-gpu=" + ",".join(fields),
                                 "--format=csv,noheader,nounits"], capture_output=True,
                                text=True, check=True, timeout=5)
    except (OSError, subprocess.SubprocessError):
        raise HTTPException(503, "GPU query failed") from None
    return [dict(zip(fields, row.split(", "))) for row in result.stdout.splitlines()]


def create_app(config: Config, key: str = ""):
    queue = Queue(config)

    @asynccontextmanager
    async def lifespan(app):
        with (config.root / ".lock").open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            try:
                yield
            finally:
                await queue.close()

    app = FastAPI(title="H3 Turbo API", lifespan=lifespan, docs_url=None, redoc_url=None)
    app.state.queue = queue

    @app.middleware("http")
    async def authenticate(request, call_next):
        if key and not hmac.compare_digest(request.headers.get("authorization", "").encode(),
                                           f"Bearer {key}".encode()):
            return JSONResponse({"detail": "Bearer token required"}, status_code=401,
                                headers={"WWW-Authenticate": "Bearer"})
        if request.method == "POST" and request.url.path.rstrip("/") == "/v1/videos":
            if request.headers.get("content-type", "").split(";")[0].strip() != "application/json":
                return JSONResponse({"detail": "Expected application/json"}, status_code=415)
            size = request.headers.get("content-length")
            if not size or not size.isdigit():
                return JSONResponse({"detail": "Expected Content-Length"}, status_code=411)
            if int(size) > 1024**2:
                return JSONResponse({"detail": "Upload media through /v1/assets"}, status_code=413)
        return await call_next(request)

    @app.exception_handler(RequestValidationError)
    async def invalid_request(request, exc):
        # Never echo input prompts, binary bodies or non-finite floats.
        return JSONResponse({"detail": [{"loc": e["loc"], "msg": e["msg"]} for e in exc.errors()]},
                            status_code=422)

    @app.get("/health")
    async def health():
        return {"status": "ok", "queued": len(queue.pending),
                "active": queue.active["id"] if queue.active else None}

    @app.get("/v1/gpu")
    async def gpu():
        return {**await health(), "devices": await asyncio.to_thread(gpu_status)}

    @app.post("/v1/assets", status_code=201)
    async def upload(request: Request):
        """Raw image/audio/video bytes, independent of client filenames."""
        if request.headers.get("content-type", "").split(";")[0] != "application/octet-stream":
            raise HTTPException(415, "Upload raw bytes as application/octet-stream")
        temp = queue.assets / f"{uuid4().hex}.part"
        digest = sha256()
        size = 0
        try:
            with temp.open("xb") as output:
                async for chunk in request.stream():
                    size += len(chunk)
                    if size > MAX_ASSET:
                        raise HTTPException(413, "Max asset size is 256 MiB")
                    digest.update(chunk)
                    await asyncio.to_thread(output.write, chunk)
            if not size:
                raise HTTPException(422, "Empty asset")
            asset_id = digest.hexdigest()
            temp.replace(queue.assets / asset_id)
            return {"id": asset_id, "bytes": size}
        finally:
            temp.unlink(missing_ok=True)

    @app.post("/v1/videos", status_code=202)
    async def submit(spec: VideoRequest):
        try:
            return queue.submit(spec)
        except asyncio.QueueFull:
            raise HTTPException(429, "Queue is full", headers={"Retry-After": "10"}) from None
        except ValueError as exc:
            raise HTTPException(422, str(exc)) from None

    @app.get("/v1/videos/{job_id}")
    async def status(job_id: JobID):
        try:
            return queue.describe(job_id)
        except KeyError:
            raise HTTPException(404, "Unknown video") from None

    @app.delete("/v1/videos/{job_id}")
    async def cancel(job_id: JobID):
        job = await status(job_id)
        if job["status"] not in ("running", "queued", "cancelling", "cancelled"):
            raise HTTPException(409, "Video already finished")
        return queue.cancel(job_id)

    @app.get("/v1/videos/{job_id}/content", response_class=FileResponse)
    async def content(job_id: JobID):
        job = await status(job_id)
        if job["status"] != "completed":
            raise HTTPException(409, "Video is not ready")
        path = config.root / job_id / "output.mp4"
        if not path.is_file():
            raise HTTPException(410, "Video no longer available")
        return FileResponse(path, media_type="video/mp4", filename=f"{job_id}.mp4")

    return app
