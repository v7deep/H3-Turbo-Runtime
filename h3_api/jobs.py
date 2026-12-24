"""One FIFO and one cancellable GPU process per API server."""
import asyncio
from collections import OrderedDict
from dataclasses import dataclass
import json
import logging
import os
from pathlib import Path
import signal
import sys
from time import perf_counter
from uuid import uuid4

from .schema import VideoRequest

LOG = logging.getLogger(__name__)
WORKER = Path(__file__).with_name("worker.py").resolve()


@dataclass(frozen=True)
class Config:
    comfy: Path
    models: Path
    workbench: Path
    root: Path
    max_pending: int = 8
    cold: bool = False


class GPUProcess:
    def __init__(self, config):
        self.config = config
        self.process = None
        self.profile = None

    async def stop(self):
        proc, self.process = self.process, None
        if not proc:
            return
        # Include ffmpeg / ffprobe descendants, even if the worker just exited.
        try:
            os.killpg(proc.pid, signal.SIGTERM)
            await asyncio.wait_for(proc.wait(), 5)
        except TimeoutError:
            os.killpg(proc.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
        await proc.wait()

    async def generate(self, payload, report):
        options = payload["settings"]
        reserve = options["reserve_vram"]
        if reserve is None:
            reserve = 4.5 if options["strategy"] == "fast" else 1.1
        profile = (options["variant"], options["strategy"], reserve)
        if self.profile != profile or self.config.cold:
            await self.stop()
        if not self.process or self.process.returncode is not None:
            env = dict(os.environ, PYTORCH_ALLOC_CONF="expandable_segments:True", OMP_NUM_THREADS="2")
            env.pop("H3_API_KEY", None)
            cfg = self.config
            self.process = await asyncio.create_subprocess_exec(
                sys.executable, "-u", str(WORKER), str(cfg.comfy), str(cfg.models),
                str(cfg.workbench), str(reserve), env=env, cwd=cfg.comfy,
                stdin=asyncio.subprocess.PIPE, stdout=asyncio.subprocess.PIPE, start_new_session=True,
            )
            self.profile = profile

        proc = self.process
        proc.stdin.write(json.dumps(payload).encode() + b"\n")
        await proc.stdin.drain()
        while line := await proc.stdout.readline():
            event = json.loads(line)
            if "result" in event:
                return event["result"]
            report(stage=event["stage"], step=event.get("step"))
        raise RuntimeError("GPU worker exited without a result")


class Queue:
    """All state changes run on the HTTP event loop, never on a CUDA thread."""

    def __init__(self, config):
        self.config = config
        self.assets = config.root / "assets"
        self.assets.mkdir(exist_ok=True, parents=True)
        self.gpu = GPUProcess(config)
        self.pending = OrderedDict()
        self.active = self.task = self.consumer = None

    def submit(self, spec: VideoRequest):
        if len(self.pending) >= self.config.max_pending:
            raise asyncio.QueueFull
        request = spec.conditioning(self.assets)
        job_id = uuid4().hex
        out = self.config.root / job_id
        out.mkdir()
        settings = spec.model_dump(include={"example", "duration", "width", "height", "output_fps",
                                            "steps", "seed", "audio", "strategy", "reserve_vram", "lora_cache_mib"})
        settings.update(variant=spec.variant, head_group=spec.head_group or 7)
        job = {"id": job_id, "status": "queued", "stage": None, "settings": settings}
        self.pending[job_id] = (job, request)
        if not self.consumer or self.consumer.done():
            self.consumer = asyncio.create_task(self._drain())
        return job.copy()

    def _finish(self, job, status):
        job["status"] = status
        path = self.config.root / job["id"] / "result.json"
        temp = path.with_suffix(".tmp")
        temp.write_text(json.dumps(job, indent=2), encoding="utf-8")
        temp.replace(path)

    def describe(self, job_id):
        if job_id in self.pending:
            return dict(self.pending[job_id][0], position=list(self.pending).index(job_id) + 1)
        if self.active and self.active["id"] == job_id:
            return self.active.copy()
        path = self.config.root / job_id / "result.json"
        if not path.is_file():
            raise KeyError(job_id)
        return json.loads(path.read_text(encoding="utf-8"))

    def cancel(self, job_id):
        if job_id in self.pending:
            job, _ = self.pending.pop(job_id)
            self._finish(job, "cancelled")
        elif self.active and self.active["id"] == job_id and not self.task.done():
            self.active["status"] = "cancelling"
            self.task.cancel()
        return self.describe(job_id)

    async def _drain(self):
        while self.pending:
            job_id, (job, request) = self.pending.popitem(last=False)
            self.active = job
            job.update(status="running", stage="starting")
            out = self.config.root / job_id
            payload = {"out": str(out), "request": request, "settings": job["settings"]}
            start = perf_counter()
            self.task = asyncio.create_task(self.gpu.generate(payload, job.update))
            try:
                result = await self.task
                if not (out / "output.mp4").is_file() or not (out / "output.mp4").stat().st_size:
                    raise RuntimeError("No MP4 produced")
                job.update(result=result, stage="done", content_url=f"/v1/videos/{job_id}/content")
                status = "completed"
            except asyncio.CancelledError:
                status = "cancelled"
            except Exception:
                LOG.exception("Video %s failed during %s", job_id, job["stage"])
                status = "failed"
                job["error"] = "Generation failed. Check server logs and the job's worker.log."
            if status != "completed" or self.config.cold:
                await self.gpu.stop()
            job["wall_s"] = perf_counter() - start
            self._finish(job, status)
            self.active = self.task = None

    async def close(self):
        for job_id in list(self.pending):
            self.cancel(job_id)
        if self.active:
            self.cancel(self.active["id"])
        if self.consumer:
            await self.consumer
        await self.gpu.stop()
