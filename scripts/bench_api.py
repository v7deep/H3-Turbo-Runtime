"""Measure a fixed 5 s reference clip over HTTP. Runs real jobs on the target server."""
import argparse
import json
import os
from statistics import median
from time import monotonic, sleep
from urllib.request import Request, urlopen


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--url", default=os.getenv("H3_API_URL", "http://127.0.0.1:8030"))
    parser.add_argument("--runs", type=int, default=2, help="Timed repeats per cache size after warmup")
    parser.add_argument("--cache-mib", type=int, nargs="+", default=[0, 512])
    parser.add_argument("--reserve-vram", type=float)
    args = parser.parse_args()
    if args.runs < 1 or min(args.cache_mib) < 0 or len(set(args.cache_mib)) != len(args.cache_mib):
        parser.error("Use positive repeats and distinct non-negative cache sizes")
    headers = {"Content-Type": "application/json"}
    if token := os.getenv("H3_API_KEY"):
        headers["Authorization"] = "Bearer " + token

    def call(path, data=None):
        body = json.dumps(data).encode() if data is not None else None
        with urlopen(Request(args.url.rstrip("/") + path, data=body, headers=headers), timeout=30) as response:
            return json.load(response)

    def run(size):
        spec = {"example": "nora", "steps": 4, "strategy": "fast", "lora_cache_mib": size,
                "reserve_vram": args.reserve_vram}
        path = "/v1/videos/" + call("/v1/videos", spec)["id"]
        deadline = monotonic() + 3600
        print(path, flush=True)
        while monotonic() < deadline:
            job = call(path)
            if job["status"] == "completed":
                result = job["result"]
                if not result["validated_reference_latents"]:
                    raise RuntimeError("Reference validation missing")
                sample = result["stages"]["sample"]
                hits = (result["weight_cache"] or {}).get("hits", 0)
                if size and not hits:
                    raise RuntimeError("No cache hits. Increase the cache budget before comparing")
                print(f'{size} MiB   worker {job["wall_s"]:.2f}s   sample {sample["wall_s"]:.2f}s   '
                      f'peak torch {sample["peak_torch_mib"]:.0f} MiB   hits {hits}', flush=True)
                return job
            if job["status"] in ("failed", "cancelled"):
                raise RuntimeError(f'{path} {job["status"]} at {job["stage"]}. Inspect worker.log')
            sleep(1)
        raise TimeoutError(f"Timed out polling {path}. Check the job before retrying.")

    print("Warmup (excluded)", flush=True)
    baseline = run(0)["result"]["latent_sha256"]
    times = {size: [] for size in args.cache_mib}
    for i in range(args.runs):
        for size in (args.cache_mib if i % 2 == 0 else reversed(args.cache_mib)):
            job = run(size)
            if not job["result"]["backbone_reused"]:
                raise RuntimeError("Cold sample during warm benchmark. Check other clients or --cold")
            if job["result"]["latent_sha256"] != baseline:
                raise RuntimeError("Latent mismatch")
            times[size].append(job["wall_s"])
    for size, walls in times.items():
        print(f"{size} MiB   median worker time {median(walls):.2f}s")


if __name__ == "__main__":
    main()
