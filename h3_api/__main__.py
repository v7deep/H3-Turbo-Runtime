"""Launch the HTTP API without a ComfyUI web server."""
import argparse
import os
from pathlib import Path

import uvicorn

from .app import create_app
from .jobs import Config


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--comfy", type=Path, default=os.getenv("H3_RUNTIME_COMFY", "workbench/ComfyUI"))
    parser.add_argument("--workbench", type=Path, default=os.getenv("H3_RUNTIME_WORKBENCH", "workbench"))
    parser.add_argument("--models", type=Path, default=os.getenv("H3_RUNTIME_MODELS", "weights"))
    parser.add_argument("--out", type=Path, default=Path("runs/api"))
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8030)
    parser.add_argument("--queue-size", type=int, default=8)
    parser.add_argument("--cold", action="store_true", help="Release the GPU process after every job")
    args = parser.parse_args()
    key = os.getenv("H3_API_KEY", "")
    if not key and args.host not in ("127.0.0.1", "::1", "localhost"):
        parser.error("Set H3_API_KEY before binding outside loopback")
    if args.queue_size < 1:
        parser.error("--queue-size must be positive")
    if not (args.comfy / "nodes.py").is_file():
        parser.error("Set --comfy to the ComfyUI Python source directory")
    if not args.models.is_dir():
        parser.error("Set --models to the H3 weights directory")
    config = Config(args.comfy.resolve(), args.models.resolve(), args.workbench.resolve(),
                    args.out.resolve(), args.queue_size, args.cold)
    uvicorn.run(create_app(config, key), host=args.host, port=args.port, workers=1)


if __name__ == "__main__":
    main()
