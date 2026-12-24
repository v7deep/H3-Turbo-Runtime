"""Single GPU subprocess. Only this process imports the inference stack."""
import gc
import json
import os
from pathlib import Path
import sys
from time import perf_counter
from types import SimpleNamespace
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
RUNTIME = ROOT / "runtime"


def setup(comfy_root, models, reserve):
    sys.path[:0] = [str(RUNTIME), str(RUNTIME / "src"), str(comfy_root),
                    str(ROOT / "custom_nodes" / "h3_turbo_runtime")]
    sys.argv = [sys.argv[0], "--fp16-unet", "--fp16-vae", "--reserve-vram", str(reserve),
                "--disable-xformers", "--disable-pinned-memory", "--use-ck-attention",
                "--disable-dynamic-vram"]
    import comfy.options
    comfy.options.enable_args_parsing()
    import folder_paths
    import torch
    import nodes  # Register the loaders before using the H3 stages.

    torch.set_num_threads(2)
    for category in ("diffusion_models", "vae"):
        folder_paths.add_model_folder_path(category, str(models), is_default=True)


class Engine:
    """Keep one unshifted DiT in host memory. All hooks are scoped to one sample."""

    def __init__(self, models, workbench):
        self.models = models
        self.workbench = workbench
        self.model = None
        self.last_request = None
        self.last_condition = None

    def condition(self, args, request, example):
        from render import EXAMPLE
        if example:
            return EXAMPLE / "condition.safetensors", False
        # Media names are content hashes. The request includes the seed and geometry.
        if self.last_condition and request == self.last_request and self.last_condition.is_file():
            return self.last_condition, True

        from prepare_condition import encode
        path = args.out / "request.json"
        path.write_text(json.dumps(request, ensure_ascii=False), encoding="utf-8")
        encode(SimpleNamespace(request=path, models=self.models, workbench=self.workbench,
                               projection=os.getenv("H3_CLIPPROJ_VERSION", "v3.1")), uploaded=True)
        self.last_request = request
        self.last_condition = args.out / "condition.safetensors"
        return self.last_condition, False

    def render(self, job, emit):
        import torch
        from comfy import model_management
        from backbone import load_backbone
        from geometry import as_metadata, from_seconds
        from model_assets import model_filenames
        from render import EXAMPLE, MANIFEST, mux, qualifies_for_reference_hash, sha, verify_weights
        from vae_precision import vae_flag_for_stage

        args = SimpleNamespace(**job["settings"], models=self.models, out=Path(job["out"]),
                               adapter=None, recipe_file=None)
        args.geometry = from_seconds(args.duration, width=args.width, height=args.height,
                                     output_fps=args.output_fps)
        if args.strategy == "fast":
            import stage_fast as backend
        elif args.strategy == "stream":
            import stage_stream as backend
        else:
            raise ValueError("Unknown backend")
        manifest = json.loads(MANIFEST.read_text())
        verify_weights(self.models, manifest, variant=args.variant)
        files = model_filenames(manifest, args.variant)
        stages = {}
        warm = self.model is not None

        def run(name, operation):
            emit({"stage": name})
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
            start = perf_counter()
            fp32 = vae_flag_for_stage(name) == "--fp32-vae"
            with (torch.inference_mode(),
                  patch.object(model_management.args, "fp16_vae", not fp32),
                  patch.object(model_management.args, "fp32_vae", fp32)):
                result = operation()
            torch.cuda.synchronize()
            peak = torch.cuda.max_memory_allocated() / 2**20
            # Keep CPU objects, but don't make the decoder compete with DiT for VRAM.
            with torch.inference_mode():
                model_management.unload_all_models()
            gc.collect()
            model_management.soft_empty_cache()
            stages[name] = {"wall_s": perf_counter() - start, "peak_torch_mib": peak}
            return result

        args.condition, cache_hit = run("condition", lambda: self.condition(args, job["request"], args.example))
        if not warm:
            self.model = run("load", lambda: load_backbone(files["dit"]))
        def sample_video():
            step = 0

            def progress(module, inputs, output):
                nonlocal step
                step += 1
                emit({"stage": "sample", "step": step})

            with self.model.model.diffusion_model.register_forward_hook(progress):
                return backend.sample(args, files, model=self.model)

        sample = run("sample", sample_video)
        if summary := sample.get("layer_summary"):
            # Stream resets the CUDA peak counter at the start of each step.
            stages["sample"]["peak_torch_mib"] = max(
                stages["sample"]["peak_torch_mib"], summary.get("before_denoiser_peak_mib", 0),
                *(step["peak_torch_mib"] for step in summary["steps"]),
            )
        (args.out / "sample.json").write_text(json.dumps(sample, indent=2))
        validated = False
        if args.example and qualifies_for_reference_hash(args.strategy, args.steps, args.geometry, args.variant):
            case = json.loads((EXAMPLE / "case.json").read_text())
            if sha(args.condition) != case["condition_sha256"]:
                raise RuntimeError("Bundled example condition changed")
            if args.seed == case["seed"]:
                if sample["latent_sha256"] != case["expected_latent_sha256"]:
                    raise RuntimeError("The bundled example latents differ from their qualified reference")
                validated = True
        run("video", lambda: backend.video(args, files))
        if args.audio:
            run("audio", lambda: backend.audio(args, files))
            emit({"stage": "mux"})
            start = perf_counter()
            mux(args.out, args.geometry)
            stages["mux"] = {"wall_s": perf_counter() - start}
        else:
            (args.out / "video.mp4").replace(args.out / "output.mp4")
        for name in ("latents.safetensors", "audio.f32le", "video.mp4"):
            (args.out / name).unlink(missing_ok=True)
        return {"device": torch.cuda.get_device_name(), "geometry": as_metadata(args.geometry),
                "stages": stages, "backbone_reused": warm, "condition_reused": cache_hit,
                "weight_cache": sample["weight_cache"],
                "latent_sha256": sample["latent_sha256"], "validated_reference_latents": validated}


def main():
    # Reserve one pipe for protocol messages. Native libraries may also write to fd 1.
    events = os.fdopen(os.dup(1), "w", encoding="utf-8")
    os.dup2(2, 1)

    def emit(data):
        print(json.dumps(data), file=events, flush=True)

    comfy, models, workbench = map(Path, sys.argv[1:4])
    reserve = float(sys.argv[4])
    engine = Engine(models, workbench)
    initialized = False
    for line in sys.stdin:
        job = json.loads(line)
        with (Path(job["out"]) / "worker.log").open("a") as log:
            os.dup2(log.fileno(), 2)
            os.dup2(log.fileno(), 1)
        if not initialized:
            setup(comfy, models, reserve)
            initialized = True
        # Any exception ends the process, preserving its traceback and clearing GPU state.
        emit({"result": engine.render(job, emit)})


if __name__ == "__main__":
    main()
