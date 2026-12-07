import argparse
import hashlib
import json
import os
from pathlib import Path
import statistics
import subprocess
from time import perf_counter

import numpy as np
import torch
from safetensors.torch import load_model
from vggt.models.vggt import VGGT
from vggt.utils.load_fn import load_and_preprocess_images


CASES = {
    "kitchen_1": ("kitchen", ("00",)),
    "kitchen_3": ("kitchen", ("00", "02", "04")),
    "fern_3": ("llff_fern", ("000", "004", "008")),
    "flower_3": ("llff_flower", ("000", "004", "008")),
    "kitchen_6": ("kitchen", ("00", "02", "04", "06", "08", "10")),
}


def timed_forward(model, images, synchronize):
    synchronize()
    start = perf_counter()
    outputs = model(images)
    synchronize()
    elapsed_ms = (perf_counter() - start) * 1000
    del outputs
    return elapsed_ms


def profile_modules(model, images, synchronize, repetitions):
    modules = {
        "aggregator": model.aggregator,
        "camera_head": model.camera_head,
        "depth_head": model.depth_head,
        "point_head": model.point_head,
    }
    starts = {}
    timings = {name: [] for name in modules}
    handles = []

    def before(name):
        def hook(module, inputs):
            synchronize()
            starts[name] = perf_counter()
        return hook

    def after(name):
        def hook(module, inputs, output):
            synchronize()
            timings[name].append((perf_counter() - starts[name]) * 1000)
        return hook

    for name, module in modules.items():
        handles.append(module.register_forward_pre_hook(before(name)))
        handles.append(module.register_forward_hook(after(name)))
    try:
        totals_ms = [timed_forward(model, images, synchronize) for _ in range(repetitions)]
    finally:
        for handle in handles:
            handle.remove()
    return {"forward_ms": totals_ms, "module_ms": timings}


def save_results(path, results):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".json.tmp")
    temporary.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
    temporary.replace(path)


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", choices=("cuda:0", "npu:0"), required=True)
    parser.add_argument("--weights", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--warmup", type=int, default=5)
    parser.add_argument("--repetitions", type=int, default=20)
    parser.add_argument("--profile-repetitions", type=int, default=5)
    parser.add_argument("--kitchen-views", type=int, nargs="+")
    args = parser.parse_args()
    if args.warmup < 1 or args.repetitions < 2 or args.profile_repetitions < 1:
        parser.error("Require at least one warmup and two measured repetitions.")
    cases = CASES
    if args.kitchen_views:
        if any(not 1 <= views <= 25 for views in args.kitchen_views):
            parser.error("The official kitchen example has 1–25 available views.")
        cases = {
            f"kitchen_{views}": ("kitchen", tuple(f"{frame:02}" for frame in range(views)))
            for views in sorted(set(args.kitchen_views))
        }

    if args.device.startswith("npu"):
        import torch_npu
        backend = torch.npu
        backend.conv.allow_hf32 = False
        backend.matmul.allow_hf32 = False
        settings = {"conv_hf32": backend.conv.allow_hf32, "matmul_hf32": backend.matmul.allow_hf32}
        torch_npu_version = torch_npu.__version__
    else:
        backend = torch.cuda
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        settings = {
            "conv_tf32": torch.backends.cudnn.allow_tf32,
            "matmul_tf32": torch.backends.cuda.matmul.allow_tf32,
        }
        torch_npu_version = None

    assert backend.is_available() and backend.device_count() == 1
    results = {
        "device": backend.get_device_name(0),
        "device_selector": args.device,
        "visible_device": os.getenv("CUDA_VISIBLE_DEVICES") or os.getenv("ASCEND_RT_VISIBLE_DEVICES"),
        "vggt_commit": subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
        "torch": torch.__version__,
        "torch_npu": torch_npu_version,
        "dtype": "float32",
        "math_settings": settings,
        "warmup": args.warmup,
        "repetitions": args.repetitions,
        "profile_repetitions": args.profile_repetitions,
        "cases": {},
    }
    model = VGGT()
    load_model(model, args.weights)
    model = model.eval().to(device=args.device, dtype=torch.float32)
    print(results["device"], results["torch"], settings, flush=True)

    for name, (scene, frames) in cases.items():
        paths = [f"examples/{scene}/images/{frame}.png" for frame in frames]
        host_images = load_and_preprocess_images(paths, mode="crop").contiguous()
        case = results["cases"][name] = {
            "image_paths": paths,
            "input_shape": list(host_images.shape),
            "input_sha256": hashlib.sha256(host_images.numpy().tobytes()).hexdigest(),
        }
        print("starting", name, case["input_shape"], flush=True)
        try:
            images = host_images.to(args.device)
            case["warmup_ms"] = [timed_forward(model, images, backend.synchronize) for _ in range(args.warmup)]
            backend.reset_peak_memory_stats()
            samples = [timed_forward(model, images, backend.synchronize) for _ in range(args.repetitions)]
            peak_bytes = backend.max_memory_allocated()
            case.update(forward_ms=samples, peak_allocated_bytes=peak_bytes)
            save_results(args.output, results)
            case["profile"] = profile_modules(model, images, backend.synchronize, args.profile_repetitions)
        except RuntimeError as error:
            message = str(error)
            case["error"] = message
            save_results(args.output, results)
            if isinstance(error, torch.OutOfMemoryError) or "out of memory" in message.lower():
                print(name, "out of memory; ending before larger cases", flush=True)
                return
            raise
        print(name, f"p50={statistics.median(samples):.2f} ms",
              f"p95={np.percentile(samples, 95):.2f} ms",
              f"peak={peak_bytes / 2**30:.2f} GiB", flush=True)
        del images
        save_results(args.output, results)


if __name__ == "__main__":
    main()
