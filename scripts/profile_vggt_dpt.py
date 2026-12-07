import argparse
from collections import defaultdict
from functools import wraps
import json
from pathlib import Path
from time import perf_counter
from unittest.mock import patch

import torch
from safetensors.torch import load_model
from vggt.heads import dpt_head
from vggt.models.vggt import VGGT
from vggt.utils.load_fn import load_and_preprocess_images

from benchmark_vggt import CASES, timed_forward


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", choices=("cuda:0", "npu:0"), required=True)
    parser.add_argument("--weights", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.device.startswith("npu"):
        import torch_npu
        backend = torch.npu
        torch_npu.npu.conv.allow_hf32 = False
        torch_npu.npu.matmul.allow_hf32 = False
    else:
        backend = torch.cuda
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False

    model = VGGT()
    load_model(model, args.weights)
    model = model.eval().to(device=args.device, dtype=torch.float32)
    scene, frames = CASES["kitchen_3"]
    images = load_and_preprocess_images(
        [f"examples/{scene}/images/{frame}.png" for frame in frames], mode="crop"
    ).to(args.device)
    synchronize = backend.synchronize
    for _ in range(5):
        timed_forward(model, images, synchronize)

    samples = []
    groups = defaultdict(list)
    started = {}
    handles = []

    def profile_function(function, category):
        @wraps(function)
        def measured(*args, **kwargs):
            synchronize()
            start = perf_counter()
            result = function(*args, **kwargs)
            synchronize()
            groups[category].append((perf_counter() - start) * 1000)
            return result
        return measured

    def before(module, inputs):
        synchronize()
        started[module] = perf_counter()

    def after(category):
        def record(module, inputs, output):
            synchronize()
            groups[category].append((perf_counter() - started.pop(module)) * 1000)
        return record

    for head in (model.depth_head, model.point_head):
        for module in head.modules():
            if isinstance(module, (torch.nn.Conv2d, torch.nn.ConvTranspose2d, torch.nn.LayerNorm)):
                category = type(module).__name__
                handles.append(module.register_forward_pre_hook(before))
                handles.append(module.register_forward_hook(after(category)))

    try:
        with (
            patch.object(dpt_head, "custom_interpolate",
                         profile_function(dpt_head.custom_interpolate, "bilinear_interpolation")),
            patch.object(dpt_head.DPTHead, "_apply_pos_embed",
                         profile_function(dpt_head.DPTHead._apply_pos_embed, "position_embedding")),
        ):
            for _ in range(5):
                groups.clear()
                total = timed_forward(model, images, synchronize)
                samples.append({"forward_ms": total, "operator_call_ms": dict(groups)})
    finally:
        for handle in handles:
            handle.remove()

    result = {"device": backend.get_device_name(0), "case": "kitchen_3", "samples": samples}
    args.output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
