import argparse
import hashlib
import os
from pathlib import Path

import numpy as np
import torch
from safetensors.torch import load_model
from vggt.models.vggt import VGGT
from vggt.utils.load_fn import load_and_preprocess_images
from vggt.utils.pose_enc import pose_encoding_to_extri_intri

cases = {
    "kitchen_smoke": ("kitchen", ("00",)),
    "kitchen": ("kitchen", ("00", "02", "04")),
    "llff_fern": ("llff_fern", ("000", "004", "008")),
    "llff_flower": ("llff_flower", ("000", "004", "008")),
}

parser = argparse.ArgumentParser()
parser.add_argument("--device", required=True)
parser.add_argument("--out-dir", type=Path, required=True)
parser.add_argument("cases", nargs="+", choices=tuple(cases))
args = parser.parse_args()

if args.device.startswith("npu:"):
    import torch_npu
    torch_npu.npu.conv.allow_hf32 = False
    torch_npu.npu.matmul.allow_hf32 = False
    print("NPU allow_hf32", torch_npu.npu.conv.allow_hf32,
          torch_npu.npu.matmul.allow_hf32, flush=True)
else:
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False

args.out_dir.mkdir(parents=True, exist_ok=True)
model = VGGT()
load_model(model, os.environ["VGGT_WEIGHTS"])
model = model.eval().to(device=args.device, dtype=torch.float32)
print("torch", torch.__version__, "model", next(model.parameters()).device,
      next(model.parameters()).dtype, flush=True)

keys = ("depth", "depth_conf", "world_points", "world_points_conf", "pose_enc")
with torch.inference_mode():
    for case in args.cases:
        scene, frames = cases[case]
        paths = [f"examples/{scene}/images/{frame}.png" for frame in frames]
        images = load_and_preprocess_images(paths, mode="crop").contiguous()
        input_hash = hashlib.sha256(images.numpy().tobytes()).hexdigest()
        print(case, paths, "input", tuple(images.shape), input_hash, flush=True)

        predictions = model(images.to(args.device))
        outputs = {key: predictions[key].float().cpu() for key in keys}
        del predictions
        outputs["extrinsic"], outputs["intrinsic"] = pose_encoding_to_extri_intri(
            outputs["pose_enc"], images.shape[-2:]
        )

        for key, value in outputs.items():
            finite = value.isfinite().float().mean().item()
            print(case, key, tuple(value.shape), "finite_fraction", finite)

        path = args.out_dir / f"{case}.npz"
        np.savez_compressed(path, image_paths=paths, input_sha256=input_hash,
                            **{key: value.numpy() for key, value in outputs.items()})
        print("saved", path, flush=True)
