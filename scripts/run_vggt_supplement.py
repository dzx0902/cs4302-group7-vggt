import argparse
import hashlib
import json
import os
from pathlib import Path

import numpy as np
import torch
from safetensors.torch import load_model
from vggt.models.vggt import VGGT
from vggt.utils.geometry import unproject_depth_map_to_point_map
from vggt.utils.load_fn import load_and_preprocess_images
from vggt.utils.pose_enc import pose_encoding_to_extri_intri


def input_cases(video_root):
    cases = {}
    for directory in sorted(Path("examples").glob("*/images")):
        paths = sorted(path for path in directory.iterdir() if path.suffix.lower() in (".png", ".jpg", ".jpeg"))
        cases[f"images_{directory.parent.name}"] = paths
    for scene in ("kitchen", "llff_fern", "llff_flower"):
        cases[f"pair_{scene}"] = cases[f"images_{scene}"][:2]
    if video_root is not None:
        manifest = json.loads((video_root / "manifest.json").read_text())
        for clip, entry in manifest.items():
            cases[f"video_{clip}"] = [video_root / path for path in entry["paths"]]
    return cases


def make_queries(height, width, device):
    x = torch.linspace(0.15 * (width - 1), 0.85 * (width - 1), 5)
    y = torch.linspace(0.15 * (height - 1), 0.85 * (height - 1), 5)
    yy, xx = torch.meshgrid(y, x, indexing="ij")
    return torch.stack((xx.flatten(), yy.flatten()), dim=-1).to(device)


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", choices=("cuda:0", "npu:0"), required=True)
    parser.add_argument("--weights", required=True, type=Path)
    parser.add_argument("--video-root", type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--group", choices=("images", "video", "all"), default="all")
    parser.add_argument("--cases", nargs="+")
    args = parser.parse_args()
    if args.device == "npu:0":
        import torch_npu
        torch_npu.npu.conv.allow_hf32 = False
        torch_npu.npu.matmul.allow_hf32 = False
    else:
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False

    args.output.mkdir(parents=True, exist_ok=True)
    cases = input_cases(args.video_root)
    if args.group == "images":
        cases = {name: paths for name, paths in cases.items() if not name.startswith("video_")}
    elif args.group == "video":
        cases = {name: paths for name, paths in cases.items() if name.startswith("video_")}
    if args.cases:
        cases = {name: cases[name] for name in args.cases}
    assert cases

    model = VGGT()
    load_model(model, args.weights)
    model = model.eval().to(device=args.device, dtype=torch.float32)
    keys = ("depth", "depth_conf", "world_points", "world_points_conf", "pose_enc")
    for name, paths in cases.items():
        images = load_and_preprocess_images([str(path) for path in paths], mode="crop").contiguous()
        _, _, height, width = images.shape
        image_hash = hashlib.sha256(images.numpy().tobytes()).hexdigest()
        print("starting", name, tuple(images.shape), image_hash, flush=True)
        queries = make_queries(height, width, args.device) if len(paths) > 1 else None
        try:
            prediction = model(images.to(args.device), query_points=queries)
        except RuntimeError as error:
            if queries is None:
                raise
            print("tracking_error", name, str(error), flush=True)
            (args.output / f"{name}.tracking_error.txt").write_text(str(error), encoding="utf-8")
            prediction = model(images.to(args.device))
        outputs = {key: prediction[key].float().cpu() for key in keys}
        for key in ("track", "vis", "conf"):
            if key in prediction:
                outputs[key] = prediction[key].float().cpu()
        del prediction
        extrinsic, intrinsic = pose_encoding_to_extri_intri(outputs["pose_enc"], (height, width))
        outputs.update(extrinsic=extrinsic, intrinsic=intrinsic)
        arrays = {key: value.numpy() for key, value in outputs.items()}
        arrays["unprojected_points"] = unproject_depth_map_to_point_map(
            arrays["depth"][0], arrays["extrinsic"][0], arrays["intrinsic"][0]
        )
        if queries is not None:
            arrays["query_points"] = queries.cpu().numpy()
        assert all(np.isfinite(array).all() for array in arrays.values()), name
        target = args.output / f"{name}.npz"
        temporary = target.with_suffix(".npz.tmp")
        with temporary.open("wb") as file:
            np.savez_compressed(file, image_paths=[path.name for path in paths],
                                input_sha256=image_hash, device=args.device,
                                **arrays)
        os.replace(temporary, target)
        print("saved", name, "frames", len(paths), "track", "track" in arrays, flush=True)


if __name__ == "__main__":
    main()
