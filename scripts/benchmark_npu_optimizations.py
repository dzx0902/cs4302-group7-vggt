"""独立测量三种 VGGT 推理优化，适配固定的官方提交 a288dd0。"""

import argparse
from contextlib import contextmanager
from datetime import timedelta
import hashlib
import json
import os
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
import torch.distributed as dist
from safetensors.torch import load_model
from vggt.heads.dpt_head import create_uv_grid, position_grid_to_embed
from vggt.models.vggt import VGGT
from vggt.utils.geometry import unproject_depth_map_to_point_map
from vggt.utils.load_fn import load_and_preprocess_images
from vggt.utils.pose_enc import pose_encoding_to_extri_intri

DPT_LAYERS = (4, 11, 17, 23)
CHUNK_SIZE = 8
MODES = ("baseline", "pos_reuse", "head_parallel", "frame_parallel")
CASES = {
    "kitchen_3": ("kitchen", ("00", "02", "04")),
    "fern_3": ("llff_fern", ("000", "004", "008")),
    "flower_3": ("llff_flower", ("000", "004", "008")),
    **{f"kitchen_{count}": ("kitchen", tuple(f"{i:02}" for i in range(count)))
       for count in (8, 9, 16, 25)},
}
OUTPUTS = ("pose_enc", "depth", "depth_conf", "world_points", "world_points_conf")
PROFILE_MODULES = ("aggregator", "camera_head", "depth_head", "point_head")


class PositionCache:
    """优化一：一个前向内共享位置编码，生命周期限制在本次推理。"""

    def __init__(self):
        self.entries = {}
        self.hits = 0
        self.misses = 0

    def apply(self, x, W, H, ratio=0.1):
        patch_h, patch_w = x.shape[-2:]
        # 编码只由空间尺寸、宽高比、通道、精度和设备决定。
        # 帧数量及特征值不进入键，深度头与点图头可以复用同规格编码。
        key = (patch_h, patch_w, x.shape[1], W / H, x.dtype, x.device, ratio)
        if key in self.entries:
            self.hits += 1
        else:
            self.misses += 1
            grid = create_uv_grid(patch_w, patch_h, aspect_ratio=W / H, dtype=x.dtype, device=x.device)
            encoded = position_grid_to_embed(grid, x.shape[1]) * ratio
            self.entries[key] = encoded.permute(2, 0, 1)[None]
        # 保留官方的 expand 与加法；不缓存加法结果，避免跨帧混用特征。
        return x + self.entries[key].expand(x.shape[0], -1, -1, -1)

    @contextmanager
    def enable(self, *heads):
        originals = [head._apply_pos_embed for head in heads]
        for head in heads:
            head._apply_pos_embed = self.apply
        try:
            yield
        finally:
            for head, original in zip(heads, originals):
                head._apply_pos_embed = original
            # 编码随着作用域结束释放，下一次测量仍计入首次生成。
            self.entries.clear()


def frame_layout(frame_count):
    """优化三沿用官方每块 8 帧，偶数块给 rank 0，奇数块给 rank 1。"""
    return [slice(start, min(start + CHUNK_SIZE, frame_count))
            for start in range(0, frame_count, CHUNK_SIZE)]


def token_payload(tokens, patch_start, sections):
    """打包 DPT 读取的四层、指定帧与 patch token，裁掉相机和 register token。"""
    selected = [torch.cat([tokens[layer][:, span, patch_start:] for span in sections], dim=1)
                if len(sections) > 1 else tokens[layer][:, sections[0], patch_start:]
                for layer in DPT_LAYERS]
    return torch.stack(selected, dim=0)


def restore_token_layers(payload):
    # 官方 DPT 按原始层号取列表项；接收端只填入这四项。
    sparse_layers = [None] * (DPT_LAYERS[-1] + 1)
    for layer, tensor in zip(DPT_LAYERS, payload.unbind(0)):
        sparse_layers[layer] = tensor
    return sparse_layers


def dense_outputs(model, tokens, images, patch_start, span):
    # 切分发生在跨视角聚合完成之后。每个块保持原始边界和帧顺序。
    sub_tokens = [None] * (DPT_LAYERS[-1] + 1)
    for layer in DPT_LAYERS:
        sub_tokens[layer] = tokens[layer][:, span]
    sub_images = images[:, span].contiguous()
    depth, depth_conf = model.depth_head(sub_tokens, sub_images, patch_start)
    points, point_conf = model.point_head(sub_tokens, sub_images, patch_start)
    return depth, depth_conf, points, point_conf


def pack_maps(outputs, *, points_only=False):
    if points_only:
        points, confidence = outputs
        return torch.cat((points, confidence.unsqueeze(-1)), dim=-1)
    depth, depth_conf, points, point_conf = outputs
    return torch.cat((depth, depth_conf.unsqueeze(-1), points, point_conf.unsqueeze(-1)), dim=-1)


def unpack_maps(payload):
    return payload[..., :1], payload[..., 1], payload[..., 2:5], payload[..., 5]


class DistributedHeads:
    """优化二与三共用传输格式，分别独立运行，均保留 rank 0 的完整聚合。"""

    def __init__(self, model, device, mode, images):
        self.model = model
        self.device = device
        self.mode = mode
        self.images = images
        self.batch, self.frames, _, self.height, self.width = images.shape
        self.width_channels = int(model.point_head.norm.normalized_shape[0])
        self.patch_count = (self.height // model.point_head.patch_size) * (self.width // model.point_head.patch_size)
        self.blocks = frame_layout(self.frames)
        # 预测头并行发送整场景；帧块并行仅发送分配给 rank 1 的帧。
        self.remote_spans = [slice(0, self.frames)] if mode == "head_parallel" else self.blocks[1::2]
        self.remote_frames = sum(span.stop - span.start for span in self.remote_spans)
        self.output_channels = 4 if mode == "head_parallel" else 6
        self.transfer = {}
        if self.remote_frames:
            token_shape = (len(DPT_LAYERS), self.batch, self.remote_frames, self.patch_count, self.width_channels)
            output_shape = (self.batch, self.remote_frames, self.height, self.width, self.output_channels)
            # 接收缓存按固定形状分配，复用到每次重复；发送打包仍计入前向延迟。
            self.receive_tokens = torch.empty(token_shape, device=device) if dist.get_rank() == 1 else None
            self.receive_maps = torch.empty(output_shape, device=device) if dist.get_rank() == 0 else None

    def worker(self):
        if not self.remote_frames:
            return
        # 同一 rank 在同一方向依次执行发送和接收，消息形状双方预先约定。
        dist.recv(self.receive_tokens, src=0)
        tokens = restore_token_layers(self.receive_tokens)
        if self.mode == "head_parallel":
            maps = self.model.point_head(tokens, self.images, 0)
            payload = pack_maps(maps, points_only=True)
        else:
            chunks = []
            offset = 0
            for source_span in self.remote_spans:
                end = offset + source_span.stop - source_span.start
                remote = slice(offset, end)
                # 图像保留原场景序号，而收到的特征已按 rank 1 的块顺序压紧。
                remote_tokens = [None] * (DPT_LAYERS[-1] + 1)
                for layer in DPT_LAYERS:
                    remote_tokens[layer] = tokens[layer][:, remote]
                images = self.images[:, source_span].contiguous()
                depth, depth_conf = self.model.depth_head(remote_tokens, images, 0)
                points, point_conf = self.model.point_head(remote_tokens, images, 0)
                chunks.append(pack_maps((depth, depth_conf, points, point_conf)))
                offset = end
            payload = torch.cat(chunks, dim=1) if len(chunks) > 1 else chunks[0]
        dist.send(payload.contiguous(), dst=0)

    def primary(self, queries=None, profile=False):
        tokens, patch_start = self.model.aggregator(self.images)
        if not self.remote_frames:
            # 8 个及以下视角在原实现只有一块，rank 0 执行原始 DPT。
            # frame_parallel 的这一行是刻意保留的边界对照。
            outputs = dense_outputs(self.model, tokens, self.images, patch_start, self.blocks[0])
            pose = self.model.camera_head(tokens)[-1]
        else:
            if profile:
                torch.npu.synchronize()
            start = perf_counter()
            payload = token_payload(tokens, patch_start, self.remote_spans)
            dist.send(payload, dst=1)
            if profile:
                torch.npu.synchronize()
                self.transfer["pack_and_send_ms"] = (perf_counter() - start) * 1000
                self.transfer["feature_bytes"] = payload.numel() * payload.element_size()
            del payload
            # 发送完成后 rank 1 已可开始计算；rank 0 同时执行相机和本地 DPT。
            pose = self.model.camera_head(tokens)[-1]
            if self.mode == "head_parallel":
                depth, depth_conf = self.model.depth_head(tokens, self.images, patch_start)
            else:
                chunks = {index: dense_outputs(self.model, tokens, self.images, patch_start, span)
                          for index, span in enumerate(self.blocks) if index % 2 == 0}

            if profile:
                torch.npu.synchronize()
            start = perf_counter()
            dist.recv(self.receive_maps, src=1)
            if profile:
                torch.npu.synchronize()
                # 这个值包含对端尚未计算完成的等待，不能当成单向纯链路耗时。
                self.transfer["return_wait_ms"] = (perf_counter() - start) * 1000
                self.transfer["return_bytes"] = self.receive_maps.numel() * self.receive_maps.element_size()

            if self.mode == "head_parallel":
                outputs = (depth, depth_conf, self.receive_maps[..., :3], self.receive_maps[..., 3])
            else:
                offset = 0
                for index in range(1, len(self.blocks), 2):
                    span = self.blocks[index]
                    end = offset + span.stop - span.start
                    chunks[index] = unpack_maps(self.receive_maps[:, offset:end])
                    offset = end
                # 交替分配后按原始块编号回拼；不按 rank 顺序连接。
                ordered = [chunks[index] for index in range(len(self.blocks))]
                outputs = tuple(torch.cat(tensors, dim=1) for tensors in zip(*ordered))

        depth, depth_conf, points, point_conf = outputs
        result = dict(pose_enc=pose, depth=depth, depth_conf=depth_conf,
                      world_points=points, world_points_conf=point_conf)
        if queries is not None:
            # 跟踪依赖完整视角集合，沿用 rank 0 的官方跟踪计算。
            track, vis, conf = self.model.track_head(tokens, self.images, patch_start, queries)
            result.update(track=track[-1], vis=vis, conf=conf)
        return result


def geometry_to_cpu(output):
    fields = tuple(name for name in (*OUTPUTS, "track", "vis", "conf") if name in output)
    return {name: output[name].float().cpu().numpy() for name in fields}


def include_unprojection(output):
    shape = output["depth"].shape[2:4]
    pose = torch.from_numpy(output["pose_enc"])
    extrinsic, intrinsic = pose_encoding_to_extri_intri(pose, shape)
    output["unprojected_points"] = unproject_depth_map_to_point_map(
        output["depth"][0], extrinsic[0], intrinsic[0]
    )


def compare_outputs(reference, candidate):
    assert reference.keys() == candidate.keys()
    results = {}
    for name, original in reference.items():
        value = candidate[name]
        assert value.shape == original.shape and np.isfinite(value).all() and np.isfinite(original).all(), name
        equal = np.array_equal(original, value)
        maximum = 0.0 if equal else float(np.max(np.abs(original.astype(np.float64) - value)))
        results[name] = {"exact": bool(equal), "max_abs": maximum}
    return results


def save_results(path, data):
    temporary = path.with_suffix(".json.tmp")
    temporary.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
    temporary.replace(path)


@contextmanager
def profile_modules(model):
    """单独对验证前向插入同步；正式计时不安装这些钩子。"""
    values = dict.fromkeys(PROFILE_MODULES, 0.0)
    starts = {}
    hooks = []

    def before(name):
        def hook(module, inputs):
            torch.npu.synchronize()
            starts[name] = perf_counter()
        return hook

    def after(name):
        def hook(module, inputs, output):
            torch.npu.synchronize()
            values[name] += (perf_counter() - starts.pop(name)) * 1000
        return hook

    for name in PROFILE_MODULES:
        module = getattr(model, name)
        hooks.append(module.register_forward_pre_hook(before(name)))
        hooks.append(module.register_forward_hook(after(name)))
    try:
        yield values
    finally:
        for hook in hooks:
            hook.remove()


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--weights", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--cases", nargs="+", choices=tuple(CASES), default=list(CASES))
    parser.add_argument("--modes", nargs="+", choices=MODES, default=list(MODES))
    parser.add_argument("--warmup", type=int, default=3)
    parser.add_argument("--repetitions", type=int, default=8)
    args = parser.parse_args()
    if args.modes[0] != "baseline" or args.warmup < 1 or args.repetitions < 2:
        parser.error("Start with baseline, use at least one warmup and two repetitions.")
    import torch_npu

    rank = int(os.environ.get("LOCAL_RANK", "0"))
    size = int(os.environ.get("WORLD_SIZE", "1"))
    requires_parallel = any(mode.endswith("_parallel") for mode in args.modes)
    if size != (2 if requires_parallel else 1):
        parser.error("Use one rank for baseline/cache only, or exactly two ranks for multi-NPU modes.")
    device = f"npu:{rank}"
    torch.npu.set_device(rank)
    torch_npu.npu.conv.allow_hf32 = False
    torch_npu.npu.matmul.allow_hf32 = False
    if size == 2:
        dist.init_process_group("hccl", timeout=timedelta(seconds=180))
        dist.barrier()
    try:
        # rank 1 只把实际需要的预测头放到设备，聚合器始终留在 rank 0。
        model = VGGT().eval()
        load_model(model, args.weights)
        if rank == 0:
            model.to(device=device, dtype=torch.float32)
        elif "head_parallel" in args.modes:
            model.point_head.to(device=device, dtype=torch.float32)
        if rank == 0:
            args.output.parent.mkdir(parents=True, exist_ok=True)
        metadata = {
            "modes": args.modes, "warmup": args.warmup, "repetitions": args.repetitions,
            "dtype": "float32", "torch": torch.__version__, "torch_npu": torch_npu.__version__,
            "devices": os.environ.get("ASCEND_RT_VISIBLE_DEVICES"), "cases": {},
        }
        references = {}
        for mode in args.modes:
            if rank == 1 and mode == "frame_parallel":
                model.depth_head.to(device=device, dtype=torch.float32)
                model.point_head.to(device=device, dtype=torch.float32)
            for case in args.cases:
                if rank == 0:
                    print("starting", mode, case, flush=True)
                scene, frames = CASES[case]
                paths = [f"examples/{scene}/images/{frame}.png" for frame in frames]
                cpu_images = load_and_preprocess_images(paths, mode="crop").contiguous()
                images = cpu_images[None].to(device) if rank == 0 or mode.endswith("_parallel") else None
                parallel = DistributedHeads(model, device, mode, images) if mode.endswith("_parallel") else None
                cache_stats = {}

                def forward(queries=None, profile=False):
                    if parallel is not None:
                        return parallel.primary(queries, profile) if rank == 0 else parallel.worker()
                    if rank != 0:
                        return None
                    if mode == "pos_reuse":
                        cache = PositionCache()
                        with cache.enable(model.depth_head, model.point_head):
                            output = model(images, query_points=queries)
                        cache_stats.update(hits=cache.hits, misses=cache.misses)
                        return output
                    return model(images, query_points=queries)

                if size == 2:
                    dist.barrier()
                for _ in range(args.warmup):
                    forward()
                torch.npu.synchronize()
                torch.npu.reset_peak_memory_stats()
                timings = []
                for _ in range(args.repetitions):
                    torch.npu.synchronize()
                    start = perf_counter()
                    output = forward()
                    torch.npu.synchronize()
                    timings.append((perf_counter() - start) * 1000)
                    del output
                peak_bytes = torch.npu.max_memory_allocated()
                if parallel is not None:
                    # 逐 rank 的 allocator 峰值在计时后收集，避免通信统计污染计时。
                    local_peak = torch.tensor([peak_bytes], dtype=torch.int64, device=device)
                    peaks = [torch.empty_like(local_peak) for _ in range(size)]
                    dist.all_gather(peaks, local_peak)
                    all_peaks = [item.item() for item in peaks]
                else:
                    all_peaks = [peak_bytes]

                # 代表场景另行验证原生跟踪；正式计时与旧基线一样只执行三个几何头。
                queries = None
                if case == "kitchen_3" and rank == 0:
                    queries = torch.tensor([[(x, y) for y in (90, 175, 260)
                                              for x in (130, 259, 390)]], dtype=torch.float32, device=device)
                with profile_modules(model) as local_modules:
                    verification = forward(queries, profile=True)
                if parallel is not None:
                    local = torch.tensor(list(local_modules.values()), dtype=torch.float32, device=device)
                    module_samples = [torch.empty_like(local) for _ in range(size)]
                    dist.all_gather(module_samples, local)
                    module_timings = [dict(zip(PROFILE_MODULES, sample.cpu().tolist()))
                                      for sample in module_samples]
                else:
                    module_timings = [local_modules]
                if rank == 0:
                    result = geometry_to_cpu(verification)
                    include_unprojection(result)
                    if mode == "baseline":
                        references[case] = result
                    checks = compare_outputs(references[case], result)
                    stats = {
                        "images": paths, "input_sha256": hashlib.sha256(cpu_images.numpy().tobytes()).hexdigest(),
                        "forward_ms": timings, "peak_allocated_bytes": all_peaks,
                        "validation": checks, "position_cache": cache_stats,
                        "communication_sample": parallel.transfer if parallel is not None else {},
                        "module_diagnostic_ms": module_timings,
                    }
                    metadata["cases"].setdefault(case, {})[mode] = stats
                    save_results(args.output, metadata)
                    print(mode, case, f"p50={np.median(timings):.2f} ms",
                          f"p95={np.percentile(timings, 95):.2f} ms",
                          "exact", all(v["exact"] for v in checks.values()),
                          "peak", [round(v / 2**30, 2) for v in all_peaks], flush=True)
                del verification, images, parallel
    finally:
        if size == 2:
            dist.destroy_process_group()


if __name__ == "__main__":
    main()
