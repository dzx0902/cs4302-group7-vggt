"""在已有 VGGT 优化上验证两项组合及三项组合，使用同一 FP32 基线。"""

import argparse
from contextlib import nullcontext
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
from vggt.models.vggt import VGGT
from vggt.utils.load_fn import load_and_preprocess_images

from benchmark_npu_optimizations import (
    CASES,
    DPT_LAYERS,
    DistributedHeads,
    PositionCache,
    compare_outputs,
    frame_layout,
    geometry_to_cpu,
    include_unprojection,
    restore_token_layers,
    save_results,
    token_payload,
)

TWO_NPU = ("reuse_head", "reuse_frame")
FOUR_NPU = ("head_frame", "reuse_head_frame")
CASES_TO_MEASURE = ("kitchen_3", "kitchen_8", "kitchen_9", "kitchen_16", "kitchen_25")


class HeadFrameGrid:
    """四卡组合：rank = 2 * 帧块组 + 预测头编号。

    rank 0/1 处理偶数块，rank 2/3 处理奇数块；偶数 rank 跑深度，奇数 rank 跑点图。
    聚合器和相机头留在 rank 0，所有视角先做同一次全局聚合。
    """

    def __init__(self, model, images, device):
        self.model = model
        self.images = images
        self.rank = dist.get_rank()
        self.blocks = frame_layout(images.shape[1])
        self.group_blocks = (self.blocks[::2], self.blocks[1::2])
        self.profile = {}
        self.receive_maps = {}
        self.receive_tokens = None

        batch, _, _, height, width = images.shape
        patch_size = model.point_head.patch_size
        patches = (height // patch_size) * (width // patch_size)
        channels = int(model.point_head.norm.normalized_shape[0])
        for peer in range(1, 4):
            spans = self.group_blocks[peer // 2]
            frames = sum(span.stop - span.start for span in spans)
            if frames == 0:
                continue
            if self.rank == 0:
                self.receive_maps[peer] = torch.empty(
                    (batch, frames, height, width, 4 if peer % 2 else 2), device=device
                )
            elif self.rank == peer:
                self.receive_tokens = torch.empty(
                    (len(DPT_LAYERS), batch, frames, patches, channels), device=device
                )

    def run_chunks(self, head, tokens, source_spans, patch_start, *, compact=False):
        chunks = []
        offset = 0
        for span in source_spans:
            count = span.stop - span.start
            # rank 0 持有完整序号；工作 rank 持有已打包为连续序号的本组特征。
            token_slice = slice(offset, offset + count) if compact else span
            subset = [None] * (DPT_LAYERS[-1] + 1)
            for layer in DPT_LAYERS:
                subset[layer] = tokens[layer][:, token_slice]
            images = self.images[:, span].contiguous()
            values, confidence = head(subset, images, patch_start)
            chunks.append(torch.cat((values, confidence.unsqueeze(-1)), dim=-1))
            offset += count
        return torch.cat(chunks, dim=1) if len(chunks) > 1 else chunks[0]

    def worker(self):
        if self.receive_tokens is None:
            # 一块时奇数组无任务，rank 2/3 保留空闲状态。
            return
        dist.recv(self.receive_tokens, src=0)
        head = self.model.point_head if self.rank % 2 else self.model.depth_head
        result = self.run_chunks(head, restore_token_layers(self.receive_tokens),
                                 self.group_blocks[self.rank // 2], 0, compact=True)
        dist.send(result.contiguous(), dst=0)

    def primary(self, queries=None, *, profile=False):
        tokens, patch_start = self.model.aggregator(self.images)
        if profile:
            torch.npu.synchronize()
        start = perf_counter()
        sent_bytes = 0
        for group, peers in ((0, (1,)), (1, (2, 3))):
            spans = self.group_blocks[group]
            if not spans:
                continue
            # 奇数组的深度与点图分别在两张卡上；在 rank 0 只打包一次，再发给两张卡。
            payload = token_payload(tokens, patch_start, spans)
            for peer in peers:
                dist.send(payload, dst=peer)
                sent_bytes += payload.numel() * payload.element_size()
            del payload
        if profile:
            torch.npu.synchronize()
            self.profile["pack_and_send_ms"] = (perf_counter() - start) * 1000
            self.profile["feature_bytes"] = sent_bytes

        pose = self.model.camera_head(tokens)[-1]
        even_depth = self.run_chunks(self.model.depth_head, tokens, self.group_blocks[0], patch_start)
        if profile:
            torch.npu.synchronize()
        start = perf_counter()
        for peer, buffer in self.receive_maps.items():
            dist.recv(buffer, src=peer)
        if profile:
            torch.npu.synchronize()
            self.profile["return_wait_ms"] = (perf_counter() - start) * 1000
            self.profile["return_bytes"] = sum(x.numel() * x.element_size() for x in self.receive_maps.values())

        depth_groups = (even_depth, self.receive_maps.get(2))
        point_groups = (self.receive_maps[1], self.receive_maps.get(3))
        depth_chunks, point_chunks = [], []
        group_offsets = [0, 0]
        for index, original in enumerate(self.blocks):
            group = index % 2
            start = group_offsets[group]
            end = start + original.stop - original.start
            depth_chunks.append(depth_groups[group][:, start:end])
            point_chunks.append(point_groups[group][:, start:end])
            group_offsets[group] = end
        # 每个头单独按原顺序回拼，保留官方输出字段和坐标。
        depth = torch.cat(depth_chunks, dim=1)
        points = torch.cat(point_chunks, dim=1)
        result = dict(pose_enc=pose, depth=depth[..., :1], depth_conf=depth[..., 1],
                      world_points=points[..., :3], world_points_conf=points[..., 3])
        if queries is not None:
            tracks, vis, conf = self.model.track_head(tokens, self.images, patch_start, queries)
            result.update(track=tracks[-1], vis=vis, conf=conf)
        return result


def active_heads(model, mode, rank):
    if mode == "reuse_head":
        return (model.depth_head,) if rank == 0 else (model.point_head,)
    if mode == "reuse_frame":
        return model.depth_head, model.point_head
    return (model.depth_head,) if rank % 2 == 0 else (model.point_head,)


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--weights", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--warmup", type=int, default=3)
    parser.add_argument("--repetitions", type=int, default=8)
    parser.add_argument("--cases", nargs="+", choices=tuple(CASES), default=CASES_TO_MEASURE)
    args = parser.parse_args()
    if args.warmup < 1 or args.repetitions < 2:
        parser.error("Require at least one warmup and two measured repetitions.")
    import torch_npu

    rank = int(os.environ["LOCAL_RANK"])
    ranks = int(os.environ["WORLD_SIZE"])
    if ranks not in (2, 4):
        parser.error("Run with exactly two or four NPU processes.")
    modes = TWO_NPU if ranks == 2 else FOUR_NPU
    device = f"npu:{rank}"
    torch.npu.set_device(rank)
    torch_npu.npu.conv.allow_hf32 = False
    torch_npu.npu.matmul.allow_hf32 = False
    dist.init_process_group("hccl", timeout=timedelta(seconds=180))
    dist.barrier()

    try:
        model = VGGT().eval()
        load_model(model, args.weights)
        if rank == 0:
            model.to(device=device, dtype=torch.float32)
            args.output.parent.mkdir(parents=True, exist_ok=True)
        else:
            for head in active_heads(model, modes[-1], rank):
                head.to(device=device, dtype=torch.float32)

        results = {
            "dtype": "float32", "torch": torch.__version__, "torch_npu": torch_npu.__version__,
            "warmup": args.warmup, "repetitions": args.repetitions, "world_size": ranks,
            "devices": os.getenv("ASCEND_RT_VISIBLE_DEVICES"), "cases": {},
        }
        for name in args.cases:
            scene, frames = CASES[name]
            paths = [f"examples/{scene}/images/{frame}.png" for frame in frames]
            host = load_and_preprocess_images(paths, mode="crop").contiguous()
            images = host[None].to(device)
            queries = None
            if name == "kitchen_3" and rank == 0:
                queries = torch.tensor([[(x, y) for y in (90, 175, 260)
                                          for x in (130, 259, 390)]], device=device, dtype=torch.float32)
            if rank == 0:
                # 本轮单独生成同硬件的原始输出，作为逐元素比较参考；性能沿用已归档基线。
                reference = geometry_to_cpu(model(images, query_points=queries))
                include_unprojection(reference)
            for mode in modes:
                if ranks == 2:
                    strategy = "head_parallel" if mode == "reuse_head" else "frame_parallel"
                    job = DistributedHeads(model, device, strategy, images)
                else:
                    job = HeadFrameGrid(model, images, device)
                cache_info = {}

                def forward(query=None, profile=False):
                    cache = PositionCache() if mode.startswith("reuse_") else None
                    scope = cache.enable(*active_heads(model, mode, rank)) if cache is not None else nullcontext()
                    with scope:
                        result = job.primary(query, profile=profile) if rank == 0 else job.worker()
                    if cache is not None:
                        cache_info.update(hits=cache.hits, misses=cache.misses)
                    return result

                dist.barrier()
                if rank == 0:
                    print("starting", mode, name, flush=True)
                for _ in range(args.warmup):
                    forward()
                torch.npu.synchronize()
                torch.npu.reset_peak_memory_stats()
                samples = []
                for _ in range(args.repetitions):
                    torch.npu.synchronize()
                    start = perf_counter()
                    output = forward()
                    torch.npu.synchronize()
                    samples.append((perf_counter() - start) * 1000)
                    del output
                peak = torch.npu.max_memory_allocated()
                verification = forward(queries, profile=True)
                # 收集每卡的内存和缓存计数，放在计时之后。
                stats = torch.tensor([peak, cache_info.get("hits", 0), cache_info.get("misses", 0)],
                                     device=device, dtype=torch.int64)
                all_stats = [torch.empty_like(stats) for _ in range(ranks)]
                dist.all_gather(all_stats, stats)
                if rank == 0:
                    candidate = geometry_to_cpu(verification)
                    include_unprojection(candidate)
                    validation = compare_outputs(reference, candidate)
                    counters = [entry.cpu().tolist() for entry in all_stats]
                    comm = job.transfer if ranks == 2 else job.profile
                    results["cases"].setdefault(name, {})[mode] = {
                        "images": paths, "input_sha256": hashlib.sha256(host.numpy().tobytes()).hexdigest(),
                        "forward_ms": samples, "peak_allocated_bytes": [entry[0] for entry in counters],
                        "cache_by_rank": [{"hits": entry[1], "misses": entry[2]} for entry in counters],
                        "communication_sample": comm, "validation": validation,
                    }
                    save_results(args.output, results)
                    print(mode, name, f"p50={np.median(samples):.2f} ms",
                          "exact", all(item["exact"] for item in validation.values()),
                          "active_ranks", (2 if ranks == 4 and len(frames) <= 8
                                           else (1 if mode == "reuse_frame" and len(frames) <= 8 else ranks)),
                          flush=True)
                del verification, job
    finally:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
