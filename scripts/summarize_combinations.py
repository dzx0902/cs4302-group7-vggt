"""核对组合实验的输入和输出，汇总延迟、用卡及显存。"""

import argparse
import json
from math import isfinite
from pathlib import Path

from summarize_optimizations import latency, plt


MODES = {
    2: ("reuse_head", "reuse_frame"),
    4: ("head_frame", "reuse_head_frame"),
}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--directory", type=Path,
                        default=Path(__file__).resolve().parents[1] / "results" / "optimization")
    root = parser.parse_args().directory

    def load(filename):
        return json.loads((root / filename).read_text(encoding="utf-8"))

    previous = load("npu-optimizations-fp32.json")
    reference = load("optimization-summary.json")
    runs = {ranks: load(f"combination-{ranks}npu.json") for ranks in MODES}
    cases = [name for name in previous["cases"] if name.startswith("kitchen_")]
    summary = {}
    for ranks, run in runs.items():
        assert run["world_size"] == ranks and set(run["cases"]) == set(cases)
        for key in ("warmup", "repetitions", "dtype", "torch", "torch_npu"):
            assert run[key] == previous[key], (ranks, key)

    for name in cases:
        vanilla = previous["cases"][name]["baseline"]
        count = len(vanilla["images"])
        baseline = reference[name]["baseline"]["p50_ms"]
        reuse = reference[name]["pos_reuse"]["p50_ms"]
        a100 = reference[name]["a100"]["p50_ms"]
        combined = {}
        for ranks, modes in MODES.items():
            samples = runs[ranks]["cases"][name]
            assert set(samples) == set(modes), name
            for mode, sample in samples.items():
                for key in ("images", "input_sha256"):
                    assert sample[key] == vanilla[key], (name, mode, key)
                timings = sample["forward_ms"]
                assert len(timings) == previous["repetitions"], (name, mode)
                assert all(isfinite(value) and value > 0 for value in timings), (name, mode)
                checked = sample["validation"]
                assert checked.keys() == vanilla["validation"].keys(), (name, mode)
                assert all(row["exact"] and row["max_abs"] == 0 for row in checked.values()), (name, mode)
                values = latency(timings)
                peaks = sample["peak_allocated_bytes"]
                assert len(peaks) == ranks, (name, mode)
                active = ranks
                if count <= 8 and mode != "reuse_head":
                    active = ranks // 2
                combined[mode] = {
                    **values,
                    "allocated_npus": ranks,
                    "dpt_active_npus": active,
                    "peak_allocated_gib_by_rank": [size / 2**30 for size in peaks],
                    "speedup_vs_npu_baseline": baseline / values["p50_ms"],
                    "speedup_vs_single_npu_position_reuse": reuse / values["p50_ms"],
                    "speedup_vs_a100_fp32": a100 / values["p50_ms"],
                    "exact_outputs": list(checked),
                    "cache_by_rank": sample["cache_by_rank"],
                    "communication_sample": sample["communication_sample"],
                }
        summary[name] = {"views": count, "input_sha256": vanilla["input_sha256"],
                         "reference_p50_ms": {"a100": a100, "npu_baseline": baseline,
                                              "single_npu_position_reuse": reuse},
                         "combinations": combined}

    (root / "combination-summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    styles = [
        ("reuse_head", "Reuse + heads (2 NPU)"), ("reuse_frame", "Reuse + frames (2 NPU)"),
        ("head_frame", "Heads + frames (4 NPU)"), ("reuse_head_frame", "All three (4 NPU)"),
    ]
    rows = sorted(summary.values(), key=lambda row: row["views"])
    views = [row["views"] for row in rows]
    fig, axis = plt.subplots(figsize=(8, 4.6), layout="constrained")
    for mode, label in styles:
        axis.plot(views, [row["combinations"][mode]["p50_ms"] / 1000 for row in rows], "o-", label=label)
    for mode, label, color in [("single_npu_position_reuse", "Reuse only (1 NPU)", "#525252"),
                               ("npu_baseline", "Ascend baseline (1 NPU)", "#a65a54"),
                               ("a100", "A100 baseline", "#203954")]:
        axis.plot(views, [row["reference_p50_ms"][mode] / 1000 for row in rows], "--", label=label, color=color)
    axis.set(title="VGGT-1B on kitchen | FP32", xlabel="Input views", ylabel="Forward latency P50 (s)", xticks=views)
    axis.grid(axis="y", alpha=.22)
    axis.spines[["top", "right"]].set_visible(False)
    axis.legend(frameon=False, fontsize=8, ncols=2)
    fig.savefig(root / "VGGT组合优化对比.png", dpi=180, facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    main()
