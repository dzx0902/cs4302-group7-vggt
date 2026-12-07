"""核对 A100／昇腾输入与验证输出，汇总优化前后延迟、显存和通信诊断。"""

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def latency(samples):
    return {"p50_ms": float(np.median(samples)), "p95_ms": float(np.percentile(samples, 95))}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--directory", type=Path,
                        default=Path(__file__).resolve().parents[1] / "results" / "optimization")
    args = parser.parse_args()
    root = args.directory
    a100 = json.loads((root / "a100-optimization-baseline.json").read_text(encoding="utf-8"))
    npu = json.loads((root / "npu-optimizations-fp32.json").read_text(encoding="utf-8"))
    assert a100["cases"].keys() == npu["cases"].keys()
    assert a100["dtype"] == npu["dtype"] == "float32"
    assert a100["warmup"] == npu["warmup"] and a100["repetitions"] == npu["repetitions"]
    summary = {}
    for name, modes in npu["cases"].items():
        assert set(modes) == {"baseline", "pos_reuse", "head_parallel", "frame_parallel"}, name
        reference = a100["cases"][name]
        baseline = latency(modes["baseline"]["forward_ms"])["p50_ms"]
        case = summary[name] = {
            "a100": {**latency(reference["forward_ms"]),
                     "peak_allocated_gib": reference["peak_allocated_bytes"] / 2**30},
        }
        for mode, sample in modes.items():
            assert len(sample["forward_ms"]) == npu["repetitions"], (name, mode)
            assert sample["input_sha256"] == reference["input_sha256"], (name, mode)
            assert sample["images"] == reference["image_paths"], (name, mode)
            values = latency(sample["forward_ms"])
            case[mode] = {
                **values,
                "speedup_vs_npu_baseline": baseline / values["p50_ms"],
                "peak_allocated_gib_by_rank": [size / 2**30 for size in sample["peak_allocated_bytes"]],
                "exact_output_count": sum(info["exact"] for info in sample["validation"].values()),
                "output_count": len(sample["validation"]),
                "max_abs_by_output": {key: item["max_abs"] for key, item in sample["validation"].items()},
                "position_cache": sample["position_cache"],
                "communication_sample": sample["communication_sample"],
                "module_diagnostic_ms": sample["module_diagnostic_ms"],
            }
        ordered = ("a100", "baseline", "pos_reuse", "head_parallel", "frame_parallel")
        print(name, "ms", [round(case[mode]["p50_ms"], 2) for mode in ordered],
              "exact", [f'{case[mode]["exact_output_count"]}/{case[mode]["output_count"]}'
                        for mode in ordered[2:]], flush=True)
    (root / "optimization-summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")

    # 只连接同一场景的视角数，避免把不同场景的分辨率差异混进扩展曲线。
    counts = (3, 8, 9, 16, 25)
    selected = [summary[f"kitchen_{count}"] for count in counts]
    styles = [
        ("a100", "A100", "#34495e"), ("baseline", "Ascend baseline", "#a05a49"),
        ("pos_reuse", "Position reuse", "#275fa1"), ("head_parallel", "Head parallel", "#00796b"),
        ("frame_parallel", "Frame-block parallel", "#8a5898"),
    ]
    fig, axes = plt.subplots(1, 2, figsize=(11.4, 4.2), layout="constrained")
    for mode, label, color in styles:
        axes[0].plot(counts, [case[mode]["p50_ms"] / 1000 for case in selected],
                     "o-", color=color, label=label, linewidth=1.6, markersize=4)
        if mode in ("pos_reuse", "head_parallel", "frame_parallel"):
            axes[1].plot(counts, [case[mode]["speedup_vs_npu_baseline"] for case in selected],
                         "o-", color=color, label=label, linewidth=1.6, markersize=4)
    axes[0].set_title("Synchronized forward latency")
    axes[0].set_ylabel("Median latency (s)")
    axes[1].axhline(1, color="#9aa0a6", linewidth=1)
    axes[1].set_title("Speedup over single Ascend baseline")
    axes[1].set_ylabel("Baseline / optimized (×)")
    for axis in axes:
        axis.set_xticks(counts)
        axis.set_xlabel("Input views")
        axis.set_axisbelow(True)
        axis.grid(axis="y", alpha=.2)
        axis.spines[["top", "right"]].set_visible(False)
        axis.legend(frameon=False, fontsize=8)
    fig.suptitle("VGGT-1B | kitchen | FP32", fontweight="bold")
    fig.savefig(root / "VGGT昇腾优化对比.png", dpi=180, facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    main()
