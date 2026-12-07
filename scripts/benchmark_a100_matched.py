"""用现成的 A100 基线运行器，测量与昇腾优化实验相同的七组输入。"""

import benchmark_vggt as benchmark

# 三组三视角沿用原始取帧规则。高视角组按 00.png 开始取连续图片。
benchmark.CASES = {
    **{name: benchmark.CASES[name] for name in ("kitchen_3", "fern_3", "flower_3")},
    **{f"kitchen_{count}": ("kitchen", tuple(f"{i:02}" for i in range(count)))
       for count in (8, 9, 16, 25)},
}

if __name__ == "__main__":
    benchmark.main()
