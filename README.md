# CS4302 第 7 组 · VGGT-1B 双平台复现与优化

在 NVIDIA A100-SXM4 40 GB 和华为昇腾 910B2C 64 GB 上部署同一版本的 VGGT-1B，比较 FP32 几何与跟踪输出，测量前向延迟，并验证 DPT 位置编码复用、预测头并行、帧块并行及其组合。

- 中期报告可[直接阅读 Markdown](reports/midterm-report.md)或[查看 PDF](reports/midterm-report.pdf)，涵盖模型部署、精度指标的计算方法、两端原始预测样例和 17 组扩展实验。
- [使用指南](docs/usage.md)包含环境部署、权重校验、推理、精度比较和性能复现实验。
- [scripts](scripts/) 包含实验入口和汇总工具。性能优化入口为 `benchmark_npu_optimizations.py` 和 `benchmark_npu_combinations.py`。
- [environments](environments/) 保存两端实测环境清单，便于核对依赖。

## 实验结果

| 内容 | 结果 |
| --- | --- |
| 几何输出 | [双平台精度图](results/geometry/VGGT精度对比.png) · [原始深度图](results/geometry/VGGT原始深度图.png) |
| 补充几何与跟踪实验 | [差异指标](results/supplement/supplement-summary.json) |
| 基线、模块诊断和多视角性能 | [计时记录和曲线](results/performance/) |
| 单项性能优化 | [汇总](results/optimization/optimization-summary.json) · [延迟曲线](results/optimization/VGGT昇腾优化对比.png) |
| 组合性能优化 | [汇总](results/optimization/combination-summary.json) · [延迟曲线](results/optimization/VGGT组合优化对比.png) |

精度实验以 A100 推理结果为参照，衡量平台间输出一致性。性能计时覆盖同步模型前向，多卡模式包含通信和结果拼接。

`kitchen` 的 25 视角实验中，昇腾单卡原版、单卡位置编码复用、双卡位置复用加双头并行、四卡三项全开的 P50 分别为 5.873、2.928、2.793、2.739 秒。四卡相对单卡原版加速 2.14 倍，相对双卡再节省约 1.9% 延迟。四种优化组合在五档视角上均通过了与同轮昇腾原版的逐元素检查。

## 数据与来源

模型与示例来自 [VGGT 官方仓库](https://github.com/facebookresearch/vggt/tree/a288dd0f14786c93483e45524328726ab7b1b4ce) 和 [VGGT-1B 权重](https://huggingface.co/facebook/VGGT-1B/tree/860abec7937da0a4c03c41d3c269c366e82abdf9)。使用上游内容时遵循对应许可。

原始预测张量和抽帧归档保存在两台课程服务器的项目共享目录，路径与校验方法见[使用指南](docs/usage.md#实验归档)。仓库中的小型结果可直接查看。
