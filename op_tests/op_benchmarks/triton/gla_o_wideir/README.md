# GLA 输出 kernel 的 wideIR 调度优化

**H=64 时，一次调用节省 7.38 µs，等效吞吐提升 3.81%。** 原版把下一块数据的 10 条加载几乎全排在当前块矩阵乘的末尾。wideIR 让它们提前到最后 16 条矩阵指令之前。H=64、96、128 的 8 轮对比中，wideIR 每轮都更快。H=32 每个 CTA 只算一个块，没有下一块可预取，两版基本持平。

本目录只测试 [`chunk_gla_fwd_kernel_o_gluon`](./kernel.py#L18)。输入的历史状态 `h` 和块内权重 `A` 已经就绪，计时不含生成它们的上游算子。`wideIR` 指在 LLVM IR（LLIR）里用两个编译器调度边界包住**整段准备工作**。

## 1. 测试环境与复现

| 项目 | 实测配置 |
| --- | --- |
| GPU | 单卡 AMD CDNA 4，`gfx950:sramecc+:xnack-`，256 CU，288 GiB 显存 |
| 系统 | Ubuntu 24.04.4 LTS，Linux 6.8.0-138-generic，Python 3.12.3 |
| ROCm / PyTorch | ROCm 7.2.4，HIP 7.2.53211，PyTorch `2.10.0+rocm7.2.4.git3d3aa833` |
| 编译器 | Triton / Gluon `3.9.0+git0df16931`，两版使用相同的 AMD 后端 |
| 计时 | [AITER `test_common.py` · ff6e838](https://github.com/Liang-jianhao97/aiter/blob/ff6e838274799f4d12f2d9c1b574e3b415e40664/aiter/test_common.py#L46-L100)，`run_perftest` 的 rotating 路径 |
| 固定参数 | B=1，T=8192，H=HV，K=V=128，BT=BK=64，BV=128，4 waves/CTA |

在已安装 PyTorch、上述 Triton 和 AITER 的 ROCm 环境中，从仓库根目录运行。先确认 `aiter.test_common` 指向预期的版本。完整测试会轮换 8 份张量，H=128 时仅这 8 份就需要 15 GiB，另需为 PyTorch 校验和运行时留出空间。

```bash
python -c "import aiter.test_common as t; print(t.__file__)"
cd op_tests/op_benchmarks/triton/gla_o_wideir
python bench.py --heads 64
python bench.py --heads 32 64 96 128 --rounds 8 --check-source --dump-dir /tmp/gla-o
```

[计时入口](./bench.py#L187) 将 `q, v, g, h, o, A` 全部作为位置参数传入。每轮、每个版本都让 AITER 生成 8 套等值、地址独立的张量，包含输出 `o`。先预热 25 次，再轮换地址采集 101 次。关闭 Graph，使用 PyTorch profiler 的 GPU 事件。AITER 去掉采集中的第一次，再按 1.5 倍四分位距剔除异常值，对保留的设备时间取均值。

每个 H 测 8 轮，奇数轮先跑原版，偶数轮先跑 wideIR。下表分别取两版 8 个轮均值的中位数。输入生成、编译、正确性校验、拷贝和汇编导出都在计时区间外。

## 2. 性能基线与提升

| H | 每 CTA 块数 | 原版 µs | wideIR µs | 耗时降低 | 等效吞吐提升 | 有效带宽 GB/s（原版 → wideIR） |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 32 | 1 | 107.3164 | 107.3221 | −0.01% | −0.01% | 4690.02 → 4689.78 |
| **64** | **32** | **201.2715** | **193.8873** | **3.67%** | **+3.81%** | **5001.37 → 5191.85** |
| 96 | 32 | 337.9028 | 325.4682 | 3.68% | +3.82% | 4468.59 → 4639.32 |
| 128 | 64 | 378.8287 | 368.0090 | 2.86% | +2.94% | 5314.45 → 5470.70 |

用原版时间 `b` 和 wideIR 时间 `w` 计算，耗时降低为 `1 − w/b`，相同工作量下的吞吐提升为 `b/w − 1`。H=32 两版只差约 0.006 µs，8 轮有快有慢，未观察到稳定收益。

**如何得到 H=64 的带宽？** 每个头、每个 token 的逻辑读写量共 1920 B。

| 张量 | 形状 | 类型 | 每 token、每头 |
| --- | --- | --- | ---: |
| 读 q、v，写 o | 各 `[1, 8192, 64, 128]` | BF16 | 3 × 128 × 2 = 768 B |
| 读 g | `[1, 8192, 64, 128]` | FP32 | 128 × 4 = 512 B |
| 读 h | `[1, 128, 64, 128, 128]` | BF16 | 每块 64 个 token 共用，128 × 128 × 2 ÷ 64 = 512 B |
| 读 A | `[1, 8192, 64, 64]` | BF16 | 64 × 2 = 128 B |

一次调用共 `8192 × 64 × 1920 = 1,006,632,960 B`，即 960 MiB 或 1006.633 MB。带宽以十进制 GB/s 表示，直接用完整字节数计算。wideIR 为 `1,006,632,960 ÷ (193.8873 × 1000) ≈ 5191.85 GB/s`。这是按张量大小折算的有效带宽，实际 HBM 访问量需另用硬件计数器测量。

<details>
<summary>展开 H=64 每轮耗时和校验结果</summary>

| 轮次 | 先运行 | 原版 µs | wideIR µs |
| ---: | --- | ---: | ---: |
| 1 | 原版 | 198.0383 | 193.3699 |
| 2 | wideIR | 201.0206 | 193.9239 |
| 3 | 原版 | 201.5686 | 194.2265 |
| 4 | wideIR | 200.4976 | 193.9797 |
| 5 | 原版 | 200.9767 | 194.0623 |
| 6 | wideIR | 201.5224 | 193.8506 |
| 7 | 原版 | 202.0090 | 193.7228 |
| 8 | wideIR | 201.8375 | 193.6901 |

- 固定随机种子 123。四个 H 的原版输出均通过 [PyTorch 参考计算](./bench.py#L105)（`atol=0.035, rtol=0.01`）。wideIR 与原版的 BF16 输出逐位一致。
- 实测使用本仓库 `ff6e838` 的计时模块，运行环境其余 AITER 组件来自 `b6c376c`。首次采集出现一次 ROCTracer 重复 flow start 警告。额外核对了每次采集的事件名、数量及每个张量的 8 个独立地址，64 次采集均只含目标 kernel，每次 101 条设备事件，共 6464 条。
- 使用环境自带的 AITER `b6c376c` 完整复测，H=64 为 201.1177 → 193.6817 µs，吞吐提升 3.84%。两次结果独立统计。

</details>

## 3. wideIR 改了什么

H=64 时，网格为 `(4, 64, 1)`。每个线程块（CTA）负责一个头上连续的 32 个块，每块 64 个 token。前 31 次迭代计算当前块，同时预取下一块，第 32 次收尾。

对当前块，先用门值调整查询 `QG = bf16(q × exp2(g))`，再计算 `o = (QG @ h) × scale + tril(A) @ v`。其中 `scale = 1/√128`，`tril` 只保留含对角线的下三角。每个 wave 在一轮主循环中执行 48 条矩阵乘加指令（MFMA）。

![H=64 主循环中，10 条下一块加载从第 47、48 条 MFMA 后移到第 32 条之后](./schedule.svg)

图中横轴只表示汇编里的 MFMA 顺序。前两组各计算 64 个 K 分量，第三组把块内注意力贡献加到输出。图中的 10 条 `buffer_load_dwordx4` 是下一块的 2 条 A 加载和 8 条 g 加载，不含经 LDS 暂存的 q、h、v。

**问题出在最终指令排序。** 原版 LLIR 里，下一块的加载已经在第二组和第三组之间。LLVM 调度后，第一条 A 加载排到第 47 条 MFMA 后，剩余 9 条排到第 48 条后。下一轮很快就要用到这些数据，留给访存的重叠机会很少。

[wide_ir](./bench.py#L25) 保留计算和加载顺序，在 LLIR 中插入两道边界。以下省略向量类型和 SSA 编号。

```diff
  ; 第二组 QG @ h 结束，刚完成 MFMA #32
+ call void @llvm.amdgcn.sched.barrier(i32 0)
  ; 缩放累加结果，读取下一块的 g 和 A，准备当前块的 tril(A) 和 v
+ call void @llvm.amdgcn.sched.barrier(i32 0)
  ; 第三组 tril(A) @ v 开始，下一条是 MFMA #33
```

主循环和收尾部分各加两处。按整份 LLIR 的 MFMA 编号计，分别落在 #32 与 #33 之间、#80 与 #81 之间。收尾部分无需预取。H=32 只生成收尾部分，因此仅加两处。

**收益与代价。** 优化后 10 条加载都在 #32 之后、#33 之前发出，当前块还剩 16 条 MFMA 可以与访存重叠。H=64 的 VGPR 用量从 142 增至 210，两个版本均无寄存器溢出，LDS 均为 151424 B。主循环的硬件同步指令 `s_barrier` 保持 3 条，`s_nop` 从 5 条增至 9 条。调度还改变了其他指令的位置，仅凭静态顺序无法把全部加速归因于这 10 条加载。

## 4. 能直接改 Gluon 源码吗？

**可以。** 本次 Triton 3.9 构建支持 `gl.amd.hint.sched_barrier()`。它约束 LLVM 的指令调度，不要求 CTA 内的线程在此等待。将同一 kernel 的编译期参数 `SOURCE_BARRIER` 设为 `True` 即可启用，[主循环](./kernel.py#L272-L293) 和 [收尾部分](./kernel.py#L323-L336) 都已保留对应位置。

```python
b_o = gl.amd.cdna4.mfma(b_qg2, b_h2, b_o)
if SOURCE_BARRIER:
    gl.amd.hint.sched_barrier()
b_o = b_o * scale
# 主循环在这里预取下一块 g/A。两条路径都准备当前块的 b_A_masked 和 b_v。
if SOURCE_BARRIER:
    gl.amd.hint.sched_barrier()
b_o = gl.amd.cdna4.mfma(b_A_masked, b_v, b_o)
```

`--check-source` 在计时外验证源码写法。四个 H 的输出均与 wideIR 逐位一致。H=64 生成了预期的 4 个 LLIR 调度边界，10 条加载也全部落在 #32 后。源码版与手改 LLIR 版的机器码仍有差异，例如首条 A 加载使用的地址寄存器分别为 `v14` 和 `v10`。**表中的提升只对应手改 LLIR，源码版需要独立计时。**

复现时查看脚本打印的 `next A/g loads by preceding MFMA count`。H=64 预期从 `{47: 1, 48: 9}` 变为 `{32: 10}`。用 `--dump-dir` 可以对比 `h64-base.llir`、`h64-wideIR.llir` 及对应的 `.amdgcn` 文件。脚本依赖该 Triton 版本的 LLVM intrinsic 和 AMD 后端接口，升级编译器后请重新核对生成的指令和耗时。
