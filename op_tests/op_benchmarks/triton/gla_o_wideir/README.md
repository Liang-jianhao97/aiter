# GLA 输出 kernel 的 wideIR 调度优化

**直接改 Gluon 源码，H=64 的吞吐提升 3.44%。** 单次调用从 201.58 µs 降到 194.87 µs，节省 6.70 µs。手改 LLIR 为 194.06 µs，比源码版再快约 0.81 µs。两种写法都让下一块的 10 条加载提前到当前块最后 16 条矩阵指令之前。

本目录只测试 [`chunk_gla_fwd_kernel_o_gluon`](./kernel.py#L18)。输入的历史状态 `h` 和块内权重 `A` 已经就绪，计时不含生成它们的上游算子。`wideIR` 指在 LLVM IR（LLIR）里用两个编译器调度边界包住**整段准备工作**。

## 1. 测试环境与复现

| 项目 | 实测配置 |
| --- | --- |
| GPU | 单卡 AMD CDNA 4，`gfx950:sramecc+:xnack-`，256 CU，288 GiB 显存 |
| 系统 | Ubuntu 24.04.4 LTS，Linux 6.8.0-138-generic，Python 3.12.3 |
| ROCm / PyTorch | ROCm 7.2.4，HIP 7.2.53211，PyTorch `2.10.0+rocm7.2.4.git3d3aa833` |
| 编译器 | Triton / Gluon `3.9.0+git0df16931`，三版使用相同的 AMD 后端 |
| 计时 | [AITER `test_common.py` · ff6e838](https://github.com/Liang-jianhao97/aiter/blob/ff6e838274799f4d12f2d9c1b574e3b415e40664/aiter/test_common.py#L46-L100)，`run_perftest` 的 rotating 路径 |
| 固定参数 | B=1，T=8192，H=HV，K=V=128，BT=BK=64，BV=128，4 waves/CTA |

在已安装 PyTorch、上述 Triton 和 AITER 的 ROCm 环境中，从仓库根目录运行。先确认 `aiter.test_common` 指向预期的版本。完整测试会轮换 8 份张量，H=128 时仅这 8 份就需要 15 GiB，另需为 PyTorch 校验和运行时留出空间。

```bash
python -c "import aiter.test_common as t; print(t.__file__)"
cd op_tests/op_benchmarks/triton/gla_o_wideir
python bench.py --heads 64
python bench.py --heads 32 64 96 128 --rounds 12 --dump-dir /tmp/gla-o
```

[计时入口](./bench.py#L185) 将 `q, v, g, h, o, A` 全部作为位置参数传入。每轮、每个版本都让 AITER 生成 8 套等值、地址独立的张量，包含输出 `o`。先预热 25 次，再轮换地址采集 101 次。关闭 Graph，使用 PyTorch profiler 的 GPU 事件。AITER 去掉采集中的第一次，再按 1.5 倍四分位距剔除异常值，对保留的设备时间取均值。

脚本默认分别测量原版（`base`）、手改 LLIR（`wideIR`）和直接在 Gluon 源码插入调度边界（`source`）。两种优化都从原版出发，独立设置相同的调度边界，互不叠加。

每个 H 测 12 轮，3 个版本的 6 种执行顺序各跑 2 次。每个版本排在第一、第二、第三位的次数各为 4 次。下表分别取各版本 12 个轮均值的中位数。输入生成、编译、正确性校验、拷贝和汇编导出都在计时区间外。

## 2. 性能基线与提升

| H | 每 CTA 块数 | 原版 µs | 手改 LLIR µs | Gluon 源码 µs | LLIR 吞吐提升 | 源码吞吐提升 |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 32 | 1 | 107.3901 | 107.4504 | 107.5947 | -0.06% | -0.19% |
| **64** | **32** | **201.5766** | **194.0635** | **194.8746** | **+3.87%** | **+3.44%** |
| 96 | 32 | 335.7191 | 323.0048 | 323.7368 | +3.94% | +3.70% |
| 128 | 64 | 378.9726 | 368.0308 | 369.1700 | +2.97% | +2.66% |

两个提升列都以同一轮实验的原版为基线。H=64、96、128 时，两种写法在 12 轮中每轮都比原版快。H=32 时，每个 CTA 只处理一个块，没有下一块可预取。源码版在本次测试中耗时增加约 0.20 µs，独立复测接近持平，未观察到稳定收益。

用原版时间 `b` 和对应优化版本的时间 `t` 计算，吞吐提升为 `b/t − 1`，耗时降低为 `1 − t/b`。

| H | 原版 GB/s | 手改 LLIR GB/s | Gluon 源码 GB/s | LLIR 耗时降低 | 源码耗时降低 |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 32 | 4686.81 | 4684.18 | 4677.89 | -0.06% | -0.19% |
| 64 | 4993.80 | 5187.13 | 5165.54 | +3.73% | +3.32% |
| 96 | 4497.66 | 4674.70 | 4664.13 | +3.79% | +3.57% |
| 128 | 5312.43 | 5470.37 | 5453.49 | +2.89% | +2.59% |

**如何得到 H=64 的带宽？** 每个头、每个 token 的逻辑读写量共 1920 B。

| 张量 | 形状 | 类型 | 每 token、每头 |
| --- | --- | --- | ---: |
| 读 q、v，写 o | 各 `[1, 8192, 64, 128]` | BF16 | 3 × 128 × 2 = 768 B |
| 读 g | `[1, 8192, 64, 128]` | FP32 | 128 × 4 = 512 B |
| 读 h | `[1, 128, 64, 128, 128]` | BF16 | 每块 64 个 token 共用，128 × 128 × 2 ÷ 64 = 512 B |
| 读 A | `[1, 8192, 64, 64]` | BF16 | 64 × 2 = 128 B |

一次调用共 `8192 × 64 × 1920 = 1,006,632,960 B`，即 960 MiB 或 1006.633 MB。带宽以十进制 GB/s 表示，直接用完整字节数计算。以 Gluon 源码版为例，有效带宽为 `1,006,632,960 ÷ (194.8746 × 1000) ≈ 5165.54 GB/s`。这是按张量大小折算的有效带宽，实际 HBM 访问量需另用硬件计数器测量。

<details>
<summary>展开 H=64 每轮耗时和校验结果</summary>

| 轮次 | 运行顺序 | 原版 µs | 手改 LLIR µs | Gluon 源码 µs |
| ---: | --- | ---: | ---: | ---: |
| 1 | base → wideIR → source | 198.3184 | 193.9753 | 195.0280 |
| 2 | base → source → wideIR | 201.6420 | 193.2755 | 194.3413 |
| 3 | wideIR → base → source | 201.4778 | 193.7928 | 194.3490 |
| 4 | wideIR → source → base | 201.8740 | 194.3782 | 194.7371 |
| 5 | source → base → wideIR | 201.4989 | 194.2631 | 194.8868 |
| 6 | source → wideIR → base | 202.1071 | 194.2802 | 194.5087 |
| 7 | base → wideIR → source | 202.0253 | 193.7821 | 195.0911 |
| 8 | base → source → wideIR | 201.5790 | 194.4184 | 194.8883 |
| 9 | wideIR → base → source | 200.9462 | 193.4090 | 195.1817 |
| 10 | wideIR → source → base | 201.3602 | 193.9336 | 195.1287 |
| 11 | source → base → wideIR | 201.5743 | 194.1516 | 194.5963 |
| 12 | source → wideIR → base | 201.8948 | 194.3586 | 194.8625 |

- 固定随机种子 123。四个 H 的原版输出均通过 [PyTorch 参考计算](./bench.py#L106)（`atol=0.035, rtol=0.01`）。手改 LLIR 版、Gluon 源码版与原版的 BF16 输出逐位一致。
- 实测使用本仓库 `ff6e838` 的计时模块，运行环境其余 AITER 组件来自 `b6c376c`。首次采集出现一次 ROCTracer 重复 flow start 警告。额外核对了每次采集的事件名、数量及每个张量的 8 个独立地址，144 次采集均只含目标 kernel，每次 101 条设备事件，共 14544 条。
- 使用环境自带的 AITER `b6c376c` 独立复测。H=64 时原版为 201.7021 µs，手改 LLIR 为 193.8281 µs（吞吐 +4.06%），Gluon 源码版为 195.0387 µs（吞吐 +3.42%）。H=32、96、128 的源码版吞吐变化分别为 +0.01%、+3.74%、+2.65%。主表只采用本仓库计时模块的结果。

</details>

## 3. wideIR 改了什么

H=64 时，网格为 `(4, 64, 1)`。每个线程块（CTA）负责一个头上连续的 32 个块，每块 64 个 token。前 31 次迭代计算当前块，同时预取下一块，第 32 次收尾。

对当前块，先用门值调整查询 `QG = bf16(q × exp2(g))`，再计算 `o = (QG @ h) × scale + tril(A) @ v`。其中 `scale = 1/√128`，`tril` 只保留含对角线的下三角。每个 wave 在一轮主循环中执行 48 条矩阵乘加指令（MFMA）。

![H=64 主循环中，10 条下一块加载从第 47、48 条 MFMA 后移到第 32 条之后](./schedule.svg)

图中横轴只表示汇编里的 MFMA 顺序。前两组各计算 64 个 K 分量，第三组把块内注意力贡献加到输出。图中的 10 条 `buffer_load_dwordx4` 是下一块的 2 条 A 加载和 8 条 g 加载，不含经 LDS 暂存的 q、h、v。

**问题出在最终指令排序。** 原版 LLIR 里，下一块的加载已经在第二组和第三组之间。LLVM 调度后，第一条 A 加载排到第 47 条 MFMA 后，剩余 9 条排到第 48 条后。下一轮很快就要用到这些数据，留给访存的重叠机会很少。

### 手改 LLIR 加了哪些代码？

H=64 时，[wide_ir](./bench.py#L26-L52) 对原版 LLIR 的修改是 **+5 行、−0 行**。新增 1 行调度边界声明，主循环和收尾各插入 2 次调用。原有的计算和加载都保留在原位。下面保留实测的 SSA 编号，省略部分操作数和调试信息。

```diff
--- h64-base.llir
+++ h64-wideIR.llir
@@ 模块声明 @@
 @global_smem = external addrspace(3) global [0 x i8], align 16
+declare void @llvm.amdgcn.sched.barrier(i32 immarg)

@@ 主循环 · 计算当前块，同时预取下一块 @@
   %818 = tail call <4 x float> @llvm.amdgcn.mfma.f32.16x16x32.bf16(...)   ; MFMA #32
+  call void @llvm.amdgcn.sched.barrier(i32 0)
   %819 = shufflevector ...
   %820 = fmul <2 x float> %363, %819   ; 缩放
   ...                ; 预取 g、A，准备当前块输入
   %1028 = shufflevector ...
+  call void @llvm.amdgcn.sched.barrier(i32 0)
   %1029 = tail call <4 x float> @llvm.amdgcn.mfma.f32.16x16x32.bf16(...)  ; MFMA #33

@@ 收尾 · 只计算最后一块，无需预取 @@
   %1500 = tail call <4 x float> @llvm.amdgcn.mfma.f32.16x16x32.bf16(...)  ; MFMA #80
+  call void @llvm.amdgcn.sched.barrier(i32 0)
   ...                ; 缩放，准备当前块输入
   %1639 = shufflevector ...
+  call void @llvm.amdgcn.sched.barrier(i32 0)
   %1640 = tail call <4 x float> @llvm.amdgcn.mfma.f32.16x16x32.bf16(...)  ; MFMA #81
```

MFMA 编号按整份 LLIR 的出现顺序计算。H=32 只生成收尾部分，因此只需 1 行声明和 2 次调用。

### 编译后，哪几条指令换了位置？

下面按主循环的 MFMA 编号对齐两份汇编，将同类加载合并显示。`−` 标出原版的加载位置，`+` 标出 wideIR 的新位置。两版每轮都执行 **2 条 A 加载和 8 条 g 加载**。

```diff
--- h64-base.amdgcn
+++ h64-wideIR.amdgcn
   v_mfma_f32_16x16x32_bf16 ...   ; #32，完成 QG @ h
+  buffer_load_dwordx4 ...        ; 下一块 A × 2
+  buffer_load_dwordx4 ...        ; 下一块 g × 8
   v_mfma_f32_16x16x32_bf16 ...   ; #33，开始 tril(A) @ v
   ...
   v_mfma_f32_16x16x32_bf16 ...   ; #47
-  buffer_load_dwordx4 ...        ; 下一块 A × 1
   v_mfma_f32_16x16x32_bf16 ...   ; #48
-  buffer_load_dwordx4 ...        ; 下一块 A × 1
-  buffer_load_dwordx4 ...        ; 下一块 g × 8
```

**收益与代价。** 优化后 10 条加载都在 #32 之后、#33 之前发出，当前块还剩 16 条 MFMA 可以与访存重叠。H=64 的 VGPR 用量从 142 增至 210，三个版本均无寄存器溢出，LDS 均为 151424 B。主循环的硬件同步指令 `s_barrier` 保持 3 条，手改 LLIR 后 `s_nop` 从 5 条增至 9 条。[第 5 节](#5-rall-如何消掉-4-条-nop)逐条分析其中哪 4 条可以通过调整寄存器分配消掉。调度还改变了其他指令的位置，仅凭静态顺序无法把全部加速归因于这 10 条加载。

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

**如何选择实现？** 这组测试中，H=64、96、128 直接用源码即可获得 2.66% 至 3.70% 的吞吐提升，无需维护 LLIR 补丁。H=32 建议保留原版。

### 为什么 Gluon 源码版会略慢？

H=64 时，源码版和手改 LLIR 版都把下一块的 10 条加载提前到了第 32、33 条 MFMA 之间。第 2 节的 12 轮测试中，源码版每轮都略慢，耗时中位数为 194.8746 µs，手改版为 194.0635 µs，相差 **0.81 µs（约 0.42%）**。

**差别在第二道 `sched_barrier` 放在组装输入之前还是之后。** 两版的第一道边界都紧跟 MFMA #32。

```text
Gluon 源码版    从 LDS 读 V → [sched_barrier] → 组装输入 → MFMA #33
手改 LLIR 版    从 LDS 读 V → 组装输入 → [sched_barrier] → MFMA #33
```

- [Gluon 源码第 292–293 行](./kernel.py#L291-L293) 把边界放在 `mfma(b_A_masked, b_v, b_o)` 调用前。编译器展开这次调用时，会先生成 33 条组装输入的 LLIR，再生成 MFMA #33。
- [手改 LLIR 的代码](./bench.py#L36-L49) 在主循环中用 `end = calls[offset + 32]` 定位到 MFMA #33，再用 `lines.insert(end, BARRIER)` 把边界插到这条指令前。此时 33 条组装指令已经排在边界之前。

下面的 `−` 是源码版的边界（第 1110 行，`%996` 之前），`+` 是手改版的边界（第 1144 行，`%1028` 之后）。为方便阅读，省略部分操作数和重复的向量拼接指令。

```diff
--- h64-source.llir
+++ h64-wideIR.llir
   %995 = tail call ... @llvm.amdgcn.ds.read.tr16.b64.v4bf16(...)
-  tail call void @llvm.amdgcn.sched.barrier(i32 0)
   %996 = insertelement <8 x bfloat> poison, bfloat %921, i64 0
   %997 = insertelement <8 x bfloat> %996, bfloat %922, i64 1
   ...                                       ; 组装 A，得到 %1003 和 %1011
   %1012 = shufflevector ... %933, ... %935, ...   ; 组装 V
   ...
   %1028 = shufflevector ... %820, ... %822, ...   ; 组装累加器
+  call void @llvm.amdgcn.sched.barrier(i32 0)
   %1029 = tail call ... @llvm.amdgcn.mfma.f32.16x16x32.bf16(...)  ; MFMA #33
```

<details>
<summary>展开 H=64 的完整 LLIR 片段，查看边界跨过的全部 33 条指令</summary>

以下片段仅去掉了行尾的 `!dbg` 调试标记。`%996` 到 `%1011` 用 16 条指令组装 A，`%1012` 到 `%1027` 用 16 条指令组装 V，`%1028` 用 1 条指令组装累加器。这 33 条指令在两版中完全相同。最后一行的 MFMA #33 直接读取 `%1012`、`%1003` 和 `%1028`。

```diff
--- h64-source.llir
+++ h64-wideIR.llir
@@ -1109,36 +1110,36 @@
   %995 = tail call <4 x bfloat> @llvm.amdgcn.ds.read.tr16.b64.v4bf16(ptr addrspace(3) nonnull %994)
-  tail call void @llvm.amdgcn.sched.barrier(i32 0)
   %996 = insertelement <8 x bfloat> poison, bfloat %921, i64 0
   %997 = insertelement <8 x bfloat> %996, bfloat %922, i64 1
   %998 = shufflevector <2 x bfloat> %923, <2 x bfloat> poison, <8 x i32> <i32 0, i32 1, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison>
   %999 = shufflevector <8 x bfloat> %997, <8 x bfloat> %998, <8 x i32> <i32 0, i32 1, i32 8, i32 9, i32 poison, i32 poison, i32 poison, i32 poison>
   %1000 = shufflevector <2 x bfloat> %924, <2 x bfloat> poison, <8 x i32> <i32 0, i32 1, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison>
   %1001 = shufflevector <8 x bfloat> %999, <8 x bfloat> %1000, <8 x i32> <i32 0, i32 1, i32 2, i32 3, i32 8, i32 9, i32 poison, i32 poison>
   %1002 = shufflevector <2 x bfloat> %925, <2 x bfloat> poison, <8 x i32> <i32 0, i32 1, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison>
   %1003 = shufflevector <8 x bfloat> %1001, <8 x bfloat> %1002, <8 x i32> <i32 0, i32 1, i32 2, i32 3, i32 4, i32 5, i32 8, i32 9>
   %1004 = insertelement <8 x bfloat> poison, bfloat %926, i64 0
   %1005 = insertelement <8 x bfloat> %1004, bfloat %927, i64 1
   %1006 = shufflevector <2 x bfloat> %928, <2 x bfloat> poison, <8 x i32> <i32 0, i32 1, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison>
   %1007 = shufflevector <8 x bfloat> %1005, <8 x bfloat> %1006, <8 x i32> <i32 0, i32 1, i32 8, i32 9, i32 poison, i32 poison, i32 poison, i32 poison>
   %1008 = shufflevector <2 x bfloat> %929, <2 x bfloat> poison, <8 x i32> <i32 0, i32 1, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison>
   %1009 = shufflevector <8 x bfloat> %1007, <8 x bfloat> %1008, <8 x i32> <i32 0, i32 1, i32 2, i32 3, i32 8, i32 9, i32 poison, i32 poison>
   %1010 = shufflevector <2 x bfloat> %930, <2 x bfloat> poison, <8 x i32> <i32 0, i32 1, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison>
   %1011 = shufflevector <8 x bfloat> %1009, <8 x bfloat> %1010, <8 x i32> <i32 0, i32 1, i32 2, i32 3, i32 4, i32 5, i32 8, i32 9>
   %1012 = shufflevector <4 x bfloat> %933, <4 x bfloat> %935, <8 x i32> <i32 0, i32 1, i32 2, i32 3, i32 4, i32 5, i32 6, i32 7>
   %1013 = shufflevector <4 x bfloat> %937, <4 x bfloat> %939, <8 x i32> <i32 0, i32 1, i32 2, i32 3, i32 4, i32 5, i32 6, i32 7>
   %1014 = shufflevector <4 x bfloat> %941, <4 x bfloat> %943, <8 x i32> <i32 0, i32 1, i32 2, i32 3, i32 4, i32 5, i32 6, i32 7>
   %1015 = shufflevector <4 x bfloat> %945, <4 x bfloat> %947, <8 x i32> <i32 0, i32 1, i32 2, i32 3, i32 4, i32 5, i32 6, i32 7>
   %1016 = shufflevector <4 x bfloat> %949, <4 x bfloat> %951, <8 x i32> <i32 0, i32 1, i32 2, i32 3, i32 4, i32 5, i32 6, i32 7>
   %1017 = shufflevector <4 x bfloat> %953, <4 x bfloat> %955, <8 x i32> <i32 0, i32 1, i32 2, i32 3, i32 4, i32 5, i32 6, i32 7>
   %1018 = shufflevector <4 x bfloat> %957, <4 x bfloat> %959, <8 x i32> <i32 0, i32 1, i32 2, i32 3, i32 4, i32 5, i32 6, i32 7>
   %1019 = shufflevector <4 x bfloat> %961, <4 x bfloat> %963, <8 x i32> <i32 0, i32 1, i32 2, i32 3, i32 4, i32 5, i32 6, i32 7>
   %1020 = shufflevector <4 x bfloat> %965, <4 x bfloat> %967, <8 x i32> <i32 0, i32 1, i32 2, i32 3, i32 4, i32 5, i32 6, i32 7>
   %1021 = shufflevector <4 x bfloat> %969, <4 x bfloat> %971, <8 x i32> <i32 0, i32 1, i32 2, i32 3, i32 4, i32 5, i32 6, i32 7>
   %1022 = shufflevector <4 x bfloat> %973, <4 x bfloat> %975, <8 x i32> <i32 0, i32 1, i32 2, i32 3, i32 4, i32 5, i32 6, i32 7>
   %1023 = shufflevector <4 x bfloat> %977, <4 x bfloat> %979, <8 x i32> <i32 0, i32 1, i32 2, i32 3, i32 4, i32 5, i32 6, i32 7>
   %1024 = shufflevector <4 x bfloat> %981, <4 x bfloat> %983, <8 x i32> <i32 0, i32 1, i32 2, i32 3, i32 4, i32 5, i32 6, i32 7>
   %1025 = shufflevector <4 x bfloat> %985, <4 x bfloat> %987, <8 x i32> <i32 0, i32 1, i32 2, i32 3, i32 4, i32 5, i32 6, i32 7>
   %1026 = shufflevector <4 x bfloat> %989, <4 x bfloat> %991, <8 x i32> <i32 0, i32 1, i32 2, i32 3, i32 4, i32 5, i32 6, i32 7>
   %1027 = shufflevector <4 x bfloat> %993, <4 x bfloat> %995, <8 x i32> <i32 0, i32 1, i32 2, i32 3, i32 4, i32 5, i32 6, i32 7>
   %1028 = shufflevector <2 x float> %820, <2 x float> %822, <4 x i32> <i32 0, i32 1, i32 2, i32 3>
+  call void @llvm.amdgcn.sched.barrier(i32 0)
   %1029 = tail call <4 x float> @llvm.amdgcn.mfma.f32.16x16x32.bf16(<8 x bfloat> %1012, <8 x bfloat> %1003, <4 x float> %1028, i32 0, i32 0, i32 0)
```

</details>

**边界位置改变后，最终汇编有什么不同？**

| H=64 主循环 | Gluon 源码版 | 手改 LLIR 版 |
| --- | --- | --- |
| 第一条 A 加载的地址寄存器 | `v14` | `v10` |
| 同一组累加值的两条 `v_pk_mul_f32` | 在 8 条 g 加载之后执行 | 在 8 条 g 加载之前执行 |

边界移动后，LLVM 可以重新安排哪些值先算、哪些寄存器可以提前复用。两版都使用 210 个 VGPR，均无溢出，但**具体的寄存器分配和指令顺序发生了变化**。例如，手改版先用 `v[14:17]` 做完两条缩放乘法，随后第 6 条 g 加载就能复用这组寄存器。

另一次对照实验从源码版导出的 LLIR 出发，只移动主循环的第二道边界，耗时从 194.60 µs 降到 193.87 µs，快了约 **0.73 µs**。只移动收尾部分的第二道边界，耗时变化约 0.02 µs。两处都对齐后，生成的机器码（`.text`）与手改版逐字节一致。这说明差异主要来自主循环的边界位置。指令地址布局也会影响性能，不能把全部差距归因于寄存器分配。

复现时查看脚本打印的 `next A/g loads by preceding MFMA count`。H=64 预期从 `{47: 1, 48: 9}` 变为 `{32: 10}`。用 `--dump-dir` 可以对比 `h64-base.llir`、`h64-wideIR.llir`、`h64-source.llir` 及对应的 `.amdgcn` 文件。脚本依赖该 Triton 版本的 LLVM intrinsic 和 AMD 后端接口，升级编译器后请重新核对生成的指令和耗时。

## 5. Rall 如何消掉 4 条 NOP

**H=64 时，Rall 只改物理寄存器分配，主循环的 `s_nop` 从 9 条减到 5 条。** 前 4 处是不同的值过早复用了同一组寄存器。剩余 5 处都在 FP32 转 BF16 之前，按当前指令顺序直接删除会破坏依赖间隔。重新排程能做到 0 条，但实测没有稳定的额外收益。

这是在手改 LLIR 的 wideIR 上继续做的 **MIR 实验**。在 LLVM 分配完寄存器后、执行依赖检查（`post-RA-hazard-rec`）前改写机器指令的寄存器，再让同一后端决定哪里需要等待。未修改的 MIR 会重新生成全部 9 条 NOP。Rall 保留原来的 48 条 MFMA 和 10 条预取，仍使用 210 个 VGPR，无溢出。收尾段不变。`bench.py` 的三个默认版本都不含 Rall。

### 去掉了哪 4 条？

以下 `#n` 从 `h64-wideIR.amdgcn` 主循环首条 `s_xor_b32 s66` 开始数，第 1 条记为 `#1`。MFMA 单独编号。原版和 Rall 虽然各有 5 条 NOP，等待的位置不同。原版有 3 条在 LDS 读取前、1 条在打包乘法前、1 条在 BF16 转换前。Rall 的 5 条全部在 BF16 转换前。

| wideIR 位置 | 原有等待 | 哪些值共用了寄存器 | Rall 的改法 |
| --- | --- | --- | --- |
| `#263`，LDS 读取前 | `s_nop 1` | MFMA #19 还要读累加输入 `v[26:29]`，两条 LDS 读取又要写入这里 | 新数据写到 `v[170:173]`，后续 MFMA #26 也从这里读 |
| `#302`，地址计算前 | `s_nop 1` | MFMA #30 写 `v[6:9]`，#32 读它们，紧接着 4 条 OR 又要覆盖它们 | MFMA #26 已用完 `v[170:173]`，现在用它们保存 OR 结果 |
| `#325`，第 7 条 g 加载前 | `s_nop 0` | 前 4 条 g 加载用 `v[10:13]` 作地址偏移，第 7 条加载把数据写回这组寄存器 | 前 4 个偏移改用 `v[174:177]` |
| `#327`，第 8 条 g 加载前 | `s_nop 0` | 第 7 条 g 加载用 `v8` 作偏移，第 8 条写 `v[6:9]`，覆盖了 `v8` | 后 4 个偏移改用 `v[178:181]`，第 7 条改读 `v180` |

看 `#263` 这一处。MFMA #19 的最后一个操作数是旧的累加值。把 LDS 读出的新值放到另一组寄存器，旧值就不会被提前覆盖，LLVM 也不再插入这条等待。下面节选实际 ISA，省略两段之间不变的指令。

```diff
@@ MFMA #19 读旧值，LDS 读取新值 @@
 v_mfma_f32_16x16x32_bf16 v[18:21], v[58:61], v[6:9], v[26:29]
 ds_read_b64_tr_b16 v[44:45], v132 offset:42336
-s_nop 1
-ds_read_b64_tr_b16 v[26:27], v132 offset:34400
-ds_read_b64_tr_b16 v[28:29], v132 offset:42848
+ds_read_b64_tr_b16 v[170:171], v132 offset:34400
+ds_read_b64_tr_b16 v[172:173], v132 offset:42848
@@ MFMA #26 读取新值 @@
-v_mfma_f32_16x16x32_bf16 v[66:69], v[26:29], v[10:13], v[18:21]
+v_mfma_f32_16x16x32_bf16 v[66:69], v[170:173], v[10:13], v[18:21]
```

两条 g 加载前的 NOP 用来隔开连续访存。Rall 只换地址偏移寄存器，8 条加载的目标寄存器全部不变。这两处与 [LLVM 对连续访存读写重叠的检查](https://github.com/llvm/llvm-project/blob/main/llvm/lib/Target/AMDGPU/GCNHazardRecognizer.cpp#L1190-L1232) 一致。上游实现受 XNACK 编译设置影响，这里只报告本次后端的实际行为。

### 为什么保留最后 5 条？

这里的转换指令是 `v_cvt_pk_bf16_f32`。其中 4 处要读 MFMA 的新结果（RAW），另 1 处要等 MFMA 读完旧输入才能覆盖它（WAR）。按本例的 [CDNA 4 MFMA 依赖规则，见 §7.6 表 38](https://www.amd.com/content/dam/amd/en/documents/instinct-tech-docs/instruction-set-architectures/amd-instinct-cdna4-instruction-set-architecture.pdf#page=75)，前者需要间隔 8 个槽，后者需要 3 个。`s_nop k` 补 `k + 1` 个槽。下表保留了两版指令号，方便对照。

| wideIR → Rall | 转换指令为什么要等 | 所需间隔 − 已有间隔 | 保留的等待 |
| --- | --- | ---: | --- |
| `#453 → #449` | MFMA #41 写 `v[58:61]`，转换要读 `v58、v59` | 8 − 5 = 3 | `s_nop 2` |
| `#473 → #469` | MFMA #45 写 `v[74:77]`，转换要读 `v74、v75` | 8 − 7 = 1 | `s_nop 0` |
| `#476 → #472` | MFMA #46 写 `v[78:81]`，转换要读 `v78、v79` | 8 − 5 = 3 | `s_nop 2` |
| `#481 → #477` | MFMA #48 要读累加输入 `v[54:57]`，转换要覆盖 `v54` | 3 − 1 = 2 | `s_nop 1` |
| `#486 → #482` | MFMA #48 写 `v[50:53]`，转换要读 `v50、v51` | 8 − 7 = 1 | `s_nop 0` |

**为什么不能照搬前面的换寄存器方法？** 对于 4 处 RAW，转换需要 MFMA 算出来的值，给结果换个寄存器名仍然要等。`#477` 的 WAR 可以考虑换寄存器，但后面两条 `ds_write_b64` 会成对读取 `v[54:55]` 和 `v[56:57]`。若改用另一组空闲寄存器，转换和写入 LDS 的操作数要一起改。Rall 保留了这组分配。

另一种办法是把有用的独立指令移到等待位置。以 Rall 的 `#449` 为例，零 NOP 实验版 ZeroV 把后面的 MFMA #43 和两条移动指令提前，正好填满缺少的 3 个槽。

```text
Rall    MFMA #41 → 中间 5 条指令 → s_nop 2             → 转换 v58、v59
ZeroV   MFMA #41 → 中间 5 条指令 → MFMA #43 → MOV → MOV → 转换 v58、v59
```

### 继续消到 0 条是否更快？

这组 H=64 实验沿用第 1 节的 AITER rotating 方式，独立跑了 60 轮，BF16 输出逐位一致。每轮先算“候选耗时 − 对照耗时”，再取中位数，负值表示更快。第 2 节是另一批计时，不能跨表相减。

| 这一步的改动 | 主循环 NOP | 配对耗时差 | 候选更快的轮数 |
| --- | ---: | ---: | ---: |
| wideIR → Rall，分开寄存器 | 9 → 5 | **−1.1655 µs** | **60/60** |
| Rall → ZeroV，重排末段 MFMA、移动和转换 | 5 → 0 | −0.0066 µs | 31/60 |

**保留 Rall 的 5 条等待。** 从 Rall 再改到 ZeroV，配对差的 95% 重采样区间为 `[−0.0801, +0.1016] µs`，没有测出稳定收益。前一步的收益也受代码位置影响。另做 24 轮对照，两版循环入口都平移 4 字节后，Rall 相对 wideIR 的配对差从 −1.1405 µs 变为 +0.0701 µs。因此，不能把这次加速全部归因于少执行了 4 条 NOP。
