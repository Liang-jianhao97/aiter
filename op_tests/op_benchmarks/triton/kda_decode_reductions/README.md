# KDA Decode 归约优化实测 · ROCm Triton 3.9 · B=256，MTP=7

**在 ROCm Triton 3.9 上，三项 LLIR 改写将单次耗时从 574.975 降到 548.702 µs（−4.57%），有效带宽从 2,744.09 升到 2,875.47 GB/s（+4.79%）。** 已经做了 DPP 拆包时，再加广播与 8-lane 改写可省 6.595 µs。第 4 节的 Gluon 源码原型单独测试，组合后耗时降低 3.21%。

## 1. 测试环境

| 项目 | 本次配置 |
|---|---|
| 硬件 | 单卡 AMD gfx950，256 CU，wave64，容器仅挂载该卡，未锁频 |
| 软件 | ROCm 7.2.4，PyTorch `2.10.0+rocm7.2.4.git3d3aa833`，ROCm Triton `3.9.0+amd.rocm7.2.0.git24d5394c`（Gluon），Python 3.12 |
| 输入 | B=256，H=HV=64，K=64，V=128。输入 BF16，State FP32，启用输出归一化 |
| 解码路径 | 每个请求回放上轮已接受的 7 个草稿，再处理本轮 1 个 bonus 和 7 个新草稿。无短 prefill |
| 工作划分 | 网格 `[64, 256]`。一个 CTA 处理一个请求的一个 head，两个 wave 分担 `State[128, 64]` |
| 主实验 | 同一次 Gluon 编译产出的 LLVM IR（LLIR），原版加三项改动的所有组合。两次独立进程，各 8 轮 |
| 采样范围 | PyTorch profiler 计 GPU kernel 时间。计时时关闭 ATT，另用 rocprofv3 采集指令轨迹 |

### Triton 3.9 构建与兼容性

本次使用 AMD 官方 ROCm 7.2 的 Python 3.12 wheel，来自 [ROCm/triton 的 24d5394c 提交](https://github.com/ROCm/triton/commit/24d5394ca085c75d7d19a6329ea144563474a4f9)。安装前后用独立 Python 进程核对了发行版、模块路径和 `libtriton.so` 的 SHA-256。[环境与 wheel 哈希](results/environment.json) 记录了镜像 ID、下载地址和实际加载版本。

> **依赖提示**　镜像中的 Torch 声明依赖 `triton==3.6.0+rocm7.2.4.git4ed88892`，镜像预装的是 AMD 3.8。升级到 3.9 后 pip 仍提示版本冲突。独立容器内安装与导入验证均返回 0，本页所列 KDA 测试通过。其他 Torch 路径未做兼容性验证。

<details>
<summary>在同类隔离环境中安装精确版本</summary>

```bash
python3 -m pip install --index-url https://pypi.amd.com/triton/release-1031/rocm-7.2.0/simple/ \
  'triton==3.9.0+amd.rocm7.2.0.git24d5394c' \
  'triton-kernels==1.0.0+amd.rocm7.2.0.git24d5394c'
python3 -c 'import triton, importlib.metadata as m; print(m.version("triton"), m.version("triton-kernels"), triton.__file__)'
```

</details>

本页所有计时、带宽、数值误差和 ATT 统计均来自 3.9 的重新编译与测试。[旧版 3.8 数据](https://github.com/Liang-jianhao97/aiter/tree/09f43710a4af89e599edb8d5deff85b1be98d919/op_tests/op_benchmarks/triton/kda_decode_reductions/results) 保留在原提交。两次实验未锁频、未在同一轮交错运行不同编译器，不能把跨版本绝对耗时差全部归因于 Triton 升级。

<details>
<summary>计时、公平性与正确性检查</summary>

[bench.py](bench.py) 在 `HIPBackend.make_amdgcn` 入口取得 LLIR 和编译选项。原版直接用 Gluon 的编译产物，其余版本用相同选项重编，再在同一进程中切换函数指针。两次计时与 ATT 采集的对应 HSACO 按 SHA-256 核对一致。

每次进程内让 8 个版本轮流出现在每个测试顺序位置。轮换 42 套独立输入，每次切换版本前还原可写池和输出，预热 2 次。每轮每版记录 101 次调用，去掉第一次，按 1.5×IQR 过滤异常值后取均值。主表直接取 16 个轮次值的中位数。时间不含主机发射开销，不能直接推断端到端生成吞吐。

[参考实现](kda_decode_recurrent_torch.py) 使用相同初值，逐项检查最大绝对误差小于 0.02。主实验 8 版 × 3 个种子（0、1、2）全部通过。

| 检查项 | 全部版本和种子中最大的绝对误差 |
|---|---:|
| output | 0.015625 |
| recurrent State | 3.5763e−7 |
| cs_q、cs_k、cs_v、conv_spec_cache_qk、conv_spec_cache_v | 0 |
| kg_cache | 0.001953125 |
| v_cache | 0.0078125 |
| beta_cache | 0.000244141 |

所有版本在种子 2 的输出最大误差均为 0.015625，包括原版。种子 0、1 均为 0.0078125。比较的是固定输入形状的单次执行。长序列累积误差、混合接受数和其他硬件尚未验证。[完整误差与编译信息](results/check.json)

</details>

## 2. 当前实现提升了多少

**U** 代表 DPP 拆包，**B** 代表部分行广播合并，**X** 代表 8-lane 归约改写。版本名中的 B 表示 broadcast，所有版本的 batch 都是 256。

| 版本 | 启用的改动 | 耗时 µs ↓ | 有效带宽 GB/s ↑ | 较原版耗时降低 | 较原版带宽提升 | 较 U 再省时间 |
|---|---|---:|---:|---:|---:|---:|
| base | 原始 Gluon | 574.975 | 2,744.09 | — | — | — |
| B | 广播 | 572.064 | 2,758.05 | 0.51% | 0.51% | — |
| X | 8-lane | 566.280 | 2,786.22 | 1.51% | 1.54% | — |
| BX | 广播 + 8-lane | 564.350 | 2,795.75 | 1.85% | 1.88% | — |
| U | DPP 拆包 | 555.297 | 2,841.33 | 3.42% | 3.54% | — |
| UB | 拆包 + 广播 | 552.359 | 2,856.44 | 3.93% | 4.09% | 2.938 µs（0.53%） |
| UX | 拆包 + 8-lane | 552.699 | 2,854.68 | 3.87% | 4.03% | 2.598 µs（0.47%） |
| **UBX** | **全部** | **548.702** | **2,875.47** | **4.57%** | **4.79%** | **6.595 µs（1.19%）** |

三项合用在 **16/16** 轮中快于原版，在 **15/16** 轮中快于 U。仅加广播（UB）和仅加 8-lane（UX）各有 12/16 轮快于 U，两者中位数仅差 0.340 µs。单独做 B 的中位数虽有改善，但仅 8/16 轮快于 base，单项收益不稳定。两次独立进程的 base 中位数为 572.588、577.757 µs，UBX 为 548.457、550.554 µs。

### 带宽怎么算

采用原 decode 基准的 `model_bytes` 口径，统计一次调用必须处理的逻辑数据量。**有效带宽是算法字节量除以实测耗时，实际 HBM 读写流量还受缓存命中和重复访问影响。** 本次没有采集 HBM 流量计数器。

| 一条请求的数据 | 计算方式 | 字节 |
|---|---|---:|
| State 读写 | 2 × 64 × 128 × 64 × 4 | 4,194,304 |
| Q/K/V 卷积权重 | (4096 + 4096 + 8192) × 4 taps × 4 | 262,144 |
| 卷积历史读写 | 2 × 3 × (4096 + 4096 + 8192) × 2 | 196,608 |
| 本轮输入、门控和输出 | 8 × 73,856 | 590,848 |
| 读取已接受的草稿缓存 | 7 × 65,664 | 459,648 |
| 写入新草稿缓存 | 7 × 65,664 | 459,648 |
| **合计** | **每请求** | **6,163,200** |

```text
一次调用       = 256 × 6,163,200 = 1,577,779,200 B
有效带宽 GB/s  = 1,577,779,200 / (耗时 µs × 1,000)
UBX           = 1,577,779,200 / (548.702 × 1,000) ≈ 2,875.47 GB/s
耗时降低       = 1 − 新耗时 / 原耗时
带宽提升       = 原耗时 / 新耗时 − 1
```

[首轮计时](results/first_run.csv) · [复测计时](results/timing.csv) · [带宽计算脚本](summary.py)

```bash
# 本目录下直接复算主表，只需 Python 标准库
python3 summary.py --extra results/first_run.csv
```

## 3. 三项优化具体改了什么

一个 wave 有 64 个 lane。DPP（Data Parallel Primitives）让一条向量指令从其他 lane 取数。这里的关键是**一次加法能不能顺带取到邻居的值**。B 和 X 分别处理不同大小的归约，U 则影响它们能否与加法合并。

| Gluon 在算什么 | 谁把部分和相加 | 对应优化 |
|---|---|---|
| Q/K 的平方和、草稿折叠中的点积 | 64 个 lane 各有一个值，汇总后只读 lane 63 | B |
| State 的一行乘以 K 维向量 | 8 个 lane 各处理 8 个 K 元素，再合成一个结果 | X |
| 以上路径中被成对打包的 FP32 加法 | 后端决定能否把跨 lane 取数和加法合并 | U |

下面的 LLIR diff 取自本次编译产物，略去 `!dbg`。汇编展示对应的局部指令，分配到的寄存器号会随版本变化。[改写脚本](rewrite.py) 按指令主体指纹和命中数检查版本，只对这份已核对的内核生效。

### 3.1 U · 为什么拆开 `fadd` 就能省掉 DPP 搬运？

**DPP 负责从别的 lane 取数，`fadd` 用取回的数做加法。** 在 gfx950 上，两项一起算的 `v_pk_add_f32` 不能直接带 DPP，必须先把两个数搬过来。拆成两条独立的 FP32 加法后，编译器可以让每条 `v_add_f32_dpp` 在做加法时顺手取数。这一处就从 **2 条搬运 + 1 条打包加法** 变成了 **2 条带 DPP 的加法**。

#### 先看 `%2329` 的两个输入

```llvm
%2329 = fadd <2 x float> %2328, %2322
```

这行里看不到 DPP，因为取数发生在生成 `%2328` 的指令里。`<2 x float>` 表示**每个 lane 里有两个 FP32 数**。假设 lane 31 的 `%2322` 是 `[10, 20]`，lane 63 的 `%2322` 是 `[1, 2]`。跟着 lane 63 看一次计算。

![lane 31 的两项经 DPP 得到 %2324 和 %2326，组装为 %2328，再加上 lane 63 本地的 %2322 得到 %2329](figures/dpp-unpack.svg)

| lane 63 上的加法 | 从 lane 31 取回的值 | 本地值 | 结果 |
|---|---|---|---|
| 第 0 项 | `%2328[0] = %2324 = 10` | `%2322[0] = %2323 = 1` | `%2329[0] = 11` |
| 第 1 项 | `%2328[1] = %2326 = 20` | `%2322[1] = %2325 = 2` | `%2329[1] = 22` |

同一个编号在不同 lane 上可以有不同的值。例如 `%2323` 在 lane 31 是 10，在 lane 63 是 1。DPP 让 lane 63 同时用上这两个值。

#### 实际 LLIR diff · 取数不变，拆开使用它的加法

下面是 Triton 3.9 生成的 `base.llir` 与 `U.llir` 片段，只略去行尾的 `!dbg`。前六行在两版中完全相同。控制码 `323` 对应 `row_bcast:31`，两次 DPP 分别得到 `%2324` 和 `%2326`。`%2327` 先填第 0 项，空着的第 1 项在 `%2328` 中由 `%2326` 填上。

```diff
  %2323 = extractelement <2 x float> %2322, i64 0
  %2324 = tail call float @llvm.amdgcn.update.dpp.f32(float poison, float %2323, i32 323, i32 15, i32 15, i1 true)
  %2325 = extractelement <2 x float> %2322, i64 1
  %2326 = tail call float @llvm.amdgcn.update.dpp.f32(float poison, float %2325, i32 323, i32 15, i32 15, i1 true)
  %2327 = insertelement <2 x float> poison, float %2324, i64 0
  %2328 = insertelement <2 x float> %2327, float %2326, i64 1
- %2329 = fadd <2 x float> %2328, %2322
+ %u2329_a0 = extractelement <2 x float> %2328, i64 0
+ %u2329_a1 = extractelement <2 x float> %2328, i64 1
+ %u2329_b0 = extractelement <2 x float> %2322, i64 0
+ %u2329_b1 = extractelement <2 x float> %2322, i64 1
+ %u2329_s0 = fadd float %u2329_a0, %u2329_b0
+ %u2329_s1 = fadd float %u2329_a1, %u2329_b1
+ %u2329_v = insertelement <2 x float> poison, float %u2329_s0, i64 0
+ %2329 = insertelement <2 x float> %u2329_v, float %u2329_s1, i64 1
```

**为什么 LLIR 变长，机器指令反而变少？** `extractelement` 和 `insertelement` 描述向量的拆分与组装。沿着它们回溯，`%u2329_s0` 实际算的是 `%2324 + %2323`，`%u2329_s1` 算的是 `%2326 + %2325`。每条加法都能直接使用一次 DPP 的结果。最后组回 `%2329`，下游仍按原来的形状读取。汇编里无需为每一行拆装操作单独发一条指令。

#### 实际汇编 diff · 看两条独立搬运去了哪里

以下取自 `base.s` 和 `U.s`，只列这两项的取数与加法，省略穿插的调度、等待及读出指令。

```diff
- v_mov_b32_dpp v98, v92 row_bcast:31 row_mask:0xf bank_mask:0xf bound_ctrl:1
- v_mov_b32_dpp v99, v93 row_bcast:31 row_mask:0xf bank_mask:0xf bound_ctrl:1
- v_pk_add_f32 v[92:93], v[98:99], v[92:93]
+ v_add_f32_dpp v93, v93, v93 row_bcast:31 row_mask:0xf bank_mask:0xf bound_ctrl:1
+ v_add_f32_dpp v92, v92, v92 row_bcast:31 row_mask:0xf bank_mask:0xf bound_ctrl:1
```

以最后一行为例，两个源操作数都写成了 `v92`，但第一个经过 `row_bcast:31`，第二个取本地值。对 lane 63 来说，它算的是 `v92[31] + v92[63]`。**跨 lane 取数仍然发生，省掉的是把它单独搬到临时寄存器的指令。**

#### 从这个例子回到整个内核

- **改哪些加法。** [rewrite.py](rewrite.py) 沿 `insertelement`、`shufflevector`、`bitcast` 最多回溯 6 层，只拆至少一个操作数可追溯到 DPP 的 `fadd <2 x float>`，保留浮点标志。3.9 命中 205 处，3.8 命中 181 处。组合版本先做 U，避免 X 改写后影响识别。
- **看同一种广播。** 在整份静态汇编中，带 `row_bcast:31` 的 DPP mov 从 18 条降到 0 条，DPP add 从 27 条增至 45 条。第 3.2 节处理的是前一步 `row_bcast:15` 的行掩码。
- **看所有 DPP。** [ATT 动态统计](results/att.csv) 中，base → U 每 wave 的 DPP mov 从 573 降到 189，DPP add 从 225 增到 609，恰好一减一增各 384 条。计入打包加法和其他指令的变化后，VALU 净少 264 条。单独启用 U，耗时从 574.975 降到 555.297 µs，**降低 3.42%**。

### 3.2 B · 为什么放宽行掩码，反而能省掉搬运？

3.1 从 `%2322` 开始。现在往前看一步，**lane 31 的 `[10, 20]` 和 lane 63 的 `[1, 2]` 是怎么算出来的？** 这一步用到了 `row_bcast:15`。对比已拆包的 U 与只多开广播优化的 UB，可以看清它为什么还能再省指令。

#### 从四个行末小计，算到 lane 63

一个 wave 有 64 个 lane，DPP 每 16 个 lane 分一行。这里的“行”指硬件分组。行内经过 `row_shr:8/4/2/1` 后，lane 15、31、47、63 各有一份小计。沿用 3.1 的两个 FP32 分量，图中只画最终结果依赖的路径。

![四行小计先在 lane 31、63 合并，再由 lane 63 算出两项总和 11 和 22](figures/row-broadcast.svg)

| 哪一步 | 谁在加 | 本地值 | 通过 DPP 读到的值 | 相加结果 |
|---|---|---|---|---|
| `row_bcast:15` | lane 31 | `[6, 12]` | lane 15 的 `[4, 8]` | `%2322 = [10, 20]` |
| `row_bcast:15` | lane 63 | `[0.75, 1.5]` | lane 47 的 `[0.25, 0.5]` | `%2322 = [1, 2]` |
| `row_bcast:31` | lane 63 | `[1, 2]` | lane 31 的 `[10, 20]` | `%2329 = [11, 22]` |

`row_bcast:15` 为什么能读到 lane 47？因为每行有 16 个 lane，lane 47 是第 2 行末尾的第 15 号位置（`2 × 16 + 15`）。同一条广播同时完成 `15 → 31` 和 `47 → 63` 这两条依赖。

#### 哪些值可以不保留？

最终 `%2331` 和 `%2334` 只从 lane 63 读出 `%2329` 的两项。倒推一步，第二次广播只需要第一次相加后 lane 31 和 63 的结果。**lane 15 和 47 必须提供原来的小计，但没有人再读它们更新后的值。**

| 第一次广播的目标行 | 第 0 行 | 第 1 行 | 第 2 行 | 第 3 行 |
|---|---|---|---|---|
| 行末 lane | 15 | 31 | 47 | 63 |
| U 的 `0xa`（二进制 `1010`） | 保留旧值 | 更新 | 保留旧值 | 更新 |
| UB 的 `0xf`（二进制 `1111`） | 允许更新 | 更新 | 允许更新 | 更新 |
| 下一步读取的行末结果 | — | `[10, 20]` | — | `[1, 2]` |

掩码的最低位控制第 0 行。放宽后，编译器不用为第 0、2 行保留旧值，就有机会把广播直接合进加法。若其他代码仍读取这些行的结果，这个改法就不成立。

#### 实际 LLIR diff · U → UB

`%2316`、`%2318` 是本地两个分量，`%2317`、`%2319` 分别是它们的广播结果。下面从 `U.llir` 和 `UB.llir` 摘出连续的一段，省略行尾的 `!dbg`。

```diff
  %2316 = extractelement <2 x float> %2315, i64 0
- %2317 = tail call float @llvm.amdgcn.update.dpp.f32(float %2316, float %2316, i32 322, i32 10, i32 15, i1 true)
+ %2317 = tail call float @llvm.amdgcn.update.dpp.f32(float poison, float %2316, i32 322, i32 15, i32 15, i1 true)
  %2318 = extractelement <2 x float> %2315, i64 1
- %2319 = tail call float @llvm.amdgcn.update.dpp.f32(float %2318, float %2318, i32 322, i32 10, i32 15, i1 true)
+ %2319 = tail call float @llvm.amdgcn.update.dpp.f32(float poison, float %2318, i32 322, i32 15, i32 15, i1 true)
  %2320 = insertelement <2 x float> poison, float %2317, i64 0
  %2321 = insertelement <2 x float> %2320, float %2319, i64 1
  %u2322_a0 = extractelement <2 x float> %2321, i64 0
  %u2322_a1 = extractelement <2 x float> %2321, i64 1
  %u2322_b0 = extractelement <2 x float> %2315, i64 0
  %u2322_b1 = extractelement <2 x float> %2315, i64 1
  %u2322_s0 = fadd float %u2322_a0, %u2322_b0
  %u2322_s1 = fadd float %u2322_a1, %u2322_b1
  %u2322_v = insertelement <2 x float> poison, float %u2322_s0, i64 0
  %2322 = insertelement <2 x float> %u2322_v, float %u2322_s1, i64 1
```

看 `%2317` 这一行就够了。第一个参数是未更新位置的旧值，改成 `poison` 表示不再依赖它。第二个参数 `%2316` 仍提供广播源。`322` 仍表示 `row_bcast:15`，紧随其后的行掩码从十进制 `10` 改成 `15`。两条 `fadd` 仍按分量相加。

#### 实际汇编 diff · 一个分量的第一次广播和加法从 3 条变成 1 条

沿 `v93` 追踪一个分量。以下取自 `U.s` 与 `UB.s`，保留后续的第二次广播和读出作对照，略去等待与交错执行的其他指令。

```diff
- v_mov_b32_e32 v95, v93
- v_mov_b32_dpp v95, v95 row_bcast:15 row_mask:0xa bank_mask:0xf bound_ctrl:1
- v_add_f32_e32 v93, v95, v93
+ v_add_f32_dpp v93, v93, v93 row_bcast:15 row_mask:0xf bank_mask:0xf bound_ctrl:1
  v_add_f32_dpp v93, v93, v93 row_bcast:31 row_mask:0xf bank_mask:0xf bound_ctrl:1
  v_readlane_b32 s1, v93, 63
```

U 先把 `v93` 复制到 `v95`，再对 `v95` 做部分行广播，最后与原来的 `v93` 相加。UB 让加法直接从上一行末尾取数，**同时省掉一条普通复制和一条 DPP 搬运**。3.1 展示的 `row_bcast:31` 在两个版本中完全一样。

#### ATT 验证 · 为什么先拆包更有效？

| 对照 | 45 次广播中合进加法的次数 | 独立广播搬运还剩 | 普通 VGPR 复制减少 | 每 wave 的 VALU 减少 |
|---|---:|---:|---:|---:|
| base → B | 27 | 18 | 45 | 72 |
| U → UB | 45 | 0 | 45 | 90 |

只改掩码时还有 18 次广播受打包加法限制。先拆包后，45 次广播全部合并，每 wave 少 `45 + 45 = 90` 条 VALU。[ATT 统计](results/att.csv) 记录了指令变化。独立计时中，U → UB 的耗时中位数从 555.297 降到 552.359 µs，省 2.938 µs（12/16 轮更快）。单独启用 B 省 2.911 µs，但仅 8/16 轮更快。

45 个静态位置中，28 处对应[草稿间点积](kda_decode_mtp_gluon_kernels.py#L1401)，16 处对应 [Q/K 归一化](kda_decode_mtp_gluon_kernels.py#L498)，另 1 处的调试信息指向[循环初始化](kda_decode_mtp_gluon_kernels.py#L1289)。

### 3.3 X · 换一个配对顺序，怎么就少了一次搬运？

**lane 0 第一轮可以直接和 lane 7 相加。** 原来为了和 lane 4 相加，硬件要先做一次 8-lane 镜像，再做一次 4-lane 反转。只要后两轮仍能收齐其余六个输入，就可以省下这次反转。这里比较 U 和 UX，两版都已拆包，只有 UX 改了配对顺序。

#### 从一行 State 的八个部分和开始

计算 State 某一行与向量的点积时，K 维有 64 项。8 个 lane 各自先累加 8 项乘积，得到 8 个部分和。假设它们恰好是下面这些数。每个值都是不同的 2 的幂，方便检查有没有漏加或重复加。

| lane 编号 | 0 | 1 | 2 | 3 | 4 | 5 | 6 | 7 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 本地部分和 `%709` | 1 | 2 | 4 | 8 | 16 | 32 | 64 | 128 |

下图只画出最终流向 lane 0 的依赖。为让配对的两个输入相邻，左右两图的列顺序不同。按 `L0` 到 `L7` 的编号找同一个输入即可。

![原树中 lane 0 依次得到 17、85、255，新树中依次得到 129、165、255](figures/eight-lane.svg)

#### 第一轮 · lane 0 到底从谁取数？

`XOR` 是按位异或，这里用它算**来源 lane 的编号**。例如 `0 XOR 7 = 7`，表示 lane 0 去读 lane 7 的值。对参与求和的浮点数仍然做加法。

```text
U   原来要读 lane 4
    lane 4 的 16 ──镜像──→ lane 3 的临时值 16 ──四元反转──→ lane 0 算 1 + 16 = 17

UX  现在直接读 lane 7
    lane 7 的 128 ───────────────镜像并加法──────────────→ lane 0 算 1 + 128 = 129
```

为什么原路径会经过 lane 3？先做镜像，lane 3 读到 `3 XOR 7 = 4` 的值。再把每四个 lane 反转，lane 0 读到 `0 XOR 3 = 3` 的临时值。两步合起来就是 `0 XOR 3 XOR 7 = 4`。UX 保留镜像，直接用 lane 0 自己收到的 128。

#### 后两轮 · 换了伙伴，为什么结果还是 255？

每一轮都读取伙伴**上一轮的部分和**。例如 UX 的第二轮，lane 0 读到 lane 2 的 `4 + 32 = 36`，所以这一轮得到 `129 + 36 = 165`。

| 跟踪 lane 0 | U · 原树 | UX · 新树 | 加法结果在 LLIR 中的位置 |
|---|---|---|---|
| 第一轮 | 读 lane 4，`1 + 16 = 17` | 读 lane 7，`1 + 128 = 129` | `%714` |
| 第二轮，XOR 2 | 读 lane 2，`17 + 68 = 85` | 读 lane 2，`129 + 36 = 165` | `%u721_s0` |
| 第三轮，XOR 1 | 读 lane 1，`85 + 170 = 255` | 读 lane 1，`165 + 90 = 255` | `%u745_s0` |

新树最后合并的两组分别来自 `{0, 7, 2, 5}` 和 `{1, 6, 3, 4}`，八个输入恰好各出现一次。对任意起点，7、2、1 的八种子集异或值也恰好覆盖 0 到 7。本例的整数能用 FP32 精确表示。实际 KDA 中加法顺序改变，可能产生舍入差异。

#### 实际 LLIR diff · U → UX

从 `%709` 看到第二轮取数。`bitcast` 仅把同一组位换一种类型交给 DPP，数值没有被取整。下方只略去行尾的 `!dbg`。

```diff
  %709 = fadd float %707, %708
  %710 = bitcast float %709 to i32
  %711 = tail call i32 @llvm.amdgcn.update.dpp.i32(i32 poison, i32 %710, i32 321, i32 15, i32 15, i1 true)
- %712 = tail call i32 @llvm.amdgcn.update.dpp.i32(i32 poison, i32 %711, i32 27, i32 15, i32 15, i1 true)
+ %712 = or i32 %711, 0
  %713 = bitcast i32 %712 to float
  %714 = fadd float %709, %713
  %715 = bitcast float %714 to i32
  %716 = tail call i32 @llvm.amdgcn.update.dpp.i32(i32 poison, i32 %715, i32 78, i32 15, i32 15, i1 true)
  %717 = bitcast i32 %716 to float
```

- `%711` 的控制码 `321` 执行 8-lane 镜像。两版的 lane 0 都拿到了 lane 7 的 128。
- U 的 `%712` 用控制码 `27` 再做四元反转。lane 0 改用 lane 3 的 `%711`，即 16。UX 用 `or 0` 原样传递 128，保留 LLVM 数字编号，后端会消除这个恒等操作。
- `%714` 把取回的数与本地 1 相加。后两轮仍由 `%716`（控制码 `78`）和 `%724`（控制码 `177`）分别取 XOR 2、XOR 1 的伙伴值。

#### 实际汇编 diff · 一条完整归约链从 4 条变成 3 条

从 `U.s` 和 `UX.s` 各取一条以 `v30` 为起点的归约链，按实际顺序列出，省略其他行交错执行的指令。这里的 `v30` 是寄存器编号，每个 lane 都有自己的 `v30`。

```diff
- v_mov_b32_dpp v38, v30 row_half_mirror row_mask:0xf bank_mask:0xf bound_ctrl:1
- v_add_f32_dpp v30, v38, v30 quad_perm:[3,2,1,0] row_mask:0xf bank_mask:0xf bound_ctrl:1
- v_add_f32_dpp v56, v30, v30 quad_perm:[2,3,0,1] row_mask:0xf bank_mask:0xf bound_ctrl:1
- v_add_f32_dpp v47, v56, v56 quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf bound_ctrl:1
+ v_add_f32_dpp v30, v30, v30 row_half_mirror row_mask:0xf bank_mask:0xf bound_ctrl:1
+ v_add_f32_dpp v54, v30, v30 quad_perm:[2,3,0,1] row_mask:0xf bank_mask:0xf bound_ctrl:1
+ v_add_f32_dpp v31, v54, v54 quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf bound_ctrl:1
```

这里最容易看错的是**消失的机器指令**。在 U 中，`row_half_mirror` 单独占一条 MOV，`quad_perm:[3,2,1,0]` 已经合进第一条 ADD。UX 去掉四元反转后，第一条 ADD 就能直接带镜像，临时寄存器 `v38` 和那条 MOV 一起省掉了。两版仍然各做三次加法。

#### ATT 验证 · 104 个静态改写点，为什么能省 128 次搬运？

[每 wave 的动态统计](results/att.csv) 显示，U → UX 的四元反转从 128 次降到 0，128 次镜像全部合进加法。DPP mov 从 189 降至 61，DPP add 保持 609 条。耗时中位数从 555.297 降至 552.699 µs，省 2.598 µs（12/16 轮更快）。单独启用 X 时也少 128 条 DPP mov，耗时省 8.694 µs（16/16 轮更快），但只有 64 次镜像合进加法，另 64 次仍是独立搬运。

回放循环按 3 展开，LLIR 同时包含主循环和余数路径。本例接受了 7 个草稿，32 个静态位置在运行中合计执行 56 次。其余两段执行次数与静态位置数相同。

| 位置 | 静态改写点 | 动态执行次数 / wave |
|---|---:|---:|
| [回放已接受草稿](kda_decode_mtp_gluon_kernels.py#L1084) | 32 | 7 × 8 = 56 |
| [bonus 更新和读出](kda_decode_mtp_gluon_kernels.py#L329) | 8 + 8 | 16 |
| [两个 V 半区的草稿读出](kda_decode_mtp_gluon_kernels.py#L1412) | 28 + 28 | 56 |
| **合计** | **104** | **128** |

### 3.4 合在一起看 ATT

每个版本单独采集一次，选择匹配内核的第 10 次派发，目标 CU 1，SE mask `0x1`。X、U 分别解码 126、130 个完整 wave，其余各 128 个。平均后保留半条的计数，表示各 wave 的执行次数有差异。下表为各类指令累计命中数除以 wave 数。VALU 按 `v_` 前缀统计，复制仅计 `v_mov_b32_e32 vN, vM`。总事件沿用解码器的 barrier 计数口径。

| 版本 | 总事件 | VALU | DPP mov | DPP add | packed add | VGPR 复制 | s_nop | s_waitcnt |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| base | 6935.5 | 5123.5 | 573 | 225 | 1092 | 421 | 303 | 153 |
| B | 6871.5 | 5051.5 | 546 | 252 | 1092 | 376 | 311 | 153 |
| X | 6754.5 | 4997.5 | 445 | 225 | 1092 | 423 | 246 | 155 |
| BX | 6690.5 | 4925.5 | 418 | 252 | 1092 | 378 | 254 | 155 |
| U | 6612.5 | 4859.5 | 189 | 609 | 852 | 304 | 244 | 153 |
| UB | 6528.5 | 4769.5 | 144 | 654 | 852 | 259 | 250 | 153 |
| UX | 6482.5 | 4731.5 | 61 | 609 | 852 | 304 | 244 | 151 |
| UBX | 6397.5 | 4641.5 | 16 | 654 | 852 | 259 | 249 | 151 |

从 **U 到 UBX**，每 wave 减少 173 条 DPP mov 和 45 条普通 VGPR 复制，DPP add 增加的 45 条恰好抵消普通加法减少的 45 条，净省 **218 条 VALU**。`s_nop` 增加 5 条，`s_waitcnt` 减少 2 条，总事件减少 215。VGPR 从 224 增至 226，SGPR 保持 100，两版 occupancy 均为 2，无寄存器溢出。

从 **base 到 UBX**，每 wave 少 482 条 VALU（9.41%），波前执行跨度中位数从 54,390 降至 51,686 cycles。每 wave 的指令数和整个网格的延迟衡量不同，不能用前者的降幅直接替代后者。

[每版 ATT 汇总](results/att.csv) · [逐 opcode 统计](results/opcodes.csv) · [从 LLIR 回溯源码](sites.py)

## 4. 能否直接改 Gluon 源码

**可以在固定布局下实现。** 这次在 Gluon 里显式写了两种归约，使用 `gl.inline_asm` 控制 DPP 指令，实测组合版耗时降低 **3.21%**。这条路径没有改 LLIR。原始 `gl.sum` 入口仍保留，实验只替换单独生成的内核副本。

### 4.1 三项优化各自能改到哪一层

| 优化 | Gluon 层可以做什么 | 边界 |
|---|---|---|
| U · 拆包 | 在选中的两种归约里直接发出标量 `v_add_f32_dpp`，绕开后端对这部分加法的打包 | 普通 `gl.sum` 不能保证精确控制 205 个打包点。若要通用地保留其他向量加法，应在编译器的向量化成本模型或后端做选择 |
| B · 广播 | [_sum64](source_reductions.py#L9) 显式完成行内右移、两次全掩码广播和 `v_readlane_b32` | 要求一次完整 64-lane 归约，每个 lane 持有一项，最终只对外返回 lane 63 的标量 |
| X · 8-lane | [_sum8](source_reductions.py#L54) 先做 lane 内求和，再按 XOR 7、2、1 跨 lane 相加 | 要求 State 半区的布局和寄存器排列与实验一致。更通用的做法是在归约生成阶段选择合法的配对顺序 |

#### 调用点 diff

以回放、Q 归一化、草稿折叠为例，替换现有归约调用即可。所有调用点见 [source_probe.py](source_probe.py) 中的 `generate`。

```diff
+ from source_reductions import _sum64, _sum8

- coeff = gl.sum(state * ak[None, :], axis=1)
+ coeff = _sum8(state * ak[None, :])

- qn = yq * (gl.rsqrt(gl.sum(yq * yq, axis=0) + 1e-6) * scale)
+ qn = yq * (gl.rsqrt(_sum64(yq * yq) + 1e-6) * scale)

- c = fold_beta[t - b] * gl.sum(fold_k[t - b] * q, axis=0)
+ c = fold_beta[t - b] * _sum64(fold_k[t - b] * q)
```

`_sum8` 处理一个 `[64, 64]` 的 V 半区。先把 K 维拆成 `[8 个 lane, 每 lane 8 个值]`。每个 lane 内先累加 8 个乘积，再由 [_exchange](source_reductions.py) 将 4 行独立的 DPP 加法交错发出。`_sum64` 对每个 wave 已经持有的完整 K 向量执行归约。两种实现都要处理指令依赖，尤其是 DPP 结果送入下一条 DPP 或 `v_readlane_b32` 的间隔。

### 4.2 源码原型的独立实测

同一张 gfx950、相同输入，四版交错测试 8 轮，每版轮换 42 套输入。每种源码改法同时控制了对应位置的标量加法，因此 **src8 与 X、src64 与 B 并非一一等价**。表中百分比只与本次重新编译的源码 base 比。最后三列为整份汇编的**静态计数**，与第 3 节的 ATT 动态计数分开看。

| 源码版本 | 改动 | 耗时 µs | 有效带宽 GB/s | 耗时降低 | DPP mov | DPP add | SGPR spill |
|---|---|---:|---:|---:|---:|---:|---:|
| base | 原始 `gl.sum` | 573.249 | 2,752.35 | — | 502 | 200 | 0 |
| src8 | 只替换 State 归约 | 560.653 | 2,814.18 | 2.20% | 129 | 469 | 28 |
| src64 | 只替换 64-lane 归约 | 568.684 | 2,774.44 | 0.80% | 373 | 329 | 0 |
| **both** | **替换两种归约** | **554.832** | **2,843.71** | **3.21%** | **0** | **598** | **28** |

[源码版逐轮耗时、静态计数和误差](results/source.json) 中的 4 版 × 3 个种子均通过同样的 PyTorch 检查，最大输出误差 0.015625，State 为 3.5763e−7。

**为什么没有直接替换默认实现。** 组合版仍有 28 个 SGPR spill，汇编中可见 28 条 `v_writelane`，`ScratchSize` 为 0。DPP mov 虽然降到 0，寄存器周转和显式等待仍有代价。修改等待间隔后需要重新验证读 lane 的数值正确性和性能。当前等待安排仅在本次设备、布局和输入下验证。

建议先保留 gfx950、wave64、`K=64`、`V=128`、两个 wave、V 拆半、每行 8 lane 的特化分支，其余配置回到原始 `gl.sum`。要纳入默认实现，还应覆盖 0 到 7 个接受数、混合请求、跨轮 State 和历史缓存误差，并检查编译器升级后的寄存器分配与性能。

### 4.3 复现与查看完整 diff

<details>
<summary>复算文中数字或重新运行源码原型</summary>

在本目录执行。第一条命令无需 GPU。重新编译需第 1 节环境、空闲单卡及足够显存。

```bash
python3 summary.py --extra results/first_run.csv --source results/source.json
export HIP_VISIBLE_DEVICES=0
python3 source_probe.py --output run/source --rounds 8
diff -u kda_decode_mtp_gluon_kernels.py run/source/both.py
grep -E 'ScratchSize|[sv]gpr_spill_count|Occupancy' run/source/both.s
python3 summary.py --extra results/first_run.csv --source run/source/source.json
```

`source_probe.py` 只在输出目录创建实验内核和汇编，并在进程退出前还原 launcher 指向的函数。`diff` 发现预期差异时会返回 1。

</details>

<details>
<summary>复现八组 LLIR 实验和 ATT 分析</summary>

```bash
export HIP_VISIBLE_DEVICES=0
python3 bench.py --rounds 8 --output run
python3 sites.py run/base.llir
python3 rewrite.py run/base.llir UBX run/replay.llir
cmp run/replay.llir run/UBX.llir
diff -u run/base.llir run/B.llir | head -60

# 指向包含 librocprof-trace-decoder.so 的目录
export ATT_LIBRARY_PATH=/path/to/trace-decoder/lib
bash capture.sh
python3 analyze.py --bench run --traces traces --results run/report

# 复测并合并两组计时
python3 bench.py --rounds 8 --output run/repeat
python3 analyze.py --bench run/repeat --traces traces --results run/repeat/report
python3 summary.py run/repeat/report --extra run/report/timing.csv
```

`capture.sh` 通过 rocprofv3 采集全部八版。重复采集时设置新的 `ATT_DIR`，并向 `analyze.py --traces` 传入同一路径。分析脚本检查计时与采集的二进制哈希。建议在同一路径、同一镜像编译，否则调试路径差异也可能改变哈希。

若编译器生成的 LLIR 指纹发生变化，先重新核对 lane 63 的使用链、8-lane 归约和打包加法的来源。原来的匹配数不能单独证明改写仍然正确。

</details>
