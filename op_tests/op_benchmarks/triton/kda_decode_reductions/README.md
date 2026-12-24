# KDA Decode 归约优化实测 · ROCm Triton 3.9 · B=256，MTP=7

在 gfx950 上跑 KDA Decode，三项改动合用，单次耗时从 574.975 降到 **548.702 µs**（降低 4.57%），有效带宽从 2,744.09 升到 **2,875.47 GB/s**（提升 4.79%）。

其中 DPP 拆包省了 19.678 µs。再改行广播和 8 个 lane 的求和顺序，又省了 6.595 µs。第 4 节还测了直接改 Gluon 源码的版本，相比它自己的基线，耗时降低了 3.21%。

后续两轮继续改 Gluon 源码。[第 5 节](#5-从-both-到-mix7) 先解决 28 个 SGPR spill，再交错归约和预取。[第 6 节](#6-三个草稿共用一次-_fold_land-同步) 实测三个草稿共用一次换布局同步，满长耗时比同组 `mix7` 降低 0.27%，变长输入需要给不满三稿的组保留回退路径。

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

## 2. 各版本耗时和有效带宽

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

### 有效带宽的计算方法

沿用原 decode 基准的 `model_bytes`，把一次调用要处理的字节数除以实测耗时，得到有效带宽。缓存命中和重复访问都会影响实际 HBM 流量，本次没采集这项硬件计数。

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

## 3. 归约中的跨 lane 取数

这里的归约就是把分散在多个 lane 上的数加起来。一个 wave 有 64 个 lane，每个 lane 先算出自己的那一份。要加上另一个 lane 的数，可以先把它搬到临时寄存器，也可以用 DPP（Data Parallel Primitives）让加法直接去取。下面三处改动都在省这类搬运。

| Gluon 在算什么 | 谁把部分和相加 | 对应优化 |
|---|---|---|
| Q/K 的平方和、草稿折叠中的点积 | 64 个 lane 各有一个值，汇总后只读 lane 63 | B |
| State 的一行乘以 K 维向量 | 8 个 lane 各处理 8 个 K 元素，再合成一个结果 | X |
| 以上路径中被成对打包的 FP32 加法 | 后端决定能否把跨 lane 取数和加法合并 | U |

图里的数是为了手算方便选的。汇编和 LLIR 都摘自本次 Triton 3.9 的编译产物。汇编只列出相关指令，省略中间穿插的其他操作，寄存器编号可能随版本变化。LLIR 省略行尾的 `!dbg`。[改写脚本](rewrite.py) 会核对指令指纹和匹配数量，只用于这份内核。

### 3.1 拆开打包加法，让加法直接取数（U）

假设 lane 31 算出了 `[10, 20]`，lane 63 算出了 `[1, 2]`。现在要在 lane 63 上把对应的两项加起来，也就是 `10 + 1` 和 `20 + 2`。

编译器原来把两次加法打包成一条指令。但在 gfx950 上，打包加法 `v_pk_add_f32` 用不了 DPP。lane 63 得先用两条指令把 `10` 和 `20` 分别搬过来，才能一起加。拆成两条普通的 FP32 加法后，每条加法都可以直接从 lane 31 取一个数。算上取数，总共就从 3 条指令减到了 2 条。

#### `%2329` 用到了哪两次 DPP

```llvm
%2329 = fadd <2 x float> %2328, %2322
```

`<2 x float>` 表示每个 lane 里有两个 FP32 数。`%2322` 存的是各自的小计，所以同一个 `%2322`，在 lane 31 上是 `[10, 20]`，在 lane 63 上是 `[1, 2]`。

`fadd` 的另一个输入 `%2328` 来自前面的两次 DPP。站在 lane 63 看，第一次从 lane 31 取回 `10`，记作 `%2324`。第二次取回 `20`，记作 `%2326`。`%2327` 和 `%2328` 把这两个数依次放进同一个向量，交给 `%2329` 做加法。

![lane 31 的两项经 DPP 得到 %2324 和 %2326，组装为 %2328，再加上 lane 63 本地的 %2322 得到 %2329](figures/dpp-unpack.svg)

| lane 63 上的加法 | 从 lane 31 取回的值 | 本地值 | 结果 |
|---|---|---|---|
| 第 0 项 | `%2328[0] = %2324 = 10` | `%2322[0] = %2323 = 1` | `%2329[0] = 11` |
| 第 1 项 | `%2328[1] = %2326 = 20` | `%2322[1] = %2325 = 2` | `%2329[1] = 22` |

#### 汇编对比（base → U）

原来的 `v98`、`v99` 专门用来暂存从 lane 31 取回的两个数。拆包后，两条加法都带上了 `row_bcast:31`，这两个临时寄存器就用不上了。

```diff
- v_mov_b32_dpp v98, v92 row_bcast:31 row_mask:0xf bank_mask:0xf bound_ctrl:1
- v_mov_b32_dpp v99, v93 row_bcast:31 row_mask:0xf bank_mask:0xf bound_ctrl:1
- v_pk_add_f32 v[92:93], v[98:99], v[92:93]
+ v_add_f32_dpp v93, v93, v93 row_bcast:31 row_mask:0xf bank_mask:0xf bound_ctrl:1
+ v_add_f32_dpp v92, v92, v92 row_bcast:31 row_mask:0xf bank_mask:0xf bound_ctrl:1
```

最后一行的两个输入都写成 `v92`，但只有第一个输入走广播。对 lane 63 来说，这行算的是 `v92[31] + v92[63]`。

#### LLIR 对比（base → U）

前六行不变，控制码 `323` 对应 `row_bcast:31`。改的是用到这两个数的 `%2329`。拆开以后，`%u2329_s0` 算 `%2324 + %2323`，`%u2329_s1` 算 `%2326 + %2325`，每次加法都只用到一次广播。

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

多出来的 `extractelement` 和 `insertelement` 写清了每个数从哪取、加完放回哪一项。编译器能直接用寄存器里的数，所以汇编里没多出这些拆装指令。后面用到的 `%2329` 仍然是两个 FP32 数。

#### 整个内核的变化

[rewrite.py](rewrite.py) 只拆输入来自 DPP 的 `fadd <2 x float>`。脚本沿 `insertelement`、`shufflevector`、`bitcast` 最多往前找 6 层，只要有一个输入来自 DPP 就拆，并保留浮点标志。Triton 3.9 命中 205 处，3.8 命中 181 处。组合测试先做 U，避免 3.3 的改写改变匹配结果。

单看整份汇编里的 `row_bcast:31`，独立搬运从 18 条减到 0 条，带广播的加法从 27 条增到 45 条。

把其他 DPP 指令也算上，[ATT](results/att.csv) 记录到每个 wave 的 DPP mov 从 573 条降到 189 条，DPP add 从 225 条增到 609 条。两者一减一增，数量正好相抵。原来的打包加法也少了，连同其他指令变化，每个 wave 共少 264 条 VALU。耗时从 574.975 降到 555.297 µs，降低 3.42%。

### 3.2 行广播时省掉两次搬运（B）

[Q 归一化](kda_decode_mtp_gluon_kernels.py#L498) 要算 `gl.sum(yq * yq, axis=0)`，也就是把 Q 的 64 个分量分别平方，再加起来。一个 wave 正好有 64 个 lane，每个 lane 算一个平方。DPP 按每 16 个 lane 一行来分。4 行从 0 开始编号，各自算出的小计放在行末的 lane 15、31、47、63。

假设从上到下，4 行的小计分别是 4、6、0.25 和 0.75。再加两轮就能得到总和。

1. 相邻两行先加。lane 31 从 lane 15 取来 4，算出 `4 + 6 = 10`。同时，lane 63 从 lane 47 取来 0.25，算出 `0.25 + 0.75 = 1`。
2. 两边的结果再加。lane 63 从 lane 31 取来 10，算出 `10 + 1 = 11`。内核从 lane 63 读走这个数。

这次改的是第一轮。原来的代码先把 4 行小计都复制一份。在这份副本里，第 1、3 行换成上一行的小计，第 0、2 行保留原值。最后，每个 lane 都把自己的小计和副本里的数相加。

这样一来，lane 15 把 4 送给 lane 31 后，自己还要算一次 `4 + 4 = 8`。第二轮只读 lane 31 的 10 和 lane 63 的 1，用不上这个 8。lane 47 算出来的数也没人用。

因此，第 0、2 行只要能把小计送出去，广播后就不用保留旧值了。改完后，lane 31 和 lane 63 做加法时就能直接读上一行的小计。这一轮每个分量仍然做一次向量加法，省掉了前面的复制和搬运。

图里每个 lane 同时算两组和。刚才算的是方括号里的第一项，第二项是 `(8 + 12) + (0.5 + 1.5) = 22`。第一轮得到的两组小计就是 3.1 里 lane 31 和 lane 63 的 `%2322`，第二轮相加得到 `%2329`。

![四行小计先在 lane 31、63 合并，再由 lane 63 算出两项总和 11 和 22](figures/row-broadcast.svg)

#### 行掩码和广播源

每行内部先用 `row_shr:8/4/2/1` 算出小计，接着用 `row_bcast:15` 合并相邻两行。这里的 `15` 是行内编号，每行从 0 数到 15，所以第 2 行的末尾是 `2 × 16 + 15 = 47`。一条指令就能同时把 lane 15 的数送到 lane 31，把 lane 47 的数送到 lane 63。

行掩码 `row_mask` 控制哪些行接收广播，最低位对应第 0 行。U 和 UB 都做了 3.1 的拆包。U 的掩码是 `0xa`（二进制 `1010`），只更新第 1、3 行。UB 改成 `0xf`（二进制 `1111`），允许 4 行都更新。下表只跟踪第一项。

| 第一轮 | 第 0 行 · lane 15 | 第 1 行 · lane 31 | 第 2 行 · lane 47 | 第 3 行 · lane 63 |
|---|---:|---:|---:|---:|
| 行内小计 | 4 | 6 | 0.25 | 0.75 |
| U 广播后的副本 | 保留 4 | 取 lane 15 的 4 | 保留 0.25 | 取 lane 47 的 0.25 |
| U 相加后 | 4 + 4 = 8 | **4 + 6 = 10** | 0.25 + 0.25 = 0.5 | **0.25 + 0.75 = 1** |
| UB 直接广播并相加 | 后面不读 | **4 + 6 = 10** | 后面不读 | **0.25 + 0.75 = 1** |

这段 LLIR 最后用 `%2331` 和 `%2334` 从 lane 63 读出两项结果。如果其他代码还要用到第 0、2 行相加后的值，就不能照搬这个改法。

#### 汇编对比（U → UB）

把表里的小计放进 `v93`，原来还得用 `v95` 存一份副本。对 lane 31 来说，`v95` 先存自己的 `6`，广播后变成 `4`，再和 `v93` 里的 `6` 相加。改完后一条 `v_add_f32_dpp` 直接算 `4 + 6`。

```diff
- v_mov_b32_e32 v95, v93
- v_mov_b32_dpp v95, v95 row_bcast:15 row_mask:0xa bank_mask:0xf bound_ctrl:1
- v_add_f32_e32 v93, v95, v93
+ v_add_f32_dpp v93, v93, v93 row_bcast:15 row_mask:0xf bank_mask:0xf bound_ctrl:1
  v_add_f32_dpp v93, v93, v93 row_bcast:31 row_mask:0xf bank_mask:0xf bound_ctrl:1
  v_readlane_b32 s1, v93, 63
```

第一轮每个分量从 3 条指令减到 1 条。第二轮的 `row_bcast:31` 和最后读 lane 63 的 `v_readlane_b32` 都没变。

#### LLIR 对比（U → UB）

`%2317` 的前两个参数原来都写着 `%2316`，用途不同。第一个是没收到广播时沿用的旧值，第二个才是要传给别人的数。把行掩码从 `10`（`0xa`）改成 `15`（`0xf`）后，不再需要旧值，第一个参数就可以写成 `poison`。第二个参数和广播方式 `322`（`row_bcast:15`）都保留。`%2319` 对另一项做相同的改动。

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

#### 拆包前后的指令数和耗时

[ATT 统计](results/att.csv) 里，每个 wave 执行 45 次这样的广播。只改掩码，能省掉 45 次普通复制，但仍有 18 次广播接的是打包加法，必须单独搬数。先拆包再改掩码，45 次广播都能合进加法，一共省下 `45 + 45 = 90` 条指令。

| 对照 | 45 次广播中合进加法的次数 | 独立广播搬运还剩 | 普通 VGPR 复制减少 | 每 wave 的 VALU 减少 |
|---|---:|---:|---:|---:|
| base → B | 27 | 18 | 45 | 72 |
| U → UB | 45 | 0 | 45 | 90 |

U 和 UB 的耗时中位数分别是 555.297 和 552.359 µs，相差 2.938 µs，16 轮里 UB 有 12 轮更快。单独做 B 时中位数也少了 2.911 µs，但只有 8 轮快过原版，收益不稳定。

按调试信息回查源码，45 处广播中有 28 处来自[草稿间的点积](kda_decode_mtp_gluon_kernels.py#L1401)，16 处来自 [Q/K 归一化](kda_decode_mtp_gluon_kernels.py#L498)。剩下 1 处指向[循环初始化](kda_decode_mtp_gluon_kernels.py#L1289)。

### 3.3 8 个 lane 求和，第一轮直接首尾相加（X）

State 的一行和一个向量做点积，要算 64 个乘积。这里分给 8 个 lane，每个 lane 先算完自己那 8 项的和。假设 8 个小计如下，最后要把它们加起来，得到 `255`。

| lane 编号 | 0 | 1 | 2 | 3 | 4 | 5 | 6 | 7 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 本地部分和 `%709` | 1 | 2 | 4 | 8 | 16 | 32 | 64 | 128 |

第一轮原本让 lane 0 和 lane 4 相加。两个数分别是 1 和 16，难点在于怎么把 16 送到 lane 0。下面这段汇编用了两条指令。

1. **先把 8 个数倒过来读，存进临时寄存器 `v38`。** 按 lane 0 到 7 的顺序，`v38` 里现在是 `[128, 64, 32, 16, 8, 4, 2, 1]`。原来在 lane 4 的 16 到了 lane 3，lane 0 拿到的是 128。
2. **再让加法从 lane 3 取数。** `quad_perm:[3,2,1,0]` 让每组 4 个 lane 倒着读 `v38`。lane 0 读到 `v38[3]` 里的 16，加上本地 `v30[0]` 里的 1，算出 17。反转取数和相加由同一条 ADD 完成。

求和时，1 不一定要先加 16。镜像时 lane 0 已经能拿到 128，直接算 `1 + 128` 就行。X 把第一轮改成首尾配对，后面两轮照旧，8 个数仍然各加一次。

下图两边都已经做了 3.1 的拆包。左边 U 把 16 从 L4 送到 L3，再交给 L0。右边 UX 直接在加法里从 L7 读 128，省掉了写 `v38` 的那条 MOV。图中 `v30[4]` 表示 lane 4 的 `v30`，蓝线是 lane 0 自己的数。

![左边 U 先将 L4 的 16 镜像到 v38 的 L3，L0 反转取数并加到 17。右边 UX 直接读 L7 的 128 加到 129。两边再按 XOR 2 和 XOR 1 求和，均得 255。](figures/eight-lane.svg)

#### 后两轮用的是上一轮的小计

第二轮按 XOR 2 取数。`0 XOR 2 = 2`，所以 lane 0 要读 lane 2。右图的 lane 2 已经把 4 和 32 加成了 36，lane 0 得到 `129 + 36 = 165`。第三轮按 XOR 1 取数，lane 0 再加上 lane 1 算好的 90，得到 255。

| 跟踪 lane 0 | U 先加 lane 4 | UX 先加 lane 7 | 加法结果在 LLIR 中的位置 |
|---|---|---|---|
| 第一轮 | 经 lane 3 取 lane 4 的数，`1 + 16 = 17` | 读 lane 7，`1 + 128 = 129` | `%714` |
| 第二轮，XOR 2 | 读 lane 2，`17 + 68 = 85` | 读 lane 2，`129 + 36 = 165` | `%u721_s0` |
| 第三轮，XOR 1 | 读 lane 1，`85 + 170 = 255` | 读 lane 1，`165 + 90 = 255` | `%u745_s0` |

最后的 `165` 来自 lane `{0, 7, 2, 5}`，`90` 来自 lane `{1, 6, 3, 4}`，合起来正好覆盖 8 个输入。从任意 lane 出发，依次按 XOR 7、2、1 配对，展开后也会读齐全部 8 项。例子里的整数用 FP32 都能精确表示，实际点积调整加法顺序后可能有舍入差异。

#### 汇编对比（U → UX）

U 的前两行对应左图的两步。第一条指令把 `row_half_mirror` 的结果写入 `v38`，第二条带 `quad_perm:[3,2,1,0]` 的加法再读 `v38`。UX 把 `row_half_mirror` 直接写进了第一条加法。

```diff
- v_mov_b32_dpp v38, v30 row_half_mirror row_mask:0xf bank_mask:0xf bound_ctrl:1
- v_add_f32_dpp v30, v38, v30 quad_perm:[3,2,1,0] row_mask:0xf bank_mask:0xf bound_ctrl:1
- v_add_f32_dpp v56, v30, v30 quad_perm:[2,3,0,1] row_mask:0xf bank_mask:0xf bound_ctrl:1
- v_add_f32_dpp v47, v56, v56 quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf bound_ctrl:1
+ v_add_f32_dpp v30, v30, v30 row_half_mirror row_mask:0xf bank_mask:0xf bound_ctrl:1
+ v_add_f32_dpp v54, v30, v30 quad_perm:[2,3,0,1] row_mask:0xf bank_mask:0xf bound_ctrl:1
+ v_add_f32_dpp v31, v54, v54 quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf bound_ctrl:1
```

后两轮的寄存器编号变了，取数顺序没变。两版都做 3 次加法。

#### LLIR 对比（U → UX）

`%711` 是镜像操作，控制码为 `321`。在 lane 0 上，它已经取到了 `128`。原来的 `%712` 用控制码 `27` 取 lane 3 的 `%711`，又把 `128` 换成了 `16`。现在直接把 `128` 传给 `%714` 做加法。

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

`or i32 %711, 0` 原样传递 `%711`，这样能沿用 LLVM 的数字编号，编译后这条 `or` 会消失。`bitcast` 只改变类型，保留浮点数的位表示。后两轮的 `%716`（控制码 `78`）和 `%724`（控制码 `177`）分别按 XOR 2 和 XOR 1 取数。

#### 104 处改动，每个 wave 少执行 128 条搬运

同一段回放代码会跑多次。回放循环按 3 展开，LLIR 里有主循环和处理余数的代码，共 32 处改动。这次接受了 7 个草稿，每个草稿要做 8 次这样的归约，合计 56 次。

| 位置 | 静态改写点 | 动态执行次数 / wave |
|---|---:|---:|
| [回放已接受草稿](kda_decode_mtp_gluon_kernels.py#L1084) | 32 | 7 × 8 = 56 |
| [bonus 更新和读出](kda_decode_mtp_gluon_kernels.py#L329) | 8 + 8 | 16 |
| [两个 V 半区的草稿读出](kda_decode_mtp_gluon_kernels.py#L1412) | 28 + 28 | 56 |
| **合计** | **104** | **128** |

[ATT 统计](results/att.csv) 中，U → UX 的四元反转从每个 wave 128 次降到 0 次，128 次镜像全部合进加法。DPP mov 从 189 条降到 61 条，DPP add 仍为 609 条。耗时从 555.297 降到 552.699 µs，省了 2.598 µs，16 轮里有 12 轮更快。

#### 单独开 X，打包加法前还得搬两次

只开 X 能去掉每 4 个 lane 的反转。镜像能不能合进加法，还得看加法有没有打包。

编译出来的 `X.s` 里，两种情况都有。普通加法能直接读 lane 7。遇到 `v_pk_add_f32` 时，lane 0 要先把 lane 7 的两个数分别取到 `v94`、`v95`，再和本地的 `v90`、`v91` 逐项相加。

![单独启用 X 时，每个 wave 有 64 次镜像直接合进 ADD，另 64 次保留 MOV。示例中的两条 MOV 分别写入 v94 和 v95，供一条打包加法使用。](figures/eight-lane-x.svg)

例如 lane 0 的两个数是 `[1, 10]`，lane 7 的是 `[128, 1280]`。下面两条 MOV 把 `128` 和 `1280` 取到 lane 0，第三条指令一次算出 `[129, 1290]`。汇编中的 `v[90:91]` 指两个寄存器 `v90` 和 `v91`。

```asm
v_mov_b32_dpp v94, v90 row_half_mirror row_mask:0xf bank_mask:0xf bound_ctrl:1
v_mov_b32_dpp v95, v91 row_half_mirror row_mask:0xf bank_mask:0xf bound_ctrl:1
v_pk_add_f32 v[90:91], v[90:91], v[94:95]
```

[ATT](results/att.csv) 按每个 wave 统计。单独做 X，128 次镜像里有 64 次合进加法，另 64 次还要用 MOV。先拆包再做 X，128 次镜像都能合进加法。

单独做 X 时，DPP mov 总数从原版的 573 条降到 445 条，耗时中位数少了 8.694 µs，16 轮都更快。

### 3.4 各版本的 ATT 指令统计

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

## 4. 直接在 Gluon 源码里实现归约

在本次固定布局下，可以用 `gl.inline_asm` 直接写出带 DPP 的加法。实验在一份独立的内核副本里替换了两类 `gl.sum`，没有改 LLIR。两处一起替换，耗时降低 **3.21%**。原内核仍用 `gl.sum`。

### 4.1 两种求和函数及其调用位置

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

目前还保留原来的默认实现。组合版仍有 28 个 SGPR spill，汇编中可见 28 条 `v_writelane`，`ScratchSize` 为 0。DPP mov 虽然降到 0，寄存器周转和显式等待仍有代价。修改等待间隔后需要重新验证读 lane 的数值正确性和性能。当前等待安排仅在本次设备、布局和输入下验证。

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

## 5. 从 both 到 mix7

先把回放循环从一次展开 3 步改到 2 步，28 个 SGPR spill 就消失了。接着让 GPU 提前读取 7 个草稿的输入，把互相独立的求和穿插起来做。两项合用的 `mix7` 在这轮比 `both` 省 **8.278 µs（1.48%）**，32 轮都更快。与手改 LLIR 的 `UBX` 比，差距缩小到 **1.756 µs（0.32%）**，赢了 21 轮。

两轮新实验都在 gbt350 上跑，软硬件、形状和带宽公式见第 1、2 节。主表都用满长输入，每个请求接受上轮 7 个草稿，本轮处理 1 个 bonus 和 7 个新草稿。两次独立进程各测 16 轮，第二次调整候选顺序。每版轮换 42 套输入，每轮恢复可写池，预热 2 次，记录 101 次。去掉第一次和 IQR 异常值后取均值，下表取 32 个均值的中位数。各节的基线都在同组重测，不能把不同表中的最短耗时相减。

| 版本 | 从哪个版本改起 | µs | 有效 GB/s | SGPR / VGPR | SGPR spill | 快于 both |
|---|---|---:|---:|---:|---:|---:|
| base | 原始 `gl.sum` | 578.875 | 2725.59 | 100 / 222 | 0 | 0/32 |
| UBX | 第 3 节的手改 LLIR | 553.350 | 2851.32 | 100 / 226 | 0 | 32/32 |
| both | 第 4 节的 Gluon 组合版 | 559.872 | 2818.11 | 106 / 227 | 28 | — |
| a2 | both，回放展开 2 步 | 556.604 | 2834.65 | 103 / 214 | 0 | 28/32 |
| p7b | a2，预取 7 个草稿 | 554.554 | 2845.13 | 103 / 216 | 0 | 30/32 |
| qkfold3 | a2，交错 Q/K 和草稿归约 | 556.860 | 2833.35 | 103 / 214 | 0 | 28/32 |
| qk7 | p7b，交错 Q/K 归约 | 553.584 | 2850.12 | 103 / 216 | 0 | 31/32 |
| **mix7** | **qk7，再交错草稿归约** | **551.594** | **2860.40** | **103 / 216** | **0** | **32/32** |

[逐轮计时、资源、误差和 ATT](results/schedule.json) · [生成各版源码](schedule/make_mix7.py) · [编译与对照测试](schedule/replay.py)

### 5.1 溢出的 28 个标量放在哪儿

`both` 在回放前用 `v_writelane_b32` 把 28 个标量塞进 `v226` 的 lane 0 到 27，过了这段再用 `v_readlane_b32` 取回来。`ScratchSize=0`，这些值没有写到显存。改 `UNROLL` 后，同一时间需要保留的中间值少了。静态汇编中 `v_writelane_b32` 从 28 条变为 0 条，`v_readlane_b32` 从 73 条变为 45 条，剩下的还要读归约结果。

```diff
- UNROLL=3
+ UNROLL=2
```

能不能让寄存器分配器自己解决？在同一份 `both` 上，`sgpr-regalloc=greedy` 生成相同的二进制，`basic` 反而溢出 55 个。再试改变分配前的调度，`iterative-minreg` 确实清掉了 spill，代价很大。

| 独立对照，8 轮 | SGPR spill | µs | ATT vmcnt 等待，cycles/wave |
|---|---:|---:|---:|
| both 默认 | 28 | 556.012 | 6255 |
| `amdgpu-use-amdgpu-trackers=1` | 18 | 554.900 | 未采 |
| `amdgpu-sched-strategy=iterative-minreg` | 0 | 722.650 | 36173 |

看 `iterative-minreg` 的这一处。发起读取后，中间只插了一条搬运就等 `vmcnt(0)`，后面的移位要用刚读回的 `v1`。

```asm
buffer_load_ushort v1, v153, s[16:19], 0 offen
v_mov_b32_e32 v87, v95
s_waitcnt vmcnt(0)
v_lshlrev_b32_e32 v135, 16, v1
```

因此这里保留默认分配器。另一次展开测试中，展开 1 步和 2 步都没有 spill，分别耗时 573.761、554.827 µs。展开 4 步和 7 步时又出现 56、67 个 spill。

### 5.2 为什么保留 32 KiB 的 State 暂存区

一个 CTA 更新 `State[128,64]`。计算时两个 wave 分担工作，偶数行和奇数行分别放在两块 `[64,64]` 的 FP32 数组里。写回时先放进 LDS，再按适合连续写显存的布局读出。`LDSByteSize: 0` 只覆盖静态分配，启动时的 `compiled.metadata.shared` 是 **34,304 B/CTA**。

| 起始字节 | 字节数 | 放什么 |
|---:|---:|---|
| 0、16384 | 32768 | 两块 State，`2 × 64 × 64 × 4` |
| 32768 | 1024 | `feat_stage`，先给新 token 换布局，后给草稿的 q 和 e 换布局 |
| 33792 | 512 | 128 个 FP32 元素的布局转换临时区 |

用 `a2` 对照，直接写回（`RESHAPE=0, LDSX=0, LSV=LSK=1`）把动态 LDS 降到 1,536 B，编译器报告的 Occupancy 仍为 2。两次各 8 轮，同组 `a2` 分别为 554.639、556.169 µs，直接写回为 560.151、559.948 µs。交给编译器隐式转换也要 562.296、561.845 µs。因此下一步只改 `feat_stage`。

### 5.3 把等待 DPP 结果的空档用起来

以 D2、D3、D4 为例。D2 的第 2 步依赖它自己的第 1 步，D3、D4 的第 1 步却可以先算。`mix7` 按列执行下图，每列结束后再继续各自的更新。三条链分别做 2、3、4 次点积，最后两列只剩两条、一条链。Q 和 K 的平方和也可以两条一起做。

```text
                  第 1 次       第 2 次       第 3 次       第 4 次
D2                 K2·q2   ──→   K1·q2′
D3                 K3·q3   ──→   K2·q3′  ──→   K1·q3″
D4                 K4·q4   ──→   K3·q4′  ──→   K2·q4″  ──→   K1·q4‴
并行归约的条数         3             3             2             1
```

下面取自两版汇编，省略相同的 mask 和 bound 参数。看 `v89`，从 `row_shr:8` 到 `row_shr:4` 之间，另外两条链先算出 `v93` 和 `v99`。单条链内部的加法顺序不变。

```diff
- v_add_f32_dpp v94, v92, v92 row_shr:8
- s_nop 1
- v_add_f32_dpp v94, v94, v94 row_shr:4
+ v_add_f32_dpp v89, v20, v20 row_shr:8
+ v_add_f32_dpp v93, v21, v21 row_shr:8
+ v_add_f32_dpp v99, v1,  v1  row_shr:8
+ v_add_f32_dpp v89, v89, v89 row_shr:4
+ v_add_f32_dpp v93, v93, v93 row_shr:4
+ v_add_f32_dpp v99, v99, v99 row_shr:4
```

只交错归约的 `qkfold3` 与 `a2` 几乎持平。`mix7` 还把 7 个草稿的 Q、K、V、gate、β 提前读取，让这些访存和后面的计算有机会重叠。短窗口的预取地址限制到最后一个有效 token，写出仍按有效长度判断。

| 满长 ATT，128 个完整 wave/版 | `s_nop` 条/wave | NOP 等待 | vmcnt 等待 | lgkmcnt 等待 | barrier 等待 |
|---|---:|---:|---:|---:|---:|
| UBX | 249 | 1627 | 7988 | 1754 | 2575 |
| both | 411 | 2973 | 8037 | 1773 | 2527 |
| a2 | 412 | 2989 | 9045 | 1801 | 1482 |
| mix7 | 170 | 1045 | 7157 | 1752 | 3687 |

等待列单位为 cycles/wave。本组用不同地址轮换采集，和 5.1 的 RA 对照分开看。`mix7` 的 NOP 等待比 `both` 少了约 1,928 cycles/wave，但当次最慢的单个同步点落在 `_fold_land`，约 1,683 cycles/wave。下一轮要查清这段等待究竟集中在哪个草稿。

## 6. 三个草稿共用一次 _fold_land 同步

`mix7` 算完 D2、D3、D4 的点积时，三份结果已经齐了，却还要排队进出同一块 LDS。第一个尝试是给每份结果划一个位置，让两个 wave 把三份都写完，只等一次，再一起读。**只改这里的 `group3` 没有提速。** 后面做 RMSNorm 时还有一块临时区，它仍然只容得下一份归约。把那一步也按三稿分开存，整条满长路径才从每个 wave 18 次同步降到 10 次。

### 6.1 一个 CTA 如何处理 D2、D3、D4

在一个 head 里，每个草稿都有 `q[64]` 和 `e[128]` 两个 FP32 向量。`q` 是折叠后的查询，`e` 是草稿带来的输出增量。后续要算 `raw[128] = State[128,64] @ q[64] + e[128]`。`_fold_land` 负责把 q、e 从点积用的 lane 分布换成读 State 时需要的分布。两个 wave 先按旧布局写，再按新布局读。中间的 `gl.barrier()` 保证读到的值都已写好。

D1 继续单独处理。D2、D3、D4 共用一组槽位，D5、D6、D7 再用同一组。下图中橙色节点各表示一次 CTA 同步。第一处让三个草稿一起换布局，第二处交换三份 RMSNorm 的平方和。

```mermaid
flowchart TD
    A["D2 写 e、q 到槽 0"] --> L
    B["D3 写 e、q 到槽 1"] --> L
    C["D4 写 e、q 到槽 2"] --> L
    L["① 两个 wave 到齐，读出三份 q、e"] --> Y["分别计算 State × q + e，先舍入到 BF16，再转回 FP32"]
    Y --> W0["wave 0 为 D2、D3、D4 各算前 64 项的平方和"]
    Y --> W1["wave 1 为 D2、D3、D4 各算后 64 项的平方和"]
    W0 --> N["② 六个小计写完，两个 wave 都能读取"]
    W1 --> N
    N --> O["每稿只加自己的两个小计，再做归一化、门控和写出"]
    classDef wait fill:#ffedd5,stroke:#ea580c,color:#7c2d12
    classDef draft fill:#dbeafe,stroke:#3b82f6,color:#1e3a8a
    classDef wave fill:#d1fae5,stroke:#059669,color:#064e3b
    class L,N wait
    class A,B,C draft
    class W0,W1 wave
```

`feat_stage` 的起点仍是 LDS 的第 32,768 字节。下表是**相对起点的 FP32 元素下标**，每个元素 4 字节。`PLM=128`，每份 q 只占 64 项，后面留空对齐。

| 草稿 | e，128 项 | q，64 项 | 两个 wave 的平方和 |
|---|---:|---:|---:|
| D2 或 D5 | 0–127 | 128–191 | 768、769 |
| D3 或 D6 | 256–383 | 384–447 | 770、771 |
| D4 或 D7 | 512–639 | 640–703 | 772、773 |

举例，假设 D2 的前 64 项都是 1，后 64 项都是 2，槽 768 收到 64，槽 769 收到 256。两边都用 `(64 + 256) / 128 = 2.5` 算 D2 的均方值。D3、D4 的小计在另外四个位置，互不相加。三稿共用了等待的机会，每个草稿仍独立归一化。

### 6.2 只改 _fold_land 为什么没省下同步

以下将 D2 到 D4 的原始调用按实参展开，变量 `e1`、`q1` 对应 D2。原来每次 `_fold_land` 都写槽 0，内部有一条 `gl.barrier()`。改后每份写自己的槽，整组只调用一次 `gl.barrier()`。省略输出、分支和后两稿的读取。

```diff
- q_s, e_s = _fold_land(feat_stage, q1, e1, ...)
- q_s, e_s = _fold_land(feat_stage, q2, e2, ...)
- q_s, e_s = _fold_land(feat_stage, q3, e3, ...)
+ feat_stage.slice(0 * PLM, V, 0).store(e1)
+ feat_stage.slice(1 * PLM, K, 0).store(q1)
+ feat_stage.slice(2 * PLM, V, 0).store(e2)
+ feat_stage.slice(3 * PLM, K, 0).store(q2)
+ feat_stage.slice(4 * PLM, V, 0).store(e3)
+ feat_stage.slice(5 * PLM, K, 0).store(q3)
+ gl.barrier()
+ land_q1 = feat_stage.slice(1 * PLM, K, 0).load(KSU)
+ land_e1 = feat_stage.slice(0 * PLM, V, 0).load(VS)
```

再看 `group3` 的汇编。D2 取走 RMSNorm 小计后，D3 又要往同一临时区写。编译器在读完与下一次写之间加了同步，避免一个 wave 先覆盖另一个 wave 还没取走的值。每组三稿有两处这样的间隔，两组共多 4 条。ATT 将这些位置映射到 `standard.py:358` 的归约。下方只保留相关的 DS、等待和同步指令。

`wave3` 把每个 `y[128]` 看成 `[2,64]`。各 wave 先算自己的 64 项，在 LDS 中为每稿保留两个数。现在可以一次读回三对，连同上一步换布局的同步，三个草稿共需两次同步。下面对照的是同一组的 RMSNorm 交换，左边只列 `group3` 的前两稿，右边已经包含三稿。

```diff
- ds_write_b32 v117, v111
- s_waitcnt lgkmcnt(0)
- s_barrier
- ds_read_b32 v111, v156
- s_waitcnt lgkmcnt(0)
- s_barrier                  // D2 读完，接下来才允许 D3 复用
- ds_write_b32 v93, v92
- s_waitcnt lgkmcnt(0)
- s_barrier
- ds_read_b32 v92, v156
+ ds_write2_b32 v89, v119, v86 offset1:2
+ ds_write_b32 v88, v87 offset:35856
+ s_waitcnt lgkmcnt(0)
+ s_barrier
+ ds_read_b128 v[86:89], v126 offset:35840
+ ds_read_b64 v[112:113], v126 offset:35856
```

`35840 = 32768 + 768 × 4`，第一条读回 4 个 FP32 小计，第二条再读 2 个。`feat_stage` 从 256 个元素扩为 1024 个，整块动态 LDS 增加 3,072 B。State 的 32 KiB 保持不变。

| 满长，动态条数/wave | 草稿前 | q、e 换布局 | 草稿 RMSNorm，含复用前同步 | 合计 |
|---|---:|---:|---:|---:|
| mix7 | 4 | 7 | 7 | 18 |
| group3 | 4 | 1 + 2 | 7 + 4 | 18 |
| wave3、wavegate、guard3 | 4 | 1 + 2 | 1 + 2 | 10 |

### 6.3 比 mix7 快多少

固定 B=256、MTP=7，满长主表每版 32 轮。`wavegate` 在 `wave3` 基础上把组内后两个输出 gate 的读取再往前挪，放到这组点积之前。

| 版本 | µs | 有效 GB/s | 比 mix7 耗时降低 | 快于 mix7 | 动态 LDS，B/CTA | VGPR |
|---|---:|---:|---:|---:|---:|---:|
| mix7 | 551.012 | 2863.42 | — | — | 34304 | 216 |
| group3 | 551.231 | 2862.28 | −0.040% | 14/32 | 37376 | 216 |
| **wave3** | **549.536** | **2871.11** | **+0.268%** | **20/32** | 37376 | 220 |
| wavegate | 550.113 | 2868.10 | +0.163% | 22/32 | 37376 | 220 |

两次进程中，`mix7 → wave3` 的中位数分别为 550.382 → 549.207、551.372 → 549.644 µs。合起来每次调用省 **1.476 µs**。所有版本都是 103 个 SGPR，SGPR/VGPR spill 和 ScratchSize 均为 0，编译器报告的 Occupancy 都是 2。设备未锁频，这个量级的差距要结合重复次数看。

#### ATT 里省下的时间在哪

每版采两遍，选择第 10 次匹配派发，目标 CU 1，SE mask `0x1`。每遍解出 128 个完整 wave，`group3` 和 `guard3` 的第二遍各 130 个。先在每遍内除以 wave 数，再平均两遍。这里的 `s_barrier` 只计发射事件（type 11），等待事件（type 9）只计周期。每个 wave 的等待总和与时间线核对，采集和计时的 HSACO 逐版比对 SHA-256。

| 版本 | `s_barrier` 条/wave | `s_waitcnt` 条/wave | D2–D7 同步等待 | 全部同步等待 | vmcnt 等待 | lgkmcnt 等待 | NOP 等待 |
|---|---:|---:|---:|---:|---:|---:|---:|
| mix7 | 18 | 144 | 378 | 2903 | 4616 | 1718 | 1047 |
| group3 | 18 | 118 | 240 | 1510 | 4997 | 1325 | 1079 |
| wave3 | 10 | 127 | 280 | 3667 | 4554 | 1142 | 1068 |
| wavegate | 10 | 122 | 110 | 1858 | 4802 | 1129 | 1054 |
| guard3 | 10 | 123 | 204 | 2501 | 4057 | 1130 | 1047 |

等待列单位为 cycles/wave，D2–D7 已包含在全部同步等待里。把 [两遍 ATT 的各个同步点](results/land.json) 按执行顺序拆开看，有三个现象。

1. **着手合并的那一段本来就比较短。** 满长 `mix7` 的前 4 次发生在草稿输出之前，第 5、6 次属于 D1。从第 7 次开始才是 D2–D7。这一段由 12 次减到 4 次，`wave3` 等待只少约 98 cycles/wave。
2. **第 5 节最慢的那个位置是 D1。** 对应 `mix7.py:319`、ATT 指令 ID 3356。两遍分别等了 351、1921 cycles/wave，`wave3` 同一位置是 1807、1988。D1 仍单走原路径，单这一处平均就多等约 762 cycles/wave，足以抵消后六稿省下的等待。
3. **访存等待也变了。** `wave3` 的 `lgkmcnt` 等待少约 576 cycles/wave，每个 wave 的 DS 读指令从 60 条变为 58 条、写从 41 条变为 35 条。`lgkmcnt` 还会等标量访存，不能把这个差值全算给 LDS。`wavegate` 的同步等待更低，实测耗时却高于 `wave3`。其他 wave 能覆盖部分等待，表里的周期不能直接相加换算成整次调用节省的 µs。

### 6.4 只有一两个草稿时怎么办

`fresh` 包括 bonus。比如 `fresh=4`，请求只有 bonus、D1、D2、D3，第一组三稿缺 D4。`wave3` 虽然不会写出 D4，仍为它做了换布局、矩阵向量乘和平方和。第一次变长测试中，`mix7` 为 382.075 µs，`wave3` 为 386.475 µs，8 轮都更慢。

`guard3` 给这两组各加一次整组判断。D2–D4 要求 `fresh ≥ 5`，D5–D7 要求 `fresh ≥ 8`。组内不满三稿时，沿用 `mix7` 的逐稿换布局和输出。判断在这组点积完成后执行，省掉的是无效草稿的后半段计算。判断值对同一个 CTA 中的线程一致，两个 wave 走同一条分支。汇编里两条路径合起来仍有 18 处 `s_barrier`，满长 ATT 只执行 10 次。

下表重新同场测了两遍，每遍 8 轮，第二遍反转候选顺序。`mixed` 只改变上轮接受数，`variable` 还改变本轮窗口长度。两种负载的逻辑流量都变了，所以只列 µs。

| 输入 | mix7 µs | wave3 µs | guard3 µs | guard3 耗时降低 | guard3 快于 mix7 |
|---|---:|---:|---:|---:|---:|
| 接受 7，窗口 8 | 550.356 | 549.810 | **549.296** | +0.193% | 13/16 |
| 接受 0–7，窗口 8 | 486.897 | 481.724 | **481.696** | +1.068% | 15/16 |
| 接受 0–7，窗口 1–8 | 381.841 | 386.399 | **380.610** | +0.322% | 13/16 |

这组满长 `mix7 → guard3` 的有效带宽是 **2866.83 → 2872.37 GB/s**。`guard3` 用 216 个 VGPR，和 `mix7` 一样，动态 LDS 为 37,376 B。若同一入口需要处理长短不一的请求，优先试 `guard3`。满长收益只有约 0.2%，这里保留为实验版本，默认内核不变。

### 6.5 验证与复现

满长用种子 0、1、2。混合输入用种子 214，变长时将 8 种接受数和 8 种窗口长度交叉，每种组合 4 行。连续调用两次，第二次沿用更新后的 State、卷积历史和草稿池，接受数取上轮实际草稿数。组内版本的输出和所有可写池逐元素与 `mix7` 比较（`torch.equal`）。对照 PyTorch，最大绝对误差为输出 0.015625、State 0.000206、卷积历史 0，各项均小于 0.02。范围限于上述普通 decode，未覆盖短 prefill、多流并发或长期累积误差。

[合并与短组回退](schedule/land.py) · [输入及校验](schedule/trial.py) · [跑分与 ATT 命令](schedule/run.sh) · [ATT 解析](schedule/analyze_land.py) · [逐轮数据和各同步点](results/land.json)

在本目录执行。前两行只需 Python 标准库。GPU 实验沿用第 1 节环境，在空闲卡上跑，每次使用新的输出目录。

```bash
python3 schedule/report.py
python3 schedule/analyze_land.py results/land.json

export HIP_VISIBLE_DEVICES=0
# 第 5 节八版同场，第二次反转 base 以外的候选
python3 schedule/replay.py --output run/sched1 --rounds 16
python3 schedule/replay.py --output run/sched2 --rounds 16 --reverse
# 单独检查 RA、展开和 LDS，每组四版
for suite in ra unroll lds; do
    python3 schedule/replay.py --suite "$suite" --output "run/$suite" --rounds 8
done

# 第 6 节全部计时、检查和两轮 ATT，含 guard3
export ATT_LIBRARY_PATH=/path/to/trace-decoder/lib
bash schedule/run.sh run/land

# 查看生成后的完整源码与实际汇编，diff 返回 1 表示有差异
diff -u run/land/modules/mix7.py run/land/modules/wave3.py
diff -u run/land/first/mix7.s run/land/first/wave3.s
diff -u run/land/modules/wave3.py run/land/modules/guard3.py
```

`schedule/replay.py` 的八版主表沿用相同 ABI、相同 LDS 大小的启动参数。LDS 对照和第 6 节每版各自启动，按各自的 `metadata.shared` 分配，不能直接替换 `mix7` 的函数指针。`schedule/make_mix7.py` 校验生成源码的 SHA-256，内核变更后需重新检查分组、布局和等待间隔。
