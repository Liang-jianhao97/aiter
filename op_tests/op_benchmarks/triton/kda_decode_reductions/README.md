# KDA Decode 的三项 LLIR 优化 · B=256，MTP=7

在同一张 gfx950 上，原版 Gluon 内核耗时 **679.271 µs**。仅拆包 DPP 后为 **649.208 µs**，继续合并部分行广播、精简 8-lane 归约后为 **633.105 µs**。相对原版少 **46.166 µs（6.80%）**，相对拆包版再少 **16.103 µs（2.48%）**。这是单次 GPU kernel 的时间，未测端到端生成速度。

已有 DPP 拆包时，优先尝试 8-lane 改写，单加这一项省 10.122 µs。再叠加广播合并仍能省 5.980 µs。若对浮点加法顺序有严格要求，先看广播合并。它单独应用时，三个种子下所有检查项与原版的最大绝对差均为零。

## 1. 八个版本怎么比

固定 batch 为 256。下表的字母只代表改动。**B** 指部分行广播合并（broadcast），**X** 指 8-lane 归约的 XOR 配对，**U** 指 DPP 拆包（unpack）。例如 UX 表示先拆包，再换 8-lane 归约树。

| 版本 | 改动 | 第一次中位数 µs | 复测中位数 µs | 合并 16 轮中位数 µs | 较原版耗时降低 | 较 U 额外降低 |
|---|---|---:|---:|---:|---:|---:|
| base | 原始 Gluon | 679.291 | 679.197 | 679.271 | — | — |
| B | 部分行广播 | 674.414 | 674.266 | 674.287 | 0.73% | — |
| X | 8-lane 归约 | 666.727 | 666.465 | 666.618 | 1.86% | — |
| BX | 广播 + 归约 | 660.797 | 660.209 | 660.558 | 2.75% | — |
| U | DPP 拆包 | 649.236 | 649.081 | 649.208 | 4.43% | — |
| UB | 拆包 + 广播 | 642.838 | 642.614 | 642.727 | 5.38% | 1.00% |
| UX | 拆包 + 归约 | 639.095 | 639.086 | 639.086 | 5.92% | 1.56% |
| **UBX** | **三项全部启用** | **633.215** | **632.880** | **633.105** | **6.80%** | **2.48%** |

耗时降低比例按 `1 − 新耗时 / 对照耗时` 计算。合并列直接取 16 个轮次值的中位数。B 对 base、X 对 base、UB 对 U、UX 对 U、UBX 对 U 均在 16/16 个同轮比较中更快。两次实验未锁频，结果限于该设备和输入。

[首轮数据](results/first_run.csv) · [复测数据](results/timing.csv) · [逐项误差与二进制 SHA-256](results/check.json) · [ATT 摘要](results/att.csv) · [全部 opcode](results/opcodes.csv)

## 2. 一个 CTA 里，哪些地方要做归约

这次每个请求都接受上轮的 7 个草稿，再处理本轮 1 个 bonus 和 7 个新草稿。`H = HV = 64`，`K = 64`，`V = 128`。网格为 `64 × 256`，一个 CTA 负责一个请求的一个 head，包含两个 64-lane wave。一个 lane 是 wave 中的一条并行执行通道。

```text
                       一个 CTA 负责的 State[V=128, K=64]
                     ┌───────────────────────────────────┐
wave 0 负责 64 行     │  每行 K=64，由 8 个 lane 共同计算  │
                     ├───────────────────────────────────┤
wave 1 负责 64 行     │  每个 lane 先处理 8 个 K 元素     │
                     └───────────────────────────────────┘
        回放 7 次更新 → bonus 更新并读出 → 7 个草稿从提交态读出
```

**两种归约的范围不同。** State 乘向量时，同一行的 8 个 lane 各自算出部分和，再相加得到一个数，X 改这里。计算 Q/K 范数和草稿间点积时，需要把 64 个 lane 的值汇总，B 改它的最后两行间传递。U 影响这两条路径里被打包的加法。

### B · 为什么能把部分行广播合进加法

AMD 的 DPP 允许向量指令从其他 lane 取一个操作数。先看一个 wave 的 4 行，这里的“行”是 **每 16 个 lane 一组的硬件分组**，与 State 的矩阵行含义不同。设每行最后一个 lane 已有该行的小计。

```text
lane             15          31          47          63
行内小计          a           b           c           d
row_bcast:15     ·         a + b         ·         c + d
row_bcast:31     ·           ·           ·       (a+b)+(c+d)
readlane 63                                          ↑
```

第一步只需要第 1、3 行的结果。原 LLIR 用 `row_mask=0xa` 保留另外两行的旧值。检查了这份 LLIR 的 45 条路径，第二次广播只需要 lane 31 向 lane 63 提供前半和，最终只读 lane 63。把第一步旧值换成 `poison`，并把行掩码扩大为 `0xf`，让编译器有机会把取数合进加法。其他行的中间值可以变化。若其他消费者还读取这些行，此改法就不成立。

```llvm
; base，摘自编号 %2362 的指令，省略调试信息
%2362 = tail call float @llvm.amdgcn.update.dpp.f32(float %2361, float %2361, i32 322, i32 10, i32 15, i1 true)
; B
%2362 = tail call float @llvm.amdgcn.update.dpp.f32(float poison, float %2361, i32 322, i32 15, i32 15, i1 true)
```

```asm
; ATT 中的代表片段，寄存器分配随版本变化
; base
v_mov_b32_dpp v18, v18 row_bcast:15 row_mask:0xa bank_mask:0xf bound_ctrl:1
v_add_f32_e32 v17, v18, v17
; B
v_add_f32_dpp v0, v0, v0 row_bcast:15 row_mask:0xf bank_mask:0xf bound_ctrl:1
```

**只改 B 时，45 处中有 29 处合并。** 其余 16 处仍是 DPP 搬运，受打包加法限制。先做 U 再做 B，45 处全部合并。另外，两组实验中普通 VGPR 间复制均减少 45 条。于是 B 对 base 每 wave 少 74 条 VALU，UB 对 U 少 90 条。

### X · 为什么能省掉一次 8-lane 重排

原来第一轮想拿到 `lane XOR 4` 的值。硬件先在 8 个 lane 内镜像（XOR 7，控制码 321），再把四元组反转（XOR 3，控制码 27），两次合起来得到 XOR 4。第二、三轮分别交换 XOR 2 和 XOR 1。

```text
目标 lane      0 1 2 3 4 5 6 7
原第一轮来源   4 5 6 7 0 1 2 3    XOR 7 再 XOR 3
新第一轮来源   7 6 5 4 3 2 1 0    只做 XOR 7

跟踪新树的 lane 0
第一轮  (0+7)
第二轮  (0+7) + (2+5)
第三轮 [(0+7) + (2+5)] + [(1+6) + (3+4)]
```

图中的数字代表 lane 编号。XOR 7、2、1 的所有子集异或结果恰好覆盖 0 到 7，所以每个 lane 仍收齐八份部分和。**浮点加法顺序变了**，需要接受数值误差并单独验证。

```llvm
; base
%760 = tail call i32 @llvm.amdgcn.update.dpp.i32(i32 poison, i32 %759, i32 321, i32 15, i32 15, i1 true)
%761 = tail call i32 @llvm.amdgcn.update.dpp.i32(i32 poison, i32 %760, i32 27, i32 15, i32 15, i1 true)
; X 保留 %760，将第二行替换为恒等操作，维持 LLVM 数字 SSA 编号
%761 = or i32 %760, 0
```

**为什么静态改了 104 对，ATT 却少了 128 次重排？** 回放循环按 3 展开，主循环和余数路径有 32 个静态位置。本例实际回放 7 次，每次 8 个位置。其余两段走固定路径。

| State 归约位置 | LLIR 静态位置 | 每 wave 动态执行 |
|---|---:|---:|
| [回放已接受草稿](kda_decode_mtp_gluon_kernels.py#L1084) 的 `_step_half` | 32 | 7 × 8 = 56 |
| [bonus 更新和读出](kda_decode_mtp_gluon_kernels.py#L329) | 8 + 8 | 16 |
| [两个 V 半区的草稿读出](kda_decode_mtp_gluon_kernels.py#L1412) | 28 + 28 | 56 |
| 合计 | **104** | **128** |

`sites.py` 沿 LLIR 的 `inlinedAt` 链回溯源码。广播的 45 处里有 28 处落在[草稿间点积](kda_decode_mtp_gluon_kernels.py#L1401)，16 处在 [Q/K 归一化](kda_decode_mtp_gluon_kernels.py#L498)，另 1 处的调试位置指向[草稿循环初始化](kda_decode_mtp_gluon_kernels.py#L1289)。调试行号可能随优化移动。

### U · 为什么拆掉打包加法反而更快

gfx950 的 `v_pk_add_f32` 一条能做两次 FP32 加法，但不能直接带 DPP 取数。若两份输入各需跨 lane 搬运，就可能出现“两条搬运 + 一条打包加法”。拆成标量后，后端有机会生成两条 `v_add_f32_dpp`，每条同时完成取数和加法。

[rewrite.py](rewrite.py) 仅拆 181 个输入可追溯到 DPP 的 `fadd <2 x float>`，保留浮点标志，再把结果拼回原向量。组合版本先做 U，确保各版本根据同一份输入图选择拆包位置。

## 3. ATT 实际执行了什么

每个版本用 rocprofv3 单独采集一次，选择匹配内核的第 10 次派发、目标 CU 1、SE mask `0x1`。解析 128 个完整 wave（UX 为 130 个）。下表把所有解码事件按指令名累计，再除以该版本 wave 数。VALU 按 `v_` 前缀统计，复制只统计 `v_mov_b32_e32 vN, vM`。总数使用解码器事件口径，包含其记录的 barrier 事件。

| 版本 | 总事件 | VALU | DPP mov | DPP add | packed add | VGPR 复制 | s_nop | s_waitcnt |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| base | 6411 | 4510 | 534 | 264 | 453 | 359 | 376 | 151 |
| B | 6340 | 4436 | 505 | 293 | 453 | 314 | 379 | 151 |
| X | 6221 | 4380 | 406 | 264 | 453 | 357 | 314 | 153 |
| BX | 6151 | 4306 | 377 | 293 | 453 | 312 | 318 | 153 |
| U | 6099 | 4307 | 208 | 590 | 257 | 278 | 271 | 147 |
| UB | 6020 | 4217 | 163 | 635 | 257 | 233 | 282 | 147 |
| UX | 5972 | 4179 | 80 | 590 | 257 | 278 | 272 | 147 |
| UBX | 5891 | 4089 | 35 | 635 | 257 | 233 | 281 | 147 |

- **base → U**。DPP mov 减少 326，DPP add 增加 326，packed add 减少 196。普通标量加法增加 82，VGPR 复制减少 81，packed FMA 减少 8。合计少 203 条 VALU。
- **base → X**。四元组反转从 128 变为 0。镜像操作还在，64 次并进 DPP add，64 次仍用搬运。DPP mov 减少 128，普通复制减少 2，`s_nop` 减少 62。**U → UX** 时 128 次镜像都已能并进加法，DPP mov 同样减少 128，但 `s_nop` 多 1。两组的时间收益因此不能按固定的每条指令成本换算。
- **U → UBX**。逐 wave 少 173 条 DPP mov、45 条普通复制，DPP add 增加 45，同时普通加法减少 45。净减少 **218 条 VALU**，`s_nop` 多 10，总事件少 208。VGPR 均为 216，SGPR 均为 100，编译器报告的 occupancy 均为 2，未观察到溢出。没有寄存器占用档位变化。
- **base → UBX**。DPP mov 从 534 降至 35，VALU 减少 421（9.33%）。采样 wave 的跨度中位数从 51,544 降至 47,568 cycles。ATT 用于解释动态指令和调度变化，耗时来自关闭 ATT 的独立计时。

## 4. 实验条件与数值检查

- 单张 gfx950（256 CU，wave64），ROCm 7.2.4、PyTorch `2.10.0+rocm7.2.4.git3d3aa833`、Triton 3.8.0、Python 3.12。设备由容器单独挂载。输入 BF16，State FP32。使用原始 Gluon 启动参数，未修改生产入口。
- [bench.py](bench.py) 在 Gluon 进入 `HIPBackend.make_amdgcn` 时拿到 LLIR 和选项。原版使用原编译产物，其他版本只改这份 LLIR，使用相同选项编译和装载，然后切换缓存 kernel 的函数指针。各版本的完整 LLIR、汇编与 HSACO 均可本地生成。指令主体指纹和匹配数量均受检查，避免对其他形状盲改。
- 两个独立进程各测 8 轮，轮内以平衡顺序测齐 8 个版本，每个版本在每个顺序位置出现一次。轮换 42 套输入，每次切换前还原所有可写池和输出，预热 2 次。每轮每版使用 PyTorch profiler 记录 101 次调用，丢弃第一次，再用 1.5×IQR 过滤异常值，取剩余 GPU 时间均值。首轮、复测和 ATT 的对应 HSACO 按 SHA-256 校验一致。
- [PyTorch 参考](kda_decode_recurrent_torch.py) 对照 3 个种子（0、1、2），每版用相同初值独立执行一次。24 组均满足每项最大绝对误差小于 `0.02`。下表取全部版本和种子的最大值。

| 对照参考的检查项 | 最大绝对误差 |
|---|---:|
| output | 0.0078125 |
| recurrent State | 3.5763e−7 |
| cs_q、cs_k、cs_v、conv_spec_cache_qk、conv_spec_cache_v | 0 |
| kg_cache | 0.001953125 |
| v_cache | 0.0078125 |
| beta_cache | 0.000244141 |

直接对比原版，X 的输出最大差 0.00390625，State 最大差 5.96e−8。UBX 分别为 0.0078125 和 1.79e−7。这里验证的是固定形状、全接受、随机输入的单次执行，尚未覆盖长序列误差累积、混合接受数、短 prefill 或其他硬件。

## 5. 如何复现

在本目录运行。只核算已提交的数字时，用 Python 标准库即可。

```bash
python3 summary.py --extra results/first_run.csv
```

重新做实验需要上述 Gluon 环境、空闲的 gfx950 和足够显存。建议选定单卡。`run/` 和 `traces/` 都是本地生成目录。

```bash
export HIP_VISIBLE_DEVICES=0
python3 bench.py --rounds 8 --output run
python3 sites.py run/base.llir

# 也可以只生成一个版本的手改 LLIR，逐行查看与原版的差异
python3 rewrite.py run/base.llir UBX run/replay.llir
cmp run/replay.llir run/UBX.llir
diff -u run/base.llir run/B.llir | head -60
```

采集需要 rocprofv3 和包含 `librocprof-trace-decoder.so` 的目录。下面写入新的结果目录，保留仓库中的原始结果。

```bash
export ATT_LIBRARY_PATH=/path/to/trace-decoder/lib
bash capture.sh
python3 analyze.py --bench run --traces traces --results run/report
python3 summary.py run/report

# 可选复测，同一目录下保留独立结果
python3 bench.py --rounds 8 --output run2
python3 analyze.py --bench run2 --traces traces --results run2/report
python3 summary.py run2/report --extra run/report/timing.csv
```

`capture.sh` 默认采全部版本，单测可指定 `ATT_DIR=trace_x bash capture.sh X`。完整分析需要八份 trace。`analyze.py` 会拒绝与计时二进制不一致的采集。建议在同一路径和镜像下编译与采集，调试路径也可能影响哈希。若编译器生成的 IR 指纹变化，先核查 lane 63 的使用链、8-lane 归约结构和打包加法来源，再决定是否适配新版本。
