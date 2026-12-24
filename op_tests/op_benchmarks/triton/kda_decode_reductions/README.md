# KDA Decode · LLIR 归约优化

在 gbt350 上，B=256，三项 LLIR 改动合用（UBX）时，**MTP=0 耗时降低 0.54%，MTP=3 降低 3.20%，MTP=7 降低 4.57%**。MTP=0 单独做拆包有小幅收益，单独改行广播或 8-lane 归约没有稳定提速。

## 1. 测试环境

| 项目 | 配置 |
|---|---|
| 设备 | 单卡 AMD gfx950，256 CU，wave64，未锁频 |
| 软件 | ROCm 7.2.4，PyTorch 2.10.0，ROCm Triton 3.9.0（`24d5394c`），Python 3.12 |
| 形状 | B=256，H=HV=64，K=64，V=128。输入 BF16，State FP32，启用输出归一化 |
| 输入 | MTP=N 时，接受上轮全部 N 个草稿，本轮处理 1 个 bonus 和 N 个新草稿。N 取 0、3 或 7 |
| 计时 | 每个长度独立编译，由同一份 LLVM IR（LLIR）生成 8 个版本。两次独立运行，MTP=0 每次 16 轮，MTP=3、7 每次 8 轮，合并后取中位数 |

## 2. 耗时和有效带宽

**U** 拆开打包加法，**B** 合并行广播，**X** 调整 8 个 lane 的求和顺序。表中降幅均相对同一 MTP 下的原版。只计 GPU kernel 时间。

### MTP=0 · 每个请求只处理一个 token

`base → UBX` 从 224.709 降到 **223.488 µs**，省 **1.221 µs**。两次独立测试分别省 1.741 和 0.632 µs。下表最后三列是 ATT 记录的每个 wave 平均执行条数。

| 版本 | 耗时 µs | 有效 GB/s | 耗时降低 | 快于原版 | DPP mov | DPP add | VALU |
|---|---:|---:|---:|---:|---:|---:|---:|
| base | 224.709 | 5385.15 | — | — | 67 | 11 | 656 |
| U | 223.914 | 5404.25 | 0.35% | 24/32 | 20 | 58 | 621 |
| B | 224.851 | 5381.75 | −0.06% | 16/32 | 67 | 11 | 654 |
| X | 224.746 | 5384.25 | −0.02% | 18/32 | 51 | 11 | 640 |
| BX | 224.569 | 5388.49 | 0.06% | 23/32 | 51 | 11 | 638 |
| UB | 223.930 | 5403.87 | 0.35% | 23/32 | 18 | 60 | 617 |
| UX | 223.583 | 5412.27 | 0.50% | 25/32 | 4 | 58 | 605 |
| **UBX** | **223.488** | **5414.56** | **0.54%** | **27/32** | **2** | **60** | **601** |

- **单做 U 省 0.79 µs**。拆包后，47 次跨 lane 取数合进了加法，打包加法从 132 条减到 103 条，合计少 35 条 VALU。
- **单做 B 只省 2 条寄存器复制**。实际执行的两次行广播来自 Q 和 K 的平方和，仍要先搬数。拆包后两次广播都能合进加法，但 `U → UB` 只在 15/32 轮更快，中位数慢了 0.016 µs。
- **单做 X 少了 16 次四元反转**。State 更新和读出各做 8 次归约，其中 8 次镜像仍需要先搬数。拆包后 16 次镜像都能合进加法，`U → UX` 省 0.332 µs（0.15%），18/32 轮更快。

B 和 X 单独测试时，第一组都快于原版，第二组都慢于原版。两项一起叠加到 U 上，`U → UBX` 再省 0.426 µs（0.19%），22/32 轮更快。各项收益按未取整的中位数计算。

[首轮计时](results/mtp0/first_run.csv) · [复测计时](results/mtp0/timing.csv) · [ATT 汇总](results/mtp0/att.csv) · [逐条指令统计](results/mtp0/opcodes.csv)

### MTP=3 和 MTP=7

| 版本 | MTP=3 µs | GB/s | 耗时降低 | MTP=7 µs | GB/s | 耗时降低 |
|---|---:|---:|---:|---:|---:|---:|
| base | 359.661 | 3802.67 | — | 574.975 | 2744.09 | — |
| B | 358.689 | 3812.98 | 0.27% | 572.064 | 2758.05 | 0.51% |
| X | 358.700 | 3812.85 | 0.27% | 566.280 | 2786.22 | 1.51% |
| BX | 357.073 | 3830.23 | 0.72% | 564.350 | 2795.75 | 1.85% |
| U | 353.108 | 3873.24 | 1.82% | 555.297 | 2841.33 | 3.42% |
| UB | 352.135 | 3883.94 | 2.09% | 552.359 | 2856.44 | 3.93% |
| UX | 348.668 | 3922.56 | 3.06% | 552.699 | 2854.68 | 3.87% |
| **UBX** | **348.164** | **3928.23** | **3.20%** | **548.702** | **2875.47** | **4.57%** |

- **MTP=3** 的主要收益来自 U 和 X。先做 U 省 6.55 µs，再做 X 省 4.44 µs。最后加 B 只省 0.50 µs，16 轮里有 10 轮更快。
- **MTP=7** 单做 U 省 19.68 µs。再加 B 和 X 省 6.60 µs，16 轮里有 15 轮更快。

### ATT 里少了哪些指令

下表比较 base → UBX。每一列都按单个 wave 的实际执行次数统计。

| MTP | DPP 搬运 | 带 DPP 的加法 | 打包加法 | VALU 合计 | 少执行的 VALU |
|---|---:|---:|---:|---:|---:|
| 0 | 67 → 2 | 11 → 60 | 132 → 103 | 656 → 601 | 55 |
| 3 | 280 → 9 | 74 → 281 | 544 → 424 | 2468.5 → 2247.5 | 221 |
| 7 | 573 → 16 | 225 → 654 | 1092 → 852 | 5123.5 → 4641.5 | 482 |

MTP 从 7 降到 3、再到 0，草稿间的点积从 28 次降到 6 次、0 次。每个 wave 执行的行广播从 45 次降到 15 次、2 次，8-lane 归约从 128 次降到 64 次、16 次。三组都要读写同样大小的 State。MTP=0 时，UBX 让 VALU 减少了 8.38%，整个内核的耗时只降低 0.54%。

[查看 MTP=3 的计时和 ATT](results/mtp3) · [查看 MTP=7 的首轮](results/first_run.csv) · [复测](results/timing.csv) · [MTP=7 的 ATT](results/att.csv)

<details>
<summary>计时方法、带宽公式与正确性</summary>

[MTP=0 的输入](inputs.py#L19) 每行 `fresh=1`、`accepted=0`。[接口](kda_decode_mtp_gluon.py#L12) 用 `num_spec=1` 预留一个槽位。运行时跳过旧草稿回放和新草稿计算，带宽也按 0 个草稿计算。

轮换输入集，MTP=0 用 58 套，MTP=3 用 50 套，MTP=7 用 42 套。切换版本时还原可写池和输出，预热 2 次。每轮用 PyTorch profiler 记录 101 次，去掉第一次，按 1.5×IQR 过滤异常值后取均值。ATT 单独用 rocprofv3 采第 10 次派发（CU 1，SE mask `0x1`），与计时版本逐一核对 HSACO 的 SHA-256。

有效带宽按[逻辑字节数](summary.py)计算，不能直接当作 HBM 实测流量。固定项包括 State 读写、卷积权重和历史读写。MTP=N 时，每次调用的字节数为

```text
bytes = 256 × (4,194,304 + 262,144 + 196,608 + (N + 1) × 73,856 + 2 × N × 65,664)
GB/s  = bytes / (耗时 µs × 1,000)
```

MTP=0 每次 1,210,089,472 B，UBX 有效带宽提升 0.55%。MTP=3 每次 1,367,670,784 B，提升 3.30%。MTP=7 每次 1,577,779,200 B，提升 4.79%。

每个长度的 8 版均用种子 0、1、2 与 [PyTorch 参考实现](kda_decode_recurrent_torch.py) 对照，输出、State、卷积历史和草稿缓存的最大绝对误差均小于 0.02。MTP=0 最大输出误差为 0.0078125，State 为 4.77×10⁻⁷。MTP=3、7 最大输出误差均为 0.015625。只验证上述输入的单次调用。[MTP=0 误差](results/mtp0/check.json) · [MTP=3 误差](results/mtp3/check.json) · [MTP=7 误差](results/check.json)

</details>

## 3. 三处 LLIR 改动

一个 wave 有 64 个 lane。DPP 让一个 lane 做加法时直接从另一个 lane 取数。下面用 MTP=7 的编译结果说明它省了哪些搬运。图中数字方便手算，展开可看实际 LLIR 和汇编差异。LLIR 省略 `!dbg`，汇编只保留相关指令。

### 3.1 拆开打包加法（U）

lane 63 有 `[1, 2]`，要加上 lane 31 的 `[10, 20]`。`%2329 = fadd <2 x float> %2328, %2322` 中，`%2322` 是本地小计，`%2328` 由两次 DPP 取回的 `%2324` 和 `%2326` 组成。

gfx950 的打包加法 `v_pk_add_f32` 用不了 DPP，要先用两条指令搬数。把 `%2329` 拆成两条 FP32 加法，每条直接取一个数，分别算出 11 和 22。**两条搬运加一条打包加法，变成两条带取数的加法。**

![lane 31 的两项经 DPP 得到 %2324 和 %2326，组装为 %2328，再加上 lane 63 本地的 %2322 得到 %2329](figures/dpp-unpack.svg)

<details>
<summary>base → U 的汇编和 LLIR</summary>

```diff
- v_mov_b32_dpp v98, v92 row_bcast:31 row_mask:0xf bank_mask:0xf bound_ctrl:1
- v_mov_b32_dpp v99, v93 row_bcast:31 row_mask:0xf bank_mask:0xf bound_ctrl:1
- v_pk_add_f32 v[92:93], v[98:99], v[92:93]
+ v_add_f32_dpp v93, v93, v93 row_bcast:31 row_mask:0xf bank_mask:0xf bound_ctrl:1
+ v_add_f32_dpp v92, v92, v92 row_bcast:31 row_mask:0xf bank_mask:0xf bound_ctrl:1
```

最后一行的两个输入都写成 `v92`，但只有第一个输入走广播。对 lane 63 来说，这行算的是 `v92[31] + v92[63]`。

控制码 `323` 对应 `row_bcast:31`。两次广播保留，改动从消费它们的 `%2329` 开始。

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

</details>

### 3.2 合并行广播（B）

64 个 lane 分成 4 行，每行先算自己的小计。假设 4 个小计为 4、6、0.25、0.75。

1. lane 31 从 lane 15 取 4，得到 `4 + 6 = 10`。lane 63 从 lane 47 取 0.25，得到 `0.25 + 0.75 = 1`。
2. lane 63 再从 lane 31 取 10，得到 `10 + 1 = 11`。内核只读 lane 63 的结果。

原来第一轮先复制小计，再只更新第 1、3 行。第 0、2 行送出小计后，它们自己的加法结果没人读。把 `row_mask` 从 `0xa` 放宽到 `0xf`，就可以直接广播并相加，省下复制和搬运。**只有确认后续不使用第 0、2 行的结果，才能这样改。**

![四行小计先在 lane 31、63 合并，再由 lane 63 算出两项总和 11 和 22](figures/row-broadcast.svg)

<details>
<summary>U → UB 的汇编和 LLIR</summary>

```diff
- v_mov_b32_e32 v95, v93
- v_mov_b32_dpp v95, v95 row_bcast:15 row_mask:0xa bank_mask:0xf bound_ctrl:1
- v_add_f32_e32 v93, v95, v93
+ v_add_f32_dpp v93, v93, v93 row_bcast:15 row_mask:0xf bank_mask:0xf bound_ctrl:1
  v_add_f32_dpp v93, v93, v93 row_bcast:31 row_mask:0xf bank_mask:0xf bound_ctrl:1
  v_readlane_b32 s1, v93, 63
```

第一轮每个分量从 3 条指令减到 1 条。第二轮的 `row_bcast:31` 和最后读 lane 63 的 `v_readlane_b32` 都没变。

`%2317` 的第一个参数是未更新行要保留的旧值，第二个是广播源。现在允许四行都更新，用 `poison` 替代旧值，广播源保持不变。

```diff
  %2316 = extractelement <2 x float> %2315, i64 0
- %2317 = tail call float @llvm.amdgcn.update.dpp.f32(float %2316, float %2316, i32 322, i32 10, i32 15, i1 true)
+ %2317 = tail call float @llvm.amdgcn.update.dpp.f32(float poison, float %2316, i32 322, i32 15, i32 15, i1 true)
  %2318 = extractelement <2 x float> %2315, i64 1
- %2319 = tail call float @llvm.amdgcn.update.dpp.f32(float %2318, float %2318, i32 322, i32 10, i32 15, i1 true)
+ %2319 = tail call float @llvm.amdgcn.update.dpp.f32(float poison, float %2318, i32 322, i32 15, i32 15, i1 true)
```

</details>

### 3.3 8 个 lane 求和，第一轮首尾配对（X）

8 个 lane 的小计为 `[1, 2, 4, 8, 16, 32, 64, 128]`。跟踪 lane 0 的第一轮加法。

- **U** 先镜像 8 个数，把 lane 4 的 16 搬到 lane 3 的 `v38`。加法再按四元反转从 lane 3 取 16，算出 `1 + 16 = 17`。
- **UX** 直接在加法里做镜像，从 lane 7 取 128，算出 `1 + 128 = 129`，省掉写 `v38` 的搬运。

![左边 U 先将 L4 的 16 镜像到 v38 的 L3，L0 反转取数并加到 17。右边 UX 直接读 L7 的 128 加到 129。两边再按 XOR 2 和 XOR 1 求和，均得 255。](figures/eight-lane.svg)

后两轮仍按 XOR 2、XOR 1 取数。UX 的 lane 0 先算 `129 + 36 = 165`，再算 `165 + 90 = 255`。两条路径都覆盖 8 个输入，浮点加法顺序改变可能带来舍入差异。

<details>
<summary>U → UX 的汇编、LLIR，以及单独做 X 时还要搬哪些数</summary>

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

单独做 X，遇到打包加法仍得先把两个数分别搬进 `v94` 和 `v95`。MTP=7 每个 wave 有 128 次镜像，其中 64 次仍用 MOV。先拆包再做 X，128 次都能合进加法。

![单独启用 X 时，每个 wave 有 64 次镜像直接合进 ADD，另 64 次保留 MOV。示例中的两条 MOV 分别写入 v94 和 v95，供一条打包加法使用。](figures/eight-lane-x.svg)

```asm
v_mov_b32_dpp v94, v90 row_half_mirror row_mask:0xf bank_mask:0xf bound_ctrl:1
v_mov_b32_dpp v95, v91 row_half_mirror row_mask:0xf bank_mask:0xf bound_ctrl:1
v_pk_add_f32 v[90:91], v[90:91], v[94:95]
```

</details>

<details>
<summary>复算表格、重新编译和采集 ATT</summary>

在本目录复算三组结果只需 Python 标准库。

```bash
python3 summary.py results/mtp0 --extra results/mtp0/first_run.csv
python3 summary.py results/mtp3 --extra results/mtp3/first_run.csv
python3 summary.py results --extra results/first_run.csv
```

在第 1 节的环境运行下列命令。`N` 取 0、3 或 7，重复采集需换用空目录。

```bash
export HIP_VISIBLE_DEVICES=0
export ATT_LIBRARY_PATH=/path/to/trace-decoder/lib
N=0
rounds=8
if [ "$N" -eq 0 ]; then rounds=16; fi
D="run/mtp$N"
for pass in first second; do
    python3 bench.py --mtp "$N" --rounds "$rounds" --output "$D/$pass"
done
MTP="$N" ATT_DIR="$D/traces" bash capture.sh
for pass in first second; do
    python3 analyze.py --bench "$D/$pass" --traces "$D/traces" --results "$D/$pass/report"
done
python3 summary.py "$D/second/report" --extra "$D/first/report/timing.csv"
python3 sites.py "$D/first/base.llir"
diff -u "$D/first/base.llir" "$D/first/UBX.llir"
```

[改写脚本](rewrite.py) 按原始 LLIR 的指令指纹核对改写位置。U、B、X 的静态改写数在 MTP=0 下为 93、5、56，在 MTP=3 下为 131、15、72，在 MTP=7 下为 205、45、104。以 MTP=0 的 X 为例，56 处里有 32 处在回放循环、8 处在草稿读出分支，实际只执行了其余 16 处。

</details>
