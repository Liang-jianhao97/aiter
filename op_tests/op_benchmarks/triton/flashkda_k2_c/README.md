# FlashKDA K2_C 的 Copy304 优化

K2_C 是 FlashKDA 在 prefill 里跑的最后一个 kernel。Copy304 只改它的主循环，把 kr、inv 两条取数提前到圈首。在 MI350X 上，`B=1, T=8192, H=64` 时：

| | 原版（µs） | Copy304（µs） | 快了 |
| --- | ---: | ---: | ---: |
| K2_C 单独跑 | 202.62 | 181.33 | 10.5% |
| 整个 FlashKDA 前向 | 503.68 | 482.69 | 4.2% |

输出逐位相同。

快的原因在 barrier。AITER 现在用的 Triton，给主循环的每一圈多加了 3 个 `s_barrier`，其中两个很费时间。kr、inv 一提前，这两个当中一个没有了，另一个到了合适的位置。

- [复现环境和命令](#复现环境和命令)
- [1. K2_C 做什么，带宽怎样算](#1-k2_c-做什么带宽怎样算)
- [2. Copy304 为什么快](#2-copy304-为什么快)
- [3. 代码怎么改](#3-代码怎么改)

## 复现环境和命令

只用 [ROCm/aiter](https://github.com/ROCm/aiter) 自己的代码就能复现，不需要本仓库。

| 项目 | 版本 |
| --- | --- |
| GPU | AMD Instinct MI350X（`gfx950`，256 CU），单卡，未锁频 |
| Docker 镜像 | `rocm/pytorch:rocm7.2.4_ubuntu24.04_py3.12_pytorch_release_2.10.0` |
| PyTorch | `2.10.0+rocm7.2.4.git3d3aa833`，Python 3.12.3 |
| Triton / Gluon | `3.9.0+amd.rocm7.2.0.git24d5394c`，用 AITER 自带的脚本安装 |
| AITER | main，[`92adfea`](https://github.com/ROCm/aiter/tree/92adfea6859035a1573f83e042eb65f7b924729f)（2026-12-30） |

先起一个容器，装好 AITER 和 Triton：

```bash
docker run -it --rm --device /dev/kfd --device /dev/dri --ipc host \
  rocm/pytorch:rocm7.2.4_ubuntu24.04_py3.12_pytorch_release_2.10.0 bash

git clone https://github.com/ROCm/aiter.git && cd aiter
git checkout 92adfea6859035a1573f83e042eb65f7b924729f
bash .github/scripts/install_triton.sh
```

AITER 自带的 `bench_flash_kda.py` 会跑整个前向，用 `rocprofv3` 看里面每个 kernel 的时间：

```bash
export ROCR_VISIBLE_DEVICES=0   # 换成一张空闲的卡
run() {
  rocprofv3 --kernel-trace --summary -u usec -d /tmp/prof -- \
    python op_tests/op_benchmarks/triton/bench_flash_kda.py --shape 1 8192 64 128 128 \
    2>&1 | grep '| k[12]_' | tr -s ' ' | cut -d '|' -f 2,4,6
}
run   # 原版
```

打印的三列是 kernel 名、调用次数、平均时间（µs，`1.957e+02` 就是 195.7）。再改成 Copy304，重跑一次：

```bash
sed -i '1209s/True, 1)/True, 3)/; 1227,1228d' \
  aiter/ops/triton/_gluon_kernels/gfx950/kimi_delta_attn/flash_kda_k2.py
git diff   # 应该和第 3 节的改动一样
run   # Copy304
```

看 `k2_c_gluon` 那一行：

| | 原版（µs） | Copy304（µs） | 快了 |
| --- | ---: | ---: | ---: |
| `k2_c_gluon` | 195.7 | 167.8 | 14% |

这是 K2_C 在整个前向里的时间，它前面还有 K1 和 K2_AB，所以和开头表里单独跑的数不一样。`k1_prepare_gluon` 那一行会慢 6 到 14 µs，原因没有查，所以整个前向省不到 28 µs，以开头表里的 21 µs 为准。

开头和后面几节的数是在 [`939889a`](https://github.com/ROCm/aiter/tree/939889a08180ac4ec351e2ec5709974dd32cce28) 上量的，K2_C 的主循环从那时到现在没有变过。

<details>
<summary>可选：单独测 K2_C，并比对输出</summary>

本目录的 [`bench.py`](./bench.py) 只跑 K2_C 这一个 kernel。它先和原版逐字节比对输出，再让各个版本轮流跑 26 轮，最后打印时间、带宽和主循环一圈的指令顺序。它在临时目录里生成 Copy304，所以先把上面的改动撤掉：

```bash
git checkout -- aiter
git fetch https://github.com/Liang-jianhao97/aiter.git jianlian/flashkda-k2-c
git checkout FETCH_HEAD -- op_tests/op_benchmarks/triton/flashkda_k2_c
AITER_TRITON_ONLY=1 PYTHONPATH=$PWD \
  python op_tests/op_benchmarks/triton/flashkda_k2_c/bench.py
```

在后面加上 `Base Drop3 Move4 Move4_Drop3 Copy304`，就是 [2.2 节](#22-copy304-让其中两个变了)的那张表。

</details>

## 1. K2_C 做什么，带宽怎样算

K1 先整理每个块的输入，K2_AB 再概括每段对历史状态的影响。**一段从序列中间开始时，K2_C 怎样得到它的第一份状态，随后算出每个 token 的输出？**

这里把 8,192 个 token 均分成 4 段，每段有 64 个块，每块 32 个 token。K2_C 在一次启动中安排 256 个扫描 CTA 和 256 个计算 CTA。扫描 CTA 根据前面各段的变换生成起始状态 `h_in`，并设置就绪标志。每个计算 CTA 负责**一个头的一段**。以第 1 段为例，它从第 2,048 号 token 开始，不需要重算第 0 段的输出。

![四段 K2_C 的一个计算 CTA 从扫描结果取得段初状态，每块求出 U、写出 O、更新 S，重复 64 次。](./k2-c-flow.svg)

图中 `S` 对应源码的 `h`。`@` 表示矩阵乘，`⊙` 表示对应元素相乘。每轮先用同一份旧状态算出 U 和 O，最后更新 S。图中按计算依赖排列，实际生成的指令可以交错发射。

<details>
<summary>展开看一次状态更新到底改变了什么</summary>

1. [求修正量 U](https://github.com/ROCm/aiter/blob/939889a08180ac4ec351e2ec5709974dd32cce28/aiter/ops/triton/_gluon_kernels/gfx950/kimi_delta_attn/flash_kda_k2.py#L103-L109)。`kd[32,128] @ S[128,128]` 给出历史状态预测的 32 行向量。用 V 减去预测，再左乘 `inv[32,32]`，得到 `U[32,128]`。这里的 inv 已由 K1 计算。
2. [写出 O](https://github.com/ROCm/aiter/blob/939889a08180ac4ec351e2ec5709974dd32cce28/aiter/ops/triton/_gluon_kernels/gfx950/kimi_delta_attn/flash_kda_k2.py#L120-L133)。历史贡献 `qd @ S` 和块内贡献 `Mqk @ U` 都是 `[32,128]`。Mqk 是含对角线的下三角矩阵，所以第 5 行只用 U 的第 0 到 5 行。
3. [更新状态](https://github.com/ROCm/aiter/blob/939889a08180ac4ec351e2ec5709974dd32cce28/aiter/ops/triton/_gluon_kernels/gfx950/kimi_delta_attn/flash_kda_k2.py#L112-L117)。对任意元素 `S[a,b]`，新值为 `gt[a] × S[a,b] + Σᵢ kr[i,a] × U[i,b]`，其中 i 从 0 到 31。单个 token 的 `kr[i,:]` 和 `U[i,:]` 做外积，得到一张 `128 × 128` 的增量矩阵。把 32 张增量相加就是 `krᵀ @ U`。实现通过矩阵乘完成，无需保存 32 张矩阵。

</details>

### 1.1 只按完整张量计算一次

每头 `8192 ÷ 32 = 256` 个块，64 个头合计 16,384 块。带宽分子只计算跨越 K2_C 边界的数据张量。扫描和计算在同一次启动内交换的 `h_in` 占 16 MiB，不重复计入。分段表、同步标志和 epoch 属于控制信息，计时覆盖它们的访问。

| 方向 | 张量 | 单份形状 | 字节计算 | 合计 B |
| --- | --- | --- | --- | ---: |
| 读 | `kd, kr, qd` | 各 `[16384,32,128]` | 3 × 16384 × 32 × 128 × 2 | 402,653,184 |
| 读 | `inv_mqk` | `[16384,64,32]` | 16384 × 64 × 32 × 2 | 67,108,864 |
| 读 | `gt` | `[16384,128]` | 16384 × 128 × 4 | 8,388,608 |
| 读 | `v_input` | `[1,8192,64,128]` | 8192 × 64 × 128 × 2 | 134,217,728 |
| 读 | `A_seg, b_seg` | 各 `[4,64,128,128]` | 2 × 4 × 64 × 128 × 128 × 2 | 16,777,216 |
| 写 | `out` | `[1,8192,64,128]` | 8192 × 64 × 128 × 2 | 134,217,728 |
| | **每次 K2_C 调用** | | **600 MiB 读 + 128 MiB 写** | **763,363,328** |

`gt` 是 FP32，`inv_mqk` 是 FP16，其余表中张量为 BF16。`728 MiB = 728 × 1024² B = 763.363328 MB`。用十进制 TB/s 时，**有效带宽 = 总字节数 ÷ 耗时（µs）÷ 10⁶**。

| 独立 K2_C | 时间中位数 | 有效带宽 |
| --- | ---: | ---: |
| 上游原版 | 202.62175 µs | 763,363,328 ÷ 202.62175 ÷ 10⁶ = **3.767 TB/s** |
| Copy304+B | 179.97150 µs | 763,363,328 ÷ 179.97150 ÷ 10⁶ = **4.242 TB/s** |
| 换算目标 | 152.67267 µs | **5.000 TB/s**，还需节省 27.30 µs |

## 2. Copy304 为什么快

（1.1 节表里的 Copy304+B，是在 Copy304 上又加了一处小改动，只再快 1 µs 左右，本文不讲。）

### 2.1 原版每圈多了 3 个 barrier

每个计算 CTA 独占一个 CU，8 个 wave 一起算。主循环走 64 圈，一圈算一个块。

从显存取数很慢，所以要提前取：第 `j` 圈算块 `j`，同时把块 `j+2` 的数据取进 LDS。LDS 是 CU 自带的一块快内存，8 个 wave 共用。K2_C 在里面开了 3 个槽轮着用，第 `j` 圈读槽 `j%3`，写槽 `(j+2)%3`。

每个 wave 只取 1/8，用的时候却要完整的一份。所以圈首要有一个 barrier，等 8 个 wave 的数据都进了 LDS，再开始读。一圈只需要这一个。

多出来的 3 个，是 Triton 编译时加的。它按源码的顺序检查 LDS：同一块缓冲刚写过又要读，或者刚读过又要写，中间没有 barrier，就插一个。这里读和写的其实不是同一个槽，但 Triton 证明不了。`j` 要是非常大，`j+2` 会超出 32 位整数，余数就乱了，两个槽可能撞上。K2_C 的 `j` 最多几百，不会有这种事，可它不知道，只好加上。

| barrier | 在哪 | 为什么 |
| --- | --- | --- |
| 第 1 个 | 圈首 | 必需 |
| 第 2 个 | 取 kd 之后，读 kd 之前 | 刚写过 kd，又要读 kd |
| 第 3 个 | 取 kr 和取 inv 之间 | SOLVE 刚读过 inv，又要写 inv |
| 第 4 个 | 取 v 和取 qd 之间 | OUTPUT 刚读过 qd，又要写 qd |

SOLVE、OUTPUT、UPDATE 就是第 1 节图里的 ①、②、③。

### 2.2 Copy304 让其中两个变了

![原版一圈有 4 个 barrier。Copy304 把取 kr、inv 提到圈首，第 3 个 barrier 没有了，第 4 个从 v 后面到了 v 前面。](./barriers.svg)

Copy304 把取 kr、inv 提到圈首，和 gt、kd 一起发。Triton 加的 barrier 跟着变了两处：

1. **第 3 个没有了。** 取 inv 到了圈首，这时还没有人读过 inv。
2. **第 4 个从 v 后面到了 v 前面。** v 是先读后写的，原来有第 3 个 barrier 隔在中间。第 3 个没有了，Triton 就在取 v 之前加。

收益全在这两处。让取数留在原处，只动这两个 barrier，时间也一样：

| 改了什么 | 一圈几个 barrier | K2_C（µs） |
| --- | ---: | ---: |
| 原版 | 4 | 203 |
| 只删第 3 个 barrier | 3 | 194 |
| 只把第 4 个 barrier 挪到 v 前面 | 4 | 192 |
| 上面两样都做 | 3 | 182 |
| Copy304 | 3 | 182 |

### 2.3 这两个 barrier 为什么费时间

**第 3 个让所有的头都慢。** LLVM 又排了一次序，把取 kr、inv 连同中间的 barrier 都放到了 SOLVE 前面。于是 8 个 wave 在开算之前要多等一次，排在这个 barrier 前面的 LDS 读也得先做完。一圈里的第一条矩阵乘，原版到第 1,948 个 cycle 才发出去，Copy304 是第 1,094 个。

**第 4 个让 17 个头掉队。** 8 个 wave 有先有后。原版的 barrier 在取 v 之后，快的 wave 写完自己那份 O，马上去取 v，慢的还在写，写和取就混在了一起。O 写得很碎，一个 wave 一行只写 32 字节，下一行在 16 KB 以外，每一行都要在 L1 里占一格。8 个 wave 一圈写 256 行，L1 一共也只有 256 格，夹在中间的取数只能等。Copy304 的 barrier 在取 v 之前，8 个 wave 都写完了才开始取。

![64 个头各自的主循环时间。原版有 17 个头掉队，最慢的 CU 要 163 µs。Copy304 没有头掉队，最慢的 CU 是 150 µs。](./slow-heads.svg)

图里原版有 17 个头掉队，每个比别的头多花 16.7 µs。kernel 要等最慢的 CU 做完才算结束，整个就跟着慢。换成 Copy304，只多花 6.4 µs，其他的头也快了 4 µs。掉队的总是这几个头，和 O 的地址有关：把 O 往后挪 256 字节，掉队的就换成另一批。

（这张图每次跑之前先歇 30 毫秒，GPU 不降频，所以差距比上面那张表小。）

### 2.4 换一个 Triton 会怎样

同一份 AITER 源码，换几个 Triton 编译：

| Triton | 原版一圈几个 barrier | 原版（µs） | Copy304（µs） |
| --- | ---: | ---: | ---: |
| 3.8.0，AITER 以前用的 | 1 | 185 | 186 |
| 官方 3.9.0 | 1 | 185 | 186 |
| 上游 main（`0df16931`） | 1 | 190 | 191 |
| AMD 3.9.0，AITER 现在用的 | 4 | 203 | 182 |

只有 AITER 现在用的这个会多加 barrier。它带了一条[上游还没有合入的规则](https://github.com/triton-lang/triton/pull/12286)，就是 2.1 节说的，怕 `j+2` 溢出。AITER 在 11 月 23 日[从 3.8.0 升到了它](https://github.com/ROCm/aiter/pull/8266)，K2_C 就从 185 µs 变成了 203 µs。Copy304 主要是把这部分时间拿回来。

别的 Triton 不多加 barrier，Copy304 也就没有收益。

## 3. 代码怎么改

改 [`flash_kda_k2.py`](https://github.com/ROCm/aiter/blob/92adfea6859035a1573f83e042eb65f7b924729f/aiter/ops/triton/_gluon_kernels/gfx950/kimi_delta_attn/flash_kda_k2.py#L1203-L1261) 里 K2_C 的主循环，一共两处：

```diff
diff --git a/aiter/ops/triton/_gluon_kernels/gfx950/kimi_delta_attn/flash_kda_k2.py b/aiter/ops/triton/_gluon_kernels/gfx950/kimi_delta_attn/flash_kda_k2.py
--- a/aiter/ops/triton/_gluon_kernels/gfx950/kimi_delta_attn/flash_kda_k2.py
+++ b/aiter/ops/triton/_gluon_kernels/gfx950/kimi_delta_attn/flash_kda_k2.py
@@ -1207,5 +1207,5 @@ def k2_c_gluon(
             jn = gl.minimum(j + 2, n_chunks - 1)
             nxt = (ws, ring, (j + 2) % 3, ws0 + jn, tok_base + jn * C, offs, tok_end)
-            _issue_chunk(*nxt, 0, H, V, C, True, 1)
+            _issue_chunk(*nxt, 0, H, V, C, True, 3)
 
         t0 = tok_base + j * C
@@ -1225,6 +1225,4 @@ def k2_c_gluon(
         # projection to keep the next state and kr out of registers meanwhile.
         big_u, h_op = _solve_u(h, kd_a, inv_a, b_v, MMA, True)
-        if not NORM:
-            _issue_chunk(*nxt, 0, H, V, C, True, 2)
         qd_a = gl.amd.cdna4.async_copy.load_shared_relaxed(
             s_qd.index(cur), gl.DotOperandLayout(0, MMA, 8)
```

`_issue_chunk` 负责取数，最后一个参数是掩码，说明这次取哪几样：

| 掩码 | 取什么 |
| ---: | --- |
| 1 | gt、kd |
| 2 | kr、inv |
| 4 | v、qd、mqk |
| 8 | 不取数，把前面取的记成一组 |

原版一圈调用三次，依次取 1、2、4。改完是 3、0、4，所以叫 Copy304：第一次把 kr、inv 一起取了，中间那次没有东西可取，直接删掉，最后一次不变，还是 12，也就是 4 加 8。
