# SPDX-License-Identifier: MIT
"""Generate grouped LDS stores and loads in the two independent triples in mix7."""
from textwrap import indent

# The state staging allocations are unchanged. Each pair reserves 2 * PLM floats.
# Use a power-of-two allocation and leave D1 on the single-draft helper.
CAPACITY = {"mix7": 256, "pair2": 512, "group3": 1024, "late3": 1024,
            "wave3": 1024, "wavegate": 1024, "guard3": 1024}


def group_land(source, tag):
    if tag == "mix7":
        return source
    width = 2 if tag == "pair2" else 3
    if tag not in CAPACITY:
        raise ValueError(tag)
    code = source
    for start in (1, 4):
        drafts = range(start, start + width)
        # All q/e values for a triple have been computed by this point.
        # The original per-row output and gate predicates stay in place.
        prefix = []
        for slot, i in enumerate(drafts):
            prefix.extend([
                f"feat_stage.slice({2 * slot} * PLM, V, 0).store(e{i})",
                f"feat_stage.slice({2 * slot + 1} * PLM, K, 0).store(q{i})",
            ])
        prefix.append("gl.barrier()")
        for slot, i in enumerate(drafts):
            padding = " " * (16 if slot == 0 else 20)
            pos = code.index(f"\n{padding}q = q{i}\n") + 1
            end = code.index(f"\n{padding}if VSPLIT:", pos)
            original = code[pos:end]
            if original.count("_fold_land(") != 1:
                raise ValueError("Unexpected fold implementation")
            q = f"feat_stage.slice({2 * slot + 1} * PLM, K, 0).load(KSU)"
            e = f"feat_stage.slice({2 * slot} * PLM, V, 0).load(VS)"
            if tag == "late3":
                load = f"q_s = {q}\ne_s = {e}"
            else:
                prefix.extend([f"land_q{i} = {q}", f"land_e{i} = {e}"])
                load = f"q_s, e_s = land_q{i}, land_e{i}"
            code = code[:pos] + indent(load, padding) + code[end:]
        anchor = "\n                q_s = feat_stage." if tag == "late3" else f"\n                q_s, e_s = land_q{start},"
        pos = code.index(anchor, code.index(f"\n                q{start} = fold_q[{start}]")) + 1
        code = code[:pos] + indent("\n".join(prefix), " " * 16) + "\n" + code[pos:]
    if tag == "guard3":
        return guard_short_groups(source, batch_norm(code, early=False))
    if tag in ("wave3", "wavegate"):
        return batch_norm(code, early=tag == "wavegate")
    return code

# Keep the three RMS sums separate and exchange all six partials at one barrier.
NORM_HELPERS = """
@gluon.jit
def _wave_sums(stage, a, b, c):
    # Two waves own 64 elements each. Six partial sums share a barrier.
    # Slots 0..767 hold the three q/e pairs. These offsets are in FP32 elements.
    pair: gl.constexpr = gl.BlockedLayout([2], [64], [2], [0])
    pa = gl.sum(gl.reshape(a * a, [2, 64]), axis=1)
    pb = gl.sum(gl.reshape(b * b, [2, 64]), axis=1)
    pc = gl.sum(gl.reshape(c * c, [2, 64]), axis=1)
    stage.slice(768, 2, 0).store(pa)
    stage.slice(770, 2, 0).store(pb)
    stage.slice(772, 2, 0).store(pc)
    gl.barrier()
    sa = gl.sum(stage.slice(768, 2, 0).load(pair), axis=0)
    sb = gl.sum(stage.slice(770, 2, 0).load(pair), axis=0)
    sc = gl.sum(stage.slice(772, 2, 0).load(pair), axis=0)
    return sa, sb, sc


@gluon.jit
def _fold_y(states, q, e, out_ptr, V: gl.constexpr, VS: gl.constexpr):
    a = _sum8(states[0] * q[None, :])
    b = _sum8(states[1] * q[None, :])
    raw = _vjoin(a, b, V, VS) + e
    return raw.to(out_ptr.dtype.element_ty).to(gl.float32)


@gluon.jit
def _write_norm(y, ss, gate, w, out_ptr, tok, out_tok, head, offs_vs,
                eps, V: gl.constexpr, HAS_W: gl.constexpr, BUF: gl.constexpr,
                FASTSIG: gl.constexpr):
    y = y * gl.rsqrt(ss / V + eps)
    if HAS_W:
        y = y * w
    out = (y * _sigmoid(gate, FASTSIG)).to(out_ptr.dtype.element_ty)
    _st(out_ptr + tok * out_tok + head * V, offs_vs, out, BUF)


"""


def batch_norm(source, early=True):
    anchor = "@gluon.jit\ndef _kda_mtp_gluon_kernel("
    if source.count(anchor) != 1:
        raise ValueError("Expected one decode kernel")
    code = source.replace(anchor, NORM_HELPERS + anchor)
    for start in (1, 4):
        first = code.index(f"\n                q_s, e_s = land_q{start},") + 1
        marker = "\n            if 5 < fresh:" if start == 1 else "\n        else:"
        last = code.index(marker, first)
        lines = ["gate0 = og_pre"]
        for j in (1, 2):
            # Clamp speculative reads on a short final group. Writes are guarded.
            lines.append(f"gate{j} = _load_out_gate(og_ptr, gl.minimum(lo + {start+j+1}, hi - 1), "
                         "og_tok, head, offs_vs, V, VS, HAS_ONORM, HOIST, BUF)")
        for j in range(3):
            t = start + j
            lines.append(f"y{j} = _fold_y(states, land_q{t}, land_e{t}, out_ptr, V, VS)")
        lines.append("ss0, ss1, ss2 = _wave_sums(feat_stage, y0, y1, y2)")
        for j in range(3):
            tok = start + j + 1
            if j:
                lines.append(f"if {tok} < fresh:")
            pad = "    " if j else ""
            lines.append(pad + f"_write_norm(y{j}, ss{j}, gate{j}, onorm_w, out_ptr, lo + {tok}, "
                         "out_tok, head, offs_vs, eps, V, HAS_W, BUF, FASTSIG)")
        pos = first
        if early:
            pos = code.rindex("\n                q" + str(start) + " = fold_q[", 0, first) + 1
            pre = indent("\n".join(lines[:3]), " " * 16) + "\n"
            block = pre + code[pos:first]
            lines = lines[3:]
        else:
            block = ""
        code = code[:pos] + block + indent("\n".join(lines), " " * 16) + code[last:]
    return code


def guard_short_groups(source, grouped):
    """Use the old per-output code on a group with only one or two valid drafts."""
    for first in (1, 4):
        anchor = f"\n                q{first} = fold_q[{first}]"
        start = grouped.index("\n                feat_stage.slice(0 * PLM", grouped.index(anchor)) + 1
        stop = "\n            if 5 < fresh:" if first == 1 else "\n        else:"
        end = grouped.index(stop, start)
        begin = source.index(f"\n                q = q{first}\n", source.index(anchor)) + 1
        last = source.index(f"\n                if {first+3} < fresh:", begin)
        fast = indent(grouped[start:end], "    ")
        tail = indent(source[begin:last], "    ")
        grouped = (grouped[:start] + f"                if {first+3} < fresh:\n"
                   + fast + "\n                else:\n" + tail + grouped[end:])
    return grouped
