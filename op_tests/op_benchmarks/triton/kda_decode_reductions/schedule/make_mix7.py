# SPDX-License-Identifier: MIT
"""Rebuild the previous round's exact mix7 specialization from the both prototype."""
from hashlib import sha256
from pathlib import Path
import re
import sys
from textwrap import dedent, indent

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from source_probe import render_source

MIX7_SHA = "ebcd9540f92c737e491d821173a5842dac4911203ffa3b41fbd0e9a625f151ee"


def sums(n):
    """Interleave independent reductions without changing a single chain's order."""
    ops = ("row_shr:8", "row_shr:4", "row_shr:2", "row_shr:1", "row_bcast:15", "row_bcast:31")
    instructions = ["s_nop 1"]
    for step, op in enumerate(ops):
        if step and n == 2:
            instructions.append("s_nop 0")
        for i in range(n):
            src = (n if step else 2 * n) + i
            instructions.append(f"v_add_f32_dpp ${n+i}, ${src}, ${src} {op} row_mask:0xf bank_mask:0xf bound_ctrl:1")
    instructions.append("s_nop 0")
    instructions.extend(f"v_readlane_b32 ${i}, ${n+i}, 63" for i in range(n))
    instructions.append("s_nop 1")
    asm = "\n        ".join(instructions)
    args = ", ".join(f"x{i}" for i in range(n))
    outs = ", ".join(f"s{i}" for i in range(n))
    temps = ", ".join(f"tmp{i}" for i in range(n))
    types = ", ".join(["gl.float32"] * n + ["x0.type"] * n)
    constraints = tuple(["=s"] * n + ["=&v"] * n + ["v"] * n)
    return f'''@gluon.jit
def _sum64x{n}({args}):
    {outs}, {temps} = gl.inline_asm(
        """
        {asm}
        """,
        {constraints!r}, [{args}], ({types}), is_pure=True)
    return {outs}


'''


def interleave(code, *, qk=True, fold=True):
    prefix = "@gluon.jit\ndef _feat("
    code = code.replace(prefix, sums(2) + sums(3) + prefix, 1)
    if qk:
        start = code.index("    qn = yq * (gl.rsqrt(_sum64(")
        end = code.index("    gate = _ld", start)
        scaled = code[start:end].replace("_sum64(yq * yq)", "syq").replace("_sum64(yk * yk)", "syk")
        code = code[:start] + "    syq, syk = _sum64x2(yq * yq, yk * yk)\n" + scaled + code[end:]
    if not fold:
        return code
    start = code.index("            for t in gl.static_range(0, FMAX - 1):")
    end = code.index("\n        else:", start)
    body = code[start:end]
    gate = dedent(body[body.index("                    og_pre ="):body.index("                    q = fold_q")])
    emit = dedent(body[body.index("                    if PREPLDS"):])
    lines = []

    def token_block(block, t, pad):
        lines.extend(indent(block.replace("lo + t + 1", f"lo + {t+1}"), " " * pad).splitlines())

    # A draft t has t+1 steps. At depth b, only drafts t >= b still need a dot.
    for group in ((0,), (1, 2, 3), (4, 5, 6)):
        lines.append(f"if {group[0]+1} < fresh:")
        token_block(gate, group[0], 4)
        for t in group:
            lines.extend([f"    q{t} = fold_q[{t}]", f"    e{t} = gl.zeros([V], gl.float32, VD)"])
        for b in range(group[-1] + 1):
            active = [t for t in group if t >= b]
            vals = ", ".join(f"fold_k[{t-b}] * q{t}" for t in active)
            dest = ", ".join(f"s{t}" for t in active)
            suffix = "x" + str(len(active)) if len(active) > 1 else ""
            lines.append(f"    {dest} = _sum64{suffix}({vals})")
            for t in active:
                lines.extend([
                    f"    c{t} = fold_beta[{t-b}] * s{t}",
                    f"    e{t} = e{t} + c{t} * fold_v[{t-b}]",
                    f"    q{t} = fold_alpha[{t-b}] * (q{t} - c{t} * fold_k[{t-b}])",
                ])
        for t in group:
            pad = 4 if t == group[0] else 8
            if t != group[0]:
                lines.append(f"    if {t+1} < fresh:")
                token_block(gate, t, pad)
            lines.extend([" " * pad + f"q = q{t}", " " * pad + f"e = e{t}"])
            token_block(emit, t, pad)
    return code[:start] + indent("\n".join(lines), " " * 12) + code[end:]


def prefetch(code):
    """Read the seven draft inputs early, leaving all writes guarded."""
    start = code.index("def _feat(")
    feat = code[start:code.index("def _load_hist(")].split("@gluon.jit")[0]
    feat = feat.replace("def _feat(", "def _feat_prefetched(\n    pq, pk, pv, pg, pb,")
    for name, reg in (("xq", "pq"), ("xk", "pk"), ("xv", "pv"), ("gate", "pg")):
        feat, count = re.subn(r"    " + name + r" = _ld\(.*?\)\.to\(gl.float32\)",
                              f"    {name} = {reg}.to(gl.float32)", feat)
        if count != 1:
            raise ValueError(f"Expected one load for {name}")
    feat = feat.replace("gl.load(beta_ptr + tok * beta_tok + head).to(gl.float32)", "pb.to(gl.float32)")
    code = code[:start] + feat + "@gluon.jit\n" + code[start:]
    left, right = code.split("            for j in gl.static_range(1, FMAX):\n")
    reads = """            pq = ()
            pk = ()
            pv = ()
            pg = ()
            pb = ()
            for j in gl.static_range(1, FMAX):
                if (j - 1) % 7 == 0:
                    for z in gl.static_range(7):
                        if j + z < FMAX:
                            tok_pf = gl.minimum(lo + j + z, hi - 1)
                            pq = pq + (_ld(xq_ptr + tok_pf * xq_tok, in_cd, BUF),)
                            pk = pk + (_ld(xk_ptr + tok_pf * xk_tok, in_cd, BUF),)
                            pv = pv + (_ld(xv_ptr + tok_pf * xv_tok, vcd, BUF),)
                            pg = pg + (_ld(g_ptr + tok_pf * g_tok, kcd, BUF),)
                            pb = pb + (gl.load(beta_ptr + tok_pf * beta_tok + head),)
"""
    call = """_feat_prefetched(
                        pq[j - 1], pk[j - 1], pv[j - 1], pg[j - 1], pb[j - 1],
                        lo + j,"""
    return left + reads + right.replace("_feat(\n                        lo + j,", call, 1)


def make_mix7():
    source = prefetch(interleave(render_source("both")))
    if sha256(source.encode()).hexdigest() != MIX7_SHA:
        raise ValueError("The kernel changed. Review the generated mix7 source before running.")
    return source
