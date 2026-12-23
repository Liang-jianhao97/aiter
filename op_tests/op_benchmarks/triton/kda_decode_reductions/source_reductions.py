# SPDX-License-Identifier: MIT
"""Experimental gfx950-only replacement reductions for the B256 / MTP7 layout."""

from triton.experimental import gluon
from triton.experimental.gluon import language as gl


@gluon.jit
def _sum64(x):
    # Each wave holds one complete copy of the 64-vector, one value per lane.
    # Only the uniform scalar from lane 63 escapes. The scratch is not returned.
    gl.static_assert(x.shape[0] == 64)
    value, scratch = gl.inline_asm(
        """
        s_nop 1
        v_add_f32_dpp $1, $2, $2 row_shr:8 row_mask:0xf bank_mask:0xf bound_ctrl:1
        s_nop 1
        v_add_f32_dpp $1, $1, $1 row_shr:4 row_mask:0xf bank_mask:0xf bound_ctrl:1
        s_nop 1
        v_add_f32_dpp $1, $1, $1 row_shr:2 row_mask:0xf bank_mask:0xf bound_ctrl:1
        s_nop 1
        v_add_f32_dpp $1, $1, $1 row_shr:1 row_mask:0xf bank_mask:0xf bound_ctrl:1
        s_nop 1
        v_add_f32_dpp $1, $1, $1 row_bcast:15 row_mask:0xf bank_mask:0xf bound_ctrl:1
        s_nop 1
        v_add_f32_dpp $1, $1, $1 row_bcast:31 row_mask:0xf bank_mask:0xf bound_ctrl:1
        s_nop 0
        v_readlane_b32 $0, $1, 63
        s_nop 1
        """,
        ("=s", "=&v", "v"),
        [x],
        (gl.float32, x.type),
        is_pure=True,
    )
    return value


@gluon.constexpr_function
def _exchange(outputs, inputs):
    dst, = outputs
    src, = inputs
    assert len(src) == len(dst) == 4
    code = ["s_nop 1"]
    # Interleave the four V rows before using a DPP result as another DPP input.
    for mode in ("row_half_mirror", "quad_perm:[2,3,0,1]", "quad_perm:[1,0,3,2]"):
        for d, s in zip(dst, src):
            code.append(f"v_add_f32_dpp {d}, {s}, {s} {mode} row_mask:0xf bank_mask:0xf bound_ctrl:1")
        src = dst
    return "\n".join(code)


@gluon.jit
def _sum8(x):
    # One V half. SLU = BlockedLayout([4, 8], [8, 8], [2, 1], [1, 0]).
    gl.static_assert(x.shape[0] == 64 and x.shape[1] == 64)
    local = gl.sum(gl.reshape(x, [64, 8, 8]), axis=2)
    out: gl.constexpr = gl.distributed_type(gl.float32, [64], gl.SliceLayout(1, x.type.layout))
    return gl.inline_asm(_exchange, ("=&v", "v"), [local], out, is_pure=True)
