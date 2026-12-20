"""Custom Triton 3.9.0 Fused GPU Kernels (Forward + Analytical Backward) for cand_f (ElsasserPlasmaLoopModel).

Targets NVIDIA Ampere (RTX 3090 sm_86), PyTorch 2.x, Triton 3.9.0 with clean fallback when CUDA/Triton
is unavailable. Strictly ZERO LayerNorm, RMSNorm, F.normalize, or clamp anywhere.

Kernels implemented (all with register-recompute analytical backward):
  1. triton_boris_dirac_rot_swap:  Sub-step 1 full-state 64-spinor Double-Angle Cayley SU(2) rotation +
                                   within-species u Dirac chirality swap (12 fast + 4 slow pairs).
  2. triton_etd_drive_128:         Sub-step 1 fused Woltjer-Taylor B_cand1 / Alfvén u_mid ETD1 drive.
  3. triton_boris_dirac_etd_step:  Sub-step 2 complete all-in-one fused kernel (64-spinor rotation +
                                   within-species u chirality swap + B_cand2 + half-damped carrier u_next).
  4. triton_elsasser_retract:      Fused bidirectional (1/N) and causal (128-dim shell) Elsässer-Helicity
                                   reduction + exact 1-sqrt retraction.
  5. triton_ponderomotive_swiglu:  Fused silu(2 * tanh(g / 2)) * u nonlinearity on [B, N, 2 * h_ff].
"""

from typing import Optional, Tuple

import torch
from torch import Tensor

try:
    import triton
    import triton.language as tl

    TRITON_AVAILABLE = True
except Exception:  # pragma: no cover - CPU / non-Triton environments
    triton = None  # type: ignore[assignment]
    tl = None  # type: ignore[assignment]
    TRITON_AVAILABLE = False

HAS_CUSTOM_OP = (
    TRITON_AVAILABLE
    and hasattr(torch, "library")
    and hasattr(torch.library, "custom_op")
)


def can_use_triton_plasma(x: Tensor, seq_len: int) -> bool:
    """Return True iff CUDA + Triton 3.9.0 kernels are supported for tensor x and sequence length seq_len."""
    return (
        TRITON_AVAILABLE
        and x.is_cuda
        and x.dtype in (torch.float32, torch.bfloat16, torch.float16)
        and seq_len <= 1024
    )


def can_use_triton_curl(x: Tensor, seq_len: int) -> bool:
    """Return True iff single-tile SRAM fused Attention-Curl Biot-Savart Triton kernel is supported (N <= 128)."""
    return (
        TRITON_AVAILABLE
        and x.is_cuda
        and x.dtype in (torch.float32, torch.bfloat16, torch.float16)
        and seq_len <= 128
    )


def _dynamo_disable(fn):
    """Mark custom autograd/Triton wrapper opaque to TorchDynamo so compile_block(dynamic=True) never trips SymInts."""
    disable = getattr(getattr(torch, "compiler", None), "disable", None)
    if disable is None:
        disable = getattr(getattr(torch, "_dynamo", None), "disable", None)
    return disable(fn) if disable is not None else fn


def _as_row_strided_2d(x: Tensor, bsz: int, seq_len: int, cols: int) -> Tensor:
    """Zero-copy view [B, N, C] -> [B*N, C] if last dim is contiguous and (B, N) are flat-strided."""
    if x.ndim == 3 and x.stride(-1) == 1 and (bsz == 1 or x.stride(0) == seq_len * x.stride(1)):
        return x.view(bsz * seq_len, cols)
    return x.contiguous().view(bsz * seq_len, cols)


if TRITON_AVAILABLE:
    # ------------------------------------------------------------------
    # Triton JIT Math Helpers (register-only, zero clamp, zero overflow)
    # ------------------------------------------------------------------

    @triton.jit
    def _tanh_safe(x):
        """Numerically rock-solid tanh(x) = 2 * sigmoid(2x) - 1 for all finite x in (-inf, +inf)."""
        return 2.0 * tl.sigmoid(2.0 * x) - 1.0

    @triton.jit
    def _quat_double_fwd(hw, hx, hy, hz, tx, ty, tz):
        """Exact O(d) Double-Angle Cayley SU(2) left-quaternion rotation on 4D spinors."""
        t2 = tx * tx + ty * ty + tz * tz
        inv = 1.0 / (1.0 + t2)
        a = (1.0 - t2) * inv
        b = 2.0 * inv
        uw = a * a - b * b * t2
        sv = 2.0 * a * b
        ux = sv * tx
        uy = sv * ty
        uz = sv * tz
        rw = uw * hw - ux * hx - uy * hy - uz * hz
        rx = uw * hx + ux * hw + uy * hz - uz * hy
        ry = uw * hy - ux * hz + uy * hw + uz * hx
        rz = uw * hz + ux * hy - uy * hx + uz * hw
        return rw, rx, ry, rz

    @triton.jit
    def _quat_double_bwd(hw, hx, hy, hz, tx, ty, tz, drw, drx, dry, drz):
        """Exact analytical backward of _quat_double_fwd -> (dhw, dhx, dhy, dhz, dtx, dty, dtz)."""
        t2 = tx * tx + ty * ty + tz * tz
        inv = 1.0 / (1.0 + t2)
        a = (1.0 - t2) * inv
        b = 2.0 * inv
        uw = a * a - b * b * t2
        sv = 2.0 * a * b
        ux = sv * tx
        uy = sv * ty
        uz = sv * tz

        # Adjoint w.r.t. h: L(u)^T dr = u* . dr
        dhw = uw * drw + ux * drx + uy * dry + uz * drz
        dhx = -ux * drw + uw * drx + uz * dry - uy * drz
        dhy = -uy * drw - uz * drx + uw * dry + ux * drz
        dhz = -uz * drw + uy * drx - ux * dry + uw * drz

        # Adjoint w.r.t. u = (uw, ux, uy, uz)
        duw = hw * drw + hx * drx + hy * dry + hz * drz
        dux = -hx * drw + hw * drx - hz * dry + hy * drz
        duy = -hy * drw + hz * drx + hw * dry - hx * drz
        duz = -hz * drw - hy * drx + hx * dry + hw * drz

        # Adjoint w.r.t. t = (tx, ty, tz) via exact rational derivatives:
        #   d(uw)/d(t2) = -sv * b,   d(sv)/d(t2) = -b * b * (a + b)
        dsv = dux * tx + duy * ty + duz * tz
        dt2 = duw * (-sv * b) + dsv * (-b * b * (a + b))
        two_dt2 = 2.0 * dt2
        dtx = sv * dux + two_dt2 * tx
        dty = sv * duy + two_dt2 * ty
        dtz = sv * duz + two_dt2 * tz
        return dhw, dhx, dhy, dhz, dtx, dty, dtz

    @triton.jit
    def _dirac_swap_fwd(lw, lx, ly, lz, rw, rx, ry, rz, s):
        """Exact rational Cayley Dirac chirality swap on a bi-spinor pair (L, R)."""
        s2 = s * s
        invs = 1.0 / (1.0 + s2)
        c = (1.0 - s2) * invs
        xi = (2.0 * s) * invs
        ylw = c * lw + xi * rw
        ylx = c * lx + xi * rx
        yly = c * ly + xi * ry
        ylz = c * lz + xi * rz
        yrw = -xi * lw + c * rw
        yrx = -xi * lx + c * rx
        yry = -xi * ly + c * ry
        yrz = -xi * lz + c * rz
        return ylw, ylx, yly, ylz, yrw, yrx, yry, yrz

    @triton.jit
    def _dirac_swap_bwd(lw, lx, ly, lz, rw, rx, ry, rz, s, dylw, dylx, dyly, dylz, dyrw, dyrx, dyry, dyrz):
        """Exact analytical backward of _dirac_swap_fwd -> (dlw..dlz, drw..drz, ds)."""
        s2 = s * s
        invs = 1.0 / (1.0 + s2)
        c = (1.0 - s2) * invs
        xi = (2.0 * s) * invs

        dlw = c * dylw - xi * dyrw
        dlx = c * dylx - xi * dyrx
        dly = c * dyly - xi * dyry
        dlz = c * dylz - xi * dyrz

        drw = xi * dylw + c * dyrw
        drx = xi * dylx + c * dyrx
        dry = xi * dyly + c * dyry
        drz = xi * dylz + c * dyrz

        dc = (dylw * lw + dylx * lx + dyly * ly + dylz * lz) + (dyrw * rw + dyrx * rx + dyry * ry + dyrz * rz)
        dxi = (dylw * rw + dylx * rx + dyly * ry + dylz * rz) - (dyrw * lw + dyrx * lx + dyry * ly + dyrz * lz)
        ds = 2.0 * invs * (c * dxi - xi * dc)
        return dlw, dlx, dly, dlz, drw, drx, dry, drz, ds

    # ------------------------------------------------------------------
    # Kernel 1: Sub-step 1 Full-State Boris Rotation + Within-Species u Dirac Swap
    # ------------------------------------------------------------------

    @triton.jit
    def _boris_dirac_rot_swap_fwd_kernel(
        h_ptr,
        ebs_rot_ptr,
        scale_B_ptr,
        scale_s_ptr,
        t_ext_ptr,
        s_ext_ptr,
        out_B_rot_ptr,
        out_u_sw_ptr,
        stride_ebs_row,
        K_B: tl.constexpr,
        K: tl.constexpr,
        Mu: tl.constexpr,
        N_FAST: tl.constexpr,
        N_SLOW: tl.constexpr,
        BLOCK_KB: tl.constexpr,
        BLOCK_MU: tl.constexpr,
        HAS_TEXT: tl.constexpr,
        HAS_SEXT: tl.constexpr,
    ):
        pid = tl.program_id(0)
        d_half = 4 * K_B
        d = 8 * K_B
        h_row = pid * d
        ebs_row = pid * stride_ebs_row
        out_row = pid * d_half
        text_row = pid * (3 * K)
        sext_row = pid * Mu

        # --- Stream 1 (B: K_B spinors = 0..K_B-1) ---
        kb = tl.arange(0, BLOCK_KB)
        mb = kb < K_B
        hb_off = h_row + 4 * kb
        hw = tl.load(h_ptr + hb_off + 0, mask=mb, other=0.0).to(tl.float32)
        hx = tl.load(h_ptr + hb_off + 1, mask=mb, other=0.0).to(tl.float32)
        hy = tl.load(h_ptr + hb_off + 2, mask=mb, other=0.0).to(tl.float32)
        hz = tl.load(h_ptr + hb_off + 3, mask=mb, other=0.0).to(tl.float32)

        eb_off = ebs_row + 3 * kb
        scB = tl.load(scale_B_ptr + kb, mask=mb, other=0.0).to(tl.float32)
        tx = scB * _tanh_safe(tl.load(ebs_rot_ptr + eb_off + 0, mask=mb, other=0.0).to(tl.float32))
        ty = scB * _tanh_safe(tl.load(ebs_rot_ptr + eb_off + 1, mask=mb, other=0.0).to(tl.float32))
        tz = scB * _tanh_safe(tl.load(ebs_rot_ptr + eb_off + 2, mask=mb, other=0.0).to(tl.float32))
        if HAS_TEXT:
            te_off = text_row + 3 * kb
            tx = tx + tl.load(t_ext_ptr + te_off + 0, mask=mb, other=0.0).to(tl.float32)
            ty = ty + tl.load(t_ext_ptr + te_off + 1, mask=mb, other=0.0).to(tl.float32)
            tz = tz + tl.load(t_ext_ptr + te_off + 2, mask=mb, other=0.0).to(tl.float32)

        rw, rx, ry, rz = _quat_double_fwd(hw, hx, hy, hz, tx, ty, tz)
        ob_off = out_row + 4 * kb
        tl.store(out_B_rot_ptr + ob_off + 0, rw, mask=mb)
        tl.store(out_B_rot_ptr + ob_off + 1, rx, mask=mb)
        tl.store(out_B_rot_ptr + ob_off + 2, ry, mask=mb)
        tl.store(out_B_rot_ptr + ob_off + 3, rz, mask=mb)

        # --- Stream 2 (u: Mu within-species chiral pairs covering all 2*Mu = K_B spinors) ---
        p = tl.arange(0, BLOCK_MU)
        mp = p < Mu
        is_fast = p < N_FAST
        iL = tl.where(is_fast, p, 2 * N_FAST + (p - N_FAST))
        iR = tl.where(is_fast, N_FAST + p, 2 * N_FAST + N_SLOW + (p - N_FAST))
        gL = K_B + iL
        gR = K_B + iR

        huL_off = h_row + d_half + 4 * iL
        huR_off = h_row + d_half + 4 * iR
        hwL = tl.load(h_ptr + huL_off + 0, mask=mp, other=0.0).to(tl.float32)
        hxL = tl.load(h_ptr + huL_off + 1, mask=mp, other=0.0).to(tl.float32)
        hyL = tl.load(h_ptr + huL_off + 2, mask=mp, other=0.0).to(tl.float32)
        hzL = tl.load(h_ptr + huL_off + 3, mask=mp, other=0.0).to(tl.float32)
        hwR = tl.load(h_ptr + huR_off + 0, mask=mp, other=0.0).to(tl.float32)
        hxR = tl.load(h_ptr + huR_off + 1, mask=mp, other=0.0).to(tl.float32)
        hyR = tl.load(h_ptr + huR_off + 2, mask=mp, other=0.0).to(tl.float32)
        hzR = tl.load(h_ptr + huR_off + 3, mask=mp, other=0.0).to(tl.float32)

        scBL = tl.load(scale_B_ptr + gL, mask=mp, other=0.0).to(tl.float32)
        scBR = tl.load(scale_B_ptr + gR, mask=mp, other=0.0).to(tl.float32)
        eL_off = ebs_row + 3 * gL
        eR_off = ebs_row + 3 * gR
        txL = scBL * _tanh_safe(tl.load(ebs_rot_ptr + eL_off + 0, mask=mp, other=0.0).to(tl.float32))
        tyL = scBL * _tanh_safe(tl.load(ebs_rot_ptr + eL_off + 1, mask=mp, other=0.0).to(tl.float32))
        tzL = scBL * _tanh_safe(tl.load(ebs_rot_ptr + eL_off + 2, mask=mp, other=0.0).to(tl.float32))
        txR = scBR * _tanh_safe(tl.load(ebs_rot_ptr + eR_off + 0, mask=mp, other=0.0).to(tl.float32))
        tyR = scBR * _tanh_safe(tl.load(ebs_rot_ptr + eR_off + 1, mask=mp, other=0.0).to(tl.float32))
        tzR = scBR * _tanh_safe(tl.load(ebs_rot_ptr + eR_off + 2, mask=mp, other=0.0).to(tl.float32))
        if HAS_TEXT:
            teL_off = text_row + 3 * gL
            teR_off = text_row + 3 * gR
            txL = txL + tl.load(t_ext_ptr + teL_off + 0, mask=mp, other=0.0).to(tl.float32)
            tyL = tyL + tl.load(t_ext_ptr + teL_off + 1, mask=mp, other=0.0).to(tl.float32)
            tzL = tzL + tl.load(t_ext_ptr + teL_off + 2, mask=mp, other=0.0).to(tl.float32)
            txR = txR + tl.load(t_ext_ptr + teR_off + 0, mask=mp, other=0.0).to(tl.float32)
            tyR = tyR + tl.load(t_ext_ptr + teR_off + 1, mask=mp, other=0.0).to(tl.float32)
            tzR = tzR + tl.load(t_ext_ptr + teR_off + 2, mask=mp, other=0.0).to(tl.float32)

        lw, lx, ly, lz = _quat_double_fwd(hwL, hxL, hyL, hzL, txL, tyL, tzL)
        rwu, rxu, ryu, rzu = _quat_double_fwd(hwR, hxR, hyR, hzR, txR, tyR, tzR)

        scs = tl.load(scale_s_ptr + p, mask=mp, other=0.0).to(tl.float32)
        s = scs * _tanh_safe(tl.load(ebs_rot_ptr + ebs_row + 3 * K + p, mask=mp, other=0.0).to(tl.float32))
        if HAS_SEXT:
            s = s + tl.load(s_ext_ptr + sext_row + p, mask=mp, other=0.0).to(tl.float32)

        ylw, ylx, yly, ylz, yrw, yrx, yry, yrz = _dirac_swap_fwd(lw, lx, ly, lz, rwu, rxu, ryu, rzu, s)
        ouL_off = out_row + 4 * iL
        ouR_off = out_row + 4 * iR
        tl.store(out_u_sw_ptr + ouL_off + 0, ylw, mask=mp)
        tl.store(out_u_sw_ptr + ouL_off + 1, ylx, mask=mp)
        tl.store(out_u_sw_ptr + ouL_off + 2, yly, mask=mp)
        tl.store(out_u_sw_ptr + ouL_off + 3, ylz, mask=mp)
        tl.store(out_u_sw_ptr + ouR_off + 0, yrw, mask=mp)
        tl.store(out_u_sw_ptr + ouR_off + 1, yrx, mask=mp)
        tl.store(out_u_sw_ptr + ouR_off + 2, yry, mask=mp)
        tl.store(out_u_sw_ptr + ouR_off + 3, yrz, mask=mp)

    @triton.jit
    def _boris_dirac_rot_swap_bwd_kernel(
        h_ptr,
        ebs_rot_ptr,
        scale_B_ptr,
        scale_s_ptr,
        t_ext_ptr,
        s_ext_ptr,
        dB_rot_ptr,
        du_sw_ptr,
        dh_ptr,
        debs_rot_ptr,
        d_scale_B_ptr,
        d_scale_s_ptr,
        dt_ext_ptr,
        ds_ext_ptr,
        stride_ebs_row,
        K_B: tl.constexpr,
        K: tl.constexpr,
        Mu: tl.constexpr,
        N_FAST: tl.constexpr,
        N_SLOW: tl.constexpr,
        BLOCK_KB: tl.constexpr,
        BLOCK_MU: tl.constexpr,
        HAS_TEXT: tl.constexpr,
        HAS_SEXT: tl.constexpr,
    ):
        pid = tl.program_id(0)
        d_half = 4 * K_B
        d = 8 * K_B
        ebs_rot_cols = 3 * K + Mu
        h_row = pid * d
        ebs_row = pid * stride_ebs_row
        debs_row = pid * ebs_rot_cols
        out_row = pid * d_half
        text_row = pid * (3 * K)
        sext_row = pid * Mu

        # --- Stream 1 (B) backward ---
        kb = tl.arange(0, BLOCK_KB)
        mb = kb < K_B
        hb_off = h_row + 4 * kb
        hw = tl.load(h_ptr + hb_off + 0, mask=mb, other=0.0).to(tl.float32)
        hx = tl.load(h_ptr + hb_off + 1, mask=mb, other=0.0).to(tl.float32)
        hy = tl.load(h_ptr + hb_off + 2, mask=mb, other=0.0).to(tl.float32)
        hz = tl.load(h_ptr + hb_off + 3, mask=mb, other=0.0).to(tl.float32)

        eb_off = ebs_row + 3 * kb
        scB = tl.load(scale_B_ptr + kb, mask=mb, other=0.0).to(tl.float32)
        thx = _tanh_safe(tl.load(ebs_rot_ptr + eb_off + 0, mask=mb, other=0.0).to(tl.float32))
        thy = _tanh_safe(tl.load(ebs_rot_ptr + eb_off + 1, mask=mb, other=0.0).to(tl.float32))
        thz = _tanh_safe(tl.load(ebs_rot_ptr + eb_off + 2, mask=mb, other=0.0).to(tl.float32))
        tx = scB * thx
        ty = scB * thy
        tz = scB * thz
        if HAS_TEXT:
            te_off = text_row + 3 * kb
            tx = tx + tl.load(t_ext_ptr + te_off + 0, mask=mb, other=0.0).to(tl.float32)
            ty = ty + tl.load(t_ext_ptr + te_off + 1, mask=mb, other=0.0).to(tl.float32)
            tz = tz + tl.load(t_ext_ptr + te_off + 2, mask=mb, other=0.0).to(tl.float32)

        ob_off = out_row + 4 * kb
        drw = tl.load(dB_rot_ptr + ob_off + 0, mask=mb, other=0.0).to(tl.float32)
        drx = tl.load(dB_rot_ptr + ob_off + 1, mask=mb, other=0.0).to(tl.float32)
        dry = tl.load(dB_rot_ptr + ob_off + 2, mask=mb, other=0.0).to(tl.float32)
        drz = tl.load(dB_rot_ptr + ob_off + 3, mask=mb, other=0.0).to(tl.float32)

        dhw, dhx, dhy, dhz, dtx, dty, dtz = _quat_double_bwd(hw, hx, hy, hz, tx, ty, tz, drw, drx, dry, drz)
        tl.store(dh_ptr + hb_off + 0, dhw, mask=mb)
        tl.store(dh_ptr + hb_off + 1, dhx, mask=mb)
        tl.store(dh_ptr + hb_off + 2, dhy, mask=mb)
        tl.store(dh_ptr + hb_off + 3, dhz, mask=mb)

        if HAS_TEXT:
            te_off = text_row + 3 * kb
            tl.store(dt_ext_ptr + te_off + 0, dtx, mask=mb)
            tl.store(dt_ext_ptr + te_off + 1, dty, mask=mb)
            tl.store(dt_ext_ptr + te_off + 2, dtz, mask=mb)

        tl.atomic_add(d_scale_B_ptr + kb, dtx * thx + dty * thy + dtz * thz, mask=mb)
        deb_off = debs_row + 3 * kb
        tl.store(debs_rot_ptr + deb_off + 0, dtx * scB * (1.0 - thx * thx), mask=mb)
        tl.store(debs_rot_ptr + deb_off + 1, dty * scB * (1.0 - thy * thy), mask=mb)
        tl.store(debs_rot_ptr + deb_off + 2, dtz * scB * (1.0 - thz * thz), mask=mb)

        # --- Stream 2 (u) backward ---
        p = tl.arange(0, BLOCK_MU)
        mp = p < Mu
        is_fast = p < N_FAST
        iL = tl.where(is_fast, p, 2 * N_FAST + (p - N_FAST))
        iR = tl.where(is_fast, N_FAST + p, 2 * N_FAST + N_SLOW + (p - N_FAST))
        gL = K_B + iL
        gR = K_B + iR

        huL_off = h_row + d_half + 4 * iL
        huR_off = h_row + d_half + 4 * iR
        hwL = tl.load(h_ptr + huL_off + 0, mask=mp, other=0.0).to(tl.float32)
        hxL = tl.load(h_ptr + huL_off + 1, mask=mp, other=0.0).to(tl.float32)
        hyL = tl.load(h_ptr + huL_off + 2, mask=mp, other=0.0).to(tl.float32)
        hzL = tl.load(h_ptr + huL_off + 3, mask=mp, other=0.0).to(tl.float32)
        hwR = tl.load(h_ptr + huR_off + 0, mask=mp, other=0.0).to(tl.float32)
        hxR = tl.load(h_ptr + huR_off + 1, mask=mp, other=0.0).to(tl.float32)
        hyR = tl.load(h_ptr + huR_off + 2, mask=mp, other=0.0).to(tl.float32)
        hzR = tl.load(h_ptr + huR_off + 3, mask=mp, other=0.0).to(tl.float32)

        scBL = tl.load(scale_B_ptr + gL, mask=mp, other=0.0).to(tl.float32)
        scBR = tl.load(scale_B_ptr + gR, mask=mp, other=0.0).to(tl.float32)
        eL_off = ebs_row + 3 * gL
        eR_off = ebs_row + 3 * gR
        thxL = _tanh_safe(tl.load(ebs_rot_ptr + eL_off + 0, mask=mp, other=0.0).to(tl.float32))
        thyL = _tanh_safe(tl.load(ebs_rot_ptr + eL_off + 1, mask=mp, other=0.0).to(tl.float32))
        thzL = _tanh_safe(tl.load(ebs_rot_ptr + eL_off + 2, mask=mp, other=0.0).to(tl.float32))
        thxR = _tanh_safe(tl.load(ebs_rot_ptr + eR_off + 0, mask=mp, other=0.0).to(tl.float32))
        thyR = _tanh_safe(tl.load(ebs_rot_ptr + eR_off + 1, mask=mp, other=0.0).to(tl.float32))
        thzR = _tanh_safe(tl.load(ebs_rot_ptr + eR_off + 2, mask=mp, other=0.0).to(tl.float32))
        txL = scBL * thxL
        tyL = scBL * thyL
        tzL = scBL * thzL
        txR = scBR * thxR
        tyR = scBR * thyR
        tzR = scBR * thzR
        if HAS_TEXT:
            teL_off = text_row + 3 * gL
            teR_off = text_row + 3 * gR
            txL = txL + tl.load(t_ext_ptr + teL_off + 0, mask=mp, other=0.0).to(tl.float32)
            tyL = tyL + tl.load(t_ext_ptr + teL_off + 1, mask=mp, other=0.0).to(tl.float32)
            tzL = tzL + tl.load(t_ext_ptr + teL_off + 2, mask=mp, other=0.0).to(tl.float32)
            txR = txR + tl.load(t_ext_ptr + teR_off + 0, mask=mp, other=0.0).to(tl.float32)
            tyR = tyR + tl.load(t_ext_ptr + teR_off + 1, mask=mp, other=0.0).to(tl.float32)
            tzR = tzR + tl.load(t_ext_ptr + teR_off + 2, mask=mp, other=0.0).to(tl.float32)

        lw, lx, ly, lz = _quat_double_fwd(hwL, hxL, hyL, hzL, txL, tyL, tzL)
        rwu, rxu, ryu, rzu = _quat_double_fwd(hwR, hxR, hyR, hzR, txR, tyR, tzR)

        scs = tl.load(scale_s_ptr + p, mask=mp, other=0.0).to(tl.float32)
        ths = _tanh_safe(tl.load(ebs_rot_ptr + ebs_row + 3 * K + p, mask=mp, other=0.0).to(tl.float32))
        s = scs * ths
        if HAS_SEXT:
            s = s + tl.load(s_ext_ptr + sext_row + p, mask=mp, other=0.0).to(tl.float32)

        ouL_off = out_row + 4 * iL
        ouR_off = out_row + 4 * iR
        dylw = tl.load(du_sw_ptr + ouL_off + 0, mask=mp, other=0.0).to(tl.float32)
        dylx = tl.load(du_sw_ptr + ouL_off + 1, mask=mp, other=0.0).to(tl.float32)
        dyly = tl.load(du_sw_ptr + ouL_off + 2, mask=mp, other=0.0).to(tl.float32)
        dylz = tl.load(du_sw_ptr + ouL_off + 3, mask=mp, other=0.0).to(tl.float32)
        dyrw = tl.load(du_sw_ptr + ouR_off + 0, mask=mp, other=0.0).to(tl.float32)
        dyrx = tl.load(du_sw_ptr + ouR_off + 1, mask=mp, other=0.0).to(tl.float32)
        dyry = tl.load(du_sw_ptr + ouR_off + 2, mask=mp, other=0.0).to(tl.float32)
        dyrz = tl.load(du_sw_ptr + ouR_off + 3, mask=mp, other=0.0).to(tl.float32)

        dlw, dlx, dly, dlz, drwu, drxu, dryu, drzu, ds = _dirac_swap_bwd(
            lw, lx, ly, lz, rwu, rxu, ryu, rzu, s, dylw, dylx, dyly, dylz, dyrw, dyrx, dyry, dyrz
        )
        if HAS_SEXT:
            tl.store(ds_ext_ptr + sext_row + p, ds, mask=mp)
        tl.atomic_add(d_scale_s_ptr + p, ds * ths, mask=mp)
        tl.store(debs_rot_ptr + debs_row + 3 * K + p, ds * scs * (1.0 - ths * ths), mask=mp)

        dhwL, dhxL, dhyL, dhzL, dtxL, dtyL, dtzL = _quat_double_bwd(
            hwL, hxL, hyL, hzL, txL, tyL, tzL, dlw, dlx, dly, dlz
        )
        dhwR, dhxR, dhyR, dhzR, dtxR, dtyR, dtzR = _quat_double_bwd(
            hwR, hxR, hyR, hzR, txR, tyR, tzR, drwu, drxu, dryu, drzu
        )
        tl.store(dh_ptr + huL_off + 0, dhwL, mask=mp)
        tl.store(dh_ptr + huL_off + 1, dhxL, mask=mp)
        tl.store(dh_ptr + huL_off + 2, dhyL, mask=mp)
        tl.store(dh_ptr + huL_off + 3, dhzL, mask=mp)
        tl.store(dh_ptr + huR_off + 0, dhwR, mask=mp)
        tl.store(dh_ptr + huR_off + 1, dhxR, mask=mp)
        tl.store(dh_ptr + huR_off + 2, dhyR, mask=mp)
        tl.store(dh_ptr + huR_off + 3, dhzR, mask=mp)

        if HAS_TEXT:
            teL_off = text_row + 3 * gL
            teR_off = text_row + 3 * gR
            tl.store(dt_ext_ptr + teL_off + 0, dtxL, mask=mp)
            tl.store(dt_ext_ptr + teL_off + 1, dtyL, mask=mp)
            tl.store(dt_ext_ptr + teL_off + 2, dtzL, mask=mp)
            tl.store(dt_ext_ptr + teR_off + 0, dtxR, mask=mp)
            tl.store(dt_ext_ptr + teR_off + 1, dtyR, mask=mp)
            tl.store(dt_ext_ptr + teR_off + 2, dtzR, mask=mp)

        tl.atomic_add(d_scale_B_ptr + gL, dtxL * thxL + dtyL * thyL + dtzL * thzL, mask=mp)
        tl.atomic_add(d_scale_B_ptr + gR, dtxR * thxR + dtyR * thyR + dtzR * thzR, mask=mp)
        deL_off = debs_row + 3 * gL
        deR_off = debs_row + 3 * gR
        tl.store(debs_rot_ptr + deL_off + 0, dtxL * scBL * (1.0 - thxL * thxL), mask=mp)
        tl.store(debs_rot_ptr + deL_off + 1, dtyL * scBL * (1.0 - thyL * thyL), mask=mp)
        tl.store(debs_rot_ptr + deL_off + 2, dtzL * scBL * (1.0 - thzL * thzL), mask=mp)
        tl.store(debs_rot_ptr + deR_off + 0, dtxR * scBR * (1.0 - thxR * thxR), mask=mp)
        tl.store(debs_rot_ptr + deR_off + 1, dtyR * scBR * (1.0 - thyR * thyR), mask=mp)
        tl.store(debs_rot_ptr + deR_off + 2, dtzR * scBR * (1.0 - thzR * thzR), mask=mp)

    # ------------------------------------------------------------------
    # Kernel 2: Sub-step 1 Fused ETD1 Drive (handles BOTH B_cand1 and u_mid)
    # ------------------------------------------------------------------

    @triton.jit
    def _etd_drive_128_fwd_kernel(
        x_ptr,
        F_ptr,
        A_ptr,
        alpha_ptr,
        kappa_ptr,
        ext_ptr,
        b_ptr,
        vadv_ptr,
        vg_ptr,
        out_ptr,
        stride_F_row,
        stride_ext_row,
        stride_v_row,
        c_s: tl.constexpr,
        inv_cs: tl.constexpr,
        D_HALF: tl.constexpr,
        BLOCK_D: tl.constexpr,
        HAS_EXT: tl.constexpr,
        HAS_VADV: tl.constexpr,
    ):
        pid = tl.program_id(0)
        c = tl.arange(0, BLOCK_D)
        m = c < D_HALF
        row_d = pid * D_HALF

        x = tl.load(x_ptr + row_d + c, mask=m, other=0.0).to(tl.float32)
        f_in = tl.load(F_ptr + pid * stride_F_row + c, mask=m, other=0.0).to(tl.float32)
        if HAS_VADV:
            v = tl.load(vadv_ptr + pid * stride_v_row + c, mask=m, other=0.0).to(tl.float32)
            vg = tl.load(vg_ptr + c, mask=m, other=0.0).to(tl.float32)
            f_in = f_in + vg * v
        if HAS_EXT:
            ext = tl.load(ext_ptr + pid * stride_ext_row + c, mask=m, other=0.0).to(tl.float32)
            b = tl.load(b_ptr + c, mask=m, other=0.0).to(tl.float32)
            f_in = f_in + b * ext

        a_val = tl.load(A_ptr + row_d + c, mask=m, other=0.0).to(tl.float32)
        kap = tl.load(kappa_ptr + (c // 2), mask=m, other=0.0).to(tl.float32)
        alp = tl.load(alpha_ptr + c, mask=m, other=0.0).to(tl.float32)

        th = _tanh_safe(f_in * inv_cs)
        tgt = c_s * th + kap * a_val
        out = (1.0 - alp) * x + alp * tgt
        tl.store(out_ptr + row_d + c, out, mask=m)

    @triton.jit
    def _etd_drive_128_bwd_kernel(
        x_ptr,
        F_ptr,
        A_ptr,
        alpha_ptr,
        kappa_ptr,
        ext_ptr,
        b_ptr,
        vadv_ptr,
        vg_ptr,
        dout_ptr,
        dx_ptr,
        dF_ptr,
        dA_ptr,
        d_alpha_ptr,
        d_kappa_d_ptr,
        dext_ptr,
        d_b_ptr,
        dvadv_ptr,
        d_vg_ptr,
        stride_F_row,
        stride_ext_row,
        stride_v_row,
        c_s: tl.constexpr,
        inv_cs: tl.constexpr,
        D_HALF: tl.constexpr,
        BLOCK_D: tl.constexpr,
        HAS_EXT: tl.constexpr,
        HAS_VADV: tl.constexpr,
    ):
        pid = tl.program_id(0)
        c = tl.arange(0, BLOCK_D)
        m = c < D_HALF
        row_d = pid * D_HALF

        x = tl.load(x_ptr + row_d + c, mask=m, other=0.0).to(tl.float32)
        f_in = tl.load(F_ptr + pid * stride_F_row + c, mask=m, other=0.0).to(tl.float32)
        v = tl.zeros((BLOCK_D,), dtype=tl.float32)
        vg = tl.zeros((BLOCK_D,), dtype=tl.float32)
        ext = tl.zeros((BLOCK_D,), dtype=tl.float32)
        b = tl.zeros((BLOCK_D,), dtype=tl.float32)
        if HAS_VADV:
            v = tl.load(vadv_ptr + pid * stride_v_row + c, mask=m, other=0.0).to(tl.float32)
            vg = tl.load(vg_ptr + c, mask=m, other=0.0).to(tl.float32)
            f_in = f_in + vg * v
        if HAS_EXT:
            ext = tl.load(ext_ptr + pid * stride_ext_row + c, mask=m, other=0.0).to(tl.float32)
            b = tl.load(b_ptr + c, mask=m, other=0.0).to(tl.float32)
            f_in = f_in + b * ext

        a_val = tl.load(A_ptr + row_d + c, mask=m, other=0.0).to(tl.float32)
        kap = tl.load(kappa_ptr + (c // 2), mask=m, other=0.0).to(tl.float32)
        alp = tl.load(alpha_ptr + c, mask=m, other=0.0).to(tl.float32)
        dout = tl.load(dout_ptr + row_d + c, mask=m, other=0.0).to(tl.float32)

        th = _tanh_safe(f_in * inv_cs)
        tgt = c_s * th + kap * a_val

        tl.store(dx_ptr + row_d + c, (1.0 - alp) * dout, mask=m)
        tl.atomic_add(d_alpha_ptr + c, (tgt - x) * dout, mask=m)

        dtgt = alp * dout
        tl.store(dA_ptr + row_d + c, dtgt * kap, mask=m)
        tl.atomic_add(d_kappa_d_ptr + c, dtgt * a_val, mask=m)

        df_in = dtgt * (1.0 - th * th)
        tl.store(dF_ptr + row_d + c, df_in, mask=m)
        if HAS_EXT:
            tl.store(dext_ptr + row_d + c, df_in * b, mask=m)
            tl.atomic_add(d_b_ptr + c, df_in * ext, mask=m)
        if HAS_VADV:
            tl.store(dvadv_ptr + row_d + c, df_in * vg, mask=m)
            tl.atomic_add(d_vg_ptr + c, df_in * v, mask=m)

    # ------------------------------------------------------------------
    # Kernel 3: Sub-step 2 Complete Fused Boris + u-Dirac + B_cand2 + u_next
    # ------------------------------------------------------------------

    @triton.jit
    def _boris_dirac_etd_step_fwd_kernel(
        h_ptr,
        ebs2_ptr,
        eta_B_ptr,
        b_B_ptr,
        au_ptr,
        b_u_ptr,
        scale_B_ptr,
        scale_s_ptr,
        E_ext_ptr,
        out_B_cand_ptr,
        out_u_next_ptr,
        c_s: tl.constexpr,
        inv_cs: tl.constexpr,
        K_B: tl.constexpr,
        K: tl.constexpr,
        Mu: tl.constexpr,
        N_FAST: tl.constexpr,
        N_SLOW: tl.constexpr,
        BLOCK_KB: tl.constexpr,
        BLOCK_MU: tl.constexpr,
        HAS_EXT: tl.constexpr,
    ):
        pid = tl.program_id(0)
        d_half = 4 * K_B
        d = 8 * K_B
        out_ebs = d + 3 * K + Mu
        h_row = pid * d
        ebs_row = pid * out_ebs
        out_row = pid * d_half

        # --- Stream 1 (B: 32 spinors -> B_rot -> B_cand2) ---
        kb = tl.arange(0, BLOCK_KB)
        mb = kb < K_B
        c0 = 4 * kb
        hw = tl.load(h_ptr + h_row + c0 + 0, mask=mb, other=0.0).to(tl.float32)
        hx = tl.load(h_ptr + h_row + c0 + 1, mask=mb, other=0.0).to(tl.float32)
        hy = tl.load(h_ptr + h_row + c0 + 2, mask=mb, other=0.0).to(tl.float32)
        hz = tl.load(h_ptr + h_row + c0 + 3, mask=mb, other=0.0).to(tl.float32)

        scB = tl.load(scale_B_ptr + kb, mask=mb, other=0.0).to(tl.float32)
        eb_off = ebs_row + d + 3 * kb
        tx = scB * _tanh_safe(tl.load(ebs2_ptr + eb_off + 0, mask=mb, other=0.0).to(tl.float32))
        ty = scB * _tanh_safe(tl.load(ebs2_ptr + eb_off + 1, mask=mb, other=0.0).to(tl.float32))
        tz = scB * _tanh_safe(tl.load(ebs2_ptr + eb_off + 2, mask=mb, other=0.0).to(tl.float32))
        rw, rx, ry, rz = _quat_double_fwd(hw, hx, hy, hz, tx, ty, tz)

        fb0 = tl.load(ebs2_ptr + ebs_row + c0 + 0, mask=mb, other=0.0).to(tl.float32)
        fb1 = tl.load(ebs2_ptr + ebs_row + c0 + 1, mask=mb, other=0.0).to(tl.float32)
        fb2 = tl.load(ebs2_ptr + ebs_row + c0 + 2, mask=mb, other=0.0).to(tl.float32)
        fb3 = tl.load(ebs2_ptr + ebs_row + c0 + 3, mask=mb, other=0.0).to(tl.float32)
        if HAS_EXT:
            fb0 = fb0 + tl.load(b_B_ptr + c0 + 0, mask=mb, other=0.0).to(tl.float32) * tl.load(E_ext_ptr + h_row + c0 + 0, mask=mb, other=0.0).to(tl.float32)
            fb1 = fb1 + tl.load(b_B_ptr + c0 + 1, mask=mb, other=0.0).to(tl.float32) * tl.load(E_ext_ptr + h_row + c0 + 1, mask=mb, other=0.0).to(tl.float32)
            fb2 = fb2 + tl.load(b_B_ptr + c0 + 2, mask=mb, other=0.0).to(tl.float32) * tl.load(E_ext_ptr + h_row + c0 + 2, mask=mb, other=0.0).to(tl.float32)
            fb3 = fb3 + tl.load(b_B_ptr + c0 + 3, mask=mb, other=0.0).to(tl.float32) * tl.load(E_ext_ptr + h_row + c0 + 3, mask=mb, other=0.0).to(tl.float32)

        e0 = tl.load(eta_B_ptr + c0 + 0, mask=mb, other=0.0).to(tl.float32)
        e1 = tl.load(eta_B_ptr + c0 + 1, mask=mb, other=0.0).to(tl.float32)
        e2 = tl.load(eta_B_ptr + c0 + 2, mask=mb, other=0.0).to(tl.float32)
        e3 = tl.load(eta_B_ptr + c0 + 3, mask=mb, other=0.0).to(tl.float32)

        bc0 = (1.0 - e0) * rw + e0 * (c_s * _tanh_safe(fb0 * inv_cs))
        bc1 = (1.0 - e1) * rx + e1 * (c_s * _tanh_safe(fb1 * inv_cs))
        bc2 = (1.0 - e2) * ry + e2 * (c_s * _tanh_safe(fb2 * inv_cs))
        bc3 = (1.0 - e3) * rz + e3 * (c_s * _tanh_safe(fb3 * inv_cs))
        tl.store(out_B_cand_ptr + out_row + c0 + 0, bc0, mask=mb)
        tl.store(out_B_cand_ptr + out_row + c0 + 1, bc1, mask=mb)
        tl.store(out_B_cand_ptr + out_row + c0 + 2, bc2, mask=mb)
        tl.store(out_B_cand_ptr + out_row + c0 + 3, bc3, mask=mb)

        # --- Stream 2 (u: 16 chiral pairs -> u_rot -> u_sw -> half-damped u_next) ---
        p = tl.arange(0, BLOCK_MU)
        mp = p < Mu
        is_fast = p < N_FAST
        iL = tl.where(is_fast, p, 2 * N_FAST + (p - N_FAST))
        iR = tl.where(is_fast, N_FAST + p, 2 * N_FAST + N_SLOW + (p - N_FAST))
        gL = K_B + iL
        gR = K_B + iR
        cL = 4 * iL
        cR = 4 * iR

        hwL = tl.load(h_ptr + h_row + d_half + cL + 0, mask=mp, other=0.0).to(tl.float32)
        hxL = tl.load(h_ptr + h_row + d_half + cL + 1, mask=mp, other=0.0).to(tl.float32)
        hyL = tl.load(h_ptr + h_row + d_half + cL + 2, mask=mp, other=0.0).to(tl.float32)
        hzL = tl.load(h_ptr + h_row + d_half + cL + 3, mask=mp, other=0.0).to(tl.float32)
        hwR = tl.load(h_ptr + h_row + d_half + cR + 0, mask=mp, other=0.0).to(tl.float32)
        hxR = tl.load(h_ptr + h_row + d_half + cR + 1, mask=mp, other=0.0).to(tl.float32)
        hyR = tl.load(h_ptr + h_row + d_half + cR + 2, mask=mp, other=0.0).to(tl.float32)
        hzR = tl.load(h_ptr + h_row + d_half + cR + 3, mask=mp, other=0.0).to(tl.float32)

        scBL = tl.load(scale_B_ptr + gL, mask=mp, other=0.0).to(tl.float32)
        scBR = tl.load(scale_B_ptr + gR, mask=mp, other=0.0).to(tl.float32)
        eL_off = ebs_row + d + 3 * gL
        eR_off = ebs_row + d + 3 * gR
        txL = scBL * _tanh_safe(tl.load(ebs2_ptr + eL_off + 0, mask=mp, other=0.0).to(tl.float32))
        tyL = scBL * _tanh_safe(tl.load(ebs2_ptr + eL_off + 1, mask=mp, other=0.0).to(tl.float32))
        tzL = scBL * _tanh_safe(tl.load(ebs2_ptr + eL_off + 2, mask=mp, other=0.0).to(tl.float32))
        txR = scBR * _tanh_safe(tl.load(ebs2_ptr + eR_off + 0, mask=mp, other=0.0).to(tl.float32))
        tyR = scBR * _tanh_safe(tl.load(ebs2_ptr + eR_off + 1, mask=mp, other=0.0).to(tl.float32))
        tzR = scBR * _tanh_safe(tl.load(ebs2_ptr + eR_off + 2, mask=mp, other=0.0).to(tl.float32))

        lw, lx, ly, lz = _quat_double_fwd(hwL, hxL, hyL, hzL, txL, tyL, tzL)
        rwu, rxu, ryu, rzu = _quat_double_fwd(hwR, hxR, hyR, hzR, txR, tyR, tzR)

        scs = tl.load(scale_s_ptr + p, mask=mp, other=0.0).to(tl.float32)
        s = scs * _tanh_safe(tl.load(ebs2_ptr + ebs_row + d + 3 * K + p, mask=mp, other=0.0).to(tl.float32))
        swL0, swL1, swL2, swL3, swR0, swR1, swR2, swR3 = _dirac_swap_fwd(lw, lx, ly, lz, rwu, rxu, ryu, rzu, s)

        # Left side u_next
        fuL0 = 0.5 * swL0 + tl.load(ebs2_ptr + ebs_row + d_half + cL + 0, mask=mp, other=0.0).to(tl.float32)
        fuL1 = 0.5 * swL1 + tl.load(ebs2_ptr + ebs_row + d_half + cL + 1, mask=mp, other=0.0).to(tl.float32)
        fuL2 = 0.5 * swL2 + tl.load(ebs2_ptr + ebs_row + d_half + cL + 2, mask=mp, other=0.0).to(tl.float32)
        fuL3 = 0.5 * swL3 + tl.load(ebs2_ptr + ebs_row + d_half + cL + 3, mask=mp, other=0.0).to(tl.float32)
        if HAS_EXT:
            fuL0 = fuL0 + tl.load(b_u_ptr + cL + 0, mask=mp, other=0.0).to(tl.float32) * tl.load(E_ext_ptr + h_row + d_half + cL + 0, mask=mp, other=0.0).to(tl.float32)
            fuL1 = fuL1 + tl.load(b_u_ptr + cL + 1, mask=mp, other=0.0).to(tl.float32) * tl.load(E_ext_ptr + h_row + d_half + cL + 1, mask=mp, other=0.0).to(tl.float32)
            fuL2 = fuL2 + tl.load(b_u_ptr + cL + 2, mask=mp, other=0.0).to(tl.float32) * tl.load(E_ext_ptr + h_row + d_half + cL + 2, mask=mp, other=0.0).to(tl.float32)
            fuL3 = fuL3 + tl.load(b_u_ptr + cL + 3, mask=mp, other=0.0).to(tl.float32) * tl.load(E_ext_ptr + h_row + d_half + cL + 3, mask=mp, other=0.0).to(tl.float32)

        auL0 = tl.load(au_ptr + cL + 0, mask=mp, other=0.0).to(tl.float32)
        auL1 = tl.load(au_ptr + cL + 1, mask=mp, other=0.0).to(tl.float32)
        auL2 = tl.load(au_ptr + cL + 2, mask=mp, other=0.0).to(tl.float32)
        auL3 = tl.load(au_ptr + cL + 3, mask=mp, other=0.0).to(tl.float32)
        tl.store(out_u_next_ptr + out_row + cL + 0, (1.0 - auL0) * swL0 + auL0 * (c_s * _tanh_safe(fuL0 * inv_cs)), mask=mp)
        tl.store(out_u_next_ptr + out_row + cL + 1, (1.0 - auL1) * swL1 + auL1 * (c_s * _tanh_safe(fuL1 * inv_cs)), mask=mp)
        tl.store(out_u_next_ptr + out_row + cL + 2, (1.0 - auL2) * swL2 + auL2 * (c_s * _tanh_safe(fuL2 * inv_cs)), mask=mp)
        tl.store(out_u_next_ptr + out_row + cL + 3, (1.0 - auL3) * swL3 + auL3 * (c_s * _tanh_safe(fuL3 * inv_cs)), mask=mp)

        # Right side u_next
        fuR0 = 0.5 * swR0 + tl.load(ebs2_ptr + ebs_row + d_half + cR + 0, mask=mp, other=0.0).to(tl.float32)
        fuR1 = 0.5 * swR1 + tl.load(ebs2_ptr + ebs_row + d_half + cR + 1, mask=mp, other=0.0).to(tl.float32)
        fuR2 = 0.5 * swR2 + tl.load(ebs2_ptr + ebs_row + d_half + cR + 2, mask=mp, other=0.0).to(tl.float32)
        fuR3 = 0.5 * swR3 + tl.load(ebs2_ptr + ebs_row + d_half + cR + 3, mask=mp, other=0.0).to(tl.float32)
        if HAS_EXT:
            fuR0 = fuR0 + tl.load(b_u_ptr + cR + 0, mask=mp, other=0.0).to(tl.float32) * tl.load(E_ext_ptr + h_row + d_half + cR + 0, mask=mp, other=0.0).to(tl.float32)
            fuR1 = fuR1 + tl.load(b_u_ptr + cR + 1, mask=mp, other=0.0).to(tl.float32) * tl.load(E_ext_ptr + h_row + d_half + cR + 1, mask=mp, other=0.0).to(tl.float32)
            fuR2 = fuR2 + tl.load(b_u_ptr + cR + 2, mask=mp, other=0.0).to(tl.float32) * tl.load(E_ext_ptr + h_row + d_half + cR + 2, mask=mp, other=0.0).to(tl.float32)
            fuR3 = fuR3 + tl.load(b_u_ptr + cR + 3, mask=mp, other=0.0).to(tl.float32) * tl.load(E_ext_ptr + h_row + d_half + cR + 3, mask=mp, other=0.0).to(tl.float32)

        auR0 = tl.load(au_ptr + cR + 0, mask=mp, other=0.0).to(tl.float32)
        auR1 = tl.load(au_ptr + cR + 1, mask=mp, other=0.0).to(tl.float32)
        auR2 = tl.load(au_ptr + cR + 2, mask=mp, other=0.0).to(tl.float32)
        auR3 = tl.load(au_ptr + cR + 3, mask=mp, other=0.0).to(tl.float32)
        tl.store(out_u_next_ptr + out_row + cR + 0, (1.0 - auR0) * swR0 + auR0 * (c_s * _tanh_safe(fuR0 * inv_cs)), mask=mp)
        tl.store(out_u_next_ptr + out_row + cR + 1, (1.0 - auR1) * swR1 + auR1 * (c_s * _tanh_safe(fuR1 * inv_cs)), mask=mp)
        tl.store(out_u_next_ptr + out_row + cR + 2, (1.0 - auR2) * swR2 + auR2 * (c_s * _tanh_safe(fuR2 * inv_cs)), mask=mp)
        tl.store(out_u_next_ptr + out_row + cR + 3, (1.0 - auR3) * swR3 + auR3 * (c_s * _tanh_safe(fuR3 * inv_cs)), mask=mp)

    @triton.jit
    def _boris_dirac_etd_step_bwd_kernel(
        h_ptr,
        ebs2_ptr,
        eta_B_ptr,
        b_B_ptr,
        au_ptr,
        b_u_ptr,
        scale_B_ptr,
        scale_s_ptr,
        E_ext_ptr,
        dB_cand_ptr,
        du_next_ptr,
        dh_ptr,
        debs2_ptr,
        d_eta_B_ptr,
        d_b_B_ptr,
        d_au_ptr,
        d_b_u_ptr,
        d_scale_B_ptr,
        d_scale_s_ptr,
        dE_ext_ptr,
        c_s: tl.constexpr,
        inv_cs: tl.constexpr,
        K_B: tl.constexpr,
        K: tl.constexpr,
        Mu: tl.constexpr,
        N_FAST: tl.constexpr,
        N_SLOW: tl.constexpr,
        BLOCK_KB: tl.constexpr,
        BLOCK_MU: tl.constexpr,
        HAS_EXT: tl.constexpr,
    ):
        pid = tl.program_id(0)
        d_half = 4 * K_B
        d = 8 * K_B
        out_ebs = d + 3 * K + Mu
        h_row = pid * d
        ebs_row = pid * out_ebs
        out_row = pid * d_half

        # --- Stream 1 (B) backward ---
        kb = tl.arange(0, BLOCK_KB)
        mb = kb < K_B
        c0 = 4 * kb
        hw = tl.load(h_ptr + h_row + c0 + 0, mask=mb, other=0.0).to(tl.float32)
        hx = tl.load(h_ptr + h_row + c0 + 1, mask=mb, other=0.0).to(tl.float32)
        hy = tl.load(h_ptr + h_row + c0 + 2, mask=mb, other=0.0).to(tl.float32)
        hz = tl.load(h_ptr + h_row + c0 + 3, mask=mb, other=0.0).to(tl.float32)

        scB = tl.load(scale_B_ptr + kb, mask=mb, other=0.0).to(tl.float32)
        eb_off = ebs_row + d + 3 * kb
        thx = _tanh_safe(tl.load(ebs2_ptr + eb_off + 0, mask=mb, other=0.0).to(tl.float32))
        thy = _tanh_safe(tl.load(ebs2_ptr + eb_off + 1, mask=mb, other=0.0).to(tl.float32))
        thz = _tanh_safe(tl.load(ebs2_ptr + eb_off + 2, mask=mb, other=0.0).to(tl.float32))
        tx = scB * thx
        ty = scB * thy
        tz = scB * thz
        rw, rx, ry, rz = _quat_double_fwd(hw, hx, hy, hz, tx, ty, tz)

        fb0 = tl.load(ebs2_ptr + ebs_row + c0 + 0, mask=mb, other=0.0).to(tl.float32)
        fb1 = tl.load(ebs2_ptr + ebs_row + c0 + 1, mask=mb, other=0.0).to(tl.float32)
        fb2 = tl.load(ebs2_ptr + ebs_row + c0 + 2, mask=mb, other=0.0).to(tl.float32)
        fb3 = tl.load(ebs2_ptr + ebs_row + c0 + 3, mask=mb, other=0.0).to(tl.float32)
        be0 = tl.zeros((BLOCK_KB,), dtype=tl.float32)
        be1 = tl.zeros((BLOCK_KB,), dtype=tl.float32)
        be2 = tl.zeros((BLOCK_KB,), dtype=tl.float32)
        be3 = tl.zeros((BLOCK_KB,), dtype=tl.float32)
        bb0 = tl.zeros((BLOCK_KB,), dtype=tl.float32)
        bb1 = tl.zeros((BLOCK_KB,), dtype=tl.float32)
        bb2 = tl.zeros((BLOCK_KB,), dtype=tl.float32)
        bb3 = tl.zeros((BLOCK_KB,), dtype=tl.float32)
        if HAS_EXT:
            be0 = tl.load(E_ext_ptr + h_row + c0 + 0, mask=mb, other=0.0).to(tl.float32)
            be1 = tl.load(E_ext_ptr + h_row + c0 + 1, mask=mb, other=0.0).to(tl.float32)
            be2 = tl.load(E_ext_ptr + h_row + c0 + 2, mask=mb, other=0.0).to(tl.float32)
            be3 = tl.load(E_ext_ptr + h_row + c0 + 3, mask=mb, other=0.0).to(tl.float32)
            bb0 = tl.load(b_B_ptr + c0 + 0, mask=mb, other=0.0).to(tl.float32)
            bb1 = tl.load(b_B_ptr + c0 + 1, mask=mb, other=0.0).to(tl.float32)
            bb2 = tl.load(b_B_ptr + c0 + 2, mask=mb, other=0.0).to(tl.float32)
            bb3 = tl.load(b_B_ptr + c0 + 3, mask=mb, other=0.0).to(tl.float32)
            fb0 = fb0 + bb0 * be0
            fb1 = fb1 + bb1 * be1
            fb2 = fb2 + bb2 * be2
            fb3 = fb3 + bb3 * be3

        thf0 = _tanh_safe(fb0 * inv_cs)
        thf1 = _tanh_safe(fb1 * inv_cs)
        thf2 = _tanh_safe(fb2 * inv_cs)
        thf3 = _tanh_safe(fb3 * inv_cs)

        e0 = tl.load(eta_B_ptr + c0 + 0, mask=mb, other=0.0).to(tl.float32)
        e1 = tl.load(eta_B_ptr + c0 + 1, mask=mb, other=0.0).to(tl.float32)
        e2 = tl.load(eta_B_ptr + c0 + 2, mask=mb, other=0.0).to(tl.float32)
        e3 = tl.load(eta_B_ptr + c0 + 3, mask=mb, other=0.0).to(tl.float32)

        dbc0 = tl.load(dB_cand_ptr + out_row + c0 + 0, mask=mb, other=0.0).to(tl.float32)
        dbc1 = tl.load(dB_cand_ptr + out_row + c0 + 1, mask=mb, other=0.0).to(tl.float32)
        dbc2 = tl.load(dB_cand_ptr + out_row + c0 + 2, mask=mb, other=0.0).to(tl.float32)
        dbc3 = tl.load(dB_cand_ptr + out_row + c0 + 3, mask=mb, other=0.0).to(tl.float32)

        tl.atomic_add(d_eta_B_ptr + c0 + 0, (c_s * thf0 - rw) * dbc0, mask=mb)
        tl.atomic_add(d_eta_B_ptr + c0 + 1, (c_s * thf1 - rx) * dbc1, mask=mb)
        tl.atomic_add(d_eta_B_ptr + c0 + 2, (c_s * thf2 - ry) * dbc2, mask=mb)
        tl.atomic_add(d_eta_B_ptr + c0 + 3, (c_s * thf3 - rz) * dbc3, mask=mb)

        dfb0 = e0 * dbc0 * (1.0 - thf0 * thf0)
        dfb1 = e1 * dbc1 * (1.0 - thf1 * thf1)
        dfb2 = e2 * dbc2 * (1.0 - thf2 * thf2)
        dfb3 = e3 * dbc3 * (1.0 - thf3 * thf3)
        tl.store(debs2_ptr + ebs_row + c0 + 0, dfb0, mask=mb)
        tl.store(debs2_ptr + ebs_row + c0 + 1, dfb1, mask=mb)
        tl.store(debs2_ptr + ebs_row + c0 + 2, dfb2, mask=mb)
        tl.store(debs2_ptr + ebs_row + c0 + 3, dfb3, mask=mb)
        if HAS_EXT:
            tl.store(dE_ext_ptr + h_row + c0 + 0, dfb0 * bb0, mask=mb)
            tl.store(dE_ext_ptr + h_row + c0 + 1, dfb1 * bb1, mask=mb)
            tl.store(dE_ext_ptr + h_row + c0 + 2, dfb2 * bb2, mask=mb)
            tl.store(dE_ext_ptr + h_row + c0 + 3, dfb3 * bb3, mask=mb)
            tl.atomic_add(d_b_B_ptr + c0 + 0, dfb0 * be0, mask=mb)
            tl.atomic_add(d_b_B_ptr + c0 + 1, dfb1 * be1, mask=mb)
            tl.atomic_add(d_b_B_ptr + c0 + 2, dfb2 * be2, mask=mb)
            tl.atomic_add(d_b_B_ptr + c0 + 3, dfb3 * be3, mask=mb)

        drw = (1.0 - e0) * dbc0
        drx = (1.0 - e1) * dbc1
        dry = (1.0 - e2) * dbc2
        drz = (1.0 - e3) * dbc3
        dhw, dhx, dhy, dhz, dtx, dty, dtz = _quat_double_bwd(hw, hx, hy, hz, tx, ty, tz, drw, drx, dry, drz)
        tl.store(dh_ptr + h_row + c0 + 0, dhw, mask=mb)
        tl.store(dh_ptr + h_row + c0 + 1, dhx, mask=mb)
        tl.store(dh_ptr + h_row + c0 + 2, dhy, mask=mb)
        tl.store(dh_ptr + h_row + c0 + 3, dhz, mask=mb)
        tl.atomic_add(d_scale_B_ptr + kb, dtx * thx + dty * thy + dtz * thz, mask=mb)
        tl.store(debs2_ptr + eb_off + 0, dtx * scB * (1.0 - thx * thx), mask=mb)
        tl.store(debs2_ptr + eb_off + 1, dty * scB * (1.0 - thy * thy), mask=mb)
        tl.store(debs2_ptr + eb_off + 2, dtz * scB * (1.0 - thz * thz), mask=mb)

        # --- Stream 2 (u) backward ---
        p = tl.arange(0, BLOCK_MU)
        mp = p < Mu
        is_fast = p < N_FAST
        iL = tl.where(is_fast, p, 2 * N_FAST + (p - N_FAST))
        iR = tl.where(is_fast, N_FAST + p, 2 * N_FAST + N_SLOW + (p - N_FAST))
        gL = K_B + iL
        gR = K_B + iR
        cL = 4 * iL
        cR = 4 * iR

        hwL = tl.load(h_ptr + h_row + d_half + cL + 0, mask=mp, other=0.0).to(tl.float32)
        hxL = tl.load(h_ptr + h_row + d_half + cL + 1, mask=mp, other=0.0).to(tl.float32)
        hyL = tl.load(h_ptr + h_row + d_half + cL + 2, mask=mp, other=0.0).to(tl.float32)
        hzL = tl.load(h_ptr + h_row + d_half + cL + 3, mask=mp, other=0.0).to(tl.float32)
        hwR = tl.load(h_ptr + h_row + d_half + cR + 0, mask=mp, other=0.0).to(tl.float32)
        hxR = tl.load(h_ptr + h_row + d_half + cR + 1, mask=mp, other=0.0).to(tl.float32)
        hyR = tl.load(h_ptr + h_row + d_half + cR + 2, mask=mp, other=0.0).to(tl.float32)
        hzR = tl.load(h_ptr + h_row + d_half + cR + 3, mask=mp, other=0.0).to(tl.float32)

        scBL = tl.load(scale_B_ptr + gL, mask=mp, other=0.0).to(tl.float32)
        scBR = tl.load(scale_B_ptr + gR, mask=mp, other=0.0).to(tl.float32)
        eL_off = ebs_row + d + 3 * gL
        eR_off = ebs_row + d + 3 * gR
        thxL = _tanh_safe(tl.load(ebs2_ptr + eL_off + 0, mask=mp, other=0.0).to(tl.float32))
        thyL = _tanh_safe(tl.load(ebs2_ptr + eL_off + 1, mask=mp, other=0.0).to(tl.float32))
        thzL = _tanh_safe(tl.load(ebs2_ptr + eL_off + 2, mask=mp, other=0.0).to(tl.float32))
        thxR = _tanh_safe(tl.load(ebs2_ptr + eR_off + 0, mask=mp, other=0.0).to(tl.float32))
        thyR = _tanh_safe(tl.load(ebs2_ptr + eR_off + 1, mask=mp, other=0.0).to(tl.float32))
        thzR = _tanh_safe(tl.load(ebs2_ptr + eR_off + 2, mask=mp, other=0.0).to(tl.float32))
        txL = scBL * thxL
        tyL = scBL * thyL
        tzL = scBL * thzL
        txR = scBR * thxR
        tyR = scBR * thyR
        tzR = scBR * thzR

        lw, lx, ly, lz = _quat_double_fwd(hwL, hxL, hyL, hzL, txL, tyL, tzL)
        rwu, rxu, ryu, rzu = _quat_double_fwd(hwR, hxR, hyR, hzR, txR, tyR, tzR)

        scs = tl.load(scale_s_ptr + p, mask=mp, other=0.0).to(tl.float32)
        ths = _tanh_safe(tl.load(ebs2_ptr + ebs_row + d + 3 * K + p, mask=mp, other=0.0).to(tl.float32))
        s = scs * ths
        swL0, swL1, swL2, swL3, swR0, swR1, swR2, swR3 = _dirac_swap_fwd(lw, lx, ly, lz, rwu, rxu, ryu, rzu, s)

        # Left side backward (including 0.5 * swL carrier term!)
        fuL0 = 0.5 * swL0 + tl.load(ebs2_ptr + ebs_row + d_half + cL + 0, mask=mp, other=0.0).to(tl.float32)
        fuL1 = 0.5 * swL1 + tl.load(ebs2_ptr + ebs_row + d_half + cL + 1, mask=mp, other=0.0).to(tl.float32)
        fuL2 = 0.5 * swL2 + tl.load(ebs2_ptr + ebs_row + d_half + cL + 2, mask=mp, other=0.0).to(tl.float32)
        fuL3 = 0.5 * swL3 + tl.load(ebs2_ptr + ebs_row + d_half + cL + 3, mask=mp, other=0.0).to(tl.float32)
        ueL0 = tl.zeros((BLOCK_MU,), dtype=tl.float32)
        ueL1 = tl.zeros((BLOCK_MU,), dtype=tl.float32)
        ueL2 = tl.zeros((BLOCK_MU,), dtype=tl.float32)
        ueL3 = tl.zeros((BLOCK_MU,), dtype=tl.float32)
        buL0 = tl.zeros((BLOCK_MU,), dtype=tl.float32)
        buL1 = tl.zeros((BLOCK_MU,), dtype=tl.float32)
        buL2 = tl.zeros((BLOCK_MU,), dtype=tl.float32)
        buL3 = tl.zeros((BLOCK_MU,), dtype=tl.float32)
        if HAS_EXT:
            ueL0 = tl.load(E_ext_ptr + h_row + d_half + cL + 0, mask=mp, other=0.0).to(tl.float32)
            ueL1 = tl.load(E_ext_ptr + h_row + d_half + cL + 1, mask=mp, other=0.0).to(tl.float32)
            ueL2 = tl.load(E_ext_ptr + h_row + d_half + cL + 2, mask=mp, other=0.0).to(tl.float32)
            ueL3 = tl.load(E_ext_ptr + h_row + d_half + cL + 3, mask=mp, other=0.0).to(tl.float32)
            buL0 = tl.load(b_u_ptr + cL + 0, mask=mp, other=0.0).to(tl.float32)
            buL1 = tl.load(b_u_ptr + cL + 1, mask=mp, other=0.0).to(tl.float32)
            buL2 = tl.load(b_u_ptr + cL + 2, mask=mp, other=0.0).to(tl.float32)
            buL3 = tl.load(b_u_ptr + cL + 3, mask=mp, other=0.0).to(tl.float32)
            fuL0 = fuL0 + buL0 * ueL0
            fuL1 = fuL1 + buL1 * ueL1
            fuL2 = fuL2 + buL2 * ueL2
            fuL3 = fuL3 + buL3 * ueL3

        thuL0 = _tanh_safe(fuL0 * inv_cs)
        thuL1 = _tanh_safe(fuL1 * inv_cs)
        thuL2 = _tanh_safe(fuL2 * inv_cs)
        thuL3 = _tanh_safe(fuL3 * inv_cs)
        auL0 = tl.load(au_ptr + cL + 0, mask=mp, other=0.0).to(tl.float32)
        auL1 = tl.load(au_ptr + cL + 1, mask=mp, other=0.0).to(tl.float32)
        auL2 = tl.load(au_ptr + cL + 2, mask=mp, other=0.0).to(tl.float32)
        auL3 = tl.load(au_ptr + cL + 3, mask=mp, other=0.0).to(tl.float32)
        duL0 = tl.load(du_next_ptr + out_row + cL + 0, mask=mp, other=0.0).to(tl.float32)
        duL1 = tl.load(du_next_ptr + out_row + cL + 1, mask=mp, other=0.0).to(tl.float32)
        duL2 = tl.load(du_next_ptr + out_row + cL + 2, mask=mp, other=0.0).to(tl.float32)
        duL3 = tl.load(du_next_ptr + out_row + cL + 3, mask=mp, other=0.0).to(tl.float32)

        tl.atomic_add(d_au_ptr + cL + 0, (c_s * thuL0 - swL0) * duL0, mask=mp)
        tl.atomic_add(d_au_ptr + cL + 1, (c_s * thuL1 - swL1) * duL1, mask=mp)
        tl.atomic_add(d_au_ptr + cL + 2, (c_s * thuL2 - swL2) * duL2, mask=mp)
        tl.atomic_add(d_au_ptr + cL + 3, (c_s * thuL3 - swL3) * duL3, mask=mp)
        dfuL0 = auL0 * duL0 * (1.0 - thuL0 * thuL0)
        dfuL1 = auL1 * duL1 * (1.0 - thuL1 * thuL1)
        dfuL2 = auL2 * duL2 * (1.0 - thuL2 * thuL2)
        dfuL3 = auL3 * duL3 * (1.0 - thuL3 * thuL3)
        tl.store(debs2_ptr + ebs_row + d_half + cL + 0, dfuL0, mask=mp)
        tl.store(debs2_ptr + ebs_row + d_half + cL + 1, dfuL1, mask=mp)
        tl.store(debs2_ptr + ebs_row + d_half + cL + 2, dfuL2, mask=mp)
        tl.store(debs2_ptr + ebs_row + d_half + cL + 3, dfuL3, mask=mp)
        if HAS_EXT:
            tl.store(dE_ext_ptr + h_row + d_half + cL + 0, dfuL0 * buL0, mask=mp)
            tl.store(dE_ext_ptr + h_row + d_half + cL + 1, dfuL1 * buL1, mask=mp)
            tl.store(dE_ext_ptr + h_row + d_half + cL + 2, dfuL2 * buL2, mask=mp)
            tl.store(dE_ext_ptr + h_row + d_half + cL + 3, dfuL3 * buL3, mask=mp)
            tl.atomic_add(d_b_u_ptr + cL + 0, dfuL0 * ueL0, mask=mp)
            tl.atomic_add(d_b_u_ptr + cL + 1, dfuL1 * ueL1, mask=mp)
            tl.atomic_add(d_b_u_ptr + cL + 2, dfuL2 * ueL2, mask=mp)
            tl.atomic_add(d_b_u_ptr + cL + 3, dfuL3 * ueL3, mask=mp)

        dswL0 = (1.0 - auL0) * duL0 + 0.5 * dfuL0
        dswL1 = (1.0 - auL1) * duL1 + 0.5 * dfuL1
        dswL2 = (1.0 - auL2) * duL2 + 0.5 * dfuL2
        dswL3 = (1.0 - auL3) * duL3 + 0.5 * dfuL3

        # Right side backward (including 0.5 * swR carrier term!)
        fuR0 = 0.5 * swR0 + tl.load(ebs2_ptr + ebs_row + d_half + cR + 0, mask=mp, other=0.0).to(tl.float32)
        fuR1 = 0.5 * swR1 + tl.load(ebs2_ptr + ebs_row + d_half + cR + 1, mask=mp, other=0.0).to(tl.float32)
        fuR2 = 0.5 * swR2 + tl.load(ebs2_ptr + ebs_row + d_half + cR + 2, mask=mp, other=0.0).to(tl.float32)
        fuR3 = 0.5 * swR3 + tl.load(ebs2_ptr + ebs_row + d_half + cR + 3, mask=mp, other=0.0).to(tl.float32)
        ueR0 = tl.zeros((BLOCK_MU,), dtype=tl.float32)
        ueR1 = tl.zeros((BLOCK_MU,), dtype=tl.float32)
        ueR2 = tl.zeros((BLOCK_MU,), dtype=tl.float32)
        ueR3 = tl.zeros((BLOCK_MU,), dtype=tl.float32)
        buR0 = tl.zeros((BLOCK_MU,), dtype=tl.float32)
        buR1 = tl.zeros((BLOCK_MU,), dtype=tl.float32)
        buR2 = tl.zeros((BLOCK_MU,), dtype=tl.float32)
        buR3 = tl.zeros((BLOCK_MU,), dtype=tl.float32)
        if HAS_EXT:
            ueR0 = tl.load(E_ext_ptr + h_row + d_half + cR + 0, mask=mp, other=0.0).to(tl.float32)
            ueR1 = tl.load(E_ext_ptr + h_row + d_half + cR + 1, mask=mp, other=0.0).to(tl.float32)
            ueR2 = tl.load(E_ext_ptr + h_row + d_half + cR + 2, mask=mp, other=0.0).to(tl.float32)
            ueR3 = tl.load(E_ext_ptr + h_row + d_half + cR + 3, mask=mp, other=0.0).to(tl.float32)
            buR0 = tl.load(b_u_ptr + cR + 0, mask=mp, other=0.0).to(tl.float32)
            buR1 = tl.load(b_u_ptr + cR + 1, mask=mp, other=0.0).to(tl.float32)
            buR2 = tl.load(b_u_ptr + cR + 2, mask=mp, other=0.0).to(tl.float32)
            buR3 = tl.load(b_u_ptr + cR + 3, mask=mp, other=0.0).to(tl.float32)
            fuR0 = fuR0 + buR0 * ueR0
            fuR1 = fuR1 + buR1 * ueR1
            fuR2 = fuR2 + buR2 * ueR2
            fuR3 = fuR3 + buR3 * ueR3

        thuR0 = _tanh_safe(fuR0 * inv_cs)
        thuR1 = _tanh_safe(fuR1 * inv_cs)
        thuR2 = _tanh_safe(fuR2 * inv_cs)
        thuR3 = _tanh_safe(fuR3 * inv_cs)
        auR0 = tl.load(au_ptr + cR + 0, mask=mp, other=0.0).to(tl.float32)
        auR1 = tl.load(au_ptr + cR + 1, mask=mp, other=0.0).to(tl.float32)
        auR2 = tl.load(au_ptr + cR + 2, mask=mp, other=0.0).to(tl.float32)
        auR3 = tl.load(au_ptr + cR + 3, mask=mp, other=0.0).to(tl.float32)
        duR0 = tl.load(du_next_ptr + out_row + cR + 0, mask=mp, other=0.0).to(tl.float32)
        duR1 = tl.load(du_next_ptr + out_row + cR + 1, mask=mp, other=0.0).to(tl.float32)
        duR2 = tl.load(du_next_ptr + out_row + cR + 2, mask=mp, other=0.0).to(tl.float32)
        duR3 = tl.load(du_next_ptr + out_row + cR + 3, mask=mp, other=0.0).to(tl.float32)

        tl.atomic_add(d_au_ptr + cR + 0, (c_s * thuR0 - swR0) * duR0, mask=mp)
        tl.atomic_add(d_au_ptr + cR + 1, (c_s * thuR1 - swR1) * duR1, mask=mp)
        tl.atomic_add(d_au_ptr + cR + 2, (c_s * thuR2 - swR2) * duR2, mask=mp)
        tl.atomic_add(d_au_ptr + cR + 3, (c_s * thuR3 - swR3) * duR3, mask=mp)
        dfuR0 = auR0 * duR0 * (1.0 - thuR0 * thuR0)
        dfuR1 = auR1 * duR1 * (1.0 - thuR1 * thuR1)
        dfuR2 = auR2 * duR2 * (1.0 - thuR2 * thuR2)
        dfuR3 = auR3 * duR3 * (1.0 - thuR3 * thuR3)
        tl.store(debs2_ptr + ebs_row + d_half + cR + 0, dfuR0, mask=mp)
        tl.store(debs2_ptr + ebs_row + d_half + cR + 1, dfuR1, mask=mp)
        tl.store(debs2_ptr + ebs_row + d_half + cR + 2, dfuR2, mask=mp)
        tl.store(debs2_ptr + ebs_row + d_half + cR + 3, dfuR3, mask=mp)
        if HAS_EXT:
            tl.store(dE_ext_ptr + h_row + d_half + cR + 0, dfuR0 * buR0, mask=mp)
            tl.store(dE_ext_ptr + h_row + d_half + cR + 1, dfuR1 * buR1, mask=mp)
            tl.store(dE_ext_ptr + h_row + d_half + cR + 2, dfuR2 * buR2, mask=mp)
            tl.store(dE_ext_ptr + h_row + d_half + cR + 3, dfuR3 * buR3, mask=mp)
            tl.atomic_add(d_b_u_ptr + cR + 0, dfuR0 * ueR0, mask=mp)
            tl.atomic_add(d_b_u_ptr + cR + 1, dfuR1 * ueR1, mask=mp)
            tl.atomic_add(d_b_u_ptr + cR + 2, dfuR2 * ueR2, mask=mp)
            tl.atomic_add(d_b_u_ptr + cR + 3, dfuR3 * ueR3, mask=mp)

        dswR0 = (1.0 - auR0) * duR0 + 0.5 * dfuR0
        dswR1 = (1.0 - auR1) * duR1 + 0.5 * dfuR1
        dswR2 = (1.0 - auR2) * duR2 + 0.5 * dfuR2
        dswR3 = (1.0 - auR3) * duR3 + 0.5 * dfuR3

        # Backprop through Dirac swap -> backprop through Boris rotations
        dlw, dlx, dly, dlz, drwu, drxu, dryu, drzu, ds = _dirac_swap_bwd(
            lw, lx, ly, lz, rwu, rxu, ryu, rzu, s, dswL0, dswL1, dswL2, dswL3, dswR0, dswR1, dswR2, dswR3
        )
        tl.atomic_add(d_scale_s_ptr + p, ds * ths, mask=mp)
        tl.store(debs2_ptr + ebs_row + d + 3 * K + p, ds * scs * (1.0 - ths * ths), mask=mp)

        dhwL, dhxL, dhyL, dhzL, dtxL, dtyL, dtzL = _quat_double_bwd(
            hwL, hxL, hyL, hzL, txL, tyL, tzL, dlw, dlx, dly, dlz
        )
        dhwR, dhxR, dhyR, dhzR, dtxR, dtyR, dtzR = _quat_double_bwd(
            hwR, hxR, hyR, hzR, txR, tyR, tzR, drwu, drxu, dryu, drzu
        )
        tl.store(dh_ptr + h_row + d_half + cL + 0, dhwL, mask=mp)
        tl.store(dh_ptr + h_row + d_half + cL + 1, dhxL, mask=mp)
        tl.store(dh_ptr + h_row + d_half + cL + 2, dhyL, mask=mp)
        tl.store(dh_ptr + h_row + d_half + cL + 3, dhzL, mask=mp)
        tl.store(dh_ptr + h_row + d_half + cR + 0, dhwR, mask=mp)
        tl.store(dh_ptr + h_row + d_half + cR + 1, dhxR, mask=mp)
        tl.store(dh_ptr + h_row + d_half + cR + 2, dhyR, mask=mp)
        tl.store(dh_ptr + h_row + d_half + cR + 3, dhzR, mask=mp)

        tl.atomic_add(d_scale_B_ptr + gL, dtxL * thxL + dtyL * thyL + dtzL * thzL, mask=mp)
        tl.atomic_add(d_scale_B_ptr + gR, dtxR * thxR + dtyR * thyR + dtzR * thzR, mask=mp)
        tl.store(debs2_ptr + eL_off + 0, dtxL * scBL * (1.0 - thxL * thxL), mask=mp)
        tl.store(debs2_ptr + eL_off + 1, dtyL * scBL * (1.0 - thyL * thyL), mask=mp)
        tl.store(debs2_ptr + eL_off + 2, dtzL * scBL * (1.0 - thzL * thzL), mask=mp)
        tl.store(debs2_ptr + eR_off + 0, dtxR * scBR * (1.0 - thxR * thxR), mask=mp)
        tl.store(debs2_ptr + eR_off + 1, dtyR * scBR * (1.0 - thyR * thyR), mask=mp)
        tl.store(debs2_ptr + eR_off + 2, dtzR * scBR * (1.0 - thzR * thzR), mask=mp)

    # ------------------------------------------------------------------
    # Kernel 4a: Fused Bidirectional Elsässer-Helicity Retraction (grid: (B, K))
    # ------------------------------------------------------------------

    @triton.jit
    def _elsasser_bidir_fwd_kernel(
        B_ptr,
        A_ptr,
        gamma_ptr,
        I0_ptr,
        B_ret_ptr,
        A_ret_ptr,
        I_after_ptr,
        I_cur_ptr,
        scale_ptr,
        N,
        eps: tl.constexpr,
        K: tl.constexpr,
        BLOCK_N: tl.constexpr,
    ):
        pid_b = tl.program_id(0)
        pid_k = tl.program_id(1)
        offs_n = tl.arange(0, BLOCK_N)
        m = offs_n < N
        base = pid_b * (N * 2 * K) + offs_n * (2 * K) + 2 * pid_k
        inv_2N = 0.5 / N

        b0 = tl.load(B_ptr + base + 0, mask=m, other=0.0).to(tl.float32)
        b1 = tl.load(B_ptr + base + 1, mask=m, other=0.0).to(tl.float32)
        a0 = tl.load(A_ptr + base + 0, mask=m, other=0.0).to(tl.float32)
        a1 = tl.load(A_ptr + base + 1, mask=m, other=0.0).to(tl.float32)
        gH = tl.load(gamma_ptr + pid_k).to(tl.float32)
        bk_off = pid_b * K + pid_k
        i0 = tl.load(I0_ptr + bk_off).to(tl.float32)

        b2 = b0 * b0 + b1 * b1
        ba = b0 * a0 + b1 * a1
        I_cur = inv_2N * tl.sum(b2 + gH * ba, axis=0)
        scale = tl.sqrt((i0 + eps) / (I_cur + eps))
        I_after = scale * scale * I_cur

        tl.store(B_ret_ptr + base + 0, scale * b0, mask=m)
        tl.store(B_ret_ptr + base + 1, scale * b1, mask=m)
        tl.store(A_ret_ptr + base + 0, scale * a0, mask=m)
        tl.store(A_ret_ptr + base + 1, scale * a1, mask=m)
        tl.store(I_after_ptr + bk_off, I_after)
        tl.store(I_cur_ptr + bk_off, I_cur)
        tl.store(scale_ptr + bk_off, scale)

    @triton.jit
    def _elsasser_bidir_bwd_kernel(
        B_ptr,
        A_ptr,
        gamma_ptr,
        I0_ptr,
        I_cur_ptr,
        scale_ptr,
        dB_ret_ptr,
        dA_ret_ptr,
        dI_after_ptr,
        dB_ptr,
        dA_ptr,
        d_gamma_ptr,
        dI0_ptr,
        N,
        eps: tl.constexpr,
        K: tl.constexpr,
        BLOCK_N: tl.constexpr,
        HAS_DI_AFTER: tl.constexpr,
    ):
        pid_b = tl.program_id(0)
        pid_k = tl.program_id(1)
        offs_n = tl.arange(0, BLOCK_N)
        m = offs_n < N
        base = pid_b * (N * 2 * K) + offs_n * (2 * K) + 2 * pid_k
        bk_off = pid_b * K + pid_k
        inv_2N = 0.5 / N

        b0 = tl.load(B_ptr + base + 0, mask=m, other=0.0).to(tl.float32)
        b1 = tl.load(B_ptr + base + 1, mask=m, other=0.0).to(tl.float32)
        a0 = tl.load(A_ptr + base + 0, mask=m, other=0.0).to(tl.float32)
        a1 = tl.load(A_ptr + base + 1, mask=m, other=0.0).to(tl.float32)
        db0 = tl.load(dB_ret_ptr + base + 0, mask=m, other=0.0).to(tl.float32)
        db1 = tl.load(dB_ret_ptr + base + 1, mask=m, other=0.0).to(tl.float32)
        da0 = tl.load(dA_ret_ptr + base + 0, mask=m, other=0.0).to(tl.float32)
        da1 = tl.load(dA_ret_ptr + base + 1, mask=m, other=0.0).to(tl.float32)

        gH = tl.load(gamma_ptr + pid_k).to(tl.float32)
        i0 = tl.load(I0_ptr + bk_off).to(tl.float32)
        I_cur = tl.load(I_cur_ptr + bk_off).to(tl.float32)
        scale = tl.load(scale_ptr + bk_off).to(tl.float32)

        D_s = tl.sum(db0 * b0 + db1 * b1 + da0 * a0 + da1 * a1, axis=0)
        dI0 = D_s * (0.5 * scale / (i0 + eps))
        g_I = -D_s * (0.5 * scale / (I_cur + eps))
        if HAS_DI_AFTER:
            dIa = tl.load(dI_after_ptr + bk_off).to(tl.float32)
            denom = I_cur + eps
            dI0 = dI0 + dIa * (I_cur / denom)
            g_I = g_I + dIa * ((i0 + eps) * eps / (denom * denom))

        c_n = g_I * inv_2N
        tl.store(dB_ptr + base + 0, scale * db0 + c_n * (2.0 * b0 + gH * a0), mask=m)
        tl.store(dB_ptr + base + 1, scale * db1 + c_n * (2.0 * b1 + gH * a1), mask=m)
        tl.store(dA_ptr + base + 0, scale * da0 + c_n * (gH * b0), mask=m)
        tl.store(dA_ptr + base + 1, scale * da1 + c_n * (gH * b1), mask=m)
        tl.store(dI0_ptr + bk_off, dI0)
        tl.atomic_add(d_gamma_ptr + pid_k, c_n * tl.sum(b0 * a0 + b1 * a1, axis=0))

    # ------------------------------------------------------------------
    # Kernel 4b: Fused Causal 128-Dim Magnetic Shell Retraction (grid: (B * N,))
    # ------------------------------------------------------------------

    @triton.jit
    def _elsasser_causal_fwd_kernel(
        B_ptr,
        A_ptr,
        gamma_ptr,
        I0_ptr,
        B_ret_ptr,
        I_cur_ptr,
        scale_ptr,
        eps: tl.constexpr,
        K: tl.constexpr,
        BLOCK_K: tl.constexpr,
    ):
        pid = tl.program_id(0)
        offs_k = tl.arange(0, BLOCK_K)
        m = offs_k < K
        base = pid * (2 * K) + 2 * offs_k
        inv_2K = 0.5 / K

        b0 = tl.load(B_ptr + base + 0, mask=m, other=0.0).to(tl.float32)
        b1 = tl.load(B_ptr + base + 1, mask=m, other=0.0).to(tl.float32)
        a0 = tl.load(A_ptr + base + 0, mask=m, other=0.0).to(tl.float32)
        a1 = tl.load(A_ptr + base + 1, mask=m, other=0.0).to(tl.float32)
        gH = tl.load(gamma_ptr + offs_k, mask=m, other=0.0).to(tl.float32)
        i0 = tl.load(I0_ptr + pid).to(tl.float32)

        b2 = b0 * b0 + b1 * b1
        a2 = a0 * a0 + a1 * a1
        ba = b0 * a0 + b1 * a1
        hel_dens = (2.0 * b2 * ba) / (b2 + a2 + eps)
        I_cur = inv_2K * tl.sum(b2 + gH * hel_dens, axis=0)
        scale = tl.sqrt((i0 + eps) / (I_cur + eps))

        tl.store(B_ret_ptr + base + 0, scale * b0, mask=m)
        tl.store(B_ret_ptr + base + 1, scale * b1, mask=m)
        tl.store(I_cur_ptr + pid, I_cur)
        tl.store(scale_ptr + pid, scale)

    @triton.jit
    def _elsasser_causal_bwd_kernel(
        B_ptr,
        A_ptr,
        gamma_ptr,
        I0_ptr,
        I_cur_ptr,
        scale_ptr,
        dB_ret_ptr,
        dI_cur_ptr,
        dB_ptr,
        dA_ptr,
        d_gamma_ptr,
        dI0_ptr,
        eps: tl.constexpr,
        K: tl.constexpr,
        BLOCK_K: tl.constexpr,
        HAS_DI_CUR: tl.constexpr,
    ):
        pid = tl.program_id(0)
        offs_k = tl.arange(0, BLOCK_K)
        m = offs_k < K
        base = pid * (2 * K) + 2 * offs_k
        inv_2K = 0.5 / K

        b0 = tl.load(B_ptr + base + 0, mask=m, other=0.0).to(tl.float32)
        b1 = tl.load(B_ptr + base + 1, mask=m, other=0.0).to(tl.float32)
        a0 = tl.load(A_ptr + base + 0, mask=m, other=0.0).to(tl.float32)
        a1 = tl.load(A_ptr + base + 1, mask=m, other=0.0).to(tl.float32)
        db0 = tl.load(dB_ret_ptr + base + 0, mask=m, other=0.0).to(tl.float32)
        db1 = tl.load(dB_ret_ptr + base + 1, mask=m, other=0.0).to(tl.float32)
        gH = tl.load(gamma_ptr + offs_k, mask=m, other=0.0).to(tl.float32)
        i0 = tl.load(I0_ptr + pid).to(tl.float32)
        I_cur = tl.load(I_cur_ptr + pid).to(tl.float32)
        scale = tl.load(scale_ptr + pid).to(tl.float32)

        b2 = b0 * b0 + b1 * b1
        a2 = a0 * a0 + a1 * a1
        ba = b0 * a0 + b1 * a1
        inv_den = 1.0 / (b2 + a2 + eps)
        hel_dens = (2.0 * b2 * ba) * inv_den

        D_s = tl.sum(db0 * b0 + db1 * b1, axis=0)
        dI0 = D_s * (0.5 * scale / (i0 + eps))
        g_I = -D_s * (0.5 * scale / (I_cur + eps))
        if HAS_DI_CUR:
            g_I = g_I + tl.load(dI_cur_ptr + pid).to(tl.float32)

        c_k = g_I * inv_2K
        d_b2 = 1.0 + gH * (2.0 * ba * (a2 + eps) * inv_den * inv_den)
        d_ba = gH * (2.0 * b2 * inv_den)
        d_a2 = -gH * (hel_dens * inv_den)

        tl.store(dB_ptr + base + 0, scale * db0 + c_k * (2.0 * d_b2 * b0 + d_ba * a0), mask=m)
        tl.store(dB_ptr + base + 1, scale * db1 + c_k * (2.0 * d_b2 * b1 + d_ba * a1), mask=m)
        tl.store(dA_ptr + base + 0, c_k * (d_ba * b0 + 2.0 * d_a2 * a0), mask=m)
        tl.store(dA_ptr + base + 1, c_k * (d_ba * b1 + 2.0 * d_a2 * a1), mask=m)
        tl.store(dI0_ptr + pid, dI0)
        tl.atomic_add(d_gamma_ptr + offs_k, c_k * hel_dens, mask=m)

    # ------------------------------------------------------------------
    # Kernel 5: Fused 2D-Tiled Ponderomotive SwiGLU silu(2 * tanh(g / 2)) * u (arbitrary h_ff!)
    # ------------------------------------------------------------------

    @triton.jit
    def _ponderomotive_swiglu_fwd_kernel(
        gu_ptr,
        out_ptr,
        H_FF: tl.constexpr,
        BLOCK_H: tl.constexpr,
    ):
        pid_t = tl.program_id(0)
        pid_h = tl.program_id(1)
        offs = pid_h * BLOCK_H + tl.arange(0, BLOCK_H)
        m = offs < H_FF
        gu_row = pid_t * (2 * H_FF)
        g = tl.load(gu_ptr + gu_row + offs, mask=m, other=0.0).to(tl.float32)
        u = tl.load(gu_ptr + gu_row + H_FF + offs, mask=m, other=0.0).to(tl.float32)
        z = 2.0 * _tanh_safe(0.5 * g)
        s = z * tl.sigmoid(z)
        tl.store(out_ptr + pid_t * H_FF + offs, s * u, mask=m)

    @triton.jit
    def _ponderomotive_swiglu_bwd_kernel(
        gu_ptr,
        dout_ptr,
        dgu_ptr,
        H_FF: tl.constexpr,
        BLOCK_H: tl.constexpr,
    ):
        pid_t = tl.program_id(0)
        pid_h = tl.program_id(1)
        offs = pid_h * BLOCK_H + tl.arange(0, BLOCK_H)
        m = offs < H_FF
        gu_row = pid_t * (2 * H_FF)
        g = tl.load(gu_ptr + gu_row + offs, mask=m, other=0.0).to(tl.float32)
        u = tl.load(gu_ptr + gu_row + H_FF + offs, mask=m, other=0.0).to(tl.float32)
        dm = tl.load(dout_ptr + pid_t * H_FF + offs, mask=m, other=0.0).to(tl.float32)
        th = _tanh_safe(0.5 * g)
        z = 2.0 * th
        sig = tl.sigmoid(z)
        s = z * sig
        du = dm * s
        dg = dm * u * sig * (1.0 + z * (1.0 - sig)) * (1.0 - th * th)
        tl.store(dgu_ptr + gu_row + offs, dg, mask=m)
        tl.store(dgu_ptr + gu_row + H_FF + offs, du, mask=m)

    # ------------------------------------------------------------------
    # Kernel 6: Fused Attention-Curl Biot-Savart A = (Omega(P) (x) J_2) B (grid: (B, H))
    # ------------------------------------------------------------------

    @triton.jit
    def _attn_curl_fwd_kernel(
        B_ptr,
        P_ptr,
        A_ptr,
        N,
        stride_b_b,
        stride_b_n,
        stride_p_b,
        stride_p_h,
        C_HEAD: tl.constexpr,
        BLOCK_N: tl.constexpr,
        BLOCK_C: tl.constexpr,
        CAUSAL: tl.constexpr,
    ):
        pid_b = tl.program_id(0)
        pid_h = tl.program_id(1)
        offs_n = tl.arange(0, BLOCK_N)
        offs_c = tl.arange(0, BLOCK_C)
        mn = offs_n < N
        mc = offs_c < C_HEAD
        m_nn = mn[:, None] & mn[None, :]
        m_nc = mn[:, None] & mc[None, :]

        p_base = pid_b * stride_p_b + pid_h * stride_p_h
        p_offs = offs_n[:, None] * N + offs_n[None, :]
        P_tile = tl.load(P_ptr + p_base + p_offs, mask=m_nn, other=0.0).to(tl.float32)

        if CAUSAL:
            m_tril = (offs_n[None, :] < offs_n[:, None]) & m_nn
            Omega = tl.where(m_tril, P_tile, 0.0)
        else:
            col_sum = tl.sum(P_tile, axis=0)
            inv_d = 1.0 / (1.0 + col_sum)
            M_tile = P_tile * inv_d[None, :]
            Omega = 0.5 * (M_tile - tl.trans(M_tile))

        # On-the-fly J_2 symplectic rotation: (B_y, -B_x) via pair swap
        b_base = pid_b * stride_b_b + pid_h * C_HEAD
        is_even = (offs_c % 2) == 0
        c_swap = tl.where(is_even, offs_c + 1, offs_c - 1)
        j2_sign = tl.where(is_even, 1.0, -1.0)
        b_vals = tl.load(
            B_ptr + b_base + offs_n[:, None] * stride_b_n + c_swap[None, :],
            mask=m_nc,
            other=0.0,
        ).to(tl.float32)
        JBh = b_vals * j2_sign[None, :]

        Ah = tl.dot(Omega, JBh, input_precision="ieee")
        tl.store(
            A_ptr + b_base + offs_n[:, None] * stride_b_n + offs_c[None, :],
            Ah,
            mask=m_nc,
        )

    @triton.jit
    def _attn_curl_bwd_kernel(
        B_ptr,
        P_ptr,
        dA_ptr,
        dB_ptr,
        dP_ptr,
        N,
        stride_b_b,
        stride_b_n,
        stride_p_b,
        stride_p_h,
        C_HEAD: tl.constexpr,
        BLOCK_N: tl.constexpr,
        BLOCK_C: tl.constexpr,
        CAUSAL: tl.constexpr,
    ):
        pid_b = tl.program_id(0)
        pid_h = tl.program_id(1)
        offs_n = tl.arange(0, BLOCK_N)
        offs_c = tl.arange(0, BLOCK_C)
        mn = offs_n < N
        mc = offs_c < C_HEAD
        m_nn = mn[:, None] & mn[None, :]
        m_nc = mn[:, None] & mc[None, :]

        p_base = pid_b * stride_p_b + pid_h * stride_p_h
        p_offs = offs_n[:, None] * N + offs_n[None, :]
        P_tile = tl.load(P_ptr + p_base + p_offs, mask=m_nn, other=0.0).to(tl.float32)

        b_base = pid_b * stride_b_b + pid_h * C_HEAD
        is_even = (offs_c % 2) == 0
        c_swap = tl.where(is_even, offs_c + 1, offs_c - 1)
        j2_sign = tl.where(is_even, 1.0, -1.0)

        dAh = tl.load(
            dA_ptr + b_base + offs_n[:, None] * stride_b_n + offs_c[None, :],
            mask=m_nc,
            other=0.0,
        ).to(tl.float32)

        if CAUSAL:
            m_tril = (offs_n[None, :] < offs_n[:, None]) & m_nn
            Omega = tl.where(m_tril, P_tile, 0.0)
            G = tl.dot(tl.trans(Omega), dAh, input_precision="ieee")
            tl.store(
                dB_ptr + b_base + offs_n[:, None] * stride_b_n + c_swap[None, :],
                G * j2_sign[None, :],
                mask=m_nc,
            )
            b_vals = tl.load(
                B_ptr + b_base + offs_n[:, None] * stride_b_n + c_swap[None, :],
                mask=m_nc,
                other=0.0,
            ).to(tl.float32)
            JBh = b_vals * j2_sign[None, :]
            dOmega = tl.dot(dAh, tl.trans(JBh), input_precision="ieee")
            dP = tl.where(m_tril, dOmega, 0.0)
            tl.store(dP_ptr + p_base + p_offs, dP, mask=m_nn)
        else:
            col_sum = tl.sum(P_tile, axis=0)
            inv_d = 1.0 / (1.0 + col_sum)
            M_tile = P_tile * inv_d[None, :]
            Omega = 0.5 * (M_tile - tl.trans(M_tile))
            # Compute dB first so Omega dies before dOmega is allocated (saves 64 regs/thread at N=81!)
            G = tl.dot(tl.trans(Omega), dAh, input_precision="ieee")
            tl.store(
                dB_ptr + b_base + offs_n[:, None] * stride_b_n + c_swap[None, :],
                G * j2_sign[None, :],
                mask=m_nc,
            )
            b_vals = tl.load(
                B_ptr + b_base + offs_n[:, None] * stride_b_n + c_swap[None, :],
                mask=m_nc,
                other=0.0,
            ).to(tl.float32)
            JBh = b_vals * j2_sign[None, :]
            dOmega = tl.dot(dAh, tl.trans(JBh), input_precision="ieee")
            dM = 0.5 * (dOmega - tl.trans(dOmega))
            dot_col = tl.sum(dM * M_tile, axis=0)
            dP = (dM - dot_col[None, :]) * inv_d[None, :]
            tl.store(dP_ptr + p_base + p_offs, dP, mask=m_nn)


# ----------------------------------------------------------------------
# PyTorch Autograd Function Wrappers
# ----------------------------------------------------------------------


class _TritonBorisDiracRotSwapFn(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        h: Tensor,
        ebs_rot: Tensor,
        scale_B: Tensor,
        scale_s: Tensor,
        t_ext: Optional[Tensor],
        s_ext: Optional[Tensor],
    ) -> Tuple[Tensor, Tensor]:
        orig_shape = h.shape
        Bsz, N, d = orig_shape
        T = Bsz * N
        d_half = d // 2
        K_B = d_half // 4
        K = 2 * K_B
        Mu = K_B // 2
        n_fast = (3 * Mu) // 4
        n_slow = Mu - n_fast

        h_2d = h.contiguous().view(T, d)
        ebs_2d = _as_row_strided_2d(ebs_rot, Bsz, N, 3 * K + Mu)
        scB_1d = scale_B.contiguous().view(K)
        scs_1d = scale_s.contiguous().view(Mu)

        has_text = t_ext is not None
        has_sext = s_ext is not None
        t_ext_2d = t_ext.contiguous().view(T, 3 * K) if has_text else h_2d
        s_ext_2d = s_ext.contiguous().view(T, Mu) if has_sext else h_2d

        out_B_rot = torch.empty((T, d_half), device=h.device, dtype=h.dtype)
        out_u_sw = torch.empty((T, d_half), device=h.device, dtype=h.dtype)

        _boris_dirac_rot_swap_fwd_kernel[(T,)](
            h_2d,
            ebs_2d,
            scB_1d,
            scs_1d,
            t_ext_2d,
            s_ext_2d,
            out_B_rot,
            out_u_sw,
            ebs_2d.stride(0),
            K_B=K_B,
            K=K,
            Mu=Mu,
            N_FAST=n_fast,
            N_SLOW=n_slow,
            BLOCK_KB=triton.next_power_of_2(K_B),
            BLOCK_MU=triton.next_power_of_2(Mu),
            HAS_TEXT=has_text,
            HAS_SEXT=has_sext,
            num_warps=2 if K_B <= 32 else 4,
        )

        ctx.save_for_backward(
            h_2d,
            ebs_2d,
            scB_1d,
            scs_1d,
            t_ext_2d if has_text else None,
            s_ext_2d if has_sext else None,
        )
        ctx.meta = (Bsz, N, d, K_B, K, Mu, n_fast, n_slow, has_text, has_sext, t_ext.shape if has_text else None, s_ext.shape if has_sext else None)
        return out_B_rot.view(Bsz, N, d_half), out_u_sw.view(Bsz, N, d_half)

    @staticmethod
    def backward(ctx, dB_rot: Tensor, du_sw: Tensor):
        h_2d, ebs_2d, scB_1d, scs_1d, t_ext_2d, s_ext_2d = ctx.saved_tensors
        Bsz, N, d, K_B, K, Mu, n_fast, n_slow, has_text, has_sext, text_shape, sext_shape = ctx.meta
        T = Bsz * N
        d_half = d // 2

        dB_2d = dB_rot.contiguous().view(T, d_half) if dB_rot is not None else torch.zeros((T, d_half), device=h_2d.device, dtype=h_2d.dtype)
        du_2d = du_sw.contiguous().view(T, d_half) if du_sw is not None else torch.zeros((T, d_half), device=h_2d.device, dtype=h_2d.dtype)
        dh = torch.empty_like(h_2d)
        debs_rot = torch.empty((T, 3 * K + Mu), device=h_2d.device, dtype=ebs_2d.dtype)
        d_scale_B = torch.zeros((K,), device=h_2d.device, dtype=torch.float32)
        d_scale_s = torch.zeros((Mu,), device=h_2d.device, dtype=torch.float32)
        dt_ext = torch.empty((T, 3 * K), device=h_2d.device, dtype=t_ext_2d.dtype) if has_text else h_2d
        ds_ext = torch.empty((T, Mu), device=h_2d.device, dtype=s_ext_2d.dtype) if has_sext else h_2d

        _boris_dirac_rot_swap_bwd_kernel[(T,)](
            h_2d,
            ebs_2d,
            scB_1d,
            scs_1d,
            t_ext_2d if has_text else h_2d,
            s_ext_2d if has_sext else h_2d,
            dB_2d,
            du_2d,
            dh,
            debs_rot,
            d_scale_B,
            d_scale_s,
            dt_ext,
            ds_ext,
            ebs_2d.stride(0),
            K_B=K_B,
            K=K,
            Mu=Mu,
            N_FAST=n_fast,
            N_SLOW=n_slow,
            BLOCK_KB=triton.next_power_of_2(K_B),
            BLOCK_MU=triton.next_power_of_2(Mu),
            HAS_TEXT=has_text,
            HAS_SEXT=has_sext,
            num_warps=2 if K_B <= 32 else 4,
        )

        return (
            dh.view(Bsz, N, d),
            debs_rot.view(Bsz, N, 3 * K + Mu),
            d_scale_B.to(scB_1d.dtype),
            d_scale_s.to(scs_1d.dtype),
            dt_ext.view(text_shape) if has_text else None,
            ds_ext.view(sext_shape) if has_sext else None,
        )


class _TritonETDDrive128Fn(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        x: Tensor,
        F_in: Tensor,
        A_in: Tensor,
        alpha: Tensor,
        kappa: Tensor,
        E_ext: Optional[Tensor],
        b: Optional[Tensor],
        v_adv: Optional[Tensor],
        v_g: Optional[Tensor],
        c_s: float,
    ) -> Tensor:
        Bsz, N, d_half = x.shape
        T = Bsz * N
        K = d_half // 2

        x_2d = x.contiguous().view(T, d_half)
        F_2d = _as_row_strided_2d(F_in, Bsz, N, d_half)
        A_2d = A_in.contiguous().view(T, d_half)
        alp_1d = alpha.contiguous().view(d_half)
        kap_1d = kappa.contiguous().view(K)

        has_ext = (E_ext is not None) and (b is not None)
        has_vadv = (v_adv is not None) and (v_g is not None)
        ext_2d = _as_row_strided_2d(E_ext, Bsz, N, d_half) if has_ext else x_2d
        b_1d = b.contiguous().view(d_half) if has_ext else alp_1d
        v_2d = _as_row_strided_2d(v_adv, Bsz, N, d_half) if has_vadv else x_2d
        vg_1d = v_g.contiguous().view(d_half) if has_vadv else alp_1d

        out = torch.empty((T, d_half), device=x.device, dtype=x.dtype)
        _etd_drive_128_fwd_kernel[(T,)](
            x_2d,
            F_2d,
            A_2d,
            alp_1d,
            kap_1d,
            ext_2d,
            b_1d,
            v_2d,
            vg_1d,
            out,
            F_2d.stride(0),
            ext_2d.stride(0),
            v_2d.stride(0),
            c_s=float(c_s),
            inv_cs=1.0 / float(c_s),
            D_HALF=d_half,
            BLOCK_D=triton.next_power_of_2(d_half),
            HAS_EXT=has_ext,
            HAS_VADV=has_vadv,
            num_warps=4,
        )

        ctx.save_for_backward(
            x_2d,
            F_2d,
            A_2d,
            alp_1d,
            kap_1d,
            ext_2d if has_ext else None,
            b_1d if has_ext else None,
            v_2d if has_vadv else None,
            vg_1d if has_vadv else None,
        )
        ctx.meta = (Bsz, N, d_half, K, float(c_s), has_ext, has_vadv)
        return out.view(Bsz, N, d_half)

    @staticmethod
    def backward(ctx, dout: Tensor):
        x_2d, F_2d, A_2d, alp_1d, kap_1d, ext_2d, b_1d, v_2d, vg_1d = ctx.saved_tensors
        Bsz, N, d_half, K, c_s, has_ext, has_vadv = ctx.meta
        T = Bsz * N

        dout_2d = dout.contiguous().view(T, d_half)
        dx = torch.empty_like(x_2d)
        dF = torch.empty((T, d_half), device=x_2d.device, dtype=F_2d.dtype)
        dA = torch.empty_like(A_2d)
        d_alpha = torch.zeros((d_half,), device=x_2d.device, dtype=torch.float32)
        d_kappa_d = torch.zeros((d_half,), device=x_2d.device, dtype=torch.float32)
        dext = torch.empty((T, d_half), device=x_2d.device, dtype=ext_2d.dtype) if has_ext else x_2d
        d_b = torch.zeros((d_half,), device=x_2d.device, dtype=torch.float32) if has_ext else d_alpha
        dvadv = torch.empty((T, d_half), device=x_2d.device, dtype=v_2d.dtype) if has_vadv else x_2d
        d_vg = torch.zeros((d_half,), device=x_2d.device, dtype=torch.float32) if has_vadv else d_alpha

        _etd_drive_128_bwd_kernel[(T,)](
            x_2d,
            F_2d,
            A_2d,
            alp_1d,
            kap_1d,
            ext_2d if has_ext else x_2d,
            b_1d if has_ext else alp_1d,
            v_2d if has_vadv else x_2d,
            vg_1d if has_vadv else alp_1d,
            dout_2d,
            dx,
            dF,
            dA,
            d_alpha,
            d_kappa_d,
            dext,
            d_b,
            dvadv,
            d_vg,
            F_2d.stride(0),
            ext_2d.stride(0) if has_ext else d_half,
            v_2d.stride(0) if has_vadv else d_half,
            c_s=c_s,
            inv_cs=1.0 / c_s,
            D_HALF=d_half,
            BLOCK_D=triton.next_power_of_2(d_half),
            HAS_EXT=has_ext,
            HAS_VADV=has_vadv,
            num_warps=4,
        )

        d_kappa = d_kappa_d.view(K, 2).sum(dim=-1).to(kap_1d.dtype)
        return (
            dx.view(Bsz, N, d_half),
            dF.view(Bsz, N, d_half),
            dA.view(Bsz, N, d_half),
            d_alpha.to(alp_1d.dtype),
            d_kappa,
            dext.view(Bsz, N, d_half) if has_ext else None,
            d_b.to(b_1d.dtype) if has_ext else None,
            dvadv.view(Bsz, N, d_half) if has_vadv else None,
            d_vg.to(vg_1d.dtype) if has_vadv else None,
            None,
        )


class _TritonBorisDiracETDStepFn(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        h_mid: Tensor,
        ebs2: Tensor,
        eta_B2: Tensor,
        b_B2: Optional[Tensor],
        au2: Tensor,
        b_u2: Optional[Tensor],
        scale_B2: Tensor,
        scale_s2: Tensor,
        E_ext: Optional[Tensor],
        c_s: float,
    ) -> Tuple[Tensor, Tensor]:
        Bsz, N, d = h_mid.shape
        T = Bsz * N
        d_half = d // 2
        K_B = d_half // 4
        K = 2 * K_B
        Mu = K_B // 2
        n_fast = (3 * Mu) // 4
        n_slow = Mu - n_fast
        out_ebs = d + 3 * K + Mu

        h_2d = h_mid.contiguous().view(T, d)
        ebs_2d = ebs2.contiguous().view(T, out_ebs)
        eta_1d = eta_B2.contiguous().view(d_half)
        au_1d = au2.contiguous().view(d_half)
        scB_1d = scale_B2.contiguous().view(K)
        scs_1d = scale_s2.contiguous().view(Mu)

        has_ext = (E_ext is not None) and (b_B2 is not None) and (b_u2 is not None)
        ext_2d = E_ext.contiguous().view(T, d) if has_ext else h_2d
        bB_1d = b_B2.contiguous().view(d_half) if has_ext else eta_1d
        bu_1d = b_u2.contiguous().view(d_half) if has_ext else au_1d

        out_B_cand = torch.empty((T, d_half), device=h_mid.device, dtype=h_mid.dtype)
        out_u_next = torch.empty((T, d_half), device=h_mid.device, dtype=h_mid.dtype)

        _boris_dirac_etd_step_fwd_kernel[(T,)](
            h_2d,
            ebs_2d,
            eta_1d,
            bB_1d,
            au_1d,
            bu_1d,
            scB_1d,
            scs_1d,
            ext_2d,
            out_B_cand,
            out_u_next,
            c_s=float(c_s),
            inv_cs=1.0 / float(c_s),
            K_B=K_B,
            K=K,
            Mu=Mu,
            N_FAST=n_fast,
            N_SLOW=n_slow,
            BLOCK_KB=triton.next_power_of_2(K_B),
            BLOCK_MU=triton.next_power_of_2(Mu),
            HAS_EXT=has_ext,
            num_warps=2 if K_B <= 32 else 4,
        )

        ctx.save_for_backward(
            h_2d,
            ebs_2d,
            eta_1d,
            bB_1d if has_ext else None,
            au_1d,
            bu_1d if has_ext else None,
            scB_1d,
            scs_1d,
            ext_2d if has_ext else None,
        )
        ctx.meta = (Bsz, N, d, K_B, K, Mu, n_fast, n_slow, float(c_s), has_ext)
        return out_B_cand.view(Bsz, N, d_half), out_u_next.view(Bsz, N, d_half)

    @staticmethod
    def backward(ctx, dB_cand: Tensor, du_next: Tensor):
        h_2d, ebs_2d, eta_1d, bB_1d, au_1d, bu_1d, scB_1d, scs_1d, ext_2d = ctx.saved_tensors
        Bsz, N, d, K_B, K, Mu, n_fast, n_slow, c_s, has_ext = ctx.meta
        T = Bsz * N
        d_half = d // 2
        out_ebs = d + 3 * K + Mu

        dBc_2d = dB_cand.contiguous().view(T, d_half) if dB_cand is not None else torch.zeros((T, d_half), device=h_2d.device, dtype=h_2d.dtype)
        dun_2d = du_next.contiguous().view(T, d_half) if du_next is not None else torch.zeros((T, d_half), device=h_2d.device, dtype=h_2d.dtype)
        dh = torch.empty_like(h_2d)
        debs2 = torch.empty_like(ebs_2d)
        d_eta_B = torch.zeros((d_half,), device=h_2d.device, dtype=torch.float32)
        d_au = torch.zeros((d_half,), device=h_2d.device, dtype=torch.float32)
        d_scale_B = torch.zeros((K,), device=h_2d.device, dtype=torch.float32)
        d_scale_s = torch.zeros((Mu,), device=h_2d.device, dtype=torch.float32)
        d_b_B = torch.zeros((d_half,), device=h_2d.device, dtype=torch.float32) if has_ext else d_eta_B
        d_b_u = torch.zeros((d_half,), device=h_2d.device, dtype=torch.float32) if has_ext else d_au
        dE_ext = torch.empty((T, d), device=h_2d.device, dtype=ext_2d.dtype) if has_ext else h_2d

        _boris_dirac_etd_step_bwd_kernel[(T,)](
            h_2d,
            ebs_2d,
            eta_1d,
            bB_1d if has_ext else eta_1d,
            au_1d,
            bu_1d if has_ext else au_1d,
            scB_1d,
            scs_1d,
            ext_2d if has_ext else h_2d,
            dBc_2d,
            dun_2d,
            dh,
            debs2,
            d_eta_B,
            d_b_B,
            d_au,
            d_b_u,
            d_scale_B,
            d_scale_s,
            dE_ext,
            c_s=c_s,
            inv_cs=1.0 / c_s,
            K_B=K_B,
            K=K,
            Mu=Mu,
            N_FAST=n_fast,
            N_SLOW=n_slow,
            BLOCK_KB=triton.next_power_of_2(K_B),
            BLOCK_MU=triton.next_power_of_2(Mu),
            HAS_EXT=has_ext,
            num_warps=2 if K_B <= 32 else 4,
        )

        return (
            dh.view(Bsz, N, d),
            debs2.view(Bsz, N, out_ebs),
            d_eta_B.to(eta_1d.dtype),
            d_b_B.to(bB_1d.dtype) if has_ext else None,
            d_au.to(au_1d.dtype),
            d_b_u.to(bu_1d.dtype) if has_ext else None,
            d_scale_B.to(scB_1d.dtype),
            d_scale_s.to(scs_1d.dtype),
            dE_ext.view(Bsz, N, d) if has_ext else None,
            None,
        )


class _TritonElsasserBidirFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, B_cand: Tensor, A_cand: Tensor, gamma_H: Tensor, I0: Tensor, eps: float):
        Bsz, N, K, _ = B_cand.shape
        B_c = B_cand.contiguous()
        A_c = A_cand.contiguous()
        gH_c = gamma_H.contiguous().view(K)
        I0_c = I0.contiguous().view(Bsz, K)

        B_ret = torch.empty_like(B_c)
        A_ret = torch.empty_like(A_c)
        I_after = torch.empty((Bsz, K), device=B_c.device, dtype=torch.float32)
        I_cur = torch.empty((Bsz, K), device=B_c.device, dtype=torch.float32)
        scale = torch.empty((Bsz, K), device=B_c.device, dtype=torch.float32)

        block_n = max(16, triton.next_power_of_2(N))
        _elsasser_bidir_fwd_kernel[(Bsz, K)](
            B_c,
            A_c,
            gH_c,
            I0_c,
            B_ret,
            A_ret,
            I_after,
            I_cur,
            scale,
            N,
            eps=float(eps),
            K=K,
            BLOCK_N=block_n,
            num_warps=2 if block_n <= 128 else 4,
        )
        ctx.save_for_backward(B_c, A_c, gH_c, I0_c, I_cur, scale)
        ctx.meta = (Bsz, N, K, float(eps), block_n)
        return B_ret, A_ret, I_after.to(B_c.dtype)

    @staticmethod
    def backward(ctx, dB_ret: Tensor, dA_ret: Tensor, dI_after: Optional[Tensor]):
        B_c, A_c, gH_c, I0_c, I_cur, scale = ctx.saved_tensors
        Bsz, N, K, eps, block_n = ctx.meta

        dB_r = dB_ret.contiguous() if dB_ret is not None else torch.zeros_like(B_c)
        dA_r = dA_ret.contiguous() if dA_ret is not None else torch.zeros_like(A_c)
        has_dIa = dI_after is not None
        dIa_c = dI_after.contiguous().view(Bsz, K) if has_dIa else I_cur

        dB = torch.empty_like(B_c)
        dA = torch.empty_like(A_c)
        d_gamma = torch.zeros((K,), device=B_c.device, dtype=torch.float32)
        dI0 = torch.empty((Bsz, K), device=B_c.device, dtype=I0_c.dtype)

        _elsasser_bidir_bwd_kernel[(Bsz, K)](
            B_c,
            A_c,
            gH_c,
            I0_c,
            I_cur,
            scale,
            dB_r,
            dA_r,
            dIa_c,
            dB,
            dA,
            d_gamma,
            dI0,
            N,
            eps=eps,
            K=K,
            BLOCK_N=block_n,
            HAS_DI_AFTER=has_dIa,
            num_warps=2 if block_n <= 128 else 4,
        )
        return dB, dA, d_gamma.to(gH_c.dtype), dI0, None


class _TritonElsasserCausalFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, B_cand: Tensor, A_cand: Tensor, gamma_H: Tensor, I0: Tensor, eps: float):
        Bsz, N, K, _ = B_cand.shape
        T = Bsz * N
        B_c = B_cand.contiguous()
        A_c = A_cand.contiguous()
        gH_c = gamma_H.contiguous().view(K)
        I0_c = I0.contiguous().view(T)

        B_ret = torch.empty_like(B_c)
        I_cur = torch.empty((T,), device=B_c.device, dtype=torch.float32)
        scale = torch.empty((T,), device=B_c.device, dtype=torch.float32)

        block_k = triton.next_power_of_2(K)
        _elsasser_causal_fwd_kernel[(T,)](
            B_c,
            A_c,
            gH_c,
            I0_c,
            B_ret,
            I_cur,
            scale,
            eps=float(eps),
            K=K,
            BLOCK_K=block_k,
            num_warps=2 if block_k <= 128 else 4,
        )
        ctx.save_for_backward(B_c, A_c, gH_c, I0_c, I_cur, scale)
        ctx.meta = (Bsz, N, K, float(eps), block_k)
        return B_ret, I_cur.view(Bsz, N).to(B_c.dtype)

    @staticmethod
    def backward(ctx, dB_ret: Tensor, dI_cur: Optional[Tensor]):
        B_c, A_c, gH_c, I0_c, I_cur, scale = ctx.saved_tensors
        Bsz, N, K, eps, block_k = ctx.meta
        T = Bsz * N

        dB_r = dB_ret.contiguous() if dB_ret is not None else torch.zeros_like(B_c)
        has_dIc = dI_cur is not None
        dIc_c = dI_cur.contiguous().view(T) if has_dIc else I_cur

        dB = torch.empty_like(B_c)
        dA = torch.empty_like(A_c)
        d_gamma = torch.zeros((K,), device=B_c.device, dtype=torch.float32)
        dI0 = torch.empty((T,), device=B_c.device, dtype=I0_c.dtype)

        _elsasser_causal_bwd_kernel[(T,)](
            B_c,
            A_c,
            gH_c,
            I0_c,
            I_cur,
            scale,
            dB_r,
            dIc_c,
            dB,
            dA,
            d_gamma,
            dI0,
            eps=eps,
            K=K,
            BLOCK_K=block_k,
            HAS_DI_CUR=has_dIc,
            num_warps=2 if block_k <= 128 else 4,
        )
        return dB, dA, d_gamma.to(gH_c.dtype), dI0.view(Bsz, N), None


class _TritonPonderomotiveSwiGLUFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, gu: Tensor) -> Tensor:
        Bsz, N, two_h = gu.shape
        h_ff = two_h // 2
        T = Bsz * N
        gu_2d = gu.contiguous().view(T, two_h)
        out = torch.empty((T, h_ff), device=gu.device, dtype=gu.dtype)
        block_h = 256
        grid = (T, triton.cdiv(h_ff, block_h))
        _ponderomotive_swiglu_fwd_kernel[grid](
            gu_2d,
            out,
            H_FF=h_ff,
            BLOCK_H=block_h,
            num_warps=4,
        )
        ctx.save_for_backward(gu_2d)
        ctx.meta = (Bsz, N, h_ff, block_h)
        return out.view(Bsz, N, h_ff)

    @staticmethod
    def backward(ctx, dout: Tensor):
        (gu_2d,) = ctx.saved_tensors
        Bsz, N, h_ff, block_h = ctx.meta
        T = Bsz * N
        dout_2d = dout.contiguous().view(T, h_ff)
        dgu = torch.empty_like(gu_2d)
        grid = (T, triton.cdiv(h_ff, block_h))
        _ponderomotive_swiglu_bwd_kernel[grid](
            gu_2d,
            dout_2d,
            dgu,
            H_FF=h_ff,
            BLOCK_H=block_h,
            num_warps=4,
        )
        return dgu.view(Bsz, N, 2 * h_ff)


class _TritonAttnCurlBiotSavartFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, B_in: Tensor, P: Tensor, n_heads: int, causal: bool) -> Tensor:
        orig_shape = B_in.shape
        Bsz, N = orig_shape[0], orig_shape[1]
        if B_in.ndim == 4:
            K = orig_shape[2]
            d_half = 2 * K
        else:
            d_half = orig_shape[2]
            K = d_half // 2
        Kh = K // n_heads
        c_head = 2 * Kh

        B_c = B_in.contiguous().view(Bsz, N, d_half)
        P_c = P.contiguous()
        A_out = torch.empty((Bsz, N, d_half), device=B_c.device, dtype=B_c.dtype)

        block_n = max(16, triton.next_power_of_2(N))
        block_c = max(16, triton.next_power_of_2(c_head))
        nw = 4 if block_n <= 64 else 8

        _attn_curl_fwd_kernel[(Bsz, n_heads)](
            B_c,
            P_c,
            A_out,
            N,
            N * d_half,
            d_half,
            n_heads * N * N,
            N * N,
            C_HEAD=c_head,
            BLOCK_N=block_n,
            BLOCK_C=block_c,
            CAUSAL=causal,
            num_warps=nw,
        )
        ctx.save_for_backward(B_c, P_c)
        ctx.meta = (orig_shape, Bsz, N, K, d_half, n_heads, c_head, block_n, block_c, nw, causal)
        return A_out.view(Bsz, N, K, 2)

    @staticmethod
    def backward(ctx, dA: Tensor):
        B_c, P_c = ctx.saved_tensors
        orig_shape, Bsz, N, K, d_half, n_heads, c_head, block_n, block_c, nw, causal = ctx.meta

        dA_c = dA.contiguous().view(Bsz, N, d_half) if dA is not None else torch.zeros_like(B_c)
        dB = torch.empty_like(B_c)
        dP = torch.empty_like(P_c)

        _attn_curl_bwd_kernel[(Bsz, n_heads)](
            B_c,
            P_c,
            dA_c,
            dB,
            dP,
            N,
            N * d_half,
            d_half,
            n_heads * N * N,
            N * N,
            C_HEAD=c_head,
            BLOCK_N=block_n,
            BLOCK_C=block_c,
            CAUSAL=causal,
            num_warps=nw,
        )
        return dB.view(orig_shape), dP, None, None


# ----------------------------------------------------------------------
# Zero-Graph-Break torch.library.custom_op Registrations (PyTorch >= 2.4 / 2.16)
# ----------------------------------------------------------------------

if HAS_CUSTOM_OP:

    # --- Op 1: Sub-step 1 Boris Rotation + Within-Species u Dirac Swap ---

    @torch.library.custom_op("plasma_ops::boris_dirac_rot_swap_fwd", mutates_args=())
    def _op_boris_dirac_rot_swap_fwd(
        h: torch.Tensor,
        ebs_rot: torch.Tensor,
        scale_B: torch.Tensor,
        scale_s: torch.Tensor,
        t_ext: Optional[torch.Tensor],
        s_ext: Optional[torch.Tensor],
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        Bsz, N, d = h.shape
        T = Bsz * N
        d_half = d // 2
        K_B = d_half // 4
        K = 2 * K_B
        Mu = K_B // 2
        n_fast = (3 * Mu) // 4
        n_slow = Mu - n_fast

        h_2d = h.contiguous().view(T, d)
        ebs_2d = _as_row_strided_2d(ebs_rot, Bsz, N, 3 * K + Mu)
        scB_1d = scale_B.contiguous().view(K)
        scs_1d = scale_s.contiguous().view(Mu)

        has_text = t_ext is not None
        has_sext = s_ext is not None
        t_ext_2d = t_ext.contiguous().view(T, 3 * K) if has_text else h_2d
        s_ext_2d = s_ext.contiguous().view(T, Mu) if has_sext else h_2d

        out_B_rot = torch.empty((T, d_half), device=h.device, dtype=h.dtype)
        out_u_sw = torch.empty((T, d_half), device=h.device, dtype=h.dtype)

        _boris_dirac_rot_swap_fwd_kernel[(T,)](
            h_2d,
            ebs_2d,
            scB_1d,
            scs_1d,
            t_ext_2d,
            s_ext_2d,
            out_B_rot,
            out_u_sw,
            ebs_2d.stride(0),
            K_B=K_B,
            K=K,
            Mu=Mu,
            N_FAST=n_fast,
            N_SLOW=n_slow,
            BLOCK_KB=triton.next_power_of_2(K_B),
            BLOCK_MU=triton.next_power_of_2(Mu),
            HAS_TEXT=has_text,
            HAS_SEXT=has_sext,
            num_warps=2 if K_B <= 32 else 4,
        )
        return out_B_rot.view(Bsz, N, d_half), out_u_sw.view(Bsz, N, d_half)

    @_op_boris_dirac_rot_swap_fwd.register_fake
    def _(
        h: torch.Tensor,
        ebs_rot: torch.Tensor,
        scale_B: torch.Tensor,
        scale_s: torch.Tensor,
        t_ext: Optional[torch.Tensor],
        s_ext: Optional[torch.Tensor],
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        Bsz, N, d = h.shape
        d_half = d // 2
        return h.new_empty((Bsz, N, d_half)), h.new_empty((Bsz, N, d_half))

    @torch.library.custom_op("plasma_ops::boris_dirac_rot_swap_bwd", mutates_args=())
    def _op_boris_dirac_rot_swap_bwd(
        h: torch.Tensor,
        ebs_rot: torch.Tensor,
        scale_B: torch.Tensor,
        scale_s: torch.Tensor,
        t_ext: Optional[torch.Tensor],
        s_ext: Optional[torch.Tensor],
        dB_rot: Optional[torch.Tensor],
        du_sw: Optional[torch.Tensor],
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        Bsz, N, d = h.shape
        T = Bsz * N
        d_half = d // 2
        K_B = d_half // 4
        K = 2 * K_B
        Mu = K_B // 2
        n_fast = (3 * Mu) // 4
        n_slow = Mu - n_fast

        h_2d = h.contiguous().view(T, d)
        ebs_2d = _as_row_strided_2d(ebs_rot, Bsz, N, 3 * K + Mu)
        scB_1d = scale_B.contiguous().view(K)
        scs_1d = scale_s.contiguous().view(Mu)

        has_text = t_ext is not None
        has_sext = s_ext is not None
        t_ext_2d = t_ext.contiguous().view(T, 3 * K) if has_text else h_2d
        s_ext_2d = s_ext.contiguous().view(T, Mu) if has_sext else h_2d

        dB_2d = dB_rot.contiguous().view(T, d_half) if dB_rot is not None else torch.zeros((T, d_half), device=h.device, dtype=h.dtype)
        du_2d = du_sw.contiguous().view(T, d_half) if du_sw is not None else torch.zeros((T, d_half), device=h.device, dtype=h.dtype)

        dh = torch.empty_like(h_2d)
        debs_rot = torch.empty((T, 3 * K + Mu), device=h.device, dtype=ebs_rot.dtype)
        d_scale_B = torch.zeros((K,), device=h.device, dtype=torch.float32)
        d_scale_s = torch.zeros((Mu,), device=h.device, dtype=torch.float32)
        dt_ext = torch.empty((T, 3 * K), device=h.device, dtype=t_ext.dtype) if has_text else torch.empty((0,), device=h.device, dtype=h.dtype)
        ds_ext = torch.empty((T, Mu), device=h.device, dtype=s_ext.dtype) if has_sext else torch.empty((0,), device=h.device, dtype=h.dtype)

        _boris_dirac_rot_swap_bwd_kernel[(T,)](
            h_2d,
            ebs_2d,
            scB_1d,
            scs_1d,
            t_ext_2d,
            s_ext_2d,
            dB_2d,
            du_2d,
            dh,
            debs_rot,
            d_scale_B,
            d_scale_s,
            dt_ext if has_text else h_2d,
            ds_ext if has_sext else h_2d,
            ebs_2d.stride(0),
            K_B=K_B,
            K=K,
            Mu=Mu,
            N_FAST=n_fast,
            N_SLOW=n_slow,
            BLOCK_KB=triton.next_power_of_2(K_B),
            BLOCK_MU=triton.next_power_of_2(Mu),
            HAS_TEXT=has_text,
            HAS_SEXT=has_sext,
            num_warps=2 if K_B <= 32 else 4,
        )
        return (
            dh.view(Bsz, N, d),
            debs_rot.view(ebs_rot.shape),
            d_scale_B.to(scale_B.dtype).view(scale_B.shape),
            d_scale_s.to(scale_s.dtype).view(scale_s.shape),
            dt_ext.view(t_ext.shape) if has_text else dt_ext,
            ds_ext.view(s_ext.shape) if has_sext else ds_ext,
        )

    @_op_boris_dirac_rot_swap_bwd.register_fake
    def _(
        h: torch.Tensor,
        ebs_rot: torch.Tensor,
        scale_B: torch.Tensor,
        scale_s: torch.Tensor,
        t_ext: Optional[torch.Tensor],
        s_ext: Optional[torch.Tensor],
        dB_rot: Optional[torch.Tensor],
        du_sw: Optional[torch.Tensor],
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        return (
            h.new_empty(h.shape),
            ebs_rot.new_empty(ebs_rot.shape),
            scale_B.new_empty(scale_B.shape),
            scale_s.new_empty(scale_s.shape),
            t_ext.new_empty(t_ext.shape) if t_ext is not None else h.new_empty((0,)),
            s_ext.new_empty(s_ext.shape) if s_ext is not None else h.new_empty((0,)),
        )

    def _setup_boris_dirac_rot_swap(ctx, inputs, output):
        h, ebs_rot, scale_B, scale_s, t_ext, s_ext = inputs
        ctx.has_text = t_ext is not None
        ctx.has_sext = s_ext is not None
        saved = [h, ebs_rot, scale_B, scale_s]
        if ctx.has_text:
            saved.append(t_ext)
        if ctx.has_sext:
            saved.append(s_ext)
        ctx.save_for_backward(*saved)

    def _bwd_boris_dirac_rot_swap(ctx, dB_rot, du_sw):
        saved = ctx.saved_tensors
        h, ebs_rot, scale_B, scale_s = saved[0], saved[1], saved[2], saved[3]
        idx = 4
        t_ext = saved[idx] if ctx.has_text else None
        if ctx.has_text:
            idx += 1
        s_ext = saved[idx] if ctx.has_sext else None
        dh, debs_rot, d_scale_B, d_scale_s, dt_ext, ds_ext = _op_boris_dirac_rot_swap_bwd(
            h, ebs_rot, scale_B, scale_s, t_ext, s_ext, dB_rot, du_sw
        )
        return (
            dh,
            debs_rot,
            d_scale_B,
            d_scale_s,
            dt_ext if ctx.has_text else None,
            ds_ext if ctx.has_sext else None,
        )

    _op_boris_dirac_rot_swap_fwd.register_autograd(
        _bwd_boris_dirac_rot_swap, setup_context=_setup_boris_dirac_rot_swap
    )

    # --- Op 2: Sub-step 1 Per-Stream ETD1 Drive ---

    @torch.library.custom_op("plasma_ops::etd_drive_fwd", mutates_args=())
    def _op_etd_drive_fwd(
        x: torch.Tensor,
        F_in: torch.Tensor,
        A_in: torch.Tensor,
        alpha: torch.Tensor,
        kappa: torch.Tensor,
        E_ext: Optional[torch.Tensor],
        b: Optional[torch.Tensor],
        v_adv: Optional[torch.Tensor],
        v_g: Optional[torch.Tensor],
        c_s: float,
    ) -> torch.Tensor:
        Bsz, N, d_half = x.shape
        T = Bsz * N
        K = d_half // 2

        x_2d = x.contiguous().view(T, d_half)
        F_2d = _as_row_strided_2d(F_in, Bsz, N, d_half)
        A_2d = A_in.contiguous().view(T, d_half)
        alp_1d = alpha.contiguous().view(d_half)
        kap_1d = kappa.contiguous().view(K)

        has_ext = (E_ext is not None) and (b is not None)
        has_vadv = (v_adv is not None) and (v_g is not None)
        ext_2d = _as_row_strided_2d(E_ext, Bsz, N, d_half) if has_ext else x_2d
        b_1d = b.contiguous().view(d_half) if has_ext else alp_1d
        v_2d = _as_row_strided_2d(v_adv, Bsz, N, d_half) if has_vadv else x_2d
        vg_1d = v_g.contiguous().view(d_half) if has_vadv else alp_1d

        out = torch.empty((T, d_half), device=x.device, dtype=x.dtype)
        _etd_drive_128_fwd_kernel[(T,)](
            x_2d,
            F_2d,
            A_2d,
            alp_1d,
            kap_1d,
            ext_2d,
            b_1d,
            v_2d,
            vg_1d,
            out,
            F_2d.stride(0),
            ext_2d.stride(0),
            v_2d.stride(0),
            c_s=float(c_s),
            inv_cs=1.0 / float(c_s),
            D_HALF=d_half,
            BLOCK_D=triton.next_power_of_2(d_half),
            HAS_EXT=has_ext,
            HAS_VADV=has_vadv,
            num_warps=4,
        )
        return out.view(Bsz, N, d_half)

    @_op_etd_drive_fwd.register_fake
    def _(
        x: torch.Tensor,
        F_in: torch.Tensor,
        A_in: torch.Tensor,
        alpha: torch.Tensor,
        kappa: torch.Tensor,
        E_ext: Optional[torch.Tensor],
        b: Optional[torch.Tensor],
        v_adv: Optional[torch.Tensor],
        v_g: Optional[torch.Tensor],
        c_s: float,
    ) -> torch.Tensor:
        return x.new_empty(x.shape)

    @torch.library.custom_op("plasma_ops::etd_drive_bwd", mutates_args=())
    def _op_etd_drive_bwd(
        x: torch.Tensor,
        F_in: torch.Tensor,
        A_in: torch.Tensor,
        alpha: torch.Tensor,
        kappa: torch.Tensor,
        E_ext: Optional[torch.Tensor],
        b: Optional[torch.Tensor],
        v_adv: Optional[torch.Tensor],
        v_g: Optional[torch.Tensor],
        dout: torch.Tensor,
        c_s: float,
    ) -> Tuple[
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
    ]:
        Bsz, N, d_half = x.shape
        T = Bsz * N
        K = d_half // 2

        x_2d = x.contiguous().view(T, d_half)
        F_2d = _as_row_strided_2d(F_in, Bsz, N, d_half)
        A_2d = A_in.contiguous().view(T, d_half)
        alp_1d = alpha.contiguous().view(d_half)
        kap_1d = kappa.contiguous().view(K)
        dout_2d = dout.contiguous().view(T, d_half)

        has_ext = (E_ext is not None) and (b is not None)
        has_vadv = (v_adv is not None) and (v_g is not None)
        ext_2d = _as_row_strided_2d(E_ext, Bsz, N, d_half) if has_ext else x_2d
        b_1d = b.contiguous().view(d_half) if has_ext else alp_1d
        v_2d = _as_row_strided_2d(v_adv, Bsz, N, d_half) if has_vadv else x_2d
        vg_1d = v_g.contiguous().view(d_half) if has_vadv else alp_1d

        dx = torch.empty_like(x_2d)
        dF = torch.empty((T, d_half), device=x.device, dtype=F_in.dtype)
        dA = torch.empty_like(A_2d)
        d_alpha = torch.zeros((d_half,), device=x.device, dtype=torch.float32)
        d_kappa_d = torch.zeros((d_half,), device=x.device, dtype=torch.float32)
        dext = torch.empty((T, d_half), device=x.device, dtype=E_ext.dtype) if has_ext else torch.empty((0,), device=x.device, dtype=x.dtype)
        d_b = torch.zeros((d_half,), device=x.device, dtype=torch.float32) if has_ext else torch.empty((0,), device=x.device, dtype=x.dtype)
        dvadv = torch.empty((T, d_half), device=x.device, dtype=v_adv.dtype) if has_vadv else torch.empty((0,), device=x.device, dtype=x.dtype)
        d_vg = torch.zeros((d_half,), device=x.device, dtype=torch.float32) if has_vadv else torch.empty((0,), device=x.device, dtype=x.dtype)

        _etd_drive_128_bwd_kernel[(T,)](
            x_2d,
            F_2d,
            A_2d,
            alp_1d,
            kap_1d,
            ext_2d,
            b_1d,
            v_2d,
            vg_1d,
            dout_2d,
            dx,
            dF,
            dA,
            d_alpha,
            d_kappa_d,
            dext if has_ext else x_2d,
            d_b if has_ext else d_alpha,
            dvadv if has_vadv else x_2d,
            d_vg if has_vadv else d_alpha,
            F_2d.stride(0),
            ext_2d.stride(0) if has_ext else d_half,
            v_2d.stride(0) if has_vadv else d_half,
            c_s=float(c_s),
            inv_cs=1.0 / float(c_s),
            D_HALF=d_half,
            BLOCK_D=triton.next_power_of_2(d_half),
            HAS_EXT=has_ext,
            HAS_VADV=has_vadv,
            num_warps=4,
        )
        d_kappa = d_kappa_d.view(K, 2).sum(dim=-1).to(kappa.dtype).view(kappa.shape)
        return (
            dx.view(x.shape),
            dF.view(F_in.shape),
            dA.view(A_in.shape),
            d_alpha.to(alpha.dtype).view(alpha.shape),
            d_kappa,
            dext.view(E_ext.shape) if has_ext else dext,
            d_b.to(b.dtype).view(b.shape) if has_ext else d_b,
            dvadv.view(v_adv.shape) if has_vadv else dvadv,
            d_vg.to(v_g.dtype).view(v_g.shape) if has_vadv else d_vg,
        )

    @_op_etd_drive_bwd.register_fake
    def _(
        x: torch.Tensor,
        F_in: torch.Tensor,
        A_in: torch.Tensor,
        alpha: torch.Tensor,
        kappa: torch.Tensor,
        E_ext: Optional[torch.Tensor],
        b: Optional[torch.Tensor],
        v_adv: Optional[torch.Tensor],
        v_g: Optional[torch.Tensor],
        dout: torch.Tensor,
        c_s: float,
    ) -> Tuple[
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
    ]:
        has_ext = (E_ext is not None) and (b is not None)
        has_vadv = (v_adv is not None) and (v_g is not None)
        return (
            x.new_empty(x.shape),
            F_in.new_empty(F_in.shape),
            A_in.new_empty(A_in.shape),
            alpha.new_empty(alpha.shape),
            kappa.new_empty(kappa.shape),
            E_ext.new_empty(E_ext.shape) if has_ext else x.new_empty((0,)),
            b.new_empty(b.shape) if has_ext else x.new_empty((0,)),
            v_adv.new_empty(v_adv.shape) if has_vadv else x.new_empty((0,)),
            v_g.new_empty(v_g.shape) if has_vadv else x.new_empty((0,)),
        )

    def _setup_etd_drive(ctx, inputs, output):
        x, F_in, A_in, alpha, kappa, E_ext, b, v_adv, v_g, c_s = inputs
        ctx.c_s = float(c_s)
        ctx.has_ext = (E_ext is not None) and (b is not None)
        ctx.has_vadv = (v_adv is not None) and (v_g is not None)
        saved = [x, F_in, A_in, alpha, kappa]
        if ctx.has_ext:
            saved.extend([E_ext, b])
        if ctx.has_vadv:
            saved.extend([v_adv, v_g])
        ctx.save_for_backward(*saved)

    def _bwd_etd_drive(ctx, dout):
        saved = ctx.saved_tensors
        x, F_in, A_in, alpha, kappa = saved[0], saved[1], saved[2], saved[3], saved[4]
        idx = 5
        E_ext = saved[idx] if ctx.has_ext else None
        b = saved[idx + 1] if ctx.has_ext else None
        if ctx.has_ext:
            idx += 2
        v_adv = saved[idx] if ctx.has_vadv else None
        v_g = saved[idx + 1] if ctx.has_vadv else None
        dx, dF, dA, d_alpha, d_kappa, dext, d_b, dvadv, d_vg = _op_etd_drive_bwd(
            x, F_in, A_in, alpha, kappa, E_ext, b, v_adv, v_g, dout, ctx.c_s
        )
        return (
            dx,
            dF,
            dA,
            d_alpha,
            d_kappa,
            dext if ctx.has_ext else None,
            d_b if ctx.has_ext else None,
            dvadv if ctx.has_vadv else None,
            d_vg if ctx.has_vadv else None,
            None,
        )

    _op_etd_drive_fwd.register_autograd(_bwd_etd_drive, setup_context=_setup_etd_drive)

    # --- Op 3: Sub-step 2 Complete Boris + u-Dirac + B_cand2 + u_next ---

    @torch.library.custom_op("plasma_ops::boris_dirac_etd_step_fwd", mutates_args=())
    def _op_boris_dirac_etd_step_fwd(
        h_mid: torch.Tensor,
        ebs2: torch.Tensor,
        eta_B2: torch.Tensor,
        b_B2: Optional[torch.Tensor],
        au2: torch.Tensor,
        b_u2: Optional[torch.Tensor],
        scale_B2: torch.Tensor,
        scale_s2: torch.Tensor,
        E_ext: Optional[torch.Tensor],
        c_s: float,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        Bsz, N, d = h_mid.shape
        T = Bsz * N
        d_half = d // 2
        K_B = d_half // 4
        K = 2 * K_B
        Mu = K_B // 2
        n_fast = (3 * Mu) // 4
        n_slow = Mu - n_fast
        out_ebs = d + 3 * K + Mu

        h_2d = h_mid.contiguous().view(T, d)
        ebs_2d = ebs2.contiguous().view(T, out_ebs)
        eta_1d = eta_B2.contiguous().view(d_half)
        au_1d = au2.contiguous().view(d_half)
        scB_1d = scale_B2.contiguous().view(K)
        scs_1d = scale_s2.contiguous().view(Mu)

        has_ext = (E_ext is not None) and (b_B2 is not None) and (b_u2 is not None)
        ext_2d = E_ext.contiguous().view(T, d) if has_ext else h_2d
        bB_1d = b_B2.contiguous().view(d_half) if has_ext else eta_1d
        bu_1d = b_u2.contiguous().view(d_half) if has_ext else au_1d

        out_B_cand = torch.empty((T, d_half), device=h_mid.device, dtype=h_mid.dtype)
        out_u_next = torch.empty((T, d_half), device=h_mid.device, dtype=h_mid.dtype)

        _boris_dirac_etd_step_fwd_kernel[(T,)](
            h_2d,
            ebs_2d,
            eta_1d,
            bB_1d,
            au_1d,
            bu_1d,
            scB_1d,
            scs_1d,
            ext_2d,
            out_B_cand,
            out_u_next,
            c_s=float(c_s),
            inv_cs=1.0 / float(c_s),
            K_B=K_B,
            K=K,
            Mu=Mu,
            N_FAST=n_fast,
            N_SLOW=n_slow,
            BLOCK_KB=triton.next_power_of_2(K_B),
            BLOCK_MU=triton.next_power_of_2(Mu),
            HAS_EXT=has_ext,
            num_warps=2 if K_B <= 32 else 4,
        )
        return out_B_cand.view(Bsz, N, d_half), out_u_next.view(Bsz, N, d_half)

    @_op_boris_dirac_etd_step_fwd.register_fake
    def _(
        h_mid: torch.Tensor,
        ebs2: torch.Tensor,
        eta_B2: torch.Tensor,
        b_B2: Optional[torch.Tensor],
        au2: torch.Tensor,
        b_u2: Optional[torch.Tensor],
        scale_B2: torch.Tensor,
        scale_s2: torch.Tensor,
        E_ext: Optional[torch.Tensor],
        c_s: float,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        Bsz, N, d = h_mid.shape
        d_half = d // 2
        return h_mid.new_empty((Bsz, N, d_half)), h_mid.new_empty((Bsz, N, d_half))

    @torch.library.custom_op("plasma_ops::boris_dirac_etd_step_bwd", mutates_args=())
    def _op_boris_dirac_etd_step_bwd(
        h_mid: torch.Tensor,
        ebs2: torch.Tensor,
        eta_B2: torch.Tensor,
        b_B2: Optional[torch.Tensor],
        au2: torch.Tensor,
        b_u2: Optional[torch.Tensor],
        scale_B2: torch.Tensor,
        scale_s2: torch.Tensor,
        E_ext: Optional[torch.Tensor],
        dB_cand: Optional[torch.Tensor],
        du_next: Optional[torch.Tensor],
        c_s: float,
    ) -> Tuple[
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
    ]:
        Bsz, N, d = h_mid.shape
        T = Bsz * N
        d_half = d // 2
        K_B = d_half // 4
        K = 2 * K_B
        Mu = K_B // 2
        n_fast = (3 * Mu) // 4
        n_slow = Mu - n_fast
        out_ebs = d + 3 * K + Mu

        h_2d = h_mid.contiguous().view(T, d)
        ebs_2d = ebs2.contiguous().view(T, out_ebs)
        eta_1d = eta_B2.contiguous().view(d_half)
        au_1d = au2.contiguous().view(d_half)
        scB_1d = scale_B2.contiguous().view(K)
        scs_1d = scale_s2.contiguous().view(Mu)

        has_ext = (E_ext is not None) and (b_B2 is not None) and (b_u2 is not None)
        ext_2d = E_ext.contiguous().view(T, d) if has_ext else h_2d
        bB_1d = b_B2.contiguous().view(d_half) if has_ext else eta_1d
        bu_1d = b_u2.contiguous().view(d_half) if has_ext else au_1d

        dBc_2d = dB_cand.contiguous().view(T, d_half) if dB_cand is not None else torch.zeros((T, d_half), device=h_mid.device, dtype=h_mid.dtype)
        dun_2d = du_next.contiguous().view(T, d_half) if du_next is not None else torch.zeros((T, d_half), device=h_mid.device, dtype=h_mid.dtype)

        dh = torch.empty_like(h_2d)
        debs2 = torch.empty_like(ebs_2d)
        d_eta_B = torch.zeros((d_half,), device=h_mid.device, dtype=torch.float32)
        d_au = torch.zeros((d_half,), device=h_mid.device, dtype=torch.float32)
        d_scale_B = torch.zeros((K,), device=h_mid.device, dtype=torch.float32)
        d_scale_s = torch.zeros((Mu,), device=h_mid.device, dtype=torch.float32)
        d_b_B = torch.zeros((d_half,), device=h_mid.device, dtype=torch.float32) if has_ext else torch.empty((0,), device=h_mid.device, dtype=h_mid.dtype)
        d_b_u = torch.zeros((d_half,), device=h_mid.device, dtype=torch.float32) if has_ext else torch.empty((0,), device=h_mid.device, dtype=h_mid.dtype)
        dE_ext = torch.empty((T, d), device=h_mid.device, dtype=E_ext.dtype) if has_ext else torch.empty((0,), device=h_mid.device, dtype=h_mid.dtype)

        _boris_dirac_etd_step_bwd_kernel[(T,)](
            h_2d,
            ebs_2d,
            eta_1d,
            bB_1d,
            au_1d,
            bu_1d,
            scB_1d,
            scs_1d,
            ext_2d,
            dBc_2d,
            dun_2d,
            dh,
            debs2,
            d_eta_B,
            d_b_B if has_ext else d_eta_B,
            d_au,
            d_b_u if has_ext else d_au,
            d_scale_B,
            d_scale_s,
            dE_ext if has_ext else h_2d,
            c_s=float(c_s),
            inv_cs=1.0 / float(c_s),
            K_B=K_B,
            K=K,
            Mu=Mu,
            N_FAST=n_fast,
            N_SLOW=n_slow,
            BLOCK_KB=triton.next_power_of_2(K_B),
            BLOCK_MU=triton.next_power_of_2(Mu),
            HAS_EXT=has_ext,
            num_warps=2 if K_B <= 32 else 4,
        )
        return (
            dh.view(h_mid.shape),
            debs2.view(ebs2.shape),
            d_eta_B.to(eta_B2.dtype).view(eta_B2.shape),
            d_b_B.to(b_B2.dtype).view(b_B2.shape) if has_ext else d_b_B,
            d_au.to(au2.dtype).view(au2.shape),
            d_b_u.to(b_u2.dtype).view(b_u2.shape) if has_ext else d_b_u,
            d_scale_B.to(scale_B2.dtype).view(scale_B2.shape),
            d_scale_s.to(scale_s2.dtype).view(scale_s2.shape),
            dE_ext.view(E_ext.shape) if has_ext else dE_ext,
        )

    @_op_boris_dirac_etd_step_bwd.register_fake
    def _(
        h_mid: torch.Tensor,
        ebs2: torch.Tensor,
        eta_B2: torch.Tensor,
        b_B2: Optional[torch.Tensor],
        au2: torch.Tensor,
        b_u2: Optional[torch.Tensor],
        scale_B2: torch.Tensor,
        scale_s2: torch.Tensor,
        E_ext: Optional[torch.Tensor],
        dB_cand: Optional[torch.Tensor],
        du_next: Optional[torch.Tensor],
        c_s: float,
    ) -> Tuple[
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
    ]:
        has_ext = (E_ext is not None) and (b_B2 is not None) and (b_u2 is not None)
        return (
            h_mid.new_empty(h_mid.shape),
            ebs2.new_empty(ebs2.shape),
            eta_B2.new_empty(eta_B2.shape),
            b_B2.new_empty(b_B2.shape) if has_ext else h_mid.new_empty((0,)),
            au2.new_empty(au2.shape),
            b_u2.new_empty(b_u2.shape) if has_ext else h_mid.new_empty((0,)),
            scale_B2.new_empty(scale_B2.shape),
            scale_s2.new_empty(scale_s2.shape),
            E_ext.new_empty(E_ext.shape) if has_ext else h_mid.new_empty((0,)),
        )

    def _setup_boris_dirac_etd_step(ctx, inputs, output):
        h_mid, ebs2, eta_B2, b_B2, au2, b_u2, scale_B2, scale_s2, E_ext, c_s = inputs
        ctx.c_s = float(c_s)
        ctx.has_ext = (E_ext is not None) and (b_B2 is not None) and (b_u2 is not None)
        saved = [h_mid, ebs2, eta_B2, au2, scale_B2, scale_s2]
        if ctx.has_ext:
            saved.extend([b_B2, b_u2, E_ext])
        ctx.save_for_backward(*saved)

    def _bwd_boris_dirac_etd_step(ctx, dB_cand, du_next):
        saved = ctx.saved_tensors
        h_mid, ebs2, eta_B2, au2, scale_B2, scale_s2 = saved[0], saved[1], saved[2], saved[3], saved[4], saved[5]
        if ctx.has_ext:
            b_B2, b_u2, E_ext = saved[6], saved[7], saved[8]
        else:
            b_B2, b_u2, E_ext = None, None, None
        dh, debs2, d_eta_B, d_b_B, d_au, d_b_u, d_scale_B, d_scale_s, dE_ext = _op_boris_dirac_etd_step_bwd(
            h_mid, ebs2, eta_B2, b_B2, au2, b_u2, scale_B2, scale_s2, E_ext, dB_cand, du_next, ctx.c_s
        )
        return (
            dh,
            debs2,
            d_eta_B,
            d_b_B if ctx.has_ext else None,
            d_au,
            d_b_u if ctx.has_ext else None,
            d_scale_B,
            d_scale_s,
            dE_ext if ctx.has_ext else None,
            None,
        )

    _op_boris_dirac_etd_step_fwd.register_autograd(
        _bwd_boris_dirac_etd_step, setup_context=_setup_boris_dirac_etd_step
    )

    # --- Op 4: Bidirectional Elsässer-Helicity Retraction ---

    @torch.library.custom_op("plasma_ops::elsasser_bidir_fwd", mutates_args=())
    def _op_elsasser_bidir_fwd(
        B_cand: torch.Tensor,
        A_cand: torch.Tensor,
        gamma_H: torch.Tensor,
        I0: torch.Tensor,
        eps: float,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        Bsz, N, K, _ = B_cand.shape
        B_c = B_cand.contiguous()
        A_c = A_cand.contiguous()
        gH_c = gamma_H.contiguous().view(K)
        I0_c = I0.contiguous().view(Bsz, K)

        B_ret = torch.empty_like(B_c)
        A_ret = torch.empty_like(A_c)
        I_after = torch.empty((Bsz, K), device=B_c.device, dtype=torch.float32)
        I_cur = torch.empty((Bsz, K), device=B_c.device, dtype=torch.float32)
        scale = torch.empty((Bsz, K), device=B_c.device, dtype=torch.float32)

        block_n = max(16, triton.next_power_of_2(N))
        _elsasser_bidir_fwd_kernel[(Bsz, K)](
            B_c,
            A_c,
            gH_c,
            I0_c,
            B_ret,
            A_ret,
            I_after,
            I_cur,
            scale,
            N,
            eps=float(eps),
            K=K,
            BLOCK_N=block_n,
            num_warps=2 if block_n <= 128 else 4,
        )
        return B_ret, A_ret, I_after.to(B_c.dtype), I_cur, scale

    @_op_elsasser_bidir_fwd.register_fake
    def _(
        B_cand: torch.Tensor,
        A_cand: torch.Tensor,
        gamma_H: torch.Tensor,
        I0: torch.Tensor,
        eps: float,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        Bsz, _, K, _ = B_cand.shape
        return (
            B_cand.new_empty(B_cand.shape),
            A_cand.new_empty(A_cand.shape),
            B_cand.new_empty((Bsz, K)),
            B_cand.new_empty((Bsz, K), dtype=torch.float32),
            B_cand.new_empty((Bsz, K), dtype=torch.float32),
        )

    @torch.library.custom_op("plasma_ops::elsasser_bidir_bwd", mutates_args=())
    def _op_elsasser_bidir_bwd(
        B_cand: torch.Tensor,
        A_cand: torch.Tensor,
        gamma_H: torch.Tensor,
        I0: torch.Tensor,
        I_cur: torch.Tensor,
        scale: torch.Tensor,
        dB_ret: Optional[torch.Tensor],
        dA_ret: Optional[torch.Tensor],
        dI_after: Optional[torch.Tensor],
        eps: float,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        Bsz, N, K, _ = B_cand.shape
        B_c = B_cand.contiguous()
        A_c = A_cand.contiguous()
        gH_c = gamma_H.contiguous().view(K)
        I0_c = I0.contiguous().view(Bsz, K)
        I_cur_c = I_cur.contiguous().view(Bsz, K)
        scale_c = scale.contiguous().view(Bsz, K)

        dB_r = dB_ret.contiguous() if dB_ret is not None else torch.zeros_like(B_c)
        dA_r = dA_ret.contiguous() if dA_ret is not None else torch.zeros_like(A_c)
        has_dIa = dI_after is not None
        dIa_c = dI_after.contiguous().view(Bsz, K) if has_dIa else I_cur_c

        dB = torch.empty_like(B_c)
        dA = torch.empty_like(A_c)
        d_gamma = torch.zeros((K,), device=B_c.device, dtype=torch.float32)
        dI0 = torch.empty((Bsz, K), device=B_c.device, dtype=I0_c.dtype)

        block_n = max(16, triton.next_power_of_2(N))
        _elsasser_bidir_bwd_kernel[(Bsz, K)](
            B_c,
            A_c,
            gH_c,
            I0_c,
            I_cur_c,
            scale_c,
            dB_r,
            dA_r,
            dIa_c,
            dB,
            dA,
            d_gamma,
            dI0,
            N,
            eps=float(eps),
            K=K,
            BLOCK_N=block_n,
            HAS_DI_AFTER=has_dIa,
            num_warps=2 if block_n <= 128 else 4,
        )
        return dB, dA, d_gamma.to(gamma_H.dtype).view(gamma_H.shape), dI0.view(I0.shape)

    @_op_elsasser_bidir_bwd.register_fake
    def _(
        B_cand: torch.Tensor,
        A_cand: torch.Tensor,
        gamma_H: torch.Tensor,
        I0: torch.Tensor,
        I_cur: torch.Tensor,
        scale: torch.Tensor,
        dB_ret: Optional[torch.Tensor],
        dA_ret: Optional[torch.Tensor],
        dI_after: Optional[torch.Tensor],
        eps: float,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        return (
            B_cand.new_empty(B_cand.shape),
            A_cand.new_empty(A_cand.shape),
            gamma_H.new_empty(gamma_H.shape),
            I0.new_empty(I0.shape),
        )

    def _setup_elsasser_bidir(ctx, inputs, output):
        B_cand, A_cand, gamma_H, I0, eps = inputs
        _, _, _, I_cur, scale = output
        ctx.save_for_backward(B_cand, A_cand, gamma_H, I0, I_cur, scale)
        ctx.eps = float(eps)

    def _bwd_elsasser_bidir(ctx, dB_ret, dA_ret, dI_after, _dI_cur, _dscale):
        B_cand, A_cand, gamma_H, I0, I_cur, scale = ctx.saved_tensors
        dB, dA, d_gamma, dI0 = _op_elsasser_bidir_bwd(
            B_cand, A_cand, gamma_H, I0, I_cur, scale, dB_ret, dA_ret, dI_after, ctx.eps
        )
        return dB, dA, d_gamma, dI0, None

    _op_elsasser_bidir_fwd.register_autograd(_bwd_elsasser_bidir, setup_context=_setup_elsasser_bidir)

    # --- Op 5: Causal Magnetic Shell Elsässer Retraction ---

    @torch.library.custom_op("plasma_ops::elsasser_causal_fwd", mutates_args=())
    def _op_elsasser_causal_fwd(
        B_cand: torch.Tensor,
        A_cand: torch.Tensor,
        gamma_H: torch.Tensor,
        I0: torch.Tensor,
        eps: float,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        Bsz, N, K, _ = B_cand.shape
        T = Bsz * N
        B_c = B_cand.contiguous()
        A_c = A_cand.contiguous()
        gH_c = gamma_H.contiguous().view(K)
        I0_c = I0.contiguous().view(T)

        B_ret = torch.empty_like(B_c)
        I_cur = torch.empty((T,), device=B_c.device, dtype=torch.float32)
        scale = torch.empty((T,), device=B_c.device, dtype=torch.float32)

        block_k = triton.next_power_of_2(K)
        _elsasser_causal_fwd_kernel[(T,)](
            B_c,
            A_c,
            gH_c,
            I0_c,
            B_ret,
            I_cur,
            scale,
            eps=float(eps),
            K=K,
            BLOCK_K=block_k,
            num_warps=2 if block_k <= 128 else 4,
        )
        return B_ret, I_cur.view(Bsz, N).to(B_c.dtype), scale.view(Bsz, N)

    @_op_elsasser_causal_fwd.register_fake
    def _(
        B_cand: torch.Tensor,
        A_cand: torch.Tensor,
        gamma_H: torch.Tensor,
        I0: torch.Tensor,
        eps: float,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        Bsz, N, _, _ = B_cand.shape
        return (
            B_cand.new_empty(B_cand.shape),
            B_cand.new_empty((Bsz, N)),
            B_cand.new_empty((Bsz, N), dtype=torch.float32),
        )

    @torch.library.custom_op("plasma_ops::elsasser_causal_bwd", mutates_args=())
    def _op_elsasser_causal_bwd(
        B_cand: torch.Tensor,
        A_cand: torch.Tensor,
        gamma_H: torch.Tensor,
        I0: torch.Tensor,
        I_cur: torch.Tensor,
        scale: torch.Tensor,
        dB_ret: Optional[torch.Tensor],
        dI_cur: Optional[torch.Tensor],
        eps: float,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        Bsz, N, K, _ = B_cand.shape
        T = Bsz * N
        B_c = B_cand.contiguous()
        A_c = A_cand.contiguous()
        gH_c = gamma_H.contiguous().view(K)
        I0_c = I0.contiguous().view(T)
        I_cur_c = I_cur.contiguous().view(T)
        scale_c = scale.contiguous().view(T)

        dB_r = dB_ret.contiguous() if dB_ret is not None else torch.zeros_like(B_c)
        has_dIc = dI_cur is not None
        dIc_c = dI_cur.contiguous().view(T) if has_dIc else I_cur_c

        dB = torch.empty_like(B_c)
        dA = torch.empty_like(A_c)
        d_gamma = torch.zeros((K,), device=B_c.device, dtype=torch.float32)
        dI0 = torch.empty((T,), device=B_c.device, dtype=I0_c.dtype)

        block_k = triton.next_power_of_2(K)
        _elsasser_causal_bwd_kernel[(T,)](
            B_c,
            A_c,
            gH_c,
            I0_c,
            I_cur_c,
            scale_c,
            dB_r,
            dIc_c,
            dB,
            dA,
            d_gamma,
            dI0,
            eps=float(eps),
            K=K,
            BLOCK_K=block_k,
            HAS_DI_CUR=has_dIc,
            num_warps=2 if block_k <= 128 else 4,
        )
        return dB, dA, d_gamma.to(gamma_H.dtype).view(gamma_H.shape), dI0.view(I0.shape)

    @_op_elsasser_causal_bwd.register_fake
    def _(
        B_cand: torch.Tensor,
        A_cand: torch.Tensor,
        gamma_H: torch.Tensor,
        I0: torch.Tensor,
        I_cur: torch.Tensor,
        scale: torch.Tensor,
        dB_ret: Optional[torch.Tensor],
        dI_cur: Optional[torch.Tensor],
        eps: float,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        return (
            B_cand.new_empty(B_cand.shape),
            A_cand.new_empty(A_cand.shape),
            gamma_H.new_empty(gamma_H.shape),
            I0.new_empty(I0.shape),
        )

    def _setup_elsasser_causal(ctx, inputs, output):
        B_cand, A_cand, gamma_H, I0, eps = inputs
        _, I_cur, scale = output
        ctx.save_for_backward(B_cand, A_cand, gamma_H, I0, I_cur, scale)
        ctx.eps = float(eps)

    def _bwd_elsasser_causal(ctx, dB_ret, dI_cur, _dscale):
        B_cand, A_cand, gamma_H, I0, I_cur, scale = ctx.saved_tensors
        dB, dA, d_gamma, dI0 = _op_elsasser_causal_bwd(
            B_cand, A_cand, gamma_H, I0, I_cur, scale, dB_ret, dI_cur, ctx.eps
        )
        return dB, dA, d_gamma, dI0, None

    _op_elsasser_causal_fwd.register_autograd(_bwd_elsasser_causal, setup_context=_setup_elsasser_causal)

    # --- Op 6: 2D-Tiled Ponderomotive SwiGLU ---

    @torch.library.custom_op("plasma_ops::ponderomotive_swiglu_fwd", mutates_args=())
    def _op_ponderomotive_swiglu_fwd(gu: torch.Tensor) -> torch.Tensor:
        Bsz, N, two_h = gu.shape
        h_ff = two_h // 2
        T = Bsz * N
        gu_2d = gu.contiguous().view(T, two_h)
        out = torch.empty((T, h_ff), device=gu.device, dtype=gu.dtype)
        block_h = 256
        _ponderomotive_swiglu_fwd_kernel[(T, triton.cdiv(h_ff, block_h))](
            gu_2d,
            out,
            H_FF=h_ff,
            BLOCK_H=block_h,
            num_warps=4,
        )
        return out.view(Bsz, N, h_ff)

    @_op_ponderomotive_swiglu_fwd.register_fake
    def _(gu: torch.Tensor) -> torch.Tensor:
        Bsz, N, two_h = gu.shape
        return gu.new_empty((Bsz, N, two_h // 2))

    @torch.library.custom_op("plasma_ops::ponderomotive_swiglu_bwd", mutates_args=())
    def _op_ponderomotive_swiglu_bwd(gu: torch.Tensor, dout: torch.Tensor) -> torch.Tensor:
        Bsz, N, two_h = gu.shape
        h_ff = two_h // 2
        T = Bsz * N
        gu_2d = gu.contiguous().view(T, two_h)
        dout_2d = dout.contiguous().view(T, h_ff)
        dgu = torch.empty_like(gu_2d)
        block_h = 256
        _ponderomotive_swiglu_bwd_kernel[(T, triton.cdiv(h_ff, block_h))](
            gu_2d,
            dout_2d,
            dgu,
            H_FF=h_ff,
            BLOCK_H=block_h,
            num_warps=4,
        )
        return dgu.view(Bsz, N, two_h)

    @_op_ponderomotive_swiglu_bwd.register_fake
    def _(gu: torch.Tensor, dout: torch.Tensor) -> torch.Tensor:
        return gu.new_empty(gu.shape)

    def _setup_ponderomotive_swiglu(ctx, inputs, output):
        ctx.save_for_backward(inputs[0])

    def _bwd_ponderomotive_swiglu(ctx, dout):
        return _op_ponderomotive_swiglu_bwd(ctx.saved_tensors[0], dout)

    _op_ponderomotive_swiglu_fwd.register_autograd(
        _bwd_ponderomotive_swiglu, setup_context=_setup_ponderomotive_swiglu
    )

    # --- Op 7: Fused Attention-Curl Biot-Savart ---

    @torch.library.custom_op("plasma_ops::attn_curl_fwd", mutates_args=())
    def _op_attn_curl_fwd(
        B_in: torch.Tensor,
        P: torch.Tensor,
        n_heads: int,
        causal: bool,
    ) -> torch.Tensor:
        Bsz, N = B_in.shape[0], B_in.shape[1]
        if B_in.ndim == 4:
            K = B_in.shape[2]
            d_half = 2 * K
        else:
            d_half = B_in.shape[2]
            K = d_half // 2
        Kh = K // n_heads
        c_head = 2 * Kh

        B_c = B_in.contiguous().view(Bsz, N, d_half)
        P_c = P.contiguous()
        A_out = torch.empty((Bsz, N, d_half), device=B_c.device, dtype=B_c.dtype)

        block_n = max(16, triton.next_power_of_2(N))
        block_c = max(16, triton.next_power_of_2(c_head))
        nw = 4 if block_n <= 64 else 8

        _attn_curl_fwd_kernel[(Bsz, n_heads)](
            B_c,
            P_c,
            A_out,
            N,
            N * d_half,
            d_half,
            n_heads * N * N,
            N * N,
            C_HEAD=c_head,
            BLOCK_N=block_n,
            BLOCK_C=block_c,
            CAUSAL=causal,
            num_warps=nw,
        )
        return A_out.view(Bsz, N, K, 2)

    @_op_attn_curl_fwd.register_fake
    def _(
        B_in: torch.Tensor,
        P: torch.Tensor,
        n_heads: int,
        causal: bool,
    ) -> torch.Tensor:
        Bsz, N = B_in.shape[0], B_in.shape[1]
        K = B_in.shape[2] if B_in.ndim == 4 else (B_in.shape[2] // 2)
        return B_in.new_empty((Bsz, N, K, 2))

    @torch.library.custom_op("plasma_ops::attn_curl_bwd", mutates_args=())
    def _op_attn_curl_bwd(
        B_in: torch.Tensor,
        P: torch.Tensor,
        dA: Optional[torch.Tensor],
        n_heads: int,
        causal: bool,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        orig_shape = B_in.shape
        Bsz, N = orig_shape[0], orig_shape[1]
        if B_in.ndim == 4:
            K = orig_shape[2]
            d_half = 2 * K
        else:
            d_half = orig_shape[2]
            K = d_half // 2
        Kh = K // n_heads
        c_head = 2 * Kh

        B_c = B_in.contiguous().view(Bsz, N, d_half)
        P_c = P.contiguous()
        dA_c = dA.contiguous().view(Bsz, N, d_half) if dA is not None else torch.zeros_like(B_c)
        dB = torch.empty_like(B_c)
        dP = torch.empty_like(P_c)

        block_n = max(16, triton.next_power_of_2(N))
        block_c = max(16, triton.next_power_of_2(c_head))
        nw = 4 if block_n <= 64 else 8

        _attn_curl_bwd_kernel[(Bsz, n_heads)](
            B_c,
            P_c,
            dA_c,
            dB,
            dP,
            N,
            N * d_half,
            d_half,
            n_heads * N * N,
            N * N,
            C_HEAD=c_head,
            BLOCK_N=block_n,
            BLOCK_C=block_c,
            CAUSAL=causal,
            num_warps=nw,
        )
        return dB.view(orig_shape), dP

    @_op_attn_curl_bwd.register_fake
    def _(
        B_in: torch.Tensor,
        P: torch.Tensor,
        dA: Optional[torch.Tensor],
        n_heads: int,
        causal: bool,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        return B_in.new_empty(B_in.shape), P.new_empty(P.shape)

    def _setup_attn_curl(ctx, inputs, output):
        B_in, P, n_heads, causal = inputs
        ctx.save_for_backward(B_in, P)
        ctx.n_heads = int(n_heads)
        ctx.causal = bool(causal)

    def _bwd_attn_curl(ctx, dA):
        B_in, P = ctx.saved_tensors
        dB, dP = _op_attn_curl_bwd(B_in, P, dA, ctx.n_heads, ctx.causal)
        return dB, dP, None, None

    _op_attn_curl_fwd.register_autograd(_bwd_attn_curl, setup_context=_setup_attn_curl)


# ----------------------------------------------------------------------
# Public Functional API (zero-graph-break custom_ops on PyTorch >= 2.4; Function fallback otherwise)
# ----------------------------------------------------------------------


def triton_boris_dirac_rot_swap(
    h: Tensor,
    ebs_rot: Tensor,
    scale_B: Tensor,
    scale_s: Tensor,
    t_ext: Optional[Tensor] = None,
    s_ext: Optional[Tensor] = None,
) -> Tuple[Tensor, Tensor]:
    """Fused Sub-step 1 full-state Double-Angle Cayley rotation + within-species u Dirac swap."""
    if HAS_CUSTOM_OP:
        return _op_boris_dirac_rot_swap_fwd(h, ebs_rot, scale_B, scale_s, t_ext, s_ext)
    return _TritonBorisDiracRotSwapFn.apply(h, ebs_rot, scale_B, scale_s, t_ext, s_ext)


def triton_etd_drive_128(
    x: Tensor,
    F_in: Tensor,
    A_in: Tensor,
    alpha: Tensor,
    kappa: Tensor,
    E_ext: Optional[Tensor] = None,
    b: Optional[Tensor] = None,
    v_adv: Optional[Tensor] = None,
    v_g: Optional[Tensor] = None,
    c_s: float = 8.0,
) -> Tensor:
    """Fused Sub-step 1 per-stream Woltjer-Taylor / Alfvén ETD1 drive on d_half dims (arbitrary d % 32 == 0)."""
    if HAS_CUSTOM_OP:
        return _op_etd_drive_fwd(x, F_in, A_in, alpha, kappa, E_ext, b, v_adv, v_g, float(c_s))
    return _TritonETDDrive128Fn.apply(x, F_in, A_in, alpha, kappa, E_ext, b, v_adv, v_g, float(c_s))


triton_etd_drive = triton_etd_drive_128


def triton_boris_dirac_etd_step(
    h_mid: Tensor,
    ebs2: Tensor,
    eta_B2: Tensor,
    b_B2: Optional[Tensor],
    au2: Tensor,
    b_u2: Optional[Tensor],
    scale_B2: Tensor,
    scale_s2: Tensor,
    E_ext: Optional[Tensor] = None,
    c_s: float = 8.0,
) -> Tuple[Tensor, Tensor]:
    """Fused Sub-step 2 complete Boris rotation + within-species u Dirac swap + B_cand2 + half-damped u_next."""
    if HAS_CUSTOM_OP:
        return _op_boris_dirac_etd_step_fwd(
            h_mid, ebs2, eta_B2, b_B2, au2, b_u2, scale_B2, scale_s2, E_ext, float(c_s)
        )
    return _TritonBorisDiracETDStepFn.apply(
        h_mid, ebs2, eta_B2, b_B2, au2, b_u2, scale_B2, scale_s2, E_ext, float(c_s)
    )


def triton_elsasser_retract_bidir(
    B_cand: Tensor,
    A_cand: Tensor,
    gamma_H: Tensor,
    I0: Tensor,
    eps: float = 1e-6,
) -> Tuple[Tensor, Tensor, Tensor]:
    """Fused bidirectional 1/N Elsässer-Helicity reduction + exact 1-sqrt retraction."""
    if HAS_CUSTOM_OP:
        B_ret, A_ret, I_after, _, _ = _op_elsasser_bidir_fwd(B_cand, A_cand, gamma_H, I0, float(eps))
        return B_ret, A_ret, I_after
    return _TritonElsasserBidirFn.apply(B_cand, A_cand, gamma_H, I0, float(eps))


def triton_elsasser_retract_causal(
    B_cand: Tensor,
    A_cand: Tensor,
    gamma_H: Tensor,
    I0: Tensor,
    eps: float = 1e-6,
) -> Tuple[Tensor, Tensor]:
    """Fused causal magnetic shell Elsässer retraction (caller applies causal curl to B_ret)."""
    if HAS_CUSTOM_OP:
        B_ret, I_cur, _ = _op_elsasser_causal_fwd(B_cand, A_cand, gamma_H, I0, float(eps))
        return B_ret, I_cur
    return _TritonElsasserCausalFn.apply(B_cand, A_cand, gamma_H, I0, float(eps))


def triton_ponderomotive_swiglu(gu: Tensor) -> Tensor:
    """Fused 2D-tiled silu(2 * tanh(g / 2)) * u nonlinearity on [B, N, 2 * h_ff]."""
    if HAS_CUSTOM_OP:
        return _op_ponderomotive_swiglu_fwd(gu)
    return _TritonPonderomotiveSwiGLUFn.apply(gu)


def triton_attn_curl_biot_savart(
    B_in: Tensor,
    P: Tensor,
    n_heads: int,
    causal: bool = False,
) -> Tensor:
    """Fused Schur-normalized / causal Attention-Curl Biot-Savart A = (Omega(P) (x) J_2) B -> [B, N, K, 2]."""
    if HAS_CUSTOM_OP:
        return _op_attn_curl_fwd(B_in, P, int(n_heads), bool(causal))
    return _TritonAttnCurlBiotSavartFn.apply(B_in, P, int(n_heads), bool(causal))
