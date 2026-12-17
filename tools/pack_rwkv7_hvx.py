#!/usr/bin/env python3
"""
Universal RWKV-7 (0.1B / 0.4B / 1.5B) -> SD855 Hexagon v66 HVX Packer.
- Large Linear matrices (r, k, v, o, ffn.k, ffn.v, head): W4A8 Group-64 interleaved [M/32, K/128, 17*128B]
- LoRA matrices (w1/w2, a1/a2, v1/v2, g1/g2): W8A8 [M/32, K/4, 32, 4]
- Embedding table: per-row INT8 (default) or W4A8, placed LAST after hot weights to preserve ION superpages
- Outputs SPLIT 4x chunks (w0.bin..w3.bin <= 220 MiB each) + binary model.meta + manifest.json
"""
import argparse
import json
import os
import struct
import time
from pathlib import Path
import numpy as np
import torch

from rwkv7_c1f_calib import (
    NF4_U8_NP,
    calibrate_and_pack_layers_c1f,
    quantize_w4nf4_group64_datafree,
    unpack_w4nf4_gemv_ref,
)

MAGIC = b"RK7H"
FMT_VERSION = 2
INVALID_U32 = 0xFFFFFFFF
EMB_INT8 = 1
EMB_W4G64 = 2
HEAD_W4G64 = 0
HEAD_W8 = 2
HEAD_W4NF4 = 3
MAT_W4G64 = 0
MAT_W8 = 1
MAT_W4NF4 = 2

HEADER_FMT = struct.Struct("<4s31I")      # 128 bytes
MAT_DESC_FMT = struct.Struct("<4I")       # 16 bytes
LAYER_VEC_FMT = struct.Struct("<24I")     # 96 bytes (19 offsets + 5 reserved)


def align_up(n: int, align: int) -> int:
    return (n + align - 1) & ~(align - 1)


def _cosine_f64(a: np.ndarray, b: np.ndarray) -> float:
    a64 = a.astype(np.float64, copy=False).reshape(-1)
    b64 = b.astype(np.float64, copy=False).reshape(-1)
    dot = float(np.dot(a64, b64))
    na = float(np.linalg.norm(a64))
    nb = float(np.linalg.norm(b64))
    return dot / (na * nb + 1e-12)


def quantize_w4a8_group64(w_2d: np.ndarray, quant_opt: str = "mse") -> tuple[bytes, np.ndarray, float]:
    """Vectorized bit-exact W4A8 Group-64 packing: [M/32, K/128, 17, 128].

    quant_opt:
      - 'rtn': legacy symmetric max(|w|)/7.0 round-to-nearest
      - 'mse': asymmetric [-8, 7] per-group MSE clipping search + joint u_raw refinement
    """
    w = np.ascontiguousarray(w_2d, dtype=np.float32)
    M, K = w.shape
    assert M % 32 == 0 and K % 128 == 0, f"W4A8 requires M%32==0, K%128==0, got {(M, K)}"

    num_mb = M // 32
    num_gp = K // 128
    num_groups = K // 64

    if quant_opt == "rtn":
        wg = w.reshape(M, num_groups, 64)
        g_scales = np.max(np.abs(wg), axis=2) / 7.0
        row_scale = np.maximum(np.max(g_scales, axis=1), 1e-12).astype(np.float32)
        u_raw = np.clip(np.rint((g_scales / row_scale[:, None]) * 255.0), 0, 255).astype(np.uint8)
        eff_s = (row_scale[:, None] / 255.0) * u_raw.astype(np.float32)
        with np.errstate(divide="ignore", invalid="ignore"):
            q_signed = np.where(eff_s[:, :, None] > 0.0, np.clip(np.rint(wg / eff_s[:, :, None]), -8, 7), 0.0)
        q_raw = (q_signed.astype(np.int32) + 8).astype(np.uint8)
        w_rec = (q_signed.astype(np.float32) * eff_s[:, :, None]).reshape(M, K)
        cos = _cosine_f64(w, w_rec)
    else:
        # Chunked vectorized MSE search to bound peak memory on 65536x2048 matrices
        alphas = np.linspace(0.60, 1.00, 25, dtype=np.float32)
        row_scale = np.empty((M,), dtype=np.float32)
        u_raw = np.empty((M, num_groups), dtype=np.uint8)
        q_raw = np.empty((M, num_groups, 64), dtype=np.uint8)
        dot_sum = 0.0
        nw_sum = 0.0
        nr_sum = 0.0
        chunk_m = 512

        for m0 in range(0, M, chunk_m):
            m1 = min(m0 + chunk_m, M)
            wg = w[m0:m1].reshape(m1 - m0, num_groups, 64)
            # Asymmetric [-8, 7] unclipped scale per group
            s_pos = np.maximum(np.max(wg, axis=2), 0.0) / 7.0
            s_neg = np.maximum(-np.min(wg, axis=2), 0.0) / 8.0
            s_max = np.maximum(s_pos, s_neg)  # [cm, ng]

            best_s = s_max.copy()
            best_err = np.full(s_max.shape, np.inf, dtype=np.float32)
            for a in alphas:
                sc = s_max * a
                inv_sc = np.where(sc > 1e-12, 1.0 / np.maximum(sc, 1e-12), 0.0)
                q = np.clip(np.rint(wg * inv_sc[:, :, None]), -8.0, 7.0)
                diff = wg - q * sc[:, :, None]
                err = np.sum(diff * diff, axis=2)
                better = err < best_err
                best_err = np.where(better, err, best_err)
                best_s = np.where(better, sc, best_s)

            rs = np.maximum(np.max(best_s, axis=1), 1e-12).astype(np.float32)
            u0 = np.clip(np.rint((best_s / rs[:, None]) * 255.0), 0, 255).astype(np.int32)

            # Joint refinement over u in {u0-1, u0, u0+1} clamped to [0, 255]
            best_u = u0.copy()
            best_q = np.zeros_like(wg)
            best_jerr = np.full(u0.shape, np.inf, dtype=np.float32)
            rs_unit = rs[:, None] * (1.0 / 255.0)
            for du in (-1, 0, 1):
                uc = np.clip(u0 + du, 0, 255)
                es = rs_unit * uc.astype(np.float32)
                inv_es = np.where(es > 1e-12, 1.0 / np.maximum(es, 1e-12), 0.0)
                qc = np.where(es[:, :, None] > 0.0, np.clip(np.rint(wg * inv_es[:, :, None]), -8.0, 7.0), 0.0)
                diff = wg - qc * es[:, :, None]
                err = np.sum(diff * diff, axis=2)
                better = err < best_jerr
                best_jerr = np.where(better, err, best_jerr)
                best_u = np.where(better, uc, best_u)
                best_q = np.where(better[:, :, None], qc, best_q)

            eff_s = rs_unit * best_u.astype(np.float32)
            w_rec_c = best_q * eff_s[:, :, None]
            w64 = wg.astype(np.float64)
            r64 = w_rec_c.astype(np.float64)
            dot_sum += float(np.sum(w64 * r64))
            nw_sum += float(np.sum(w64 * w64))
            nr_sum += float(np.sum(r64 * r64))

            row_scale[m0:m1] = rs
            u_raw[m0:m1] = best_u.astype(np.uint8)
            q_raw[m0:m1] = (best_q.astype(np.int32) + 8).astype(np.uint8)

        cos = dot_sum / (np.sqrt(nw_sum) * np.sqrt(nr_sum) + 1e-12)

    # [num_mb, 32, num_gp, 16, 2, 4] -> [num_mb, num_gp, 16, 32, 4, 2]
    q_t = q_raw.reshape(num_mb, 32, num_gp, 16, 2, 4).transpose(0, 2, 3, 1, 5, 4)
    packed_q = (q_t[..., 0] | (q_t[..., 1] << 4)).reshape(num_mb, num_gp, 16, 128)

    # Paired uint16 sub-scale vector: ((u_g1 << 16) | u_g0) little-endian
    u_t = u_raw.reshape(num_mb, 32, num_gp, 2).transpose(0, 2, 1, 3)
    sc_u32 = (u_t[..., 1].astype("<u4") << 16) | u_t[..., 0].astype("<u4")
    sc_bytes = np.ascontiguousarray(sc_u32).view(np.uint8).reshape(num_mb, num_gp, 1, 128)

    packed = np.ascontiguousarray(np.concatenate([packed_q, sc_bytes], axis=2))
    return packed.tobytes(), row_scale, cos


def quantize_w8a8(w_2d: np.ndarray) -> tuple[bytes, np.ndarray, float]:
    """Vectorized bit-exact W8A8 packing: [M/32, K/4, 32, 4] with auto zero-padding."""
    w = np.ascontiguousarray(w_2d, dtype=np.float32)
    M0, K0 = w.shape
    M = align_up(M0, 32)
    K = align_up(K0, 4)
    if M != M0 or K != K0:
        wp = np.zeros((M, K), dtype=np.float32)
        wp[:M0, :K0] = w
        w = wp

    row_scale = np.maximum(np.max(np.abs(w), axis=1) / 127.0, 1e-12).astype(np.float32)
    q_i8 = np.clip(np.rint(w / row_scale[:, None]), -127, 127).astype(np.int8)

    w_rec = q_i8.astype(np.float32) * row_scale[:, None]
    cos = _cosine_f64(w, w_rec)

    packed = np.ascontiguousarray(
        q_i8.reshape(M // 32, 32, K // 4, 4).transpose(0, 2, 1, 3)
    )
    return packed.view(np.uint8).tobytes(), row_scale, cos


def quantize_emb_int8(emb_2d: np.ndarray) -> tuple[bytes, np.ndarray, float]:
    """Per-row symmetric INT8 embedding table [vocab_size, d_model] for O(1) DSP lookup."""
    w = np.ascontiguousarray(emb_2d, dtype=np.float32)
    row_scale = np.maximum(np.max(np.abs(w), axis=1) / 127.0, 1e-12).astype(np.float32)
    q_i8 = np.clip(np.rint(w / row_scale[:, None]), -127, 127).astype(np.int8)
    w_rec = q_i8.astype(np.float32) * row_scale[:, None]
    cos = _cosine_f64(w, w_rec)
    return q_i8.view(np.uint8).tobytes(), row_scale, cos


def orient_lora(w: np.ndarray, in_dim: int, out_dim: int, name: str) -> np.ndarray:
    """Ensure [M=out_dim, K=in_dim] for y = W @ x (BlinkDL .pth stores LoRA as [in_dim, out_dim])."""
    if w.shape == (in_dim, out_dim):
        return np.ascontiguousarray(w.T)
    if w.shape == (out_dim, in_dim):
        return np.ascontiguousarray(w)
    raise ValueError(f"{name}: unexpected LoRA shape {w.shape}, expected ({in_dim},{out_dim}) or ({out_dim},{in_dim})")


class SplitChunkAllocator:
    """Packs matrices into <= chunk_max_bytes buffers without ever splitting a single tensor."""
    def __init__(self, chunk_max_bytes: int, max_chunks: int = 4):
        self.chunk_max_bytes = chunk_max_bytes
        self.max_chunks = max_chunks
        self.chunks: list[bytearray] = [bytearray()]

    def add(self, data: bytes, name: str) -> tuple[int, int]:
        pad = align_up(len(data), 128) - len(data)
        total = len(data) + pad
        if total > self.chunk_max_bytes:
            raise ValueError(f"Tensor {name} ({total/1048576:.2f} MiB) exceeds chunk limit {self.chunk_max_bytes/1048576:.1f} MiB")

        if len(self.chunks[-1]) + total > self.chunk_max_bytes:
            if len(self.chunks) >= self.max_chunks:
                raise RuntimeError(
                    f"Exceeded {self.max_chunks} chunks at {name} ({total/1048576:.2f} MiB). "
                    f"Increase --chunk-mib or use --emb-dtype w4."
                )
            self.chunks.append(bytearray())

        cid = len(self.chunks) - 1
        off = len(self.chunks[cid])
        self.chunks[cid].extend(data)
        if pad:
            self.chunks[cid].extend(b"\x00" * pad)
        return cid, off


class MetaBlobBuilder:
    def __init__(self, base_offset: int):
        self.base_offset = base_offset
        self.buf = bytearray()

    def add_f32(self, arr: np.ndarray) -> int:
        raw = np.ascontiguousarray(arr, dtype="<f4").reshape(-1).tobytes()
        off = self.base_offset + len(self.buf)
        self.buf.extend(raw)
        pad = align_up(len(self.buf), 64) - len(self.buf)
        if pad:
            self.buf.extend(b"\x00" * pad)
        return off


def _unpack_w4_gemv_ref(p_bytes: bytes, x_q: np.ndarray, M: int, K: int) -> np.ndarray:
    arr = np.frombuffer(p_bytes, dtype=np.uint8).reshape(M // 32, K // 128, 17, 128)
    y_unpack = np.zeros(M, dtype=np.int64)
    for mb in range(M // 32):
        for gp in range(K // 128):
            sc = arr[mb, gp, 16].view("<u4")
            u0 = (sc & 0xFFFF).astype(np.int64)
            u1 = (sc >> 16).astype(np.int64)
            for g_local, u_vec in ((0, u0), (1, u1)):
                g_acc = np.zeros(32, dtype=np.int64)
                for p in range(8):
                    v = arr[mb, gp, g_local * 8 + p].reshape(32, 4)
                    lo = (v & 0x0F).astype(np.int64) - 8
                    hi = (v >> 4).astype(np.int64) - 8
                    k_lo = (2 * gp + g_local) * 64 + p * 8
                    g_acc += lo @ x_q[k_lo:k_lo + 4].astype(np.int64)
                    g_acc += hi @ x_q[k_lo + 4:k_lo + 8].astype(np.int64)
                y_unpack[mb * 32:(mb + 1) * 32] += g_acc * u_vec
    return y_unpack


def run_self_test() -> None:
    """Verify vectorized W4A8 (RTN & MSE) and W8A8 packers against scalar reference loops (max_diff == 0)."""
    rng = np.random.default_rng(855)
    M, K = 64, 256
    w = rng.standard_normal((M, K)).astype(np.float32) * 0.3
    w[0, 3] = 4.2
    w[5, 70] = -3.8
    x_q = rng.integers(-120, 121, size=(K,), dtype=np.int8)

    # 1a. W4A8 RTN bit-exact check
    p_bytes, row_scale, cos4_rtn = quantize_w4a8_group64(w, quant_opt="rtn")
    y_unpack = _unpack_w4_gemv_ref(p_bytes, x_q, M, K)
    wg = w.reshape(M, K // 64, 64)
    gs = np.max(np.abs(wg), axis=2) / 7.0
    rs = np.maximum(np.max(gs, axis=1), 1e-12)
    ur = np.clip(np.rint((gs / rs[:, None]) * 255.0), 0, 255).astype(np.int64)
    es = (rs[:, None] / 255.0) * ur.astype(np.float32)
    qs = np.where(es[:, :, None] > 0, np.clip(np.rint(wg / es[:, :, None]), -8, 7), 0).astype(np.int64)
    y_ref = np.sum(np.sum(qs * x_q.reshape(1, K // 64, 64).astype(np.int64), axis=2) * ur, axis=1)
    diff4_rtn = int(np.max(np.abs(y_unpack - y_ref)))
    assert diff4_rtn == 0, f"W4A8 RTN self-test failed: max_diff={diff4_rtn}"

    # 1b. W4A8 MSE bit-exact unpack + quality improvement check
    pm_bytes, rsm, cos4_mse = quantize_w4a8_group64(w, quant_opt="mse")
    ym_unpack = _unpack_w4_gemv_ref(pm_bytes, x_q, M, K)
    arr_m = np.frombuffer(pm_bytes, dtype=np.uint8).reshape(M // 32, K // 128, 17, 128)
    w_rec_m = np.zeros((M, K), dtype=np.float32)
    for mb in range(M // 32):
        for gp in range(K // 128):
            sc = arr_m[mb, gp, 16].view("<u4")
            u0 = (sc & 0xFFFF).astype(np.float32)
            u1 = (sc >> 16).astype(np.float32)
            assert np.max(u0) <= 255 and np.max(u1) <= 255, "u_raw exceeded 255!"
            for g_local, u_vec in ((0, u0), (1, u1)):
                es_v = (rsm[mb * 32:(mb + 1) * 32] / 255.0) * u_vec
                for p in range(8):
                    v = arr_m[mb, gp, g_local * 8 + p].reshape(32, 4)
                    lo = (v & 0x0F).astype(np.float32) - 8.0
                    hi = (v >> 4).astype(np.float32) - 8.0
                    k_lo = (2 * gp + g_local) * 64 + p * 8
                    w_rec_m[mb * 32:(mb + 1) * 32, k_lo:k_lo + 4] = lo * es_v[:, None]
                    w_rec_m[mb * 32:(mb + 1) * 32, k_lo + 4:k_lo + 8] = hi * es_v[:, None]
    y_f_unpack = ym_unpack.astype(np.float64) * (rsm.astype(np.float64) / 255.0)
    y_f_direct = w_rec_m.astype(np.float64) @ x_q.astype(np.float64)
    max_fdiff = float(np.max(np.abs(y_f_unpack - y_f_direct)))
    assert max_fdiff < 1e-4, f"W4A8 MSE unpack mismatch: {max_fdiff}"
    assert cos4_mse > cos4_rtn, f"Expected MSE cos ({cos4_mse}) > RTN cos ({cos4_rtn})"

    # 2. W8A8 bit-exact check
    p8_bytes, rs8, cos8 = quantize_w8a8(w)
    a8 = np.frombuffer(p8_bytes, dtype=np.int8).reshape(M // 32, K // 4, 32, 4)
    y8_unpack = np.zeros(M, dtype=np.int64)
    for mb in range(M // 32):
        for kb in range(K // 4):
            y8_unpack[mb * 32:(mb + 1) * 32] += a8[mb, kb].astype(np.int64) @ x_q[kb * 4:(kb + 1) * 4].astype(np.int64)
    q8 = np.clip(np.rint(w / rs8[:, None]), -127, 127).astype(np.int64)
    y8_ref = q8 @ x_q.astype(np.int64)
    diff8 = int(np.max(np.abs(y8_unpack - y8_ref)))
    assert diff8 == 0, f"W8A8 self-test failed: max_diff={diff8}"

    # 3. W4NF4 (C1f: NF4 vlut32 + u8 + 8b ZP) bit-exact check
    pn_bytes, rsn, cos_nf4 = quantize_w4nf4_group64_datafree(w)
    yn_unpack = unpack_w4nf4_gemv_ref(pn_bytes, x_q, M, K)
    arr_n = np.frombuffer(pn_bytes, dtype=np.uint8).reshape(M // 32, K // 128, 17, 128)
    w_rec_n = np.zeros((M, K), dtype=np.float32)
    for mb in range(M // 32):
        for gp in range(K // 128):
            meta = arr_n[mb, gp, 16].view("<u4")
            u0 = (meta & 0xFF).astype(np.float32)
            z0 = ((meta >> 8) & 0xFF).astype(np.float32)
            u1 = ((meta >> 16) & 0xFF).astype(np.float32)
            z1 = ((meta >> 24) & 0xFF).astype(np.float32)
            for gl, u_v, z_v in ((0, u0, z0), (1, u1, z1)):
                es_v = (rsn[mb * 32 : (mb + 1) * 32] / 255.0) * u_v
                for p in range(8):
                    v = arr_n[mb, gp, gl * 8 + p].reshape(32, 4)
                    lo = NF4_U8_NP[v & 0x0F].astype(np.float32) - z_v[:, None]
                    hi = NF4_U8_NP[v >> 4].astype(np.float32) - z_v[:, None]
                    k_lo = (2 * gp + gl) * 64 + p * 8
                    w_rec_n[mb * 32 : (mb + 1) * 32, k_lo : k_lo + 4] = lo * es_v[:, None]
                    w_rec_n[mb * 32 : (mb + 1) * 32, k_lo + 4 : k_lo + 8] = hi * es_v[:, None]
    yn_f_unpack = yn_unpack.astype(np.float64) * (rsn.astype(np.float64) / 255.0)
    yn_f_direct = w_rec_n.astype(np.float64) @ x_q.astype(np.float64)
    max_nf4_fdiff = float(np.max(np.abs(yn_f_unpack - yn_f_direct)))
    assert max_nf4_fdiff < 1e-4, f"W4NF4 unpack mismatch: {max_nf4_fdiff}"
    assert cos_nf4 > cos4_mse, f"Expected W4NF4 cos ({cos_nf4}) > W4A8-MSE cos ({cos4_mse})"

    # 4. Worst-case K=8192 int32 overflow boundary check (W4G64 & W4NF4)
    max_i8_acc = 128 * (64 * 8 * 127) * 255
    max_u8_acc = 128 * ((64 * 8 * 255 * 255 + 1) >> 1)
    max_nf4_i8_prod = 64 * 255 * 127 * 255
    max_nf4_u8_prod = 64 * 255 * 255 * 255
    max_nf4_i8_acc = 128 * ((max_nf4_i8_prod + (1 << 4)) >> 5)
    max_nf4_u8_acc = 128 * ((max_nf4_u8_prod + (1 << 5)) >> 6)
    assert max_i8_acc < (1 << 31) - 1, f"i8 K=8192 overflow: {max_i8_acc}"
    assert max_u8_acc < (1 << 31) - 1, f"u8 K=8192 overflow: {max_u8_acc}"
    assert max_nf4_i8_prod < (1 << 31) - 1 and max_nf4_u8_prod < (1 << 31) - 1
    assert max_nf4_i8_acc < (1 << 31) - 1 and max_nf4_u8_acc < (1 << 31) - 1

    print(
        f"[SELF-TEST PASS] W4A8-RTN diff={diff4_rtn} (cos={cos4_rtn:.6f}) | "
        f"W4A8-MSE fdiff={max_fdiff:.2e} (cos={cos4_mse:.6f}) | "
        f"W4NF4 fdiff={max_nf4_fdiff:.2e} (cos={cos_nf4:.6f}) | W8A8 diff={diff8} (cos={cos8:.6f}) | "
        f"K=8192 int32 max(nf4_i8={max_nf4_i8_acc:,}, nf4_u8={max_nf4_u8_acc:,} < 2^31-1)"
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--self-test", action="store_true", help="Run bit-exact packer self-test and exit")
    ap.add_argument("--model", type=Path, help="Input RWKV-7 .pth or .safetensors path")
    ap.add_argument("--out-dir", type=Path, help="Output directory for model.meta and w0..w3.bin")
    ap.add_argument("--chunk-mib", type=int, default=220, help="Max MiB per ION chunk (default: 220)")
    ap.add_argument("--emb-dtype", choices=["i8", "w4"], default="i8", help="Embedding format (default: i8)")
    ap.add_argument("--head-dtype", choices=["w4", "w8", "w4nf4"], default="w4", help="LM head format (default: w4)")
    ap.add_argument("--body-dtype", choices=["w4", "w8", "mixed-ffnv", "w4nf4"], default="w4", help="Body linear format (default: w4)")
    ap.add_argument("--quant-opt", choices=["rtn", "mse"], default="mse", help="Legacy W4A8 quantizer (default: mse)")
    ap.add_argument("--calib-mode", choices=["none", "gptq", "awq-gptq"], default="awq-gptq", help="C1f (w4nf4) calibration recipe (default: awq-gptq)")
    ap.add_argument("--awq-max-ratio", type=float, default=2.0, help="Conservative AWQ max channel scale ratio (default: 2.0)")
    ap.add_argument("--gptq-damp", type=float, default=0.01, help="GPTQ Hessian relative damping (default: 0.01)")
    env_vocab = os.environ.get("RWKV7_VOCAB")
    ap.add_argument(
        "--vocab",
        type=Path,
        default=Path(env_vocab) if env_vocab else None,
        help="RWKV vocab path for calibration (or set RWKV7_VOCAB)",
    )
    args = ap.parse_args()

    if args.self_test:
        run_self_test()
        return
    if not args.model or not args.out_dir:
        ap.error("--model and --out-dir are required unless --self-test is specified.")

    t_start = time.time()
    print(f"Loading checkpoint: {args.model}")
    if args.model.suffix == ".safetensors":
        from safetensors.torch import load_file
        raw_sd = load_file(str(args.model), device="cpu")
    else:
        raw_sd = torch.load(str(args.model), map_location="cpu", weights_only=True)
        if isinstance(raw_sd, dict) and "state_dict" in raw_sd:
            raw_sd = raw_sd["state_dict"]

    sd = {k.replace("model.", "", 1) if k.startswith("model.") else k: v for k, v in raw_sd.items()}
    consumed: set[str] = set()

    def get_np(key: str) -> np.ndarray:
        if key not in sd:
            raise KeyError(f"Missing required tensor key: {key}")
        consumed.add(key)
        return sd[key].detach().float().contiguous().numpy()

    emb_shape = tuple(sd["emb.weight"].shape)
    vocab_size, d_model = emb_shape
    ffn_dim = int(sd["blocks.0.ffn.key.weight"].shape[0])
    rk_shape = tuple(sd["blocks.0.att.r_k"].shape)
    if len(rk_shape) == 2:
        n_heads, head_dim = rk_shape
    else:
        head_dim = 64
        n_heads = d_model // head_dim

    layer_ids = sorted({
        int(k.split(".")[1])
        for k in sd.keys()
        if k.startswith("blocks.") and len(k.split(".")) > 2 and k.split(".")[1].isdigit()
    })
    n_layers = len(layer_ids)
    assert layer_ids == list(range(n_layers)), f"Non-contiguous layer ids: {layer_ids}"

    def infer_rank(key: str) -> int:
        s = tuple(sd[key].shape)
        return s[1] if s[0] == d_model else s[0]

    rank_w = infer_rank("blocks.0.att.w1")
    rank_a = infer_rank("blocks.0.att.a1")
    rank_v = infer_rank("blocks.1.att.v1") if n_layers > 1 else 0
    rank_g = infer_rank("blocks.0.att.g1")

    rank_w_pad = align_up(rank_w, 32)
    rank_a_pad = align_up(rank_a, 32)
    rank_v_pad = align_up(rank_v, 32) if rank_v > 0 else 0
    rank_g_pad = align_up(rank_g, 32)

    print(
        f"Detected RWKV-7: L={n_layers}, D={d_model}, H={n_heads}x{head_dim}, "
        f"FFN={ffn_dim}, V={vocab_size}, LoRA(w={rank_w}, a={rank_a}, v={rank_v}, g={rank_g})"
    )

    layer_table_bytes = n_layers * (14 * MAT_DESC_FMT.size + LAYER_VEC_FMT.size)
    meta_blob_start = align_up(HEADER_FMT.size + layer_table_bytes, 128)
    meta = MetaBlobBuilder(meta_blob_start)
    alloc = SplitChunkAllocator(args.chunk_mib * 1024 * 1024, max_chunks=4)

    def pack_w4_mat(key: str) -> tuple[tuple[int, int, int, int], float]:
        w_bytes, r_scale, cos = quantize_w4a8_group64(get_np(key), quant_opt=args.quant_opt)
        cid, off = alloc.add(w_bytes, key)
        sc_off = meta.add_f32(r_scale)
        return (cid, off, sc_off, MAT_W4G64), cos

    def pack_w8_body_mat(key: str) -> tuple[tuple[int, int, int, int], float]:
        w_bytes, r_scale, cos = quantize_w8a8(get_np(key))
        cid, off = alloc.add(w_bytes, key)
        sc_off = meta.add_f32(r_scale)
        return (cid, off, sc_off, MAT_W8), cos

    def pack_w4nf4_mat(key: str) -> tuple[tuple[int, int, int, int], float]:
        w_bytes, r_scale, cos = quantize_w4nf4_group64_datafree(get_np(key))
        cid, off = alloc.add(w_bytes, key)
        sc_off = meta.add_f32(r_scale)
        return (cid, off, sc_off, MAT_W4NF4), cos

    def pack_w8_lora_arr(arr: np.ndarray, key: str, in_dim: int, out_dim: int) -> tuple[tuple[int, int, int, int], float]:
        w = orient_lora(arr, in_dim, out_dim, key)
        w_bytes, r_scale, cos = quantize_w8a8(w)
        cid, off = alloc.add(w_bytes, key)
        sc_off = meta.add_f32(r_scale)
        return (cid, off, sc_off, 0), cos

    def pack_w8_lora(key: str, in_dim: int, out_dim: int) -> tuple[tuple[int, int, int, int], float]:
        return pack_w8_lora_arr(get_np(key), key, in_dim, out_dim)

    # Optional C1f sequential AWQ+GPTQ calibration across all layers
    c1f_calib_layers = None
    if args.body_dtype == "w4nf4" and args.calib_mode in ("gptq", "awq-gptq"):
        if args.vocab is None:
            ap.error("--vocab (or RWKV7_VOCAB) is required for --calib-mode gptq/awq-gptq.")
        torch.set_num_threads(min(16, torch.get_num_threads()))
        c1f_calib_layers = calibrate_and_pack_layers_c1f(
            sd=sd,
            n_layers=n_layers,
            d_model=d_model,
            n_heads=n_heads,
            head_dim=head_dim,
            vocab_path=args.vocab,
            use_awq=(args.calib_mode == "awq-gptq"),
            awq_max_ratio=args.awq_max_ratio,
            gptq_damp=args.gptq_damp,
        )

    # Global norms
    ln0_w_off = meta.add_f32(get_np("blocks.0.ln0.weight"))
    ln0_b_off = meta.add_f32(get_np("blocks.0.ln0.bias"))
    ln_out_w_off = meta.add_f32(get_np("ln_out.weight"))
    ln_out_b_off = meta.add_f32(get_np("ln_out.bias"))

    # 1. Pack HOT layers L0..L{n-1} FIRST (superpage pool priority)
    layer_descs = bytearray()
    w4_cos_list: list[float] = []
    w8_cos_list: list[float] = []

    for lid in range(n_layers):
        p = f"blocks.{lid}."
        mats: list[tuple[int, int, int, int]] = []
        cal_l = c1f_calib_layers[lid] if c1f_calib_layers is not None else None

        for sub in ("att.receptance.weight", "att.key.weight", "att.value.weight",
                    "att.output.weight", "ffn.key.weight", "ffn.value.weight"):
            if cal_l is not None:
                consumed.add(p + sub)
                w_bytes, r_scale, c = cal_l["packed_body"][sub]
                cid, off = alloc.add(w_bytes, p + sub)
                sc_off = meta.add_f32(r_scale)
                desc = (cid, off, sc_off, MAT_W4NF4)
                w4_cos_list.append(c)
            elif args.body_dtype == "w4nf4":
                desc, c = pack_w4nf4_mat(p + sub)
                w4_cos_list.append(c)
            else:
                use_w8 = (args.body_dtype == "w8") or (args.body_dtype == "mixed-ffnv" and sub == "ffn.value.weight")
                if use_w8:
                    desc, c = pack_w8_body_mat(p + sub)
                    w8_cos_list.append(c)
                else:
                    desc, c = pack_w4_mat(p + sub)
                    w4_cos_list.append(c)
            mats.append(desc)

        for k1, k2, rk, skip in (
            ("att.w1", "att.w2", rank_w, False),
            ("att.a1", "att.a2", rank_a, False),
            ("att.v1", "att.v2", rank_v, lid == 0),
            ("att.g1", "att.g2", rank_g, False),
        ):
            if skip:
                if p + k1 in sd:
                    consumed.add(p + k1)
                if p + k2 in sd:
                    consumed.add(p + k2)
                mats.append((INVALID_U32, 0, 0, 0))
                mats.append((INVALID_U32, 0, 0, 0))
            elif cal_l is not None:
                consumed.add(p + k1)
                consumed.add(p + k2)
                d1, c1 = pack_w8_lora_arr(cal_l["adjusted_lora"][k1], p + k1, d_model, rk)
                d2, c2 = pack_w8_lora_arr(cal_l["adjusted_lora"][k2], p + k2, rk, d_model)
                mats.append(d1)
                mats.append(d2)
                w8_cos_list.extend([c1, c2])
            else:
                d1, c1 = pack_w8_lora(p + k1, d_model, rk)
                d2, c2 = pack_w8_lora(p + k2, rk, d_model)
                mats.append(d1)
                mats.append(d2)
                w8_cos_list.extend([c1, c2])

        vec_keys = [
            "ln1.weight", "ln1.bias", "ln2.weight", "ln2.bias",
            "att.ln_x.weight", "att.ln_x.bias",
            "att.x_r", "att.x_w", "att.x_k", "att.x_v", "att.x_a", "att.x_g",
            "att.w0", "att.a0", "att.v0", "att.k_k", "att.k_a", "att.r_k",
            "ffn.x_k",
        ]
        v_offs: list[int] = []
        for vk in vec_keys:
            if lid == 0 and vk == "att.v0":
                if p + vk in sd:
                    consumed.add(p + vk)
                v_offs.append(INVALID_U32)
            elif cal_l is not None and vk in cal_l["adjusted_vecs"]:
                consumed.add(p + vk)
                v_offs.append(meta.add_f32(cal_l["adjusted_vecs"][vk]))
            else:
                v_offs.append(meta.add_f32(get_np(p + vk)))
        v_offs.extend([0, 0, 0, 0, 0])

        for m in mats:
            layer_descs.extend(MAT_DESC_FMT.pack(*m))
        layer_descs.extend(LAYER_VEC_FMT.pack(*v_offs))

        if (lid + 1) % 6 == 0 or lid == n_layers - 1:
            print(f"  Packed layers 0..{lid} (chunks={len(alloc.chunks)}, last={len(alloc.chunks[-1])/1048576:.1f} MiB)")

    # 2. Pack HOT head.weight right after layers
    if args.head_dtype == "w8":
        h_bytes, h_scale, head_cos = quantize_w8a8(get_np("head.weight"))
        h_cid, h_off = alloc.add(h_bytes, "head.weight")
        h_sc_off = meta.add_f32(h_scale)
        head_desc = (h_cid, h_off, h_sc_off, 0)
        head_dtype_id = HEAD_W8
        w8_cos_list.append(head_cos)
    elif args.head_dtype == "w4nf4":
        head_desc, head_cos = pack_w4nf4_mat("head.weight")
        head_dtype_id = HEAD_W4NF4
        w4_cos_list.append(head_cos)
    else:
        head_desc, head_cos = pack_w4_mat("head.weight")
        head_dtype_id = HEAD_W4G64
        w4_cos_list.append(head_cos)
    hot_bytes = sum(len(c) for c in alloc.chunks)

    # 3. Pack COLD emb.weight LAST so it never consumes early superpage chunks
    emb_np = get_np("emb.weight")
    if args.emb_dtype == "i8":
        emb_bytes, emb_scale, emb_cos = quantize_emb_int8(emb_np)
        emb_dtype_id = EMB_INT8
    else:
        emb_bytes, emb_scale, emb_cos = quantize_w4a8_group64(emb_np, quant_opt=args.quant_opt)
        emb_dtype_id = EMB_W4G64
    emb_cid, emb_off = alloc.add(emb_bytes, "emb.weight")
    emb_scale_off = meta.add_f32(emb_scale)

    unused = sorted(set(sd.keys()) - consumed)
    if unused:
        print(f"WARNING: Unconsumed keys in checkpoint: {unused}")

    # Assemble header + layer table + meta blob
    # Encode head_dtype in upper byte of emb_dtype for 100% 128B v2 compatibility
    packed_dtype_field = (head_dtype_id << 8) | emb_dtype_id
    chunk_sizes = [len(c) for c in alloc.chunks] + [0] * (4 - len(alloc.chunks))
    header = HEADER_FMT.pack(
        MAGIC, FMT_VERSION, n_layers, d_model, n_heads, head_dim, ffn_dim, vocab_size,
        rank_w, rank_a, rank_v, rank_g, rank_w_pad, rank_a_pad, rank_v_pad, rank_g_pad,
        len(alloc.chunks), chunk_sizes[0], chunk_sizes[1], chunk_sizes[2], chunk_sizes[3],
        emb_cid, emb_off, emb_scale_off, packed_dtype_field,
        head_desc[0], head_desc[1], head_desc[2],
        ln0_w_off, ln0_b_off, ln_out_w_off, ln_out_b_off,
    )

    meta_file_bytes = bytearray()
    meta_file_bytes.extend(header)
    meta_file_bytes.extend(layer_descs)
    pad_hdr = meta_blob_start - len(meta_file_bytes)
    if pad_hdr:
        meta_file_bytes.extend(b"\x00" * pad_hdr)
    meta_file_bytes.extend(meta.buf)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    (args.out_dir / "model.meta").write_bytes(meta_file_bytes)
    for idx, ch in enumerate(alloc.chunks):
        (args.out_dir / f"w{idx}.bin").write_bytes(ch)

    total_chunk_mib = sum(len(c) for c in alloc.chunks) / 1048576.0
    meta_mib = len(meta_file_bytes) / 1048576.0
    manifest = {
        "source": str(args.model),
        "n_layers": n_layers,
        "d_model": d_model,
        "n_heads": n_heads,
        "head_dim": head_dim,
        "ffn_dim": ffn_dim,
        "vocab_size": vocab_size,
        "lora_ranks": {"w": rank_w, "a": rank_a, "v": rank_v, "g": rank_g},
        "num_chunks": len(alloc.chunks),
        "chunk_mib": [round(len(c) / 1048576.0, 2) for c in alloc.chunks],
        "hot_mib": round(hot_bytes / 1048576.0, 2),
        "emb_dtype": args.emb_dtype,
        "head_dtype": args.head_dtype,
        "body_dtype": args.body_dtype,
        "quant_opt": args.quant_opt,
        "emb_chunk": emb_cid,
        "meta_mib": round(meta_mib, 2),
        "total_ion_mib": round(total_chunk_mib + meta_mib, 2),
        "mean_w4_cos": round(float(np.mean(w4_cos_list)), 6) if w4_cos_list else None,
        "min_w4_cos": round(float(np.min(w4_cos_list)), 6) if w4_cos_list else None,
        "mean_w8_cos": round(float(np.mean(w8_cos_list)), 6) if w8_cos_list else None,
        "emb_cos": round(emb_cos, 6),
        "head_cos": round(head_cos, 6),
        "unused_keys": unused,
    }
    (args.out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2))

    print("\n=== Conversion Summary ===")
    print(f"  Output dir    : {args.out_dir}")
    print(f"  Chunks        : {manifest['chunk_mib']} MiB (hot={manifest['hot_mib']} MiB, head={args.head_dtype}@w{head_desc[0]}, emb={args.emb_dtype}@w{emb_cid})")
    print(f"  Meta + Chunks : {meta_mib:.2f} + {total_chunk_mib:.2f} = {manifest['total_ion_mib']:.2f} MiB")
    print(f"  Quality (cos) : W4A8 mean={manifest['mean_w4_cos']} (min={manifest['min_w4_cos']}) | W8A8={manifest['mean_w8_cos']} | head={manifest['head_cos']} | emb={manifest['emb_cos']}")
    print(f"  Elapsed       : {time.time() - t_start:.1f}s")


if __name__ == "__main__":
    main()
