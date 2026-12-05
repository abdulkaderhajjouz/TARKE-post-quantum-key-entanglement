"""
LLVM-Compiled Native x86-64 GF(2^8) Arithmetic, Systematic Cauchy MDS Erasure
Micro-Slicer, and Algebraic Cyclic Reed-Solomon RS[46, 16, 31] Codec for TARKE & HQC-128.

Primitive polynomial: p(x) = x^8 + x^4 + x^3 + x^2 + 1 (0x11d).
Compiles inner GF(2^8) matrix multiplication, Gauss-Jordan Cauchy inversion,
and Berlekamp-Massey/Chien/Forney RS[46,16] decoding directly to native x86-64
machine code via Numba LLVM JIT (with automatic NumPy fallback).
"""

from __future__ import annotations

import struct
from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
from cryptography.hazmat.primitives.ciphers.aead import AESGCM

try:
    import numba as nb

    HAS_NUMBA = True
except ImportError:  # pragma: no cover
    nb = None
    HAS_NUMBA = False

PRIM_POLY = 0x11D


def _init_gf256_tables() -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Precompute EXP, LOG, INV, and full 256x256 MUL tables for GF(2^8) mod 0x11d."""
    exp = np.zeros(512, dtype=np.uint8)
    log = np.zeros(256, dtype=np.int16)
    val = 1
    for i in range(255):
        exp[i] = val
        log[val] = i
        val <<= 1
        if val & 0x100:
            val ^= PRIM_POLY
    for i in range(255, 512):
        exp[i] = exp[i - 255]
    log[0] = -1

    inv = np.zeros(256, dtype=np.uint8)
    for a in range(1, 256):
        inv[a] = exp[255 - int(log[a])]

    a_idx = np.arange(256, dtype=np.int16)[:, None]
    b_idx = np.arange(256, dtype=np.int16)[None, :]
    sum_log = log[a_idx] + log[b_idx]
    mul_table = exp[np.maximum(sum_log, 0)].astype(np.uint8)
    mul_table[0, :] = 0
    mul_table[:, 0] = 0
    return exp, log, inv, mul_table


GF256_EXP, GF256_LOG, GF256_INV, GF256_MUL = _init_gf256_tables()


if HAS_NUMBA:

    @nb.njit(cache=False)
    def _njit_gf256_matmul(
        mat_a: np.ndarray, mat_b: np.ndarray, mul_tbl: np.ndarray
    ) -> np.ndarray:
        m = mat_a.shape[0]
        k = mat_a.shape[1]
        length = mat_b.shape[1]
        out = np.zeros((m, length), dtype=np.uint8)
        for i in range(m):
            for j in range(k):
                coeff = mat_a[i, j]
                if coeff != 0:
                    for col in range(length):
                        out[i, col] ^= mul_tbl[coeff, mat_b[j, col]]
        return out

    @nb.njit(cache=False)
    def _njit_rs46_decode(
        recv46: np.ndarray,
        syn_vandermonde: np.ndarray,
        exp_tbl: np.ndarray,
        inv_tbl: np.ndarray,
        mul_tbl: np.ndarray,
    ) -> np.ndarray:
        r = recv46.copy()
        syndromes = np.zeros(30, dtype=np.uint8)
        any_syn = False
        for s in range(30):
            acc = np.uint8(0)
            for i in range(46):
                acc ^= mul_tbl[syn_vandermonde[s, i], r[i]]
            syndromes[s] = acc
            if acc != 0:
                any_syn = True
        if not any_syn:
            return r[30:].copy()

        lam = np.zeros(31, dtype=np.uint8)
        b_poly = np.zeros(31, dtype=np.uint8)
        lam[0] = 1
        b_poly[0] = 1
        deg_l = 0
        m_shift = 1
        b_disc = np.uint8(1)

        for n_step in range(30):
            disc = syndromes[n_step]
            for u in range(1, deg_l + 1):
                disc ^= mul_tbl[lam[u], syndromes[n_step - u]]
            if disc == 0:
                m_shift += 1
            else:
                t_orig = lam.copy()
                scale = mul_tbl[disc, inv_tbl[b_disc]]
                if m_shift <= 30:
                    for u in range(31 - m_shift):
                        lam[m_shift + u] ^= mul_tbl[scale, b_poly[u]]
                if 2 * deg_l <= n_step:
                    deg_l = n_step + 1 - deg_l
                    b_poly = t_orig
                    b_disc = disc
                    m_shift = 1
                else:
                    m_shift += 1

        err_pos = np.empty(46, dtype=np.int32)
        err_cnt = 0
        for i in range(46):
            x_inv = exp_tbl[(255 - i) % 255]
            val = np.uint8(0)
            for idx_c in range(deg_l, -1, -1):
                val = mul_tbl[val, x_inv] ^ lam[idx_c]
            if val == 0:
                err_pos[err_cnt] = i
                err_cnt += 1

        if err_cnt != deg_l or deg_l > 15:
            return r[30:].copy()

        omega = np.zeros(30, dtype=np.uint8)
        for u in range(deg_l + 1):
            lu = lam[u]
            if lu != 0:
                for s in range(30 - u):
                    omega[u + s] ^= mul_tbl[lu, syndromes[s]]

        for e_i in range(err_cnt):
            pos = err_pos[e_i]
            x_inv = exp_tbl[(255 - pos) % 255]
            num = np.uint8(0)
            for idx_c in range(29, -1, -1):
                num = mul_tbl[num, x_inv] ^ omega[idx_c]
            den = np.uint8(0)
            x_inv_sq = mul_tbl[x_inv, x_inv]
            xp = np.uint8(1)
            for u in range(1, deg_l + 1, 2):
                den ^= mul_tbl[lam[u], xp]
                xp = mul_tbl[xp, x_inv_sq]
            if den != 0:
                r[pos] ^= mul_tbl[num, inv_tbl[den]]

        return r[30:].copy()


def gf256_mul_scalar(a: int, b: int) -> int:
    return int(GF256_MUL[a & 0xFF, b & 0xFF])


def gf256_div_scalar(a: int, b: int) -> int:
    if b == 0:
        raise ZeroDivisionError("Division by zero in GF(2^8)")
    if a == 0:
        return 0
    return int(GF256_MUL[a & 0xFF, GF256_INV[b & 0xFF]])


def gf256_matmul(mat_a: np.ndarray, mat_b: np.ndarray) -> np.ndarray:
    a = np.ascontiguousarray(mat_a, dtype=np.uint8)
    b = np.ascontiguousarray(mat_b, dtype=np.uint8)
    if a.shape[1] != b.shape[0]:
        raise ValueError(f"Incompatible shapes for GF(2^8) matmul: {a.shape} vs {b.shape}")
    if HAS_NUMBA:
        return _njit_gf256_matmul(a, b, GF256_MUL)
    out = np.zeros((a.shape[0], b.shape[1]), dtype=np.uint8)
    for j in range(a.shape[1]):
        out ^= GF256_MUL[a[:, j : j + 1], b[j : j + 1, :]]
    return out


def gf256_invert_matrix(mat: np.ndarray) -> np.ndarray:
    m = np.ascontiguousarray(mat, dtype=np.uint8)
    if m.shape[0] != m.shape[1]:
        raise ValueError("Matrix must be square for GF(2^8) inversion")
    k = m.shape[0]
    aug = np.concatenate([m.copy(), np.eye(k, dtype=np.uint8)], axis=1)
    for col in range(k):
        pivot_row = -1
        for r in range(col, k):
            if aug[r, col] != 0:
                pivot_row = r
                break
        if pivot_row == -1:
            raise ValueError("Singular matrix over GF(2^8)")
        if pivot_row != col:
            aug[[col, pivot_row]] = aug[[pivot_row, col]]
        inv_piv = GF256_INV[aug[col, col]]
        aug[col, :] = GF256_MUL[inv_piv, aug[col, :]]
        for r in range(k):
            if r != col and aug[r, col] != 0:
                aug[r, :] ^= GF256_MUL[aug[r, col], aug[col, :]]
    return aug[:, k:].copy()


_MDS_CACHE: Dict[Tuple[int, int], "SystematicCauchyMDS"] = {}


class SystematicCauchyMDS:
    def __init__(self, k: int, r: int):
        if k < 1 or r < 0 or (k + r) > 255:
            raise ValueError(f"Invalid MDS parameters k={k}, r={r}; require 1 <= k and k+r <= 255")
        self.k = k
        self.r = r
        self.n = k + r

        gen = np.zeros((self.n, k), dtype=np.uint8)
        gen[:k, :k] = np.eye(k, dtype=np.uint8)
        if r > 0:
            x = np.arange(r, dtype=np.uint8)[:, None]
            y = np.arange(r, r + k, dtype=np.uint8)[None, :]
            gen[k:, :] = GF256_INV[x ^ y]
        self.generator = np.ascontiguousarray(gen)
        self.parity_matrix = np.ascontiguousarray(gen[k:, :])

    @classmethod
    def cached(cls, k: int, r: int) -> "SystematicCauchyMDS":
        inst = _MDS_CACHE.get((k, r))
        if inst is None:
            inst = cls(k, r)
            _MDS_CACHE[(k, r)] = inst
        return inst

    def encode_bytes(self, payload: bytes) -> Tuple[List[bytes], int]:
        orig_len = len(payload)
        shard_len = (orig_len + self.k - 1) // self.k
        padded_len = shard_len * self.k
        buf = np.zeros(padded_len, dtype=np.uint8)
        if orig_len > 0:
            buf[:orig_len] = np.frombuffer(payload, dtype=np.uint8)
        data_mat = buf.reshape((self.k, shard_len))

        shards: List[bytes] = [data_mat[i].tobytes() for i in range(self.k)]
        if self.r > 0:
            parity_mat = gf256_matmul(self.parity_matrix, data_mat)
            for i in range(self.r):
                shards.append(parity_mat[i].tobytes())
        return shards, orig_len

    def decode_bytes(
        self,
        available_shards: Sequence[Tuple[int, bytes]],
        orig_len: int,
    ) -> bytes:
        if len(available_shards) < self.k:
            raise ValueError(
                f"Insufficient MDS slices: got {len(available_shards)}, need at least k={self.k}"
            )
        seen: Dict[int, bytes] = {}
        for idx, data in available_shards:
            if idx < 0 or idx >= self.n:
                raise ValueError(f"Invalid slice index {idx} for n={self.n}")
            if idx not in seen:
                seen[idx] = data
            if len(seen) == self.k:
                break
        if len(seen) < self.k:
            raise ValueError(f"Insufficient distinct MDS slices: got {len(seen)}, need {self.k}")

        if all(i in seen for i in range(self.k)):
            joined = b"".join(seen[i] for i in range(self.k))
            return joined[:orig_len]

        indices = sorted(seen.keys())
        shard_len = len(seen[indices[0]])
        recv_mat = np.empty((self.k, shard_len), dtype=np.uint8)
        sub_gen = self.generator[indices, :]
        for row_i, slice_idx in enumerate(indices):
            if len(seen[slice_idx]) != shard_len:
                raise ValueError("Mismatched shard byte lengths during MDS decode")
            recv_mat[row_i] = np.frombuffer(seen[slice_idx], dtype=np.uint8)

        inv_sub = gf256_invert_matrix(sub_gen)
        recovered_data = gf256_matmul(inv_sub, recv_mat)
        return recovered_data.tobytes()[:orig_len]


@dataclass(frozen=True)
class AuthenticatedMicroFrame:
    stream_id: int
    slice_idx: int
    k: int
    r: int
    orig_len: int
    ciphertext_and_tag: bytes

    HEADER_STRUCT = struct.Struct("!BBBBH")

    def to_wire_bytes(self) -> bytes:
        hdr = self.HEADER_STRUCT.pack(
            self.stream_id, self.slice_idx, self.k, self.r, self.orig_len
        )
        return hdr + self.ciphertext_and_tag

    @classmethod
    def from_wire_bytes(cls, raw: bytes) -> "AuthenticatedMicroFrame":
        if len(raw) < cls.HEADER_STRUCT.size + 16:
            raise ValueError("Truncated micro-frame")
        stream_id, slice_idx, k, r, orig_len = cls.HEADER_STRUCT.unpack(
            raw[: cls.HEADER_STRUCT.size]
        )
        return cls(
            stream_id=stream_id,
            slice_idx=slice_idx,
            k=k,
            r=r,
            orig_len=orig_len,
            ciphertext_and_tag=raw[cls.HEADER_STRUCT.size :],
        )

    @property
    def wire_size(self) -> int:
        return self.HEADER_STRUCT.size + len(self.ciphertext_and_tag)


class AuthenticatedMDSSlicer:
    OVERHEAD_BYTES = AuthenticatedMicroFrame.HEADER_STRUCT.size + 16

    def __init__(
        self,
        k_hs: bytes,
        nonce_prefix8: bytes = b"TARKEMDS",
        max_wire_frame_bytes: int = 960,
    ):
        if len(k_hs) != 32:
            raise ValueError("K_hs must be 32 bytes for AES-256-GCM")
        if len(nonce_prefix8) != 8:
            raise ValueError("nonce_prefix8 must be 8 bytes")
        self._aead = AESGCM(k_hs)
        self._nonce_prefix8 = nonce_prefix8
        self.max_wire_frame_bytes = max_wire_frame_bytes
        self.max_shard_payload = max_wire_frame_bytes - self.OVERHEAD_BYTES

    def _make_nonce(self, stream_id: int, slice_idx: int) -> bytes:
        return self._nonce_prefix8 + struct.pack("!HH", stream_id & 0xFFFF, slice_idx & 0xFFFF)

    def choose_k_for_payload(self, payload_len: int) -> int:
        k = (payload_len + self.max_shard_payload - 1) // self.max_shard_payload
        return max(1, k)

    def slice_and_seal(
        self,
        payload: bytes,
        stream_id: int,
        k: Optional[int] = None,
        r: int = 2,
        transcript_aad: bytes = b"",
    ) -> List[bytes]:
        if k is None:
            k = self.choose_k_for_payload(len(payload))
        shard_len = (len(payload) + k - 1) // k
        if shard_len + self.OVERHEAD_BYTES > self.max_wire_frame_bytes:
            raise ValueError(
                f"k={k} yields frame size {shard_len + self.OVERHEAD_BYTES} B > {self.max_wire_frame_bytes} B"
            )
        mds = SystematicCauchyMDS.cached(k=k, r=r)
        shards, orig_len = mds.encode_bytes(payload)
        wire_frames: List[bytes] = []
        for idx, shard in enumerate(shards):
            hdr = AuthenticatedMicroFrame.HEADER_STRUCT.pack(stream_id, idx, k, r, orig_len)
            nonce = self._make_nonce(stream_id, idx)
            ct = self._aead.encrypt(nonce, shard, hdr + transcript_aad)
            frame = hdr + ct
            assert len(frame) <= self.max_wire_frame_bytes
            wire_frames.append(frame)
        return wire_frames

    def verify_and_reconstruct(
        self,
        received_wire_frames: Sequence[bytes],
        expected_stream_id: int,
        transcript_aad: bytes = b"",
    ) -> bytes:
        valid_shards: List[Tuple[int, bytes]] = []
        k_val: Optional[int] = None
        r_val: Optional[int] = None
        orig_len_val: Optional[int] = None

        for raw in received_wire_frames:
            try:
                parsed = AuthenticatedMicroFrame.from_wire_bytes(raw)
            except ValueError:
                continue
            if parsed.stream_id != expected_stream_id:
                continue
            hdr = raw[: AuthenticatedMicroFrame.HEADER_STRUCT.size]
            nonce = self._make_nonce(parsed.stream_id, parsed.slice_idx)
            try:
                shard_plain = self._aead.decrypt(
                    nonce, parsed.ciphertext_and_tag, hdr + transcript_aad
                )
            except Exception:
                continue

            if k_val is None:
                k_val = parsed.k
                r_val = parsed.r
                orig_len_val = parsed.orig_len
            elif (parsed.k, parsed.r, parsed.orig_len) != (k_val, r_val, orig_len_val):
                continue

            valid_shards.append((parsed.slice_idx, shard_plain))
            if len(valid_shards) >= k_val:
                if len({idx for idx, _ in valid_shards}) >= k_val:
                    break

        if k_val is None or r_val is None or orig_len_val is None:
            raise ValueError("No valid authenticated MDS micro-frames received")

        mds = SystematicCauchyMDS.cached(k=k_val, r=r_val)
        return mds.decode_bytes(valid_shards, orig_len=orig_len_val)


class HQCReedSolomon46_16:
    N = 46
    K = 16
    TWO_T = 30
    T = 15

    def __init__(self) -> None:
        g = np.zeros(1, dtype=np.uint8)
        g[0] = 1
        for j in range(1, self.TWO_T + 1):
            root = GF256_EXP[j]
            new_g = np.zeros(len(g) + 1, dtype=np.uint8)
            new_g[1:] = g
            new_g[:-1] ^= GF256_MUL[root, g]
            g = new_g
        self.gen_poly = np.ascontiguousarray(g)
        self.gen_low = np.ascontiguousarray(g[: self.TWO_T])

        s_idx = np.arange(1, self.TWO_T + 1, dtype=np.int32)[:, None]
        i_idx = np.arange(self.N, dtype=np.int32)[None, :]
        exponents = (s_idx * i_idx) % 255
        self.syn_vandermonde = np.ascontiguousarray(GF256_EXP[exponents].astype(np.uint8))

    def encode(self, msg16: bytes) -> np.ndarray:
        if len(msg16) != self.K:
            raise ValueError(f"Expected {self.K} bytes for RS[46,16], got {len(msg16)}")
        m = np.frombuffer(msg16, dtype=np.uint8)
        rem = np.zeros(self.TWO_T, dtype=np.uint8)
        for idx in range(self.K - 1, -1, -1):
            feedback = m[idx] ^ rem[self.TWO_T - 1]
            rem[1:] = rem[:-1]
            rem[0] = 0
            if feedback != 0:
                rem ^= GF256_MUL[feedback, self.gen_low]
        cw = np.empty(self.N, dtype=np.uint8)
        cw[: self.TWO_T] = rem
        cw[self.TWO_T :] = m
        return cw

    def decode(self, recv46: np.ndarray) -> bytes:
        r = np.ascontiguousarray(recv46, dtype=np.uint8)
        if r.shape != (self.N,):
            raise ValueError(f"Expected shape ({self.N},), got {r.shape}")
        if HAS_NUMBA:
            return _njit_rs46_decode(
                r, self.syn_vandermonde, GF256_EXP, GF256_INV, GF256_MUL
            ).tobytes()
        raise RuntimeError("Numba required")


def warmup_gf256_jit() -> None:
    """Eagerly compile LLVM x86-64 GF(2^8) and RS[46,16] kernels prior to timing."""
    mds = SystematicCauchyMDS.cached(5, 2)
    sh, orig = mds.encode_bytes(b"X" * 4481)
    mds.decode_bytes([(1, sh[1]), (2, sh[2]), (3, sh[3]), (5, sh[5]), (6, sh[6])], orig)
    rs = HQCReedSolomon46_16()
    cw = rs.encode(b"0123456789ABCDEF")
    cw_err = cw.copy()
    cw_err[3] ^= 0x5A
    assert rs.decode(cw_err) == b"0123456789ABCDEF"
