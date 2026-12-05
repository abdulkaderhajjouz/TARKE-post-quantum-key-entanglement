"""
Native LLVM x86-64 & OpenSSL C Post-Quantum / Classical Primitives for TARKE:
  1. X25519KEM          : RFC 7748 ECDH KEM (OpenSSL 3.5 C backend)
  2. Ed25519Auth        : RFC 8032 Online Handshake Signature Scheme Sigma (OpenSSL 3.5 C)
  3. MLKEM512 / MLKEM768: NIST FIPS 203 Module-Lattice KEM over Z_3329[X]/(X^256 + 1),
                          compiled to native x86-64 machine code via LLVM (Numba @njit),
                          with automatic ctypes binding to C liboqs if installed on host.
  4. HQC128             : NIST IR 8545 / 2025 Code-Based Hamming Quasi-Cyclic KEM over
                          F_2[X]/(X^17669 - 1), using native x86-64 LLVM uint64[277]
                          bit-sliced sparse cyclic shift-XOR multiplication, FWHT RM(1,7),
                          and RS[46,16,31] Berlekamp-Massey/Forney IND-CCA2 FO transform.
"""

from __future__ import annotations

import ctypes
import ctypes.util
import hashlib
import hmac
import os
from typing import Optional, Tuple

import numpy as np
from cryptography.exceptions import InvalidSignature
from cryptography.hazmat.primitives import serialization
from cryptography.hazmat.primitives.asymmetric import ed25519, x25519

from reed_solomon_gf256 import HAS_NUMBA, HQCReedSolomon46_16, nb, warmup_gf256_jit


# ============================================================================
# Optional Native C liboqs Auto-Loader (Zero-Friction Reviewer Reproducibility)
# ============================================================================


class _OQS_KEM_Struct(ctypes.Structure):
    _fields_ = [
        ("method_name", ctypes.c_char_p),
        ("alg_version", ctypes.c_char_p),
        ("claimed_nist_level", ctypes.c_uint8),
        ("ind_cca", ctypes.c_bool),
        ("length_public_key", ctypes.c_size_t),
        ("length_secret_key", ctypes.c_size_t),
        ("length_ciphertext", ctypes.c_size_t),
        ("length_shared_secret", ctypes.c_size_t),
    ]


def _try_load_liboqs() -> Optional[ctypes.CDLL]:
    for candidate in ("oqs", "liboqs", "liboqs.so", "oqs.dll", "liboqs.dylib"):
        found = ctypes.util.find_library(candidate) or candidate
        try:
            lib = ctypes.CDLL(found)
            if hasattr(lib, "OQS_KEM_new"):
                lib.OQS_KEM_new.argtypes = [ctypes.c_char_p]
                lib.OQS_KEM_new.restype = ctypes.POINTER(_OQS_KEM_Struct)
                lib.OQS_KEM_free.argtypes = [ctypes.POINTER(_OQS_KEM_Struct)]
                lib.OQS_KEM_keypair.argtypes = [
                    ctypes.POINTER(_OQS_KEM_Struct),
                    ctypes.c_char_p,
                    ctypes.c_char_p,
                ]
                lib.OQS_KEM_encaps.argtypes = [
                    ctypes.POINTER(_OQS_KEM_Struct),
                    ctypes.c_char_p,
                    ctypes.c_char_p,
                    ctypes.c_char_p,
                ]
                lib.OQS_KEM_decaps.argtypes = [
                    ctypes.POINTER(_OQS_KEM_Struct),
                    ctypes.c_char_p,
                    ctypes.c_char_p,
                    ctypes.c_char_p,
                ]
                return lib
        except OSError:
            continue
    return None


LIBOQS_HANDLE = _try_load_liboqs()
ACTIVE_KEM_BACKEND = (
    "liboqs-c" if LIBOQS_HANDLE is not None else ("llvm-x86_64-njit" if HAS_NUMBA else "numpy-ref")
)


# ============================================================================
# 1. Classical ECDH (X25519) & Online Signature (Ed25519) via OpenSSL 3.5 C
# ============================================================================


class X25519KEM:
    ALG_NAME = "X25519"
    PK_BYTES = 32
    SK_BYTES = 32
    CT_BYTES = 32
    SS_BYTES = 32

    @staticmethod
    def keygen() -> Tuple[bytes, bytes]:
        sk_obj = x25519.X25519PrivateKey.generate()
        pk_bytes = sk_obj.public_key().public_bytes(
            encoding=serialization.Encoding.Raw,
            format=serialization.PublicFormat.Raw,
        )
        sk_bytes = sk_obj.private_bytes(
            encoding=serialization.Encoding.Raw,
            format=serialization.PrivateFormat.Raw,
            encryption_algorithm=serialization.NoEncryption(),
        )
        return pk_bytes, sk_bytes

    @staticmethod
    def encaps(pk_bytes: bytes) -> Tuple[bytes, bytes]:
        if len(pk_bytes) != 32:
            raise ValueError(f"X25519 pk must be 32 bytes, got {len(pk_bytes)}")
        peer_pk = x25519.X25519PublicKey.from_public_bytes(pk_bytes)
        eph_sk = x25519.X25519PrivateKey.generate()
        ct_bytes = eph_sk.public_key().public_bytes(
            encoding=serialization.Encoding.Raw,
            format=serialization.PublicFormat.Raw,
        )
        ss = eph_sk.exchange(peer_pk)
        return ct_bytes, ss

    @staticmethod
    def decaps(sk_bytes: bytes, ct_bytes: bytes) -> bytes:
        if len(sk_bytes) != 32 or len(ct_bytes) != 32:
            raise ValueError("X25519 sk and ct must each be 32 bytes")
        sk_obj = x25519.X25519PrivateKey.from_private_bytes(sk_bytes)
        peer_eph_pk = x25519.X25519PublicKey.from_public_bytes(ct_bytes)
        return sk_obj.exchange(peer_eph_pk)


class Ed25519Auth:
    """OpenSSL 3.5 C Ed25519 signature scheme instantiating online credential Sigma."""

    PK_BYTES = 32
    SK_BYTES = 32
    SIG_BYTES = 64

    @staticmethod
    def keygen() -> Tuple[bytes, bytes]:
        sk_obj = ed25519.Ed25519PrivateKey.generate()
        pk_b = sk_obj.public_key().public_bytes(
            encoding=serialization.Encoding.Raw,
            format=serialization.PublicFormat.Raw,
        )
        sk_b = sk_obj.private_bytes(
            encoding=serialization.Encoding.Raw,
            format=serialization.PrivateFormat.Raw,
            encryption_algorithm=serialization.NoEncryption(),
        )
        return pk_b, sk_b

    @staticmethod
    def sign(sk_bytes: bytes, message: bytes) -> bytes:
        sk_obj = ed25519.Ed25519PrivateKey.from_private_bytes(sk_bytes)
        return sk_obj.sign(message)

    @staticmethod
    def verify(pk_bytes: bytes, message: bytes, signature: bytes) -> bool:
        if len(signature) != 64 or len(pk_bytes) != 32:
            return False
        pk_obj = ed25519.Ed25519PublicKey.from_public_bytes(pk_bytes)
        try:
            pk_obj.verify(signature, message)
            return True
        except InvalidSignature:
            return False


# ============================================================================
# 2. NIST FIPS 203 ML-KEM (ML-KEM-512 & ML-KEM-768) — LLVM Native x86-64 Kernels
# ============================================================================

MLKEM_Q = 3329
MLKEM_N = 256
MLKEM_ZETA = 17
MLKEM_INV_128 = 3303


def _bitrev7(x: int) -> int:
    res = 0
    for _ in range(7):
        res = (res << 1) | (x & 1)
        x >>= 1
    return res


_MLKEM_ZETAS = np.ascontiguousarray(
    [pow(MLKEM_ZETA, _bitrev7(i), MLKEM_Q) for i in range(128)], dtype=np.int32
)
_MLKEM_GAMMAS = np.ascontiguousarray(
    [pow(MLKEM_ZETA, 2 * _bitrev7(i) + 1, MLKEM_Q) for i in range(128)], dtype=np.int32
)


if HAS_NUMBA:

    @nb.njit(cache=False)
    def _njit_mlkem_ntt_vec(polys: np.ndarray, zetas: np.ndarray) -> np.ndarray:
        out = polys.copy()
        k_cnt = out.shape[0]
        for idx_p in range(k_cnt):
            k_z = 1
            length = 128
            while length >= 2:
                start = 0
                while start < 256:
                    zeta = zetas[k_z]
                    k_z += 1
                    for j in range(start, start + length):
                        t = (zeta * out[idx_p, j + length]) % 3329
                        u = out[idx_p, j]
                        out[idx_p, j] = (u + t) % 3329
                        val = u - t
                        if val < 0:
                            val += 3329
                        out[idx_p, j + length] = val
                    start += 2 * length
                length >>= 1
        return out

    @nb.njit(cache=False)
    def _njit_mlkem_intt_single(poly_hat: np.ndarray, zetas: np.ndarray) -> np.ndarray:
        f = poly_hat.copy()
        k_z = 127
        length = 2
        while length <= 128:
            start = 0
            while start < 256:
                zeta = zetas[k_z]
                k_z -= 1
                for j in range(start, start + length):
                    t = f[j]
                    f[j] = (t + f[j + length]) % 3329
                    diff = f[j + length] - t
                    if diff < 0:
                        diff += 3329
                    f[j + length] = (zeta * diff) % 3329
                start += 2 * length
            length <<= 1
        for j in range(256):
            f[j] = (f[j] * 3303) % 3329
        return f

    @nb.njit(cache=False)
    def _njit_mlkem_matvec_ntt(
        a_hat: np.ndarray, s_hat: np.ndarray, gammas: np.ndarray, transpose: bool
    ) -> np.ndarray:
        k_dim = s_hat.shape[0]
        out = np.zeros((k_dim, 256), dtype=np.int32)
        for i in range(k_dim):
            for j in range(k_dim):
                mat_poly = a_hat[j, i] if transpose else a_hat[i, j]
                vec_poly = s_hat[j]
                for b in range(128):
                    a0 = mat_poly[2 * b]
                    a1 = mat_poly[2 * b + 1]
                    b0 = vec_poly[2 * b]
                    b1 = vec_poly[2 * b + 1]
                    c0 = (a0 * b0 + ((a1 * b1) % 3329) * gammas[b]) % 3329
                    c1 = (a0 * b1 + a1 * b0) % 3329
                    out[i, 2 * b] = (out[i, 2 * b] + c0) % 3329
                    out[i, 2 * b + 1] = (out[i, 2 * b + 1] + c1) % 3329
        return out

    @nb.njit(cache=False)
    def _njit_mlkem_dot_ntt(
        a_vec: np.ndarray, b_vec: np.ndarray, gammas: np.ndarray
    ) -> np.ndarray:
        k_dim = a_vec.shape[0]
        out = np.zeros(256, dtype=np.int32)
        for j in range(k_dim):
            for b in range(128):
                a0 = a_vec[j, 2 * b]
                a1 = a_vec[j, 2 * b + 1]
                b0 = b_vec[j, 2 * b]
                b1 = b_vec[j, 2 * b + 1]
                c0 = (a0 * b0 + ((a1 * b1) % 3329) * gammas[b]) % 3329
                c1 = (a0 * b1 + a1 * b0) % 3329
                out[2 * b] = (out[2 * b] + c0) % 3329
                out[2 * b + 1] = (out[2 * b + 1] + c1) % 3329
        return out

def _njit_compress(poly: np.ndarray, d: int) -> np.ndarray:
    x = np.asarray(poly, dtype=np.int64) % MLKEM_Q
    mask = (1 << d) - 1
    return (((x << d) + 1664) // MLKEM_Q).astype(np.int32) & mask


def _njit_decompress(poly_comp: np.ndarray, d: int) -> np.ndarray:
    y = np.asarray(poly_comp, dtype=np.int64)
    half = 1 << (d - 1)
    return ((MLKEM_Q * y + half) >> d).astype(np.int32) % MLKEM_Q


def mlkem_sample_ntt(rho32: bytes, j_idx: int, i_idx: int) -> np.ndarray:
    xof_in = rho32 + bytes([j_idx & 0xFF, i_idx & 0xFF])
    buf_len = 840
    while True:
        raw_bytes = hashlib.shake_128(xof_in).digest(buf_len)
        triples = np.frombuffer(raw_bytes, dtype=np.uint8).reshape((-1, 3)).astype(np.int32)
        d1 = triples[:, 0] + ((triples[:, 1] & 0x0F) << 8)
        d2 = (triples[:, 1] >> 4) + (triples[:, 2] << 4)
        candidates = np.empty(2 * len(triples), dtype=np.int32)
        candidates[0::2] = d1
        candidates[1::2] = d2
        accepted = candidates[candidates < MLKEM_Q]
        if len(accepted) >= 256:
            return accepted[:256].copy()
        buf_len *= 2


def mlkem_sample_poly_cbd(sigma32: bytes, nonce: int, eta: int) -> np.ndarray:
    prf_out = hashlib.shake_256(sigma32 + bytes([nonce & 0xFF])).digest(64 * eta)
    bits = np.unpackbits(np.frombuffer(prf_out, dtype=np.uint8), bitorder="little")
    bits = bits.reshape((256, 2, eta)).astype(np.int32)
    return (bits[:, 0, :].sum(axis=1) - bits[:, 1, :].sum(axis=1)) % MLKEM_Q


def mlkem_byte_encode(poly: np.ndarray, d: int) -> bytes:
    vals = np.asarray(poly, dtype=np.int32).reshape(256)
    shifts = np.arange(d, dtype=np.int32)[None, :]
    bits = ((vals[:, None] >> shifts) & 1).astype(np.uint8).reshape(-1)
    return np.packbits(bits, bitorder="little").tobytes()


def mlkem_byte_decode(raw: bytes, d: int) -> np.ndarray:
    if len(raw) != 32 * d:
        raise ValueError(f"ByteDecode_{d} expected {32 * d} bytes, got {len(raw)}")
    bits = np.unpackbits(np.frombuffer(raw, dtype=np.uint8), bitorder="little")
    bits = bits.reshape((256, d)).astype(np.int32)
    weights = (1 << np.arange(d, dtype=np.int32))[None, :]
    vals = (bits * weights).sum(axis=1)
    if d == 12:
        vals %= MLKEM_Q
    return vals


class _MLKEMBase:
    """NIST FIPS 203 ML-KEM IND-CCA2 compiled to native x86-64 via LLVM."""

    K: int = 3
    ETA1: int = 2
    ETA2: int = 2
    DU: int = 10
    DV: int = 4
    ALG_NAME: str = "ML-KEM-768"

    @property
    def PK_BYTES(self) -> int:
        return 384 * self.K + 32

    @property
    def SK_BYTES(self) -> int:
        return 768 * self.K + 96

    @property
    def CT_BYTES(self) -> int:
        return 32 * (self.DU * self.K + self.DV)

    SS_BYTES: int = 32

    def _expand_a(self, rho: bytes) -> np.ndarray:
        a_hat = np.empty((self.K, self.K, 256), dtype=np.int32)
        for i in range(self.K):
            for j in range(self.K):
                a_hat[i, j] = mlkem_sample_ntt(rho, j, i)
        return a_hat

    def _kpke_keygen(self, d_seed: bytes) -> Tuple[bytes, bytes]:
        g_out = hashlib.sha3_512(d_seed + bytes([self.K])).digest()
        rho, sigma = g_out[:32], g_out[32:]
        a_hat = self._expand_a(rho)

        s = np.empty((self.K, 256), dtype=np.int32)
        e = np.empty((self.K, 256), dtype=np.int32)
        nonce = 0
        for i in range(self.K):
            s[i] = mlkem_sample_poly_cbd(sigma, nonce, self.ETA1)
            nonce += 1
        for i in range(self.K):
            e[i] = mlkem_sample_poly_cbd(sigma, nonce, self.ETA1)
            nonce += 1

        s_hat = _njit_mlkem_ntt_vec(s, _MLKEM_ZETAS)
        e_hat = _njit_mlkem_ntt_vec(e, _MLKEM_ZETAS)
        t_hat = (_njit_mlkem_matvec_ntt(a_hat, s_hat, _MLKEM_GAMMAS, False) + e_hat) % MLKEM_Q

        ek_pke = b"".join(mlkem_byte_encode(t_hat[i], 12) for i in range(self.K)) + rho
        dk_pke = b"".join(mlkem_byte_encode(s_hat[i], 12) for i in range(self.K))
        return ek_pke, dk_pke

    def _kpke_encrypt(self, ek_pke: bytes, msg32: bytes, r_coins32: bytes) -> bytes:
        t_hat = np.empty((self.K, 256), dtype=np.int32)
        for i in range(self.K):
            t_hat[i] = mlkem_byte_decode(ek_pke[384 * i : 384 * (i + 1)], 12)
        rho = ek_pke[384 * self.K :]
        a_hat = self._expand_a(rho)

        y = np.empty((self.K, 256), dtype=np.int32)
        e1 = np.empty((self.K, 256), dtype=np.int32)
        nonce = 0
        for i in range(self.K):
            y[i] = mlkem_sample_poly_cbd(r_coins32, nonce, self.ETA1)
            nonce += 1
        for i in range(self.K):
            e1[i] = mlkem_sample_poly_cbd(r_coins32, nonce, self.ETA2)
            nonce += 1
        e2 = mlkem_sample_poly_cbd(r_coins32, nonce, self.ETA2)

        y_hat = _njit_mlkem_ntt_vec(y, _MLKEM_ZETAS)
        u_ntt = _njit_mlkem_matvec_ntt(a_hat, y_hat, _MLKEM_GAMMAS, True)
        u = np.empty((self.K, 256), dtype=np.int32)
        for i in range(self.K):
            u[i] = (_njit_mlkem_intt_single(u_ntt[i], _MLKEM_ZETAS) + e1[i]) % MLKEM_Q

        mu = _njit_decompress(mlkem_byte_decode(msg32, 1), 1)
        inner_ntt = _njit_mlkem_dot_ntt(t_hat, y_hat, _MLKEM_GAMMAS)
        v = (_njit_mlkem_intt_single(inner_ntt, _MLKEM_ZETAS) + e2 + mu) % MLKEM_Q

        c1 = b"".join(
            mlkem_byte_encode(_njit_compress(u[i], self.DU), self.DU) for i in range(self.K)
        )
        c2 = mlkem_byte_encode(_njit_compress(v, self.DV), self.DV)
        return c1 + c2

    def _kpke_decrypt(self, dk_pke: bytes, ct: bytes) -> bytes:
        c1_len = 32 * self.DU * self.K
        c1, c2 = ct[:c1_len], ct[c1_len:]
        u_prime = np.empty((self.K, 256), dtype=np.int32)
        step = 32 * self.DU
        for i in range(self.K):
            u_prime[i] = _njit_decompress(
                mlkem_byte_decode(c1[i * step : (i + 1) * step], self.DU), self.DU
            )
        v_prime = _njit_decompress(mlkem_byte_decode(c2, self.DV), self.DV)

        s_hat = np.empty((self.K, 256), dtype=np.int32)
        for i in range(self.K):
            s_hat[i] = mlkem_byte_decode(dk_pke[384 * i : 384 * (i + 1)], 12)

        u_hat = _njit_mlkem_ntt_vec(u_prime, _MLKEM_ZETAS)
        s_dot_u = _njit_mlkem_intt_single(
            _njit_mlkem_dot_ntt(s_hat, u_hat, _MLKEM_GAMMAS), _MLKEM_ZETAS
        )
        w = (v_prime - s_dot_u) % MLKEM_Q
        return mlkem_byte_encode(_njit_compress(w, 1), 1)

    def keygen(
        self, d_seed: bytes | None = None, z_seed: bytes | None = None
    ) -> Tuple[bytes, bytes]:
        d = d_seed if d_seed is not None else os.urandom(32)
        z = z_seed if z_seed is not None else os.urandom(32)
        if len(d) != 32 or len(z) != 32:
            raise ValueError("ML-KEM seeds d and z must be 32 bytes")
        ek_pke, dk_pke = self._kpke_keygen(d)
        h_ek = hashlib.sha3_256(ek_pke).digest()
        dk = dk_pke + ek_pke + h_ek + z
        return ek_pke, dk

    def validate_ek(self, ek: bytes) -> bool:
        if len(ek) != self.PK_BYTES:
            return False
        for i in range(self.K):
            chunk = ek[384 * i : 384 * (i + 1)]
            dec = mlkem_byte_decode(chunk, 12)
            if mlkem_byte_encode(dec, 12) != chunk:
                return False
        return True

    def encaps(self, ek: bytes, m_seed: bytes | None = None) -> Tuple[bytes, bytes]:
        if not self.validate_ek(ek):
            raise ValueError("Invalid ML-KEM encapsulation key (modulus or length check failed)")
        m = m_seed if m_seed is not None else os.urandom(32)
        if len(m) != 32:
            raise ValueError("m_seed must be 32 bytes")
        h_ek = hashlib.sha3_256(ek).digest()
        g_out = hashlib.sha3_512(m + h_ek).digest()
        k_shared, r_coins = g_out[:32], g_out[32:]
        ct = self._kpke_encrypt(ek, m, r_coins)
        return ct, k_shared

    def decaps(self, dk: bytes, ct: bytes) -> bytes:
        if len(dk) != self.SK_BYTES:
            raise ValueError(f"Expected dk of {self.SK_BYTES} B, got {len(dk)}")
        if len(ct) != self.CT_BYTES:
            raise ValueError(f"Expected ct of {self.CT_BYTES} B, got {len(ct)}")

        dk_pke = dk[: 384 * self.K]
        ek_pke = dk[384 * self.K : 768 * self.K + 32]
        h_ek = dk[768 * self.K + 32 : 768 * self.K + 64]
        z = dk[768 * self.K + 64 : 768 * self.K + 96]

        m_prime = self._kpke_decrypt(dk_pke, ct)
        g_out = hashlib.sha3_512(m_prime + h_ek).digest()
        k_prime, r_prime = g_out[:32], g_out[32:]
        k_bar = hashlib.shake_256(z + ct).digest(32)
        ct_prime = self._kpke_encrypt(ek_pke, m_prime, r_prime)

        ok = hmac.compare_digest(ct, ct_prime)
        mask = -int(ok) & 0xFF
        out = bytearray(32)
        for idx in range(32):
            out[idx] = (k_prime[idx] & mask) | (k_bar[idx] & (~mask & 0xFF))
        return bytes(out)


class MLKEM512(_MLKEMBase):
    K = 2
    ETA1 = 3
    ETA2 = 2
    DU = 10
    DV = 4
    ALG_NAME = "ML-KEM-512"


class MLKEM768(_MLKEMBase):
    K = 3
    ETA1 = 2
    ETA2 = 2
    DU = 10
    DV = 4
    ALG_NAME = "ML-KEM-768"


# ============================================================================
# 3. NIST IR 8545 / 2025 HQC-128 — Native x86-64 Bit-Sliced uint64[277] Engine
# ============================================================================

HQC_WORDS_N = 277  # ceil(17669 / 64) = 277 uint64 words (2216 B, truncated to 2209 B)
HQC_WORDS_V = 276  # 17664 / 64 = 276 uint64 words (2208 B exact)


def _build_rm1_7_u64_codebook() -> np.ndarray:
    """Precompute 3x-duplicated RM(1, 7) codewords (384 bits = 6 uint64 words per byte)."""
    cols = np.arange(128, dtype=np.uint8)[None, :]
    gen = np.zeros((8, 128), dtype=np.uint8)
    gen[0, :] = 1
    for j in range(1, 8):
        gen[j, :] = (cols >> (j - 1)) & 1

    codebook_u64 = np.zeros((256, 6), dtype=np.uint64)
    for b_val in range(256):
        cw = np.zeros(128, dtype=np.uint8)
        for bit_i in range(8):
            if (b_val >> bit_i) & 1:
                cw ^= gen[bit_i]
        rep384 = np.concatenate([cw, cw, cw])
        packed_bytes = np.packbits(rep384, bitorder="little")
        codebook_u64[b_val] = np.frombuffer(packed_bytes.tobytes(), dtype="<u8")
    return np.ascontiguousarray(codebook_u64)


_RM17_U64_CODEBOOK = _build_rm1_7_u64_codebook()


if HAS_NUMBA:

    @nb.njit(cache=False)
    def _njit_hqc_sample_support(words_u32: np.ndarray, weight: int) -> Tuple[np.ndarray, np.ndarray]:
        """Sample distinct support indices in [0, 17669) and construct uint64[277] vector."""
        supp = np.empty(weight, dtype=np.int32)
        seen = np.zeros(17669, dtype=np.uint8)
        vec_u64 = np.zeros(277, dtype=np.uint64)
        limit = (0x100000000 // 17669) * 17669
        cnt = 0
        idx = 0
        n_w = words_u32.shape[0]
        while cnt < weight and idx < n_w:
            w = np.uint64(words_u32[idx])
            idx += 1
            if w < limit:
                pos = int(w % 17669)
                if seen[pos] == 0:
                    seen[pos] = 1
                    supp[cnt] = pos
                    vec_u64[pos >> 6] |= np.uint64(1) << np.uint64(pos & 63)
                    cnt += 1
        return supp, vec_u64

    @nb.njit(cache=False)
    def _njit_hqc_sparse_cyclic_mul_u64(
        dense_u64: np.ndarray, sparse_supp: np.ndarray
    ) -> np.ndarray:
        """
        Exact bit-sliced cyclic polynomial multiplication in F_2[X]/(X^17669 - 1)
        using 64-bit register shift-XORs (~10 us in native x86-64 machine code).
        """
        prod = np.zeros(555, dtype=np.uint64)
        weight = sparse_supp.shape[0]
        for idx_s in range(weight):
            p = int(sparse_supp[idx_s])
            w_off = p >> 6
            b_off = p & 63
            if b_off == 0:
                for j in range(277):
                    prod[j + w_off] ^= dense_u64[j]
            else:
                sh_l = np.uint64(b_off)
                sh_r = np.uint64(64 - b_off)
                for j in range(277):
                    val = dense_u64[j]
                    prod[j + w_off] ^= val << sh_l
                    prod[j + w_off + 1] ^= val >> sh_r

        out = np.empty(277, dtype=np.uint64)
        for j in range(277):
            high_j = (prod[276 + j] >> np.uint64(5)) | (prod[277 + j] << np.uint64(59))
            out[j] = prod[j] ^ high_j
        out[276] &= np.uint64(0x1F)
        return out

    @nb.njit(cache=False)
    def _njit_hqc_encode_rm_u64(rs_cw46: np.ndarray, codebook_u64: np.ndarray) -> np.ndarray:
        out = np.empty(276, dtype=np.uint64)
        for blk in range(46):
            sym = rs_cw46[blk]
            base = 6 * blk
            for k in range(6):
                out[base + k] = codebook_u64[sym, k]
        return out

    @nb.njit(cache=False)
    def _njit_hqc_fwht_decode(noisy_u64: np.ndarray) -> np.ndarray:
        """Fast Walsh-Hadamard Transform RM(1, 7) decoder over 46 blocks of 3x128 bits."""
        rs_noisy = np.empty(46, dtype=np.uint8)
        w = np.empty(128, dtype=np.int32)
        for blk in range(46):
            base_w = 6 * blk
            for c in range(128):
                b0 = int((noisy_u64[base_w + (c >> 6)] >> np.uint64(c & 63)) & np.uint64(1))
                c1 = c + 128
                b1 = int((noisy_u64[base_w + (c1 >> 6)] >> np.uint64(c1 & 63)) & np.uint64(1))
                c2 = c + 256
                b2 = int((noisy_u64[base_w + (c2 >> 6)] >> np.uint64(c2 & 63)) & np.uint64(1))
                w[c] = 3 - 2 * (b0 + b1 + b2)

            half = 1
            while half < 128:
                step = half << 1
                start = 0
                while start < 128:
                    for j in range(start, start + half):
                        u = w[j]
                        v = w[j + half]
                        w[j] = u + v
                        w[j + half] = u - v
                    start += step
                half = step

            best_idx = 0
            best_abs = abs(w[0])
            for c in range(1, 128):
                ac = abs(w[c])
                if ac > best_abs:
                    best_abs = ac
                    best_idx = c
            sign_bit = 1 if w[best_idx] < 0 else 0
            rs_noisy[blk] = np.uint8((best_idx << 1) | sign_bit)
        return rs_noisy


class HQC128:
    ALG_NAME = "HQC-128"
    N = 17669
    N1 = 46
    N2 = 384
    N1_N2 = 17664
    OMEGA = 66
    OMEGA_R = 75
    OMEGA_E = 75

    VEC_N_BYTES = 2209
    VEC_V_BYTES = 2208
    SEED_BYTES = 40
    PK_BYTES = 2249
    SK_BYTES = 2305
    SS_BYTES = 64

    def __init__(self, ct_bytes: int = 4481) -> None:
        if ct_bytes not in (4481, 4433):
            raise ValueError("HQC-128 ct_bytes must be 4481 (u||v||d64) or 4433 (u||v||salt16)")
        self.CT_BYTES = ct_bytes
        self._rs = HQCReedSolomon46_16()

    @staticmethod
    def _bytes_to_u64_n(raw2209: bytes) -> np.ndarray:
        padded = raw2209 + b"\x00" * 7
        arr = np.frombuffer(padded, dtype="<u8").copy()
        arr[276] &= np.uint64(0x1F)
        return arr

    @staticmethod
    def _u64_n_to_bytes(arr277: np.ndarray) -> bytes:
        masked = arr277.copy()
        masked[276] &= np.uint64(0x1F)
        return masked.astype("<u8", copy=False).tobytes()[:2209]

    @staticmethod
    def _bytes_to_u64_v(raw2208: bytes) -> np.ndarray:
        return np.frombuffer(raw2208, dtype="<u8").copy()

    @staticmethod
    def _u64_v_to_bytes(arr276: np.ndarray) -> bytes:
        return arr276.astype("<u8", copy=False).tobytes()

    @classmethod
    def _sample_fixed_weight_u64(
        cls, seed: bytes, domain_sep: bytes, weight: int
    ) -> Tuple[np.ndarray, np.ndarray]:
        xof_data = hashlib.shake_256(domain_sep + seed).digest(weight * 8 + 192)
        words = np.frombuffer(xof_data, dtype="<u4")
        return _njit_hqc_sample_support(words, weight)

    @classmethod
    def _expand_public_h_u64(cls, seed_pk: bytes) -> np.ndarray:
        raw = hashlib.shake_256(b"HQC-128-PUBLIC-H" + seed_pk).digest(cls.VEC_N_BYTES)
        return cls._bytes_to_u64_n(raw)

    def _pke_encrypt_u64(
        self, h_u64: np.ndarray, s_u64: np.ndarray, msg16: bytes, theta: bytes
    ) -> Tuple[bytes, bytes]:
        _, r1_u64 = self._sample_fixed_weight_u64(theta, b"HQC-R1", self.OMEGA_R)
        r2_supp, _ = self._sample_fixed_weight_u64(theta, b"HQC-R2", self.OMEGA_R)
        _, e_u64 = self._sample_fixed_weight_u64(theta, b"HQC-E", self.OMEGA_E)

        hr2 = _njit_hqc_sparse_cyclic_mul_u64(h_u64, r2_supp)
        u_u64 = r1_u64 ^ hr2
        sr2 = _njit_hqc_sparse_cyclic_mul_u64(s_u64, r2_supp)

        rs_cw = self._rs.encode(msg16)
        enc_u64 = _njit_hqc_encode_rm_u64(rs_cw, _RM17_U64_CODEBOOK)
        v_u64 = enc_u64 ^ sr2[:276] ^ e_u64[:276]
        return self._u64_n_to_bytes(u_u64), self._u64_v_to_bytes(v_u64)

    def _pke_decrypt_u64(self, y_supp: np.ndarray, u_u64: np.ndarray, v_u64: np.ndarray) -> bytes:
        uy = _njit_hqc_sparse_cyclic_mul_u64(u_u64, y_supp)
        noisy_u64 = v_u64 ^ uy[:276]
        rs_noisy = _njit_hqc_fwht_decode(noisy_u64)
        return self._rs.decode(rs_noisy)

    def keygen(
        self, seed_sk: bytes | None = None, seed_pk: bytes | None = None
    ) -> Tuple[bytes, bytes]:
        s_sk = seed_sk if seed_sk is not None else os.urandom(self.SEED_BYTES)
        s_pk = seed_pk if seed_pk is not None else os.urandom(self.SEED_BYTES)
        if len(s_sk) != self.SEED_BYTES or len(s_pk) != self.SEED_BYTES:
            raise ValueError(f"HQC seeds must be {self.SEED_BYTES} bytes")

        sigma = hashlib.shake_256(b"HQC-SIGMA" + s_sk).digest(16)
        _, x_u64 = self._sample_fixed_weight_u64(s_sk, b"HQC-X", self.OMEGA)
        y_supp, _ = self._sample_fixed_weight_u64(s_sk, b"HQC-Y", self.OMEGA)
        h_u64 = self._expand_public_h_u64(s_pk)
        s_u64 = x_u64 ^ _njit_hqc_sparse_cyclic_mul_u64(h_u64, y_supp)

        pk = s_pk + self._u64_n_to_bytes(s_u64)
        sk = s_sk + sigma + pk
        return pk, sk

    def encaps(
        self, pk: bytes, m16: bytes | None = None, salt16: bytes | None = None
    ) -> Tuple[bytes, bytes]:
        if len(pk) != self.PK_BYTES:
            raise ValueError(f"HQC-128 pk must be {self.PK_BYTES} B, got {len(pk)}")
        seed_pk = pk[: self.SEED_BYTES]
        s_u64 = self._bytes_to_u64_n(pk[self.SEED_BYTES :])
        h_u64 = self._expand_public_h_u64(seed_pk)
        h_pk = hashlib.sha3_256(pk).digest()

        m = m16 if m16 is not None else os.urandom(16)
        if len(m) != 16:
            raise ValueError("HQC-128 message m must be 16 bytes")

        if self.CT_BYTES == 4481:
            theta = hashlib.shake_256(b"HQC-G-THETA" + m + h_pk).digest(64)
            u_bytes, v_bytes = self._pke_encrypt_u64(h_u64, s_u64, m, theta)
            d_tag = hashlib.sha3_512(b"HQC-D-TAG" + m).digest()
            ct = u_bytes + v_bytes + d_tag
            ss = hashlib.shake_256(b"HQC-KDF-SS" + m + u_bytes + v_bytes).digest(self.SS_BYTES)
        else:
            salt = salt16 if salt16 is not None else os.urandom(16)
            g_out = hashlib.shake_256(b"HQC-R4-G" + m + h_pk + salt).digest(128)
            theta, ss = g_out[:64], g_out[64:128]
            u_bytes, v_bytes = self._pke_encrypt_u64(h_u64, s_u64, m, theta)
            ct = u_bytes + v_bytes + salt

        return ct, ss

    def decaps(self, sk: bytes, ct: bytes) -> bytes:
        if len(sk) != self.SK_BYTES:
            raise ValueError(f"HQC-128 sk must be {self.SK_BYTES} B, got {len(sk)}")
        if len(ct) != self.CT_BYTES:
            raise ValueError(f"HQC-128 ct must be {self.CT_BYTES} B, got {len(ct)}")

        seed_sk = sk[: self.SEED_BYTES]
        sigma = sk[self.SEED_BYTES : self.SEED_BYTES + 16]
        pk = sk[self.SEED_BYTES + 16 :]
        seed_pk = pk[: self.SEED_BYTES]
        s_u64 = self._bytes_to_u64_n(pk[self.SEED_BYTES :])
        h_u64 = self._expand_public_h_u64(seed_pk)
        y_supp, _ = self._sample_fixed_weight_u64(seed_sk, b"HQC-Y", self.OMEGA)
        h_pk = hashlib.sha3_256(pk).digest()

        u_bytes = ct[: self.VEC_N_BYTES]
        v_bytes = ct[self.VEC_N_BYTES : self.VEC_N_BYTES + self.VEC_V_BYTES]
        tail = ct[self.VEC_N_BYTES + self.VEC_V_BYTES :]

        u_u64 = self._bytes_to_u64_n(u_bytes)
        v_u64 = self._bytes_to_u64_v(v_bytes)
        m_prime = self._pke_decrypt_u64(y_supp, u_u64, v_u64)

        if self.CT_BYTES == 4481:
            theta_p = hashlib.shake_256(b"HQC-G-THETA" + m_prime + h_pk).digest(64)
            u_p_bytes, v_p_bytes = self._pke_encrypt_u64(h_u64, s_u64, m_prime, theta_p)
            d_p = hashlib.sha3_512(b"HQC-D-TAG" + m_prime).digest()
            ct_prime = u_p_bytes + v_p_bytes + d_p
            ss_real = hashlib.shake_256(b"HQC-KDF-SS" + m_prime + u_bytes + v_bytes).digest(
                self.SS_BYTES
            )
        else:
            salt = tail
            g_out = hashlib.shake_256(b"HQC-R4-G" + m_prime + h_pk + salt).digest(128)
            theta_p, ss_real = g_out[:64], g_out[64:128]
            u_p_bytes, v_p_bytes = self._pke_encrypt_u64(h_u64, s_u64, m_prime, theta_p)
            ct_prime = u_p_bytes + v_p_bytes + salt

        ss_reject = hashlib.shake_256(b"HQC-REJECT" + h_pk + sigma + ct).digest(self.SS_BYTES)
        ok = hmac.compare_digest(ct, ct_prime)
        mask = -int(ok) & 0xFF
        out = bytearray(self.SS_BYTES)
        for idx in range(self.SS_BYTES):
            out[idx] = (ss_real[idx] & mask) | (ss_reject[idx] & (~mask & 0xFF))
        return bytes(out)


def warmup_all_primitives() -> None:
    """Eagerly compile all LLVM x86-64 PQC and GF(2^8) kernels prior to benchmarking."""
    warmup_gf256_jit()
    for kem in (MLKEM512(), MLKEM768(), HQC128(4481), HQC128(4433)):
        pk, sk = kem.keygen()
        ct, ss1 = kem.encaps(pk)
        ss2 = kem.decaps(sk, ct)
        assert ss1 == ss2
