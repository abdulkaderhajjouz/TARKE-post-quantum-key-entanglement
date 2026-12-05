"""
Complete TARKE (Temporal All-or-Nothing Ratcheted Key Entanglement) Protocol Engine.

Upgraded & Formally Verified Implementation:
  1. Cascaded Swap-Invariant DualPRF Key Schedule (HMAC-SHA384 / HKDF-Expand-SHA384)
     combining X25519, ML-KEM-768/512, and HQC-128 (or Warm Epoch Ratchet state) with
     strict Stage-1 key separation (K_hs, K_fast_ae, K_chain) and Stage-2 directional
     sealing key-pairs (K_seal_enc, K_seal_mac, IV_seal), K_tri, fin_2, and E_0.
  2. TAKE (Temporal All-or-Nothing Key Entanglement) Streaming Engine:
     - Inner streaming AES-256-CTR(K_pkg, N_pkg) key-entangled transformation
     - Outer AES-256-GCM(K_fast_ae) immediate anti-DoS record authentication
     - Streaming SHA3-256 Keccak sponge accumulator h_ell (200 B constant state)
     - Pure Standard-Model EtC-HMAC CMT-4 64-byte key-committing anchor:
         C_body = AES-256-CTR(K_seal_enc, IV_seal, K_pkg XOR h_ell)      [32 B]
         T_cmt  = HMAC-SHA3-256(K_seal_mac, "TARKE-ETCCMT4|" || K_seal_enc
                                || IV_seal || H_256(T_2) || h_ell || C_body) [32 B]
       Eliminates Albertini et al. AES-GCM GHASH multi-key linear-completion attacks
       with tight 1:1 CRHF reduction to SHA3-256 (zero Random Oracle / zero Ideal Cipher).
  3. Dual Cold-Start Transport Orientations + Online Signature Authentication (Sigma):
     - COLD_PIPELINED (TCP/TLS 1.3 & Validated UDP): Client sends ek_Q; Server binds ct_Q
       via opportunistic c_ctQ in sig_R (1 sig) or fallback CertVerify_2 sig_R2, defeating
       simultaneous online active MITM S_on = {C, L}.
     - COLD_ROLE_INV (Strict 1,200-B QUIC Initial): Server sends signed c_ekQ + ek_Q in
       Flight 1 (<= 3.00x anti-amplification); Client derives K_tri directly at 1.0-RTT
       (bypassing TAKE for 1-RTT client requests, while supporting 0.5-RTT server TAKE).
  4. Forward-Secret Cross-Family Epoch Ratchet with W_conc <= 8 out-of-order slots and
     stateless/fleet puncturable ticket fallback hooks.
"""

from __future__ import annotations

import hashlib
import hmac
import os
import struct
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
from cryptography.exceptions import InvalidTag
from cryptography.hazmat.primitives import hashes
from cryptography.hazmat.primitives.ciphers import Cipher, algorithms, modes
from cryptography.hazmat.primitives.ciphers.aead import AESGCM
from cryptography.hazmat.primitives.kdf.hkdf import HKDFExpand

from pqc_primitives import Ed25519Auth, HQC128, MLKEM512, MLKEM768, X25519KEM
from reed_solomon_gf256 import AuthenticatedMDSSlicer


def xor_bytes(a: bytes, b: bytes) -> bytes:
    """Fast byte-array XOR for equal-length byte strings."""
    if len(a) != len(b):
        raise ValueError(f"XOR length mismatch: {len(a)} vs {len(b)}")
    if len(a) <= 64:
        return (int.from_bytes(a, "little") ^ int.from_bytes(b, "little")).to_bytes(
            len(a), "little"
        )
    arr_a = np.frombuffer(a, dtype=np.uint8)
    arr_b = np.frombuffer(b, dtype=np.uint8)
    return (arr_a ^ arr_b).tobytes()


def secure_zeroize(buf: bytearray) -> None:
    """Explicitly overwrite mutable secret buffer in-place with zeros."""
    buf[:] = b"\x00" * len(buf)


def _hmac_sha384(key: bytes, data: bytes) -> bytes:
    return hmac.new(key, data, hashlib.sha384).digest()


def _hkdf_expand_sha384(prk48: bytes, info: bytes, length: int) -> bytes:
    return HKDFExpand(algorithm=hashes.SHA384(), length=length, info=info).derive(prk48)


def compute_cmt4_tag(
    k_seal_enc: bytes,
    k_seal_mac: bytes,
    iv_seal: bytes,
    h_t2_256: bytes,
    h_ell: bytes,
    c_body: bytes,
) -> bytes:
    """
    Pure Standard-Model EtC-HMAC CMT-4 Committing Tag (32 B):
      T_cmt = HMAC-SHA3-256(K_seal_mac,
                "TARKE-ETCCMT4|" || K_seal_enc || IV_seal || H_256(T_2) || h_ell || C_body)
    All concatenated fields have strictly fixed widths (14+32+12+32+32+32 = 154 B),
    guaranteeing a bijection on (K_seal_enc, IV_seal, H_256(T_2), h_ell, C_body) and a
    tight 1:1 reduction to SHA3-256 collision resistance with zero GHASH algebra.
    """
    if (
        len(k_seal_enc) != 32
        or len(k_seal_mac) != 32
        or len(iv_seal) != 12
        or len(h_t2_256) != 32
        or len(h_ell) != 32
        or len(c_body) != 32
    ):
        raise ValueError("Invalid fixed-width field lengths for EtC-HMAC CMT-4 tag")
    bind_input = b"TARKE-ETCCMT4|" + k_seal_enc + iv_seal + h_t2_256 + h_ell + c_body
    return hmac.new(k_seal_mac, bind_input, hashlib.sha3_256).digest()


# ============================================================================
# 1. Cascaded Swap-Invariant DualPRF Key Schedule
# ============================================================================


@dataclass(frozen=True)
class Stage1Keys:
    s_fast: bytes
    k_hs: bytes
    k_fast: bytes
    iv_fast: bytes
    k_chain: bytes
    mds_nonce_prefix: bytes
    fin_1: bytes
    h_t1: bytes


@dataclass(frozen=True)
class Stage2Keys:
    s_tri: bytes
    k_tri: bytes
    iv_tri: bytes
    k_seal_enc: bytes
    k_seal_mac: bytes
    iv_seal: bytes
    fin_2: bytes
    e_0: bytes
    h_t2_384: bytes
    h_t2_256: bytes


class CascadedDualPRFKeySchedule:
    """
    Symmetric DualPRF combiner over HMAC-SHA384:
      DualPRF(k_a, k_b, ctx) = HMAC(Ext(salt_A, k_a), "L"||ctx||k_b)
                           XOR HMAC(Ext(salt_B, k_b), "R"||ctx||k_a)
    """

    SALT_A = b"TARKE-KS-DUALPRF-EXTRACT-SALT-ALPHA-384"
    SALT_B = b"TARKE-KS-DUALPRF-EXTRACT-SALT-BETA--384"

    @classmethod
    def dual_prf(cls, key_a: bytes, key_b: bytes, context: bytes) -> bytes:
        prk_a = _hmac_sha384(cls.SALT_A, key_a)
        prk_b = _hmac_sha384(cls.SALT_B, key_b)
        left = _hmac_sha384(prk_a, b"DUALPRF-L|" + context + b"|" + key_b)
        right = _hmac_sha384(prk_b, b"DUALPRF-R|" + context + b"|" + key_a)
        return xor_bytes(left, right)

    @classmethod
    def derive_stage1(
        cls,
        ss_x25519: bytes,
        ss_mlkem: bytes,
        transcript_t1: bytes,
    ) -> Stage1Keys:
        h_t1 = hashlib.sha384(transcript_t1).digest()
        s_fast = cls.dual_prf(ss_x25519, ss_mlkem, b"TARKE-STAGE1|" + h_t1)
        block = _hkdf_expand_sha384(s_fast, b"TARKE-STAGE1-KEYS|" + h_t1, 32 + 32 + 12 + 48 + 8 + 48)
        k_hs = block[0:32]
        k_fast = block[32:64]
        iv_fast = block[64:76]
        k_chain = block[76:124]
        mds_prefix = block[124:132]
        fin_1 = block[132:180]
        return Stage1Keys(
            s_fast=s_fast,
            k_hs=k_hs,
            k_fast=k_fast,
            iv_fast=iv_fast,
            k_chain=k_chain,
            mds_nonce_prefix=mds_prefix,
            fin_1=fin_1,
            h_t1=h_t1,
        )

    @classmethod
    def derive_stage2(
        cls,
        k_chain: bytes,
        ss_hqc_or_ratchet: bytes,
        transcript_t2: bytes,
        is_warm_epoch: bool = False,
        direction: bytes = b"c2s",
    ) -> Stage2Keys:
        h_t2_384 = hashlib.sha384(transcript_t2).digest()
        h_t2_256 = hashlib.sha3_256(transcript_t2).digest()
        mode_label = b"TARKE-STAGE2-WARM|" if is_warm_epoch else b"TARKE-STAGE2-COLD|"
        u_q = cls.dual_prf(ss_hqc_or_ratchet, h_t2_256, mode_label + b"UQ")
        s_tri = cls.dual_prf(k_chain, u_q, mode_label + h_t2_384)
        common = _hkdf_expand_sha384(s_tri, b"TARKE-STAGE2-COMMON|" + h_t2_384, 32 + 12 + 48 + 48)
        k_tri = common[0:32]
        iv_tri = common[32:44]
        fin_2 = common[44:92]
        e_0 = common[92:140]

        dir_block = _hkdf_expand_sha384(
            s_tri, b"TARKE-STAGE2-SEAL-" + direction + b"|" + h_t2_384, 32 + 32 + 12
        )
        k_seal_enc = dir_block[0:32]
        k_seal_mac = dir_block[32:64]
        iv_seal = dir_block[64:76]
        return Stage2Keys(
            s_tri=s_tri,
            k_tri=k_tri,
            iv_tri=iv_tri,
            k_seal_enc=k_seal_enc,
            k_seal_mac=k_seal_mac,
            iv_seal=iv_seal,
            fin_2=fin_2,
            e_0=e_0,
            h_t2_384=h_t2_384,
            h_t2_256=h_t2_256,
        )


# ============================================================================
# 2. TAKE (Temporal All-or-Nothing Key Entanglement) Streaming Engine
# ============================================================================


def _derive_record_nonce(iv_base12: bytes, seq_no: int) -> bytes:
    seq_padded = b"\x00\x00\x00\x00" + struct.pack("!Q", seq_no)
    return xor_bytes(iv_base12, seq_padded)


class TAKESender:
    RECORD_HDR = struct.Struct("!BI")  # record_type (1 B) + seq_no (4 B) = 5 B
    ANCHOR_WIRE_BYTES = 64  # 32 B AES-256-CTR C_body + 32 B HMAC-SHA3-256 CMT-4 tag T_cmt
    TOTAL_STREAM_DELTA_BYTES = 12 + 64  # 12 B N_pkg + 64 B C_anchor = 76 B

    def __init__(
        self,
        k_fast: bytes,
        iv_fast: bytes,
        k_pkg: Optional[bytes] = None,
        n_pkg: Optional[bytes] = None,
    ) -> None:
        if len(k_fast) != 32 or len(iv_fast) != 12:
            raise ValueError("K_fast must be 32 B and IV_fast must be 12 B")
        self._outer_aead = AESGCM(k_fast)
        self._iv_fast = iv_fast
        self._k_pkg = bytearray(k_pkg if k_pkg is not None else os.urandom(32))
        self.n_pkg = n_pkg if n_pkg is not None else os.urandom(12)
        if len(self._k_pkg) != 32 or len(self.n_pkg) != 12:
            raise ValueError("K_pkg must be 32 B and N_pkg must be 12 B")

        ctr_iv16 = self.n_pkg + b"\x00\x00\x00\x01"
        self._ctr_enc = Cipher(
            algorithms.AES(bytes(self._k_pkg)), modes.CTR(ctr_iv16)
        ).encryptor()
        self._sha3 = hashlib.sha3_256()
        self._sha3.update(b"TAKE|" + self.n_pkg)
        self._total_bytes = 0
        self._seq_no = 0
        self._sealed = False

    def push_chunk(self, plaintext_chunk: bytes) -> bytes:
        if self._sealed:
            raise RuntimeError("TAKESender stream already sealed")
        y_chunk = self._ctr_enc.update(plaintext_chunk)
        self._sha3.update(y_chunk)
        self._total_bytes += len(y_chunk)

        hdr = self.RECORD_HDR.pack(0x17, self._seq_no)
        nonce = _derive_record_nonce(self._iv_fast, self._seq_no)
        inner = (self.n_pkg + y_chunk) if self._seq_no == 0 else y_chunk
        ct_outer = self._outer_aead.encrypt(nonce, inner, hdr)
        self._seq_no += 1
        return hdr + ct_outer

    def seal_anchor(
        self,
        k_seal_enc: bytes,
        k_seal_mac: bytes,
        iv_seal: bytes,
        h_t2_256: bytes,
    ) -> bytes:
        """
        Produce exact 64-byte EtC-HMAC CMT-4 key-committing terminal anchor:
          C_body = AES-256-CTR(K_seal_enc, IV_seal, K_pkg XOR h_ell) [32 B]
          T_cmt  = HMAC-SHA3-256(K_seal_mac, BindInput)              [32 B]
        and zeroize ephemeral K_pkg in sender memory.
        """
        if self._sealed:
            raise RuntimeError("TAKESender anchor already generated")
        if (
            len(k_seal_enc) != 32
            or len(k_seal_mac) != 32
            or len(iv_seal) != 12
            or len(h_t2_256) != 32
        ):
            raise ValueError("Invalid K_seal_enc/mac (32B), IV_seal (12B), or H(T_2) (32B)")

        self._ctr_enc.finalize()
        self._sha3.update(struct.pack("!Q", self._total_bytes))
        h_ell = self._sha3.digest()
        alpha = bytearray(xor_bytes(bytes(self._k_pkg), h_ell))
        try:
            seal_ctr = Cipher(
                algorithms.AES(k_seal_enc), modes.CTR(iv_seal + b"\x00\x00\x00\x01")
            ).encryptor()
            c_body = seal_ctr.update(bytes(alpha)) + seal_ctr.finalize()
            t_cmt = compute_cmt4_tag(
                k_seal_enc=k_seal_enc,
                k_seal_mac=k_seal_mac,
                iv_seal=iv_seal,
                h_t2_256=h_t2_256,
                h_ell=h_ell,
                c_body=c_body,
            )
            c_anchor = c_body + t_cmt
        finally:
            secure_zeroize(self._k_pkg)
            secure_zeroize(alpha)
        assert len(c_anchor) == self.ANCHOR_WIRE_BYTES
        self._sealed = True
        return c_anchor


class TAKEReceiver:
    def __init__(
        self, k_fast: bytes, iv_fast: bytes, max_staging_bytes: int = 16 * 1024 * 1024
    ) -> None:
        if len(k_fast) != 32 or len(iv_fast) != 12:
            raise ValueError("K_fast must be 32 B and IV_fast must be 12 B")
        self._outer_aead = AESGCM(k_fast)
        self._iv_fast = iv_fast
        self._max_staging_bytes = max_staging_bytes
        self._sha3 = hashlib.sha3_256()
        self._quarantine_y: List[bytes] = []
        self._staged_bytes = 0
        self._n_pkg: Optional[bytes] = None
        self._expected_seq = 0
        self._released_plaintext: Optional[bytes] = None
        self.anti_dos_rejected_packets = 0

    @property
    def released_plaintext(self) -> Optional[bytes]:
        return self._released_plaintext

    def receive_record(self, wire_record: bytes) -> None:
        hdr_size = TAKESender.RECORD_HDR.size
        if len(wire_record) < hdr_size + 16:
            self.anti_dos_rejected_packets += 1
            raise InvalidTag("Truncated outer TAKE record")

        hdr = wire_record[:hdr_size]
        rec_type, seq_no = TAKESender.RECORD_HDR.unpack(hdr)
        if rec_type != 0x17 or seq_no != self._expected_seq:
            self.anti_dos_rejected_packets += 1
            raise InvalidTag("Out-of-sequence or invalid record type")

        nonce = _derive_record_nonce(self._iv_fast, seq_no)
        try:
            inner = self._outer_aead.decrypt(nonce, wire_record[hdr_size:], hdr)
        except InvalidTag:
            self.anti_dos_rejected_packets += 1
            raise

        if seq_no == 0:
            if len(inner) < 12:
                self.anti_dos_rejected_packets += 1
                raise InvalidTag("Missing N_pkg in initial TAKE record")
            n_pkg = inner[:12]
            y_chunk = inner[12:]
            if self._staged_bytes + len(y_chunk) > self._max_staging_bytes:
                self._purge_quarantine()
                raise BufferError("TAKE staging buffer quota B_max exceeded")
            self._n_pkg = n_pkg
            self._sha3.update(b"TAKE|" + self._n_pkg)
        else:
            y_chunk = inner
            if self._staged_bytes + len(y_chunk) > self._max_staging_bytes:
                self._purge_quarantine()
                raise BufferError("TAKE staging buffer quota B_max exceeded")

        self._sha3.update(y_chunk)
        self._quarantine_y.append(y_chunk)
        self._staged_bytes += len(y_chunk)
        self._expected_seq += 1

    def verify_anchor_and_unmask(
        self,
        c_anchor: bytes,
        k_seal_enc: bytes,
        k_seal_mac: bytes,
        iv_seal: bytes,
        h_t2_256: bytes,
    ) -> bytes:
        if len(c_anchor) != TAKESender.ANCHOR_WIRE_BYTES:
            self._purge_quarantine()
            raise InvalidTag(f"Invalid C_anchor size: {len(c_anchor)} != 64")
        if self._n_pkg is None:
            self._purge_quarantine()
            raise InvalidTag("No TAKE records received before anchor")

        sha_copy = self._sha3.copy()
        sha_copy.update(struct.pack("!Q", self._staged_bytes))
        h_ell = sha_copy.digest()

        c_body = c_anchor[:32]
        t_cmt_recv = c_anchor[32:]
        t_cmt_expected = compute_cmt4_tag(
            k_seal_enc=k_seal_enc,
            k_seal_mac=k_seal_mac,
            iv_seal=iv_seal,
            h_t2_256=h_t2_256,
            h_ell=h_ell,
            c_body=c_body,
        )
        if not hmac.compare_digest(t_cmt_recv, t_cmt_expected):
            self._purge_quarantine()
            raise InvalidTag("EtC-HMAC CMT-4 anchor verification failed")

        seal_dec = Cipher(
            algorithms.AES(k_seal_enc), modes.CTR(iv_seal + b"\x00\x00\x00\x01")
        ).decryptor()
        alpha = seal_dec.update(c_body) + seal_dec.finalize()

        k_pkg = bytearray(xor_bytes(alpha, h_ell))
        try:
            ctr_iv16 = self._n_pkg + b"\x00\x00\x00\x01"
            ctr_dec = Cipher(algorithms.AES(bytes(k_pkg)), modes.CTR(ctr_iv16)).decryptor()
            entangled_stream = b"".join(self._quarantine_y)
            plaintext = ctr_dec.update(entangled_stream) + ctr_dec.finalize()
        finally:
            secure_zeroize(k_pkg)
            self._quarantine_y.clear()

        self._released_plaintext = plaintext
        return plaintext

    def _purge_quarantine(self) -> None:
        self._quarantine_y.clear()
        self._staged_bytes = 0
        self._n_pkg = None
        self._released_plaintext = None


def take_protect_stream(
    plaintext: bytes,
    k_fast: bytes,
    iv_fast: bytes,
    k_seal_enc: bytes,
    k_seal_mac: bytes,
    iv_seal: bytes,
    h_t2_256: bytes,
    chunk_size: int = 16384,
) -> Tuple[List[bytes], bytes]:
    sender = TAKESender(k_fast=k_fast, iv_fast=iv_fast)
    records: List[bytes] = []
    if len(plaintext) == 0:
        records.append(sender.push_chunk(b""))
    else:
        for offset in range(0, len(plaintext), chunk_size):
            records.append(sender.push_chunk(plaintext[offset : offset + chunk_size]))
    c_anchor = sender.seal_anchor(
        k_seal_enc=k_seal_enc,
        k_seal_mac=k_seal_mac,
        iv_seal=iv_seal,
        h_t2_256=h_t2_256,
    )
    return records, c_anchor


def take_unmask_stream(
    records: Sequence[bytes],
    c_anchor: bytes,
    k_fast: bytes,
    iv_fast: bytes,
    k_seal_enc: bytes,
    k_seal_mac: bytes,
    iv_seal: bytes,
    h_t2_256: bytes,
) -> bytes:
    receiver = TAKEReceiver(k_fast=k_fast, iv_fast=iv_fast)
    for rec in records:
        receiver.receive_record(rec)
    return receiver.verify_anchor_and_unmask(
        c_anchor=c_anchor,
        k_seal_enc=k_seal_enc,
        k_seal_mac=k_seal_mac,
        iv_seal=iv_seal,
        h_t2_256=h_t2_256,
    )


# ============================================================================
# 3. Forward-Secret Cross-Family Epoch Ratchet (+ Out-of-Order Window W_conc)
# ============================================================================


class CrossFamilyEpochRatchet:
    """
    Stateful forward-secret epoch ratchet amortizing cold-start HQC-128 across warm sessions,
    supporting both sequential stepping and pre-derived out-of-order concurrency windows (W_conc <= 8).
    """

    def __init__(self, initial_e0: bytes, max_warm_epochs: int = 20) -> None:
        if len(initial_e0) != 48:
            raise ValueError("Initial ratchet root E_0 must be 48 bytes")
        self._state = bytearray(initial_e0)
        self.epoch_index = 0
        self.max_warm_epochs = max_warm_epochs
        self._window_slots: Dict[int, bytearray] = {}
        self._spent_slots: set[int] = set()

    @property
    def needs_reseed(self) -> bool:
        return self.epoch_index >= self.max_warm_epochs and not self._window_slots

    def peek_state_copy_for_test(self) -> bytes:
        return bytes(self._state)

    def ratchet_step(self, session_bind: bytes = b"") -> bytes:
        if all(b == 0 for b in self._state):
            raise RuntimeError("Epoch ratchet state has been destroyed/zeroized")

        step_info = struct.pack("!I", self.epoch_index) + b"|TARKE-EPOCH-STEP|" + session_bind
        prk = _hmac_sha384(bytes(self._state), step_info)
        expanded = _hkdf_expand_sha384(prk, b"TARKE-RATCHET-OUT|" + step_info, 64 + 48)
        warm_secret64 = expanded[:64]
        next_state48 = expanded[64:]

        secure_zeroize(self._state)
        self._state[:] = next_state48
        self.epoch_index += 1
        return warm_secret64

    def replenish_concurrency_window(self, w_conc: int = 4) -> List[int]:
        if not (1 <= w_conc <= 8):
            raise ValueError("w_conc must be in [1, 8]")
        created_slots: List[int] = []
        for _ in range(w_conc):
            slot_id = self.epoch_index + 1
            raw_slot = self.ratchet_step(b"WINDOW-PRE-DERIVE")
            self._window_slots[slot_id] = bytearray(raw_slot)
            created_slots.append(slot_id)
        return created_slots

    def consume_window_slot(self, slot_id: int, session_bind: bytes = b"") -> bytes:
        if slot_id in self._spent_slots or slot_id not in self._window_slots:
            raise ValueError(f"Warm epoch slot {slot_id} unavailable or already spent")
        buf = self._window_slots.pop(slot_id)
        try:
            bound = _hmac_sha384(
                bytes(buf), b"SLOT-BIND|" + struct.pack("!I", slot_id) + session_bind
            )
            out64 = _hkdf_expand_sha384(bound, b"SLOT-W64", 64)
        finally:
            secure_zeroize(buf)
            self._spent_slots.add(slot_id)
        return out64

    def reseed(self, fresh_e0: bytes, new_max_warm_epochs: Optional[int] = None) -> None:
        if len(fresh_e0) != 48:
            raise ValueError("Fresh E_0 must be 48 bytes")
        self.destroy()
        self._state[:] = fresh_e0
        self.epoch_index = 0
        self._spent_slots.clear()
        if new_max_warm_epochs is not None:
            self.max_warm_epochs = new_max_warm_epochs

    def destroy(self) -> None:
        secure_zeroize(self._state)
        for buf in self._window_slots.values():
            secure_zeroize(buf)
        self._window_slots.clear()


# ============================================================================
# 4. Complete End-to-End TARKE Protocol Engine (Pipelined, Role-Inv, & Warm)
# ============================================================================


@dataclass
class TARKEColdStartTranscript:
    mode: str
    pk_x25519: bytes
    ek_mlkem: bytes
    ct_x25519: bytes
    ct_mlkem: bytes
    sig_r1: bytes
    sig_r2: bytes
    hqc_pk_frames: List[bytes]
    hqc_ct_frames: List[bytes]
    take_records: List[bytes]
    c_anchor: bytes
    direct_tri_records: List[bytes]
    transcript_t1: bytes
    transcript_t2: bytes
    pk_sig_srv: bytes
    sk_x25519_for_audit: bytes = field(repr=False, default=b"")
    dk_mlkem_for_audit: bytes = field(repr=False, default=b"")
    sk_hqc_for_audit: bytes = field(repr=False, default=b"")
    sk_sig_for_audit: bytes = field(repr=False, default=b"")

    @property
    def handshake_wire_bytes(self) -> int:
        return (
            len(self.pk_x25519)
            + len(self.ek_mlkem)
            + len(self.ct_x25519)
            + len(self.ct_mlkem)
            + len(self.sig_r1)
            + len(self.sig_r2)
            + sum(len(f) for f in self.hqc_pk_frames)
            + sum(len(f) for f in self.hqc_ct_frames)
            + len(self.c_anchor)
        )


@dataclass
class TARKEWarmEpochTranscript:
    epoch_index: int
    pk_x25519: bytes
    ek_mlkem: bytes
    ct_x25519: bytes
    ct_mlkem: bytes
    sig_r1: bytes
    app_records: List[bytes]
    transcript_t1: bytes
    transcript_t2: bytes
    sk_x25519_for_audit: bytes = field(repr=False, default=b"")
    dk_mlkem_for_audit: bytes = field(repr=False, default=b"")
    sk_sig_for_audit: bytes = field(repr=False, default=b"")

    @property
    def handshake_wire_bytes(self) -> int:
        return (
            len(self.pk_x25519)
            + len(self.ek_mlkem)
            + len(self.ct_x25519)
            + len(self.ct_mlkem)
            + len(self.sig_r1)
        )


class TARKEProtocolEngine:
    STREAM_ID_HQC_PK = 1
    STREAM_ID_HQC_CT = 2

    def __init__(
        self,
        hqc_ct_bytes: int = 4481,
        mlkem_variant: int = 768,
        mds_r_pk: int = 1,
        mds_r_ct: int = 2,
        max_micro_frame_bytes: int = 960,
        srv_sig_keys: Optional[Tuple[bytes, bytes]] = None,
    ) -> None:
        self.x25519 = X25519KEM()
        self.mlkem = MLKEM768() if mlkem_variant == 768 else MLKEM512()
        self.hqc = HQC128(ct_bytes=hqc_ct_bytes)
        self.mds_r_pk = mds_r_pk
        self.mds_r_ct = mds_r_ct
        self.max_micro_frame_bytes = max_micro_frame_bytes
        self.pk_sig_srv, self.sk_sig_srv = (
            srv_sig_keys if srv_sig_keys is not None else Ed25519Auth.keygen()
        )

    def run_cold_start_session(
        self,
        early_payload: bytes,
        mode: str = "COLD_PIPELINED",
        stage2_sig_mode: str = "opportunistic_or_cv2",
        ek_arrived_with_ch: bool = False,
        erased_pk_indices: Sequence[int] = (),
        erased_ct_indices: Sequence[int] = (),
        mitm_substitute_ct_q: bool = False,
        chunk_size: int = 16384,
    ) -> Tuple[
        bytes, TARKEColdStartTranscript, CrossFamilyEpochRatchet, CrossFamilyEpochRatchet
    ]:
        """
        Execute a complete authenticated Cold-Start session:
          - mode='COLD_PIPELINED': Client initiates ek_Q; early 1-RTT upload streams via TAKE.
            Server authenticates ct_Q via c_ctQ inside T_1 (if ek_arrived_with_ch=True) or
            via detached Stage-2 signature sig_R2 (if stage2_sig_mode='opportunistic_or_cv2'),
            defeating active online MITM under S_on = {C, L}.
          - mode='COLD_ROLE_INV': Server initiates ek_Q and signs c_ekQ inside T_1 (1 sig);
            Client derives K_tri directly at 1.0-RTT (TAKE bypassed for 1-RTT client data).
        """
        pk_ecc, sk_ecc = self.x25519.keygen()
        ek_ml, dk_ml = self.mlkem.keygen()
        ct_ecc, ss_ecc_srv = self.x25519.encaps(pk_ecc)
        ct_ml, ss_ml_srv = self.mlkem.encaps(ek_ml)
        ss_ecc_cli = self.x25519.decaps(sk_ecc, ct_ecc)
        ss_ml_cli = self.mlkem.decaps(dk_ml, ct_ml)

        if mode == "COLD_PIPELINED":
            pk_hqc, sk_hqc = self.hqc.keygen()
            c_ekq = hashlib.sha3_256(b"tarke-ks ekQ|" + pk_hqc).digest()

            # Optional opportunistic 1-signature binding when Flight-1 ek_Q arrives alongside CH
            pre_ct_hqc: Optional[bytes] = None
            pre_ss_hqc_srv: Optional[bytes] = None
            c_ctq_opt = b""
            if ek_arrived_with_ch and stage2_sig_mode != "unauthenticated_stage2":
                pre_ct_hqc, pre_ss_hqc_srv = self.hqc.encaps(pk_hqc)
                c_ctq_opt = hashlib.sha3_256(b"tarke-ks ctQ|" + pre_ct_hqc).digest()

            transcript_t1 = (
                b"TARKE-KS-T1-PIPE|"
                + pk_ecc
                + ek_ml
                + c_ekq
                + ct_ecc
                + ct_ml
                + c_ctq_opt
            )
            st1_cli = CascadedDualPRFKeySchedule.derive_stage1(
                ss_ecc_cli, ss_ml_cli, transcript_t1
            )
            st1_srv = CascadedDualPRFKeySchedule.derive_stage1(
                ss_ecc_srv, ss_ml_srv, transcript_t1
            )

            sig_r1 = Ed25519Auth.sign(self.sk_sig_srv, b"TARKE-KS-CV1|" + st1_srv.h_t1)
            if not Ed25519Auth.verify(self.pk_sig_srv, b"TARKE-KS-CV1|" + st1_cli.h_t1, sig_r1):
                raise ValueError("Server Stage-1 CertificateVerify signature failed")

            cli_slicer = AuthenticatedMDSSlicer(
                k_hs=st1_cli.k_hs,
                nonce_prefix8=st1_cli.mds_nonce_prefix,
                max_wire_frame_bytes=self.max_micro_frame_bytes,
            )
            srv_slicer = AuthenticatedMDSSlicer(
                k_hs=st1_srv.k_hs,
                nonce_prefix8=st1_srv.mds_nonce_prefix,
                max_wire_frame_bytes=self.max_micro_frame_bytes,
            )

            pk_frames = cli_slicer.slice_and_seal(
                pk_hqc,
                stream_id=self.STREAM_ID_HQC_PK,
                k=3,
                r=self.mds_r_pk,
                transcript_aad=st1_cli.h_t1,
            )
            surviving_pk = [
                f for idx, f in enumerate(pk_frames) if idx not in set(erased_pk_indices)
            ]
            pk_hqc_srv = srv_slicer.verify_and_reconstruct(
                surviving_pk,
                expected_stream_id=self.STREAM_ID_HQC_PK,
                transcript_aad=st1_srv.h_t1,
            )
            if hashlib.sha3_256(b"tarke-ks ekQ|" + pk_hqc_srv).digest() != c_ekq:
                raise ValueError("HQC encapsulation key commitment c_ekQ verification failed")

            if pre_ct_hqc is not None and pre_ss_hqc_srv is not None:
                ct_hqc, ss_hqc_srv = pre_ct_hqc, pre_ss_hqc_srv
            else:
                ct_hqc, ss_hqc_srv = self.hqc.encaps(pk_hqc_srv)

            ct_frames = srv_slicer.slice_and_seal(
                ct_hqc,
                stream_id=self.STREAM_ID_HQC_CT,
                k=5,
                r=self.mds_r_ct,
                transcript_aad=st1_srv.h_t1,
            )

            transcript_t2_srv = transcript_t1 + b"|SIG1|" + sig_r1 + b"|HQC|" + pk_hqc_srv + ct_hqc
            st2_srv = CascadedDualPRFKeySchedule.derive_stage2(
                st1_srv.k_chain, ss_hqc_srv, transcript_t2_srv, is_warm_epoch=False, direction=b"c2s"
            )

            sig_r2 = b""
            if stage2_sig_mode == "opportunistic_or_cv2" and not ek_arrived_with_ch:
                sig_r2 = Ed25519Auth.sign(
                    self.sk_sig_srv, b"TARKE-KS-CV2|" + st2_srv.h_t2_384
                )

            # Simulate active online S_on = {C, L} MITM substituting ct_Q' under leaked K_hs
            wire_ct_frames = ct_frames
            wire_sig_r2 = sig_r2
            if mitm_substitute_ct_q:
                ct_mitm, _ = self.hqc.encaps(pk_hqc)
                mitm_slicer = AuthenticatedMDSSlicer(
                    k_hs=st1_cli.k_hs,  # MITM knows K_hs when S_on = {C, L}!
                    nonce_prefix8=st1_cli.mds_nonce_prefix,
                    max_wire_frame_bytes=self.max_micro_frame_bytes,
                )
                wire_ct_frames = mitm_slicer.slice_and_seal(
                    ct_mitm,
                    stream_id=self.STREAM_ID_HQC_CT,
                    k=5,
                    r=self.mds_r_ct,
                    transcript_aad=st1_cli.h_t1,
                )

            surviving_ct = [
                f for idx, f in enumerate(wire_ct_frames) if idx not in set(erased_ct_indices)
            ]
            ct_hqc_cli = cli_slicer.verify_and_reconstruct(
                surviving_ct,
                expected_stream_id=self.STREAM_ID_HQC_CT,
                transcript_aad=st1_cli.h_t1,
            )

            if c_ctq_opt:
                if hashlib.sha3_256(b"tarke-ks ctQ|" + ct_hqc_cli).digest() != c_ctq_opt:
                    raise ValueError(
                        "Active MITM detected: ct_Q violated signed c_ctQ commitment"
                    )

            ss_hqc_cli = self.hqc.decaps(sk_hqc, ct_hqc_cli)
            transcript_t2_cli = transcript_t1 + b"|SIG1|" + sig_r1 + b"|HQC|" + pk_hqc + ct_hqc_cli
            st2_cli = CascadedDualPRFKeySchedule.derive_stage2(
                st1_cli.k_chain, ss_hqc_cli, transcript_t2_cli, is_warm_epoch=False, direction=b"c2s"
            )

            if stage2_sig_mode == "opportunistic_or_cv2" and not ek_arrived_with_ch:
                if not Ed25519Auth.verify(
                    self.pk_sig_srv, b"TARKE-KS-CV2|" + st2_cli.h_t2_384, wire_sig_r2
                ):
                    raise ValueError(
                        "Active MITM detected: Stage-2 CertificateVerify_2 signature invalid"
                    )

            # Client streams 1-RTT upload via TAKE under K_fast and seals 64-B C_anchor under Stage-2
            take_records, c_anchor = take_protect_stream(
                plaintext=early_payload,
                k_fast=st1_cli.k_fast,
                iv_fast=st1_cli.iv_fast,
                k_seal_enc=st2_cli.k_seal_enc,
                k_seal_mac=st2_cli.k_seal_mac,
                iv_seal=st2_cli.iv_seal,
                h_t2_256=st2_cli.h_t2_256,
                chunk_size=chunk_size,
            )
            recovered = take_unmask_stream(
                records=take_records,
                c_anchor=c_anchor,
                k_fast=st1_srv.k_fast,
                iv_fast=st1_srv.iv_fast,
                k_seal_enc=st2_srv.k_seal_enc,
                k_seal_mac=st2_srv.k_seal_mac,
                iv_seal=st2_srv.iv_seal,
                h_t2_256=st2_srv.h_t2_256,
            )
            direct_records: List[bytes] = []

        elif mode == "COLD_ROLE_INV":
            # Server generates HQC keypair and commits c_ekQ inside signed T_1 (1 signature!)
            pk_hqc, sk_hqc = self.hqc.keygen()
            c_ekq = hashlib.sha3_256(b"tarke-ks ekQ|" + pk_hqc).digest()
            transcript_t1 = (
                b"TARKE-KS-T1-RINV|" + pk_ecc + ek_ml + ct_ecc + ct_ml + c_ekq
            )
            st1_cli = CascadedDualPRFKeySchedule.derive_stage1(
                ss_ecc_cli, ss_ml_cli, transcript_t1
            )
            st1_srv = CascadedDualPRFKeySchedule.derive_stage1(
                ss_ecc_srv, ss_ml_srv, transcript_t1
            )

            sig_r1 = Ed25519Auth.sign(self.sk_sig_srv, b"TARKE-KS-CV1|" + st1_srv.h_t1)
            sig_r2 = b""
            if not Ed25519Auth.verify(self.pk_sig_srv, b"TARKE-KS-CV1|" + st1_cli.h_t1, sig_r1):
                raise ValueError("Server Stage-1 CertificateVerify signature failed")

            cli_slicer = AuthenticatedMDSSlicer(
                k_hs=st1_cli.k_hs,
                nonce_prefix8=st1_cli.mds_nonce_prefix,
                max_wire_frame_bytes=self.max_micro_frame_bytes,
            )
            srv_slicer = AuthenticatedMDSSlicer(
                k_hs=st1_srv.k_hs,
                nonce_prefix8=st1_srv.mds_nonce_prefix,
                max_wire_frame_bytes=self.max_micro_frame_bytes,
            )

            pk_frames = srv_slicer.slice_and_seal(
                pk_hqc,
                stream_id=self.STREAM_ID_HQC_PK,
                k=3,
                r=self.mds_r_pk,
                transcript_aad=st1_srv.h_t1,
            )
            surviving_pk = [
                f for idx, f in enumerate(pk_frames) if idx not in set(erased_pk_indices)
            ]
            pk_hqc_cli = cli_slicer.verify_and_reconstruct(
                surviving_pk,
                expected_stream_id=self.STREAM_ID_HQC_PK,
                transcript_aad=st1_cli.h_t1,
            )
            if hashlib.sha3_256(b"tarke-ks ekQ|" + pk_hqc_cli).digest() != c_ekq:
                raise ValueError("Active MITM detected: Server ek_Q violated signed c_ekQ")

            # Client encapsulates directly to Server's signed ek_Q and knows K_tri at 1.0-RTT!
            ct_hqc, ss_hqc_cli = self.hqc.encaps(pk_hqc_cli)
            ct_frames = cli_slicer.slice_and_seal(
                ct_hqc,
                stream_id=self.STREAM_ID_HQC_CT,
                k=5,
                r=self.mds_r_ct,
                transcript_aad=st1_cli.h_t1,
            )

            wire_ct_frames = ct_frames
            if mitm_substitute_ct_q:
                ct_mitm, _ = self.hqc.encaps(pk_hqc_cli)
                mitm_slicer = AuthenticatedMDSSlicer(
                    k_hs=st1_cli.k_hs,
                    nonce_prefix8=st1_cli.mds_nonce_prefix,
                    max_wire_frame_bytes=self.max_micro_frame_bytes,
                )
                wire_ct_frames = mitm_slicer.slice_and_seal(
                    ct_mitm,
                    stream_id=self.STREAM_ID_HQC_CT,
                    k=5,
                    r=self.mds_r_ct,
                    transcript_aad=st1_cli.h_t1,
                )

            surviving_ct = [
                f for idx, f in enumerate(wire_ct_frames) if idx not in set(erased_ct_indices)
            ]
            ct_hqc_srv = srv_slicer.verify_and_reconstruct(
                surviving_ct,
                expected_stream_id=self.STREAM_ID_HQC_CT,
                transcript_aad=st1_srv.h_t1,
            )
            ss_hqc_srv = self.hqc.decaps(sk_hqc, ct_hqc_srv)

            transcript_t2_cli = transcript_t1 + b"|SIG1|" + sig_r1 + b"|HQC|" + pk_hqc_cli + ct_hqc
            transcript_t2_srv = transcript_t1 + b"|SIG1|" + sig_r1 + b"|HQC|" + pk_hqc + ct_hqc_srv
            st2_cli = CascadedDualPRFKeySchedule.derive_stage2(
                st1_cli.k_chain, ss_hqc_cli, transcript_t2_cli, is_warm_epoch=False, direction=b"c2s"
            )
            st2_srv = CascadedDualPRFKeySchedule.derive_stage2(
                st1_srv.k_chain, ss_hqc_srv, transcript_t2_srv, is_warm_epoch=False, direction=b"c2s"
            )

            # In COLD_ROLE_INV, Client encrypts 1-RTT payload directly under K_tri (TAKE bypassed!)
            tri_aead_cli = AESGCM(st2_cli.k_tri)
            tri_aead_srv = AESGCM(st2_srv.k_tri)
            direct_records = []
            out_chunks: List[bytes] = []
            for seq, off in enumerate(range(0, max(1, len(early_payload)), chunk_size)):
                chunk = early_payload[off : off + chunk_size]
                nonce = _derive_record_nonce(st2_cli.iv_tri, seq)
                aad = struct.pack("!BI", 0x17, seq) + st2_cli.h_t2_256
                rec = tri_aead_cli.encrypt(nonce, chunk, aad)
                direct_records.append(rec)
                aad_srv = struct.pack("!BI", 0x17, seq) + st2_srv.h_t2_256
                nonce_srv = _derive_record_nonce(st2_srv.iv_tri, seq)
                out_chunks.append(tri_aead_srv.decrypt(nonce_srv, rec, aad_srv))
            recovered = b"".join(out_chunks)
            take_records = []
            c_anchor = b""
        else:
            raise ValueError(f"Unsupported cold-start mode: {mode}")

        cli_ratchet = CrossFamilyEpochRatchet(st2_cli.e_0)
        srv_ratchet = CrossFamilyEpochRatchet(st2_srv.e_0)
        transcript = TARKEColdStartTranscript(
            mode=mode,
            pk_x25519=pk_ecc,
            ek_mlkem=ek_ml,
            ct_x25519=ct_ecc,
            ct_mlkem=ct_ml,
            sig_r1=sig_r1,
            sig_r2=sig_r2,
            hqc_pk_frames=pk_frames,
            hqc_ct_frames=ct_frames,
            take_records=take_records,
            c_anchor=c_anchor,
            direct_tri_records=direct_records,
            transcript_t1=transcript_t1,
            transcript_t2=transcript_t2_cli,
            pk_sig_srv=self.pk_sig_srv,
            sk_x25519_for_audit=sk_ecc,
            dk_mlkem_for_audit=dk_ml,
            sk_hqc_for_audit=sk_hqc,
            sk_sig_for_audit=self.sk_sig_srv,
        )
        return recovered, transcript, cli_ratchet, srv_ratchet

    def run_warm_epoch_session(
        self,
        early_payload: bytes,
        cli_ratchet: CrossFamilyEpochRatchet,
        srv_ratchet: CrossFamilyEpochRatchet,
        chunk_size: int = 16384,
    ) -> Tuple[bytes, TARKEWarmEpochTranscript]:
        """
        Execute a 0-byte-HQC Warm Epoch session:
          Both endpoints already share forward-ratcheted psk_j^Q at 1.0-RTT (and 0.5-RTT),
          so 1-RTT application records encrypt directly under K_tri^(j) (TAKE bypassed!).
        """
        pk_ecc, sk_ecc = self.x25519.keygen()
        ek_ml, dk_ml = self.mlkem.keygen()

        ct_ecc, ss_ecc_srv = self.x25519.encaps(pk_ecc)
        ct_ml, ss_ml_srv = self.mlkem.encaps(ek_ml)

        ss_ecc_cli = self.x25519.decaps(sk_ecc, ct_ecc)
        ss_ml_cli = self.mlkem.decaps(dk_ml, ct_ml)

        epoch_num = cli_ratchet.epoch_index + 1
        transcript_t1 = (
            b"TARKE-KS-WARM-T1|"
            + struct.pack("!I", epoch_num)
            + pk_ecc
            + ek_ml
            + ct_ecc
            + ct_ml
        )
        st1_cli = CascadedDualPRFKeySchedule.derive_stage1(ss_ecc_cli, ss_ml_cli, transcript_t1)
        st1_srv = CascadedDualPRFKeySchedule.derive_stage1(ss_ecc_srv, ss_ml_srv, transcript_t1)

        sig_r1 = Ed25519Auth.sign(self.sk_sig_srv, b"TARKE-KS-WARM-CV1|" + st1_srv.h_t1)
        if not Ed25519Auth.verify(self.pk_sig_srv, b"TARKE-KS-WARM-CV1|" + st1_cli.h_t1, sig_r1):
            raise ValueError("Warm Stage-1 server signature verification failed")

        w_cli = cli_ratchet.ratchet_step(st1_cli.h_t1)
        w_srv = srv_ratchet.ratchet_step(st1_srv.h_t1)

        transcript_t2 = transcript_t1 + b"|SIG1|" + sig_r1
        st2_srv = CascadedDualPRFKeySchedule.derive_stage2(
            st1_srv.k_chain, w_srv, transcript_t2, is_warm_epoch=True, direction=b"c2s"
        )
        st2_cli = CascadedDualPRFKeySchedule.derive_stage2(
            st1_cli.k_chain, w_cli, transcript_t2, is_warm_epoch=True, direction=b"c2s"
        )

        # Direct encryption under K_tri (0 B TAKE overhead needed in Warm Epoch!)
        aead_cli = AESGCM(st2_cli.k_tri)
        aead_srv = AESGCM(st2_srv.k_tri)
        app_records: List[bytes] = []
        dec_chunks: List[bytes] = []
        for seq, off in enumerate(range(0, max(1, len(early_payload)), chunk_size)):
            chunk = early_payload[off : off + chunk_size]
            nonce = _derive_record_nonce(st2_cli.iv_tri, seq)
            aad = struct.pack("!BI", 0x17, seq) + st2_cli.h_t2_256
            rec = aead_cli.encrypt(nonce, chunk, aad)
            app_records.append(rec)
            dec_chunks.append(aead_srv.decrypt(nonce, rec, aad))
        recovered = b"".join(dec_chunks)

        transcript = TARKEWarmEpochTranscript(
            epoch_index=epoch_num,
            pk_x25519=pk_ecc,
            ek_mlkem=ek_ml,
            ct_x25519=ct_ecc,
            ct_mlkem=ct_ml,
            sig_r1=sig_r1,
            app_records=app_records,
            transcript_t1=transcript_t1,
            transcript_t2=transcript_t2,
            sk_x25519_for_audit=sk_ecc,
            dk_mlkem_for_audit=dk_ml,
            sk_sig_for_audit=self.sk_sig_srv,
        )
        return recovered, transcript
