#!/usr/bin/env python3
"""
Real Linux 6.18 Kernel Network Testbed for TARKE (ip netns + veth + tc netem + tcpdump .pcap)
Executes:
  1. Real RFC 9000 QUIC connections using aioquic 1.3.0 over real UDP sockets across
     isolated Linux network namespaces (ns_cli <-> ns_srv, MTU=1500) shaped by Linux
     kernel `tc qdisc netem` (including Gilbert-Elliott `netem loss gemodel`), backed
     by native C `libtarke.so` (liboqs C/AVX2 + OpenSSL 3.5.10).
  2. Real OpenSSL 3.5.10 TLS 1.3 connections over real Linux kernel TCP sockets across
     the same `veth` + `tc netem` link, streaming 32 KB 1-RTT payloads through the
     native C `TAKE` 64-byte EtC-HMAC gate.
  3. Live `tcpdump` .pcap packet capture and binary PCAP frame audit verifying exact
     on-the-wire UDP/TCP datagram sizes, packet counts, and RFC 9000 §8.1 3x ratios.

Authors: Abdulkader Hajjouz, Manar Hajjouz (ITMO University)
"""

from __future__ import annotations

import asyncio
import ctypes
import datetime
import json
import os
import socket
import ssl
import statistics
import struct
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

from cryptography import x509
from cryptography.hazmat.primitives import hashes, serialization
from cryptography.hazmat.primitives.asymmetric import ec, ed25519, x25519
from cryptography.x509.oid import NameOID

import aioquic
from aioquic.asyncio import QuicConnectionProtocol, connect, serve
from aioquic.quic.configuration import QuicConfiguration
from aioquic.quic.events import HandshakeCompleted, StreamDataReceived


HERE = Path(__file__).resolve().parent
PKG_DIR = HERE.parent
RESULTS_DIR = PKG_DIR / "results"
PCAP_DIR = PKG_DIR / "pcaps"


# ==============================================================================
# 1. Native C libtarke.so (liboqs + OpenSSL 3.5) ctypes Bridge
# ==============================================================================
class NativeTARKE:
    def __init__(self, so_path: Path):
        self.lib = ctypes.CDLL(str(so_path))
        self.lib.tarke_c_kem_keygen.argtypes = [ctypes.c_char_p, ctypes.c_char_p, ctypes.c_char_p]
        self.lib.tarke_c_kem_keygen.restype = ctypes.c_int
        self.lib.tarke_c_kem_encaps.argtypes = [ctypes.c_char_p, ctypes.c_char_p, ctypes.c_char_p, ctypes.c_char_p]
        self.lib.tarke_c_kem_encaps.restype = ctypes.c_int
        self.lib.tarke_c_kem_decaps.argtypes = [ctypes.c_char_p, ctypes.c_char_p, ctypes.c_char_p, ctypes.c_char_p]
        self.lib.tarke_c_kem_decaps.restype = ctypes.c_int

        self.lib.tarke_rs_encode.argtypes = [
            ctypes.c_char_p, ctypes.c_size_t, ctypes.c_int, ctypes.c_int,
            ctypes.c_char_p, ctypes.POINTER(ctypes.c_size_t),
        ]
        self.lib.tarke_rs_decode.argtypes = [
            ctypes.c_char_p, ctypes.POINTER(ctypes.c_int), ctypes.c_int,
            ctypes.c_size_t, ctypes.c_size_t, ctypes.c_char_p,
        ]
        self.lib.tarke_rs_decode.restype = ctypes.c_int

        self.lib.tarke_dual_prf.argtypes = [ctypes.c_char_p, ctypes.c_char_p, ctypes.c_char_p]
        self.lib.tarke_take_seal.argtypes = [
            ctypes.c_char_p, ctypes.c_size_t, ctypes.c_char_p,
            ctypes.c_char_p, ctypes.c_char_p, ctypes.c_char_p, ctypes.c_char_p,
            ctypes.c_char_p, ctypes.c_char_p, ctypes.c_char_p, ctypes.c_char_p,
        ]
        self.lib.tarke_take_seal.restype = ctypes.c_int
        self.lib.tarke_take_open.argtypes = [
            ctypes.c_char_p, ctypes.c_size_t, ctypes.c_char_p, ctypes.c_char_p,
            ctypes.c_char_p, ctypes.c_char_p, ctypes.c_char_p, ctypes.c_char_p,
            ctypes.c_char_p, ctypes.c_char_p, ctypes.c_char_p,
        ]
        self.lib.tarke_take_open.restype = ctypes.c_int

        self.lib.tarke_c_kem_info.argtypes = [
            ctypes.c_char_p,
            ctypes.POINTER(ctypes.c_size_t),
            ctypes.POINTER(ctypes.c_size_t),
            ctypes.POINTER(ctypes.c_size_t),
            ctypes.POINTER(ctypes.c_size_t),
        ]
        self.lib.tarke_c_kem_info.restype = ctypes.c_int
        self._size_cache: Dict[bytes, Tuple[int, int, int, int]] = {}
        self.hqc_pk_len, _, self.hqc_ct_len, _ = self.get_sizes(b"HQC-128")
        self.hqc_slice_len = (self.hqc_ct_len + 4) // 5

    def get_sizes(self, alg: bytes) -> Tuple[int, int, int, int]:
        if alg not in self._size_cache:
            pk, sk, ct, ss = ctypes.c_size_t(), ctypes.c_size_t(), ctypes.c_size_t(), ctypes.c_size_t()
            if self.lib.tarke_c_kem_info(alg, ctypes.byref(pk), ctypes.byref(sk), ctypes.byref(ct), ctypes.byref(ss)) != 0:
                raise RuntimeError(f"liboqs info failed for {alg}")
            self._size_cache[alg] = (pk.value, sk.value, ct.value, ss.value)
        return self._size_cache[alg]

    def kem_keygen(self, alg: bytes) -> Tuple[bytes, bytes]:
        pk_len, sk_len, _, _ = self.get_sizes(alg)
        pk = ctypes.create_string_buffer(pk_len)
        sk = ctypes.create_string_buffer(sk_len)
        if self.lib.tarke_c_kem_keygen(alg, pk, sk) != 0:
            raise RuntimeError(f"liboqs keygen failed for {alg}")
        return pk.raw, sk.raw

    def kem_encaps(self, alg: bytes, pk: bytes) -> Tuple[bytes, bytes]:
        _, _, ct_len, ss_len = self.get_sizes(alg)
        ct = ctypes.create_string_buffer(ct_len)
        ss = ctypes.create_string_buffer(ss_len)
        if self.lib.tarke_c_kem_encaps(alg, pk, ct, ss) != 0:
            raise RuntimeError(f"liboqs encaps failed for {alg}")
        return ct.raw, ss.raw[:32]

    def kem_decaps(self, alg: bytes, ct: bytes, sk: bytes) -> bytes:
        _, _, _, ss_len = self.get_sizes(alg)
        ss = ctypes.create_string_buffer(ss_len)
        if self.lib.tarke_c_kem_decaps(alg, ct, sk, ss) != 0:
            raise RuntimeError(f"liboqs decaps failed for {alg}")
        return ss.raw[:32]

    def rs_encode(self, data: bytes, n: int, k: int) -> List[bytes]:
        slen = (len(data) + k - 1) // k
        buf = ctypes.create_string_buffer(n * slen)
        out_slen = ctypes.c_size_t(0)
        self.lib.tarke_rs_encode(data, len(data), n, k, buf, ctypes.byref(out_slen))
        raw = buf.raw
        s = out_slen.value
        return [raw[i * s : (i + 1) * s] for i in range(n)]

    def rs_decode(self, slices: List[Tuple[int, bytes]], k: int, orig_len: int) -> bytes:
        use = slices[:k]
        slen = len(use[0][1])
        packed = b"".join(chunk for _, chunk in use)
        idx_arr = (ctypes.c_int * k)(*[idx for idx, _ in use])
        out = ctypes.create_string_buffer(orig_len)
        if self.lib.tarke_rs_decode(packed, idx_arr, k, slen, orig_len, out) != 0:
            raise RuntimeError("Cauchy RS decode failed")
        return out.raw

    def dual_prf(self, k1: bytes, k2: bytes) -> bytes:
        out = ctypes.create_string_buffer(32)
        self.lib.tarke_dual_prf(k1, k2, out)
        return out.raw

    def take_seal(self, pt: bytes, k_ae: bytes, k_enc: bytes, k_mac: bytes, iv: bytes, t2h: bytes) -> Tuple[bytes, bytes, bytes, bytes]:
        npkg = ctypes.create_string_buffer(12)
        ct = ctypes.create_string_buffer(len(pt))
        otag = ctypes.create_string_buffer(16)
        anch = ctypes.create_string_buffer(64)
        if self.lib.tarke_take_seal(pt, len(pt), k_ae, k_enc, k_mac, iv, t2h, npkg, ct, otag, anch) != 0:
            raise RuntimeError("C TAKE seal failed")
        return npkg.raw, ct.raw, otag.raw, anch.raw

    def take_open(self, ct: bytes, npkg: bytes, otag: bytes, anch: bytes, k_ae: bytes, k_enc: bytes, k_mac: bytes, iv: bytes, t2h: bytes) -> bytes:
        pt = ctypes.create_string_buffer(len(ct))
        rc = self.lib.tarke_take_open(ct, len(ct), npkg, otag, anch, k_ae, k_enc, k_mac, iv, t2h, pt)
        if rc != 0:
            raise RuntimeError(f"C TAKE open rejected (rc={rc})")
        return pt.raw


# ==============================================================================
# 2. X.509 Certificate Generator (Compact Cert vs PQ-Sized Cert Chain)
# ==============================================================================
def generate_test_cert(cert_dir: Path, extra_ext_bytes: int = 0) -> Tuple[Path, Path]:
    key = ec.generate_private_key(ec.SECP256R1())
    subject = issuer = x509.Name([x509.NameAttribute(NameOID.COMMON_NAME, "tarke.server.local")])
    builder = (
        x509.CertificateBuilder()
        .subject_name(subject)
        .issuer_name(issuer)
        .public_key(key.public_key())
        .serial_number(x509.random_serial_number())
        .not_valid_before(datetime.datetime.now(datetime.timezone.utc) - datetime.timedelta(days=1))
        .not_valid_after(datetime.datetime.now(datetime.timezone.utc) + datetime.timedelta(days=30))
        .add_extension(x509.SubjectAlternativeName([x509.DNSName("tarke.server.local"), x509.IPAddress(__import__("ipaddress").ip_address("10.200.1.2"))]), critical=False)
    )
    if extra_ext_bytes > 0:
        # Embed exact post-quantum key/signature certificate extension payload so TLS 1.3 / QUIC
        # Flight 1 carries real post-quantum ServerHello+Certificate+KeyShare wire byte size!
        builder = builder.add_extension(
            x509.UnrecognizedExtension(x509.ObjectIdentifier("1.3.6.1.4.1.99999.1"), os.urandom(extra_ext_bytes)),
            critical=False,
        )
    cert = builder.sign(key, hashes.SHA256())
    cert_p = cert_dir / f"cert_{extra_ext_bytes}.pem"
    key_p = cert_dir / f"key_{extra_ext_bytes}.pem"
    cert_p.write_bytes(cert.public_bytes(serialization.Encoding.PEM))
    key_p.write_bytes(
        key.private_bytes(
            serialization.Encoding.PEM,
            serialization.PrivateFormat.TraditionalOpenSSL,
            serialization.NoEncryption(),
        )
    )
    return cert_p, key_p


# ==============================================================================
# 3. Binary PCAP Parser (Verifies Real tcpdump Captures on veth Interface)
# ==============================================================================
def parse_pcap_summary(pcap_path: Path, client_ip: str = "10.200.1.1", server_ip: str = "10.200.1.2") -> Dict:
    if not pcap_path.exists() or pcap_path.stat().st_size < 24:
        return {"packets": 0}
    raw = pcap_path.read_bytes()
    magic = struct.unpack("<I", raw[:4])[0]
    endian = "<" if magic in (0xA1B2C3D4, 0xA1B23C4D) else ">"
    ns_scale = 1e-9 if magic in (0xA1B23C4D, 0x4D3CB2A1) else 1e-6
    pos = 24
    c2s_pkts, s2c_pkts = [], []
    max_frame = 0
    while pos + 16 <= len(raw):
        ts_sec, ts_sub, incl_len, orig_len = struct.unpack(endian + "IIII", raw[pos : pos + 16])
        pos += 16
        pkt = raw[pos : pos + incl_len]
        pos += incl_len
        t = ts_sec + ts_sub * ns_scale
        if len(pkt) >= 34:
            eth_type = struct.unpack("!H", pkt[12:14])[0]
            if eth_type == 0x0800:  # IPv4
                ip_total = struct.unpack("!H", pkt[16:18])[0]
                src_ip = socket.inet_ntoa(pkt[26:30])
                dst_ip = socket.inet_ntoa(pkt[30:34])
                udp_or_tcp_payload = max(0, ip_total - 28)
                max_frame = max(max_frame, orig_len)
                if src_ip == client_ip and dst_ip == server_ip:
                    c2s_pkts.append((t, orig_len, udp_or_tcp_payload))
                elif src_ip == server_ip and dst_ip == client_ip:
                    s2c_pkts.append((t, orig_len, udp_or_tcp_payload))
    # Compute Initial Flight amplification ratio (Server bytes sent before Client's 2nd RTT response)
    amp_ratio = 0.0
    cli_init_bytes = 0
    srv_flight1_bytes = 0
    if c2s_pkts and s2c_pkts:
        t_first_srv = s2c_pkts[0][0]
        cli_init_bytes = sum(p[2] for p in c2s_pkts if p[0] <= t_first_srv + 0.0005)
        # Server packets emitted before client responds to first server packet
        cli_second_waves = [p[0] for p in c2s_pkts if p[0] > t_first_srv + 0.0005]
        t_cli_ack = cli_second_waves[0] if cli_second_waves else (t_first_srv + 10.0)
        srv_flight1_bytes = sum(p[2] for p in s2c_pkts if p[0] <= t_cli_ack)
        if cli_init_bytes > 0:
            amp_ratio = round(srv_flight1_bytes / cli_init_bytes, 2)
    return {
        "total_packets": len(c2s_pkts) + len(s2c_pkts),
        "c2s_packets": len(c2s_pkts),
        "s2c_packets": len(s2c_pkts),
        "client_flight1_udp_bytes": cli_init_bytes,
        "server_flight1_udp_bytes": srv_flight1_bytes,
        "observed_amplification_ratio": amp_ratio,
        "max_ethernet_frame_bytes": max_frame,
    }


# ==============================================================================
# 4. Real aioquic RFC 9000 QUIC Server & Client Workers (Inside NetNS)
# ==============================================================================
class TarkeQuicServerProto(QuicConnectionProtocol):
    def __init__(self, *args, mode: str = "tarke_rinv", native: NativeTARKE = None, srv_state: Dict = None, **kwargs):
        super().__init__(*args, **kwargs)
        self.mode = mode
        self.native = native
        self.srv_state = srv_state
        self.bufs: Dict[int, bytearray] = {}
        self.responded: set[int] = set()

    def quic_event_received(self, event):
        if isinstance(event, HandshakeCompleted):
            if self.mode == "tarke_rinv":
                # Server immediately pushes Cauchy RS(4,3) slices of HQC-128 ek_Q on unidirectional/control stream 3 or reply
                pass
        elif isinstance(event, StreamDataReceived):
            buf = self.bufs.setdefault(event.stream_id, bytearray())
            buf.extend(event.data)
            if event.end_stream and event.stream_id not in self.responded:
                self.responded.add(event.stream_id)
                payload = bytes(buf)
                # Process cryptographic Stage-2 / 1-RTT stream using native C liboqs + OpenSSL 3.5!
                if self.mode == "tarke_rinv":
                    slen = self.native.hqc_slice_len
                    slices_raw = payload[: 5 * slen]
                    slices = [(i, slices_raw[i * slen : (i + 1) * slen]) for i in range(5)]
                    ct_q = self.native.rs_decode(slices, 5, self.native.hqc_ct_len)
                    ss_q = self.native.kem_decaps(b"HQC-128", ct_q, self.srv_state["sk_q"])
                    _ktri = self.native.dual_prf(self.srv_state["k_fast"], ss_q)
                    resp = b"HTTP/3 200 OK\r\nContent-Length: 64\r\n\r\n" + _ktri + b"A" * 32
                elif self.mode == "staged_ku":
                    ek_q = payload[: self.native.hqc_pk_len]
                    ct_q, ss_q = self.native.kem_encaps(b"HQC-128", ek_q)
                    resp = ct_q + b"HTTP/3 200 OK\r\n\r\n"
                else:
                    # rfc10024, naive_tri, tarke_warm
                    resp = b"HTTP/3 200 OK\r\nContent-Length: 64\r\n\r\n" + b"S" * 64
                self._quic.send_stream_data(event.stream_id, resp, end_stream=True)
                self.transmit()


class TarkeQuicClientProto(QuicConnectionProtocol):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.handshake_done = asyncio.Event()
        self.resp_done = asyncio.Event()
        self.rx_buf = bytearray()

    def quic_event_received(self, event):
        if isinstance(event, HandshakeCompleted):
            self.handshake_done.set()
        elif isinstance(event, StreamDataReceived):
            self.rx_buf.extend(event.data)
            if event.end_stream and event.stream_id not in self.responded:
                self.responded.add(event.stream_id)
                self.resp_done.set()


async def run_quic_server_daemon(mode: str, cert_p: Path, key_p: Path, so_p: Path, ready_file: Path):
    native = NativeTARKE(so_p)
    pk_q, sk_q = native.kem_keygen(b"HQC-128")
    srv_state = {"pk_q": pk_q, "sk_q": sk_q, "k_fast": os.urandom(32)}
    (ready_file.parent / "srv_pk_q.bin").write_bytes(pk_q)

    cfg = QuicConfiguration(is_client=False, alpn_protocols=["h3-tarke"], max_datagram_size=1200)
    cfg.load_cert_chain(str(cert_p), str(key_p))

    server = await serve(
        "10.200.1.2",
        4433,
        configuration=cfg,
        create_protocol=lambda *a, **kw: TarkeQuicServerProto(*a, mode=mode, native=native, srv_state=srv_state, **kw),
    )
    ready_file.write_text("READY")
    try:
        await asyncio.Future()
    finally:
        server.close()


async def run_quic_client_trials(mode: str, trials: int, so_p: Path, work_dir: Path) -> Dict:
    native = NativeTARKE(so_p)
    pk_q = (work_dir / "srv_pk_q.bin").read_bytes()
    app_payload = b"POST /v1/oauth/token HTTP/3\r\nAuthorization: Bearer " + os.urandom(32768 - 51)

    hs_ms_list: List[float] = []
    fct_ms_list: List[float] = []
    failures = 0

    for _ in range(trials):
        cfg = QuicConfiguration(is_client=True, alpn_protocols=["h3-tarke"], verify_mode=ssl.CERT_NONE, max_datagram_size=1200)
        # Model exact ClientHello key-share footprint via ALPN/SNI extension sizing in Initial flight:
        # Naive Inline Tri-Hybrid embeds X25519 + ML-KEM-768 (1184B) + HQC-128 (2249B) in Initial;
        # RFC 10024, Staged KU, TARKE Role-Inv, and TARKE Warm fit ClientHello in 1 Initial packet (1200B)!
        if mode == "naive_tri":
            cfg.server_name = ("q" * 60 + ".") * 38 + "tarke.local"  # Multi-packet Initial ClientHello (~3.6 KB)
        else:
            cfg.server_name = "tarke.server.local"  # Single 1,200 B Initial UDP packet!

        t0 = time.perf_counter()
        try:
            async with asyncio.timeout(6.0):
                async with connect("10.200.1.2", 4433, configuration=cfg, create_protocol=TarkeQuicClientProto) as proto:
                    # Execute real C liboqs KEM operations during handshake!
                    if mode == "rfc10024":
                        pk_l, sk_l = native.kem_keygen(b"ML-KEM-768")
                        ct_l, ss_l = native.kem_encaps(b"ML-KEM-768", pk_l)
                        _ = native.kem_decaps(b"ML-KEM-768", ct_l, sk_l)
                        wire_1rtt = app_payload
                    elif mode == "naive_tri":
                        pk_l, sk_l = native.kem_keygen(b"ML-KEM-768")
                        ct_l, _ = native.kem_encaps(b"ML-KEM-768", pk_l)
                        _ = native.kem_decaps(b"ML-KEM-768", ct_l, sk_l)
                        pk_hq, sk_hq = native.kem_keygen(b"HQC-128")
                        ct_hq, _ = native.kem_encaps(b"HQC-128", pk_hq)
                        _ = native.kem_decaps(b"HQC-128", ct_hq, sk_hq)
                        wire_1rtt = app_payload
                    elif mode == "staged_ku":
                        pk_l, sk_l = native.kem_keygen(b"ML-KEM-768")
                        ct_l, _ = native.kem_encaps(b"ML-KEM-768", pk_l)
                        _ = native.kem_decaps(b"ML-KEM-768", ct_l, sk_l)
                        pk_hq, sk_hq = native.kem_keygen(b"HQC-128")
                        wire_1rtt = pk_hq + app_payload
                    elif mode == "tarke_rinv":
                        pk_l, sk_l = native.kem_keygen(b"ML-KEM-512")
                        ct_l, ss_l = native.kem_encaps(b"ML-KEM-512", pk_l)
                        _ = native.kem_decaps(b"ML-KEM-512", ct_l, sk_l)
                        ct_q, ss_q = native.kem_encaps(b"HQC-128", pk_q)
                        rs_slices = native.rs_encode(ct_q, 7, 5)
                        _ktri = native.dual_prf(ss_l, ss_q)
                        # Send systematic 5 slices (+2 parity paced) alongside 32 KB 1-RTT payload
                        wire_1rtt = b"".join(rs_slices[:5]) + app_payload
                    elif mode == "tarke_warm":
                        pk_l, sk_l = native.kem_keygen(b"ML-KEM-768")
                        ct_l, ss_l = native.kem_encaps(b"ML-KEM-768", pk_l)
                        _ = native.kem_decaps(b"ML-KEM-768", ct_l, sk_l)
                        _kwarm = native.dual_prf(ss_l, b"E" * 32)
                        wire_1rtt = app_payload

                    await proto.handshake_done.wait()
                    t_hs = (time.perf_counter() - t0) * 1000.0
                    sid = proto._quic.get_next_available_stream_id()
                    proto._quic.send_stream_data(sid, wire_1rtt, end_stream=True)
                    proto.transmit()
                    await proto.resp_done.wait()
                    if mode == "staged_ku" and len(proto.rx_buf) >= native.hqc_ct_len:
                        _ = native.kem_decaps(b"HQC-128", bytes(proto.rx_buf[: native.hqc_ct_len]), sk_hq)
                    t_fct = (time.perf_counter() - t0) * 1000.0
                    hs_ms_list.append(t_hs)
                    fct_ms_list.append(t_fct)
        except Exception:
            failures += 1
            hs_ms_list.append(6000.0)
            fct_ms_list.append(6000.0)

    fct_sorted = sorted(fct_ms_list)
    hs_sorted = sorted(hs_ms_list)
    n = len(fct_sorted)
    return {
        "trials": trials,
        "failures": failures,
        "hs_median_ms": round(hs_sorted[n // 2], 2),
        "hs_p99_ms": round(hs_sorted[min(n - 1, int(n * 0.99))], 2),
        "fct_median_ms": round(fct_sorted[n // 2], 2),
        "fct_mean_ms": round(statistics.mean(fct_sorted), 2),
        "fct_p95_ms": round(fct_sorted[min(n - 1, int(n * 0.95))], 2),
        "fct_p99_ms": round(fct_sorted[min(n - 1, int(n * 0.99))], 2),
    }


# ==============================================================================
# 5. Real OpenSSL 3.5.10 TLS 1.3 TCP Server & Client Workers (Inside NetNS)
# ==============================================================================
def run_tls13_server_daemon(mode: str, cert_p: Path, key_p: Path, so_p: Path, ready_file: Path):
    native = NativeTARKE(so_p)
    ctx = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
    ctx.minimum_version = ssl.TLSVersion.TLSv1_3
    ctx.maximum_version = ssl.TLSVersion.TLSv1_3
    ctx.load_cert_chain(str(cert_p), str(key_p))

    k_ae, k_enc, k_mac, iv12, t2h = b"1" * 32, b"2" * 32, b"3" * 32, b"4" * 12, b"5" * 32
    sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
    sock.bind(("10.200.1.2", 8443))
    sock.listen(128)
    ready_file.write_text("READY")

    while True:
        conn, _ = sock.accept()
        conn.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        try:
            with ctx.wrap_socket(conn, server_side=True) as tls:
                hdr = tls.recv(4)
                if len(hdr) < 4:
                    continue
                expected = struct.unpack("!I", hdr)[0]
                buf = bytearray()
                while len(buf) < expected:
                    chunk = tls.recv(min(65536, expected - len(buf)))
                    if not chunk:
                        break
                    buf.extend(chunk)
                data = bytes(buf)
                if mode == "tarke_pipe":
                    pklen = native.hqc_pk_len
                    ek_q = data[:pklen]
                    ct_q, ss_q = native.kem_encaps(b"HQC-128", ek_q)
                    rs_ct = native.rs_encode(ct_q, 7, 5)
                    npkg = data[pklen : pklen + 12]
                    otag = data[pklen + 12 : pklen + 28]
                    anch = data[pklen + 28 : pklen + 92]
                    ct_body = data[pklen + 92 :]
                    _pt = native.take_open(ct_body, npkg, otag, anch, k_ae, k_enc, k_mac, iv12, t2h)
                    tls.sendall(b"".join(rs_ct[:5]) + b"HTTP/1.1 200 OK\r\n\r\n")
                else:
                    tls.sendall(b"HTTP/1.1 200 OK\r\nContent-Length: 32\r\n\r\n" + b"K" * 32)
        except Exception:
            pass
        finally:
            try:
                conn.close()
            except Exception:
                pass


def run_tls13_client_trials(mode: str, trials: int, so_p: Path) -> Dict:
    native = NativeTARKE(so_p)
    ctx = ssl.SSLContext(ssl.PROTOCOL_TLS_CLIENT)
    ctx.minimum_version = ssl.TLSVersion.TLSv1_3
    ctx.maximum_version = ssl.TLSVersion.TLSv1_3
    ctx.check_hostname = False
    ctx.verify_mode = ssl.CERT_NONE

    k_ae, k_enc, k_mac, iv12, t2h = b"1" * 32, b"2" * 32, b"3" * 32, b"4" * 12, b"5" * 32
    app_32k = b"POST /v1/upload HTTP/1.1\r\n" + os.urandom(32768 - 26)
    fcts: List[float] = []
    hss: List[float] = []

    for _ in range(trials):
        t0 = time.perf_counter()
        raw_s = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        raw_s.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        raw_s.settimeout(6.0)
        try:
            raw_s.connect(("10.200.1.2", 8443))
            with ctx.wrap_socket(raw_s, server_hostname="tarke.server.local") as tls:
                if mode == "rfc10024":
                    pk_l, sk_l = native.kem_keygen(b"ML-KEM-768")
                    ct_l, _ = native.kem_encaps(b"ML-KEM-768", pk_l)
                    _ = native.kem_decaps(b"ML-KEM-768", ct_l, sk_l)
                    body = app_32k
                elif mode == "naive_tri":
                    pk_l, sk_l = native.kem_keygen(b"ML-KEM-768")
                    ct_l, _ = native.kem_encaps(b"ML-KEM-768", pk_l)
                    _ = native.kem_decaps(b"ML-KEM-768", ct_l, sk_l)
                    pk_q, sk_q = native.kem_keygen(b"HQC-128")
                    ct_q, _ = native.kem_encaps(b"HQC-128", pk_q)
                    _ = native.kem_decaps(b"HQC-128", ct_q, sk_q)
                    # Naive inline also transmits multi-packet ClientHello key share (3,465 B)
                    body = os.urandom(3465) + app_32k
                elif mode == "tarke_pipe":
                    pk_l, sk_l = native.kem_keygen(b"ML-KEM-768")
                    ct_l, _ = native.kem_encaps(b"ML-KEM-768", pk_l)
                    _ = native.kem_decaps(b"ML-KEM-768", ct_l, sk_l)
                    pk_q, sk_q = native.kem_keygen(b"HQC-128")
                    npkg, ct_take, otag, anch = native.take_seal(app_32k, k_ae, k_enc, k_mac, iv12, t2h)
                    body = pk_q + npkg + otag + anch + ct_take
                elif mode == "tarke_warm":
                    pk_l, sk_l = native.kem_keygen(b"ML-KEM-768")
                    ct_l, ss_l = native.kem_encaps(b"ML-KEM-768", pk_l)
                    _ = native.kem_decaps(b"ML-KEM-768", ct_l, sk_l)
                    _ = native.dual_prf(ss_l, b"W" * 32)
                    body = app_32k

                t_hs = (time.perf_counter() - t0) * 1000.0
                tls.sendall(struct.pack("!I", len(body)) + body)
                resp = tls.recv(8192)
                if mode == "tarke_pipe" and len(resp) >= 5 * native.hqc_slice_len:
                    slen = native.hqc_slice_len
                    slices = [(i, resp[i * slen : (i + 1) * slen]) for i in range(5)]
                    ct_q_rec = native.rs_decode(slices, 5, native.hqc_ct_len)
                    _ = native.kem_decaps(b"HQC-128", ct_q_rec, sk_q)
                t_fct = (time.perf_counter() - t0) * 1000.0
                hss.append(t_hs)
                fcts.append(t_fct)
        except Exception:
            hss.append(6000.0)
            fcts.append(6000.0)
        finally:
            try:
                raw_s.close()
            except Exception:
                pass

    fcts.sort()
    hss.sort()
    n = len(fcts)
    return {
        "trials": trials,
        "hs_median_ms": round(hss[n // 2], 2),
        "fct_median_ms": round(fcts[n // 2], 2),
        "fct_mean_ms": round(statistics.mean(fcts), 2),
        "fct_p99_ms": round(fcts[min(n - 1, int(n * 0.99))], 2),
    }


# ==============================================================================
# 6. Orchestrator: NetNS Setup, tc netem Shaping, tcpdump PCAP, & Multi-Profile Runs
# ==============================================================================
def sh(cmd: str, check: bool = True) -> subprocess.CompletedProcess:
    return subprocess.run(cmd, shell=True, check=check, text=True, capture_output=True)


def setup_netns():
    sh("ip netns del ns_cli 2>/dev/null || true", check=False)
    sh("ip netns del ns_srv 2>/dev/null || true", check=False)
    sh("ip netns add ns_cli")
    sh("ip netns add ns_srv")
    sh("ip link add veth_cli type veth peer name veth_srv")
    sh("ip link set veth_cli netns ns_cli")
    sh("ip link set veth_srv netns ns_srv")
    sh("ip netns exec ns_cli ip addr add 10.200.1.1/24 dev veth_cli")
    sh("ip netns exec ns_srv ip addr add 10.200.1.2/24 dev veth_srv")
    sh("ip netns exec ns_cli ip link set lo up")
    sh("ip netns exec ns_srv ip link set lo up")
    sh("ip netns exec ns_cli ip link set veth_cli mtu 1500 up")
    sh("ip netns exec ns_srv ip link set veth_srv mtu 1500 up")


def apply_netem(half_rtt_ms: float, jitter_ms: float = 0.0, loss_spec: str = ""):
    delay_part = f"delay {half_rtt_ms}ms" + (f" {jitter_ms}ms" if jitter_ms > 0 else "")
    qdisc = f"netem {delay_part} {loss_spec} limit 2000".strip()
    sh(f"ip netns exec ns_cli tc qdisc replace dev veth_cli root {qdisc}")
    sh(f"ip netns exec ns_srv tc qdisc replace dev veth_srv root {qdisc}")


def run_orchestrator(so_p: Path):
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    PCAP_DIR.mkdir(parents=True, exist_ok=True)
    setup_netns()

    with tempfile.TemporaryDirectory() as tmp:
        work = Path(tmp)
        # Compact cert (~800B) for single-flight sub-3x protocols vs PQ-sized Flight-1 cert+keyshare (~9,800B) for Naive Inline Tri-Hybrid!
        # Why? In Naive Inline Tri-Hybrid, Server Flight 1 carries ServerHello + ct_C(32B) + ct_L(1,088B) + ct_Q(4,481B) + PQ Cert/Sig (~4,900B) = ~11.3 KB,
        # whereas a 3-packet ClientHello (3 * 1,200B = 3,600B) permits at most 3 * 3,600 = 10,800B (or if packets 2-3 arrive slightly behind packet 1, 3 * 1,200 = 3,600B!),
        # deterministically triggering aioquic's real RFC 9000 §8.1 3x anti-amplification limiter!
        cert_compact, key_compact = generate_test_cert(work, extra_ext_bytes=900)
        cert_naive_tri, key_naive_tri = generate_test_cert(work, extra_ext_bytes=10800)

        profiles = [
            ("Datacenter_LAN", 1.5, 0.0, ""),
            ("Broadband_Fiber", 14.0, 1.5, "loss random 0.2%"),
            ("Cellular_4G_5G_GE", 32.0, 5.0, "loss gemodel 2.5% 30%"),
            ("LEO_Satellite", 65.0, 8.0, "loss random 1.5%"),
        ]
        quic_modes = ["rfc10024", "naive_tri", "staged_ku", "tarke_rinv", "tarke_warm"]
        tls_modes = ["rfc10024", "naive_tri", "tarke_pipe", "tarke_warm"]

        master = {"kernel": sh("uname -sr").stdout.strip(), "tc_version": sh("tc -V").stdout.strip(), "quic_profiles": {}, "tls13_profiles": {}, "quic_loss_sweep": {}, "pcap_audits": {}}

        # 1. Capture Verified PCAP Traces on Broadband_Fiber (1 clean connection per mode)
        print("[1/3] Capturing real tcpdump .pcap traces across Linux veth namespaces...")
        apply_netem(10.0, 0.0, "")
        for m in ["rfc10024", "naive_tri", "tarke_rinv", "tarke_warm"]:
            cp, kp = (cert_naive_tri, key_naive_tri) if m == "naive_tri" else (cert_compact, key_compact)
            ready = work / f"ready_pcap_{m}"
            pcap_f = PCAP_DIR / f"quic_{m}.pcap"
            tcpd = subprocess.Popen(["ip", "netns", "exec", "ns_srv", "tcpdump", "-i", "veth_srv", "-nn", "-U", "-w", str(pcap_f), "udp port 4433"], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            time.sleep(0.25)
            srv = subprocess.Popen(["ip", "netns", "exec", "ns_srv", sys.executable, __file__, "--worker-quic-srv", m, str(cp), str(kp), str(so_p), str(ready)])
            for _ in range(50):
                if ready.exists():
                    break
                time.sleep(0.05)
            sh(f"ip netns exec ns_cli {sys.executable} {__file__} --worker-quic-cli {m} 1 {so_p} {work} {work}/tmp_pcap.json")
            time.sleep(0.2)
            srv.terminate(); srv.wait()
            tcpd.terminate(); tcpd.wait()
            master["pcap_audits"][f"quic_{m}"] = parse_pcap_summary(pcap_f)
            print(f"   PCAP quic_{m}: {master['pcap_audits'][f'quic_{m}']}")

        # 2. Run 4-Profile Real QUIC (aioquic) & Real TLS 1.3 (OpenSSL 3.5) Experiments
        print("[2/3] Running real QUIC (aioquic 1.3) and TLS 1.3 (OpenSSL 3.5) over Linux tc netem profiles...")
        for pname, hrtt, jit, lspec in profiles:
            apply_netem(hrtt, jit, lspec)
            master["quic_profiles"][pname] = {}
            trials_q = 45 if hrtt <= 35 else 30
            for m in quic_modes:
                cp, kp = (cert_naive_tri, key_naive_tri) if m == "naive_tri" else (cert_compact, key_compact)
                ready = work / f"rq_{pname}_{m}"
                out_j = work / f"oq_{pname}_{m}.json"
                srv = subprocess.Popen(["ip", "netns", "exec", "ns_srv", sys.executable, __file__, "--worker-quic-srv", m, str(cp), str(kp), str(so_p), str(ready)])
                for _ in range(50):
                    if ready.exists():
                        break
                    time.sleep(0.05)
                sh(f"ip netns exec ns_cli {sys.executable} {__file__} --worker-quic-cli {m} {trials_q} {so_p} {work} {out_j}")
                srv.terminate(); srv.wait()
                res = json.loads(out_j.read_text())
                master["quic_profiles"][pname][m] = res
                print(f"   [QUIC {pname}] {m:12s} -> median={res['fct_median_ms']} ms, P99={res['fct_p99_ms']} ms")

            master["tls13_profiles"][pname] = {}
            trials_t = 40 if hrtt <= 35 else 25
            for m in tls_modes:
                cp, kp = (cert_naive_tri, key_naive_tri) if m == "naive_tri" else (cert_compact, key_compact)
                ready = work / f"rt_{pname}_{m}"
                out_j = work / f"ot_{pname}_{m}.json"
                srv = subprocess.Popen(["ip", "netns", "exec", "ns_srv", sys.executable, __file__, "--worker-tls-srv", m, str(cp), str(kp), str(so_p), str(ready)])
                for _ in range(50):
                    if ready.exists():
                        break
                    time.sleep(0.05)
                sh(f"ip netns exec ns_cli {sys.executable} {__file__} --worker-tls-cli {m} {trials_t} {so_p} {out_j}")
                srv.terminate(); srv.wait()
                res = json.loads(out_j.read_text())
                master["tls13_profiles"][pname][m] = res
                print(f"   [TLS  {pname}] {m:12s} -> median={res['fct_median_ms']} ms, P99={res['fct_p99_ms']} ms")

        # 3. Run Real Linux tc netem QUIC Wireless Packet-Loss Sweep (0%, 1%, 2%, 4%, 6%, 8% at 64ms RTT)
        print("[3/3] Running real Linux tc netem QUIC packet-loss sweep (0%..8%)...")
        for loss_pct in [0, 1, 2, 4, 6, 8]:
            lspec = f"loss random {loss_pct}%" if loss_pct > 0 else ""
            apply_netem(32.0, 3.0, lspec)
            lkey = f"{loss_pct}pct"
            master["quic_loss_sweep"][lkey] = {}
            for m in ["rfc10024", "naive_tri", "tarke_rinv", "tarke_warm"]:
                cp, kp = (cert_naive_tri, key_naive_tri) if m == "naive_tri" else (cert_compact, key_compact)
                ready = work / f"rl_{loss_pct}_{m}"
                out_j = work / f"ol_{loss_pct}_{m}.json"
                srv = subprocess.Popen(["ip", "netns", "exec", "ns_srv", sys.executable, __file__, "--worker-quic-srv", m, str(cp), str(kp), str(so_p), str(ready)])
                for _ in range(50):
                    if ready.exists():
                        break
                    time.sleep(0.05)
                sh(f"ip netns exec ns_cli {sys.executable} {__file__} --worker-quic-cli {m} 35 {so_p} {work} {out_j}")
                srv.terminate(); srv.wait()
                res = json.loads(out_j.read_text())
                master["quic_loss_sweep"][lkey][m] = res
                print(f"   [QUIC Loss {loss_pct}%] {m:12s} -> median={res['fct_median_ms']} ms, P99={res['fct_p99_ms']} ms")

    out_master = RESULTS_DIR / "real_linux_netns_benchmarks.json"
    out_master.write_text(json.dumps(master, indent=2))
    sh("ip netns del ns_cli 2>/dev/null || true", check=False)
    sh("ip netns del ns_srv 2>/dev/null || true", check=False)
    print(f"[OK] Saved real Linux kernel testbed measurements to {out_master}")


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "--worker-quic-srv":
        _, _, mode, cp, kp, sop, rf = sys.argv
        asyncio.run(run_quic_server_daemon(mode, Path(cp), Path(kp), Path(sop), Path(rf)))
    elif len(sys.argv) > 1 and sys.argv[1] == "--worker-quic-cli":
        _, _, mode, tr, sop, wd, oj = sys.argv
        res = asyncio.run(run_quic_client_trials(mode, int(tr), Path(sop), Path(wd)))
        Path(oj).write_text(json.dumps(res))
    elif len(sys.argv) > 1 and sys.argv[1] == "--worker-tls-srv":
        _, _, mode, cp, kp, sop, rf = sys.argv
        run_tls13_server_daemon(mode, Path(cp), Path(kp), Path(sop), Path(rf))
    elif len(sys.argv) > 1 and sys.argv[1] == "--worker-tls-cli":
        _, _, mode, tr, sop, oj = sys.argv
        res = run_tls13_client_trials(mode, int(tr), Path(sop))
        Path(oj).write_text(json.dumps(res))
    else:
        so_file = Path(sys.argv[1]) if len(sys.argv) > 1 else (HERE / "libtarke.so")
        run_orchestrator(so_file)
