# TARKE: Temporal All-or-Nothing Ratcheted Key Entanglement

Companion software artifact, adversarial exploit suite, and benchmark datasets for the research article:

> **TARKE: Temporal All-or-Nothing Ratcheted Key Entanglement Against Post-Quantum Monoculture, Fragmentation, and Harvest-Now-Decrypt-Later Shocks**  
> **Authors:** Abdulkader Hajjouz and Manar Hajjouz (ITMO University, Saint Petersburg)  
> **Target Venue:** *Journal of Information Security and Applications* (Elsevier)

---

## Repository Structure

```text
code/
  pqc_primitives.py         LLVM x86-64 & OpenSSL C primitives (X25519, Ed25519, ML-KEM-512/768, HQC-128)
                            with optional ctypes binding to native C liboqs
  reed_solomon_gf256.py     LLVM-compiled GF(2^8) Cauchy MDS micro-slicer and RS[46,16,31] decoder
  tarke_protocol.py         TARKE key schedule (TARKE-KS), 64-byte EtC-HMAC CMT-4 TAKE streaming gate,
                            COLD_PIPELINED / COLD_ROLE_INV transport bindings, and forward-secret warm ratchet
  test_suite.py             17-test automated verification and adversarial exploit suite (including live
                            GF(2^128) GHASH multi-key dual-opening exploits and online C+L MITM tests)
  run_experiments.py        Reproduces Experiments 1-4 (LLVM/OpenSSL microbenchmarks, 4-vector cryptographic
                            audit, OpenSSL MemoryBIO TLS 1.3 runs, and 300,000 separated QUIC/TCP trials)
  generate_q1_figures.py    Regenerates vector PDF and 350-DPI PNG plots (Figures 1-6) from results/
results/                    Pre-computed CSV and JSON benchmark outputs used in Tables 5, 7, 8, 9 and Figures 1-6
figures/                    Generated figures in PDF and PNG formats
```

---

## Requirements

Python 3.10+ with standard scientific and cryptographic packages:

```bash
pip install -r requirements.txt
```

If `liboqs` (`oqs.dll` / `liboqs.so` / `liboqs.dylib`) is installed on the host system, `code/pqc_primitives.py` loads it automatically via `ctypes` alongside the built-in LLVM `x86-64` kernels.

---

## Reproducing the Results

### 1. Run the 17-Test Unit and Adversarial Exploit Suite (~6 seconds)

```bash
python code/test_suite.py
```

Verifies:
- OpenSSL C `X25519` and `Ed25519` round-trip correctness.
- FIPS 203 `ML-KEM-512` and `ML-KEM-768` NTT/INTT algebra, compression bounds, encapsulation/decapsulation, and Fujisaki-Okamoto implicit rejection.
- NIST `HQC-128` (`n = 17,669`) bit-sliced `uint64[277]` sparse cyclic convolution, `RM(1,7)` + `RS[46,16,31]` syndrome decoding, both `4,481 B` (NIST IR 8545) and `4,433 B` (2025) wire formats, and implicit rejection.
- Exhaustive $\binom{8}{3} = 56$ Cauchy $\mathbb{F}_{2^8}$ erasure patterns and pre-decoding AEAD anti-pollution checks.
- Live $\mathbb{F}_{2^{128}}$ `GHASH` linear-completion dual-opening exploit against `48-B` `HtE[AES-256-GCM]` (`100%` break) versus `64-B` `EtC-HMAC` (`0%` break, `test_10`).
- Active online $S_{\text{on}} = \{\mathsf{C}, \mathsf{L}\}$ Stage-2 `ct_Q'` substitution MITM blocking across opportunistic 1-signature `c_ctQ`, fallback `CertVerify_2`, and `COLD_ROLE_INV` (`test_11`).
- Multi-epoch forward secrecy, root zeroization, and $W_{\text{conc}} \le 8$ out-of-order concurrency slots.

### 2. Re-run All Four Experimental Campaigns

```bash
python code/run_experiments.py --iters 300 --trials 5000
```

Writes updated CSV and JSON datasets into `results/`:
- `exp1_microbenchmarks_kem.csv`, `exp1_mds_slicer.csv`, `exp1_take_throughput.csv`, `exp1_protocol_cpu.csv` (Table 7, Figure 2)
- `exp2_hndl_shock_summary.csv` (Table 8, Figure 3a)
- `exp3_dpi_parser_audit.csv`, `exp3_network_profiles.csv`, `exp3_loss_sweep.csv` (Table 5, Table 9, Figure 3b, Figures 4-5)
- `exp4_shock_trajectory_key.csv`, `exp4_window_amortization.csv` (Figure 6)

### 3. Regenerate Figures 1-6

```bash
python code/generate_q1_figures.py
```

---

## License

Released under the MIT License (see `LICENSE`).
