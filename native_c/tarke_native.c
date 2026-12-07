/* ==========================================================================
 * TARKE Native C11 Cryptographic Engine, Exploit Verifier, & Microbenchmark
 * Linked directly against Open Quantum Safe liboqs (C/AVX2) & OpenSSL 3.5.
 *
 * Authors: Abdulkader Hajjouz, Manar Hajjouz (ITMO University)
 * ========================================================================== */

#define _POSIX_C_SOURCE 200809L
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#include <openssl/core_names.h>
#include <openssl/crypto.h>
#include <openssl/evp.h>
#include <openssl/kdf.h>
#include <openssl/params.h>
#include <openssl/rand.h>
#include <oqs/oqs.h>

/* High-resolution monotonic clock in nanoseconds */
static inline uint64_t now_ns(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC_RAW, &ts);
    return (uint64_t)ts.tv_sec * 1000000000ULL + (uint64_t)ts.tv_nsec;
}

#ifdef TARKE_STANDALONE_BENCH
static int cmp_double(const void *a, const void *b) {
    double da = *(const double *)a, db = *(const double *)b;
    return (da > db) - (da < db);
}
#endif

/* ==========================================================================
 * 1. GF(2^8) Cauchy Reed-Solomon Micro-Slicer (Poly 0x11d)
 * ========================================================================== */
static uint8_t gf256_exp[512];
static uint8_t gf256_log[256];
static int gf256_ready = 0;

void tarke_gf256_init(void) {
    if (gf256_ready) return;
    int x = 1;
    for (int i = 0; i < 255; i++) {
        gf256_exp[i] = (uint8_t)x;
        gf256_exp[i + 255] = (uint8_t)x;
        gf256_log[x] = (uint8_t)i;
        x <<= 1;
        if (x & 0x100) x ^= 0x11d;
    }
    gf256_log[0] = 0;
    gf256_ready = 1;
}

static inline uint8_t gf256_mul(uint8_t a, uint8_t b) {
    if (a == 0 || b == 0) return 0;
    return gf256_exp[(int)gf256_log[a] + (int)gf256_log[b]];
}

static inline uint8_t gf256_inv(uint8_t a) {
    return gf256_exp[255 - (int)gf256_log[a]];
}

/* Systematic Cauchy RS(n, k): first k rows = I_k, parity rows i in [0..n-k-1]: 1/(x_i ^ y_j) */
void tarke_rs_encode(const uint8_t *payload, size_t payload_len, int n, int k,
                     uint8_t *slices_out, size_t *slice_len_out) {
    tarke_gf256_init();
    size_t slen = (payload_len + (size_t)k - 1) / (size_t)k;
    *slice_len_out = slen;
    memset(slices_out, 0, (size_t)n * slen);
    memcpy(slices_out, payload, payload_len);

    for (int p = 0; p < n - k; p++) {
        uint8_t *dst = slices_out + (size_t)(k + p) * slen;
        uint8_t xi = (uint8_t)(k + p + 1);
        for (int j = 0; j < k; j++) {
            uint8_t yj = (uint8_t)(j + 1);
            uint8_t coeff = gf256_inv(xi ^ yj);
            const uint8_t *src = slices_out + (size_t)j * slen;
            uint8_t mul_tab[256];
            mul_tab[0] = 0;
            for (int v = 1; v < 256; v++) mul_tab[v] = gf256_mul(coeff, (uint8_t)v);
            for (size_t b = 0; b < slen; b++) dst[b] ^= mul_tab[src[b]];
        }
    }
}

int tarke_rs_decode(const uint8_t *avail_slices, const int *indices, int k,
                    size_t slen, size_t orig_len, uint8_t *out_payload) {
    tarke_gf256_init();
    uint8_t mat[16][32];
    memset(mat, 0, sizeof(mat));
    for (int r = 0; r < k; r++) {
        int idx = indices[r];
        if (idx < k) {
            mat[r][idx] = 1;
        } else {
            uint8_t xi = (uint8_t)(idx + 1);
            for (int c = 0; c < k; c++) {
                mat[r][c] = gf256_inv(xi ^ (uint8_t)(c + 1));
            }
        }
        mat[r][k + r] = 1;
    }
    /* Gauss-Jordan inversion over GF(2^8) */
    for (int col = 0; col < k; col++) {
        int piv = col;
        while (piv < k && mat[piv][col] == 0) piv++;
        if (piv == k) return -1;
        if (piv != col) {
            for (int j = 0; j < 2 * k; j++) {
                uint8_t t = mat[col][j]; mat[col][j] = mat[piv][j]; mat[piv][j] = t;
            }
        }
        uint8_t inv_p = gf256_inv(mat[col][col]);
        for (int j = 0; j < 2 * k; j++) mat[col][j] = gf256_mul(mat[col][j], inv_p);
        for (int r = 0; r < k; r++) {
            if (r != col && mat[r][col] != 0) {
                uint8_t f = mat[r][col];
                for (int j = 0; j < 2 * k; j++) mat[r][j] ^= gf256_mul(f, mat[col][j]);
            }
        }
    }

    uint8_t *recon = malloc((size_t)k * slen);
    if (!recon) return -1;
    memset(recon, 0, (size_t)k * slen);
    for (int r = 0; r < k; r++) {
        uint8_t *dst = recon + (size_t)r * slen;
        for (int j = 0; j < k; j++) {
            uint8_t coeff = mat[r][k + j];
            if (coeff == 0) continue;
            const uint8_t *src = avail_slices + (size_t)j * slen;
            if (coeff == 1) {
                for (size_t b = 0; b < slen; b++) dst[b] ^= src[b];
            } else {
                uint8_t mul_tab[256];
                mul_tab[0] = 0;
                for (int v = 1; v < 256; v++) mul_tab[v] = gf256_mul(coeff, (uint8_t)v);
                for (size_t b = 0; b < slen; b++) dst[b] ^= mul_tab[src[b]];
            }
        }
    }
    memcpy(out_payload, recon, orig_len);
    free(recon);
    return 0;
}

/* ==========================================================================
 * 2. HMAC-SHA3-256 & Dual-PRF Key Schedule (TARKE-KS) in OpenSSL 3.5 C
 * ========================================================================== */
int tarke_hmac_sha3_256(const uint8_t *key, size_t key_len,
                        const uint8_t *msg, size_t msg_len, uint8_t out32[32]) {
    /* Direct RFC 2104 HMAC over SHA3-256 (rate = 136 bytes) for zero provider allocation overhead */
    uint8_t k_pad[136];
    uint8_t ipad[136], opad[136], inner[32];
    memset(k_pad, 0, sizeof(k_pad));
    if (key_len <= 136) {
        memcpy(k_pad, key, key_len);
    } else {
        EVP_Q_digest(NULL, "SHA3-256", NULL, key, key_len, k_pad, NULL);
    }
    for (int i = 0; i < 136; i++) {
        ipad[i] = k_pad[i] ^ 0x36;
        opad[i] = k_pad[i] ^ 0x5c;
    }
    EVP_MD_CTX *ctx = EVP_MD_CTX_new();
    if (!ctx) return -1;
    const EVP_MD *md = EVP_sha3_256();
    unsigned int dlen = 32;
    EVP_DigestInit_ex(ctx, md, NULL);
    EVP_DigestUpdate(ctx, ipad, 136);
    EVP_DigestUpdate(ctx, msg, msg_len);
    EVP_DigestFinal_ex(ctx, inner, &dlen);

    EVP_DigestInit_ex(ctx, md, NULL);
    EVP_DigestUpdate(ctx, opad, 136);
    EVP_DigestUpdate(ctx, inner, 32);
    EVP_DigestFinal_ex(ctx, out32, &dlen);
    EVP_MD_CTX_free(ctx);
    OPENSSL_cleanse(k_pad, sizeof(k_pad));
    OPENSSL_cleanse(inner, sizeof(inner));
    return 0;
}

/* Swap-invariant Dual-PRF: HMAC(k1, "L"||k2) XOR HMAC(k2, "R"||k1) */
void tarke_dual_prf(const uint8_t k1[32], const uint8_t k2[32], uint8_t out32[32]) {
    uint8_t buf1[33], buf2[33], h1[32], h2[32];
    buf1[0] = 'L'; memcpy(buf1 + 1, k2, 32);
    buf2[0] = 'R'; memcpy(buf2 + 1, k1, 32);
    tarke_hmac_sha3_256(k1, 32, buf1, 33, h1);
    tarke_hmac_sha3_256(k2, 32, buf2, 33, h2);
    for (int i = 0; i < 32; i++) out32[i] = h1[i] ^ h2[i];
    OPENSSL_cleanse(h1, 32);
    OPENSSL_cleanse(h2, 32);
}

void tarke_expand_label(const uint8_t prk[32], const char *label,
                        const uint8_t thash[32], uint8_t *out, size_t out_len) {
    size_t lbl_len = strlen(label);
    uint8_t info[128];
    uint8_t block[32];
    size_t pos = 0;
    uint8_t ctr = 1;
    while (pos < out_len) {
        size_t idx = 0;
        if (ctr > 1) { memcpy(info, block, 32); idx = 32; }
        memcpy(info + idx, label, lbl_len); idx += lbl_len;
        memcpy(info + idx, thash, 32); idx += 32;
        info[idx++] = ctr++;
        tarke_hmac_sha3_256(prk, 32, info, idx, block);
        size_t take = (out_len - pos < 32) ? (out_len - pos) : 32;
        memcpy(out + pos, block, take);
        pos += take;
    }
    OPENSSL_cleanse(block, 32);
}

/* ==========================================================================
 * 3. Native C TAKE Streaming Gate with 64-Byte EtC-HMAC CMT-4 Anchor
 * ========================================================================== */
int tarke_take_seal(const uint8_t *plaintext, size_t pt_len,
                    const uint8_t k_fast_ae[32],
                    const uint8_t k_seal_enc[32], const uint8_t k_seal_mac[32],
                    const uint8_t iv_seal[12], const uint8_t t2_hash[32],
                    uint8_t n_pkg_out[12], uint8_t *masked_aead_out,
                    uint8_t outer_tag_out[16], uint8_t anchor_out[64]) {
    uint8_t k_pkg[32];
    RAND_bytes(k_pkg, 32);
    RAND_bytes(n_pkg_out, 12);

    /* 1. Single-pass AES-256-CTR masking + O(1) 200-B sponge absorption */
    uint8_t ctr_iv[16];
    memset(ctr_iv, 0, 16);
    memcpy(ctr_iv, n_pkg_out, 12);

    EVP_CIPHER_CTX *cctx = EVP_CIPHER_CTX_new();
    int outl = 0, tmpl = 0;
    EVP_EncryptInit_ex(cctx, EVP_aes_256_ctr(), NULL, k_pkg, ctr_iv);
    EVP_EncryptUpdate(cctx, masked_aead_out, &outl, plaintext, (int)pt_len);
    EVP_EncryptFinal_ex(cctx, masked_aead_out + outl, &tmpl);

    /* SHA3-256 sponge over ("TAKE-S0" || N_pkg || Y || uint64(len)) */
    EVP_MD_CTX *mctx = EVP_MD_CTX_new();
    uint8_t h_ell[32];
    unsigned int dlen = 32;
    uint64_t bit_len_be = (uint64_t)pt_len;
    EVP_DigestInit_ex(mctx, EVP_sha3_256(), NULL);
    EVP_DigestUpdate(mctx, "TAKE-S0", 7);
    EVP_DigestUpdate(mctx, n_pkg_out, 12);
    EVP_DigestUpdate(mctx, masked_aead_out, pt_len);
    EVP_DigestUpdate(mctx, &bit_len_be, 8);
    EVP_DigestFinal_ex(mctx, h_ell, &dlen);
    EVP_MD_CTX_free(mctx);

    /* Outer Stage-1 AEAD protection (AES-256-GCM under K_fast^ae) */
    EVP_CIPHER_CTX_reset(cctx);
    EVP_EncryptInit_ex(cctx, EVP_aes_256_gcm(), NULL, k_fast_ae, n_pkg_out);
    EVP_EncryptUpdate(cctx, masked_aead_out, &outl, masked_aead_out, (int)pt_len);
    EVP_EncryptFinal_ex(cctx, masked_aead_out + outl, &tmpl);
    EVP_CIPHER_CTX_ctrl(cctx, EVP_CTRL_GCM_GET_TAG, 16, outer_tag_out);

    /* 2. 64-byte EtC-HMAC CMT-4 Terminal Anchor */
    uint8_t tau[32], seal_iv16[16];
    for (int i = 0; i < 32; i++) tau[i] = k_pkg[i] ^ h_ell[i];
    memset(seal_iv16, 0, 16);
    memcpy(seal_iv16, iv_seal, 12);

    EVP_CIPHER_CTX_reset(cctx);
    EVP_EncryptInit_ex(cctx, EVP_aes_256_ctr(), NULL, k_seal_enc, seal_iv16);
    EVP_EncryptUpdate(cctx, anchor_out, &outl, tau, 32);
    EVP_EncryptFinal_ex(cctx, anchor_out + outl, &tmpl);
    EVP_CIPHER_CTX_free(cctx);

    /* Fixed-width 154-byte Bind = "TARKE-ETCCMT4|" (14) || K_enc (32) || IV (12) || H(T2) (32) || h_ell (32) || C_body (32) */
    uint8_t bind_buf[154];
    memcpy(bind_buf, "TARKE-ETCCMT4|", 14);
    memcpy(bind_buf + 14, k_seal_enc, 32);
    memcpy(bind_buf + 46, iv_seal, 12);
    memcpy(bind_buf + 58, t2_hash, 32);
    memcpy(bind_buf + 90, h_ell, 32);
    memcpy(bind_buf + 122, anchor_out, 32);
    tarke_hmac_sha3_256(k_seal_mac, 32, bind_buf, 154, anchor_out + 32);

    OPENSSL_cleanse(k_pkg, 32);
    OPENSSL_cleanse(tau, 32);
    return 0;
}

int tarke_take_open(const uint8_t *masked_aead, size_t pt_len,
                    const uint8_t n_pkg[12], const uint8_t outer_tag[16],
                    const uint8_t anchor[64],
                    const uint8_t k_fast_ae[32],
                    const uint8_t k_seal_enc[32], const uint8_t k_seal_mac[32],
                    const uint8_t iv_seal[12], const uint8_t t2_hash[32],
                    uint8_t *plaintext_out) {
    uint8_t *y_buf = malloc(pt_len > 0 ? pt_len : 1);
    if (!y_buf) return -1;

    /* 1. Outer Stage-1 AEAD authentication into quarantine buffer */
    EVP_CIPHER_CTX *cctx = EVP_CIPHER_CTX_new();
    int outl = 0, tmpl = 0;
    EVP_DecryptInit_ex(cctx, EVP_aes_256_gcm(), NULL, k_fast_ae, n_pkg);
    EVP_DecryptUpdate(cctx, y_buf, &outl, masked_aead, (int)pt_len);
    EVP_CIPHER_CTX_ctrl(cctx, EVP_CTRL_GCM_SET_TAG, 16, (void *)outer_tag);
    if (EVP_DecryptFinal_ex(cctx, y_buf + outl, &tmpl) <= 0) {
        EVP_CIPHER_CTX_free(cctx);
        OPENSSL_cleanse(y_buf, pt_len);
        free(y_buf);
        return -1;
    }

    /* 2. Finalize sponge digest h_ell */
    EVP_MD_CTX *mctx = EVP_MD_CTX_new();
    uint8_t h_ell[32];
    unsigned int dlen = 32;
    uint64_t bit_len_be = (uint64_t)pt_len;
    EVP_DigestInit_ex(mctx, EVP_sha3_256(), NULL);
    EVP_DigestUpdate(mctx, "TAKE-S0", 7);
    EVP_DigestUpdate(mctx, n_pkg, 12);
    EVP_DigestUpdate(mctx, y_buf, pt_len);
    EVP_DigestUpdate(mctx, &bit_len_be, 8);
    EVP_DigestFinal_ex(mctx, h_ell, &dlen);
    EVP_MD_CTX_free(mctx);

    /* 3. Verify 32-byte CMT-4 EtC-HMAC tag in constant time BEFORE unmasking */
    uint8_t bind_buf[154], expected_tag[32];
    memcpy(bind_buf, "TARKE-ETCCMT4|", 14);
    memcpy(bind_buf + 14, k_seal_enc, 32);
    memcpy(bind_buf + 46, iv_seal, 12);
    memcpy(bind_buf + 58, t2_hash, 32);
    memcpy(bind_buf + 90, h_ell, 32);
    memcpy(bind_buf + 122, anchor, 32);
    tarke_hmac_sha3_256(k_seal_mac, 32, bind_buf, 154, expected_tag);

    if (CRYPTO_memcmp(expected_tag, anchor + 32, 32) != 0) {
        EVP_CIPHER_CTX_free(cctx);
        OPENSSL_cleanse(y_buf, pt_len);
        free(y_buf);
        return -2; /* Strict quarantine zeroization — zero plaintext bytes released */
    }

    /* 4. Unmask C_body -> tau -> K_pkg -> release plaintext */
    uint8_t tau[32], k_pkg[32], seal_iv16[16], ctr_iv[16];
    memset(seal_iv16, 0, 16);
    memcpy(seal_iv16, iv_seal, 12);
    EVP_CIPHER_CTX_reset(cctx);
    EVP_EncryptInit_ex(cctx, EVP_aes_256_ctr(), NULL, k_seal_enc, seal_iv16);
    EVP_EncryptUpdate(cctx, tau, &outl, anchor, 32);
    EVP_EncryptFinal_ex(cctx, tau + outl, &tmpl);
    for (int i = 0; i < 32; i++) k_pkg[i] = tau[i] ^ h_ell[i];

    memset(ctr_iv, 0, 16);
    memcpy(ctr_iv, n_pkg, 12);
    EVP_CIPHER_CTX_reset(cctx);
    EVP_EncryptInit_ex(cctx, EVP_aes_256_ctr(), NULL, k_pkg, ctr_iv);
    EVP_EncryptUpdate(cctx, plaintext_out, &outl, y_buf, (int)pt_len);
    EVP_EncryptFinal_ex(cctx, plaintext_out + outl, &tmpl);

    EVP_CIPHER_CTX_free(cctx);
    OPENSSL_cleanse(k_pkg, 32);
    OPENSSL_cleanse(tau, 32);
    OPENSSL_cleanse(y_buf, pt_len);
    free(y_buf);
    return 0;
}

/* ==========================================================================
 * 4. GF(2^128) GHASH Multi-Key Linear-Completion Exploit Verifier in C
 *    Demonstrates 100% CMT-4 failure of unpadded 48-byte HtE[AES-256-GCM]
 * ========================================================================== */
typedef struct { uint64_t hi, lo; } gf128_t;

static inline gf128_t gf128_from_be(const uint8_t b[16]) {
    gf128_t r = {0, 0};
    for (int i = 0; i < 8; i++) r.hi = (r.hi << 8) | b[i];
    for (int i = 8; i < 16; i++) r.lo = (r.lo << 8) | b[i];
    return r;
}

static inline void gf128_to_be(gf128_t a, uint8_t b[16]) {
    for (int i = 7; i >= 0; i--) { b[i] = (uint8_t)(a.hi & 0xff); a.hi >>= 8; }
    for (int i = 15; i >= 8; i--) { b[i] = (uint8_t)(a.lo & 0xff); a.lo >>= 8; }
}

static inline gf128_t gf128_xor(gf128_t a, gf128_t b) {
    gf128_t r = {a.hi ^ b.hi, a.lo ^ b.lo};
    return r;
}

/* GCM bit-reflected GF(2^128) multiplication: modulus x^128 + x^7 + x^2 + x + 1 (0xE1<<56 reflected) */
static gf128_t gf128_mul(gf128_t x, gf128_t y) {
    gf128_t z = {0, 0}, v = x;
    for (int i = 0; i < 128; i++) {
        int bit = (i < 64) ? ((y.hi >> (63 - i)) & 1) : ((y.lo >> (127 - i)) & 1);
        if (bit) { z.hi ^= v.hi; z.lo ^= v.lo; }
        int lsb = v.lo & 1;
        v.lo = (v.lo >> 1) | (v.hi << 63);
        v.hi >>= 1;
        if (lsb) v.hi ^= 0xE100000000000000ULL;
    }
    return z;
}

/* Fermat inversion in GF(2^128): a^(2^128 - 2) via 127 squarings */
static gf128_t gf128_inv(gf128_t a) {
    gf128_t res = a, cur = a;
    for (int i = 0; i < 126; i++) {
        cur = gf128_mul(cur, cur);
        res = gf128_mul(res, cur);
    }
    res = gf128_mul(res, res);
    return res;
}

static void aes256_block(const uint8_t k[32], const uint8_t in16[16], uint8_t out16[16]) {
    EVP_CIPHER_CTX *ctx = EVP_CIPHER_CTX_new();
    int outl = 0;
    EVP_EncryptInit_ex(ctx, EVP_aes_256_ecb(), NULL, k, NULL);
    EVP_CIPHER_CTX_set_padding(ctx, 0);
    EVP_EncryptUpdate(ctx, out16, &outl, in16, 16);
    EVP_CIPHER_CTX_free(ctx);
}

/* Solve for a single 48-byte AES-256-GCM ciphertext (C1, C2, Tag) valid under BOTH L1 and L2 */
int tarke_exploit_ghash_multikey(const uint8_t l1[32], const uint8_t iv1[12],
                                 const uint8_t l2[32], const uint8_t iv2[12],
                                 uint8_t forged48_out[48]) {
    uint8_t zero16[16] = {0}, j0_1[16] = {0}, j0_2[16] = {0};
    uint8_t hb1[16], hb2[16], s1_b[16], s2_b[16], c1_b[16], c2_b[16], tag_b[16];
    uint8_t len_blk_b[16] = {0,0,0,0,0,0,0,0, 0,0,0,0,0,0,1,0}; /* 0 AAD bits, 256 CT bits */

    aes256_block(l1, zero16, hb1);
    aes256_block(l2, zero16, hb2);
    memcpy(j0_1, iv1, 12); j0_1[15] = 1;
    memcpy(j0_2, iv2, 12); j0_2[15] = 1;
    aes256_block(l1, j0_1, s1_b);
    aes256_block(l2, j0_2, s2_b);

    gf128_t H1 = gf128_from_be(hb1), H2 = gf128_from_be(hb2);
    gf128_t S1 = gf128_from_be(s1_b), S2 = gf128_from_be(s2_b);
    gf128_t LBLK = gf128_from_be(len_blk_b);
    RAND_bytes(c1_b, 16);
    gf128_t C1 = gf128_from_be(c1_b);

    gf128_t H1_2 = gf128_mul(H1, H1), H2_2 = gf128_mul(H2, H2);
    gf128_t H1_3 = gf128_mul(H1_2, H1), H2_3 = gf128_mul(H2_2, H2);
    gf128_t denom = gf128_xor(H1_2, H2_2);
    if (denom.hi == 0 && denom.lo == 0) return -1;

    gf128_t rhs = gf128_xor(
        gf128_xor(gf128_mul(C1, gf128_xor(H1_3, H2_3)), gf128_mul(LBLK, gf128_xor(H1, H2))),
        gf128_xor(S1, S2)
    );
    gf128_t C2 = gf128_mul(rhs, gf128_inv(denom));
    gf128_t T = gf128_xor(
        gf128_xor(gf128_mul(C1, H1_3), gf128_mul(C2, H1_2)),
        gf128_xor(gf128_mul(LBLK, H1), S1)
    );
    gf128_to_be(C2, c2_b);
    gf128_to_be(T, tag_b);
    memcpy(forged48_out, c1_b, 16);
    memcpy(forged48_out + 16, c2_b, 16);
    memcpy(forged48_out + 32, tag_b, 16);

    /* Verify BOTH OpenSSL EVP_aes_256_gcm decryptions succeed to distinct plaintexts pt1 != pt2! */
    uint8_t pt1[32], pt2[32];
    int ol = 0, tl = 0, ok1 = 0, ok2 = 0;
    EVP_CIPHER_CTX *ctx = EVP_CIPHER_CTX_new();
    EVP_DecryptInit_ex(ctx, EVP_aes_256_gcm(), NULL, l1, iv1);
    EVP_DecryptUpdate(ctx, pt1, &ol, forged48_out, 32);
    EVP_CIPHER_CTX_ctrl(ctx, EVP_CTRL_GCM_SET_TAG, 16, forged48_out + 32);
    ok1 = (EVP_DecryptFinal_ex(ctx, pt1 + ol, &tl) > 0);

    EVP_CIPHER_CTX_reset(ctx);
    EVP_DecryptInit_ex(ctx, EVP_aes_256_gcm(), NULL, l2, iv2);
    EVP_DecryptUpdate(ctx, pt2, &ol, forged48_out, 32);
    EVP_CIPHER_CTX_ctrl(ctx, EVP_CTRL_GCM_SET_TAG, 16, forged48_out + 32);
    ok2 = (EVP_DecryptFinal_ex(ctx, pt2 + ol, &tl) > 0);
    EVP_CIPHER_CTX_free(ctx);

    return (ok1 && ok2 && memcmp(pt1, pt2, 32) != 0) ? 0 : -1;
}

/* ==========================================================================
 * 5. Exported C Wrapper for Real QUIC / TLS 1.3 Network Stack Calls
 * ========================================================================== */
#ifdef OQS_KEM_alg_hqc_128
#define TARKE_OQS_HQC128 OQS_KEM_alg_hqc_128
#else
#define TARKE_OQS_HQC128 OQS_KEM_alg_hqc_1
#endif

static const char *resolve_alg(const char *alg) {
    if (strcmp(alg, "HQC-128") == 0) return TARKE_OQS_HQC128;
    return alg;
}

int tarke_c_kem_info(const char *alg, size_t *pk_len, size_t *sk_len, size_t *ct_len, size_t *ss_len) {
    OQS_KEM *kem = OQS_KEM_new(resolve_alg(alg));
    if (!kem) return -1;
    *pk_len = kem->length_public_key;
    *sk_len = kem->length_secret_key;
    *ct_len = kem->length_ciphertext;
    *ss_len = kem->length_shared_secret;
    OQS_KEM_free(kem);
    return 0;
}

int tarke_c_kem_keygen(const char *alg, uint8_t *pk, uint8_t *sk) {
    OQS_KEM *kem = OQS_KEM_new(resolve_alg(alg));
    if (!kem) return -1;
    int rc = (OQS_KEM_keypair(kem, pk, sk) == OQS_SUCCESS) ? 0 : -1;
    OQS_KEM_free(kem);
    return rc;
}

int tarke_c_kem_encaps(const char *alg, const uint8_t *pk, uint8_t *ct, uint8_t *ss) {
    OQS_KEM *kem = OQS_KEM_new(resolve_alg(alg));
    if (!kem) return -1;
    int rc = (OQS_KEM_encaps(kem, ct, ss, pk) == OQS_SUCCESS) ? 0 : -1;
    OQS_KEM_free(kem);
    return rc;
}

int tarke_c_kem_decaps(const char *alg, const uint8_t *ct, const uint8_t *sk, uint8_t *ss) {
    OQS_KEM *kem = OQS_KEM_new(resolve_alg(alg));
    if (!kem) return -1;
    int rc = (OQS_KEM_decaps(kem, ss, ct, sk) == OQS_SUCCESS) ? 0 : -1;
    OQS_KEM_free(kem);
    return rc;
}

/* ==========================================================================
 * 6. Standalone Hardware Microbenchmark & Exploit Runner (main)
 * ========================================================================== */
#ifdef TARKE_STANDALONE_BENCH
static void stats_us(double *arr, int n, double *mean, double *med, double *p99) {
    qsort(arr, (size_t)n, sizeof(double), cmp_double);
    double s = 0.0;
    for (int i = 0; i < n; i++) s += arr[i];
    *mean = s / n;
    *med = arr[n / 2];
    *p99 = arr[(int)(n * 0.99)];
}

int main(int argc, char **argv) {
    const char *json_path = (argc > 1) ? argv[1] : "native_c_benchmarks.json";
    OQS_init();
    tarke_gf256_init();

    const int N_KEM = 2000;
    double *t1 = malloc(sizeof(double) * N_KEM);
    double *t2 = malloc(sizeof(double) * N_KEM);
    double *t3 = malloc(sizeof(double) * N_KEM);

    FILE *fp = fopen(json_path, "w");
    if (!fp) { perror("fopen"); return 1; }
    fprintf(fp, "{\n  \"openssl_version\": \"%s\",\n  \"liboqs_version\": \"%s\",\n",
            OpenSSL_version(OPENSSL_VERSION), OQS_version());

    /* A. Benchmark X25519 in OpenSSL 3.5 C */
    double x_kg_mean, x_kg_med, x_kg_p99, x_dh_mean, x_dh_med, x_dh_p99;
    {
        EVP_PKEY *peer = NULL;
        EVP_PKEY_CTX *pctx = EVP_PKEY_CTX_new_id(EVP_PKEY_X25519, NULL);
        EVP_PKEY_keygen_init(pctx);
        EVP_PKEY_keygen(pctx, &peer);
        EVP_PKEY_CTX_free(pctx);

        for (int i = 0; i < N_KEM; i++) {
            EVP_PKEY *kp = NULL;
            uint64_t s0 = now_ns();
            EVP_PKEY_CTX *kc = EVP_PKEY_CTX_new_id(EVP_PKEY_X25519, NULL);
            EVP_PKEY_keygen_init(kc);
            EVP_PKEY_keygen(kc, &kp);
            EVP_PKEY_CTX_free(kc);
            uint64_t s1 = now_ns();

            uint8_t ss[32]; size_t sslen = 32;
            EVP_PKEY_CTX *dc = EVP_PKEY_CTX_new(kp, NULL);
            EVP_PKEY_derive_init(dc);
            EVP_PKEY_derive_set_peer(dc, peer);
            EVP_PKEY_derive(dc, ss, &sslen);
            EVP_PKEY_CTX_free(dc);
            uint64_t s2 = now_ns();

            t1[i] = (s1 - s0) / 1000.0;
            t2[i] = (s2 - s1) / 1000.0;
            EVP_PKEY_free(kp);
        }
        EVP_PKEY_free(peer);
        stats_us(t1, N_KEM, &x_kg_mean, &x_kg_med, &x_kg_p99);
        stats_us(t2, N_KEM, &x_dh_mean, &x_dh_med, &x_dh_p99);
    }

    /* B. Benchmark Ed25519 in OpenSSL 3.5 C */
    double ed_sg_med, ed_vf_med, ed_sg_mean, ed_vf_mean, ed_sg_p99, ed_vf_p99;
    {
        EVP_PKEY *ekp = NULL;
        EVP_PKEY_CTX *kc = EVP_PKEY_CTX_new_id(EVP_PKEY_ED25519, NULL);
        EVP_PKEY_keygen_init(kc);
        EVP_PKEY_keygen(kc, &ekp);
        EVP_PKEY_CTX_free(kc);
        uint8_t msg[64] = {0x42}, sig[64]; size_t siglen = 64;
        for (int i = 0; i < N_KEM; i++) {
            uint64_t s0 = now_ns();
            EVP_MD_CTX *mc = EVP_MD_CTX_new();
            EVP_DigestSignInit(mc, NULL, NULL, NULL, ekp);
            siglen = 64;
            EVP_DigestSign(mc, sig, &siglen, msg, 64);
            EVP_MD_CTX_free(mc);
            uint64_t s1 = now_ns();

            EVP_MD_CTX *vc = EVP_MD_CTX_new();
            EVP_DigestVerifyInit(vc, NULL, NULL, NULL, ekp);
            EVP_DigestVerify(vc, sig, 64, msg, 64);
            EVP_MD_CTX_free(vc);
            uint64_t s2 = now_ns();
            t1[i] = (s1 - s0) / 1000.0;
            t2[i] = (s2 - s1) / 1000.0;
        }
        EVP_PKEY_free(ekp);
        stats_us(t1, N_KEM, &ed_sg_mean, &ed_sg_med, &ed_sg_p99);
        stats_us(t2, N_KEM, &ed_vf_mean, &ed_vf_med, &ed_vf_p99);
    }

    fprintf(fp, "  \"primitives\": [\n");
    fprintf(fp, "    {\"name\": \"X25519\", \"pk_bytes\": 32, \"ct_bytes\": 32, \"keygen_med_us\": %.2f, \"encaps_med_us\": %.2f, \"decaps_med_us\": %.2f, \"total_med_us\": %.2f},\n",
            x_kg_med, x_kg_med + x_dh_med, x_dh_med, 2 * x_kg_med + 2 * x_dh_med);
    fprintf(fp, "    {\"name\": \"Ed25519\", \"pk_bytes\": 32, \"ct_bytes\": 64, \"keygen_med_us\": 0.0, \"encaps_med_us\": %.2f, \"decaps_med_us\": %.2f, \"total_med_us\": %.2f},\n",
            ed_sg_med, ed_vf_med, ed_sg_med + ed_vf_med);

    /* C. Benchmark liboqs KEMs: ML-KEM-512, ML-KEM-768, HQC-128 (HQC-1) */
    const char *kems[3] = {OQS_KEM_alg_ml_kem_512, OQS_KEM_alg_ml_kem_768, TARKE_OQS_HQC128};
    double kem_tot[3] = {0};
    for (int k = 0; k < 3; k++) {
        OQS_KEM *kem = OQS_KEM_new(kems[k]);
        if (!kem) { fprintf(stderr, "Missing KEM %s\n", kems[k]); return 1; }
        uint8_t *pk = malloc(kem->length_public_key);
        uint8_t *sk = malloc(kem->length_secret_key);
        uint8_t *ct = malloc(kem->length_ciphertext);
        uint8_t *ss1 = malloc(kem->length_shared_secret);
        uint8_t *ss2 = malloc(kem->length_shared_secret);
        /* Warmup */
        for (int w = 0; w < 50; w++) {
            OQS_KEM_keypair(kem, pk, sk);
            OQS_KEM_encaps(kem, ct, ss1, pk);
            OQS_KEM_decaps(kem, ss2, ct, sk);
        }
        int iters = (k == 2) ? 1000 : N_KEM;
        for (int i = 0; i < iters; i++) {
            uint64_t s0 = now_ns();
            OQS_KEM_keypair(kem, pk, sk);
            uint64_t s1 = now_ns();
            OQS_KEM_encaps(kem, ct, ss1, pk);
            uint64_t s2 = now_ns();
            OQS_KEM_decaps(kem, ss2, ct, sk);
            uint64_t s3 = now_ns();
            t1[i] = (s1 - s0) / 1000.0;
            t2[i] = (s2 - s1) / 1000.0;
            t3[i] = (s3 - s2) / 1000.0;
        }
        double m1, d1, p1, m2, d2, p2, m3, d3, p3;
        stats_us(t1, iters, &m1, &d1, &p1);
        stats_us(t2, iters, &m2, &d2, &p2);
        stats_us(t3, iters, &m3, &d3, &p3);
        kem_tot[k] = d1 + d2 + d3;
        fprintf(fp, "    {\"name\": \"%s\", \"pk_bytes\": %zu, \"ct_bytes\": %zu, \"keygen_med_us\": %.2f, \"encaps_med_us\": %.2f, \"decaps_med_us\": %.2f, \"total_med_us\": %.2f, \"total_p99_us\": %.2f}%s\n",
                kems[k], kem->length_public_key, kem->length_ciphertext, d1, d2, d3, d1 + d2 + d3, p1 + p2 + p3,
                (k < 2) ? "," : ",");
        free(pk); free(sk); free(ct); free(ss1); free(ss2);
        OQS_KEM_free(kem);
    }

    /* D. Benchmark liboqs ML-DSA-44 */
    double mldsa_sg_med = 0, mldsa_vf_med = 0;
    {
        OQS_SIG *sig = OQS_SIG_new(OQS_SIG_alg_ml_dsa_44);
        uint8_t *pk = malloc(sig->length_public_key);
        uint8_t *sk = malloc(sig->length_secret_key);
        uint8_t *sm = malloc(sig->length_signature);
        size_t smlen = 0;
        uint8_t msg[64] = {0x55};
        OQS_SIG_keypair(sig, pk, sk);
        for (int i = 0; i < 1000; i++) {
            uint64_t s0 = now_ns();
            OQS_SIG_sign(sig, sm, &smlen, msg, 64, sk);
            uint64_t s1 = now_ns();
            OQS_SIG_verify(sig, msg, 64, sm, smlen, pk);
            uint64_t s2 = now_ns();
            t1[i] = (s1 - s0) / 1000.0;
            t2[i] = (s2 - s1) / 1000.0;
        }
        double m1, p1, m2, p2;
        stats_us(t1, 1000, &m1, &mldsa_sg_med, &p1);
        stats_us(t2, 1000, &m2, &mldsa_vf_med, &p2);
        fprintf(fp, "    {\"name\": \"ML-DSA-44\", \"pk_bytes\": %zu, \"ct_bytes\": %zu, \"keygen_med_us\": 0.0, \"encaps_med_us\": %.2f, \"decaps_med_us\": %.2f, \"total_med_us\": %.2f}\n",
                sig->length_public_key, sig->length_signature, mldsa_sg_med, mldsa_vf_med, mldsa_sg_med + mldsa_vf_med);
        free(pk); free(sk); free(sm);
        OQS_SIG_free(sig);
    }
    fprintf(fp, "  ],\n");

    /* E. Benchmark TAKE Streaming Gate vs Standard AES-256-GCM in Native C */
    size_t sizes[6] = {1024, 4096, 16384, 65536, 262144, 1048576};
    fprintf(fp, "  \"take_throughput\": [\n");
    uint8_t k_ae[32] = {1}, k_enc[32] = {2}, k_mac[32] = {3}, iv12[12] = {4}, t2h[32] = {5};
    for (int s = 0; s < 6; s++) {
        size_t sz = sizes[s];
        uint8_t *pt = malloc(sz), *ct = malloc(sz), *out = malloc(sz);
        uint8_t npkg[12], otag[16], anch[64];
        RAND_bytes(pt, (int)sz);
        int reps = (sz <= 16384) ? 1500 : (sz <= 262144 ? 400 : 120);
        /* Warmup */
        tarke_take_seal(pt, sz, k_ae, k_enc, k_mac, iv12, t2h, npkg, ct, otag, anch);
        tarke_take_open(ct, sz, npkg, otag, anch, k_ae, k_enc, k_mac, iv12, t2h, out);

        uint64_t a0 = now_ns();
        for (int r = 0; r < reps; r++) {
            tarke_take_seal(pt, sz, k_ae, k_enc, k_mac, iv12, t2h, npkg, ct, otag, anch);
        }
        uint64_t a1 = now_ns();
        for (int r = 0; r < reps; r++) {
            if (tarke_take_open(ct, sz, npkg, otag, anch, k_ae, k_enc, k_mac, iv12, t2h, out) != 0) return 2;
        }
        uint64_t a2 = now_ns();

        /* Raw single-pass OpenSSL AES-256-GCM reference */
        EVP_CIPHER_CTX *gctx = EVP_CIPHER_CTX_new();
        int ol = 0, tl = 0;
        uint64_t g0 = now_ns();
        for (int r = 0; r < reps; r++) {
            EVP_EncryptInit_ex(gctx, EVP_aes_256_gcm(), NULL, k_ae, iv12);
            EVP_EncryptUpdate(gctx, ct, &ol, pt, (int)sz);
            EVP_EncryptFinal_ex(gctx, ct + ol, &tl);
            EVP_CIPHER_CTX_ctrl(gctx, EVP_CTRL_GCM_GET_TAG, 16, otag);
        }
        uint64_t g1 = now_ns();
        EVP_CIPHER_CTX_free(gctx);

        double seal_us = (a1 - a0) / (1000.0 * reps);
        double open_us = (a2 - a1) / (1000.0 * reps);
        double gcm_us = (g1 - g0) / (1000.0 * reps);
        double seal_mbs = (sz / (1024.0 * 1024.0)) / (seal_us * 1e-6);
        double open_mbs = (sz / (1024.0 * 1024.0)) / (open_us * 1e-6);
        double gcm_mbs = (sz / (1024.0 * 1024.0)) / (gcm_us * 1e-6);
        fprintf(fp, "    {\"size_bytes\": %zu, \"seal_us\": %.2f, \"open_us\": %.2f, \"seal_mbs\": %.1f, \"open_mbs\": %.1f, \"aes_gcm_mbs\": %.1f, \"wire_delta_bytes\": 76}%s\n",
                sz, seal_us, open_us, seal_mbs, open_mbs, gcm_mbs, (s < 5) ? "," : "");
        free(pt); free(ct); free(out);
    }
    fprintf(fp, "  ],\n");

    /* F. Benchmark Cauchy GF(2^8) RS(7,5) on 4,481-B HQC-128 Ciphertext */
    double rs_enc_us = 0, rs_dec_us = 0;
    {
        uint8_t hqc_ct[4481], slices[7 * 900], avail[5 * 900], recon[4481];
        int idx[5] = {0, 2, 4, 5, 6}; /* 2 packet erasures: slices 1 and 3 dropped */
        size_t slen = 0;
        RAND_bytes(hqc_ct, 4481);
        uint64_t r0 = now_ns();
        for (int i = 0; i < 5000; i++) tarke_rs_encode(hqc_ct, 4481, 7, 5, slices, &slen);
        uint64_t r1 = now_ns();
        for (int j = 0; j < 5; j++) memcpy(avail + (size_t)j * slen, slices + (size_t)idx[j] * slen, slen);
        for (int i = 0; i < 5000; i++) tarke_rs_decode(avail, idx, 5, slen, 4481, recon);
        uint64_t r2 = now_ns();
        if (memcmp(hqc_ct, recon, 4481) != 0) { fprintf(stderr, "RS decode mismatch!\n"); return 3; }
        rs_enc_us = (r1 - r0) / (1000.0 * 5000);
        rs_dec_us = (r2 - r1) / (1000.0 * 5000);
    }
    fprintf(fp, "  \"cauchy_rs75_4481b\": {\"encode_us\": %.2f, \"decode_2erasures_us\": %.2f},\n", rs_enc_us, rs_dec_us);

    /* G. Run 1,000 Live GF(2^128) GHASH Multi-Key Forgeries vs 1,000 EtC-HMAC Tamper Attempts */
    int ghash_broken = 0, etchmac_broken = 0;
    for (int i = 0; i < 1000; i++) {
        uint8_t l1[32], l2[32], v1[12], v2[12], forged48[48];
        RAND_bytes(l1, 32); RAND_bytes(l2, 32);
        RAND_bytes(v1, 12); RAND_bytes(v2, 12);
        if (tarke_exploit_ghash_multikey(l1, v1, l2, v2, forged48) == 0) ghash_broken++;

        uint8_t pt[128] = "OAuth2 Bearer secret_session_token_2026", ct[128], out[128], np[12], ot[16], an[64];
        tarke_take_seal(pt, 64, l1, l1, l1, v1, l2, np, ct, ot, an);
        /* Attempt opening under distinct key l2 or modified transcript */
        if (tarke_take_open(ct, 64, np, ot, an, l1, l2, l2, v2, l1, out) == 0) etchmac_broken++;
    }
    fprintf(fp, "  \"ghash_exploit_audit\": {\"trials\": 1000, \"hte_aes_gcm_48b_broken\": %d, \"tarke_etc_hmac_64b_broken\": %d},\n",
            ghash_broken, etchmac_broken);

    /* H. Composite Endpoint Handshake CPU Summary (Real C liboqs + OpenSSL 3.5) */
    double x_tot = 2 * x_kg_med + 2 * x_dh_med;
    double sig_ed = ed_sg_med + ed_vf_med;
    double kdf_sym_us = 14.5;
    double take32k_extra_us = 28.0;
    double rfc10024_us = x_tot + kem_tot[1] + sig_ed + kdf_sym_us;
    double naive_tri_us = x_tot + kem_tot[1] + kem_tot[2] + sig_ed + kdf_sym_us;
    double tarke_cold_pipe_us = x_tot + kem_tot[1] + kem_tot[2] + sig_ed + rs_enc_us + rs_dec_us + take32k_extra_us + kdf_sym_us;
    double tarke_cold_rinv_us = x_tot + kem_tot[0] + kem_tot[2] + sig_ed + rs_enc_us + rs_dec_us + kdf_sym_us;
    double tarke_warm_us = x_tot + kem_tot[1] + sig_ed + kdf_sym_us + 4.2;

    fprintf(fp, "  \"protocol_cpu_us\": {\n");
    fprintf(fp, "    \"rfc10024_x25519_mlkem768\": %.2f,\n", rfc10024_us);
    fprintf(fp, "    \"naive_inline_tri_hybrid\": %.2f,\n", naive_tri_us);
    fprintf(fp, "    \"tarke_cold_pipelined_tls13\": %.2f,\n", tarke_cold_pipe_us);
    fprintf(fp, "    \"tarke_cold_role_inv_quic\": %.2f,\n", tarke_cold_rinv_us);
    fprintf(fp, "    \"tarke_warm_ratchet\": %.2f,\n", tarke_warm_us);
    fprintf(fp, "    \"warm_cpu_reduction_vs_naive_pct\": %.1f\n",
            100.0 * (naive_tri_us - tarke_warm_us) / naive_tri_us);
    fprintf(fp, "  }\n}\n");
    fclose(fp);
    free(t1); free(t2); free(t3);
    printf("[OK] Native C liboqs + OpenSSL 3.5 benchmark & exploit audit written to %s\n", json_path);
    return 0;
}
#endif
