// M1 check: every tensor read back through the loader's offsets matches the source GGUF byte for
// byte. The manifest holds the SHA-256 of each tensor's GGUF bytes (computed while repacking);
// this test hashes what the engine actually reads: backbone tensors from the mapping, experts
// from the computed blob offsets (layer base + expert * blob size + part offset), n-gram rows from
// their pages.
//
//   build/test_loader PACKED_DIR
#include "../src/common.h"
#include "../src/cpu.h"
#include "../src/json.h"
#include "../src/model.h"
#include "../src/platform.h"

// ---------------------------------------------------------------- SHA-256 (FIPS 180-4)
typedef struct { uint32_t h[8]; uint8_t buf[64]; uint64_t len; int n; } sha256;
static const uint32_t K256[64] = {
    0x428a2f98, 0x71374491, 0xb5c0fbcf, 0xe9b5dba5, 0x3956c25b, 0x59f111f1, 0x923f82a4, 0xab1c5ed5, 0xd807aa98, 0x12835b01, 0x243185be,
    0x550c7dc3, 0x72be5d74, 0x80deb1fe, 0x9bdc06a7, 0xc19bf174, 0xe49b69c1, 0xefbe4786, 0x0fc19dc6, 0x240ca1cc, 0x2de92c6f, 0x4a7484aa,
    0x5cb0a9dc, 0x76f988da, 0x983e5152, 0xa831c66d, 0xb00327c8, 0xbf597fc7, 0xc6e00bf3, 0xd5a79147, 0x06ca6351, 0x14292967, 0x27b70a85,
    0x2e1b2138, 0x4d2c6dfc, 0x53380d13, 0x650a7354, 0x766a0abb, 0x81c2c92e, 0x92722c85, 0xa2bfe8a1, 0xa81a664b, 0xc24b8b70, 0xc76c51a3,
    0xd192e819, 0xd6990624, 0xf40e3585, 0x106aa070, 0x19a4c116, 0x1e376c08, 0x2748774c, 0x34b0bcb5, 0x391c0cb3, 0x4ed8aa4a, 0x5b9cca4f,
    0x682e6ff3, 0x748f82ee, 0x78a5636f, 0x84c87814, 0x8cc70208, 0x90befffa, 0xa4506ceb, 0xbef9a3f7, 0xc67178f2 };
#define ROR(x, n) (((x) >> (n)) | ((x) << (32 - (n))))
static void sha_block(sha256 *s, const uint8_t *p) {
    uint32_t w[64], a[8];
    for (int i = 0; i < 16; i++) w[i] = (uint32_t) p[4 * i] << 24 | (uint32_t) p[4 * i + 1] << 16 | (uint32_t) p[4 * i + 2] << 8 | p[4 * i + 3];
    for (int i = 16; i < 64; i++) {
        const uint32_t s0 = ROR(w[i - 15], 7) ^ ROR(w[i - 15], 18) ^ (w[i - 15] >> 3);
        const uint32_t s1 = ROR(w[i - 2], 17) ^ ROR(w[i - 2], 19) ^ (w[i - 2] >> 10);
        w[i] = w[i - 16] + s0 + w[i - 7] + s1;
    }
    memcpy(a, s->h, sizeof a);
    for (int i = 0; i < 64; i++) {
        const uint32_t S1 = ROR(a[4], 6) ^ ROR(a[4], 11) ^ ROR(a[4], 25), ch = (a[4] & a[5]) ^ (~a[4] & a[6]);
        const uint32_t t1 = a[7] + S1 + ch + K256[i] + w[i];
        const uint32_t S0 = ROR(a[0], 2) ^ ROR(a[0], 13) ^ ROR(a[0], 22), mj = (a[0] & a[1]) ^ (a[0] & a[2]) ^ (a[1] & a[2]);
        memmove(a + 1, a, 7 * sizeof(uint32_t));
        a[4] += t1;
        a[0] = t1 + S0 + mj;
    }
    for (int i = 0; i < 8; i++) s->h[i] += a[i];
}
static void sha_init(sha256 *s) {
    static const uint32_t h0[8] = { 0x6a09e667, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a, 0x510e527f, 0x9b05688c, 0x1f83d9ab, 0x5be0cd19 };
    memcpy(s->h, h0, sizeof h0);
    s->len = 0; s->n = 0;
}
static void sha_update(sha256 *s, const uint8_t *p, size_t n) {
    s->len += n;
    while (n) {
        if (s->n == 0 && n >= 64) { sha_block(s, p); p += 64; n -= 64; continue; }
        const size_t k = QW_MIN((size_t) (64 - s->n), n);
        memcpy(s->buf + s->n, p, k);
        s->n += (int) k; p += k; n -= k;
        if (s->n == 64) { sha_block(s, s->buf); s->n = 0; }
    }
}
static void sha_hex(sha256 *s, char out[65]) {
    const uint64_t bits = s->len * 8;
    uint8_t pad = 0x80;
    sha_update(s, &pad, 1);
    pad = 0;
    while (s->n != 56) sha_update(s, &pad, 1);
    uint8_t L[8];
    for (int i = 0; i < 8; i++) L[i] = (uint8_t) (bits >> (56 - 8 * i));
    sha_update(s, L, 8);
    for (int i = 0; i < 8; i++) sprintf(out + 8 * i, "%08x", s->h[i]);
}

static int check(const char *what, sha256 *s, const char *want, int *fails) {
    char got[65];
    sha_hex(s, got);
    if (!want || strcmp(got, want)) { printf("MISMATCH %s\n  got  %s\n  want %s\n", what, got, want ? want : "(none)"); (*fails)++; return 0; }
    return 1;
}

int main(int argc, char **argv) {
    if (argc < 2) { fprintf(stderr, "usage: test_loader PACKED_DIR\n"); return 1; }
    sha256 s;
    char got[65];
    sha_init(&s); sha_update(&s, (const uint8_t *) "abc", 3); sha_hex(&s, got);
    if (strcmp(got, "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad")) QW_DIE("sha256 self-test failed");

    qw_cpu_check_or_die();
    qw_cpu_init_kernels(0);
    qw_model m;
    if (qw_model_load(&m, argv[1])) return 1;
    int fails = 0, n_t = 0;
    double t0 = qw_time();

    // backbone tensors, through the mapping
    const json *ts = json_get(m.manifest, "tensors");
    for (int i = 0; i < json_len(ts); i++) {
        const json *t = json_at(ts, i);
        sha_init(&s);
        sha_update(&s, m.backbone + json_int(json_get(t, "offset"), 0), (size_t) json_int(json_get(t, "size"), 0));
        check(json_str(json_get(t, "name"), "?"), &s, json_str(json_get(t, "sha256"), NULL), &fails);
        n_t++;
    }
    printf("backbone: %d tensors checked\n", n_t);

    // experts: blob offsets are computed, never looked up
    char path[1200];
    snprintf(path, sizeof path, "%s/experts.bin", argv[1]);
    FILE *f = fopen(path, "rb");
    if (!f) QW_DIE("cannot open %s", path);
    const json *xl = json_get(json_get(m.manifest, "experts"), "layers");
    uint8_t *buf = malloc(4u << 20);
    for (int il = 0; il < m.hp.n_layer_all; il++) {
        const qw_layer *L = &m.layers[il];
        const json *lj = json_at(xl, il);
        const qw_expert_part *parts[3] = { &L->ex_gate, &L->ex_up, &L->ex_down };
        const char *names[3] = { "gate", "up", "down" };
        for (int p = 0; p < 3; p++) {
            sha_init(&s);
            for (int e = 0; e < m.hp.n_expert; e++) {
                const int64_t off = L->ex_offset + (int64_t) e * (int64_t) L->ex_blob + (int64_t) parts[p]->offset;
                if (fseeko(f, off, SEEK_SET) || fread(buf, 1, parts[p]->size, f) != parts[p]->size) QW_DIE("read failed");
                sha_update(&s, buf, parts[p]->size);
            }
            char what[64];
            snprintf(what, sizeof what, "blk.%d.ffn_%s_exps", il, names[p]);
            check(what, &s, json_str(json_get(json_get(lj, names[p]), "sha256"), NULL), &fails);
        }
        fprintf(stderr, "\rexperts layer %d/%d", il + 1, m.hp.n_layer_all);
    }
    fclose(f);
    fprintf(stderr, "\n");

    // n-gram rows, page by page
    const json *ng = json_get(m.manifest, "ngram");
    const int64_t rows = json_int(json_get(ng, "rows"), 0), rs = json_int(json_get(ng, "row_size"), 0), per = json_int(json_get(ng, "rows_per_page"), 0);
    snprintf(path, sizeof path, "%s/ngram.bin", argv[1]);
    f = fopen(path, "rb");
    if (!f) QW_DIE("cannot open %s", path);
    sha_init(&s);
    const int64_t pages_per_read = (4 << 20) / 4096;
    for (int64_t r = 0; r < rows;) {
        const int64_t page = r / per;
        const int64_t np = QW_MIN(pages_per_read, (rows - r + per - 1) / per);
        if (fseeko(f, page * 4096, SEEK_SET) || fread(buf, 1, (size_t) np * 4096, f) != (size_t) np * 4096) QW_DIE("ngram read failed");
        for (int64_t pg = 0; pg < np; pg++) {
            const int64_t k = QW_MIN(per, rows - r);
            sha_update(&s, buf + pg * 4096, (size_t) (k * rs));
            r += k;
        }
    }
    fclose(f);
    check("per_layer_token_embd", &s, json_str(json_get(ng, "sha256"), NULL), &fails);
    free(buf);
    printf("checked %d backbone tensors, %d expert tensors and the n-gram table in %.0fs: %s\n", n_t, 3 * m.hp.n_layer_all,
           qw_time() - t0, fails ? "FAIL" : "all match the GGUF");
    return fails ? 1 : 0;
}
