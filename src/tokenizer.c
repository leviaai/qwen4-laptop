// Qwen4 tokenizer: GPT-2 byte-level BPE, the qwen3.5/qwen4 pre-tokenizer (ported from llama.cpp's
// unicode_regex_split_custom_qwen35, MIT) and llama.cpp's "ignore_merges" rule for this vocab.
#include "tokenizer.h"
#include "common.h"
#include "unicode_data.h"

enum { F_NUMBER = 0x2, F_LETTER = 0x4, F_MARK = 0x10, F_WHITESPACE = 0x100 };
enum { TT_NORMAL = 1, TT_CONTROL = 3, TT_USER = 4, TT_UNUSED = 5, TT_BYTE = 6 };

typedef struct { uint32_t hash; int32_t id; } hslot;

struct qw_tokenizer {
    int n;
    char **text;           // byte-level token text
    int *len;
    int *type;
    hslot *tok_map;        // token text -> id
    uint32_t tok_mask;
    // merges: pair (a, b) of token texts -> rank, keyed by "a b"
    hslot *merge_map;
    uint32_t merge_mask;
    char **merge_text;
    int n_merges;
    int32_t *special;      // control tokens, longest first
    int n_special;
    uint32_t byte_cpt[256];       // byte -> unicode codepoint (GPT-2 byte encoder)
    int16_t cpt_byte[512];        // codepoint (< 512) -> byte, -1 if none
};

// ---------------------------------------------------------------- hashing

static uint32_t fnv(const char *s, int n) {
    uint32_t h = 2166136261u;
    for (int i = 0; i < n; i++) { h ^= (uint8_t) s[i]; h *= 16777619u; }
    return h ? h : 1;
}

static void map_put(hslot *m, uint32_t mask, const char *s, int n, int32_t id) {
    uint32_t h = fnv(s, n);
    for (uint32_t i = h & mask;; i = (i + 1) & mask)
        if (!m[i].hash) { m[i].hash = h; m[i].id = id; return; }
}

static int32_t tok_lookup(const qw_tokenizer *t, const char *s, int n) {
    uint32_t h = fnv(s, n);
    for (uint32_t i = h & t->tok_mask; t->tok_map[i].hash; i = (i + 1) & t->tok_mask) {
        const hslot *e = &t->tok_map[i];
        if (e->hash == h && t->len[e->id] == n && !memcmp(t->text[e->id], s, (size_t) n)) return e->id;
    }
    return -1;
}

static int merge_rank(const qw_tokenizer *t, const char *a, int na, const char *b, int nb) {
    char buf[512];
    if (na + nb + 1 > (int) sizeof buf) return -1;
    memcpy(buf, a, (size_t) na); buf[na] = ' '; memcpy(buf + na + 1, b, (size_t) nb);
    const int n = na + nb + 1;
    uint32_t h = fnv(buf, n);
    for (uint32_t i = h & t->merge_mask; t->merge_map[i].hash; i = (i + 1) & t->merge_mask) {
        const hslot *e = &t->merge_map[i];
        if (e->hash == h && !strncmp(t->merge_text[e->id], buf, (size_t) n) && t->merge_text[e->id][n] == 0) return e->id;
    }
    return -1;
}

// ---------------------------------------------------------------- unicode

static uint32_t cpt_flags(uint32_t c) {
    // binary search the range table
    int lo = 0, hi = (int) (sizeof qw_uni_ranges / sizeof qw_uni_ranges[0]) - 1;
    while (lo < hi) {
        int mid = (lo + hi + 1) / 2;
        if (qw_uni_ranges[mid][0] <= c) lo = mid; else hi = mid - 1;
    }
    uint32_t f = qw_uni_ranges[lo][1];
    for (size_t i = 0; i < sizeof qw_uni_whitespace / sizeof qw_uni_whitespace[0]; i++)
        if (qw_uni_whitespace[i] == c) { f |= F_WHITESPACE; break; }
    return f;
}

// decode UTF-8 into codepoints; invalid bytes map to themselves as llama.cpp does (U+FFFD-free)
static int utf8_decode(const char *s, int n, uint32_t *out, int *byte_off) {
    int k = 0;
    for (int i = 0; i < n;) {
        const uint8_t c = (uint8_t) s[i];
        uint32_t cp; int len;
        if (c < 0x80) { cp = c; len = 1; }
        else if ((c >> 5) == 6 && i + 1 < n) { cp = ((c & 0x1Fu) << 6) | (s[i + 1] & 0x3F); len = 2; }
        else if ((c >> 4) == 14 && i + 2 < n) { cp = ((c & 0x0Fu) << 12) | ((s[i + 1] & 0x3Fu) << 6) | (s[i + 2] & 0x3F); len = 3; }
        else if ((c >> 3) == 30 && i + 3 < n) { cp = ((c & 0x07u) << 18) | ((s[i + 1] & 0x3Fu) << 12) | ((s[i + 2] & 0x3Fu) << 6) | (s[i + 3] & 0x3F); len = 4; }
        else { cp = 0xFFFD; len = 1; }
        byte_off[k] = i;
        out[k++] = cp;
        i += len;
    }
    byte_off[k] = n;
    return k;
}

static int utf8_encode(uint32_t cp, char *o) {
    if (cp < 0x80) { o[0] = (char) cp; return 1; }
    if (cp < 0x800) { o[0] = (char) (0xC0 | (cp >> 6)); o[1] = (char) (0x80 | (cp & 63)); return 2; }
    if (cp < 0x10000) { o[0] = (char) (0xE0 | (cp >> 12)); o[1] = (char) (0x80 | ((cp >> 6) & 63)); o[2] = (char) (0x80 | (cp & 63)); return 3; }
    o[0] = (char) (0xF0 | (cp >> 18)); o[1] = (char) (0x80 | ((cp >> 12) & 63)); o[2] = (char) (0x80 | ((cp >> 6) & 63)); o[3] = (char) (0x80 | (cp & 63));
    return 4;
}

static uint32_t ascii_lower(uint32_t c) { return c >= 'A' && c <= 'Z' ? c + 32 : c; }

static inline uint32_t cpt_at(const uint32_t *cp, int n, int p) { return p < n ? cp[p] : 0xFFFFFFFFu; }
static inline uint32_t flags_at(const uint32_t *cp, int n, int p) { return p < n ? cpt_flags(cp[p]) : 0u; }

// qwen35 pre-tokenizer: writes word end offsets (in codepoints) into ends; returns their count
static int pretokenize(const uint32_t *cp, int n, int *ends) {
    int ne = 0, prev_end = 0;
    // functions, not macros: the arguments include ++pos
#define CPT(p) cpt_at(cp, n, (p))
#define FLAGS(p) flags_at(cp, n, (p))
#define ADD(e) do { const int _e = (e); if (_e > prev_end) ends[ne++] = _e; prev_end = _e; } while (0)
    for (int pos = 0; pos < n;) {
        const uint32_t c = cp[pos];
        const uint32_t fl = cpt_flags(c);
        // (?i:'s|'t|'re|'ve|'m|'ll|'d)
        if (c == '\'' && pos + 1 < n) {
            const uint32_t c1 = ascii_lower(CPT(pos + 1));
            if (c1 == 's' || c1 == 't' || c1 == 'm' || c1 == 'd') { ADD(pos + 2); pos += 2; continue; }
            if (pos + 2 < n) {
                const uint32_t c2 = ascii_lower(CPT(pos + 2));
                if ((c1 == 'r' && c2 == 'e') || (c1 == 'v' && c2 == 'e') || (c1 == 'l' && c2 == 'l')) { ADD(pos + 3); pos += 3; continue; }
            }
        }
        // [^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+
        if (!(c == '\r' || c == '\n' || (fl & F_NUMBER))) {
            const uint32_t f1 = FLAGS(pos + 1);
            if ((fl & (F_LETTER | F_MARK)) || (f1 & (F_LETTER | F_MARK))) {
                pos++;
                while (FLAGS(pos) & (F_LETTER | F_MARK)) pos++;
                ADD(pos);
                continue;
            }
        }
        // \p{N}
        if (fl & F_NUMBER) { pos++; ADD(pos); continue; }
        // <space>?[^\s\p{L}\p{M}\p{N}]+[\r\n]*
        uint32_t f2 = c == ' ' ? FLAGS(pos + 1) : fl;
        if (!(f2 & (F_WHITESPACE | F_LETTER | F_MARK | F_NUMBER)) && fl) {
            pos += c == ' ';
            while (!(f2 & (F_WHITESPACE | F_LETTER | F_MARK | F_NUMBER)) && f2) f2 = FLAGS(++pos);
            uint32_t c2 = CPT(pos);
            while (c2 == '\r' || c2 == '\n') c2 = CPT(++pos);
            ADD(pos);
            continue;
        }
        int nws = 0, last_rn = 0;
        while (FLAGS(pos + nws) & F_WHITESPACE) {
            const uint32_t c2 = CPT(pos + nws);
            if (c2 == '\r' || c2 == '\n') last_rn = pos + nws + 1;
            nws++;
        }
        // \s*[\r\n]+
        if (last_rn > 0) { pos = last_rn; ADD(pos); continue; }
        // \s+(?!\S)
        if (nws > 1 && CPT(pos + nws) != 0xFFFFFFFFu) { pos += nws - 1; ADD(pos); continue; }
        // \s+
        if (nws > 0) { pos += nws; ADD(pos); continue; }
        pos++;
        ADD(pos);
    }
#undef CPT
#undef FLAGS
#undef ADD
    return ne;
}

// ---------------------------------------------------------------- loading

static int read_u32(FILE *f, uint32_t *v) { return fread(v, 4, 1, f) == 1; }

qw_tokenizer *qw_tokenizer_load(const char *path) {
    FILE *f = fopen(path, "rb");
    if (!f) return NULL;
    char magic[4];
    uint32_t ver, n;
    if (fread(magic, 1, 4, f) != 4 || memcmp(magic, "QTOK", 4) || !read_u32(f, &ver) || ver != 1 || !read_u32(f, &n)) { fclose(f); return NULL; }
    qw_tokenizer *t = calloc(1, sizeof *t);
    t->n = (int) n;
    t->text = calloc(n, sizeof(char *));
    t->len = calloc(n, sizeof(int));
    t->type = calloc(n, sizeof(int));
    uint32_t cap = 1;
    while (cap < n * 2) cap <<= 1;
    t->tok_map = calloc(cap, sizeof(hslot));
    t->tok_mask = cap - 1;
    for (uint32_t i = 0; i < n; i++) {
        uint32_t l;
        int32_t ty;
        if (!read_u32(f, &l)) goto bad;
        t->text[i] = malloc(l + 1);
        if (fread(t->text[i], 1, l, f) != l || fread(&ty, 4, 1, f) != 1) goto bad;
        t->text[i][l] = 0;
        t->len[i] = (int) l;
        t->type[i] = ty;
        map_put(t->tok_map, t->tok_mask, t->text[i], (int) l, (int32_t) i);
    }
    uint32_t nm;
    if (!read_u32(f, &nm)) goto bad;
    t->n_merges = (int) nm;
    t->merge_text = calloc(nm, sizeof(char *));
    cap = 1;
    while (cap < nm * 2) cap <<= 1;
    t->merge_map = calloc(cap, sizeof(hslot));
    t->merge_mask = cap - 1;
    for (uint32_t i = 0; i < nm; i++) {
        uint32_t l;
        if (!read_u32(f, &l)) goto bad;
        t->merge_text[i] = malloc(l + 1);
        if (fread(t->merge_text[i], 1, l, f) != l) goto bad;
        t->merge_text[i][l] = 0;
        map_put(t->merge_map, t->merge_mask, t->merge_text[i], (int) l, (int32_t) i);
    }
    fclose(f);
    // control tokens, longest first, for special-token splitting
    t->special = malloc(sizeof(int32_t) * n);
    for (uint32_t i = 0; i < n; i++) if (t->type[i] == TT_CONTROL || t->type[i] == TT_USER) t->special[t->n_special++] = (int32_t) i;
    for (int i = 1; i < t->n_special; i++)
        for (int j = i; j > 0 && t->len[t->special[j]] > t->len[t->special[j - 1]]; j--) {
            int32_t x = t->special[j]; t->special[j] = t->special[j - 1]; t->special[j - 1] = x;
        }
    // GPT-2 byte encoder
    int k = 0;
    for (int b = 0; b < 512; b++) t->cpt_byte[b] = -1;
    for (int b = 0; b < 256; b++) {
        if ((b >= 33 && b <= 126) || (b >= 161 && b <= 172) || (b >= 174 && b <= 255)) t->byte_cpt[b] = (uint32_t) b;
        else t->byte_cpt[b] = (uint32_t) (256 + k++);
        t->cpt_byte[t->byte_cpt[b]] = (int16_t) b;
    }
    return t;
bad:
    fclose(f);
    qw_tokenizer_free(t);
    return NULL;
}

void qw_tokenizer_free(qw_tokenizer *t) {
    if (!t) return;
    for (int i = 0; i < t->n; i++) free(t->text[i]);
    for (int i = 0; i < t->n_merges; i++) free(t->merge_text[i]);
    free(t->text); free(t->len); free(t->type); free(t->tok_map); free(t->merge_map); free(t->merge_text); free(t->special);
    free(t);
}

int qw_tokenizer_n_vocab(const qw_tokenizer *t) { return t->n; }
int qw_token_is_special(const qw_tokenizer *t, int32_t tok) { return tok >= 0 && tok < t->n && t->type[tok] != TT_NORMAL; }
int32_t qw_token_id(const qw_tokenizer *t, const char *s) { return tok_lookup(t, s, (int) strlen(s)); }

// ---------------------------------------------------------------- BPE

typedef struct { int start, len, prev, next; } sym;

// BPE one pre-token word given in byte-level form; appends ids
static int bpe_word(const qw_tokenizer *t, const char *w, int wn, int32_t *out, int n_out, int max_out) {
    int32_t id = tok_lookup(t, w, wn);
    if (id >= 0) {   // ignore_merges: a whole word in the vocab is one token
        if (n_out >= max_out) return -1;
        out[n_out++] = id;
        return n_out;
    }
    // symbols = UTF-8 characters of the byte-level word
    sym s_local[256];
    sym *s = wn <= 256 ? s_local : malloc(sizeof(sym) * (size_t) wn);
    int ns = 0;
    for (int i = 0; i < wn;) {
        int l = 1;
        const uint8_t c = (uint8_t) w[i];
        if (c >= 0xF0) l = 4; else if (c >= 0xE0) l = 3; else if (c >= 0xC0) l = 2;
        if (i + l > wn) l = wn - i;
        s[ns].start = i; s[ns].len = l; s[ns].prev = ns - 1; s[ns].next = ns + 1;
        ns++;
        i += l;
    }
    if (ns) s[ns - 1].next = -1;
    // repeatedly merge the adjacent pair with the lowest rank (leftmost on ties)
    for (;;) {
        int best = -1, best_rank = 0x7fffffff;
        for (int i = 0; i != -1 && i < ns; i = s[i].next) {
            if (s[i].len == 0) continue;
            const int j = s[i].next;
            if (j < 0) break;
            const int r = merge_rank(t, w + s[i].start, s[i].len, w + s[j].start, s[j].len);
            if (r >= 0 && r < best_rank) { best_rank = r; best = i; }
        }
        if (best < 0) break;
        const int j = s[best].next;
        s[best].len += s[j].len;
        s[best].next = s[j].next;
        if (s[j].next >= 0) s[s[j].next].prev = best;
        s[j].len = 0;
    }
    for (int i = 0; i != -1 && i < ns; i = s[i].next) {
        if (!s[i].len) continue;
        id = tok_lookup(t, w + s[i].start, s[i].len);
        if (id >= 0) {
            if (n_out >= max_out) { n_out = -1; break; }
            out[n_out++] = id;
        } else {
            // byte fallback: each UTF-8 char of the symbol by itself
            for (int k = 0; k < s[i].len;) {
                int l = 1;
                const uint8_t c = (uint8_t) w[s[i].start + k];
                if (c >= 0xF0) l = 4; else if (c >= 0xE0) l = 3; else if (c >= 0xC0) l = 2;
                id = tok_lookup(t, w + s[i].start + k, l);
                if (id >= 0) { if (n_out >= max_out) { n_out = -1; break; } out[n_out++] = id; }
                k += l;
            }
            if (n_out < 0) break;
        }
    }
    if (s != s_local) free(s);
    return n_out;
}

// encode plain text (no special tokens) and append
static int encode_plain(const qw_tokenizer *t, const char *text, int n, int32_t *out, int n_out, int max_out) {
    if (n <= 0) return n_out;
    uint32_t *cp = malloc(sizeof(uint32_t) * ((size_t) n + 1));
    int *boff = malloc(sizeof(int) * ((size_t) n + 2));
    int *ends = malloc(sizeof(int) * ((size_t) n + 1));
    const int ncp = utf8_decode(text, n, cp, boff);
    const int ne = pretokenize(cp, ncp, ends);
    char *w = malloc((size_t) n * 2 + 8);
    int start = 0;
    for (int e = 0; e < ne && n_out >= 0; e++) {
        // byte-level form of the word's bytes
        int wl = 0;
        for (int b = boff[start]; b < boff[ends[e]]; b++) wl += utf8_encode(t->byte_cpt[(uint8_t) text[b]], w + wl);
        n_out = bpe_word(t, w, wl, out, n_out, max_out);
        start = ends[e];
    }
    free(cp); free(boff); free(ends); free(w);
    return n_out;
}

int qw_tokenize(const qw_tokenizer *t, const char *text, int parse_special, int32_t *out, int max_out) {
    const int n = (int) strlen(text);
    int n_out = 0, i = 0, plain = 0;
    while (i < n) {
        int matched = -1;
        if (parse_special && text[i] == '<') {
            for (int k = 0; k < t->n_special; k++) {
                const int32_t id = t->special[k];
                if (t->len[id] <= n - i && !memcmp(text + i, t->text[id], (size_t) t->len[id])) { matched = id; break; }
            }
        }
        if (matched >= 0) {
            n_out = encode_plain(t, text + plain, i - plain, out, n_out, max_out);
            if (n_out < 0 || n_out >= max_out) return -1;
            out[n_out++] = matched;
            i += t->len[matched];
            plain = i;
        } else {
            i++;
        }
    }
    n_out = encode_plain(t, text + plain, n - plain, out, n_out, max_out);
    return n_out;
}

int qw_token_to_bytes(const qw_tokenizer *t, int32_t tok, char *buf, int buflen) {
    if (tok < 0 || tok >= t->n) return 0;
    if (t->type[tok] == TT_CONTROL || t->type[tok] == TT_USER || t->type[tok] == TT_UNUSED) {
        const int l = QW_MIN(t->len[tok], buflen);
        memcpy(buf, t->text[tok], (size_t) l);
        return l;
    }
    // byte-level decode: each codepoint maps back to one byte
    uint32_t cp[256];
    int boff[258];
    const int ncp = utf8_decode(t->text[tok], QW_MIN(t->len[tok], 255), cp, boff);
    int k = 0;
    for (int i = 0; i < ncp && k < buflen; i++) {
        if (cp[i] < 512 && t->cpt_byte[cp[i]] >= 0) buf[k++] = (char) t->cpt_byte[cp[i]];
        else k += utf8_encode(cp[i], buf + k);   // not a byte-level char (should not happen)
    }
    return k;
}

// ---------------------------------------------------------------- chat template

int qw_chat_format(const char *system, const char *const *roles, const char *const *msgs, int n_msgs,
                   const char *effort, char *buf, size_t buflen) {
    // Qwen4 template: the system turn always states the reasoning effort; a user-supplied
    // system message is rendered as its own system turn after it.
    size_t k = 0;
    // too small: return -1 with buf an empty string, so a caller that misses the error reads nothing stale
#define PUT(s) do { const char *_s = (s); size_t _l = strlen(_s); if (k + _l + 1 > buflen) { if (buflen) buf[0] = 0; return -1; } memcpy(buf + k, _s, _l); k += _l; } while (0)
    PUT("<|im_start|>system\nReasoning effort is set to ");
    PUT(effort ? effort : "high");
    PUT(".<|im_end|>\n");
    if (system && system[0]) { PUT("<|im_start|>system\n"); PUT(system); PUT("<|im_end|>\n"); }
    for (int i = 0; i < n_msgs; i++) {
        PUT("<|im_start|>"); PUT(roles[i]); PUT("\n");
        if (!strcmp(roles[i], "assistant")) PUT("<think></think>");
        PUT(msgs[i]); PUT("<|im_end|>\n");
    }
    PUT("<|im_start|>assistant\n<think>");
    if (effort && !strcmp(effort, "off")) PUT("</think>");
    buf[k] = 0;
#undef PUT
    return (int) k;
}
