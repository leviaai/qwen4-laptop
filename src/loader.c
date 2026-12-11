// Loader: reads manifest.json, memory-maps backbone.bin, binds every weight by name.
#include "model.h"
#include "platform.h"
#include "quants.h"

#define FORMAT_VERSION 1

static char *read_text(const char *path) {
    FILE *f = fopen(path, "rb");
    if (!f) return NULL;
    fseek(f, 0, SEEK_END);
    long n = ftell(f);
    fseek(f, 0, SEEK_SET);
    char *s = malloc((size_t) n + 1);
    if (fread(s, 1, (size_t) n, f) != (size_t) n) { fclose(f); free(s); return NULL; }
    s[n] = 0;
    fclose(f);
    return s;
}

const json *qw_model_tensor(const qw_model *m, const char *name) {
    const json *ts = json_get(m->manifest, "tensors");
    for (const json *t = ts ? ts->child : NULL; t; t = t->next)
        if (!strcmp(json_str(json_get(t, "name"), ""), name)) return t;
    return NULL;
}

static const json *need(const qw_model *m, const char *name) {
    const json *t = qw_model_tensor(m, name);
    if (!t) QW_DIE("tensor %s missing from manifest", name);
    return t;
}

static const void *tensor_data(const qw_model *m, const json *t) {
    int64_t off = json_int(json_get(t, "offset"), -1), size = json_int(json_get(t, "size"), -1);
    if (off < 0 || size < 0 || (size_t) (off + size) > m->backbone_size) QW_DIE("tensor %s out of range", json_str(json_get(t, "name"), "?"));
    return m->backbone + off;
}

static int tensor_type(const json *t) {
    int ty = qw_type_from_name(json_str(json_get(t, "type"), ""));
    if (ty < 0) QW_DIE("tensor %s has unsupported type %s", json_str(json_get(t, "name"), "?"), json_str(json_get(t, "type"), "?"));
    return ty;
}

static qw_mat mat(const qw_model *m, const char *name, int cols, int rows) {
    const json *t = need(m, name);
    const json *sh = json_get(t, "shape");
    qw_mat w;
    w.type = tensor_type(t);
    w.cols = (int) json_int(json_at(sh, 0), 0);
    w.rows = json_len(sh) > 1 ? (int) json_int(json_at(sh, 1), 0) : 1;
    if ((cols && w.cols != cols) || (rows && w.rows != rows))
        QW_DIE("tensor %s: shape [%d, %d], expected [%d, %d]", name, w.cols, w.rows, cols, rows);
    w.row_bytes = qw_row_bytes(w.type, w.cols);
    w.data = tensor_data(m, t);
    return w;
}

static const float *vec_f32(const qw_model *m, const char *name, int n) {
    const json *t = need(m, name);
    if (tensor_type(t) != QW_F32) QW_DIE("tensor %s: expected F32", name);
    int64_t size = json_int(json_get(t, "size"), 0);
    if (n && size != (int64_t) n * 4) QW_DIE("tensor %s: %lld bytes, expected %d floats", name, (long long) size, n);
    return tensor_data(m, t);
}

static int hp_int(const json *hp, const char *key, int dflt) {
    const json *v = json_get(hp, key);
    if (!v) { if (dflt >= 0) return dflt; QW_DIE("hparam %s missing", key); }
    return (int) json_int(v, 0);
}

static void load_hparams(qw_model *m) {
    const json *hp = json_get(m->manifest, "hparams");
    qw_hparams *h = &m->hp;
    memset(h, 0, sizeof *h);
    h->n_embd = hp_int(hp, "embedding_length", -1);
    h->hc = hp_int(hp, "hyper_connection.count", -1);
    h->hc_lr = hp_int(hp, "hyper_connection.low_rank", -1);
    h->n_layer_all = hp_int(hp, "block_count", -1);
    h->n_layer = h->n_layer_all - hp_int(hp, "nextn_predict_layers", 0);
    h->n_vocab = hp_int(hp, "vocab_size", -1);
    h->eps = (float) json_num(json_get(hp, "attention.layer_norm_rms_epsilon"), 1e-6);
    h->ssm_conv = hp_int(hp, "ssm.conv_kernel", -1);
    h->ssm_state = hp_int(hp, "ssm.state_size", -1);
    h->ssm_groups = hp_int(hp, "ssm.group_count", -1);
    h->ssm_vheads = hp_int(hp, "ssm.time_step_rank", -1);
    h->ssm_inner = hp_int(hp, "ssm.inner_size", -1);
    h->n_head = hp_int(hp, "attention.head_count", -1);
    h->n_head_kv = hp_int(hp, "attention.head_count_kv", -1);
    h->head_dim = hp_int(hp, "attention.key_length", -1);
    h->n_rot = hp_int(hp, "rope.dimension_count", -1);
    h->rope_base = (float) json_num(json_get(hp, "rope.freq_base"), 1e7);
    h->idx_heads = hp_int(hp, "attention.indexer.head_count", -1);
    h->idx_dim = hp_int(hp, "attention.indexer.key_length", -1);
    h->idx_top_k = hp_int(hp, "attention.indexer.top_k", -1);
    h->n_expert = hp_int(hp, "expert_count", -1);
    h->n_expert_used = hp_int(hp, "expert_used_count", -1);
    h->n_ff_exp = hp_int(hp, "expert_feed_forward_length", -1);
    h->n_ff_shexp = hp_int(hp, "expert_shared_feed_forward_length", -1);
    h->eos_token = hp_int(hp, "eos_token_id", -1);

    if (h->n_layer_all > QW_MAX_LAYERS) QW_DIE("too many layers (%d)", h->n_layer_all);
    const json *rec = json_get(hp, "attention.recurrent_layers");
    const json *cr = json_get(hp, "attention.compress_ratios");
    for (int i = 0; i < h->n_layer_all; i++) {
        h->recurrent[i] = rec ? (int) json_int(json_at(rec, i), 0) : (i < h->n_layer && (i + 1) % 4 != 0);
        int r = (int) json_int(json_at(cr, i), 0);
        if (r) {
            if (h->kpool && h->kpool != r) QW_DIE("sparse attention layers must share one compress ratio");
            h->kpool = r;
        }
    }

    const json *pl = json_get(hp, "ple.layers");
    if (json_len(pl) != 1) QW_DIE("expected exactly one PLE layer");
    h->ple_layer = (int) json_int(json_at(pl, 0), 0);
    h->ple_ngram = hp_int(hp, "ple.ngram_size", -1);
    h->ple_heads_per_ngram = hp_int(hp, "ple.heads_per_ngram", -1);
    h->ple_heads = (h->ple_ngram - 1) * h->ple_heads_per_ngram;
    h->ple_dim = hp_int(hp, "embedding_length_per_layer_input", -1);
    h->ple_conv = hp_int(hp, "ple.conv_kernel", -1);
    h->ple_eos = hp_int(hp, "ple.eos_token_id", -1);
    if (h->ple_heads > QW_MAX_PLE_HEADS || h->ple_ngram > 4) QW_DIE("PLE configuration out of range");
    for (int i = 0; i < h->ple_ngram; i++) h->ple_mult[i] = (uint64_t) json_int(json_at(json_get(hp, "ple.layer_multipliers"), i), 0);
    for (int i = 0; i < h->ple_heads; i++) {
        h->ple_offset[i] = (uint32_t) json_int(json_at(json_get(hp, "ple.head_offsets"), i), 0);
        h->ple_vocab[i] = (uint32_t) json_int(json_at(json_get(hp, "ple.head_vocab_sizes"), i), 0);
        if (!h->ple_vocab[i]) QW_DIE("PLE head %d has an empty range", i);
    }

    // this engine is written for one model: refuse anything else instead of computing garbage
    if (h->n_embd != 2048 || h->hc != 4 || h->n_layer != 40 || h->ssm_state != 128 || h->head_dim != 256 ||
        h->n_expert != 256 || h->n_expert_used != 8 || h->ple_dim * h->ple_heads != h->n_embd)
        QW_DIE("manifest does not describe Qwen4-35B-A3B; this engine supports only that model");
}

static void load_expert_layout(qw_model *m) {
    const json *ls = json_get(json_get(m->manifest, "experts"), "layers");
    if (json_len(ls) != m->hp.n_layer_all) QW_DIE("manifest has %d expert layers, expected %d", json_len(ls), m->hp.n_layer_all);
    for (int il = 0; il < m->hp.n_layer_all; il++) {
        const json *l = json_at(ls, il);
        qw_layer *L = &m->layers[il];
        L->ex_offset = json_int(json_get(l, "offset"), -1);
        L->ex_blob = (size_t) json_int(json_get(l, "blob_size"), 0);
        if (L->ex_offset % 4096 || L->ex_blob % 4096) QW_DIE("expert blobs must be 4 KB aligned");
        const char *kinds[3] = { "gate", "up", "down" };
        qw_expert_part *parts[3] = { &L->ex_gate, &L->ex_up, &L->ex_down };
        for (int k = 0; k < 3; k++) {
            const json *p = json_get(l, kinds[k]);
            qw_expert_part *e = parts[k];
            e->type = qw_type_from_name(json_str(json_get(p, "type"), ""));
            if (e->type < 0) QW_DIE("expert %s type unsupported", kinds[k]);
            e->cols = (int) json_int(json_at(json_get(p, "shape"), 0), 0);
            e->rows = (int) json_int(json_at(json_get(p, "shape"), 1), 0);
            e->row_bytes = qw_row_bytes(e->type, e->cols);
            e->offset = (size_t) json_int(json_get(p, "offset"), 0);
            e->size = (size_t) json_int(json_get(p, "size"), 0);
            if (e->size != e->row_bytes * (size_t) e->rows) QW_DIE("expert %s size mismatch in layer %d", kinds[k], il);
        }
    }
}

int qw_model_load(qw_model *m, const char *dir) {
    memset(m, 0, sizeof *m);
    snprintf(m->dir, sizeof m->dir, "%s", dir);
    char path[1200];
    snprintf(path, sizeof path, "%s/manifest.json", dir);
    char *text = read_text(path);
    if (!text) { fprintf(stderr, "qwen4: cannot read %s\n", path); return -1; }
    char err[256];
    m->manifest = json_parse(text, err, sizeof err);
    free(text);
    if (!m->manifest) { fprintf(stderr, "qwen4: %s: %s\n", path, err); return -1; }
    int ver = (int) json_int(json_get(m->manifest, "format_version"), -1);
    if (ver != FORMAT_VERSION) {
        fprintf(stderr, "qwen4: model format version %d, this engine reads version %d. Re-download or re-pack the model.\n", ver, FORMAT_VERSION);
        qw_model_free(m);
        return -1;
    }
    load_hparams(m);

    snprintf(path, sizeof path, "%s/backbone.bin", dir);
    m->backbone_anon = !getenv("QWEN4_MMAP_BACKBONE");
    m->backbone = m->backbone_anon ? qw_load_anon(path, &m->backbone_size) : qw_mmap(path, &m->backbone_size);
    if (!m->backbone) { fprintf(stderr, "qwen4: cannot read %s\n", path); qw_model_free(m); return -1; }
    int64_t want = json_int(json_get(json_get(json_get(m->manifest, "files"), "backbone.bin"), "size"), -1);
    if (want >= 0 && (size_t) want != m->backbone_size) {
        fprintf(stderr, "qwen4: %s is %zu bytes, manifest says %lld (incomplete download?)\n", path, m->backbone_size, (long long) want);
        qw_model_free(m);
        return -1;
    }

    const qw_hparams *h = &m->hp;
    const int E = h->n_embd, H = h->hc * h->n_embd;
    m->tok_embd = mat(m, "token_embd.weight", E, h->n_vocab);
    if (m->backbone_anon) {
        // a prompt reads a few hundred of the 248k embedding rows: read them through a file mapping and give
        // the copy's RAM back (~350 MB more for the expert cache)
        size_t fsz = 0;
        m->backbone_file = qw_mmap(path, &fsz);
        if (m->backbone_file && fsz == m->backbone_size) {
            const size_t off = (size_t) (m->tok_embd.data - m->backbone), len = (size_t) m->tok_embd.rows * m->tok_embd.row_bytes;
            m->tok_embd.data = m->backbone_file + off;
            m->backbone_sparse = qw_anon_discard(m->backbone + off, len);
        } else if (m->backbone_file) {
            qw_munmap(m->backbone_file, fsz);
            m->backbone_file = NULL;
        }
    }
    m->output = mat(m, "output.weight", E, h->n_vocab);
    m->out_hc_norm = vec_f32(m, "output_hc_norm.weight", H);
    m->out_hc_down = mat(m, "output_hc_down.weight", H, h->hc_lr);
    m->out_hc_up = mat(m, "output_hc_up.weight", h->hc_lr, H);

    char n[128];
#define T(fmt) (snprintf(n, sizeof n, "blk.%d." fmt, il), n)
    for (int il = 0; il < h->n_layer_all; il++) {
        qw_layer *L = &m->layers[il];
        L->hc_attn_norm = vec_f32(m, T("hc_attn_norm.weight"), H);
        L->hc_ffn_norm = vec_f32(m, T("hc_ffn_norm.weight"), H);
        L->hc_attn_down = mat(m, T("hc_attn_down_inject.weight"), H, h->hc_lr + h->hc);
        L->hc_ffn_down = mat(m, T("hc_ffn_down_inject.weight"), H, h->hc_lr + h->hc);
        L->hc_attn_up = mat(m, T("hc_attn_up.weight"), h->hc_lr, H);
        L->hc_ffn_up = mat(m, T("hc_ffn_up.weight"), h->hc_lr, H);
        if (h->recurrent[il]) {
            const int qkv = 2 * h->ssm_groups * h->ssm_state + h->ssm_inner;
            L->qkv_gate = mat(m, T("attn_qkv_gate.weight"), E, qkv + h->ssm_inner);
            L->beta_alpha = mat(m, T("ssm_beta_alpha.weight"), E, 2 * h->ssm_vheads);
            L->ssm_out = mat(m, T("ssm_out.weight"), h->ssm_inner, E);
            L->conv1d = vec_f32(m, T("ssm_conv1d.weight"), qkv * h->ssm_conv);
            L->dt_bias = vec_f32(m, T("ssm_dt.bias"), h->ssm_vheads);
            L->ssm_a = vec_f32(m, T("ssm_a"), h->ssm_vheads);
            L->ssm_norm = vec_f32(m, T("ssm_norm.weight"), h->ssm_state);
        } else {
            L->wq = mat(m, T("attn_q.weight"), E, 2 * h->n_head * h->head_dim);
            L->wk = mat(m, T("attn_k.weight"), E, h->n_head_kv * h->head_dim);
            L->wv = mat(m, T("attn_v.weight"), E, h->n_head_kv * h->head_dim);
            L->wo = mat(m, T("attn_output.weight"), h->n_head * h->head_dim, E);
            L->q_norm = vec_f32(m, T("attn_q_norm.weight"), h->head_dim);
            L->k_norm = vec_f32(m, T("attn_k_norm.weight"), h->head_dim);
            L->idx_q = mat(m, T("indexer.q_proj.weight"), E, h->idx_heads * h->idx_dim);
            L->idx_k = mat(m, T("indexer.k_proj.weight"), E, h->idx_dim);
            L->idx_q_norm = vec_f32(m, T("indexer.q_norm.weight"), h->idx_dim);
            L->idx_k_norm = vec_f32(m, T("indexer.k_norm.weight"), h->idx_dim);
        }
        if (il == h->ple_layer) {
            L->ple_key = mat(m, T("ple_key.weight"), E, H);
            L->ple_value = mat(m, T("ple_value.weight"), E, E);
            L->ple_norm_key = vec_f32(m, T("ple_norm_key.weight"), H);
            L->ple_norm_query = vec_f32(m, T("ple_norm_query.weight"), H);
            L->ple_norm_conv = vec_f32(m, T("ple_norm_conv.weight"), H);
            const json *t = need(m, T("ple_conv1d.weight"));
            if (tensor_type(t) != QW_F16) QW_DIE("ple_conv1d must be F16");
            L->ple_conv1d = tensor_data(m, t);
        }
        L->router = mat(m, T("ffn_gate_inp.weight"), E, h->n_expert);
        L->sh_gate_inp = vec_f32(m, T("ffn_gate_inp_shexp.weight"), E);
        L->sh_gate = mat(m, T("ffn_gate_shexp.weight"), E, h->n_ff_shexp);
        L->sh_up = mat(m, T("ffn_up_shexp.weight"), E, h->n_ff_shexp);
        L->sh_down = mat(m, T("ffn_down_shexp.weight"), h->n_ff_shexp, E);
        if (il >= h->n_layer) {
            L->eh_proj = mat(m, T("nextn.eh_proj.weight"), 2 * E, E);
            L->mtp_enorm = vec_f32(m, T("nextn.enorm.weight"), E);
            L->mtp_hnorm = vec_f32(m, T("nextn.hnorm.weight"), H);
            L->mtp_head_norm = vec_f32(m, T("nextn.hc_head_norm.weight"), H);
            L->mtp_head_down = mat(m, T("nextn.hc_head_down.weight"), H, h->hc_lr);
            L->mtp_head_up = mat(m, T("nextn.hc_head_up.weight"), h->hc_lr, H);
        }
    }
#undef T
    load_expert_layout(m);
    return 0;
}

void qw_model_free(qw_model *m) {
    if (m->backbone) {
        if (m->backbone_anon) qw_unload_anon(m->backbone, m->backbone_size);
        else qw_munmap(m->backbone, m->backbone_size);
    }
    if (m->backbone_file) qw_munmap(m->backbone_file, m->backbone_size);
    qw_free((void *) m->output_draft.data);   // the MTP draft's IQ4_NL copy (main.c), if built
    json_free(m->manifest);
    memset(m, 0, sizeof *m);
}
