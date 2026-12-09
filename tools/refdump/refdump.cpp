#include <iterator>
// refdump: run llama.cpp on one prompt and save reference data for the engine's checks.
//
//   refdump -m model.gguf -f prompt.txt -o outdir [-n 256] [-t 16] [-c 8192]
//           [--names REGEX] [--no-tensors]
//
// The prompt file holds text that is already chat-templated; it is tokenized with
// special tokens parsed and no BOS added (Qwen4 has add_bos = false).
//
// Writes into outdir:
//   tokens.i32         prompt token ids
//   argmax.i32         argmax of the logits at every prompt position
//   logits_last.f32    full logits at the last prompt position
//   gen.i32            greedy continuation (n tokens, stops early at EOG)
//   tensors/NAME.bin   raw tensor data of the prompt pass (f32 or i32), one file per node
//   tensors.tsv        name, type, ne0..ne3, file  (one line per saved tensor)
//
// Tensor names follow llama.cpp's graph callbacks, e.g. "l_last-7" or "ffn_moe_topk-3".
// A name seen twice in one pass (hc_mixed is built twice per layer) gets suffix ".1", ".2".

#include "llama.h"
#include "ggml.h"
#include "ggml-backend.h"

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <map>
#include <regex>
#include <sstream>
#include <string>
#include <sys/stat.h>
#include <vector>

#pragma GCC diagnostic ignored "-Wdeprecated-declarations"

struct dump_state {
    bool        active = false;
    std::regex  names;
    std::string dir;
    FILE *      index = nullptr;
    std::map<std::string, int> seen;
};

static bool write_file(const std::string & path, const void * data, size_t n) {
    FILE * f = fopen(path.c_str(), "wb");
    if (!f) { perror(path.c_str()); return false; }
    bool ok = fwrite(data, 1, n, f) == n;
    fclose(f);
    return ok;
}

// copy a (possibly strided) CPU tensor into a dense f32 or i32 buffer
static bool gather(const ggml_tensor * t, std::vector<char> & out, const char ** tname) {
    const int64_t n = ggml_nelements(t);
    const char * base = (const char *) t->data;
    if (!base) return false;
    size_t esz;
    switch (t->type) {
        case GGML_TYPE_F32: esz = 4; *tname = "f32"; break;
        case GGML_TYPE_F16: esz = 4; *tname = "f32"; break; // converted
        case GGML_TYPE_I32: esz = 4; *tname = "i32"; break;
        default: return false;
    }
    out.resize(n * esz);
    char * dst = out.data();
    for (int64_t i3 = 0; i3 < t->ne[3]; i3++)
    for (int64_t i2 = 0; i2 < t->ne[2]; i2++)
    for (int64_t i1 = 0; i1 < t->ne[1]; i1++)
    for (int64_t i0 = 0; i0 < t->ne[0]; i0++) {
        const char * src = base + i0*t->nb[0] + i1*t->nb[1] + i2*t->nb[2] + i3*t->nb[3];
        if (t->type == GGML_TYPE_F16) {
            float v = ggml_fp16_to_fp32(*(const ggml_fp16_t *) src);
            memcpy(dst, &v, 4);
        } else {
            memcpy(dst, src, 4);
        }
        dst += 4;
    }
    return true;
}

static bool eval_cb(struct ggml_tensor * t, bool ask, void * ud) {
    dump_state * st = (dump_state *) ud;
    if (!st->active) return ask ? false : true;
    const char * name = ggml_get_name(t);
    const bool want = std::regex_match(name, st->names);
    if (ask) return want;
    if (!want) return true;

    std::string fname = name;
    int k = st->seen[fname]++;
    if (k > 0) fname += "." + std::to_string(k);
    for (char & c : fname) if (c == '/' || c == ' ') c = '_';

    std::vector<char> buf;
    const char * tname = nullptr;
    if (!gather(t, buf, &tname)) {
        fprintf(stderr, "refdump: skipping %s (type %s)\n", name, ggml_type_name(t->type));
        return true;
    }
    write_file(st->dir + "/tensors/" + fname + ".bin", buf.data(), buf.size());
    fprintf(st->index, "%s\t%s\t%lld\t%lld\t%lld\t%lld\ttensors/%s.bin\n", fname.c_str(), tname,
            (long long) t->ne[0], (long long) t->ne[1], (long long) t->ne[2], (long long) t->ne[3], fname.c_str());
    return true;
}

static void usage() {
    fprintf(stderr, "usage: refdump -m MODEL -f PROMPT -o OUTDIR [-n N_GEN] [-t THREADS] [-c CTX] [--names REGEX] [--no-tensors]\n");
    exit(1);
}

int main(int argc, char ** argv) {
    std::string model_path, prompt_path, out_dir;
    std::string names = "model\\.input_embed|ple_embd|ple_gate-1|ple_conv_out-1|hc_mixed-[0-9]+|l_last-[0-9]+|"
                        "ffn_moe_topk-[0-9]+|ffn_moe_weights_norm-[0-9]+|ffn_out-[0-9]+|attn_output-[0-9]+|"
                        "linear_attn_out-[0-9]+|result_norm|result_output";
    int n_gen = 256, n_threads = 16, n_ctx = 8192;
    bool no_repack = false;
    std::string teacher_path;
    bool tensors = true;
    for (int i = 1; i < argc; i++) {
        std::string a = argv[i];
        auto next = [&]() { if (i + 1 >= argc) usage(); return std::string(argv[++i]); };
        if (a == "-m") model_path = next();
        else if (a == "-f") prompt_path = next();
        else if (a == "-o") out_dir = next();
        else if (a == "-n") n_gen = atoi(next().c_str());
        else if (a == "-t") n_threads = atoi(next().c_str());
        else if (a == "--no-repack") no_repack = true;
        else if (a == "--teacher") teacher_path = next();
        else if (a == "-c") n_ctx = atoi(next().c_str());
        else if (a == "--names") names = next();
        else if (a == "--no-tensors") tensors = false;
        else usage();
    }
    if (model_path.empty() || prompt_path.empty() || out_dir.empty()) usage();

    std::ifstream pf(prompt_path);
    std::stringstream ss; ss << pf.rdbuf();
    const std::string prompt = ss.str();

    mkdir(out_dir.c_str(), 0755);
    mkdir((out_dir + "/tensors").c_str(), 0755);

    dump_state st;
    st.names = std::regex(names);
    st.dir = out_dir;
    st.index = fopen((out_dir + "/tensors.tsv").c_str(), "w");

    llama_backend_init();
    llama_model_params mp = llama_model_default_params();
    if (no_repack) mp.use_extra_bufts = false;
    llama_model * model = llama_model_load_from_file(model_path.c_str(), mp);
    if (!model) { fprintf(stderr, "failed to load model\n"); return 1; }
    const llama_vocab * vocab = llama_model_get_vocab(model);

    std::vector<llama_token> toks(prompt.size() + 16);
    int nt = llama_tokenize(vocab, prompt.c_str(), (int) prompt.size(), toks.data(), (int) toks.size(), false, true);
    if (nt < 0) { fprintf(stderr, "tokenize failed\n"); return 1; }
    toks.resize(nt);
    write_file(out_dir + "/tokens.i32", toks.data(), toks.size() * 4);
    fprintf(stderr, "refdump: %d prompt tokens\n", nt);

    llama_context_params cp = llama_context_default_params();
    cp.n_ctx = std::max<int>(n_ctx, nt + n_gen + 16);
    cp.n_batch = cp.n_ubatch = std::max(nt, 512);   // one ubatch: one callback pass for the whole prompt
    cp.n_threads = cp.n_threads_batch = n_threads;
    cp.cb_eval = eval_cb;
    cp.cb_eval_user_data = &st;
    llama_context * ctx = llama_init_from_model(model, cp);
    if (!ctx) { fprintf(stderr, "failed to create context\n"); return 1; }

    const int n_vocab = llama_vocab_n_tokens(vocab);

    // prompt pass, all positions output logits
    llama_batch b = llama_batch_init(nt, 0, 1);
    for (int i = 0; i < nt; i++) {
        b.token[i] = toks[i]; b.pos[i] = i; b.n_seq_id[i] = 1; b.seq_id[i][0] = 0; b.logits[i] = true;
    }
    b.n_tokens = nt;
    st.active = tensors;
    if (llama_decode(ctx, b)) { fprintf(stderr, "decode failed\n"); return 1; }
    st.active = false;
    fclose(st.index);

    std::vector<int32_t> am(nt);
    for (int i = 0; i < nt; i++) {
        const float * lg = llama_get_logits_ith(ctx, i);
        int best = 0;
        for (int v = 1; v < n_vocab; v++) if (lg[v] > lg[best]) best = v;
        am[i] = best;
    }
    write_file(out_dir + "/argmax.i32", am.data(), am.size() * 4);
    write_file(out_dir + "/logits_last.f32", llama_get_logits_ith(ctx, nt - 1), (size_t) n_vocab * 4);
    llama_batch_free(b);

    // teacher forcing: feed a given continuation, count how often our argmax predicts it
    if (!teacher_path.empty()) {
        std::ifstream tf(teacher_path, std::ios::binary);
        std::vector<char> ref((std::istreambuf_iterator<char>(tf)), std::istreambuf_iterator<char>());
        std::vector<int32_t> tt(ref.size() / 4);
        memcpy(tt.data(), ref.data(), tt.size() * 4);
        int agree = 0, ties = 0, hard = 0;
        double worst = 0;
        std::vector<float> last(llama_get_logits_ith(ctx, nt - 1), llama_get_logits_ith(ctx, nt - 1) + n_vocab);
        for (size_t i = 0; i < tt.size(); i++) {
            int best = 0;
            for (int v = 1; v < n_vocab; v++) if (last[v] > last[best]) best = v;
            if (best == tt[i]) agree++;
            else { double gap = last[best] - last[tt[i]]; worst = std::max(worst, gap); if (gap < 1.0) ties++; else hard++; }
            if (i + 1 == tt.size()) break;
            llama_token c = tt[i];
            llama_batch g = llama_batch_get_one(&c, 1);
            if (llama_decode(ctx, g)) { fprintf(stderr, "decode failed\n"); return 1; }
            const float * lg = llama_get_logits_ith(ctx, -1);
            last.assign(lg, lg + n_vocab);
        }
        printf("teacher: %d/%zu agree, %d near-ties, %d hard misses, worst gap %.3f\n", agree, tt.size(), ties, hard, worst);
        return 0;
    }

    // greedy generation
    std::vector<int32_t> gen;
    llama_token cur = am[nt - 1];
    for (int i = 0; i < n_gen; i++) {
        gen.push_back(cur);
        if (llama_vocab_is_eog(vocab, cur)) break;
        llama_batch g = llama_batch_get_one(&cur, 1);
        if (llama_decode(ctx, g)) { fprintf(stderr, "decode failed at gen %d\n", i); return 1; }
        const float * lg = llama_get_logits_ith(ctx, -1);
        int best = 0;
        for (int v = 1; v < n_vocab; v++) if (lg[v] > lg[best]) best = v;
        cur = best;
    }
    write_file(out_dir + "/gen.i32", gen.data(), gen.size() * 4);

    std::string text;
    for (int32_t t : gen) {
        char buf[256];
        int n = llama_token_to_piece(vocab, t, buf, sizeof(buf), 0, true);
        if (n > 0) text.append(buf, n);
    }
    std::ofstream(out_dir + "/gen.txt") << text;
    fprintf(stderr, "refdump: generated %zu tokens\n---\n%s\n---\n", gen.size(), text.c_str());

    llama_free(ctx);
    llama_model_free(model);
    llama_backend_free();
    return 0;
}
