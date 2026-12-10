// Qwen BPE tokenizer (GPT-2 byte-level BPE with the qwen pre-tokenizer) and the chat template.
#ifndef QW_TOKENIZER_H
#define QW_TOKENIZER_H
#include <stddef.h>
#include <stdint.h>

typedef struct qw_tokenizer qw_tokenizer;

qw_tokenizer *qw_tokenizer_load(const char *path);   // tokenizer.bin from the packed folder
void qw_tokenizer_free(qw_tokenizer *t);
int  qw_tokenizer_n_vocab(const qw_tokenizer *t);

// Encode UTF-8 text. Special tokens written as text (e.g. "<|im_start|>") are recognised when
// parse_special is set. Returns the number of tokens, or -1 if out is too small.
int qw_tokenize(const qw_tokenizer *t, const char *text, int parse_special, int32_t *out, int max_out);

// Bytes of one token (special tokens as their text). Returns the length written (not 0-terminated).
int qw_token_to_bytes(const qw_tokenizer *t, int32_t tok, char *buf, int buflen);
int32_t qw_token_id(const qw_tokenizer *t, const char *text);   // exact lookup, -1 if absent
int qw_token_is_special(const qw_tokenizer *t, int32_t tok);

// Chat template (Qwen4, one user turn, no tools). effort: "off", "low", "high", "xhigh".
// Writes the templated prompt into buf; returns its length, or -1 if buf is too small (buf is then "").
int qw_chat_format(const char *system, const char *const *roles, const char *const *msgs, int n_msgs,
                   const char *effort, char *buf, size_t buflen);

#endif
