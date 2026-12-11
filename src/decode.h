// Token generation with optional speculative decoding through the MTP head.
//
// Each round: the MTP head drafts up to mtp_max tokens after the last sampled token x, stopping early
// when its top-1 probability falls below mtp_conf. One forward pass then verifies x and the drafts
// together (each weight is read once for all of them). Tokens are sampled from the verified logits one
// at a time, exactly as without MTP; a draft is kept while it equals the sampled token. The trunk's
// computation is the same per token at any batch size, so the output is identical with MTP on or off.
#ifndef QW_DECODE_H
#define QW_DECODE_H

#include "model.h"
#include "sampler.h"

// Most drafts per round. A verify pass runs x and the drafts (MTP_MAX + 1 tokens), which must stay below
// QW_STREAM_MIN_T: a bigger pass would take the prefill path, and its misses would not fill the cache.
#define QW_MTP_MAX (QW_STREAM_MIN_T - 2)
// Most tokens one qw_dec_next call returns: the first token after a feed, the drafts, and one more.
#define QW_DEC_MAX_OUT (QW_MTP_MAX + 2)

typedef struct {
    uint64_t rounds, drafted, accepted, emitted;
    double t_draft, t_verify;
} qw_dec_stats;

typedef struct qw_dec qw_dec;

// logits: buffer of at least (mtp_max + 1) * n_vocab floats. The context needs spec > 0 when mtp_max > 0.
qw_dec *qw_dec_new(qw_ctx *c, qw_model *m, int mtp_max, float mtp_conf, float *logits);
void qw_dec_free(qw_dec *d);
// Run tokens through the model (prompt or a turn), batch tokens per forward. The last token's logits
// are kept for the next qw_dec_next. Returns 0, a negative error, or QW_DEC_INTERRUPTED when Ctrl-C
// (qw_interrupted) stopped it between two batches: the batches already run stay in the context, and
// the logits are not those of a finished prompt (feed more, or reset, before qw_dec_next).
#define QW_DEC_INTERRUPTED 1
int qw_dec_feed(qw_dec *d, const int32_t *toks, int n, int batch);
// Sample the next tokens: writes 1 .. mtp_max+2 tokens to out (never more than max; size out for
// QW_DEC_MAX_OUT) and returns how many.
// Stops after a token for which stop(tok) is true. The last returned token is not in the context yet:
// the next qw_dec_next or qw_dec_feed runs it first (so a conversation keeps its end-of-turn token).
int qw_dec_next(qw_dec *d, qw_sampler *s, int32_t *out, int max, int (*stop)(void *, int32_t), void *ud);
const float *qw_dec_logits(const qw_dec *d);   // logits of the last fed position
qw_dec_stats qw_dec_get_stats(const qw_dec *d);
int qw_dec_mtp(const qw_dec *d);                // drafts per pass (0: MTP off)
// change the drafts per pass, up to the mtp_max it was made with; only between generations (after
// qw_ctx_reset and qw_dec_reset). Returns the value set.
int qw_dec_set_mtp(qw_dec *d, int k);
void qw_dec_reset_stats(qw_dec *d);
void qw_dec_reset(qw_dec *d);                  // after qw_ctx_reset

#endif
