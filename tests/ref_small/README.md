# Small reference results (saved from the dev box, 9 Dec 2026)

Slow-to-regenerate llama.cpp outputs (llama.cpp 279ba5e, UD-Q4_K_M; see llama_commit.txt and
model_sha256.txt). On a new box, copy them into ~/ref to skip regenerating them:

    mkdir -p ~/ref && cp -r tests/ref_small/* ~/ref/

- `<prompt>/long/*.i32`: llama.cpp's greedy continuations for teacher forcing (tools/make_teacher_refs.sh)
- `floor_teacher.txt`: llama.cpp --no-repack teacher-forced agreement (the teacher floor)

All kld logs belong to one particular base.kld: compare a floor only with engine runs on the same base.
- `kld/base.log`: the run that wrote the current base.kld (10 Dec, rented box, PPL 6.4731; wikitext-2 from
  ggml-org/ci, wiki.test.raw SHA-256 173c87a53759e0201f33e0ccf978e510c2042d7f2cb78229d9a50d79b9e7dd08). base.kld itself (5 GB) is not kept; recreate it
  with the llama-perplexity command in docs/PROGRESS.md.
- `kld/floor_ub1.log`: single-token KLD floor (-b 512 -ub 1), 40 chunks (check-full).
- `kld/floor_quick_ub1.log`: the same, 8 chunks (check-quick).
- `kld/old_base/`: logs against the old box's base.kld (PPL 6.4170, wikitext file not recorded), including
  the batch-size experiments behind the floor decision (docs/SPEC.md). Not comparable with the current base.
