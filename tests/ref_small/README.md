# Small reference results (saved from the dev box, 9 Dec 2026)

Slow-to-regenerate llama.cpp outputs (llama.cpp 279ba5e, UD-Q4_K_M; see llama_commit.txt and
model_sha256.txt). On a new box, copy them into ~/ref to skip regenerating them:

    mkdir -p ~/ref && cp -r tests/ref_small/* ~/ref/

- `<prompt>/long/*.i32`: llama.cpp's greedy continuations for teacher forcing (tools/make_teacher_refs.sh)
- `floor_teacher.txt`: llama.cpp --no-repack teacher-forced agreement (the teacher floor)
- `kld/floor_quick_ub1.log`: single-token KLD floor, 8 chunks (check-quick). The 40-chunk
  `floor_ub1.log` was not finished when the box was destroyed; check-full recomputes it on first use.
- `kld/base.log`: the run that wrote base.kld. base.kld itself (5 GB) is not kept; recreate it with
  llama-perplexity --kl-divergence-base (docs/PROGRESS.md).
- Other kld logs: the batch-size experiments behind the floor decision (docs/SPEC.md).
