"""Compare engine dumps (qwen4 --dump DIR) with llama.cpp reference dumps (tools/refdump).

    python3 tools/compare.py REF_DIR ENGINE_DIR [--layers] [--quiet]

Prints, per tensor, the minimum and mean cosine similarity over token positions, and checks the
spec's pass criteria:
  each layer output (l_last)      cosine >= 0.999
  router top-8 sets               same on >= 99% of positions
  final logits                    same argmax on every position
Exit status 0 when all criteria pass.
"""
import os
import sys

import numpy as np


def load_index(d):
    idx = {}
    with open(os.path.join(d, "tensors.tsv")) as f:
        for line in f:
            p = line.rstrip("\n").split("\t")
            if len(p) < 7:
                continue
            name, typ = p[0], p[1]
            ne = [int(x) for x in p[2:6]]
            idx[name] = (typ, ne, os.path.join(d, p[6]))
    return idx


def load(entry, per_token=None):
    typ, ne, path = entry
    a = np.fromfile(path, dtype=np.int32 if typ == "i32" else np.float32)
    if per_token is None:
        # llama.cpp tensors: token is the last non-1 dim for our names
        per_token = ne[0] * (ne[1] if ne[2] > 1 else 1) if ne[2] > 1 else ne[0]
    return a.reshape(-1, per_token)


def cos_rows(a, b):
    num = (a * b).sum(1)
    den = np.sqrt((a * a).sum(1) * (b * b).sum(1)) + 1e-30
    return num / den


def main():
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    quiet = "--quiet" in sys.argv
    ref_dir, eng_dir = args
    R, E = load_index(ref_dir), load_index(eng_dir)
    ok = True
    worst_layer = (2.0, None)
    rows = []
    for name, e in E.items():
        if name.startswith("ffn_moe_topk_f"):
            continue
        rname = name
        if rname not in R:
            continue
        ea = load(e, e[1][0])
        per = ea.shape[1]
        ra = np.fromfile(R[rname][2], dtype=np.float32 if R[rname][0] == "f32" else np.int32).astype(np.float32)
        if ra.size != ea.size:
            rows.append((name, "size mismatch", ra.size, ea.size))
            ok = False
            continue
        ra = ra.reshape(-1, per)
        c = cos_rows(ra.astype(np.float64), ea.astype(np.float64))
        rows.append((name, float(c.min()), float(c.mean()), int(c.argmin())))
        if name.startswith("l_last-") and c.min() < worst_layer[0]:
            worst_layer = (float(c.min()), name)
    # router sets
    n_pos = n_same = 0
    for name, e in E.items():
        if not name.startswith("ffn_moe_topk_f-"):
            continue
        layer = name.split("-")[1]
        rname = f"ffn_moe_topk-{layer}"
        if rname not in R:
            continue
        ea = load(e, e[1][0]).astype(np.int32)
        ra = np.fromfile(R[rname][2], dtype=np.int32).reshape(-1, ea.shape[1])
        for a, b in zip(ea, ra):
            n_pos += 1
            n_same += set(a.tolist()) == set(b.tolist())
    # argmax
    am_ok = None
    if os.path.exists(os.path.join(eng_dir, "argmax.i32")):
        ea = np.fromfile(os.path.join(eng_dir, "argmax.i32"), dtype=np.int32)
        ra = np.fromfile(os.path.join(ref_dir, "argmax.i32"), dtype=np.int32)
        n = min(len(ea), len(ra))
        am_ok = int((ea[:n] == ra[:n]).sum()), n
    if not quiet:
        def key(r):
            n = r[0]
            parts = n.replace(".", "-").split("-")
            lay = int(parts[1]) if len(parts) > 1 and parts[1].isdigit() else -1
            return (lay, n)
        for r in sorted(rows, key=key):
            if isinstance(r[1], str):
                print(f"  {r[0]:28s} {r[1]} ref={r[2]} eng={r[3]}")
            else:
                print(f"  {r[0]:28s} min cos {r[1]:.6f}  mean {r[2]:.6f}  (worst pos {r[3]})")
    print(f"layer outputs: worst min cosine {worst_layer[0]:.6f} ({worst_layer[1]})  [pass >= 0.999]")
    if worst_layer[0] < 0.999:
        ok = False
    if n_pos:
        frac = n_same / n_pos
        print(f"router top-8 sets equal: {n_same}/{n_pos} = {100 * frac:.2f}%  [pass >= 99%]")
        if frac < 0.99:
            ok = False
    if am_ok:
        print(f"logit argmax equal: {am_ok[0]}/{am_ok[1]}  [pass: all]")
        if am_ok[0] != am_ok[1]:
            ok = False
    print("PASS" if ok else "FAIL")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
