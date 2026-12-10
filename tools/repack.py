"""Repack a Qwen4-35B-A3B GGUF (2 splits) into the engine's packed folder.

    python3 tools/repack.py SPLIT1.gguf SPLIT2.gguf OUTDIR [--no-hash]

OUTDIR gets:
  manifest.json   format version, hparams, tensor table, expert and n-gram layout, SHA-256 of every file
                  and of every source tensor (the loader test compares against these)
  backbone.bin    every tensor except routed experts and the n-gram table; 64-byte aligned
  experts.bin     per layer, per expert: gate | up | down, each blob 4 KB aligned and padded
  ngram.bin       n-gram rows (72 B IQ4_NL), 56 rows per 4 KB page, never crossing a page
  tokenizer.bin   vocab + merges + token types (see write_tokenizer)

Quantization types are copied unchanged, so the bytes are identical to the GGUF's.
"""
import hashlib
import json
import os
import struct
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from gguflib import GGUF, type_name  # noqa: E402

FORMAT_VERSION = 1
PAGE = 4096
ALIGN = 64
CHUNK = 64 << 20
NGRAM = "per_layer_token_embd.weight"


def pad_to(f, align):
    pos = f.tell()
    pad = (-pos) % align
    if pad:
        f.write(b"\0" * pad)
    return pos + pad


def copy_range(src, dst, off, size, h=None):
    src.seek(off)
    left = size
    while left:
        b = src.read(min(CHUNK, left))
        if not b:
            raise IOError("short read")
        dst.write(b)
        if h:
            h.update(b)
        left -= len(b)


def file_sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            b = f.read(CHUNK)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


def write_tokenizer(g, path):
    """tokenizer.bin: magic 'QTOK', u32 version=1,
    u32 n_tokens, then per token: u32 len, bytes (utf-8, GPT-2 byte-level form), i32 type
    u32 n_merges, then per merge: u32 len, bytes ("left right")
    """
    toks = g.kv["tokenizer.ggml.tokens"]
    types = g.kv.get("tokenizer.ggml.token_type", [1] * len(toks))
    merges = g.kv.get("tokenizer.ggml.merges", [])
    with open(path, "wb") as f:
        f.write(b"QTOK" + struct.pack("<II", 1, len(toks)))
        for t, ty in zip(toks, types):
            b = t.encode("utf-8")
            f.write(struct.pack("<I", len(b)) + b + struct.pack("<i", ty))
        f.write(struct.pack("<I", len(merges)))
        for m in merges:
            b = m.encode("utf-8")
            f.write(struct.pack("<I", len(b)) + b)


def main():
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    do_hash = "--no-hash" not in sys.argv
    if len(args) != 3:
        print(__doc__)
        sys.exit(1)
    p1, p2, out = args
    os.makedirs(out, exist_ok=True)
    g1, g2 = GGUF(p1), GGUF(p2)
    arch = g1.kv["general.architecture"]
    assert arch == "qwen4exp", arch

    hp = {k[len(arch) + 1:]: v for k, v in g1.kv.items() if k.startswith(arch + ".")}
    hp["vocab_size"] = len(g1.kv["tokenizer.ggml.tokens"])
    hp["eos_token_id"] = g1.kv["tokenizer.ggml.eos_token_id"]

    manifest = {
        "format_version": FORMAT_VERSION,
        "model": g1.kv.get("general.name"),
        "source": [os.path.basename(p1), os.path.basename(p2)],
        "hparams": hp,
        "tensors": [],
        "experts": {"layers": []},
        "ngram": {},
        "files": {},
    }

    t0 = time.time()
    # every tensor with the split that holds it: tensors are found by name, so any split layout works
    tensors = [(t, p) for g, p in ((g1, p1), (g2, p2)) for t in g.tensors]
    by_name = {t["name"]: (t, p) for t, p in tensors}
    srcs = {p1: open(p1, "rb"), p2: open(p2, "rb")}

    # backbone: everything but the routed experts and the n-gram table, in file order
    with open(os.path.join(out, "backbone.bin"), "wb") as dst:
        for t, p in tensors:
            if "_exps." in t["name"] or t["name"] == NGRAM:
                continue
            off = pad_to(dst, ALIGN)
            h = hashlib.sha256() if do_hash else None
            copy_range(srcs[p], dst, t["offset"], t["size"], h)
            e = {"name": t["name"], "type": type_name(t["type"]), "shape": t["shape"],
                 "file": "backbone.bin", "offset": off, "size": t["size"]}
            if h:
                e["sha256"] = h.hexdigest()
            manifest["tensors"].append(e)
        pad_to(dst, PAGE)
    print(f"backbone.bin done in {time.time() - t0:.0f}s", flush=True)

    # experts
    n_layers = hp["block_count"]
    n_exp = hp["expert_count"]
    with open(os.path.join(out, "experts.bin"), "wb") as dst:
        for il in range(n_layers):
            parts = []
            for kind in ("gate", "up", "down"):
                t, p = by_name[f"blk.{il}.ffn_{kind}_exps.weight"]
                assert t["shape"][2] == n_exp
                parts.append((kind, t, t["size"] // n_exp, srcs[p]))
            blob = sum(p[2] for p in parts)
            blob_padded = (blob + PAGE - 1) // PAGE * PAGE
            base = pad_to(dst, PAGE)
            layer = {"layer": il, "offset": base, "blob_size": blob_padded}
            inner = 0
            for kind, t, esz, _ in parts:
                layer[kind] = {"type": type_name(t["type"]), "shape": t["shape"][:2], "offset": inner,
                               "size": esz, "tensor_size": t["size"]}
                inner += esz
            hs = {kind: hashlib.sha256() for kind, _, _, _ in parts} if do_hash else None
            # interleave: expert e's gate | up | down, each read from the split that holds its tensor
            for e in range(n_exp):
                for kind, t, esz, src in parts:
                    src.seek(t["offset"] + e * esz)
                    b = src.read(esz)
                    dst.write(b)
                    if hs:
                        hs[kind].update(b)
                if blob_padded != blob:
                    dst.write(b"\0" * (blob_padded - blob))
            if hs:
                for kind in hs:
                    layer[kind]["sha256"] = hs[kind].hexdigest()
            manifest["experts"]["layers"].append(layer)
            print(f"  experts layer {il}: blob {blob_padded}", flush=True)
    print(f"experts.bin done in {time.time() - t0:.0f}s", flush=True)

    # n-gram table
    tn, pn = by_name[NGRAM]
    dim, rows = tn["shape"]
    row_size = tn["size"] // rows
    per_page = PAGE // row_size
    src = srcs[pn]
    with open(os.path.join(out, "ngram.bin"), "wb") as dst:
        h = hashlib.sha256() if do_hash else None
        src.seek(tn["offset"])
        page_pad = b"\0" * (PAGE - per_page * row_size)
        left = rows
        while left:
            n = min(left, per_page * 4096)
            b = src.read(n * row_size)
            if h:
                h.update(b)
            mv = memoryview(b)
            for i in range(0, n, per_page):
                k = min(per_page, n - i)
                dst.write(mv[i * row_size:(i + k) * row_size])
                dst.write(page_pad if k == per_page else b"\0" * (PAGE - k * row_size))
            left -= n
    manifest["ngram"] = {"file": "ngram.bin", "type": type_name(tn["type"]), "dim": dim, "rows": rows,
                         "row_size": row_size, "rows_per_page": per_page, "tensor_size": tn["size"]}
    if h:
        manifest["ngram"]["sha256"] = h.hexdigest()
    print(f"ngram.bin done in {time.time() - t0:.0f}s", flush=True)
    for f in srcs.values():
        f.close()

    write_tokenizer(g1, os.path.join(out, "tokenizer.bin"))
    # UTF-8 with LF line ends on every OS (Windows text mode would write CRLF in the local code page)
    with open(os.path.join(out, "chat_template.jinja"), "w", encoding="utf-8", newline="\n") as f:
        f.write(g1.kv.get("tokenizer.chat_template", ""))

    if do_hash:
        for fn in ("backbone.bin", "experts.bin", "ngram.bin", "tokenizer.bin"):
            manifest["files"][fn] = {"size": os.path.getsize(os.path.join(out, fn)),
                                     "sha256": file_sha256(os.path.join(out, fn))}
            print(f"hashed {fn}", flush=True)
    else:
        for fn in ("backbone.bin", "experts.bin", "ngram.bin", "tokenizer.bin"):
            manifest["files"][fn] = {"size": os.path.getsize(os.path.join(out, fn))}

    with open(os.path.join(out, "manifest.json"), "w", encoding="utf-8", newline="\n") as f:
        json.dump(manifest, f, indent=1)
    print(f"done in {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
