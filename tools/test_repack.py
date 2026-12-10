"""Test repack.py on two tiny GGUF splits, without the real model.

    python3 tools/test_repack.py

The same tensors are repacked twice: once laid out like the real file (everything in split 1, the n-gram
table in split 2) and once shuffled across the splits (layer 1's experts and the n-gram table in split 1,
a backbone tensor in split 2). The packed files must be byte-identical, and every expert blob must hold
the right bytes.
"""
import json
import os
import struct
import subprocess
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
F32 = 0
ARCH = "qwen4exp"
N_LAYER, N_EXP, ROWS, COLS = 2, 4, 3, 8      # expert tensors: [COLS, ROWS, N_EXP] F32
NG_DIM, NG_ROWS = 18, 300                     # 72-byte rows, like the real IQ4_NL rows
TEMPLATE = "{%- for m in messages %}\n<|im_start|>{{ m.role }}\n{%- endfor %}\n# Grüße, 你好\n"


def gguf_bytes(kv, tensors, align=32):
    """A GGUF v3 file. kv: list of (key, type, value); tensors: list of (name, shape, data bytes)."""
    def s(x):
        b = x.encode()
        return struct.pack("<Q", len(b)) + b

    def val(t, v):
        if t == 4:   # uint32
            return struct.pack("<I", v)
        if t == 8:   # string
            return s(v)
        if t == 9:   # array of strings
            return struct.pack("<IQ", 8, len(v)) + b"".join(s(x) for x in v)
        raise ValueError(t)

    out = b"GGUF" + struct.pack("<IQQ", 3, len(tensors), len(kv))
    for k, t, v in kv:
        out += s(k) + struct.pack("<I", t) + val(t, v)
    off, infos, datas = 0, b"", []
    for name, shape, data in tensors:
        infos += s(name) + struct.pack("<I", len(shape)) + b"".join(struct.pack("<Q", d) for d in shape)
        infos += struct.pack("<IQ", F32, off)
        datas.append(data + b"\0" * ((-len(data)) % align))
        off += len(datas[-1])
    out += infos
    out += b"\0" * ((-len(out)) % align)
    return out + b"".join(datas)


def f32(values):
    return struct.pack(f"<{len(values)}f", *values)


def make_tensors():
    t = {}
    t["token_embd.weight"] = ([COLS, 10], f32([i * 0.5 for i in range(COLS * 10)]))
    for il in range(N_LAYER):
        t[f"blk.{il}.attn_norm.weight"] = ([COLS], f32([il + i for i in range(COLS)]))
        for k, kind in enumerate(("gate", "up", "down")):
            n = COLS * ROWS * N_EXP
            t[f"blk.{il}.ffn_{kind}_exps.weight"] = ([COLS, ROWS, N_EXP], f32([il * 1000 + k * 100 + i for i in range(n)]))
    t["per_layer_token_embd.weight"] = ([NG_DIM, NG_ROWS], f32([float(i) for i in range(NG_DIM * NG_ROWS)]))
    return t


def kv():
    return [("general.architecture", 8, ARCH), ("general.name", 8, "tiny"),
            (f"{ARCH}.block_count", 4, N_LAYER), (f"{ARCH}.expert_count", 4, N_EXP),
            ("tokenizer.ggml.tokens", 9, ["a", "b", "<|im_end|>"]), ("tokenizer.ggml.eos_token_id", 4, 2),
            ("tokenizer.ggml.merges", 9, ["a b"]), ("tokenizer.chat_template", 8, TEMPLATE)]


def repack(d, split1, split2, tensors):
    p1, p2, out = os.path.join(d, "s1.gguf"), os.path.join(d, "s2.gguf"), os.path.join(d, "out")
    with open(p1, "wb") as f:
        f.write(gguf_bytes(kv(), [(n, *tensors[n]) for n in split1]))
    with open(p2, "wb") as f:
        f.write(gguf_bytes([("general.architecture", 8, ARCH)], [(n, *tensors[n]) for n in split2]))
    r = subprocess.run([sys.executable, os.path.join(HERE, "repack.py"), p1, p2, out], capture_output=True, text=True)
    if r.returncode:
        raise SystemExit(f"repack failed:\n{r.stdout}\n{r.stderr}")
    files = {fn: open(os.path.join(out, fn), "rb").read()
             for fn in ("backbone.bin", "experts.bin", "ngram.bin", "tokenizer.bin", "chat_template.jinja")}
    return files, json.load(open(os.path.join(out, "manifest.json"), encoding="utf-8"))


def main():
    tensors = make_tensors()
    names = list(tensors)
    ng = "per_layer_token_embd.weight"
    real = ([n for n in names if n != ng], [ng])
    moved = [n for n in names if n.startswith("blk.1.ffn_")]
    shuffled = ([n for n in names if n not in moved and n != "blk.0.attn_norm.weight" and n != ng] + [ng],
                moved + ["blk.0.attn_norm.weight"])
    fails = 0
    with tempfile.TemporaryDirectory() as d1, tempfile.TemporaryDirectory() as d2:
        a, ma = repack(d1, *real, tensors)
        b, mb = repack(d2, *shuffled, tensors)
        for fn in a:
            if fn == "chat_template.jinja":
                continue
            if fn == "backbone.bin":
                # same tensors; their order follows the file layout, so compare per tensor
                ta = {t["name"]: a[fn][t["offset"]:t["offset"] + t["size"]] for t in ma["tensors"]}
                tb = {t["name"]: b[fn][t["offset"]:t["offset"] + t["size"]] for t in mb["tensors"]}
                ok = ta == tb and len(ta) == len(names) - 3 * N_LAYER - 1
            else:
                ok = a[fn] == b[fn]
            print(f"  {fn:14s} same with either split layout: {'ok' if ok else 'FAIL'}")
            fails += not ok
        # expert blob e of layer il: gate | up | down slices of expert e
        blob = ma["experts"]["layers"][0]["blob_size"]
        esz = COLS * ROWS * 4
        bad = 0
        for il in range(N_LAYER):
            base = ma["experts"]["layers"][il]["offset"]
            for e in range(N_EXP):
                for k, kind in enumerate(("gate", "up", "down")):
                    want = tensors[f"blk.{il}.ffn_{kind}_exps.weight"][1][e * esz:(e + 1) * esz]
                    got = a["experts.bin"][base + e * blob + k * esz:base + e * blob + (k + 1) * esz]
                    bad += want != got
        print(f"  expert blobs hold gate | up | down of the right expert: {'ok' if not bad else f'FAIL ({bad})'}")
        fails += bad != 0
        # the template is written byte for byte as UTF-8 with LF line ends, also on Windows
        ok = a["chat_template.jinja"] == TEMPLATE.encode("utf-8")
        print(f"  chat template is the GGUF's, UTF-8 with LF line ends: {'ok' if ok else 'FAIL'}")
        fails += not ok
        if ma["experts"] != mb["experts"] or ma["ngram"] != mb["ngram"]:
            print("  manifest expert / n-gram layout differs between layouts: FAIL")
            fails += 1
    print("repack tests passed" if not fails else f"repack tests FAILED ({fails})")
    return 1 if fails else 0


if __name__ == "__main__":
    sys.exit(main())
