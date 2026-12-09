"""Minimal GGUF reader: metadata + tensor table. No dependencies.

Only reads the header, so it works on partially downloaded files.
"""
import struct
import sys

GGUF_MAGIC = b"GGUF"

# value types
T_UINT8, T_INT8, T_UINT16, T_INT16, T_UINT32, T_INT32, T_FLOAT32, T_BOOL, T_STRING, T_ARRAY, T_UINT64, T_INT64, T_FLOAT64 = range(13)
_SCALAR = {
    T_UINT8: "<B", T_INT8: "<b", T_UINT16: "<H", T_INT16: "<h", T_UINT32: "<I", T_INT32: "<i",
    T_FLOAT32: "<f", T_BOOL: "<?", T_UINT64: "<Q", T_INT64: "<q", T_FLOAT64: "<d",
}

# ggml types: (name, block size in elements, bytes per block)
GGML_TYPES = {
    0: ("F32", 1, 4), 1: ("F16", 1, 2), 2: ("Q4_0", 32, 18), 3: ("Q4_1", 32, 20),
    6: ("Q5_0", 32, 22), 7: ("Q5_1", 32, 24), 8: ("Q8_0", 32, 34), 9: ("Q8_1", 32, 36),
    10: ("Q2_K", 256, 84), 11: ("Q3_K", 256, 110), 12: ("Q4_K", 256, 144), 13: ("Q5_K", 256, 176),
    14: ("Q6_K", 256, 210), 15: ("Q8_K", 256, 292), 16: ("IQ2_XXS", 256, 66), 17: ("IQ2_XS", 256, 74),
    18: ("IQ3_XXS", 256, 98), 19: ("IQ1_S", 256, 50), 20: ("IQ4_NL", 32, 18), 21: ("IQ3_S", 256, 110),
    22: ("IQ2_S", 256, 82), 23: ("IQ4_XS", 256, 136), 24: ("I8", 1, 1), 25: ("I16", 1, 2),
    26: ("I32", 1, 4), 27: ("I64", 1, 8), 28: ("F64", 1, 8), 29: ("IQ1_M", 256, 56), 30: ("BF16", 1, 2),
}


def type_name(t):
    return GGML_TYPES.get(t, (f"TYPE{t}", 0, 0))[0]


def nbytes(t, n_elems):
    _, bs, bb = GGML_TYPES[t]
    assert n_elems % bs == 0, (t, n_elems)
    return n_elems // bs * bb


class Reader:
    def __init__(self, f):
        self.f = f

    def read(self, fmt):
        n = struct.calcsize(fmt)
        b = self.f.read(n)
        if len(b) != n:
            raise EOFError
        return struct.unpack(fmt, b)[0]

    def string(self):
        n = self.read("<Q")
        return self.f.read(n).decode("utf-8", errors="replace")

    def value(self, t):
        if t in _SCALAR:
            return self.read(_SCALAR[t])
        if t == T_STRING:
            return self.string()
        if t == T_ARRAY:
            et = self.read("<I")
            n = self.read("<Q")
            if et in _SCALAR:
                fmt = _SCALAR[et]
                sz = struct.calcsize(fmt)
                raw = self.f.read(sz * n)
                return list(struct.unpack("<" + fmt[1] * n, raw))
            return [self.value(et) for _ in range(n)]
        raise ValueError(f"bad gguf value type {t}")


class GGUF:
    """Parsed header. tensors: list of dicts with name, type, shape (ggml order), offset (absolute), size."""

    def __init__(self, path):
        self.path = path
        with open(path, "rb") as f:
            r = Reader(f)
            if f.read(4) != GGUF_MAGIC:
                raise ValueError(f"{path}: not a GGUF file")
            self.version = r.read("<I")
            n_tensors = r.read("<Q")
            n_kv = r.read("<Q")
            self.kv = {}
            for _ in range(n_kv):
                k = r.string()
                t = r.read("<I")
                self.kv[k] = r.value(t)
            self.tensors = []
            for _ in range(n_tensors):
                name = r.string()
                nd = r.read("<I")
                shape = [r.read("<Q") for _ in range(nd)]
                t = r.read("<I")
                off = r.read("<Q")
                self.tensors.append({"name": name, "type": t, "shape": shape, "rel_offset": off})
            align = self.kv.get("general.alignment", 32)
            pos = f.tell()
            self.data_start = (pos + align - 1) // align * align
        for t in self.tensors:
            n = 1
            for d in t["shape"]:
                n *= d
            t["n_elems"] = n
            t["size"] = nbytes(t["type"], n)
            t["offset"] = self.data_start + t["rel_offset"]


def main():
    g = GGUF(sys.argv[1])
    show_all = "--all" in sys.argv
    for k, v in g.kv.items():
        if isinstance(v, list) and len(v) > 16 and not show_all:
            v = f"[{len(v)} items] {v[:8]}..."
        elif isinstance(v, str) and len(v) > 200:
            v = v[:200] + "..."
        print(f"{k} = {v}")
    print(f"# {len(g.tensors)} tensors, data starts at {g.data_start}")
    for t in g.tensors:
        print(f"{t['name']:48s} {type_name(t['type']):8s} {str(t['shape']):28s} {t['size']:>12d}")


if __name__ == "__main__":
    main()
