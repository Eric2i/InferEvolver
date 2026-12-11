"""Minimal GGUF header reader: metadata and the tensor table (names, types, shapes, byte sizes)."""
import struct
from collections import namedtuple

# type id -> (name, bytes per block, elements per block)
TYPES = {
    0: ("F32", 4, 1), 1: ("F16", 2, 1), 2: ("Q4_0", 18, 32), 3: ("Q4_1", 20, 32), 6: ("Q5_0", 22, 32),
    7: ("Q5_1", 24, 32), 8: ("Q8_0", 34, 32), 9: ("Q8_1", 36, 32), 10: ("Q2_K", 84, 256), 11: ("Q3_K", 110, 256),
    12: ("Q4_K", 144, 256), 13: ("Q5_K", 176, 256), 14: ("Q6_K", 210, 256), 15: ("Q8_K", 292, 256),
    20: ("IQ4_NL", 18, 32), 23: ("IQ4_XS", 136, 256), 24: ("I8", 1, 1), 25: ("I16", 2, 1), 26: ("I32", 4, 1),
    27: ("I64", 8, 1), 28: ("F64", 8, 1), 30: ("BF16", 2, 1),
}
Tensor = namedtuple("Tensor", "name type shape nbytes offset")
_SCALAR = {0: "B", 1: "b", 2: "H", 3: "h", 4: "I", 5: "i", 6: "f", 7: "?", 10: "Q", 11: "q", 12: "d"}


def read(path):
    """Return (metadata dict, list of Tensor). Long arrays (e.g. the vocabulary) are summarised by length."""
    with open(path, "rb") as f:
        buf = f.read(64 << 20)  # headers are a few MB (vocab); read generously
    o = 0

    def rd(fmt):
        nonlocal o
        v = struct.unpack_from("<" + fmt, buf, o)
        o += struct.calcsize("<" + fmt)
        return v[0]

    def rstr():
        nonlocal o
        n = rd("Q")
        s = buf[o:o + n].decode("utf-8", "replace")
        o += n
        return s

    def rval(t):
        if t == 8:
            return rstr()
        if t == 9:
            at, n = rd("I"), rd("Q")
            vals = [rval(at) for _ in range(n)]
            return vals if n <= 64 else f"<array of {n}>"
        return rd(_SCALAR[t])

    if buf[:4] != b"GGUF":
        raise ValueError(f"{path} is not a GGUF file")
    o = 4
    rd("I")  # version
    n_tensors, n_kv = rd("Q"), rd("Q")
    meta = {}
    for _ in range(n_kv):
        k = rstr()
        meta[k] = rval(rd("I"))
    tensors = []
    for _ in range(n_tensors):
        name = rstr()
        shape = [rd("Q") for _ in range(rd("I"))]
        t, off = rd("I"), rd("Q")
        tname, bsz, bel = TYPES.get(t, (f"type{t}", 0, 1))
        n = 1
        for s in shape:
            n *= s
        tensors.append(Tensor(name, tname, shape, n // bel * bsz, off))
    return meta, tensors
