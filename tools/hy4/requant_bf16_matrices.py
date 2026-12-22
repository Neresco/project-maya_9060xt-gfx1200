"""Requantize a Hy4-flash GGUF's BF16 matrices to Q8_0 for maya-hy4.

    python tools/hy4/requant_bf16_matrices.py FILE [--keep-output]

maya-hy4 uploads the attention matrices directly and refuses F32 / BF16 / F16 / F8
there; it wants ggml block types.  Some third-party Q6_K builds leave those
matrices (and the shared expert's) in BF16.  This tool rewrites those tensors as
Q8_0 (the same values to within Q8_0's rounding), leaves the Q6_K experts, F32
norms, BF16 output head and every metadata field alone, and writes a new GGUF
with updated tensor types and offsets.  The original file is replaced only
after the new one has been fully written and re-read.
"""
from __future__ import annotations

import argparse
import pathlib
import struct
import sys

import numpy as np


ALIGN = 32
VALUE_FMT = {0: "B", 1: "b", 2: "H", 3: "h", 4: "I", 5: "i", 6: "f", 7: "?", 10: "Q", 11: "q", 12: "d"}
K_BLOCK = {8: 32, 10: 256, 11: 256, 12: 256, 13: 256, 14: 256}
BLOCK_BYTES = {8: 34, 10: 84, 11: 110, 12: 144, 13: 176, 14: 210}


def read_str(buf: bytes, at: int) -> tuple[str, int]:
    (n,) = struct.unpack_from("<Q", buf, at)
    at += 8
    return buf[at:at + n].decode("utf-8", "replace"), at + n


def skip_value(buf: bytes, at: int, typ: int) -> int:
    if typ in VALUE_FMT:
        return at + struct.calcsize("<" + VALUE_FMT[typ])
    if typ == 8:
        _, at = read_str(buf, at)
        return at
    if typ == 9:
        elem, n = struct.unpack_from("<IQ", buf, at)
        at += 12
        for _ in range(n):
            at = skip_value(buf, at, elem)
        return at
    raise SystemExit(f"GGUF metadata type {typ}: cannot skip it")


def parse_header(hdr: bytes):
    """(infos, end) - infos are (name, typ, dims, relative_off, type_pos, off_pos); end is after the infos."""
    version, nt, nkv = struct.unpack_from("<IQQ", hdr, 4)
    if version != 3:
        raise SystemExit(f"GGUF version {version}: expected 3")
    at = 4 + 4 + 8 + 8
    for _ in range(nkv):
        _, at = read_str(hdr, at)
        (typ,) = struct.unpack_from("<I", hdr, at)
        at += 4
        at = skip_value(hdr, at, typ)
    infos = []
    for _ in range(nt):
        name, at = read_str(hdr, at)
        (nd,) = struct.unpack_from("<I", hdr, at)
        at += 4
        dims = list(struct.unpack_from("<%dQ" % nd, hdr, at))
        at += 8 * nd
        type_pos = at
        (typ,) = struct.unpack_from("<I", hdr, at)
        at += 4
        off_pos = at
        (off,) = struct.unpack_from("<Q", hdr, at)
        at += 8
        infos.append((name, typ, dims, off, type_pos, off_pos))
    return infos, at


def tensor_bytes(typ: int, dims: list[int]) -> int:
    n = int(np.prod(dims, dtype=np.uint64))
    if typ in K_BLOCK:
        if dims[0] % K_BLOCK[typ]:
            raise SystemExit(f"a type {typ} row of {dims[0]} values is not whole blocks")
        return dims[0] // K_BLOCK[typ] * BLOCK_BYTES[typ] * int(np.prod(dims[1:], dtype=np.uint64))
    per = {0: 4, 1: 2, 30: 2, 43: 1}.get(typ)
    if per is None:
        raise SystemExit(f"tensor type {typ}: cannot size it")
    return n * per


def bf16_to_q8(chunk: bytes) -> bytes:
    """ggml Q8_0: per 32 values one F16 scale (max / 127) and 32 signed bytes."""
    values = np.frombuffer(chunk, dtype="<u2").astype(np.uint32) << np.uint32(16)
    f = values.view(np.float32).astype(np.float64)
    if f.size % 32:
        raise SystemExit(f"{f.size} BF16 values: not whole Q8_0 blocks")
    blocks = f.reshape(-1, 32)
    scale = np.max(np.abs(blocks), axis=1) / 127.0
    scale16 = scale.astype(np.float16)
    safe = np.where(scale16[:, None] == 0, 1.0, scale16[:, None].astype(np.float64))
    q = np.rint(blocks / safe).clip(-127, 127).astype(np.int8)
    q[scale16 == 0] = 0
    out = np.empty((blocks.shape[0], 34), dtype=np.uint8)
    out[:, :2] = scale16.view(np.uint16).astype("<u2").view(np.uint8).reshape(-1, 2)
    out[:, 2:] = q.view(np.uint8).reshape(blocks.shape[0], 32)
    return out.tobytes()


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("file", type=pathlib.Path, help="the GGUF to rewrite")
    ap.add_argument("--keep-output", action="store_true", help="also requantize the BF16 output head")
    a = ap.parse_args()

    src = a.file.resolve()
    dst = src.with_name(src.name + ".q8-tmp")
    with src.open("rb") as f:
        if f.read(4) != b"GGUF":
            raise SystemExit(f"{src}: not a GGUF")
        version, nt, nkv = struct.unpack("<IQQ", f.read(20))
        if version != 3:
            raise SystemExit(f"{src}: GGUF version {version}, expected 3")
        # The header (KVs + tensor infos) is a few MB even with a 120k-token vocabulary.
        f.seek(0)
        probe = f.read(1 << 24)
        infos, hdr_end = parse_header(probe)
        data_start = (hdr_end + ALIGN - 1) // ALIGN * ALIGN
        hdr = bytearray(probe[:data_start])
        infos, hdr_end = parse_header(hdr)
        if hdr_end > data_start:
            raise SystemExit(f"{src}: tensor infos run past the header")

        plan = []
        converted = 0
        new_off = data_start
        for name, typ, dims, off, tp, op in infos:
            new_off += (-new_off) % ALIGN
            change = typ == 30 and len(dims) >= 2 and dims[0] % 32 == 0 and \
                     (name != "output.weight" or a.keep_output)
            new_type = 8 if change else typ
            old_size = tensor_bytes(typ, dims)
            new_size = tensor_bytes(new_type, dims) if change else old_size
            hdr[tp:tp + 4] = struct.pack("<I", new_type)
            hdr[op:op + 8] = struct.pack("<Q", new_off - data_start)
            plan.append((name, typ, dims, data_start + off, new_off, new_type, old_size, new_size))
            converted += bool(change)
            new_off += new_size
        if not converted:
            raise SystemExit(f"{src}: no BF16 matrices to requantize")

        with dst.open("wb") as out:
            out.write(hdr)
            for name, typ, dims, off, noff, ntyp, old_size, new_size in plan:
                out.write(b"\0" * ((-out.tell()) % ALIGN))
                if out.tell() != noff:
                    raise SystemExit(f"offset mismatch for {name}: {out.tell()} != {noff}")
                f.seek(off)
                old = f.read(old_size)
                if len(old) != old_size:
                    raise SystemExit(f"{src}: short read for {name}")
                out.write(bf16_to_q8(old) if ntyp == 8 and typ == 30 else old)
            if out.tell() != new_off:
                raise SystemExit(f"new file's size {out.tell()} != planned {new_off}")

    with dst.open("rb") as f:
        check, check_end = parse_header(f.read(data_start))
    if check_end > data_start or len(check) != len(plan) or any(
            c[1] != p[5] or c[3] != p[4] - data_start for c, p in zip(check, plan)):
        raise SystemExit(f"{dst}: rewritten tensor infos do not match the plan")
    dst.replace(src)
    print(f"{src}: requantized {converted} BF16 matrices to Q8_0; new size {new_off} bytes")
    return 0


if __name__ == "__main__":
    sys.exit(main())
