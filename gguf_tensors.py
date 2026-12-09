"""GGUF tensor table reader and MoE weight split.

gguf_metadata() in panel.py stops after the header KVs. Sizing an MoE launch needs the
tensor table that follows them: which tensors are routed experts (they can live in system
RAM with --cpu-moe / --n-cpu-moe) and which form the GPU hot path (attention, norms,
router, shared experts, output head).

Sizes come from the ggml type table (block size, bytes per block) times the element count.
A type this table does not know (a quant newer than this file) falls back to the distance
to the next tensor's data offset, which is exact up to alignment padding.
"""
from __future__ import annotations

import re
import struct
from pathlib import Path

# ggml_type id -> (elements per block, bytes per block). Mirrors ggml.h / gguf-py
# GGML_QUANT_SIZES. Ids 4, 5 (Q4_2/Q4_3) and 31-33 (Q4_0_4_4 etc.) were removed upstream.
GGML_TYPE_SIZES: dict[int, tuple[int, int]] = {
    0: (1, 4),       # F32
    1: (1, 2),       # F16
    2: (32, 18),     # Q4_0
    3: (32, 20),     # Q4_1
    6: (32, 22),     # Q5_0
    7: (32, 24),     # Q5_1
    8: (32, 34),     # Q8_0
    9: (32, 36),     # Q8_1
    10: (256, 84),   # Q2_K
    11: (256, 110),  # Q3_K
    12: (256, 144),  # Q4_K
    13: (256, 176),  # Q5_K
    14: (256, 210),  # Q6_K
    15: (256, 292),  # Q8_K
    16: (256, 66),   # IQ2_XXS
    17: (256, 74),   # IQ2_XS
    18: (256, 98),   # IQ3_XXS
    19: (256, 50),   # IQ1_S
    20: (32, 18),    # IQ4_NL
    21: (256, 110),  # IQ3_S
    22: (256, 82),   # IQ2_S
    23: (256, 136),  # IQ4_XS
    24: (1, 1),      # I8
    25: (1, 2),      # I16
    26: (1, 4),      # I32
    27: (1, 8),      # I64
    28: (1, 8),      # F64
    29: (256, 56),   # IQ1_M
    30: (1, 2),      # BF16
    34: (256, 54),   # TQ1_0
    35: (256, 66),   # TQ2_0
    39: (32, 17),    # MXFP4
}

# Routed experts: ffn_gate_exps / ffn_up_exps / ffn_down_exps / ffn_gate_up_exps (and the
# ".ffn_.*_exps." pattern llama.cpp's own -ot examples use). Shared experts (_shexp) and the
# router (ffn_gate_inp) run on every token and belong to the hot path.
EXPERT_RE = re.compile(r"ffn_[a-z_]*_exps\b")
_BLK_RE = re.compile(r"^blk\.(\d+)\.")
# llama.cpp keeps input embeddings in host memory even at -ngl 99 (they are row lookups,
# not matmuls), so they never count against VRAM. Per-layer-input embeddings
# (per_layer_token_embd, Gemma-3n / Qwen4 PLE) can be the largest tensor in the file.
HOST_ONLY = {"token_embd.weight", "per_layer_token_embd.weight"}

_VALUE_SIZES = {0: 1, 1: 1, 2: 2, 3: 2, 4: 4, 5: 4, 6: 4, 7: 1, 10: 8, 11: 8, 12: 8}


def _skip_value(f, t: int) -> None:
    if t == 8:
        n, = struct.unpack("<Q", f.read(8))
        f.seek(n, 1)
    elif t == 9:
        et, = struct.unpack("<I", f.read(4))
        n, = struct.unpack("<Q", f.read(8))
        if et in _VALUE_SIZES:
            f.seek(n * _VALUE_SIZES[et], 1)
        else:
            for _ in range(n):
                _skip_value(f, et)
    elif t in _VALUE_SIZES:
        f.seek(_VALUE_SIZES[t], 1)
    else:
        raise ValueError(f"unknown gguf value type {t}")


def tensor_nbytes(ggml_type: int, shape: list[int]) -> int | None:
    """Bytes for one tensor from its ggml type and shape, or None for an unknown type."""
    ts = GGML_TYPE_SIZES.get(int(ggml_type))
    if not ts:
        return None
    n = 1
    for d in shape:
        n *= int(d)
    blk, size = ts
    return (n // blk) * size


def read_tensor_table(path: str | Path) -> list[dict]:
    """[{name, shape, type, offset, nbytes}] for every tensor in one GGUF file."""
    path = Path(path)
    file_size = path.stat().st_size
    out: list[dict] = []
    alignment = 32
    with open(path, "rb") as f:
        if f.read(4) != b"GGUF":
            raise ValueError("not a GGUF")
        version, = struct.unpack("<I", f.read(4))
        if version < 2:
            raise ValueError(f"gguf v{version} unsupported")
        n_tensors, n_kv = struct.unpack("<QQ", f.read(16))
        for _ in range(n_kv):
            klen, = struct.unpack("<Q", f.read(8))
            key = f.read(klen).decode("utf-8", "replace")
            t, = struct.unpack("<I", f.read(4))
            if key == "general.alignment" and t in (4, 5):
                alignment, = struct.unpack("<I", f.read(4))
            else:
                _skip_value(f, t)
        for _ in range(n_tensors):
            nlen, = struct.unpack("<Q", f.read(8))
            name = f.read(nlen).decode("utf-8", "replace")
            nd, = struct.unpack("<I", f.read(4))
            shape = list(struct.unpack(f"<{nd}Q", f.read(8 * nd))) if nd else []
            gtype, offset = struct.unpack("<IQ", f.read(12))
            out.append({"name": name, "shape": shape, "type": gtype, "offset": offset,
                        "nbytes": tensor_nbytes(gtype, shape)})
        data_start = f.tell()
    data_start += (-data_start) % max(1, alignment)
    # Unknown quant types: size = gap to the next tensor's data (or to EOF for the last).
    by_off = sorted(out, key=lambda r: r["offset"])
    for i, r in enumerate(by_off):
        if r["nbytes"] is None:
            end = by_off[i + 1]["offset"] if i + 1 < len(by_off) else max(0, file_size - data_start)
            r["nbytes"] = max(0, end - r["offset"])
    return out


def split_weights(tensors: list[dict]) -> dict:
    """Classify tensors into routed experts (may live in system RAM) vs the GPU hot path."""
    expert = hot = host = 0
    per_layer_expert: dict[int, int] = {}
    per_layer_hot: dict[int, int] = {}
    shexp = 0
    n_vocab = 0
    for t in tensors:
        nb = int(t.get("nbytes") or 0)
        name = t.get("name", "")
        if name in ("output.weight", "token_embd.weight") and len(t.get("shape") or []) == 2:
            n_vocab = max(n_vocab, int(t["shape"][1]))
        m = _BLK_RE.match(name)
        layer = int(m.group(1)) if m else None
        if name in HOST_ONLY or name.endswith("token_embd.weight"):
            host += nb
        elif EXPERT_RE.search(name):
            expert += nb
            if layer is not None:
                per_layer_expert[layer] = per_layer_expert.get(layer, 0) + nb
        else:
            hot += nb
            if "_shexp" in name:
                shexp += nb
            if layer is not None:
                per_layer_hot[layer] = per_layer_hot.get(layer, 0) + nb
    return {
        "expert_bytes": expert,
        "hot_bytes": hot,
        "host_only_bytes": host,
        "shared_expert_bytes": shexp,
        "per_layer_expert_bytes": [per_layer_expert.get(i, 0) for i in range(max(per_layer_expert, default=-1) + 1)],
        "per_layer_hot_bytes": [per_layer_hot.get(i, 0) for i in range(max(per_layer_hot, default=-1) + 1)],
        "n_vocab": n_vocab,
        "n_tensors": len(tensors),
    }


_cache: dict[tuple, dict] = {}


def weight_split(paths: list[str] | str) -> dict | None:
    """split_weights() over one GGUF or all shards of a split pack, cached by mtime+size.
    Returns None when the table cannot be read (missing file, truncated download)."""
    if isinstance(paths, (str, Path)):
        paths = [str(paths)]
    try:
        key = tuple((p, Path(p).stat().st_mtime_ns, Path(p).stat().st_size) for p in paths)
    except OSError:
        return None
    if key in _cache:
        return _cache[key]
    try:
        tensors: list[dict] = []
        for p in paths:
            tensors += read_tensor_table(p)
    except Exception:
        return None
    res = split_weights(tensors)
    if len(_cache) > 256:
        _cache.clear()
    _cache[key] = res
    return res
