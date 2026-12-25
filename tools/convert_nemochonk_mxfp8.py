#!/usr/bin/env python3
"""Selective MXFP8 converter for a NemoChonk GGUF file.

This is a GGUF-to-GGUF rewrite that follows the NemoChonk tensor selection and MXFP8 rounding rules of Basalt's
converter (tools/convert/checkpoint_mistral5.py: `mxfp8_scaled`, `mxfp8_own`, and the tensor groups in `Plan`;
tools/convert/checkpoint_experts.py: `mxfp8_matrix`; tools/convert/fp8_fp4_codecs.py: `_e4m3_f32_into`), adapted to
RustingStrata's GGUF tensor names and its on-disk MXFP8 layout.

Basalt notice:
MIT License, Copyright (c) 2026 Jesus Gulfo
Permission is hereby granted, free of charge, to any person obtaining a copy of this software and associated
documentation files (the "Software"), to deal in the Software without restriction, including without limitation the
rights to use, copy, modify, merge, publish, distribute, sublicense, and/or sell copies of the Software, and to permit
persons to whom the Software is furnished to do so, subject to the following conditions:
The above copyright notice and this permission notice shall be included in all copies or substantial portions of the
Software.
THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO THE
WARRANTIES OF MERCHANTABILITY, FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE AUTHORS OR
COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR
OTHERWISE, ARISING FROM, OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE SOFTWARE.

On-disk MXFP8 format (RustingStrata extension, ggml type 141, not upstream ggml type 46):
  per 32 values: one E8M0 scale byte `e` (scale 2^(e - 127), e = 0 is 2^-127), then 32 OCP E4M3 code bytes.
This is the layout RustingStrata's CPU and Vulkan kernels already read; Basalt's type 46 packs four scales followed
by 128 codes (132 bytes per 128 values) and is not interchangeable.

Routing rules and scale sources:
  - output head and recurrent (DeltaProduct) attn_q/k/v/gate/output: MXFP8 with Basalt's own scale (`mxfp8_own`,
    the smallest power-of-two scale per 32 values that keeps the largest magnitude within E4M3's 448).
  - sparse-attention projections, indexer queries, shared experts, dense MLPs and the MTP projection: MXFP8 under
    the source checkpoint's block-32 scales when the GGUF carries them (stem `.qscale_weight`, F32, dims
    [cols / 32, rows], positive powers of two). When they are absent, a matrix whose every block is exactly
    E4M3 times a power of two is repacked bit-exactly (its values survive; its codes need not equal the codes a
    Basalt pack would carry under the original scales). A matrix off that grid with no original scales is rounded
    with own scales, a deviation from Basalt's profile; the dry-run names these tensors and conversion requires
    `--allow-own-scales` and writes profile `nemochonk-mxfp8-own-v1`.
  - everything else (routers, latent projections, decay/beta, indexer keys and weights, embedding, norms, biases,
    convolutions, residual parameters, routed MXFP4 experts): copied byte for byte, unchanged.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import shutil
import struct
import sys
import tempfile
import time
from dataclasses import dataclass, field

import numpy as np

CONVERTER_NAME = "convert_nemochonk_mxfp8.py"
CONVERTER_VERSION = 1
PROFILE = "nemochonk-mxfp8-v1"
PROFILE_OWN = "nemochonk-mxfp8-own-v1"
FORMAT_DESCRIPTION = ("ggml type 141 (RustingStrata extension): one E8M0 scale byte then 32 E4M3 code bytes "
                      "per 32 values")
GGML_TYPE_F32 = 0
GGML_TYPE_BF16 = 30
GGML_TYPE_MXFP4 = 39
GGML_TYPE_MXFP8 = 141

# id -> (name, elements per block, bytes per block). Mirrors src/quant/mod.rs GgmlType.
TYPE_TABLE = {
    0: ("F32", 1, 4), 1: ("F16", 1, 2), 30: ("BF16", 1, 2), 43: ("F8_E4M3", 1, 1),
    41: ("Q1_0", 128, 18), 42: ("Q2_0", 64, 18), 142: ("PQ2_0", 128, 34),
    34: ("TQ1_0", 128, 54), 35: ("TQ2_0", 128, 66), 143: ("PTQ1_0", 128, 28), 144: ("TQ2_T", 128, 34),
    145: ("TQK6", 128, 26), 146: ("TQK7", 128, 30),
    2: ("Q4_0", 32, 18), 3: ("Q4_1", 32, 20), 6: ("Q5_0", 32, 22), 7: ("Q5_1", 32, 24),
    8: ("Q8_0", 32, 34), 9: ("Q8_1", 32, 36), 10: ("Q2_K", 256, 84), 11: ("Q3_K", 256, 110),
    12: ("Q4_K", 256, 144), 13: ("Q5_K", 256, 176), 14: ("Q6_K", 256, 210), 15: ("Q8_K", 256, 292),
    16: ("IQ2_XXS", 256, 66), 17: ("IQ2_XS", 256, 74), 18: ("IQ3_XXS", 256, 98), 19: ("IQ1_S", 256, 50),
    20: ("IQ4_NL", 32, 18), 21: ("IQ3_S", 256, 110), 22: ("IQ2_S", 256, 82), 23: ("IQ4_XS", 256, 136),
    29: ("IQ1_M", 256, 56), 39: ("MXFP4", 32, 17), 40: ("NVFP4", 64, 36), 141: ("MXFP8", 32, 33),
}
KNOWN_UNCHANGED_SUFFIXES = {
    "attn_norm.weight", "ffn_norm.weight",
    "hc_attn_read.weight", "hc_attn_write.weight", "hc_attn_mix.weight",
    "hc_ffn_read.weight", "hc_ffn_write.weight", "hc_ffn_mix.weight", "hc_moe_read.weight",
    "ssm_alpha.weight", "ssm_beta.weight", "ssm_conv1d.weight", "ssm_a.weight", "ssm_dt.bias", "ssm_norm.weight",
    "indexer.attn_k.weight", "indexer.proj.weight", "indexer.q_norm.weight", "indexer.q_norm.bias",
    "indexer.k_norm.weight", "indexer.k_norm.bias",
    "ffn_gate_inp.weight", "exp_probs_b.bias", "ffn_latent_down.weight", "ffn_latent_up.weight",
    "ffn_routed_norm.weight", "ffn_pre_exp_norm.weight", "ffn_up_exps.weight", "ffn_down_exps.weight",
    "nextn.enorm.weight", "nextn.hnorm.weight", "nextn.shared_head_norm.weight",
}
TARGET_SUFFIXES = {
    "attn_q.weight", "attn_k.weight", "attn_v.weight", "attn_gate.weight", "attn_output.weight",
    "indexer.attn_q_b.weight", "ffn_up_shexp.weight", "ffn_down_shexp.weight",
    "ffn_up.weight", "ffn_down.weight", "nextn.eh_proj.weight",
}
GLOBAL_UNCHANGED = {"token_embd.weight", "output_norm.weight", "hc_head_read.weight"}
SCALE_SUFFIXES = (".qscale_weight", ".qscale", ".weight_scale")
MAX_HEADER_BYTES = 1 << 31


class ConvertError(Exception):
    pass


@dataclass
class KVEntry:
    key: str
    key_raw: bytes
    vtype: int
    entry_start: int
    val_start: int
    entry_end: int
    value: object = None


@dataclass
class TensorInfo:
    name: str
    name_raw: bytes
    dims: tuple[int, ...]
    ty: int
    offset: int
    nbytes: int


@dataclass
class GGUF:
    path: str
    size: int
    version: int
    alignment: int
    entries: list[KVEntry]
    tensors: list[TensorInfo]
    by_name: dict[str, TensorInfo]
    header_end: int
    data_start: int
    meta: dict[str, object] = field(default_factory=dict)


@dataclass
class TensorPlan:
    name: str
    dims: tuple[int, ...]
    src_ty: int
    dst_ty: int
    src_off: int
    src_bytes: int
    dst_off: int = 0
    dst_bytes: int = 0
    role: str = "unchanged"
    group: str = "unchanged"
    target_rule: str | None = None
    scale_source: str | None = None
    original_scale: str | None = None
    exact_grid: bool | None = None
    notes: str = ""
    source_sha256: str | None = None
    target_sha256: str | None = None

    def to_dict(self) -> dict:
        d = {
            "name": self.name, "dims": list(self.dims),
            "source_type": type_name(self.src_ty), "source_type_id": self.src_ty,
            "target_type": type_name(self.dst_ty), "target_type_id": self.dst_ty,
            "source_offset": self.src_off, "source_bytes": self.src_bytes,
            "target_offset": self.dst_off, "target_bytes": self.dst_bytes,
            "role": self.role, "group": self.group,
        }
        if self.target_rule is not None:
            d["target_rule"] = self.target_rule
            d["scale_source"] = self.scale_source
            d["original_scale"] = self.original_scale
            d["exact_grid"] = self.exact_grid
        if self.notes:
            d["notes"] = self.notes
        if self.source_sha256 is not None:
            d["source_sha256"] = self.source_sha256
        if self.target_sha256 is not None:
            d["target_sha256"] = self.target_sha256
        return d


@dataclass
class Plan:
    src: GGUF
    targets: dict[str, dict]
    scale_candidates: dict[str, str | None]
    tensors: list[TensorPlan]
    meta_desc: list[tuple]
    profile: str
    scale_counts: dict[str, int]
    missing_original_scales: list[str]
    deviations: list[str]
    unknown_unchanged: list[str]
    output_header: bytes = b""
    expected_size: int = 0
    out_data_start: int = 0
    source_header_sha256: str = ""
    output_header_sha256: str = ""
    converted_count: int = 0
    unchanged_count: int = 0


def type_name(ty: int) -> str:
    return TYPE_TABLE.get(ty, (f"type{ty}",))[0]


def align_up(n: int, a: int) -> int:
    return (n + a - 1) // a * a


def _read_exact(f, n: int, size: int, what: str) -> bytes:
    if n < 0 or f.tell() + n > size:
        raise ConvertError(f"GGUF truncated while reading {what}")
    b = f.read(n)
    if len(b) != n:
        raise ConvertError(f"GGUF truncated while reading {what}")
    return b


def _read_str_raw(f, size: int, what: str) -> bytes:
    n = struct.unpack("<Q", _read_exact(f, 8, size, what + " length"))[0]
    return _read_exact(f, n, size, what)


def _u32(f, size: int, what: str) -> int:
    return struct.unpack("<I", _read_exact(f, 4, size, what))[0]


def _u64(f, size: int, what: str) -> int:
    return struct.unpack("<Q", _read_exact(f, 8, size, what))[0]


FIXED_SIZES = {0: 1, 1: 1, 2: 2, 3: 2, 4: 4, 5: 4, 6: 4, 7: 1, 10: 8, 11: 8, 12: 8}


def _skip_value(f, t: int, size: int, depth: int = 0) -> None:
    if depth > 8:
        raise ConvertError("GGUF metadata array nested too deeply")
    if t in FIXED_SIZES:
        _read_exact(f, FIXED_SIZES[t], size, "metadata value")
        return
    if t == 8:
        n = _u64(f, size, "string length")
        _read_exact(f, n, size, "metadata string")
        return
    if t == 9:
        et = _u32(f, size, "array element type")
        n = _u64(f, size, "array length")
        remaining = size - f.tell()
        if et in FIXED_SIZES:
            total = n * FIXED_SIZES[et]
            if total > remaining:
                raise ConvertError("GGUF metadata array past end of file")
            f.seek(total, 1)
            return
        if et == 8:
            if n > remaining // 8:
                raise ConvertError("GGUF metadata string array past end of file")
            for _ in range(n):
                ln = _u64(f, size, "string length")
                _read_exact(f, ln, size, "metadata string")
            return
        for _ in range(n):
            _skip_value(f, et, size, depth + 1)
        return
    raise ConvertError(f"unknown GGUF metadata value type {t}")


def _read_value(f, t: int, size: int, depth: int = 0):
    if depth > 8:
        raise ConvertError("GGUF metadata array nested too deeply")
    if t in (0, 7):
        return _read_exact(f, 1, size, "metadata value")[0]
    if t == 1:
        return struct.unpack("<b", _read_exact(f, 1, size, "metadata value"))[0]
    if t == 2:
        return struct.unpack("<H", _read_exact(f, 2, size, "metadata value"))[0]
    if t == 3:
        return struct.unpack("<h", _read_exact(f, 2, size, "metadata value"))[0]
    if t == 4:
        return struct.unpack("<I", _read_exact(f, 4, size, "metadata value"))[0]
    if t == 5:
        return struct.unpack("<i", _read_exact(f, 4, size, "metadata value"))[0]
    if t == 6:
        return struct.unpack("<f", _read_exact(f, 4, size, "metadata value"))[0]
    if t == 10:
        return struct.unpack("<Q", _read_exact(f, 8, size, "metadata value"))[0]
    if t == 11:
        return struct.unpack("<q", _read_exact(f, 8, size, "metadata value"))[0]
    if t == 12:
        return struct.unpack("<d", _read_exact(f, 8, size, "metadata value"))[0]
    if t == 8:
        raw = _read_str_raw(f, size, "metadata string")
        try:
            return raw.decode("utf-8")
        except UnicodeDecodeError as e:
            raise ConvertError(f"invalid UTF-8 in GGUF metadata string: {e}") from None
    if t == 9:
        et = _u32(f, size, "array element type")
        n = _u64(f, size, "array length")
        remaining = size - f.tell()
        if et in FIXED_SIZES and n * FIXED_SIZES[et] > remaining:
            raise ConvertError("GGUF metadata array past end of file")
        if et == 8 and n > remaining // 8:
            raise ConvertError("GGUF metadata string array past end of file")
        if n > (1 << 24) and et in (8, 9):
            raise ConvertError("GGUF metadata array too large to parse")
        return [_read_value(f, et, size, depth + 1) for _ in range(n)]
    raise ConvertError(f"unknown GGUF metadata value type {t}")


def _parse_needed(key: str) -> bool:
    return (key.startswith("nemochonk.") or key.startswith("split.") or key.startswith("general.")
            or key in ("general.architecture", "general.alignment"))


def parse_gguf(path: str) -> GGUF:
    try:
        st = os.stat(path)
    except OSError as e:
        raise ConvertError(f"cannot stat {path}: {e}") from None
    if not os.path.isfile(path):
        raise ConvertError(f"{path} is not a regular file")
    size = st.st_size
    with open(path, "rb") as f:
        magic = _read_exact(f, 4, size, "GGUF magic")
        if magic != b"GGUF":
            raise ConvertError(f"{path}: not a GGUF file")
        version = _u32(f, size, "GGUF version")
        if version not in (2, 3):
            raise ConvertError(f"{path}: unsupported GGUF version {version}")
        n_tensors = _u64(f, size, "tensor count")
        n_kv = _u64(f, size, "metadata count")
        if n_tensors == 0 or n_tensors > 1_000_000:
            raise ConvertError(f"{path}: implausible tensor count {n_tensors}")
        if n_kv > 1_000_000:
            raise ConvertError(f"{path}: implausible metadata count {n_kv}")
        entries: list[KVEntry] = []
        seen_keys: set[str] = set()
        for _ in range(n_kv):
            entry_start = f.tell()
            key_raw = _read_str_raw(f, size, "metadata key")
            try:
                key = key_raw.decode("utf-8")
            except UnicodeDecodeError as e:
                raise ConvertError(f"invalid UTF-8 in metadata key: {e}") from None
            if key in seen_keys:
                raise ConvertError(f"duplicate metadata key {key}")
            seen_keys.add(key)
            vtype = _u32(f, size, "metadata value type")
            val_start = f.tell()
            if _parse_needed(key):
                value = _read_value(f, vtype, size)
            else:
                value = None
                _skip_value(f, vtype, size)
            entry_end = f.tell()
            entries.append(KVEntry(key, key_raw, vtype, entry_start, val_start, entry_end, value))
            if entry_end > MAX_HEADER_BYTES:
                raise ConvertError(f"{path}: GGUF header larger than {MAX_HEADER_BYTES} bytes")
        meta = {e.key: e.value for e in entries if e.value is not None or e.key == "general.architecture"}
        alignment = meta.get("general.alignment", 32)
        if not isinstance(alignment, int) or isinstance(alignment, bool) or alignment <= 0 or alignment > (1 << 20):
            raise ConvertError(f"{path}: invalid general.alignment {alignment!r}")
        tensors: list[TensorInfo] = []
        by_name: dict[str, TensorInfo] = {}
        for _ in range(n_tensors):
            name_raw = _read_str_raw(f, size, "tensor name")
            try:
                name = name_raw.decode("utf-8")
            except UnicodeDecodeError as e:
                raise ConvertError(f"invalid UTF-8 in tensor name: {e}") from None
            if name in by_name:
                raise ConvertError(f"duplicate tensor {name}")
            nd = _u32(f, size, "tensor dimensions")
            if nd == 0 or nd > 8:
                raise ConvertError(f"{name}: invalid dimension count {nd}")
            dims = tuple(_u64(f, size, f"{name} dimension") for _ in range(nd))
            if any(d == 0 for d in dims):
                raise ConvertError(f"{name}: zero dimension in {dims}")
            ty = _u32(f, size, f"{name} type")
            off = _u64(f, size, f"{name} offset")
            if ty not in TYPE_TABLE:
                raise ConvertError(f"{name}: unsupported GGUF tensor type id {ty}")
            tname, elems, bbytes = TYPE_TABLE[ty]
            if dims[0] % elems != 0:
                raise ConvertError(f"{name}: {dims[0]} values in a row is not a multiple of {tname}'s block of {elems}")
            row_bytes = dims[0] // elems * bbytes
            nbytes = row_bytes * int(np.prod(dims[1:], dtype=np.int64)) if len(dims) > 1 else row_bytes
            if off % alignment != 0:
                raise ConvertError(f"{name}: tensor offset {off} is not aligned to {alignment}")
            t = TensorInfo(name, name_raw, dims, ty, off, int(nbytes))
            tensors.append(t)
            by_name[name] = t
        header_end = f.tell()
        data_start = align_up(header_end, alignment)
        if data_start > size:
            raise ConvertError(f"{path}: GGUF tensor data starts past end of file")
        ranges = []
        for t in tensors:
            start = data_start + t.offset
            end = start + t.nbytes
            if start < data_start or end < start or end > size:
                raise ConvertError(f"{t.name}: tensor data past end of file")
            ranges.append((start, end, t.name))
        ranges.sort()
        for i in range(1, len(ranges)):
            if ranges[i][0] < ranges[i - 1][1]:
                raise ConvertError(f"tensors {ranges[i - 1][2]} and {ranges[i][2]} overlap")
        return GGUF(os.path.abspath(path), size, version, alignment, entries, tensors, by_name,
                    header_end, data_start, meta)


def _meta_int(meta: dict, key: str, required: bool = True, default=None) -> int:
    if key not in meta or meta[key] is None:
        if required:
            raise ConvertError(f"missing metadata {key}")
        return default
    v = meta[key]
    if isinstance(v, bool) or not isinstance(v, int):
        raise ConvertError(f"metadata {key} is not an integer: {v!r}")
    return int(v)


def _meta_str(meta: dict, key: str, required: bool = True) -> str | None:
    if key not in meta or meta[key] is None:
        if required:
            raise ConvertError(f"missing metadata {key}")
        return None
    v = meta[key]
    if not isinstance(v, str):
        raise ConvertError(f"metadata {key} is not a string: {v!r}")
    return v


def _meta_per_block(meta: dict, key: str, n_block: int) -> list[int]:
    if key not in meta or meta[key] is None:
        raise ConvertError(f"missing metadata {key}")
    v = meta[key]
    if isinstance(v, list):
        if len(v) != n_block:
            raise ConvertError(f"metadata {key} has {len(v)} entries for {n_block} blocks")
        if any(isinstance(x, bool) or not isinstance(x, int) for x in v):
            raise ConvertError(f"metadata {key} is not an integer array")
        return [int(x) for x in v]
    if isinstance(v, bool) or not isinstance(v, int):
        raise ConvertError(f"metadata {key} is neither an integer nor an integer array")
    return [int(v)] * n_block


def _validate_arch_meta(meta: dict) -> dict:
    arch = _meta_str(meta, "general.architecture")
    if arch != "nemochonk":
        raise ConvertError(f"general.architecture is {arch!r}, expected 'nemochonk'")
    for k in ("split.count", "split.no", "split.tensors.count"):
        if k in meta and meta[k] not in (None, 0, 1):
            raise ConvertError(f"split GGUF ({k}={meta[k]!r}) is not supported; pass one complete single-file model")
    h = _meta_int(meta, "nemochonk.embedding_length")
    if h <= 0 or h % 32 != 0:
        raise ConvertError(f"nemochonk.embedding_length {h} is not a positive multiple of 32")
    n_block = _meta_int(meta, "nemochonk.block_count")
    if n_block <= 0:
        raise ConvertError("nemochonk.block_count must be positive")
    n_mtp = _meta_int(meta, "nemochonk.nextn_predict_layers", required=False, default=0)
    if n_mtp not in (0, 1):
        raise ConvertError(f"nemochonk.nextn_predict_layers {n_mtp} is not supported by this profile (expected 0 or 1)")
    if n_mtp >= n_block:
        raise ConvertError(f"{n_mtp} MTP blocks of {n_block}")
    n_layer = n_block - n_mtp
    kv = _meta_per_block(meta, "nemochonk.attention.head_count_kv", n_block)
    for x in kv:
        if x not in (0, 1):
            raise ConvertError(f"unsupported attention.head_count_kv {x} (this profile supports 0 or 1)")
    ff = _meta_per_block(meta, "nemochonk.feed_forward_length", n_block)
    ffe = _meta_per_block(meta, "nemochonk.expert_feed_forward_length", n_block)
    for il in range(n_block):
        if ff[il] < 0 or ffe[il] < 0:
            raise ConvertError(f"negative FFN width in block {il}")
        if ff[il] > 0 and ffe[il] > 0:
            raise ConvertError(f"block {il} has both a dense FFN and routed experts; this profile expects one")
    recurrent = [il for il in range(n_block) if kv[il] == 0]
    attention = [il for il in range(n_block) if kv[il] == 1]
    meta_out = dict(h=h, n_block=n_block, n_mtp=n_mtp, n_layer=n_layer, kv=kv, ff=ff, ffe=ffe)
    if attention:
        nh = _meta_int(meta, "nemochonk.attention.head_count")
        hd = _meta_int(meta, "nemochonk.attention.key_length")
        ih = _meta_int(meta, "nemochonk.attention.indexer.head_count")
        idim = _meta_int(meta, "nemochonk.attention.indexer.key_length")
        if min(nh, hd, ih, idim) <= 0:
            raise ConvertError("attention metadata dimensions must be positive")
        if (nh * hd) % 32 != 0 or hd % 32 != 0 or (ih * idim) % 32 != 0:
            raise ConvertError("attention projection widths must be multiples of 32")
        meta_out.update(nh=nh, hd=hd, ih=ih, idim=idim)
    if recurrent:
        ng = _meta_int(meta, "nemochonk.ssm.group_count")
        ds = _meta_int(meta, "nemochonk.ssm.state_size")
        inner = _meta_int(meta, "nemochonk.ssm.inner_size")
        conv = _meta_int(meta, "nemochonk.ssm.conv_kernel")
        if ng <= 0 or inner <= 0 or inner % ng != 0:
            raise ConvertError(f"invalid recurrent dimensions: group_count {ng}, inner_size {inner}")
        dv = inner // ng
        if ds != 128 or inner != 64 * ng or conv != 4 or dv <= 0 or dv > ds:
            raise ConvertError(f"unsupported NemoChonk recurrent layer: state_size {ds}, group_count {ng}, "
                               f"inner_size {inner}, conv_kernel {conv}")
        meta_out.update(ng=ng, ds=ds, dv=dv, conv=conv, householder=3)
    if _meta_int(meta, "nemochonk.hyper_connection.count", required=False, default=3) != 3:
        raise ConvertError("unsupported NemoChonk hyper_connection.count (expected 3)")
    if any(x > 0 for x in ffe):
        if _meta_int(meta, "nemochonk.expert_count") <= 0:
            raise ConvertError("invalid nemochonk.expert_count")
        if _meta_int(meta, "nemochonk.moe_latent_size") <= 0:
            raise ConvertError("invalid nemochonk.moe_latent_size")
        _meta_int(meta, "nemochonk.expert_used_count")
    return meta_out


def _expected_targets(src: GGUF, g: dict) -> tuple[dict[str, dict], set[str]]:
    h = g["h"]
    targets: dict[str, dict] = {}
    required_unchanged: set[str] = set(GLOBAL_UNCHANGED)
    vocab = None
    te = src.by_name.get("token_embd.weight")
    if te is not None:
        if len(te.dims) != 2 or te.dims[0] != h:
            raise ConvertError(f"token_embd.weight: dims {te.dims}, expected [{h}, vocab]")
        vocab = te.dims[1]
    else:
        raise ConvertError("missing tensor token_embd.weight")
    meta_vocab = _meta_int(src.meta, "nemochonk.vocab_size", required=False, default=vocab)
    if meta_vocab != vocab:
        raise ConvertError(f"nemochonk.vocab_size {meta_vocab} does not match token_embd vocab {vocab}")

    def add(name: str, dims: tuple[int, int], rule: str, group: str):
        if name in targets:
            raise ConvertError(f"duplicate target {name}")
        targets[name] = {"dims": dims, "rule": rule, "group": group, "role": group}

    add("output.weight", (h, vocab), "own", "output")
    for il in range(g["n_block"]):
        p = f"blk.{il}."
        is_mtp = il >= g["n_layer"]
        kv = g["kv"][il]
        ff, ffe = g["ff"][il], g["ffe"][il]
        if not is_mtp:
            required_unchanged.update({p + "attn_norm.weight", p + "hc_attn_read.weight", p + "hc_attn_write.weight",
                                       p + "hc_attn_mix.weight"})
        if kv == 0:
            ng, ds, dv = g["ng"], g["ds"], g["dv"]
            add(p + "attn_q.weight", (h, ng * ds), "own", "delta_q")
            add(p + "attn_k.weight", (h, ng * g["householder"] * ds), "own", "delta_k")
            add(p + "attn_v.weight", (h, ng * g["householder"] * dv), "own", "delta_v")
            add(p + "attn_gate.weight", (h, ng * dv), "own", "delta_gate")
            add(p + "attn_output.weight", (ng * dv, h), "own", "delta_out")
            if not is_mtp:
                required_unchanged.update({p + "ssm_alpha.weight", p + "ssm_beta.weight", p + "ssm_conv1d.weight",
                                           p + "ssm_a.weight", p + "ssm_dt.bias", p + "ssm_norm.weight"})
        else:
            nh, hd, ih, idim = g["nh"], g["hd"], g["ih"], g["idim"]
            add(p + "attn_q.weight", (h, nh * hd), "original", "attn_q")
            add(p + "attn_k.weight", (h, hd), "original", "attn_k")
            add(p + "attn_v.weight", (h, hd), "original", "attn_v")
            add(p + "attn_output.weight", (nh * hd, h), "original", "attn_out")
            add(p + "indexer.attn_q_b.weight", (h, ih * idim), "original", "indexer_q")
            if not is_mtp:
                required_unchanged.update({p + "indexer.attn_k.weight", p + "indexer.proj.weight",
                                           p + "indexer.q_norm.weight", p + "indexer.q_norm.bias",
                                           p + "indexer.k_norm.weight", p + "indexer.k_norm.bias"})
        if ffe > 0:
            add(p + "ffn_up_shexp.weight", (h, ffe), "original", "shexp_up")
            add(p + "ffn_down_shexp.weight", (ffe, h), "original", "shexp_down")
            if not is_mtp:
                required_unchanged.update({p + "ffn_norm.weight", p + "hc_ffn_read.weight", p + "hc_ffn_write.weight",
                                           p + "hc_ffn_mix.weight", p + "hc_moe_read.weight",
                                           p + "ffn_gate_inp.weight", p + "exp_probs_b.bias",
                                           p + "ffn_latent_down.weight", p + "ffn_latent_up.weight",
                                           p + "ffn_routed_norm.weight", p + "ffn_pre_exp_norm.weight",
                                           f"{p}ffn_up_exps.weight", f"{p}ffn_down_exps.weight"})
        elif ff > 0:
            add(p + "ffn_up.weight", (h, ff), "original", "dense_up")
            add(p + "ffn_down.weight", (ff, h), "original", "dense_down")
            if not is_mtp:
                required_unchanged.update({p + "ffn_norm.weight", p + "hc_ffn_read.weight", p + "hc_ffn_write.weight",
                                           p + "hc_ffn_mix.weight"})
        if is_mtp:
            add(p + "nextn.eh_proj.weight", (2 * h, h), "original", "mtp_eh_proj")
    for name in required_unchanged:
        if name not in src.by_name:
            raise ConvertError(f"missing mandatory tensor {name}")
    return targets, required_unchanged


def _check_unchanged_shapes(src: GGUF, g: dict, targets: dict[str, dict] | None = None) -> None:
    h = g["h"]
    n_expert = _meta_int(src.meta, "nemochonk.expert_count", required=False, default=0)
    latent = _meta_int(src.meta, "nemochonk.moe_latent_size", required=False, default=0)
    targets = targets or {}
    for t in src.tensors:
        name = t.name
        if name in targets:
            continue
        want = None
        if name == "output_norm.weight":
            want = (h,)
        elif name == "hc_head_read.weight":
            want = (3,)
        elif name.startswith("blk."):
            parts = name.split(".", 2)
            if len(parts) != 3 or parts[0] != "blk" or not parts[1].isdigit():
                continue
            il = int(parts[1])
            suffix = parts[2]
            if suffix in ("attn_norm.weight", "ffn_norm.weight", "ffn_pre_exp_norm.weight"):
                want = (h,)
            elif suffix in ("hc_attn_read.weight", "hc_attn_write.weight", "hc_ffn_read.weight", "hc_ffn_write.weight", "hc_moe_read.weight"):
                want = (3,)
            elif suffix in ("hc_attn_mix.weight", "hc_ffn_mix.weight"):
                want = (3, 3)
            elif suffix == "ssm_alpha.weight":
                want = (h, g["ng"])
            elif suffix == "ssm_beta.weight":
                want = (h, g["householder"] * g["ng"])
            elif suffix == "ssm_conv1d.weight":
                ch = g["ng"] * (g["ds"] + g["householder"] * (g["ds"] + g["dv"]))
                want = (g["conv"], ch)
            elif suffix in ("ssm_a.weight", "ssm_dt.bias"):
                want = (g["ng"],)
            elif suffix == "ssm_norm.weight":
                want = (g["ng"] * g["dv"],)
            elif suffix == "indexer.attn_k.weight":
                want = (h, g["idim"])
            elif suffix == "indexer.proj.weight":
                want = (h, g["ih"])
            elif suffix in ("indexer.q_norm.weight", "indexer.q_norm.bias"):
                want = (h,)
            elif suffix in ("indexer.k_norm.weight", "indexer.k_norm.bias"):
                want = (g["idim"],)
            elif suffix == "ffn_gate_inp.weight":
                want = (h, n_expert)
            elif suffix == "exp_probs_b.bias":
                want = (n_expert,)
            elif suffix == "ffn_latent_down.weight":
                want = (h, latent)
            elif suffix == "ffn_latent_up.weight":
                want = (latent, h)
            elif suffix == "ffn_routed_norm.weight":
                want = (latent,)
            elif suffix == "ffn_up_exps.weight":
                want = (latent, g["ffe"][il], n_expert)
            elif suffix == "ffn_down_exps.weight":
                want = (g["ffe"][il], latent, n_expert)
            elif suffix in ("nextn.enorm.weight", "nextn.hnorm.weight", "nextn.shared_head_norm.weight"):
                want = (h,)
        if want is not None and t.dims != want:
            raise ConvertError(f"{name}: dims {t.dims}, expected {want}")

def _validate_tensor_layout(src: GGUF, targets: dict[str, dict], scale_names: set[str]) -> None:
    for name in src.by_name:
        if name in targets or name in scale_names:
            continue
        if name.startswith("blk."):
            parts = name.split(".", 2)
            if len(parts) == 3 and parts[0] == "blk" and parts[1].isdigit():
                suffix = parts[2]
                if suffix in TARGET_SUFFIXES:
                    raise ConvertError(f"{name}: tensor has a to-convert role suffix {suffix!r} but is not expected for this block")
                if suffix in KNOWN_UNCHANGED_SUFFIXES:
                    continue
                if any(suffix.startswith(pref) for pref in ("attn_q", "attn_k", "attn_v", "attn_output", "attn_gate",
                                                             "indexer.attn_q_b", "ffn_up_shexp", "ffn_down_shexp",
                                                             "ffn_up.", "ffn_down.", "nextn.eh_proj")):
                    raise ConvertError(f"{name}: unclear variant of a to-convert role")
    # Every expected target exists, is 2D BF16, and has the profile shape.
    for name, spec in targets.items():
        t = src.by_name.get(name)
        if t is None:
            raise ConvertError(f"missing mandatory target tensor {name}")
        if len(t.dims) != 2:
            raise ConvertError(f"{name}: target tensor is {len(t.dims)}-D, expected 2-D")
        if t.dims != spec["dims"]:
            raise ConvertError(f"{name}: dims {t.dims}, expected {spec['dims']}")
        if t.ty == GGML_TYPE_MXFP8:
            raise ConvertError(f"{name}: already MXFP8; refusing to requantize a converted file")
        if t.ty != GGML_TYPE_BF16:
            raise ConvertError(f"{name}: source type {type_name(t.ty)} is not BF16; this version converts only BF16 targets")


def _find_scale_tensors(src: GGUF, targets: dict[str, dict]) -> dict[str, str | None]:
    candidates: dict[str, str | None] = {}
    for name, spec in targets.items():
        if spec["rule"] != "original":
            continue
        stem = name[:-len(".weight")] if name.endswith(".weight") else name
        found = [stem + suf for suf in SCALE_SUFFIXES if stem + suf in src.by_name]
        if len(found) > 1:
            raise ConvertError(f"{name}: several original scale tensors present: {found}")
        if found:
            st = src.by_name[found[0]]
            cols, rows = spec["dims"]
            if st.ty != GGML_TYPE_F32:
                raise ConvertError(f"{st.name}: original scale tensor has type {type_name(st.ty)}, expected F32")
            want = (cols // 32, rows)
            if st.dims != want:
                raise ConvertError(f"{st.name}: dims {st.dims}, expected {want} (F32 power-of-two block scales)")
            candidates[name] = st.name
        else:
            candidates[name] = None
    return candidates


def _own_scale_exp(amax: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    au = amax.view(np.uint32)
    exp = (au >> np.uint32(23)).astype(np.int32)
    if (exp == 255).any():
        raise ConvertError("non-finite weight value")
    mant = au & np.uint32(0x7FFFFF)
    e = np.where(exp > 0, exp - 135 + (mant > np.uint32(0x600000)), -127)
    return np.clip(e, -127, 127).astype(np.int32), exp


def e4m3_round_f32(x: np.ndarray, keep_neg_zero: bool = False) -> np.ndarray:
    """float32 values -> E4M3FN codes, RNE, saturating at 448 (adapted from Basalt's _e4m3_f32_into)."""
    arr = np.ascontiguousarray(x, dtype=np.float32)
    shape = arr.shape
    flat = arr.reshape(-1)
    n = flat.size
    out = np.empty(n, dtype=np.uint8)
    if n == 0:
        return out.reshape(shape)
    step = min(65536, n)
    mag_buf = np.empty(step, dtype=np.uint32)
    tmp_buf = np.empty(step, dtype=np.uint32)
    lsb_buf = np.empty(step, dtype=np.uint32)
    sub_buf = np.empty(step, dtype=np.bool_)
    abs_mask = np.uint32(0x7FFFFFFF)
    inf_u = np.uint32(0x7F800000)
    max_u = np.uint32(0x43E00000)
    min_norm = np.uint32(0x3C800000)
    bias_rne = np.uint32(0x3BF80001)
    sh = np.uint32(20)
    sh_s = np.uint32(24)
    one = np.uint32(1)
    sign_u = np.uint32(0x80)
    scale_sub = np.float32(512.0)
    for i in range(0, n, step):
        j = min(i + step, n)
        k = j - i
        u = flat[i:j].view(np.uint32)
        m = mag_buf[:k]
        t = tmp_buf[:k]
        l = lsb_buf[:k]
        b = sub_buf[:k]
        o = out[i:j]
        np.bitwise_and(u, abs_mask, out=m)
        np.minimum(m, max_u, out=t)
        np.right_shift(t, sh, out=l)
        l &= one
        t -= bias_rne
        t += l
        t >>= sh
        np.right_shift(u, sh_s, out=l)
        l &= sign_u
        t |= l
        np.copyto(o, t, casting="unsafe")
        np.less(m, min_norm, out=b)
        if b.any():
            sc = np.rint(m[b].view(np.float32) * scale_sub).astype(np.uint8)
            sb = ((u[b] >> sh_s) & sign_u).astype(np.uint8)
            o[b] = sc | sb if keep_neg_zero else sc | np.where(sc != 0, sb, np.uint8(0))
        np.greater(m, inf_u, out=b)
        if b.any():
            o[b] = np.uint8(0x7D) | (((u[b] >> sh_s) & sign_u).astype(np.uint8) if keep_neg_zero else np.uint8(0))
    return out.reshape(shape)


def _encode_mxfp8_block_rows(x: np.ndarray, cols: int, scales_e: np.ndarray | None,
                             keep_neg_zero: bool) -> bytes:
    """x: [rows, cols] float32 -> interleaved 33-byte MXFP8 blocks. scales_e: [rows, cols//32] exponents or None."""
    rows = x.shape[0]
    b = x.reshape(rows, cols // 32, 32)
    if not np.isfinite(b).all():
        raise ConvertError("non-finite weight value")
    if scales_e is None:
        amax = np.abs(b).max(axis=2)
        e, _ = _own_scale_exp(amax)
        if keep_neg_zero:
            # RustingStrata's bit-exact repack (src/quant/mod.rs::bf16_blocks_to_mxfp8) gives an all-zero block
            # scale byte 127 and keeps -0 codes; match it for exact-grid tensors.
            e = np.where(amax == 0, 127, e).astype(np.int32)
        work = np.ldexp(b, -e[:, :, None]).astype(np.float32)
    else:
        e = scales_e
        work = np.ldexp(b, -e[:, :, None]).astype(np.float32)
    np.clip(work, -448.0, 448.0, out=work)
    codes = e4m3_round_f32(work.reshape(-1), keep_neg_zero=keep_neg_zero).reshape(rows, cols // 32, 32)
    out = np.empty((rows, cols // 32, 33), dtype=np.uint8)
    out[:, :, 0] = (e + 127).astype(np.uint8)
    out[:, :, 1:] = codes
    return out.tobytes()


def _bf16_rows_to_f32_blocks(raw: bytes, rows: int, cols: int) -> np.ndarray:
    u = np.frombuffer(raw, dtype="<u2").astype(np.uint32) << np.uint32(16)
    return u.view(np.float32).reshape(rows, cols)


def _e4m3_exact_table() -> np.ndarray:
    vals = []
    for ax in range(127):
        e = ax >> 3
        m = ax & 7
        vals.append(np.float32(m / 512.0) if e == 0 else np.float32((1.0 + m / 8.0) * 2.0 ** (e - 7)))
    return np.array(vals, dtype=np.float32)


E4M3_VALUES = _e4m3_exact_table()


def _matrix_is_exact_grid(f, t: TensorInfo, data_start: int, chunk_values: int = 1 << 22) -> bool:
    cols, rows = t.dims[0], t.dims[1]
    if t.ty != GGML_TYPE_BF16:
        raise ConvertError(f"{t.name}: not a BF16 target")
    row_in = cols * 2
    rows_chunk = max(1, min(rows, chunk_values // cols))
    f.seek(data_start + t.offset)
    rem = rows
    while rem > 0:
        r = min(rows_chunk, rem)
        raw = _read_exact(f, r * row_in, 1 << 63, f"{t.name} rows")
        x = _bf16_rows_to_f32_blocks(raw, r, cols)
        b = x.reshape(r, cols // 32, 32)
        if not np.isfinite(b).all():
            raise ConvertError(f"{t.name}: non-finite weight value")
        amax = np.abs(b).max(axis=2)
        e, _ = _own_scale_exp(amax)
        work = np.ldexp(b, -e[:, :, None]).astype(np.float32)
        a = np.abs(work)
        idx = np.clip(np.searchsorted(E4M3_VALUES, a), 0, len(E4M3_VALUES) - 1)
        if not np.array_equal(E4M3_VALUES[idx], a):
            return False
        rem -= r
    return True


def _new_meta_entries(profile: str, scale_counts: dict[str, int]) -> list[tuple[str, str]]:
    summary = ",".join(f"{k}={scale_counts[k]}" for k in sorted(scale_counts) if scale_counts[k])
    return sorted([
        ("nemochonk.mxfp8.converter", f"tools/{CONVERTER_NAME} v{CONVERTER_VERSION}"),
        ("nemochonk.mxfp8.format", FORMAT_DESCRIPTION),
        ("nemochonk.mxfp8.profile", profile),
        ("nemochonk.mxfp8.scale_sources", summary),
    ])


def _encode_str(s: str) -> bytes:
    b = s.encode("utf-8")
    return struct.pack("<Q", len(b)) + b


def _encode_kv(key: str, vtype: int, payload: bytes) -> bytes:
    kb = key.encode("utf-8")
    return struct.pack("<Q", len(kb)) + kb + struct.pack("<I", vtype) + payload


def _build_meta_desc(src: GGUF, profile: str, scale_counts: dict[str, int]):
    desc = []
    for e in src.entries:
        if e.key == "general.file_type" or e.key.startswith("nemochonk.mxfp8."):
            continue
        desc.append(("raw", e))
    for key, val in _new_meta_entries(profile, scale_counts):
        desc.append(("new", key, 8, _encode_str(val)))
    return desc


def _header_size(src: GGUF, meta_desc: list[tuple]) -> int:
    total = 24
    for d in meta_desc:
        if d[0] == "raw":
            total += d[1].entry_end - d[1].entry_start
        else:
            total += len(_encode_kv(d[1], d[2], d[3]))
    for t in src.tensors:
        total += 8 + len(t.name_raw) + 4 + 8 * len(t.dims) + 12
    return total


def build_plan(src: GGUF, allow_own_scales: bool, profile_override: str | None = None,
               dry_run: bool = False) -> Plan:
    if re.search(r"-\d{5}-of-\d{5}\.gguf$", src.path):
        raise ConvertError("split GGUF filename is not supported; pass one complete single-file model")
    for e in src.entries:
        if e.key in ("split.count", "split.no", "split.tensors.count"):
            raise ConvertError(f"split GGUF metadata {e.key} is not supported; pass one complete single-file model")
    if "general.architecture" not in src.meta:
        raise ConvertError("missing metadata general.architecture")
    g = _validate_arch_meta(src.meta)
    targets, required_unchanged = _expected_targets(src, g)
    scale_candidates = _find_scale_tensors(src, targets)
    scale_names = {v for v in scale_candidates.values() if v}
    _validate_tensor_layout(src, targets, scale_names)
    _check_unchanged_shapes(src, g, targets)

    tensors: list[TensorPlan] = []
    scale_counts = {"own": 0, "original": 0, "exact": 0, "own_deviation": 0}
    missing_original: list[str] = []
    deviations: list[str] = []
    unknown_unchanged: list[str] = []
    by_name_plan: dict[str, TensorPlan] = {}
    with open(src.path, "rb") as f:
        for t in src.tensors:
            spec = targets.get(t.name)
            if spec is None:
                if t.name in scale_names:
                    tp = TensorPlan(t.name, t.dims, t.ty, t.ty, t.offset, t.nbytes,
                                    role="original_scale", group="unchanged",
                                    notes="source original scale tensor, carried unchanged")
                else:
                    if t.name not in required_unchanged and t.name not in KNOWN_UNCHANGED_SUFFIXES and not any(
                            t.name == gname for gname in GLOBAL_UNCHANGED):
                        parts = t.name.split(".", 2)
                        if not (parts[0] == "blk" and len(parts) == 3 and parts[2] in KNOWN_UNCHANGED_SUFFIXES):
                            unknown_unchanged.append(t.name)
                    tp = TensorPlan(t.name, t.dims, t.ty, t.ty, t.offset, t.nbytes,
                                    role="unchanged", group="unchanged", notes="unchanged")
            else:
                cols, rows = spec["dims"]
                dst_bytes = (cols // 32 * 33) * rows
                tp = TensorPlan(t.name, t.dims, t.ty, GGML_TYPE_MXFP8, t.offset, t.nbytes,
                                dst_bytes=dst_bytes, role=spec["role"], group=spec["group"],
                                target_rule=spec["rule"])
                if spec["rule"] == "own":
                    tp.scale_source = "own"
                    tp.exact_grid = None
                    tp.notes = "MXFP8 own-scale rounding (Basalt mxfp8_own)"
                    scale_counts["own"] += 1
                else:
                    scale_name = scale_candidates.get(t.name)
                    tp.original_scale = scale_name
                    if scale_name is not None:
                        tp.scale_source = "original"
                        tp.notes = f"MXFP8 under original block scales {scale_name}"
                        scale_counts["original"] += 1
                    else:
                        missing_original.append(t.name)
                        exact = _matrix_is_exact_grid(f, t, src.data_start)
                        tp.exact_grid = exact
                        if exact:
                            tp.scale_source = "exact"
                            tp.notes = ("no original scales: source lies exactly on the FP8 grid; bit-exact value repack "
                                        "(codes need not match Basalt's original-scale codes)")
                            scale_counts["exact"] += 1
                        else:
                            tp.scale_source = "own_deviation"
                            tp.notes = ("no original scales and not on the FP8 grid: own-scale rounding, a deviation "
                                        "from Basalt's profile")
                            deviations.append(t.name)
                            scale_counts["own_deviation"] += 1
            tensors.append(tp)
            by_name_plan[t.name] = tp

    if profile_override is not None:
        profile = profile_override
        if profile not in (PROFILE, PROFILE_OWN):
            raise ConvertError(f"unknown profile {profile!r}")
        if profile == PROFILE and deviations:
            raise ConvertError(f"{profile} requires original scales for {len(deviations)} off-grid tensors")
        if profile == PROFILE_OWN and deviations and not allow_own_scales:
            raise ConvertError(f"{len(deviations)} tensors need own-scale rounding without original scales; "
                               f"pass --allow-own-scales")
    else:
        if deviations and not allow_own_scales and not dry_run:
            raise ConvertError(f"{len(deviations)} tensors need own-scale rounding without original scales; "
                               f"pass --allow-own-scales to write {PROFILE_OWN}")
        profile = PROFILE_OWN if deviations else PROFILE

    meta_desc = _build_meta_desc(src, profile, scale_counts)
    out_data_start = align_up(_header_size(src, meta_desc), src.alignment)
    cur = 0
    for tp in tensors:
        tp.dst_off = cur
        if tp.dst_ty == GGML_TYPE_MXFP8 and tp.dst_bytes == 0:
            cols, rows = tp.dims
            tp.dst_bytes = (cols // 32 * 33) * rows
        elif tp.dst_ty != GGML_TYPE_MXFP8:
            tp.dst_bytes = tp.src_bytes
        cur = align_up(cur + tp.dst_bytes, src.alignment)
    expected_size = out_data_start + cur
    # Build header bytes with real offsets.
    hdr = bytearray()
    hdr += struct.pack("<4sIQQ", b"GGUF", src.version, len(tensors), len(meta_desc))
    for d in meta_desc:
        if d[0] == "raw":
            e: KVEntry = d[1]
            with open(src.path, "rb") as f:
                f.seek(e.entry_start)
                hdr += f.read(e.entry_end - e.entry_start)
        else:
            _, key, vtype, payload = d
            hdr += _encode_kv(key, vtype, payload)
    for tp in tensors:
        t = src.by_name[tp.name]
        hdr += struct.pack("<Q", len(t.name_raw)) + t.name_raw
        hdr += struct.pack("<I", len(tp.dims))
        hdr += struct.pack(f"<{len(tp.dims)}Q", *tp.dims)
        hdr += struct.pack("<IQ", tp.dst_ty, tp.dst_off)
    hdr += b"\x00" * (out_data_start - len(hdr))
    assert len(hdr) == out_data_start
    with open(src.path, "rb") as f:
        f.seek(0)
        src_hdr = f.read(src.data_start)
    plan = Plan(src=src, targets=targets, scale_candidates=scale_candidates, tensors=tensors,
                meta_desc=meta_desc, profile=profile, scale_counts=scale_counts,
                missing_original_scales=missing_original, deviations=deviations,
                unknown_unchanged=unknown_unchanged, output_header=bytes(hdr),
                expected_size=expected_size, out_data_start=out_data_start,
                source_header_sha256=hashlib.sha256(src_hdr).hexdigest(),
                output_header_sha256=hashlib.sha256(hdr).hexdigest())
    plan.converted_count = sum(1 for tp in tensors if tp.dst_ty != tp.src_ty)
    plan.unchanged_count = len(tensors) - plan.converted_count
    return plan


def _validate_paths(src_path: str, dst_path: str, verify: bool) -> tuple[str, str]:
    if not os.path.isfile(src_path):
        raise ConvertError(f"input {src_path} is not a file")
    sp = os.path.realpath(os.path.abspath(src_path))
    dp = os.path.realpath(os.path.abspath(dst_path))
    if sp == dp:
        raise ConvertError("input and output are the same file")
    if verify:
        if not os.path.isfile(dst_path):
            raise ConvertError(f"output {dst_path} does not exist for --verify")
        try:
            if os.path.samefile(src_path, dst_path):
                raise ConvertError("input and output are the same file (hard link or symlink)")
        except OSError:
            pass
    else:
        if os.path.lexists(dst_path):
            raise ConvertError(f"output {dst_path} already exists; refusing to overwrite")
        if os.path.islink(dst_path):
            raise ConvertError(f"output {dst_path} is a symlink; refusing to write")
    return sp, dp


def _check_free_space(dst_path: str, expected_size: int) -> None:
    parent = os.path.dirname(os.path.abspath(dst_path)) or "."
    if not os.path.isdir(parent):
        raise ConvertError(f"output directory {parent} does not exist")
    free = shutil.disk_usage(parent).free
    if free < expected_size:
        raise ConvertError(f"not enough free space in {parent}: need {expected_size} bytes, have {free}")


def _report_dict(plan: Plan, dst_path: str, status: str, errors: list[str], include_tensors: bool = True) -> dict:
    src = plan.src
    return {
        "status": status,
        "converter": {"name": CONVERTER_NAME, "version": CONVERTER_VERSION},
        "profile": plan.profile,
        "format": {
            "tensor_type": "MXFP8", "tensor_type_id": GGML_TYPE_MXFP8,
            "layout": FORMAT_DESCRIPTION,
            "note": "RustingStrata extension; not upstream ggml MXFP8 or Basalt's type 46 (132 bytes per 128 values)",
        },
        "source": {"path": src.path, "size": src.size, "alignment": src.alignment,
                   "header_sha256": plan.source_header_sha256, "data_offset": src.data_start},
        "output": {"path": os.path.abspath(dst_path), "size": plan.expected_size,
                   "alignment": src.alignment, "header_sha256": plan.output_header_sha256,
                   "data_offset": plan.out_data_start},
        "scale_sources": {k: v for k, v in sorted(plan.scale_counts.items()) if v},
        "missing_original_scales": sorted(plan.missing_original_scales),
        "deviations": sorted(plan.deviations),
        "unknown_unchanged": sorted(plan.unknown_unchanged),
        "totals": {"tensors": len(plan.tensors), "converted": plan.converted_count,
                   "unchanged": plan.unchanged_count,
                   "source_tensor_bytes": sum(tp.src_bytes for tp in plan.tensors),
                   "target_tensor_bytes": sum(tp.dst_bytes for tp in plan.tensors)},
        "tensors": [tp.to_dict() for tp in plan.tensors] if include_tensors else [],
        "errors": errors,
    }


def _write_report(path: str, report: dict) -> None:
    parent = os.path.dirname(os.path.abspath(path)) or "."
    fd, tmp = tempfile.mkstemp(prefix=os.path.basename(path) + ".tmp-", dir=parent)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            json.dump(report, f, indent=2, sort_keys=False)
            f.write("\n")
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, path)
    finally:
        if os.path.exists(tmp):
            try:
                os.unlink(tmp)
            except OSError:
                pass


def _convert_tensor(src_path: str, t: TensorInfo, src_data_start: int, tp: TensorPlan, scale_t: TensorInfo | None,
                    out_f, chunk_target: int = 16 << 20) -> None:
    cols, rows = tp.dims
    row_in = cols * 2
    row_out = cols // 32 * 33
    rows_chunk = max(1, min(rows, max(1, chunk_target // row_in)))
    h_src = hashlib.sha256()
    h_dst = hashlib.sha256()
    mode = tp.scale_source
    with open(src_path, "rb") as f:
        f.seek(src_data_start + t.offset)
        if scale_t is not None:
            sf = open(src_path, "rb")
            sf.seek(src_data_start + scale_t.offset)
        else:
            sf = None
        try:
            rem = rows
            while rem > 0:
                r = min(rows_chunk, rem)
                raw = _read_exact(f, r * row_in, 1 << 63, f"{t.name} rows")
                h_src.update(raw)
                x = _bf16_rows_to_f32_blocks(raw, r, cols)
                scales_e = None
                if mode == "original":
                    if sf is None or scale_t is None:
                        raise ConvertError(f"{t.name}: missing original scale tensor")
                    sraw = _read_exact(sf, r * (cols // 32) * 4, 1 << 63, f"{scale_t.name} rows")
                    s = np.frombuffer(sraw, dtype="<f4").reshape(r, cols // 32)
                    bits = s.view(np.uint32)
                    exp = ((bits >> np.uint32(23)) & np.uint32(0xFF)).astype(np.int32)
                    valid = ((bits & np.uint32(0x807FFFFF)) == 0) & (bits != 0) & (exp >= 1) & (exp <= 254)
                    if not valid.all():
                        raise ConvertError(f"{scale_t.name}: scale is not a positive finite power of two")
                    scales_e = exp - 127
                elif mode in ("own", "own_deviation", "exact"):
                    scales_e = None
                else:
                    raise ConvertError(f"{t.name}: unknown scale source {mode!r}")
                if not np.isfinite(x).all():
                    raise ConvertError(f"{t.name}: non-finite weight value")
                out = _encode_mxfp8_block_rows(x, cols, scales_e, keep_neg_zero=(mode == "exact"))
                if len(out) != r * row_out:
                    raise ConvertError(f"{t.name}: internal encoded size mismatch")
                h_dst.update(out)
                out_f.write(out)
                rem -= r
        finally:
            if sf is not None:
                sf.close()
    tp.source_sha256 = h_src.hexdigest()
    tp.target_sha256 = h_dst.hexdigest()


def _copy_unchanged(src_path: str, t: TensorInfo, src_data_start: int, tp: TensorPlan, out_f,
                    chunk: int = 8 << 20) -> None:
    h = hashlib.sha256()
    with open(src_path, "rb") as f:
        f.seek(src_data_start + t.offset)
        rem = t.nbytes
        while rem > 0:
            n = min(chunk, rem)
            b = _read_exact(f, n, 1 << 63, t.name)
            h.update(b)
            out_f.write(b)
            rem -= n
    tp.source_sha256 = h.hexdigest()
    tp.target_sha256 = tp.source_sha256


def _validate_temp_header(temp_path: str, plan: Plan) -> None:
    out = parse_gguf(temp_path)
    if out.size != plan.expected_size:
        raise ConvertError(f"temporary output size {out.size}, expected {plan.expected_size}")
    if len(out.tensors) != len(plan.tensors):
        raise ConvertError("temporary output tensor count mismatch")
    by_name = {t.name: t for t in out.tensors}
    for tp in plan.tensors:
        t = by_name.get(tp.name)
        if t is None or t.dims != tp.dims or t.ty != tp.dst_ty or t.offset != tp.dst_off or t.nbytes != tp.dst_bytes:
            raise ConvertError(f"temporary output tensor table mismatch at {tp.name}")
    if out.meta.get("nemochonk.mxfp8.profile") != plan.profile:
        raise ConvertError("temporary output metadata mismatch")


def _publish_no_overwrite(tmp_path: str, dst_path: str) -> None:
    try:
        os.link(tmp_path, dst_path)
    except FileExistsError:
        raise ConvertError(f"output {dst_path} appeared during conversion; refusing to overwrite") from None
    except OSError as e:
        raise ConvertError(f"cannot publish {dst_path} without overwrite: {e}") from None
    os.unlink(tmp_path)


def convert(src_path: str, dst_path: str, allow_own_scales: bool, report_path: str | None) -> int:
    t0 = time.time()
    _validate_paths(src_path, dst_path, verify=False)
    src = parse_gguf(src_path)
    plan = build_plan(src, allow_own_scales)
    _check_free_space(dst_path, plan.expected_size)
    parent = os.path.dirname(os.path.abspath(dst_path)) or "."
    fd, tmp_path = tempfile.mkstemp(prefix=os.path.basename(dst_path) + ".tmp-", dir=parent)
    report = _report_dict(plan, dst_path, "running", [])
    ok = False
    try:
        with os.fdopen(fd, "wb") as out_f:
            out_f.write(plan.output_header)
            for tp in plan.tensors:
                t = src.by_name[tp.name]
                if tp.dst_ty != tp.src_ty:
                    scale_t = src.by_name[tp.original_scale] if tp.original_scale else None
                    _convert_tensor(src_path, t, src.data_start, tp, scale_t, out_f)
                else:
                    _copy_unchanged(src_path, t, src.data_start, tp, out_f)
                pad = align_up(out_f.tell() - plan.out_data_start, src.alignment) - (out_f.tell() - plan.out_data_start)
                if pad:
                    out_f.write(b"\x00" * pad)
            out_f.flush()
            os.fsync(out_f.fileno())
        if os.path.getsize(tmp_path) != plan.expected_size:
            raise ConvertError(f"temporary output size {os.path.getsize(tmp_path)}, expected {plan.expected_size}")
        _validate_temp_header(tmp_path, plan)
        _publish_no_overwrite(tmp_path, dst_path)
        ok = True
    except Exception as e:
        try:
            os.unlink(tmp_path)
        except OSError:
            pass
        if isinstance(e, ConvertError):
            report["errors"].append(str(e))
            raise
        raise
    finally:
        if ok:
            report["status"] = "ok"
            report["elapsed_seconds"] = round(time.time() - t0, 3)
            report.update(_report_dict(plan, dst_path, "ok", [], include_tensors=True))
            if report_path:
                _write_report(report_path, report)
    src_gb = src.size / 1e9
    dst_gb = plan.expected_size / 1e9
    print(f"converted: {src_path} ({src_gb:.3f} GB) -> {dst_path} ({dst_gb:.3f} GB), "
          f"{plan.converted_count} MXFP8 tensors, {plan.unchanged_count} unchanged, profile {plan.profile}, "
          f"{time.time() - t0:.1f} s")
    for k in ("own", "exact", "original", "own_deviation"):
        if plan.scale_counts.get(k):
            print(f"  scale source {k}: {plan.scale_counts[k]}")
    if report_path:
        print(f"report: {report_path}")
    return 0


def _compare_range(src_path: str, src_off: int, out_path: str, out_off: int, nbytes: int, chunk: int = 4 << 20) -> bool:
    with open(src_path, "rb") as a, open(out_path, "rb") as b:
        a.seek(src_off)
        b.seek(out_off)
        rem = nbytes
        while rem > 0:
            n = min(chunk, rem)
            ba = a.read(n)
            bb = b.read(n)
            if len(ba) != n or len(bb) != n or ba != bb:
                return False
            rem -= n
    return True


def verify(src_path: str, dst_path: str, report_path: str | None) -> int:
    t0 = time.time()
    _validate_paths(src_path, dst_path, verify=True)
    src = parse_gguf(src_path)
    out = parse_gguf(dst_path)
    errors: list[str] = []
    try:
        # Determine profile from output metadata first so the deterministic plan uses it.
        profile_out = out.meta.get("nemochonk.mxfp8.profile")
        if profile_out not in (PROFILE, PROFILE_OWN):
            raise ConvertError(f"output has no valid nemochonk.mxfp8.profile ({profile_out!r})")
        allow_own = profile_out == PROFILE_OWN
        plan = build_plan(src, allow_own_scales=allow_own, profile_override=profile_out)
    except ConvertError as e:
        errors.append(str(e))
        print(f"FAIL: {e}", file=sys.stderr)
        if report_path:
            _write_report(report_path, {"status": "failed", "errors": errors})
        return 1
    if out.size != plan.expected_size:
        errors.append(f"output size {out.size}, expected {plan.expected_size}")
    if out.version != src.version:
        errors.append(f"output GGUF version {out.version}, expected {src.version}")
    if out.alignment != src.alignment:
        errors.append(f"output alignment {out.alignment}, expected {src.alignment}")
    # Header metadata: same entries, except general.file_type removed and our keys added.
    expected_desc = plan.meta_desc
    if len(out.entries) != len(expected_desc):
        errors.append(f"metadata entry count {len(out.entries)}, expected {len(expected_desc)}")
    else:
        for got, d in zip(out.entries, expected_desc):
            if d[0] == "raw":
                s: KVEntry = d[1]
                if got.key != s.key or got.vtype != s.vtype:
                    errors.append(f"metadata key/type {got.key}/{got.vtype}, expected {s.key}/{s.vtype}")
                    break
                with open(src.path, "rb") as fs, open(dst_path, "rb") as fo:
                    fs.seek(s.val_start); fo.seek(got.val_start)
                    nv = s.entry_end - s.val_start
                    if got.entry_end - got.val_start != nv or fs.read(nv) != fo.read(nv):
                        errors.append(f"metadata value changed: {s.key}")
                        break
            else:
                _, key, vtype, payload = d
                if got.key != key or got.vtype != vtype:
                    errors.append(f"metadata key/type {got.key}/{got.vtype}, expected {key}/{vtype}")
                    break
                with open(dst_path, "rb") as fo:
                    fo.seek(got.val_start)
                    nv = got.entry_end - got.val_start
                    if nv != len(payload) or fo.read(nv) != payload:
                        errors.append(f"metadata value mismatch for {key}")
                        break
    if "general.file_type" in out.meta:
        errors.append("stale general.file_type was not removed")
    # Tensor table and data.
    out_by_name = out.by_name
    if set(out_by_name) != set(t.name for t in plan.tensors):
        errors.append("tensor names differ from the plan")
    else:
        with open(src.path, "rb") as fs, open(dst_path, "rb") as fo:
            for tp in plan.tensors:
                t_out = out_by_name[tp.name]
                t_src = src.by_name[tp.name]
                if t_out.dims != tp.dims:
                    errors.append(f"{tp.name}: dims {t_out.dims}, expected {tp.dims}")
                    continue
                if t_out.ty != tp.dst_ty or t_out.offset != tp.dst_off or t_out.nbytes != tp.dst_bytes:
                    errors.append(f"{tp.name}: type/offset/size mismatch")
                    continue
                out_abs = out.data_start + t_out.offset
                src_abs = src.data_start + t_src.offset
                if tp.dst_ty == tp.src_ty:
                    if not _compare_range(src.path, src_abs, dst_path, out_abs, tp.src_bytes):
                        errors.append(f"{tp.name}: unchanged tensor bytes differ")
                else:
                    cols, rows = tp.dims
                    row_in = cols * 2
                    row_out = cols // 32 * 33
                    rows_chunk = max(1, min(rows, max(1, (16 << 20) // row_in)))
                    scale_t = src.by_name[tp.original_scale] if tp.original_scale else None
                    sf = open(src.path, "rb") if scale_t is not None else None
                    try:
                        if sf is not None:
                            sf.seek(src.data_start + scale_t.offset)
                        fs.seek(src_abs)
                        fo.seek(out_abs)
                        rem = rows
                        while rem > 0:
                            r = min(rows_chunk, rem)
                            raw = fs.read(r * row_in)
                            if len(raw) != r * row_in:
                                errors.append(f"{tp.name}: source truncated")
                                break
                            x = _bf16_rows_to_f32_blocks(raw, r, cols)
                            scales_e = None
                            if tp.scale_source == "original":
                                if sf is None:
                                    errors.append(f"{tp.name}: missing original scale tensor")
                                    break
                                sraw = sf.read(r * (cols // 32) * 4)
                                s = np.frombuffer(sraw, dtype="<f4").reshape(r, cols // 32)
                                bits = s.view(np.uint32)
                                exp = ((bits >> np.uint32(23)) & np.uint32(0xFF)).astype(np.int32)
                                valid = ((bits & np.uint32(0x807FFFFF)) == 0) & (bits != 0) & (exp >= 1) & (exp <= 254)
                                if not valid.all():
                                    errors.append(f"{tp.name}: original scale is not a power of two")
                                    break
                                scales_e = exp - 127
                            try:
                                want = _encode_mxfp8_block_rows(x, cols, scales_e, keep_neg_zero=(tp.scale_source == "exact"))
                            except ConvertError as e:
                                errors.append(f"{tp.name}: {e}")
                                break
                            got = fo.read(r * row_out)
                            if got != want:
                                errors.append(f"{tp.name}: converted bytes differ from deterministic plan")
                                break
                            rem -= r
                    finally:
                        if sf is not None:
                            sf.close()
    elapsed = time.time() - t0
    status = "ok" if not errors else "failed"
    if report_path:
        rep = _report_dict(plan, dst_path, status, errors[:100])
        rep["verify"] = {"elapsed_seconds": round(elapsed, 3), "checked_tensors": len(plan.tensors)}
        _write_report(report_path, rep)
    if errors:
        for e in errors[:100]:
            print(f"FAIL: {e}", file=sys.stderr)
        if len(errors) > 100:
            print(f"FAIL: ... and {len(errors) - 100} more errors", file=sys.stderr)
        return 1
    print(f"OK: {dst_path} matches {src_path} and the deterministic {plan.profile} plan "
          f"({len(plan.tensors)} tensors, {plan.converted_count} MXFP8, {plan.unchanged_count} unchanged, {elapsed:.1f} s)")
    return 0


def dry_run(src_path: str, dst_path: str, allow_own_scales: bool, report_path: str | None) -> int:
    t0 = time.time()
    _validate_paths(src_path, dst_path, verify=False)
    src = parse_gguf(src_path)
    plan = build_plan(src, allow_own_scales, dry_run=True)
    _check_free_space(dst_path, plan.expected_size)
    if report_path:
        _write_report(report_path, _report_dict(plan, dst_path, "dry-run", []))
    print(f"dry-run: {src_path} -> {dst_path}")
    print(f"  architecture: nemochonk, {src.meta.get('nemochonk.block_count')} blocks "
          f"({src.meta.get('nemochonk.nextn_predict_layers', 0)} MTP)")
    print(f"  format: source GGUF v{src.version}, alignment {src.alignment}; "
          f"target MXFP8 type {GGML_TYPE_MXFP8} ({FORMAT_DESCRIPTION})")
    print(f"  profile: {plan.profile}")
    print(f"  tensors: {len(plan.tensors)} total, {plan.converted_count} MXFP8, {plan.unchanged_count} unchanged")
    for k in ("own", "exact", "original", "own_deviation"):
        print(f"    scale source {k}: {plan.scale_counts.get(k, 0)}")
    src_tb = sum(tp.src_bytes for tp in plan.tensors)
    dst_tb = sum(tp.dst_bytes for tp in plan.tensors)
    print(f"  tensor bytes: {src_tb} -> {dst_tb} ({src_tb / 1e9:.3f} -> {dst_tb / 1e9:.3f} GB)")
    print(f"  expected output: {plan.expected_size} bytes ({plan.expected_size / 1e9:.3f} GB), "
          f"header {plan.out_data_start} bytes")
    print(f"  data offset: {src.data_start} -> {plan.out_data_start}")
    if plan.missing_original_scales:
        print(f"  missing original scales: {len(plan.missing_original_scales)} tensors (no scale tensor in source)")
        for name in plan.missing_original_scales:
            tp = next(t for t in plan.tensors if t.name == name)
            print(f"    {name}: {tp.scale_source} ({tp.notes})")
    else:
        print("  missing original scales: 0")
    if plan.deviations:
        print(f"  deviations from Basalt profile: {len(plan.deviations)} tensors need own-scale rounding")
        for name in plan.deviations:
            print(f"    {name}")
        if not allow_own_scales:
            print("  conversion requires --allow-own-scales for these tensors")
    else:
        print("  deviations from Basalt profile: 0")
    if plan.unknown_unchanged:
        print(f"  unknown tensors left unchanged: {len(plan.unknown_unchanged)}")
        for name in plan.unknown_unchanged:
            print(f"    {name}")
    print(f"  dry-run time: {time.time() - t0:.1f} s")
    return 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        description="Convert NemoChonk GGUF BF16 target tensors to RustingStrata MXFP8 (type 141) in a new GGUF file.")
    ap.add_argument("input", help="input single-file NemoChonk GGUF")
    ap.add_argument("output", help="new output GGUF (must not exist)")
    ap.add_argument("--dry-run", action="store_true", help="print/validate the plan; write no model")
    ap.add_argument("--verify", action="store_true", help="verify an existing output against source and plan")
    ap.add_argument("--allow-own-scales", action="store_true",
                    help="allow own-scale rounding for off-grid matrices whose original scales are missing (own-scale profile)")
    ap.add_argument("--report", metavar="PATH", help="machine-readable JSON report (default for conversion: OUTPUT.report.json)")
    args = ap.parse_args(argv)
    if args.dry_run and args.verify:
        ap.error("--dry-run and --verify are mutually exclusive")
    src_path, dst_path = args.input, args.output
    try:
        if args.verify:
            return verify(src_path, dst_path, args.report)
        if args.dry_run:
            return dry_run(src_path, dst_path, args.allow_own_scales, args.report)
        report = args.report if args.report is not None else dst_path + ".report.json"
        if os.path.lexists(report):
            raise ConvertError(f"report {report} already exists; refusing to overwrite")
        return convert(src_path, dst_path, args.allow_own_scales, report)
    except ConvertError as e:
        print(f"error: {e}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
