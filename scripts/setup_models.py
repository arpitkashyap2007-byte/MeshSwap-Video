#!/usr/bin/env python3
"""Download and prepare local ONNX models for motion-face-swap."""

import argparse
import os
import shutil
import struct
import subprocess
import sys
from pathlib import Path
from typing import Dict, List, Optional, Tuple

DEFAULT_MODEL_DIR = Path(
    os.environ.get(
        "MOTION_FACE_SWAP_MODELS",
        str(Path.home() / ".cache" / "motion-face-swap" / "models"),
    )
)
CREDIT = "credit-Arpit09"

MODELS: Dict[str, Tuple[str, str]] = {
    "scrfd_2.5g.onnx": (
        "https://huggingface.co/facefusion/models-3.0.0/resolve/main/scrfd_2.5g.onnx",
        "required",
    ),
    "retinaface_10g.onnx": (
        "https://huggingface.co/facefusion/models-3.0.0/resolve/main/retinaface_10g.onnx",
        "quality",
    ),
    "arcface_w600k_r50.onnx": (
        "https://huggingface.co/facefusion/models-3.0.0/resolve/main/arcface_w600k_r50.onnx",
        "required",
    ),
    "inswapper_128.onnx": (
        "https://huggingface.co/facefusion/models-3.0.0/resolve/main/inswapper_128.onnx",
        "required",
    ),
    "dfl_xseg.onnx": (
        "https://huggingface.co/facefusion/models-3.0.0/resolve/main/dfl_xseg.onnx",
        "occlusion",
    ),
    "bisenet_resnet_34.onnx": (
        "https://huggingface.co/facefusion/models-3.0.0/resolve/main/bisenet_resnet_34.onnx",
        "occlusion",
    ),
    "2dfan4.onnx": (
        "https://huggingface.co/facefusion/models-3.0.0/resolve/main/2dfan4.onnx",
        "fast",
    ),
    "gpen_bfr_256.onnx": (
        "https://huggingface.co/facefusion/models-3.0.0/resolve/main/gpen_bfr_256.onnx",
        "fast",
    ),
    "gfpgan_1.4.onnx": (
        "https://huggingface.co/facefusion/models-3.0.0/resolve/main/gfpgan_1.4.onnx",
        "quality",
    ),
}


def _read_varint(buf: memoryview, pos: int) -> Tuple[int, int]:
    result = 0
    shift = 0
    while True:
        b = buf[pos]
        pos += 1
        result |= (b & 0x7F) << shift
        if not (b & 0x80):
            return result, pos
        shift += 7


def _iter_fields(buf: memoryview):
    pos = 0
    end = len(buf)
    while pos < end:
        tag, pos = _read_varint(buf, pos)
        field_num = tag >> 3
        wire_type = tag & 0x07
        if wire_type == 0:
            val, pos = _read_varint(buf, pos)
            yield field_num, wire_type, val
        elif wire_type == 1:
            val = bytes(buf[pos : pos + 8])
            pos += 8
            yield field_num, wire_type, val
        elif wire_type == 2:
            length, pos = _read_varint(buf, pos)
            val = buf[pos : pos + length]
            pos += length
            yield field_num, wire_type, val
        elif wire_type == 5:
            val = bytes(buf[pos : pos + 4])
            pos += 4
            yield field_num, wire_type, val
        else:
            raise ValueError(f"Unsupported protobuf wire type: {wire_type}")


def _parse_tensor_proto(buf: memoryview) -> Tuple[List[int], Optional[int], Optional[bytes], List[float]]:
    dims: List[int] = []
    data_type: Optional[int] = None
    raw_data: Optional[bytes] = None
    float_data: List[float] = []
    for fnum, wtype, val in _iter_fields(buf):
        if fnum == 1 and wtype == 0:  # dims (unpacked int64)
            dims.append(val)
        elif fnum == 1 and wtype == 2:  # dims (packed int64)
            p = 0
            while p < len(val):
                d, p = _read_varint(val, p)
                dims.append(d)
        elif fnum == 2 and wtype == 0:  # data_type
            data_type = val
        elif fnum == 4 and wtype == 2:  # packed float_data
            count = len(val) // 4
            float_data.extend(struct.unpack(f"<{count}f", val))
        elif fnum == 4 and wtype == 5:  # unpacked float_data
            float_data.append(struct.unpack("<f", val)[0])
        elif fnum == 9 and wtype == 2:  # raw_data
            raw_data = bytes(val)
    return dims, data_type, raw_data, float_data


def extract_inswapper_emap(onnx_path: Path, out_npy: Path) -> None:
    """Extract the 512x512 emap initializer matrix from inswapper_128.onnx without requiring the onnx package."""
    import numpy as np

    if out_npy.exists() and out_npy.stat().st_size > 1_000_000:
        arr = np.load(out_npy)
        if arr.shape == (512, 512):
            return

    data = onnx_path.read_bytes()
    mv = memoryview(data)

    # ModelProto field 7 = graph (GraphProto)
    graph_mv: Optional[memoryview] = None
    for fnum, wtype, val in _iter_fields(mv):
        if fnum == 7 and wtype == 2:
            graph_mv = val
            break
    if graph_mv is None:
        raise RuntimeError("Could not find GraphProto in inswapper_128.onnx")

    # GraphProto field 5 = initializer (repeated TensorProto)
    candidates = []
    for fnum, wtype, val in _iter_fields(graph_mv):
        if fnum == 5 and wtype == 2:
            dims, dtype, raw_data, float_data = _parse_tensor_proto(val)
            if dims == [512, 512] and dtype == 1:  # ONNX FLOAT = 1
                if raw_data is not None and len(raw_data) == 512 * 512 * 4:
                    arr = np.frombuffer(raw_data, dtype=np.float32).reshape(512, 512).copy()
                    candidates.append(arr)
                elif len(float_data) == 512 * 512:
                    arr = np.array(float_data, dtype=np.float32).reshape(512, 512)
                    candidates.append(arr)

    if not candidates:
        raise RuntimeError("Could not locate 512x512 float32 emap initializer in inswapper_128.onnx")

    # In InsightFace inswapper_128.onnx, the emap matrix is the last initializer (graph.initializer[-1])
    emap = candidates[-1]
    np.save(out_npy, emap)
    print(f"Extracted emap {emap.shape} -> {out_npy}")


def download_file(url: str, dest: Path) -> None:
    if dest.exists() and dest.stat().st_size > 10_000:
        print(f"[ok] {dest.name} ({dest.stat().st_size // (1024 * 1024)} MB)")
        return

    dest.parent.mkdir(parents=True, exist_ok=True)
    part = dest.with_suffix(dest.suffix + ".part")
    curl = shutil.which("curl")
    if not curl:
        raise RuntimeError("curl is required to download models")

    print(f"[downloading] {dest.name} ...")
    cmd = [curl, "-L", "-f", "--retry", "3", "-C", "-", "-o", str(part), url]
    subprocess.run(cmd, check=True)
    part.replace(dest)
    print(f"[saved] {dest.name} ({dest.stat().st_size // (1024 * 1024)} MB)")


def main() -> int:
    parser = argparse.ArgumentParser(description="Setup local ONNX models for motion-face-swap")
    parser.add_argument("--model-dir", type=Path, default=DEFAULT_MODEL_DIR)
    parser.add_argument(
        "--profile",
        choices=["all", "fast", "minimal"],
        default="all",
        help="all: swap+xseg+gpen256+gfpgan1.4; fast: swap+xseg+gpen256; minimal: swap only",
    )
    parser.add_argument("--check", action="store_true", help="Only verify installed models without downloading")
    args = parser.parse_args()

    wanted_roles = {"required"}
    if args.profile in ("fast", "all"):
        wanted_roles.update({"occlusion", "fast"})
    if args.profile == "all":
        wanted_roles.add("quality")

    print(f"[{CREDIT}] Model check/setup", flush=True)
    if args.check:
        missing = []
        for name, (_, role) in MODELS.items():
            if role in wanted_roles:
                p = args.model_dir / name
                if not p.exists() or p.stat().st_size < 10_000:
                    missing.append(name)
        emap = args.model_dir / "inswapper_128_emap.npy"
        if "inswapper_128.onnx" not in missing and not emap.exists():
            missing.append("inswapper_128_emap.npy")
        if missing:
            print(f"[{CREDIT}] Missing:", ", ".join(missing))
            return 2
        print(f"[{CREDIT}] All models ready in", args.model_dir)
        return 0

    for name, (url, role) in MODELS.items():
        if role in wanted_roles:
            download_file(url, args.model_dir / name)

    inswapper_path = args.model_dir / "inswapper_128.onnx"
    if inswapper_path.exists():
        extract_inswapper_emap(inswapper_path, args.model_dir / "inswapper_128_emap.npy")

    return 0


if __name__ == "__main__":
    sys.exit(main())
