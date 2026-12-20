#!/usr/bin/env python3
"""Openjutsu-style CPU-compatible post-processing & multi-person suite for MeshSwap-Video (credit-Arpit09).

Modes:
  - find-people : Scan a video, cluster distinct people via ArcFace, export crops & JSON index.
  - fix-faces   : Close-up 512x512 re-swap & feathered stitch ONLY on weak/flagged frames.
  - fix-colors  : Soften harsh AI contrast + filmic tone mapping + relight look presets.
  - list-presets: List all built-in color/relight presets.

Note: Runs 100% locally on CPU/ONNX + OpenCV + ffmpeg (no GPU required).
For full generative body/clothes/object diffusion swap (MiniMax H3 / FLUX), see references/OPENJUTSU_CLOUD_GPU.md.
"""

from __future__ import annotations

import argparse
import gc
import json
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Dict, List, Optional, Set, Tuple

import cv2
import numpy as np

SCRIPT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPT_DIR))

import swap  # noqa: E402

CREDIT = "credit-Arpit09"

RELIGHT_PRESETS: Dict[str, Dict] = {
    "neutral": {"contrast_soften": 0.18, "gamma": 1.0, "sat": 1.0, "temp": 0.0, "tint": 0.0, "vignette": 0.0, "bw": False},
    "golden_backlight": {"contrast_soften": 0.15, "gamma": 1.06, "sat": 1.12, "temp": 18.0, "tint": 3.0, "vignette": 0.22, "bw": False},
    "warm_studio": {"contrast_soften": 0.20, "gamma": 1.03, "sat": 1.05, "temp": 10.0, "tint": 2.0, "vignette": 0.10, "bw": False},
    "cool_night": {"contrast_soften": 0.16, "gamma": 0.94, "sat": 0.92, "temp": -16.0, "tint": -2.0, "vignette": 0.28, "bw": False},
    "teal_orange": {"contrast_soften": 0.12, "gamma": 1.02, "sat": 1.14, "temp": 8.0, "tint": -5.0, "vignette": 0.18, "bw": False},
    "magenta_club": {"contrast_soften": 0.14, "gamma": 0.98, "sat": 1.22, "temp": 4.0, "tint": 18.0, "vignette": 0.25, "bw": False},
    "teal_lasers": {"contrast_soften": 0.14, "gamma": 0.96, "sat": 1.16, "temp": -14.0, "tint": -10.0, "vignette": 0.24, "bw": False},
    "soft_pastel": {"contrast_soften": 0.28, "gamma": 1.08, "sat": 0.85, "temp": 5.0, "tint": 4.0, "vignette": 0.05, "bw": False},
    "vintage_film": {"contrast_soften": 0.22, "gamma": 1.04, "sat": 0.88, "temp": 9.0, "tint": 2.0, "vignette": 0.20, "bw": False},
    "bw_cinema": {"contrast_soften": 0.20, "gamma": 1.0, "sat": 0.0, "temp": 0.0, "tint": 0.0, "vignette": 0.18, "bw": True},
    "noir": {"contrast_soften": 0.10, "gamma": 0.92, "sat": 0.0, "temp": 0.0, "tint": 0.0, "vignette": 0.35, "bw": True},
    "clean_natural": {"contrast_soften": 0.25, "gamma": 1.02, "sat": 0.98, "temp": 0.0, "tint": 0.0, "vignette": 0.0, "bw": False},
}


def mux_with_audio(frames_video: Path, orig_video: Path, output_path: Path) -> None:
    ffmpeg = shutil.which("ffmpeg")
    if not ffmpeg:
        raise RuntimeError("ffmpeg is required for video output")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    cmd = [
        ffmpeg, "-y", "-hide_banner", "-loglevel", "error",
        "-i", str(frames_video),
        "-i", str(orig_video),
        "-map", "0:v:0",
        "-map", "1:a?",
        "-c:v", "libx264", "-preset", "medium", "-crf", "18", "-pix_fmt", "yuv420p",
        "-c:a", "aac", "-b:a", "192k",
        "-shortest",
        str(output_path),
    ]
    subprocess.run(cmd, check=True)


def apply_color_grade(bgr: np.ndarray, cfg: Dict, strength: float = 1.0) -> np.ndarray:
    """Openjutsu-style fine-detail contrast softening + filmic tone mapping + relight grade."""
    f = bgr.astype(np.float32)

    # 1. Soften overly harsh AI micro-contrast (preserves edges)
    soft_amt = float(cfg.get("contrast_soften", 0.0)) * strength
    if soft_amt > 0.01:
        smooth = cv2.bilateralFilter(bgr, d=5, sigmaColor=22, sigmaSpace=22).astype(np.float32)
        f = f * (1.0 - soft_amt) + smooth * soft_amt

    # 2. Gentle gamma / exposure curve
    gamma = 1.0 + (float(cfg.get("gamma", 1.0)) - 1.0) * strength
    if abs(gamma - 1.0) > 1e-3:
        f = 255.0 * np.power(np.clip(f / 255.0, 0.0, 1.0), 1.0 / max(0.2, gamma))

    # 3. Temperature & tint shift in BGR
    temp = float(cfg.get("temp", 0.0)) * strength
    tint = float(cfg.get("tint", 0.0)) * strength
    if abs(temp) > 0.1 or abs(tint) > 0.1:
        f[:, :, 2] += temp          # Red
        f[:, :, 0] -= temp * 0.85   # Blue
        f[:, :, 1] -= tint * 0.55   # Green (negative = magenta)
        f[:, :, 2] += tint * 0.35

    out = np.clip(f, 0, 255).astype(np.uint8)

    # 4. Saturation / B&W
    if cfg.get("bw", False) and strength > 0.01:
        gray = cv2.cvtColor(cv2.cvtColor(out, cv2.COLOR_BGR2GRAY), cv2.COLOR_GRAY2BGR)
        out = cv2.addWeighted(gray, strength, out, 1.0 - strength, 0.0)
    else:
        sat = 1.0 + (float(cfg.get("sat", 1.0)) - 1.0) * strength
        if abs(sat - 1.0) > 1e-2:
            hsv = cv2.cvtColor(out, cv2.COLOR_BGR2HSV).astype(np.float32)
            hsv[:, :, 1] = np.clip(hsv[:, :, 1] * sat, 0, 255)
            out = cv2.cvtColor(hsv.astype(np.uint8), cv2.COLOR_HSV2BGR)

    # 5. Subtle cinematic vignette
    vig = float(cfg.get("vignette", 0.0)) * strength
    if vig > 0.01:
        h, w = out.shape[:2]
        yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
        cy, cx = h * 0.5, w * 0.5
        rad = np.sqrt(((xx - cx) / (cx + 1e-6)) ** 2 + ((yy - cy) / (cy + 1e-6)) ** 2)
        v_mask = np.clip(1.0 - vig * np.clip(rad - 0.35, 0.0, 1.2), 0.25, 1.0)[:, :, None]
        out = np.clip(out.astype(np.float32) * v_mask, 0, 255).astype(np.uint8)

    return out


def cmd_find_people(args: argparse.Namespace) -> int:
    model_dir = args.model_dir
    det_path = model_dir / ("retinaface_10g.onnx" if (model_dir / "retinaface_10g.onnx").exists() else "scrfd_2.5g.onnx")
    detector = swap.RetinaFaceDetector(det_path, threads=args.threads, det_size=args.det_size)
    embedder = swap.FaceEmbedder(model_dir / "arcface_w600k_r50.onnx", threads=args.threads)

    cap = cv2.VideoCapture(str(args.video))
    if not cap.isOpened():
        raise FileNotFoundError(f"Could not open video: {args.video}")
    fps = float(cap.get(cv2.CAP_PROP_FPS) or 24.0)
    out_dir = args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    clusters: List[Dict] = []
    idx = 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        if idx % max(1, args.sample_step) != 0:
            idx += 1
            continue
        faces = detector.detect(frame, score_thresh=0.40)
        for f in faces:
            bw = float(f["bbox"][2] - f["bbox"][0])
            bh = float(f["bbox"][3] - f["bbox"][1])
            if bw < 28 or bh < 28:
                continue
            emb = embedder.embed(frame, f["kps"])
            matched = None
            best_sim = args.cluster_thresh
            for cl in clusters:
                sim = float(np.dot(cl["emb"], emb))
                if sim > best_sim:
                    best_sim = sim
                    matched = cl
            area = bw * bh
            if matched is None:
                cid = len(clusters)
                fh, fw = frame.shape[:2]
                pad = int(0.35 * max(bw, bh))
                x1, y1 = max(0, int(f["bbox"][0]) - pad), max(0, int(f["bbox"][1]) - pad)
                x2, y2 = min(fw, int(f["bbox"][2]) + pad), min(fh, int(f["bbox"][3]) + pad)
                crop = frame[y1:y2, x1:x2].copy()
                crop_path = out_dir / f"person_{cid:02d}.jpg"
                cv2.imwrite(str(crop_path), crop)
                clusters.append({
                    "person_id": cid,
                    "emb": emb.copy(),
                    "count": 1,
                    "first_frame": idx,
                    "last_frame": idx,
                    "best_area": area,
                    "crop": str(crop_path),
                    "sample_frames": [idx],
                })
            else:
                matched["count"] += 1
                matched["last_frame"] = idx
                matched["emb"] = (matched["emb"] * 0.90 + emb * 0.10)
                matched["emb"] /= (np.linalg.norm(matched["emb"]) + 1e-12)
                if len(matched["sample_frames"]) < 10:
                    matched["sample_frames"].append(idx)
                if area > matched["best_area"]:
                    matched["best_area"] = area
                    fh, fw = frame.shape[:2]
                    pad = int(0.35 * max(bw, bh))
                    x1, y1 = max(0, int(f["bbox"][0]) - pad), max(0, int(f["bbox"][1]) - pad)
                    x2, y2 = min(fw, int(f["bbox"][2]) + pad), min(fh, int(f["bbox"][3]) + pad)
                    cv2.imwrite(matched["crop"], frame[y1:y2, x1:x2])
        idx += 1
    cap.release()

    clusters.sort(key=lambda c: c["count"], reverse=True)
    people = [
        {
            "person_id": i,
            "appearances_sampled": c["count"],
            "first_sec": round(c["first_frame"] / fps, 2),
            "last_sec": round(c["last_frame"] / fps, 2),
            "crop": c["crop"],
            "sample_frames": c["sample_frames"],
        }
        for i, c in enumerate(clusters)
    ]
    report = {
        "credit": CREDIT,
        "mode": "find-people",
        "video": str(args.video),
        "total_frames_scanned": idx,
        "people_found": len(people),
        "people": people,
    }
    report_path = out_dir / "people.json"
    report_path.write_text(json.dumps(report, indent=2))
    print(f"[{CREDIT}] Found {len(people)} distinct person(s) -> {report_path}")
    print(json.dumps(report, indent=2))
    return 0


def parse_target_frames(frames_arg: Optional[str], qa_report: Optional[Path], pad: int) -> Set[int]:
    centers: List[int] = []
    if frames_arg:
        for tok in frames_arg.split(","):
            tok = tok.strip()
            if "-" in tok:
                a, b = tok.split("-", 1)
                centers.extend(range(int(a), int(b) + 1))
            elif tok:
                centers.append(int(tok))
    if qa_report and qa_report.exists():
        data = json.loads(qa_report.read_text())
        issues = data.get("issues", {})
        for key in ("original_person_leak_frames", "low_identity_frames", "missed_face_frames"):
            centers.extend(int(x) for x in issues.get(key, []))
    out: Set[int] = set()
    for c in centers:
        for d in range(-pad, pad + 1):
            if c + d >= 0:
                out.add(c + d)
    return out


def cmd_fix_faces(args: argparse.Namespace) -> int:
    """Openjutsu-style close-up 512x512 re-swap & stitch on ONLY flagged/weak frames."""
    target_frames = parse_target_frames(args.frames, args.qa_report, args.pad_frames)
    if not target_frames:
        print(f"[{CREDIT}] Fix faces: no flagged frames to repair; copying input -> {args.output}")
        shutil.copy2(args.video, args.output)
        return 0

    print(f"[{CREDIT}] Fix faces: repairing {len(target_frames)} frame(s) at close-up 512x512 (gfpgan + mask-guard)")
    model_dir = args.model_dir
    det_path = model_dir / ("retinaface_10g.onnx" if (model_dir / "retinaface_10g.onnx").exists() else "scrfd_2.5g.onnx")
    detector = swap.RetinaFaceDetector(det_path, threads=args.threads, det_size=640)
    embedder = swap.FaceEmbedder(model_dir / "arcface_w600k_r50.onnx", threads=args.threads)
    mesh68 = swap.FaceMesh68(model_dir / "2dfan4.onnx", threads=args.threads) if (model_dir / "2dfan4.onnx").exists() else None

    src_emb = swap.build_source_embedding(args.source, detector, embedder, mesh68)

    # Pre-detect only target frames
    cap = cv2.VideoCapture(str(args.video))
    if not cap.isOpened():
        raise FileNotFoundError(f"Could not open video: {args.video}")
    fps = float(cap.get(cv2.CAP_PROP_FPS) or 24.0)
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    tracked: Dict[int, List[Dict[str, np.ndarray]]] = {}
    idx = 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        if idx in target_frames:
            faces = detector.detect(frame, score_thresh=0.30)
            chosen = swap.select_faces(faces, frame, "largest", embedder, None)
            if mesh68 is not None:
                for f in chosen:
                    pts = mesh68.predict(frame, f["bbox"])
                    f["pts68"] = pts
                    f["kps"] = mesh68.kps5_from_68(pts)
            if chosen:
                tracked[idx] = chosen
        idx += 1
    cap.release()

    del detector, embedder, mesh68
    gc.collect()

    swapper = swap.FaceSwapper(model_dir / "inswapper_128.onnx", model_dir / "inswapper_128_emap.npy", args.threads)
    latent = swapper.prepare_latent(src_emb)
    enh_path = model_dir / ("gfpgan_1.4.onnx" if (model_dir / "gfpgan_1.4.onnx").exists() else "gpen_bfr_256.onnx")
    enhancer = swap.FaceEnhancer(enh_path, args.threads)
    occlusion = swap.OcclusionMasker(model_dir / "dfl_xseg.onnx", args.threads) if (model_dir / "dfl_xseg.onnx").exists() else None
    soft_box_128 = swap.make_soft_box_mask(128, padding=0.04, blur_ratio=0.08)

    tmp_video = args.output.with_suffix(".fixtmp.mp4")
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(str(tmp_video), fourcc, fps, (w, h))

    cap = cv2.VideoCapture(str(args.video))
    idx = 0
    repaired = 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        if idx in tracked:
            # Drop BiSeNet on repair pass so extreme side-profile angles never lose face coverage
            frame = swap.process_face_swap(
                frame,
                tracked[idx],
                swapper,
                latent,
                enhancer,
                occlusion,
                None,
                args.color_match,
                args.enhance_blend,
                soft_box_128,
                mask_guard=True,
            )
            repaired += 1
        writer.write(frame)
        idx += 1
    cap.release()
    writer.release()

    mux_with_audio(tmp_video, args.orig_audio_from or args.video, args.output)
    tmp_video.unlink(missing_ok=True)
    print(f"[{CREDIT}] Fix faces complete: repaired {repaired}/{len(target_frames)} target frames -> {args.output}")
    return 0


def cmd_fix_colors(args: argparse.Namespace) -> int:
    cfg = RELIGHT_PRESETS[args.preset]
    cap = cv2.VideoCapture(str(args.video))
    if not cap.isOpened():
        raise FileNotFoundError(f"Could not open video: {args.video}")
    fps = float(cap.get(cv2.CAP_PROP_FPS) or 24.0)
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    tmp_video = args.output.with_suffix(".coltmp.mp4")
    writer = cv2.VideoWriter(str(tmp_video), cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))
    idx = 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        writer.write(apply_color_grade(frame, cfg, args.strength))
        idx += 1
    cap.release()
    writer.release()

    mux_with_audio(tmp_video, args.video, args.output)
    tmp_video.unlink(missing_ok=True)
    print(f"[{CREDIT}] Fix colours complete ({args.preset}, strength={args.strength}, {idx} frames) -> {args.output}")
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description="Openjutsu-style CPU-compatible suite for MeshSwap-Video")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_list = sub.add_parser("list-presets", help="List built-in relight & color presets")
    p_list.set_defaults(func=lambda _a: print(f"[{CREDIT}] Presets: " + ", ".join(RELIGHT_PRESETS.keys())) or 0)

    p_find = sub.add_parser("find-people", help="Cluster distinct people in a video (Advanced Motion Transfer)")
    p_find.add_argument("--video", type=Path, required=True)
    p_find.add_argument("--out-dir", type=Path, required=True)
    p_find.add_argument("--model-dir", type=Path, default=swap.DEFAULT_MODEL_DIR)
    p_find.add_argument("--det-size", type=int, default=640)
    p_find.add_argument("--sample-step", type=int, default=8)
    p_find.add_argument("--cluster-thresh", type=float, default=0.45)
    p_find.add_argument("--threads", type=int, default=4)
    p_find.set_defaults(func=cmd_find_people)

    p_fix = sub.add_parser("fix-faces", help="Close-up 512x512 re-swap & stitch on flagged/weak frames")
    p_fix.add_argument("--source", type=Path, action="append", required=True)
    p_fix.add_argument("--video", type=Path, required=True, help="Already-swapped video to repair")
    p_fix.add_argument("--output", type=Path, required=True)
    p_fix.add_argument("--orig-audio-from", type=Path, default=None)
    p_fix.add_argument("--qa-report", type=Path, default=None)
    p_fix.add_argument("--frames", type=str, default=None, help="Comma-separated frame indices or ranges, e.g. 45-50,219")
    p_fix.add_argument("--pad-frames", type=int, default=2)
    p_fix.add_argument("--enhance-blend", type=float, default=0.72)
    p_fix.add_argument("--color-match", type=float, default=0.72)
    p_fix.add_argument("--model-dir", type=Path, default=swap.DEFAULT_MODEL_DIR)
    p_fix.add_argument("--threads", type=int, default=4)
    p_fix.set_defaults(func=cmd_fix_faces)

    p_col = sub.add_parser("fix-colors", help="Soften harsh contrast + cinematic tone mapping + relight presets")
    p_col.add_argument("--video", type=Path, required=True)
    p_col.add_argument("--output", type=Path, required=True)
    p_col.add_argument("--preset", choices=list(RELIGHT_PRESETS.keys()), default="clean_natural")
    p_col.add_argument("--strength", type=float, default=0.85)
    p_col.set_defaults(func=cmd_fix_colors)

    args = parser.parse_args()
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
