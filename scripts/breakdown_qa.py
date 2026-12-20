#!/usr/bin/env python3
"""Pre-swap photo breakdown & post-swap video QA verifier (credit-Arpit09)."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np

SCRIPT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPT_DIR))

import swap  # noqa: E402

CREDIT = "credit-Arpit09"


def estimate_pose_from_kps(kps: np.ndarray) -> Dict[str, float]:
    """Rough yaw/pitch/roll estimate in degrees from 5-point landmarks."""
    le, re, nose, lm, rm = kps.astype(np.float32)
    eye_vec = re - le
    eye_dist = float(np.linalg.norm(eye_vec)) + 1e-6
    roll = float(np.degrees(np.arctan2(eye_vec[1], eye_vec[0])))

    eye_mid = (le + re) * 0.5
    mouth_mid = (lm + rm) * 0.5
    yaw_ratio = float((nose[0] - eye_mid[0]) / eye_dist)
    yaw = float(np.clip(yaw_ratio * 90.0, -90.0, 90.0))

    vert = float(mouth_mid[1] - eye_mid[1]) + 1e-6
    pitch_ratio = float(((nose[1] - eye_mid[1]) / vert) - 0.52)
    pitch = float(np.clip(pitch_ratio * 110.0, -60.0, 60.0))
    return {"yaw_deg": round(yaw, 1), "pitch_deg": round(pitch, 1), "roll_deg": round(roll, 1)}


def crop_stats(bgr: np.ndarray, bbox: np.ndarray) -> Dict[str, float]:
    h, w = bgr.shape[:2]
    x1 = max(0, int(round(float(bbox[0]))))
    y1 = max(0, int(round(float(bbox[1]))))
    x2 = min(w, int(round(float(bbox[2]))))
    y2 = min(h, int(round(float(bbox[3]))))
    if x2 <= x1 + 4 or y2 <= y1 + 4:
        return {"sharpness": 0.0, "brightness": 0.0, "lab_mean": [0.0, 128.0, 128.0]}
    crop = bgr[y1:y2, x1:x2]
    gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
    sharp = float(cv2.Laplacian(gray, cv2.CV_64F).var())
    bright = float(np.mean(gray))
    lab = cv2.cvtColor(crop, cv2.COLOR_BGR2LAB)
    lab_mean = [round(float(v), 2) for v in np.mean(lab.reshape(-1, 3), axis=0)]
    return {"sharpness": round(sharp, 2), "brightness": round(bright, 2), "lab_mean": lab_mean}


def analyze_source(
    source_path: Path,
    model_dir: Path,
    det_size: int,
    threads: int,
) -> Dict:
    img = cv2.imread(str(source_path))
    if img is None:
        raise FileNotFoundError(f"Could not read source photo: {source_path}")
    h, w = img.shape[:2]

    det_path = model_dir / ("retinaface_10g.onnx" if (model_dir / "retinaface_10g.onnx").exists() else "scrfd_2.5g.onnx")
    detector = swap.RetinaFaceDetector(det_path, threads=threads, det_size=det_size)
    embedder = swap.FaceEmbedder(model_dir / "arcface_w600k_r50.onnx", threads=threads)
    mesh68 = (
        swap.FaceMesh68(model_dir / "2dfan4.onnx", threads=threads)
        if (model_dir / "2dfan4.onnx").exists()
        else None
    )

    faces = detector.detect(img, score_thresh=0.30)
    warnings: List[str] = []
    if not faces:
        return {
            "credit": CREDIT,
            "mode": "source",
            "file": str(source_path),
            "resolution": [w, h],
            "face_count": 0,
            "ok": False,
            "warnings": ["No face detected in source photo."],
        }

    best = max(faces, key=lambda f: (f["bbox"][2] - f["bbox"][0]) * (f["bbox"][3] - f["bbox"][1]))
    kps = best["kps"]
    if mesh68 is not None:
        pts68 = mesh68.predict(img, best["bbox"])
        kps = mesh68.kps5_from_68(pts68)

    emb = embedder.embed(img, kps)
    bbox = best["bbox"]
    bw = float(bbox[2] - bbox[0])
    bh = float(bbox[3] - bbox[1])
    area_pct = round(100.0 * (bw * bh) / max(1.0, float(w * h)), 2)
    stats = crop_stats(img, bbox)
    pose = estimate_pose_from_kps(kps)

    if len(faces) > 1:
        warnings.append(f"Multiple faces detected ({len(faces)}); using largest face.")
    if bw < 90 or bh < 90:
        warnings.append(f"Source face is small ({int(bw)}x{int(bh)}px); higher-res close-up recommended.")
    if stats["sharpness"] < 40.0:
        warnings.append(f"Source face may be soft/blurry (sharpness={stats['sharpness']}).")
    if abs(pose["yaw_deg"]) > 22.0:
        warnings.append(f"Source head is turned (yaw={pose['yaw_deg']}°); front-facing photo gives higher similarity.")
    if stats["brightness"] < 55.0:
        warnings.append("Source face is dark; brighter even lighting recommended.")
    elif stats["brightness"] > 215.0:
        warnings.append("Source face may be overexposed.")

    return {
        "credit": CREDIT,
        "mode": "source",
        "file": str(source_path),
        "resolution": [w, h],
        "face_count": len(faces),
        "bbox": [round(float(x), 1) for x in bbox],
        "face_size_px": [round(bw, 1), round(bh, 1)],
        "face_area_pct": area_pct,
        "det_score": round(float(best["score"]), 3),
        "pose": pose,
        "face_quality": stats,
        "embedding_norm": round(float(np.linalg.norm(emb)), 4),
        "ok": True,
        "warnings": warnings,
    }


def make_contact_sheet(
    rows: List[Tuple[int, np.ndarray, np.ndarray, str]],
    source_img: np.ndarray,
    out_path: Path,
    tile_size: int = 256,
) -> None:
    if not rows:
        return
    src_tile = cv2.resize(source_img, (tile_size, tile_size), interpolation=cv2.INTER_AREA)
    cv2.putText(src_tile, "SOURCE", (8, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)

    strips = []
    for frame_idx, orig_crop, out_crop, label in rows:
        o_tile = cv2.resize(orig_crop, (tile_size, tile_size), interpolation=cv2.INTER_AREA)
        s_tile = cv2.resize(out_crop, (tile_size, tile_size), interpolation=cv2.INTER_AREA)
        cv2.putText(o_tile, f"F{frame_idx} ORIG", (8, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 220, 255), 2)
        cv2.putText(s_tile, label[:28], (8, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 80, 255), 2)
        strips.append(np.hstack([o_tile, s_tile, src_tile.copy()]))

    sheet = np.vstack(strips)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out_path), sheet)


def verify_video(
    source_path: Path,
    orig_video: Path,
    swapped_video: Path,
    model_dir: Path,
    det_size: int,
    threads: int,
    sample_step: int,
    min_sim: float,
    contact_sheet: Optional[Path],
    max_sheet_rows: int = 8,
) -> Tuple[Dict, int]:
    src_img = cv2.imread(str(source_path))
    if src_img is None:
        raise FileNotFoundError(f"Could not read source photo: {source_path}")

    det_path = model_dir / ("retinaface_10g.onnx" if (model_dir / "retinaface_10g.onnx").exists() else "scrfd_2.5g.onnx")
    detector = swap.RetinaFaceDetector(det_path, threads=threads, det_size=det_size)
    embedder = swap.FaceEmbedder(model_dir / "arcface_w600k_r50.onnx", threads=threads)
    mesh68 = (
        swap.FaceMesh68(model_dir / "2dfan4.onnx", threads=threads)
        if (model_dir / "2dfan4.onnx").exists()
        else None
    )

    src_faces = detector.detect(src_img, score_thresh=0.30)
    if not src_faces:
        raise RuntimeError("No face detected in source photo.")
    sf = max(src_faces, key=lambda f: (f["bbox"][2] - f["bbox"][0]) * (f["bbox"][3] - f["bbox"][1]))
    s_kps = sf["kps"]
    if mesh68 is not None:
        s_pts = mesh68.predict(src_img, sf["bbox"])
        s_kps = mesh68.kps5_from_68(s_pts)
    src_emb = embedder.embed(src_img, s_kps)

    # Padded face crop of source for contact sheet
    sh, sw = src_img.shape[:2]
    sb = sf["bbox"]
    pad = int(0.35 * max(sb[2] - sb[0], sb[3] - sb[1]))
    src_face_crop = src_img[
        max(0, int(sb[1]) - pad) : min(sh, int(sb[3]) + pad),
        max(0, int(sb[0]) - pad) : min(sw, int(sb[2]) + pad),
    ]

    cap_orig = cv2.VideoCapture(str(orig_video))
    cap_out = cv2.VideoCapture(str(swapped_video))
    if not cap_orig.isOpened():
        raise FileNotFoundError(f"Could not open original video: {orig_video}")
    if not cap_out.isOpened():
        raise FileNotFoundError(f"Could not open swapped video: {swapped_video}")

    fps = float(cap_out.get(cv2.CAP_PROP_FPS) or 24.0)
    samples: List[Dict] = []
    worst_crops: List[Tuple[float, int, np.ndarray, np.ndarray, str]] = []
    prev_sim: Optional[float] = None

    idx = 0
    while True:
        ok1, f_orig = cap_orig.read()
        ok2, f_out = cap_out.read()
        if not ok1 or not ok2:
            break
        if idx % max(1, sample_step) != 0:
            idx += 1
            continue

        faces_out = detector.detect(f_out, score_thresh=0.30)
        faces_orig = detector.detect(f_orig, score_thresh=0.30)
        flags: List[str] = []

        if not faces_out:
            samples.append({"frame": idx, "t_sec": round(idx / fps, 2), "flags": ["missed_face"]})
            idx += 1
            continue

        fo = max(faces_out, key=lambda f: (f["bbox"][2] - f["bbox"][0]) * (f["bbox"][3] - f["bbox"][1]))
        o_kps = fo["kps"]
        if mesh68 is not None:
            o_pts = mesh68.predict(f_out, fo["bbox"])
            o_kps = mesh68.kps5_from_68(o_pts)
        emb_out = embedder.embed(f_out, o_kps)
        sim_src = float(np.dot(src_emb, emb_out))
        pose = estimate_pose_from_kps(o_kps)

        sim_orig = None
        color_delta = 0.0
        sharp_ratio = 1.0
        face_diff = 0.0
        st_out = crop_stats(f_out, fo["bbox"])

        if faces_orig:
            fr = max(faces_orig, key=lambda f: (f["bbox"][2] - f["bbox"][0]) * (f["bbox"][3] - f["bbox"][1]))
            r_kps = fr["kps"]
            if mesh68 is not None:
                r_pts = mesh68.predict(f_orig, fr["bbox"])
                r_kps = mesh68.kps5_from_68(r_pts)
            emb_orig = embedder.embed(f_orig, r_kps)
            sim_orig = float(np.dot(emb_orig, emb_out))
            st_orig = crop_stats(f_orig, fr["bbox"])
            color_delta = float(
                np.linalg.norm(np.array(st_out["lab_mean"], dtype=np.float32) - np.array(st_orig["lab_mean"], dtype=np.float32))
            )
            sharp_ratio = st_out["sharpness"] / max(1.0, st_orig["sharpness"])

            fh, fw = f_orig.shape[:2]
            bx1, by1, bx2, by2 = [int(round(float(v))) for v in fr["bbox"]]
            bx1, by1 = max(0, bx1), max(0, by1)
            bx2, by2 = min(fw, bx2), min(fh, by2)
            if bx2 > bx1 and by2 > by1:
                face_diff = float(
                    np.mean(np.abs(f_orig[by1:by2, bx1:bx2].astype(np.float32) - f_out[by1:by2, bx1:bx2].astype(np.float32)))
                )

            if sim_orig > sim_src:
                flags.append("original_person_leak")
        if sim_src < min_sim:
            flags.append("low_identity")
        if prev_sim is not None and abs(sim_src - prev_sim) > 0.22:
            flags.append("flicker_glitch")
        if color_delta > 18.0:
            flags.append("color_mismatch")
        if sharp_ratio < 0.40 or sharp_ratio > 2.80:
            flags.append("unreal_sharpness")

        prev_sim = sim_src
        entry = {
            "frame": idx,
            "t_sec": round(idx / fps, 2),
            "sim_src": round(sim_src, 4),
            "sim_orig": round(sim_orig, 4) if sim_orig is not None else None,
            "face_diff": round(face_diff, 2),
            "color_delta_lab": round(color_delta, 2),
            "sharpness_ratio": round(sharp_ratio, 2),
            "yaw_deg": pose["yaw_deg"],
            "flags": flags,
        }
        samples.append(entry)

        if contact_sheet is not None and (flags or len(worst_crops) < max_sheet_rows):
            fh, fw = f_out.shape[:2]
            fb = fo["bbox"]
            fpad = int(0.35 * max(fb[2] - fb[0], fb[3] - fb[1]))
            x1, y1 = max(0, int(fb[0]) - fpad), max(0, int(fb[1]) - fpad)
            x2, y2 = min(fw, int(fb[2]) + fpad), min(fh, int(fb[3]) + fpad)
            label = f"F{idx} s={sim_src:.2f}" + (f" o={sim_orig:.2f}" if sim_orig is not None else "")
            if flags:
                label += " !"
            worst_crops.append((sim_src, idx, f_orig[y1:y2, x1:x2].copy(), f_out[y1:y2, x1:x2].copy(), label))

        idx += 1

    cap_orig.release()
    cap_out.release()

    sims = [s["sim_src"] for s in samples if "sim_src" in s]
    leak_frames = [s["frame"] for s in samples if "original_person_leak" in s["flags"]]
    low_id_frames = [s["frame"] for s in samples if "low_identity" in s["flags"]]
    flicker_frames = [s["frame"] for s in samples if "flicker_glitch" in s["flags"]]
    color_frames = [s["frame"] for s in samples if "color_mismatch" in s["flags"]]
    sharp_frames = [s["frame"] for s in samples if "unreal_sharpness" in s["flags"]]
    missed_frames = [s["frame"] for s in samples if "missed_face" in s["flags"]]

    if contact_sheet is not None and worst_crops:
        worst_crops.sort(key=lambda t: t[0])
        selected = [(fi, oc, sc, lbl) for _, fi, oc, sc, lbl in worst_crops[:max_sheet_rows]]
        make_contact_sheet(selected, src_face_crop, contact_sheet)

    passed = (len(leak_frames) == 0) and (len(missed_frames) == 0) and (len(low_id_frames) <= max(1, int(0.05 * len(samples))))
    summary = {
        "credit": CREDIT,
        "mode": "verify",
        "source": str(source_path),
        "orig_video": str(orig_video),
        "swapped_video": str(swapped_video),
        "total_frames_compared": idx,
        "sampled_frames": len(samples),
        "sample_step": sample_step,
        "fps": round(fps, 2),
        "arcface_cosine_vs_source": {
            "min": round(float(min(sims)), 4) if sims else 0.0,
            "p10": round(float(np.percentile(sims, 10)), 4) if sims else 0.0,
            "avg": round(float(np.mean(sims)), 4) if sims else 0.0,
            "max": round(float(max(sims)), 4) if sims else 0.0,
            "note": (
                "Raw ArcFace cosine similarity (not a fake percentage). "
                "Same-person cross-lighting/pose photos typically score 0.60-0.85."
            ),
        },
        "issues": {
            "original_person_leak_count": len(leak_frames),
            "original_person_leak_frames": leak_frames,
            "low_identity_count": len(low_id_frames),
            "low_identity_frames": low_id_frames,
            "missed_face_count": len(missed_frames),
            "missed_face_frames": missed_frames,
            "flicker_glitch_count": len(flicker_frames),
            "flicker_glitch_frames": flicker_frames,
            "color_mismatch_count": len(color_frames),
            "color_mismatch_frames": color_frames,
            "unreal_sharpness_count": len(sharp_frames),
            "unreal_sharpness_frames": sharp_frames,
        },
        "status": "PASS" if passed else "FAIL",
        "worst_frames": sorted([s for s in samples if "sim_src" in s], key=lambda x: x["sim_src"])[:10],
        "contact_sheet": str(contact_sheet) if contact_sheet else None,
        "samples": samples,
    }
    return summary, (0 if passed else 2)


def main() -> int:
    parser = argparse.ArgumentParser(description="MeshSwap-Video photo breakdown & post-swap QA verifier")
    parser.add_argument("--mode", choices=["source", "verify"], required=True)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--orig-video", type=Path, default=None)
    parser.add_argument("--swapped-video", type=Path, default=None)
    parser.add_argument("--model-dir", type=Path, default=swap.DEFAULT_MODEL_DIR)
    parser.add_argument("--det-size", type=int, default=640)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--sample-step", type=int, default=3)
    parser.add_argument("--min-sim", type=float, default=0.50, help="Minimum ArcFace cosine similarity")
    parser.add_argument("--report", type=Path, default=None, help="Optional JSON report output path")
    parser.add_argument("--contact-sheet", type=Path, default=None, help="Optional worst-frames PNG contact sheet")
    args = parser.parse_args()

    if args.mode == "source":
        result = analyze_source(args.source, args.model_dir, args.det_size, args.threads)
        rc = 0 if result["ok"] else 2
    else:
        if not args.orig_video or not args.swapped_video:
            parser.error("--orig-video and --swapped-video are required for --mode verify")
        result, rc = verify_video(
            args.source,
            args.orig_video,
            args.swapped_video,
            args.model_dir,
            args.det_size,
            args.threads,
            args.sample_step,
            args.min_sim,
            args.contact_sheet,
        )

    if args.report:
        args.report.parent.mkdir(parents=True, exist_ok=True)
        args.report.write_text(json.dumps(result, indent=2))

    # Print concise summary without dumping every sample unless no report file
    printed = dict(result)
    if args.report and "samples" in printed:
        printed.pop("samples", None)
    print(f"[{CREDIT}] Breakdown QA ({args.mode})")
    print(json.dumps(printed, indent=2))
    return rc


if __name__ == "__main__":
    raise SystemExit(main())
