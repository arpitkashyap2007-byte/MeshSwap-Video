#!/usr/bin/env python3
"""Local on-device AI face swap with 68-point mesh tracking, BiSeNet parsing, XSeg occlusion, and Laplacian pyramid blending."""

import argparse
import gc
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path
from typing import Callable, Dict, List, Optional, Tuple

import cv2
import numpy as np
import onnxruntime as ort

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from setup_models import DEFAULT_MODEL_DIR, extract_inswapper_emap

ARCFACE_DST_112 = np.array(
    [
        [38.2946, 51.6963],
        [73.5318, 51.5014],
        [56.0252, 71.7366],
        [41.5493, 92.3655],
        [70.7299, 92.2041],
    ],
    dtype=np.float32,
)

FFHQ_DST_512 = np.array(
    [
        [192.98138, 239.94708],
        [318.90277, 240.19360],
        [256.63416, 314.01935],
        [201.26117, 371.41043],
        [313.08905, 371.15118],
    ],
    dtype=np.float32,
)

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".webp", ".bmp", ".tiff"}
BISENET_FACE_CLASSES = (1, 2, 3, 4, 5, 10, 11, 12, 13)
CREDIT = "credit-Arpit09"


def create_session(model_path: Path, threads: int) -> ort.InferenceSession:
    if not model_path.exists():
        raise FileNotFoundError(f"Missing model: {model_path}. Run setup_models.py first.")
    opts = ort.SessionOptions()
    opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    opts.intra_op_num_threads = threads
    opts.inter_op_num_threads = 1
    opts.log_severity_level = 3
    return ort.InferenceSession(
        str(model_path), sess_options=opts, providers=["CPUExecutionProvider"]
    )


def get_align_dst(size: int, mode: str) -> np.ndarray:
    if mode == "arcface":
        if size % 112 == 0:
            ratio = float(size) / 112.0
            diff_x = 0.0
        else:
            ratio = float(size) / 128.0
            diff_x = 8.0 * ratio
        dst = ARCFACE_DST_112 * ratio
        dst[:, 0] += diff_x
        return dst
    if mode == "ffhq":
        return FFHQ_DST_512 * (float(size) / 512.0)
    raise ValueError(f"Unknown alignment mode: {mode}")


def estimate_norm(kps: np.ndarray, size: int, mode: str = "arcface") -> np.ndarray:
    dst = get_align_dst(size, mode)
    matrix, _ = cv2.estimateAffinePartial2D(kps.astype(np.float32), dst, method=cv2.LMEDS)
    if matrix is None:
        matrix, _ = cv2.estimateAffinePartial2D(kps.astype(np.float32), dst, method=cv2.RANSAC)
    if matrix is None:
        raise RuntimeError("Failed to estimate affine transform from 5 landmarks")
    return matrix


def to_3x3(m23: np.ndarray) -> np.ndarray:
    m = np.eye(3, dtype=np.float64)
    m[:2, :] = m23
    return m


def nms(boxes: np.ndarray, scores: np.ndarray, iou_thresh: float = 0.4) -> List[int]:
    if len(boxes) == 0:
        return []
    x1, y1, x2, y2 = boxes[:, 0], boxes[:, 1], boxes[:, 2], boxes[:, 3]
    areas = (x2 - x1 + 1.0) * (y2 - y1 + 1.0)
    order = scores.argsort()[::-1]
    keep: List[int] = []
    while order.size > 0:
        i = int(order[0])
        keep.append(i)
        xx1 = np.maximum(x1[i], x1[order[1:]])
        yy1 = np.maximum(y1[i], y1[order[1:]])
        xx2 = np.minimum(x2[i], x2[order[1:]])
        yy2 = np.minimum(y2[i], y2[order[1:]])
        w = np.maximum(0.0, xx2 - xx1 + 1.0)
        h = np.maximum(0.0, yy2 - yy1 + 1.0)
        inter = w * h
        ovr = inter / (areas[i] + areas[order[1:]] - inter + 1e-6)
        inds = np.where(ovr <= iou_thresh)[0]
        order = order[inds + 1]
    return keep


class RetinaFaceDetector:
    """SCRFD-2.5G / RetinaFace-10G ONNX detector returning bounding boxes and 5 keypoints."""

    def __init__(self, model_path: Path, threads: int, det_size: int = 480):
        self.session = create_session(model_path, threads)
        self.input_name = self.session.get_inputs()[0].name
        self.det_size = det_size
        self.strides = [8, 16, 32]
        self.num_anchors = 2
        self._anchor_cache: Dict[Tuple[int, int, int], np.ndarray] = {}

    def _get_anchors(self, height: int, width: int, stride: int) -> np.ndarray:
        key = (height, width, stride)
        if key not in self._anchor_cache:
            y, x = np.mgrid[:height, :width]
            centers = np.stack((x, y), axis=-1).astype(np.float32) * stride
            centers = np.stack([centers] * self.num_anchors, axis=-2).reshape(-1, 2)
            self._anchor_cache[key] = centers
        return self._anchor_cache[key]

    def detect(self, bgr: np.ndarray, score_thresh: float = 0.45) -> List[Dict[str, np.ndarray]]:
        h, w = bgr.shape[:2]
        im_ratio = float(h) / float(w)
        if im_ratio > 1.0:
            new_h = self.det_size
            new_w = max(1, int(new_h / im_ratio))
        else:
            new_w = self.det_size
            new_h = max(1, int(new_w * im_ratio))
        det_scale = float(new_h) / float(h)

        resized = cv2.resize(bgr, (new_w, new_h), interpolation=cv2.INTER_LINEAR)
        canvas = np.zeros((self.det_size, self.det_size, 3), dtype=np.uint8)
        canvas[:new_h, :new_w, :] = resized

        blob = cv2.dnn.blobFromImage(
            canvas, 1.0 / 128.0, (self.det_size, self.det_size), (127.5, 127.5, 127.5), swapRB=True
        )
        outs = self.session.run(None, {self.input_name: blob})
        fmc = len(self.strides)

        all_scores, all_bboxes, all_kps = [], [], []
        for idx, stride in enumerate(self.strides):
            scores = outs[idx].reshape(-1)
            bbox_preds = outs[idx + fmc].reshape(-1, 4) * stride
            kps_preds = outs[idx + fmc * 2].reshape(-1, 10) * stride
            fh = self.det_size // stride
            fw = self.det_size // stride
            centers = self._get_anchors(fh, fw, stride)
            pos = np.where(scores >= score_thresh)[0]
            if len(pos) == 0:
                continue
            c = centers[pos]
            b = bbox_preds[pos]
            x1 = c[:, 0] - b[:, 0]
            y1 = c[:, 1] - b[:, 1]
            x2 = c[:, 0] + b[:, 2]
            y2 = c[:, 1] + b[:, 3]
            bboxes = np.stack([x1, y1, x2, y2], axis=-1) / det_scale
            kp = (c[:, None, :] + kps_preds[pos].reshape(-1, 5, 2)) / det_scale
            all_scores.append(scores[pos])
            all_bboxes.append(bboxes)
            all_kps.append(kp)

        if not all_scores:
            return []

        scores_cat = np.concatenate(all_scores, axis=0)
        bboxes_cat = np.concatenate(all_bboxes, axis=0)
        kps_cat = np.concatenate(all_kps, axis=0)
        keep = nms(bboxes_cat, scores_cat, 0.4)
        return [
            {"bbox": bboxes_cat[i], "score": float(scores_cat[i]), "kps": kps_cat[i]}
            for i in keep
        ]


class FaceMesh68:
    """2DFAN4 68-point facial landmark mesh detector for sub-pixel alignment and rotation silhouette masking."""

    def __init__(self, model_path: Path, threads: int):
        self.session = create_session(model_path, threads)
        self.input_name = self.session.get_inputs()[0].name

    def predict(self, bgr: np.ndarray, bbox: np.ndarray) -> np.ndarray:
        cx = float(bbox[0] + bbox[2]) * 0.5
        cy = float(bbox[1] + bbox[3]) * 0.5
        sz = max(float(bbox[2] - bbox[0]), float(bbox[3] - bbox[1]), 16.0) * 1.35
        m_box = cv2.getRotationMatrix2D((cx, cy), 0.0, 256.0 / sz)
        m_box[0, 2] += 128.0 - cx
        m_box[1, 2] += 128.0 - cy
        crop = cv2.warpAffine(bgr, m_box, (256, 256), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
        rgb = cv2.cvtColor(crop, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
        blob = np.transpose(rgb, (2, 0, 1))[None, ...]
        lmk = self.session.run(None, {self.input_name: blob})[0][0]
        pts_256 = lmk[:, :2] * 4.0
        inv_m = cv2.invertAffineTransform(m_box)
        ones = np.ones((68, 1), dtype=np.float32)
        pts_frame = (np.hstack([pts_256, ones]) @ inv_m.T).astype(np.float32)
        return pts_frame

    @staticmethod
    def kps5_from_68(pts68: np.ndarray) -> np.ndarray:
        left_eye = pts68[36:42].mean(axis=0)
        right_eye = pts68[42:48].mean(axis=0)
        nose = pts68[30]
        mouth_left = pts68[48]
        mouth_right = pts68[54]
        return np.stack([left_eye, right_eye, nose, mouth_left, mouth_right], axis=0).astype(np.float32)


class FaceEmbedder:
    """ArcFace W600K R50 identity embedding extractor."""

    def __init__(self, model_path: Path, threads: int):
        self.session = create_session(model_path, threads)
        self.input_name = self.session.get_inputs()[0].name

    def embed(self, bgr: np.ndarray, kps: np.ndarray) -> np.ndarray:
        m = estimate_norm(kps, 112, "arcface")
        crop = cv2.warpAffine(bgr, m, (112, 112), borderValue=0.0)
        blob = cv2.dnn.blobFromImage(
            crop, 1.0 / 127.5, (112, 112), (127.5, 127.5, 127.5), swapRB=True
        )
        feat = self.session.run(None, {self.input_name: blob})[0].reshape(-1).astype(np.float32)
        return feat / (np.linalg.norm(feat) + 1e-12)


class FaceSwapper:
    """InsightFace Inswapper-128 ONNX runner."""

    def __init__(self, model_path: Path, emap_path: Path, threads: int):
        if not emap_path.exists():
            extract_inswapper_emap(model_path, emap_path)
        self.emap = np.load(emap_path).astype(np.float32)
        self.session = create_session(model_path, threads)
        inputs = self.session.get_inputs()
        self.target_input = inputs[0].name
        self.source_input = inputs[1].name

    def prepare_latent(self, arcface_embedding: np.ndarray) -> np.ndarray:
        latent = arcface_embedding.reshape(1, -1) @ self.emap
        latent = latent / (np.linalg.norm(latent, axis=1, keepdims=True) + 1e-12)
        return latent.astype(np.float32)

    def swap_crop(self, bgr: np.ndarray, kps: np.ndarray, latent: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        m_128 = estimate_norm(kps, 128, "arcface")
        crop = cv2.warpAffine(bgr, m_128, (128, 128), borderValue=0.0)
        rgb = cv2.cvtColor(crop, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
        blob = np.transpose(rgb, (2, 0, 1))[None, ...]
        out = self.session.run(None, {self.target_input: blob, self.source_input: latent})[0][0]
        out_rgb = np.clip(np.transpose(out, (1, 2, 0)) * 255.0, 0, 255).astype(np.uint8)
        return cv2.cvtColor(out_rgb, cv2.COLOR_RGB2BGR), m_128


class OcclusionMasker:
    """DFL XSeg occlusion mask predictor so hair, hands, and props stay natural."""

    def __init__(self, model_path: Path, threads: int):
        self.session = create_session(model_path, threads)
        inp = self.session.get_inputs()[0]
        self.input_name = inp.name
        shape = inp.shape
        if len(shape) == 4 and shape[1] == 3:
            self.nchw = True
            self.size = int(shape[2]) if isinstance(shape[2], int) else 256
        else:
            self.nchw = False
            self.size = int(shape[1]) if len(shape) == 4 and isinstance(shape[1], int) else 256

    def predict(self, crop_bgr: np.ndarray) -> np.ndarray:
        img = cv2.resize(crop_bgr, (self.size, self.size), interpolation=cv2.INTER_AREA)
        arr = cv2.cvtColor(img, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
        blob = np.transpose(arr, (2, 0, 1))[None, ...] if self.nchw else arr[None, ...]
        out = self.session.run(None, {self.input_name: blob})[0][0]
        mask = (out[0] if out.shape[0] == 1 else out[:, :, 0]) if out.ndim == 3 else out
        mask = np.clip((mask.astype(np.float32) - 0.25) / 0.50, 0.0, 1.0)
        if crop_bgr.shape[0] != self.size:
            mask = cv2.resize(mask, (crop_bgr.shape[1], crop_bgr.shape[0]), interpolation=cv2.INTER_LINEAR)
        return mask


class BiSeNetParser:
    """BiSeNet ResNet-34 semantic face parser excluding hair, glasses, ears, neck, and clothing."""

    MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
    STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)

    def __init__(self, model_path: Path, threads: int):
        self.session = create_session(model_path, threads)
        self.input_name = self.session.get_inputs()[0].name

    def predict_mask(self, crop_bgr: np.ndarray) -> np.ndarray:
        img = cv2.resize(crop_bgr, (512, 512), interpolation=cv2.INTER_LINEAR)
        rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
        normed = (rgb - self.MEAN) / self.STD
        blob = np.transpose(normed, (2, 0, 1))[None, ...]
        logits = self.session.run(None, {self.input_name: blob})[0][0]
        classes = np.argmax(logits, axis=0)
        face_mask = np.isin(classes, BISENET_FACE_CLASSES).astype(np.float32)
        # Slightly erode to keep outer hairline and jaw silhouettes strictly clean
        k = np.ones((5, 5), np.uint8)
        face_mask = cv2.erode(face_mask, k, iterations=1)
        if crop_bgr.shape[0] != 512:
            face_mask = cv2.resize(
                face_mask, (crop_bgr.shape[1], crop_bgr.shape[0]), interpolation=cv2.INTER_LINEAR
            )
        return np.clip(face_mask, 0.0, 1.0)


class FaceEnhancer:
    """GFPGAN v1.4 (512) or GPEN-BFR-256 (256) face restorer."""

    def __init__(self, model_path: Path, threads: int):
        self.session = create_session(model_path, threads)
        inp = self.session.get_inputs()[0]
        self.input_name = inp.name
        shape = inp.shape
        self.size = int(shape[2]) if len(shape) == 4 and isinstance(shape[2], int) else 512

    def enhance(self, crop_bgr: np.ndarray) -> np.ndarray:
        if crop_bgr.shape[0] != self.size or crop_bgr.shape[1] != self.size:
            crop_bgr = cv2.resize(crop_bgr, (self.size, self.size), interpolation=cv2.INTER_CUBIC)
        rgb = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2RGB).astype(np.float32)
        blob = np.transpose((rgb / 255.0 - 0.5) / 0.5, (2, 0, 1))[None, ...]
        out = self.session.run(None, {self.input_name: blob})[0][0]
        out_rgb = np.clip((np.transpose(out, (1, 2, 0)) * 0.5 + 0.5) * 255.0, 0, 255).astype(np.uint8)
        return cv2.cvtColor(out_rgb, cv2.COLOR_RGB2BGR)


def make_soft_box_mask(size: int, padding: float = 0.08, blur_ratio: float = 0.08) -> np.ndarray:
    mask = np.zeros((size, size), dtype=np.float32)
    pad = int(round(size * padding))
    mask[pad : size - pad, pad : size - pad] = 1.0
    k = max(3, int(round(size * blur_ratio)) | 1)
    return np.clip(cv2.GaussianBlur(mask, (k, k), 0), 0.0, 1.0)


def build_mesh_hull_mask(pts68_work: np.ndarray, size: int) -> np.ndarray:
    """Build tight face polygon from 68 landmarks with yaw-aware cheek tightening on side turns."""
    left_eye = pts68_work[36:42].mean(axis=0)
    right_eye = pts68_work[42:48].mean(axis=0)
    eye_vec = right_eye - left_eye
    eye_dist = float(np.linalg.norm(eye_vec)) + 1e-5
    up_vec = np.array([eye_vec[1], -eye_vec[0]], dtype=np.float32) / eye_dist
    if up_vec[1] > 0:
        up_vec = -up_vec

    # Pull jaw slightly inward (3-4% of eye distance) to avoid chin/jawline edge overlap
    center = pts68_work[30]
    jaw = pts68_work[0:17].copy()
    nose_to_l = float(np.linalg.norm(center - jaw[2]))
    nose_to_r = float(np.linalg.norm(jaw[14] - center))
    yaw = (nose_to_l - nose_to_r) / (nose_to_l + nose_to_r + 1e-5)

    for i in range(17):
        to_center = center - jaw[i]
        pull = 0.04
        if yaw > 0.22 and i > 10:
            pull += min(0.08, (yaw - 0.22) * 0.25)
        elif yaw < -0.22 and i < 6:
            pull += min(0.08, (-yaw - 0.22) * 0.25)
        jaw[i] = jaw[i] + to_center * pull

    # Forehead contour just above brows (26..17 reversed)
    brows = pts68_work[17:27][::-1].copy()
    forehead = brows + up_vec[None, :] * (eye_dist * 0.28)
    poly = np.vstack([jaw, forehead]).astype(np.int32)

    mask = np.zeros((size, size), dtype=np.float32)
    cv2.fillConvexPoly(mask, cv2.convexHull(poly), 1.0)
    return mask


def color_transfer_lab(src_bgr: np.ndarray, ref_bgr: np.ndarray, mask: np.ndarray, strength: float) -> np.ndarray:
    if strength <= 0.0:
        return src_bgr
    valid = mask > 0.35
    if np.count_nonzero(valid) < 64:
        return src_bgr
    src_lab = cv2.cvtColor(src_bgr, cv2.COLOR_BGR2LAB).astype(np.float32)
    ref_lab = cv2.cvtColor(ref_bgr, cv2.COLOR_BGR2LAB).astype(np.float32)

    chroma_dev = float(
        np.mean(np.abs(ref_lab[:, :, 1][valid] - 128.0) + np.abs(ref_lab[:, :, 2][valid] - 128.0))
    )
    is_grayscale = chroma_dev < 3.5

    out_lab = src_lab.copy()
    for c in range(3):
        s_vals = src_lab[:, :, c][valid]
        r_vals = ref_lab[:, :, c][valid]
        s_mean, s_std = float(np.mean(s_vals)), float(np.std(s_vals)) + 1e-5
        r_mean, r_std = float(np.mean(r_vals)), float(np.std(r_vals)) + 1e-5
        min_ratio = 0.55 if c == 0 else 0.0
        ratio = np.clip(r_std / s_std, min_ratio, 1.8)
        transferred = (src_lab[:, :, c] - s_mean) * ratio + r_mean
        c_strength = 1.0 if (is_grayscale and c > 0) else strength
        out_lab[:, :, c] = np.clip(
            src_lab[:, :, c] * (1.0 - c_strength) + transferred * c_strength, 0.0, 255.0
        )
    out_bgr = cv2.cvtColor(out_lab.astype(np.uint8), cv2.COLOR_LAB2BGR)
    if is_grayscale:
        gray = cv2.cvtColor(out_bgr, cv2.COLOR_BGR2GRAY)
        out_bgr = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)
    return out_bgr


def laplacian_pyramid_blend(
    fg_bgr: np.ndarray, bg_bgr: np.ndarray, core_mask: np.ndarray, levels: int = 4
) -> np.ndarray:
    """Multi-band pyramid blend: sharp core prevents ghost/overlap while low-freq lighting transitions smoothly."""
    h, w = fg_bgr.shape[:2]
    pad_m = 1 << levels
    ph = ((h + pad_m - 1) // pad_m) * pad_m
    pw = ((w + pad_m - 1) // pad_m) * pad_m

    fg = cv2.copyMakeBorder(fg_bgr, 0, ph - h, 0, pw - w, cv2.BORDER_REFLECT_101).astype(np.float32)
    bg = cv2.copyMakeBorder(bg_bgr, 0, ph - h, 0, pw - w, cv2.BORDER_REFLECT_101).astype(np.float32)

    # Tight high-frequency mask (zero overlap) and slightly softer low-frequency mask
    tight = np.clip((core_mask - 0.30) / 0.45, 0.0, 1.0)
    tight = cv2.GaussianBlur(tight, (5, 5), 0)
    soft = cv2.GaussianBlur(core_mask, (17, 17), 0)

    mt = cv2.copyMakeBorder(tight, 0, ph - h, 0, pw - w, cv2.BORDER_CONSTANT, value=0.0)
    ms = cv2.copyMakeBorder(soft, 0, ph - h, 0, pw - w, cv2.BORDER_CONSTANT, value=0.0)

    gp_fg, gp_bg = [fg], [bg]
    for _ in range(levels):
        gp_fg.append(cv2.pyrDown(gp_fg[-1]))
        gp_bg.append(cv2.pyrDown(gp_bg[-1]))

    gp_mask = [mt]
    ms_cur = ms
    for _ in range(levels):
        ms_cur = cv2.pyrDown(ms_cur)
        gp_mask.append(ms_cur)

    lp_blend = []
    for lvl in range(levels):
        up_fg = cv2.pyrUp(gp_fg[lvl + 1], dstsize=(gp_fg[lvl].shape[1], gp_fg[lvl].shape[0]))
        up_bg = cv2.pyrUp(gp_bg[lvl + 1], dstsize=(gp_bg[lvl].shape[1], gp_bg[lvl].shape[0]))
        lap_fg = gp_fg[lvl] - up_fg
        lap_bg = gp_bg[lvl] - up_bg
        m = gp_mask[lvl][:, :, None]
        lp_blend.append(lap_fg * m + lap_bg * (1.0 - m))

    m_top = gp_mask[levels][:, :, None]
    base = gp_fg[levels] * m_top + gp_bg[levels] * (1.0 - m_top)
    cur = base
    for lvl in range(levels - 1, -1, -1):
        up = cv2.pyrUp(cur, dstsize=(lp_blend[lvl].shape[1], lp_blend[lvl].shape[0]))
        cur = up + lp_blend[lvl]

    return np.clip(cur[:h, :w], 0, 255).astype(np.uint8)


def select_faces(
    faces: List[Dict[str, np.ndarray]],
    frame_bgr: np.ndarray,
    selector: str,
    embedder: Optional[FaceEmbedder],
    target_ref_emb: Optional[np.ndarray],
) -> List[Dict[str, np.ndarray]]:
    if not faces:
        return []
    if selector == "all":
        return faces
    if selector == "largest":
        best = max(faces, key=lambda f: (f["bbox"][2] - f["bbox"][0]) * (f["bbox"][3] - f["bbox"][1]))
        return [best]
    if selector.startswith("index:"):
        idx = int(selector.split(":", 1)[1])
        ordered = sorted(faces, key=lambda f: f["bbox"][0])
        return [ordered[idx]] if 0 <= idx < len(ordered) else []
    if selector.startswith("reference:") and embedder is not None and target_ref_emb is not None:
        best_face = None
        best_sim = 0.25
        for f in faces:
            emb = embedder.embed(frame_bgr, f["kps"])
            sim = float(np.dot(emb, target_ref_emb))
            if sim > best_sim:
                best_sim = sim
                best_face = f
        return [best_face] if best_face is not None else []
    return [faces[0]]


def smooth_trajectory(tracks: List[Optional[Dict[str, np.ndarray]]]) -> List[Optional[Dict[str, np.ndarray]]]:
    """Zero-phase shot-aware temporal smoothing eliminating frame-to-frame vertical/rotation wobble."""
    n = len(tracks)
    if n < 3:
        return tracks

    # Split into contiguous shot segments (break on missing face or large cut jump)
    segments: List[List[int]] = []
    cur: List[int] = []
    for i, tr in enumerate(tracks):
        if tr is None:
            if cur:
                segments.append(cur)
                cur = []
            continue
        if cur:
            prev = tracks[cur[-1]]
            assert prev is not None
            face_w = max(12.0, float(tr["bbox"][2] - tr["bbox"][0]))
            jump = float(np.max(np.linalg.norm(tr["kps"] - prev["kps"], axis=-1)))
            if jump > face_w * 0.22:
                segments.append(cur)
                cur = [i]
                continue
        cur.append(i)
    if cur:
        segments.append(cur)

    smoothed: List[Optional[Dict[str, np.ndarray]]] = [None] * n
    base_kernel = np.array([0.12, 0.22, 0.32, 0.22, 0.12], dtype=np.float32)

    for seg in segments:
        kps_arr = np.stack([tracks[idx]["kps"] for idx in seg], axis=0)  # (L, 5, 2)
        pts_arr = (
            np.stack([tracks[idx]["pts68"] for idx in seg], axis=0)
            if tracks[seg[0]].get("pts68") is not None
            else None
        )
        m = len(seg)
        for j, idx in enumerate(seg):
            face_w = max(12.0, float(tracks[idx]["bbox"][2] - tracks[idx]["bbox"][0]))
            # Velocity-adaptive smoothing: tight stillness smoothing, minimal lag during fast turns
            vel = 0.0
            if j > 0:
                vel = max(vel, float(np.mean(np.linalg.norm(kps_arr[j] - kps_arr[j - 1], axis=-1))))
            if j + 1 < m:
                vel = max(vel, float(np.mean(np.linalg.norm(kps_arr[j + 1] - kps_arr[j], axis=-1))))
            motion_ratio = np.clip(vel / (face_w * 0.08), 0.0, 1.0)

            acc_kps = np.zeros((5, 2), dtype=np.float32)
            acc_pts = np.zeros((68, 2), dtype=np.float32) if pts_arr is not None else None
            w_sum = 0.0
            for offset, kw in zip((-2, -1, 0, 1, 2), base_kernel):
                nj = min(m - 1, max(0, j + offset))
                w_eff = 1.0 if offset == 0 else float(kw) * (1.0 - 0.7 * motion_ratio)
                # Reject outlier neighbors across rapid motion
                if offset != 0 and float(np.max(np.linalg.norm(kps_arr[nj] - kps_arr[j], axis=-1))) > face_w * 0.14:
                    continue
                acc_kps += kps_arr[nj] * w_eff
                if acc_pts is not None and pts_arr is not None:
                    acc_pts += pts_arr[nj] * w_eff
                w_sum += w_eff

            entry = dict(tracks[idx])
            entry["kps"] = (acc_kps / w_sum).astype(np.float32)
            if acc_pts is not None:
                entry["pts68"] = (acc_pts / w_sum).astype(np.float32)
            smoothed[idx] = entry
    return smoothed


def process_face_swap(
    frame_bgr: np.ndarray,
    faces_to_swap: List[Dict[str, np.ndarray]],
    swapper: FaceSwapper,
    latent: np.ndarray,
    enhancer: Optional[FaceEnhancer],
    occlusion: Optional[OcclusionMasker],
    parser: Optional[BiSeNetParser],
    color_match: float,
    enhance_blend: float,
    soft_box_128: np.ndarray,
    on_stage: Optional[Callable[[str], None]] = None,
    mask_guard: bool = True,
) -> np.ndarray:
    if not faces_to_swap:
        return frame_bgr

    out = frame_bgr.copy()
    h, w = out.shape[:2]

    for face in faces_to_swap:
        kps = face["kps"]
        pts68 = face.get("pts68")

        if on_stage:
            on_stage("swapping_inswapper_128")
        swapped_128, m_128 = swapper.swap_crop(out, kps, latent)

        work_size = enhancer.size if enhancer is not None else 256
        m_work = estimate_norm(kps, work_size, "ffhq")
        m_128_to_work = (to_3x3(m_work) @ np.linalg.inv(to_3x3(m_128)))[:2, :]

        target_work = cv2.warpAffine(out, m_work, (work_size, work_size), borderValue=0.0)
        swapped_work = cv2.warpAffine(
            swapped_128, m_128_to_work, (work_size, work_size), flags=cv2.INTER_CUBIC, borderValue=0.0
        )
        box_mask = cv2.warpAffine(
            soft_box_128, m_128_to_work, (work_size, work_size), flags=cv2.INTER_LINEAR, borderValue=0.0
        )

        # Build precision 3-layer mask: 68-mesh silhouette * XSeg occlusion * BiSeNet semantic face
        # with anti-dropout guard so profile/tilted turns never leak the original video person.
        mask_work = box_mask.copy()
        hull_mask: Optional[np.ndarray] = None
        if pts68 is not None:
            ones = np.ones((68, 1), dtype=np.float32)
            pts68_work = (np.hstack([pts68, ones]) @ m_work.T).astype(np.float32)
            hull_mask = build_mesh_hull_mask(pts68_work, work_size)
            mask_work = np.minimum(mask_work, hull_mask)

        occ_mask: Optional[np.ndarray] = None
        if occlusion is not None:
            if on_stage:
                on_stage("occlusion_xseg")
            occ_mask = occlusion.predict(target_work)
            if mask_guard and hull_mask is not None:
                hull_mean = float(np.mean(hull_mask))
                occ_mean = float(np.mean(occ_mask * box_mask))
                # Recover shrunken 2DFAN4 hull on steep side-profile turns using XSeg silhouette
                if hull_mean < 0.17 and occ_mean > hull_mean * 1.12:
                    hull_rec = float(np.clip((0.17 - hull_mean) / 0.08, 0.0, 1.0))
                    mask_work = np.maximum(mask_work, box_mask * hull_rec * 0.92)
            mask_work = mask_work * occ_mask

        if parser is not None:
            if on_stage:
                on_stage("parsing_bisenet")
            sem_mask = parser.predict_mask(target_work)
            if mask_guard:
                base_area = float(np.mean(mask_work))
                sem_cov = float(np.mean(sem_mask * mask_work)) / max(1e-6, base_area)
                if sem_cov < 0.78:
                    recovery = float(np.clip((0.78 - sem_cov) / 0.30, 0.0, 1.0))
                    sem_mask = np.maximum(sem_mask, recovery * 0.96)
            mask_work = mask_work * sem_mask

        mask_work = np.clip(mask_work, 0.0, 1.0)

        if on_stage:
            on_stage("color_match_lab")
        swapped_work = color_transfer_lab(swapped_work, target_work, mask_work, color_match)

        if enhancer is not None:
            if on_stage:
                on_stage(f"enhancing_{enhancer.size}")
            # Enhance full swapped crop cleanly, then blend via Laplacian pyramid
            enhanced = enhancer.enhance(swapped_work)
            if float(np.mean(np.abs(target_work[:, :, 0].astype(np.float32) - target_work[:, :, 2].astype(np.float32)))) < 3.5:
                enhanced = cv2.cvtColor(cv2.cvtColor(enhanced, cv2.COLOR_BGR2GRAY), cv2.COLOR_GRAY2BGR)
            swapped_work = cv2.addWeighted(
                enhanced, enhance_blend, swapped_work, 1.0 - enhance_blend, 0.0
            )

        if on_stage:
            on_stage("laplacian_blending")
        blended_work = laplacian_pyramid_blend(swapped_work, target_work, mask_work, levels=4)

        # Paste blended crop back into frame using dilated smooth mask just for affine border
        paste_mask = cv2.dilate(mask_work, np.ones((7, 7), np.uint8), iterations=1)
        paste_mask = cv2.GaussianBlur(paste_mask, (9, 9), 0)

        inv_m = cv2.invertAffineTransform(m_work)
        warped_face = cv2.warpAffine(
            blended_work, inv_m, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0
        )
        warped_mask = cv2.warpAffine(
            paste_mask, inv_m, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0.0
        )
        wm3 = np.clip(warped_mask, 0.0, 1.0)[:, :, None]
        out = np.clip(
            warped_face.astype(np.float32) * wm3 + out.astype(np.float32) * (1.0 - wm3), 0, 255
        ).astype(np.uint8)

    return out


def build_source_embedding(
    source_paths: List[Path],
    detector: RetinaFaceDetector,
    embedder: FaceEmbedder,
    mesh68: Optional[FaceMesh68] = None,
) -> np.ndarray:
    embeddings = []
    for sp in source_paths:
        img = cv2.imread(str(sp))
        if img is None:
            raise FileNotFoundError(f"Could not read source image: {sp}")
        faces = detector.detect(img, score_thresh=0.35)
        if not faces:
            raise RuntimeError(f"No face detected in source image: {sp}")
        best = max(faces, key=lambda f: (f["bbox"][2] - f["bbox"][0]) * (f["bbox"][3] - f["bbox"][1]))
        kps = best["kps"]
        if mesh68 is not None:
            pts68 = mesh68.predict(img, best["bbox"])
            kps = mesh68.kps5_from_68(pts68)
        embeddings.append(embedder.embed(img, kps))
    mean_emb = np.mean(np.stack(embeddings, axis=0), axis=0)
    return mean_emb / (np.linalg.norm(mean_emb) + 1e-12)


def main() -> int:
    parser = argparse.ArgumentParser(description="Local on-device AI face swap with 68-point mesh & semantic blending")
    parser.add_argument("--source", type=Path, action="append", required=True, help="Source face photo (repeatable)")
    parser.add_argument("--target", type=Path, required=True, help="Target image or reference video")
    parser.add_argument("--output", type=Path, required=True, help="Output image or video path")
    parser.add_argument("--model-dir", type=Path, default=DEFAULT_MODEL_DIR)
    parser.add_argument(
        "--detector",
        choices=["scrfd2.5g", "retinaface10g"],
        default="scrfd2.5g",
        help="Face detector model",
    )
    parser.add_argument("--det-size", type=int, default=480, help="Detector input size")
    parser.add_argument("--enhancer", choices=["gfpgan", "gpen256", "none"], default="gfpgan")
    parser.add_argument("--enhance-blend", type=float, default=0.80, help="0.0-1.0 enhancer blend weight")
    parser.add_argument("--color-match", type=float, default=0.70, help="0.0-1.0 LAB skin color transfer strength")
    parser.add_argument("--occlusion", action="store_true", default=True, help="Use XSeg occlusion mask")
    parser.add_argument("--no-occlusion", dest="occlusion", action="store_false")
    parser.add_argument("--mesh68", action="store_true", default=True, help="Use 2DFAN4 68-point mesh landmarks")
    parser.add_argument("--no-mesh68", dest="mesh68", action="store_false")
    parser.add_argument("--bisenet", action="store_true", default=True, help="Use BiSeNet semantic face parser")
    parser.add_argument("--no-bisenet", dest="bisenet", action="store_false")
    parser.add_argument("--mask-guard", action="store_true", default=True, help="Prevent BiSeNet/hull dropout on side-profile frames")
    parser.add_argument("--no-mask-guard", dest="mask_guard", action="store_false")
    parser.add_argument("--face-selector", default="largest", help="largest | all | index:N | reference:<img_path>")
    parser.add_argument("--max-fps", type=float, default=0.0, help="Optional cap on output FPS")
    parser.add_argument("--scale", type=float, default=1.0, help="Optional resize factor")
    parser.add_argument("--threads", type=int, default=max(2, min(6, os.cpu_count() or 4)))
    parser.add_argument("--checkpoint-dir", type=Path, default=None)
    parser.add_argument("--no-checkpoint", action="store_true")
    parser.add_argument("--status-file", type=Path, default=None)
    args = parser.parse_args()
    print(f"[{CREDIT}] Starting face-swap task", flush=True)

    det_file = "scrfd_2.5g.onnx" if args.detector == "scrfd2.5g" else "retinaface_10g.onnx"
    if not (args.model_dir / det_file).exists() and (args.model_dir / "retinaface_10g.onnx").exists():
        det_file = "retinaface_10g.onnx"

    detector = RetinaFaceDetector(args.model_dir / det_file, args.threads, det_size=args.det_size)
    mesh68 = (
        FaceMesh68(args.model_dir / "2dfan4.onnx", args.threads)
        if args.mesh68 and (args.model_dir / "2dfan4.onnx").exists()
        else None
    )
    embedder = FaceEmbedder(args.model_dir / "arcface_w600k_r50.onnx", args.threads)

    src_emb = build_source_embedding(args.source, detector, embedder, mesh68)
    target_ref_emb = None
    if args.face_selector.startswith("reference:"):
        ref_path = Path(args.face_selector.split(":", 1)[1])
        target_ref_emb = build_source_embedding([ref_path], detector, embedder, mesh68)

    soft_box_128 = make_soft_box_mask(128, padding=0.05, blur_ratio=0.08)
    args.output.parent.mkdir(parents=True, exist_ok=True)

    # Single-image mode
    if args.target.suffix.lower() in IMAGE_EXTS:
        img = cv2.imread(str(args.target))
        if img is None:
            raise FileNotFoundError(f"Could not read target image: {args.target}")
        faces = detector.detect(img)
        chosen = select_faces(faces, img, args.face_selector, embedder, target_ref_emb)
        if mesh68 is not None:
            for f in chosen:
                pts68 = mesh68.predict(img, f["bbox"])
                f["pts68"] = pts68
                f["kps"] = mesh68.kps5_from_68(pts68)
        del detector, embedder, mesh68
        gc.collect()

        swapper = FaceSwapper(
            args.model_dir / "inswapper_128.onnx", args.model_dir / "inswapper_128_emap.npy", args.threads
        )
        latent = swapper.prepare_latent(src_emb)
        enhancer = (
            FaceEnhancer(args.model_dir / ("gfpgan_1.4.onnx" if args.enhancer == "gfpgan" else "gpen_bfr_256.onnx"), args.threads)
            if args.enhancer != "none"
            else None
        )
        occlusion = (
            OcclusionMasker(args.model_dir / "dfl_xseg.onnx", args.threads)
            if args.occlusion and (args.model_dir / "dfl_xseg.onnx").exists()
            else None
        )
        face_parser = (
            BiSeNetParser(args.model_dir / "bisenet_resnet_34.onnx", args.threads)
            if args.bisenet and (args.model_dir / "bisenet_resnet_34.onnx").exists()
            else None
        )

        res = process_face_swap(
            img,
            chosen,
            swapper,
            latent,
            enhancer,
            occlusion,
            face_parser,
            args.color_match,
            args.enhance_blend,
            soft_box_128,
            mask_guard=args.mask_guard,
        )
        cv2.imwrite(str(args.output), res)
        print(f"[{CREDIT}] Saved swapped image -> {args.output}")
        return 0

    ffmpeg = shutil.which("ffmpeg")
    if not ffmpeg:
        raise RuntimeError("ffmpeg is required for video output")

    cap = cv2.VideoCapture(str(args.target))
    if not cap.isOpened():
        raise FileNotFoundError(f"Could not open video: {args.target}")

    src_fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    out_w = int(round(w * args.scale)) & ~1
    out_h = int(round(h * args.scale)) & ~1

    step = 1
    out_fps = src_fps
    if args.max_fps > 0 and src_fps > args.max_fps:
        step = max(1, int(round(src_fps / args.max_fps)))
        out_fps = src_fps / step

    est_total = len(range(0, total_frames, step)) if total_frames else 0
    ckpt_dir = args.checkpoint_dir or args.output.with_suffix(".frames")
    if args.no_checkpoint and ckpt_dir.exists():
        shutil.rmtree(ckpt_dir, ignore_errors=True)
    status_file = args.status_file or args.output.with_suffix(".status.json")
    t0 = time.time()

    def write_status(
        status: str, stage: str, written_n: int, resumed_n: int, src_idx: int, fps_val: float, eta_val: int
    ) -> None:
        payload = {
            "credit": CREDIT,
            "timestamp": time.strftime("%H:%M:%S"),
            "updated_at": time.time(),
            "pid": os.getpid(),
            "status": status,
            "stage": stage,
            "written_frames": written_n,
            "resumed_frames": resumed_n,
            "total_output_frames": est_total,
            "source_frame": src_idx,
            "total_source_frames": total_frames,
            "fps": round(fps_val, 4),
            "eta_sec": eta_val,
            "elapsed_sec": int(time.time() - t0),
        }
        tmp_s = status_file.with_suffix(".status.tmp")
        tmp_s.write_text(json.dumps(payload))
        tmp_s.replace(status_file)

    # Pass 1: Detect + refine 68-point mesh across frames (lightweight RAM) then zero-phase temporal smooth!
    print(f"[{CREDIT}] Pass 1/2: Tracking 68-point facial mesh & stabilizing trajectory...", flush=True)
    tracks_per_output: List[List[Dict[str, np.ndarray]]] = []
    single_tracks: List[Optional[Dict[str, np.ndarray]]] = []
    use_single_smooth = args.face_selector != "all"

    frame_idx = 0
    out_idx = 0
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        if frame_idx % step != 0:
            frame_idx += 1
            continue
        if args.scale != 1.0:
            frame = cv2.resize(frame, (out_w, out_h), interpolation=cv2.INTER_AREA)

        faces = detector.detect(frame)
        chosen = select_faces(faces, frame, args.face_selector, embedder, target_ref_emb)
        if mesh68 is not None:
            for f in chosen:
                pts68 = mesh68.predict(frame, f["bbox"])
                f["pts68"] = pts68
                f["kps"] = mesh68.kps5_from_68(pts68)

        tracks_per_output.append(chosen)
        single_tracks.append(chosen[0] if (use_single_smooth and len(chosen) == 1) else None)
        out_idx += 1
        frame_idx += 1
        if out_idx == 1 or out_idx % 5 == 0:
            write_status("running", "tracking_68mesh", out_idx, 0, frame_idx, out_idx / max(0.01, time.time() - t0), -1)
    cap.release()

    if use_single_smooth and single_tracks:
        smoothed = smooth_trajectory(single_tracks)
        for i, sm in enumerate(smoothed):
            if sm is not None:
                tracks_per_output[i] = [sm]

    # Free Pass-1 models before loading Pass-2 swap/parse/enhancer models to minimize RAM!
    del detector, embedder, mesh68
    gc.collect()

    print(f"[{CREDIT}] Pass 2/2: Swapping, parsing, and blending {len(tracks_per_output)} frames...", flush=True)
    swapper = FaceSwapper(
        args.model_dir / "inswapper_128.onnx", args.model_dir / "inswapper_128_emap.npy", args.threads
    )
    latent = swapper.prepare_latent(src_emb)
    enhancer = (
        FaceEnhancer(args.model_dir / ("gfpgan_1.4.onnx" if args.enhancer == "gfpgan" else "gpen_bfr_256.onnx"), args.threads)
        if args.enhancer != "none"
        else None
    )
    occlusion = (
        OcclusionMasker(args.model_dir / "dfl_xseg.onnx", args.threads)
        if args.occlusion and (args.model_dir / "dfl_xseg.onnx").exists()
        else None
    )
    face_parser = (
        BiSeNetParser(args.model_dir / "bisenet_resnet_34.onnx", args.threads)
        if args.bisenet and (args.model_dir / "bisenet_resnet_34.onnx").exists()
        else None
    )

    cap = cv2.VideoCapture(str(args.target))
    if ckpt_dir is not None:
        ckpt_dir.mkdir(parents=True, exist_ok=True)

    t_swap0 = time.time()
    frame_idx = 0
    written = 0
    resumed = 0
    rendered_this_run = 0
    last_fps = 0.0
    last_eta = -1

    try:
        while True:
            ret, frame = cap.read()
            if not ret:
                break
            if frame_idx % step != 0:
                frame_idx += 1
                continue
            if written >= len(tracks_per_output):
                break

            if ckpt_dir is not None:
                out_frame_path = ckpt_dir / f"f_{written:05d}.png"
                if out_frame_path.exists() and out_frame_path.stat().st_size > 1000:
                    written += 1
                    resumed += 1
                    frame_idx += 1
                    continue

            if args.scale != 1.0:
                frame = cv2.resize(frame, (out_w, out_h), interpolation=cv2.INTER_AREA)

            def _stage(st: str) -> None:
                write_status("running", st, written, resumed, frame_idx + 1, last_fps, last_eta)

            swapped = process_face_swap(
                frame,
                tracks_per_output[written],
                swapper,
                latent,
                enhancer,
                occlusion,
                face_parser,
                args.color_match,
                args.enhance_blend,
                soft_box_128,
                on_stage=_stage,
                mask_guard=args.mask_guard,
            )

            if ckpt_dir is not None:
                tmp_png = ckpt_dir / f"f_{written:05d}.tmp.png"
                cv2.imwrite(str(tmp_png), swapped)
                tmp_png.replace(ckpt_dir / f"f_{written:05d}.png")

            written += 1
            rendered_this_run += 1
            frame_idx += 1
            elapsed = time.time() - t_swap0
            last_fps = rendered_this_run / max(0.01, elapsed)
            remaining = max(0, len(tracks_per_output) - written)
            last_eta = int(remaining / max(0.001, last_fps))
            write_status("running", "frame_saved", written, resumed, frame_idx, last_fps, last_eta)
            print(
                f"[{CREDIT}] Processed {written}/{len(tracks_per_output)} frames ({frame_idx}/{total_frames}) | {last_fps:.2f} fps | ETA {last_eta}s",
                flush=True,
            )
    finally:
        cap.release()

    write_status("running", "encoding_ffmpeg", written, resumed, frame_idx, last_fps, 5)
    del swapper, enhancer, occlusion, face_parser
    gc.collect()

    ffmpeg_cmd = [
        ffmpeg,
        "-y",
        "-framerate",
        f"{out_fps:.6f}",
        "-i",
        str(ckpt_dir / "f_%05d.png"),
        "-i",
        str(args.target),
        "-map",
        "0:v:0",
        "-map",
        "1:a?",
        "-c:v",
        "libx264",
        "-crf",
        "18",
        "-preset",
        "medium",
        "-pix_fmt",
        "yuv420p",
        "-c:a",
        "aac",
        "-shortest",
        str(args.output),
    ]
    ffmpeg_log = args.output.with_suffix(".ffmpeg.log")
    with open(ffmpeg_log, "wb") as log_fh:
        res_ff = subprocess.run(ffmpeg_cmd, stderr=log_fh)
    if res_ff.returncode != 0:
        err_text = ffmpeg_log.read_text(errors="replace") if ffmpeg_log.exists() else ""
        raise RuntimeError(f"ffmpeg failed ({res_ff.returncode}):\n{err_text}")
    if ffmpeg_log.exists():
        ffmpeg_log.unlink()
    if ckpt_dir is not None:
        shutil.rmtree(ckpt_dir, ignore_errors=True)
    write_status("done", "complete", written, resumed, frame_idx, last_fps, 0)
    print(f"[{CREDIT}] Done in {time.time() - t0:.1f}s -> {args.output}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
