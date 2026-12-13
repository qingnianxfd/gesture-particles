# -*- coding: utf-8 -*-
"""阈值扫描：缓存一次 YOLO 预测，然后对多组分类参数算手势一致率。

真值固定用默认参数（angle=148, far=1.03, thumb=1.45）从标注关键点算出；
只变"预测侧"的规则参数，看哪组最接近真值。

用法：
    python tools/tune_gesture.py --n 2000 --imgsz 384
"""
from __future__ import annotations

import argparse
import sys
from collections import Counter
from itertools import product
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402
from PIL import Image  # noqa: E402

from vision.gesture import (  # noqa: E402
    FINGERS, GESTURE_LABEL_CN, GESTURE_NONE, GESTURE_PALM,
    GESTURE_POINT, PALM_IDS, THUMB_CMC, THUMB_MCP, THUMB_TIP, WRIST,
    PINKY_MCP,
)

DATASET = Path(r"C:\Users\Public\gesture-datasets\hand-keypoints")


def _angle(a, b, c) -> float:
    v1, v2 = a - b, c - b
    n1, n2 = float(np.linalg.norm(v1)), float(np.linalg.norm(v2))
    if n1 < 1e-6 or n2 < 1e-6:
        return 180.0
    cos_v = float(np.clip(np.dot(v1, v2) / (n1 * n2), -1.0, 1.0))
    return float(np.degrees(np.arccos(cos_v)))


def fingers_of(pts, angle_extended: float, far_k: float,
               angle_bent: float | None = None) -> dict:
    wrist = pts[WRIST]
    out = {}
    for name, (mcp, pip, tip) in FINGERS.items():
        ang = _angle(pts[mcp], pts[pip], pts[tip])
        far = np.linalg.norm(pts[tip] - wrist) > np.linalg.norm(pts[pip] - wrist) * far_k
        out[name] = bool(ang > angle_extended and far)
        if angle_bent is not None:
            out[name + "_bent"] = bool(ang < angle_bent)
    return out


def classify_pts(pts, angle_extended: float, far_k: float,
                 thumb_ratio: float, require_thumb_for_palm: bool,
                 point_others_bent: bool) -> str:
    f = fingers_of(pts, angle_extended, far_k)
    idx, mid, ring, pinky = f["index"], f["middle"], f["ring"], f["pinky"]
    n = sum([idx, mid, ring, pinky])

    palm_points = pts[list(PALM_IDS)]
    palm = palm_points.mean(axis=0)
    palm_radius = max(float(np.mean(np.linalg.norm(palm_points - palm, axis=1))), 1e-3)

    thumb_ang = _angle(pts[THUMB_CMC], pts[THUMB_MCP], pts[THUMB_TIP])
    thumb_spread = float(np.linalg.norm(pts[THUMB_TIP] - pts[PINKY_MCP]) / palm_radius)
    thumb_up = bool(thumb_ang > 135.0 and thumb_spread > thumb_ratio)

    if idx and not mid and not ring and not pinky:
        if point_others_bent:
            bent = fingers_of(pts, angle_extended, far_k, angle_bent=140.0)
            if bent["middle_bent"] and bent["ring_bent"] and bent["pinky_bent"]:
                return GESTURE_POINT
            return GESTURE_NONE
        return GESTURE_POINT
    if n >= 4:
        if require_thumb_for_palm and not thumb_up:
            return GESTURE_NONE
        return GESTURE_PALM
    if n == 0:
        return "FIST"
    return GESTURE_NONE


def read_gt(label_path: Path):
    if not label_path.exists():
        return None
    lines = [ln for ln in label_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
    if not lines:
        return None
    vals = lines[0].split()
    if len(vals) < 5 + 63:
        return None
    kp = np.array(vals[5:5 + 63], dtype=np.float32).reshape(21, 3)
    return kp[:, :2]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", default=str(ROOT / "assets" / "models" / "hand_pose.pt"))
    ap.add_argument("--split", default="val")
    ap.add_argument("--n", type=int, default=2000)
    ap.add_argument("--batch", type=int, default=24)
    ap.add_argument("--imgsz", type=int, default=384)
    args = ap.parse_args()

    from ultralytics import YOLO

    model = YOLO(args.weights)
    imgs = sorted((DATASET / "images" / args.split).glob("*.jpg"))[: args.n]
    labels_dir = DATASET / "labels" / args.split
    print(f"[i] 缓存 {len(imgs)} 张预测 @ {args.imgsz}")

    samples = []
    for start in range(0, len(imgs), args.batch):
        chunk = imgs[start:start + args.batch]
        results = model.predict(source=[str(p) for p in chunk], imgsz=args.imgsz,
                                conf=0.3, verbose=False, max_det=1)
        for path, res in zip(chunk, results):
            gt_norm = read_gt(labels_dir / (path.stem + ".txt"))
            if gt_norm is None:
                continue
            with Image.open(path) as im:
                w, h = im.size
            scale = np.array([w, h], dtype=np.float32)
            gt_px = gt_norm * scale
            gt_label = classify_pts(gt_px, 148.0, 1.03, 1.45, False, False)
            pred_px = None
            if res.keypoints is not None and res.keypoints.xy is not None and len(res.keypoints.xy):
                pred_px = res.keypoints.xy[0].cpu().numpy()
            samples.append((gt_label, pred_px))

    print(f"[i] 有效样本 {len(samples)}")
    gt_dist = Counter(s[0] for s in samples)
    print("[i] 真值分布：", {GESTURE_LABEL_CN.get(k, k): v for k, v in gt_dist.most_common()})

    angles = (148, 152, 156, 160, 164, 168)
    fars = (1.03, 1.05, 1.08)
    thumbs = (1.45, 1.6)
    grid = []
    for angle, far in product(angles, fars):
        for thumb in thumbs:
            for need_thumb in (False, True):
                for pt_bent in (False, True):
                    hit = tot = 0
                    for gt, pred in samples:
                        if pred is None:
                            continue
                        tot += 1
                        got = classify_pts(pred, float(angle), float(far), float(thumb),
                                           need_thumb, pt_bent)
                        if got == gt:
                            hit += 1
                    grid.append((hit / max(tot, 1) * 100, angle, far, thumb, need_thumb, pt_bent))

    grid.sort(reverse=True)
    print("\n=== Top 15 ===")
    print(f"{'acc':>7}  {'angle':>5} {'far':>5} {'thumb':>6} {'needThumb':>9} {'ptBent':>7}")
    for acc, angle, far, thumb, nt, pb in grid[:15]:
        print(f"{acc:7.2f}  {angle:5.0f} {far:5.2f} {thumb:6.2f} {str(nt):>9} {str(pb):>7}")

    print("\n=== 默认参数对照 ===")
    for acc, angle, far, thumb, nt, pb in grid:
        if (angle, far, thumb, nt, pb) == (148, 1.03, 1.45, False, False):
            print(f"默认 acc={acc:.2f}%")
            break
    return 0


if __name__ == "__main__":
    sys.exit(main())
