# -*- coding: utf-8 -*-
"""端到端评估：把"关键点精度"换算成"手势判定准确率"。

做法：同一张图算两次手势标签 —— 用标注关键点算一次（真值），
用 YOLO 预测的关键点算一次，两边一致就算判对。这才是粒子效果真正吃到的指标。

用法：
    python tools/eval_gesture_accuracy.py --n 1000
"""
from __future__ import annotations

import argparse
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402
from PIL import Image  # noqa: E402

from vision.gesture import GESTURE_LABEL_CN, analyze, classify  # noqa: E402

DATASET = Path(r"C:\Users\Public\gesture-datasets\hand-keypoints")
TIPS = [4, 8, 12, 16, 20]


def read_gt(label_path: Path):
    """返回 (21,2) 像素坐标；没有标注返回 None。"""
    if not label_path.exists():
        return None
    lines = [ln for ln in label_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
    if not lines:
        return None
    vals = lines[0].split()
    if len(vals) < 5 + 21 * 3:
        return None
    kp = np.array(vals[5:5 + 63], dtype=np.float32).reshape(21, 3)
    return kp[:, :2]  # 归一化 xy


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", default=str(ROOT / "assets" / "models" / "hand_pose.pt"))
    ap.add_argument("--split", default="val")
    ap.add_argument("--n", type=int, default=1000)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--imgsz", type=int, default=320, help="要和训练/线上推理一致")
    args = ap.parse_args()

    from ultralytics import YOLO

    model = YOLO(args.weights)
    imgs = sorted((DATASET / "images" / args.split).glob("*.jpg"))[: args.n]
    labels_dir = DATASET / "labels" / args.split
    print(f"[i] 评估 {len(imgs)} 张 / {args.split}，权重 {Path(args.weights).name}")

    agree = 0
    detected = 0
    gt_dist: Counter = Counter()
    pred_dist: Counter = Counter()
    confusions: Counter = Counter()
    tip_err = []
    total = 0

    for start in range(0, len(imgs), args.batch):
        chunk = imgs[start:start + args.batch]
        results = model.predict(source=[str(p) for p in chunk], imgsz=args.imgsz,
                                conf=0.3, verbose=False, max_det=1)
        for path, res in zip(chunk, results):
            total += 1
            gt_norm = read_gt(labels_dir / (path.stem + ".txt"))
            if gt_norm is None:
                continue
            with Image.open(path) as im:
                w, h = im.size
            gt_px = gt_norm * np.array([w, h], dtype=np.float32)
            gt_geo = analyze(gt_px)
            gt_label = classify(gt_geo)
            gt_dist[gt_label] += 1

            if res.keypoints is None or res.keypoints.xy is None or len(res.keypoints.xy) == 0:
                pred_dist["未检出"] += 1
                continue
            detected += 1
            pred_px = res.keypoints.xy[0].cpu().numpy()
            pred_geo = analyze(pred_px)
            pred_label = classify(pred_geo)
            pred_dist[pred_label] += 1

            if pred_label == gt_label:
                agree += 1
            else:
                confusions[f"{gt_label}->{pred_label}"] += 1

            # 指尖误差，用手掌尺度归一（0.1 ≈ 一个指节的 1/3）
            for tip in TIPS:
                tip_err.append(float(np.linalg.norm(pred_px[tip] - gt_px[tip]) / gt_geo.hand_scale))

    print(f"\n样本 {total}，检出 {detected}（{detected / max(total, 1) * 100:.1f}%）")
    print(f"手势判定一致率：{agree}/{detected} = {agree / max(detected, 1) * 100:.2f}%")
    if tip_err:
        e = np.array(tip_err)
        print(f"指尖误差（相对手掌尺度）：均值 {e.mean():.3f}  中位 {np.median(e):.3f}  "
              f"<0.15 占 {(e < 0.15).mean() * 100:.1f}%")
    print("\n真值分布：", {GESTURE_LABEL_CN.get(k, k): v for k, v in gt_dist.most_common()})
    print("预测分布：", {GESTURE_LABEL_CN.get(k, k): v for k, v in pred_dist.most_common()})
    if confusions:
        print("主要错法：", {k: v for k, v in confusions.most_common(5)})
    return 0


if __name__ == "__main__":
    sys.exit(main())
