# -*- coding: utf-8 -*-
"""验证训练好的 hand_pose.pt：拿验证集样图推理，画 21 点并保存。

用法：
    python tools/verify_hand_pose.py                 # 随机 3 张
    python tools/verify_hand_pose.py --n 6
"""
from __future__ import annotations

import argparse
import random
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import cv2  # noqa: E402
import numpy as np  # noqa: E402

DATASET = Path(r"C:\Users\Public\gesture-datasets\hand-keypoints")
OUT = Path(r"C:\Users\Public\gesture-runs\verify")

# 21 点连线（与 MediaPipe 手部拓扑一致）
BONES = [
    (0, 1), (1, 2), (2, 3), (3, 4),
    (0, 5), (5, 6), (6, 7), (7, 8),
    (5, 9), (9, 10), (10, 11), (11, 12),
    (9, 13), (13, 14), (14, 15), (15, 16),
    (13, 17), (17, 18), (18, 19), (19, 20),
    (0, 17),
]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", default=str(ROOT / "assets" / "models" / "hand_pose.pt"))
    ap.add_argument("--n", type=int, default=3)
    args = ap.parse_args()

    from ultralytics import YOLO

    model = YOLO(args.weights)
    print(f"[i] 权重：{args.weights}")
    print(f"[i] kpt_shape：{getattr(model.model, 'kpt_shape', None)}")

    imgs = sorted((DATASET / "images" / "val").glob("*.jpg"))
    random.Random(7).shuffle(imgs)
    picks = imgs[: args.n]
    OUT.mkdir(parents=True, exist_ok=True)

    for i, path in enumerate(picks, 1):
        res = model.predict(source=str(path), imgsz=640, conf=0.3, verbose=False)[0]
        if res.keypoints is None or res.keypoints.xy is None or len(res.keypoints.xy) == 0:
            print(f"  {i}. {path.name}: 没检到手")
            continue
        kp = res.keypoints.xy[0].cpu().numpy()
        conf = res.keypoints.conf[0].cpu().numpy() if res.keypoints.conf is not None else np.ones(len(kp))
        print(f"  {i}. {path.name}: {kp.shape[0]} 点, 平均置信 {conf.mean():.2f}, 手腕 {kp[0].round(0)}, 食指尖 {kp[8].round(0)}")

        img = cv2.imread(str(path))
        for a, b in BONES:
            pa, pb = kp[a], kp[b]
            if conf[a] > 0.3 and conf[b] > 0.3:
                cv2.line(img, (int(pa[0]), int(pa[1])), (int(pb[0]), int(pb[1])), (0, 235, 255), 2)
        for j, (x, y) in enumerate(kp):
            if conf[j] > 0.3:
                color = (60, 60, 255) if j in (4, 8, 12, 16, 20) else (120, 255, 120)
                cv2.circle(img, (int(x), int(y)), 4, color, -1, cv2.LINE_AA)
        out_path = OUT / f"verify_{i}.jpg"
        cv2.imwrite(str(out_path), img)
        print(f"     -> {out_path}")

    # 速度
    import time

    t0 = time.perf_counter()
    for path in picks * 3:
        model.predict(source=str(path), imgsz=640, conf=0.3, verbose=False)
    dt = (time.perf_counter() - t0) / (len(picks) * 3)
    print(f"[i] 单帧推理 {dt * 1000:.1f} ms = {1 / dt:.0f} FPS（batch=1, imgsz=640）")
    return 0


if __name__ == "__main__":
    sys.exit(main())
