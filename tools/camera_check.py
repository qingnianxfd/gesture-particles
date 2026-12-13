# -*- coding: utf-8 -*-
"""摄像头 / 识别链路自检：python tools/camera_check.py [--camera 0] [--backend mediapipe]

只做连通性验证：抓几帧、跑一次检测、打印手的数量和识别到的手势，默认不保存画面。
加 --save 才会把带骨架的调试图写到 outputs/。
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import cv2  # noqa: E402

from core.camera import CameraSource  # noqa: E402
from core.config import load_config  # noqa: E402
from vision.detector import build_detector  # noqa: E402
from vision.gesture import GESTURE_LABEL_CN, analyze, classify  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--camera", type=int, default=0)
    parser.add_argument("--backend", default="auto")
    parser.add_argument("--save", action="store_true")
    args = parser.parse_args()

    cfg = load_config(ROOT / "config.yaml")
    cam = CameraSource(index=args.camera, width=1280, height=720,
                       mirror=True, backend=str(cfg.get("camera.backend", "auto")))
    if not cam.open():
        print("[FAIL] 摄像头打不开。检查是否被其他程序占用，或换 --camera 1")
        return 1
    print(f"[ok] 摄像头 {cam.width}x{cam.height}")

    detector = build_detector(cfg, args.backend)
    print(f"[ok] 识别后端 {detector.name}")

    frames = 0
    hands_seen = 0
    labels: list[str] = []
    start = time.perf_counter()
    last = None
    while frames < 45:
        frame = cam.read()
        if frame is None:
            time.sleep(0.01)
            continue
        last = frame
        frames += 1
        if frames % 5 == 0:
            hands = detector.detect(frame)
            hands_seen = max(hands_seen, len(hands))
            for hand in hands:
                h, w = frame.shape[:2]
                pts = hand.landmarks[:, :2] * [w, h]
                label = classify(analyze(pts))
                if label != "NONE":
                    labels.append(label)
            if hands and args.save:
                out = ROOT / "outputs"
                out.mkdir(exist_ok=True)
                vis = frame.copy()
                for hand in hands:
                    h, w = frame.shape[:2]
                    for x, y, _ in hand.landmarks:
                        cv2.circle(vis, (int(x * w), int(y * h)), 4, (0, 220, 255), -1)
                cv2.imwrite(str(out / "camera_check.jpg"), vis)

    elapsed = time.perf_counter() - start
    print(f"[ok] 抓帧 {frames} 帧，用时 {elapsed:.1f}s")
    print(f"[ok] 视野内最大手数：{hands_seen}")
    if labels:
        top = max(set(labels), key=labels.count)
        print(f"[ok] 识别到手势：{GESTURE_LABEL_CN.get(top, top)}（{len(labels)} 次采样）")
    else:
        print("[提示] 没识别到有效手势，把手放进画面、掌心朝镜头、光线充足一些再试")

    detector.close()
    cam.release()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
