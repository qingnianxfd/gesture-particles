"""探头：把每个摄像头 × 每种后端都试一遍，量真实分辨率与帧率。

用法：python tools/camera_probe.py
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import os  # noqa: E402

os.environ.setdefault("OPENCV_LOG_LEVEL", "SILENT")

import cv2  # noqa: E402

BACKENDS = {
    "ANY": cv2.CAP_ANY,
    "DSHOW": cv2.CAP_DSHOW,
    "MSMF": cv2.CAP_MSMF,
}


def probe(index: int, name: str, flag: int, warmup: int = 5, n: int = 20):
    cap = cv2.VideoCapture(index, flag)
    if not cap.isOpened():
        cap.release()
        return None
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
    cap.set(cv2.CAP_PROP_FPS, 30)

    ok = 0
    for _ in range(warmup):
        if cap.read()[0]:
            ok += 1
    if ok == 0:
        cap.release()
        return None

    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    t0 = time.perf_counter()
    got = 0
    for _ in range(n):
        if cap.read()[0]:
            got += 1
    dt = time.perf_counter() - t0
    cap.release()
    fps = got / dt if dt > 0 else 0.0
    return f"{name:5s} {w}x{h}  {fps:5.1f} FPS"


def main() -> None:
    print("index  backend   size        measured")
    print("-" * 46)
    for index in range(4):
        for name, flag in BACKENDS.items():
            row = probe(index, name, flag)
            if row:
                print(f"  {index}    {row}")
    print("\n提示：程序里 camera.index 填实测帧率最高的那个编号。")


if __name__ == "__main__":
    main()
