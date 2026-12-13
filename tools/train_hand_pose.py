# -*- coding: utf-8 -*-
"""在 ultralytics hand-keypoints 数据集上训练 21 点手部 pose 权重。

前置：
    "C:\\Users\\Public\\gesture-venv\\Scripts\\python.exe" -m pip install ultralytics

用法：
    python tools/train_hand_pose.py                 # 默认 yolo11n-pose 起训，100 轮
    python tools/train_hand_pose.py --epochs 60 --batch 8 --device 0
    python tools/train_hand_pose.py --model yolo11s-pose.pt

数据集：data="hand-keypoints.yaml" 时 ultralytics 会自动下载（约 1.5 GB，26,768 张，每只手 21 点）。
训完脚本会把 best.pt 复制到 assets/models/hand_pose.pt，之后 config.yaml 的 vision.backend: auto
就会优先用 YOLO，不用改代码。
"""
from __future__ import annotations

import argparse
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="训练 YOLO 手部 21 关键点权重")
    p.add_argument("--model", default="yolo11n-pose.pt", help="起训权重；n 最快，s 更准")
    p.add_argument("--data", default="hand-keypoints.yaml", help="数据集 yaml；默认自动下载")
    p.add_argument("--epochs", type=int, default=100)
    p.add_argument("--imgsz", type=int, default=640)
    p.add_argument("--batch", type=int, default=16, help="12G 显存可上 24~32")
    p.add_argument("--device", default="0", help="0=第一块 GPU，cpu=纯 CPU（很慢）")
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--name", default="hand_pose")
    p.add_argument("--project", default="C:/Users/Public/gesture-runs",
                   help="训练输出目录，默认放英文路径（中文路径下 OpenCV 写图会失败）")
    p.add_argument("--resume", action="store_true")
    p.add_argument("--amp", action="store_true", help="混合精度；默认关（AMP 自检要联网下 coco8，被墙会卡死）")
    p.add_argument("--pose", type=float, default=12.0, help="关键点 loss 权重，加大更重视关键点精度")
    p.add_argument("--close-mosaic", type=int, default=10, help="最后 N 轮关闭 mosaic")
    return p.parse_args()


def main() -> int:
    args = parse_args()

    try:
        from ultralytics import YOLO
    except ImportError:
        print("[x] 没装 ultralytics。先执行：")
        print(r'    "C:\Users\Public\gesture-venv\Scripts\python.exe" -m pip install ultralytics')
        return 1

    import torch

    print(f"[i] torch {torch.__version__} / CUDA 可用：{torch.cuda.is_available()}")
    if args.device != "cpu" and not torch.cuda.is_available():
        print("[!] CUDA 不可用，自动改用 CPU（会很慢，建议先装 CUDA 版 torch）")
        args.device = "cpu"

    model = YOLO(args.model)
    print(f"[i] 起训权重：{args.model}")
    print(f"[i] 数据集：{args.data}（首次运行会自动下载）")

    model.train(
        data=args.data,
        epochs=args.epochs,
        imgsz=args.imgsz,
        batch=args.batch,
        device=args.device,
        workers=args.workers,
        name=args.name,
        project=args.project,
        pretrained=True,
        patience=25,
        resume=args.resume,
        amp=args.amp,
        pose=args.pose,
        close_mosaic=args.close_mosaic,
        plots=False,
        exist_ok=True,
    )

    best = Path(args.project) / args.name / "weights" / "best.pt"
    if not best.exists():
        print(f"[x] 没找到 {best}")
        return 1

    dst = ROOT / "assets" / "models" / "hand_pose.pt"
    dst.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(best, dst)
    size_mb = dst.stat().st_size / 1024 / 1024
    print(f"[✓] 已复制到 {dst}（{size_mb:.1f} MB）")

    # 训完立刻验一下关键点数量，避免拿到 17 点的人体权重白高兴
    try:
        probe = YOLO(str(dst))
        shape = getattr(probe.model, "kpt_shape", None)
        print(f"[i] 权重关键点形状：{shape}（21 点手指才对，17 点是人体）")
    except Exception as exc:  # pragma: no cover
        print(f"[!] 权重自检失败：{exc}")

    print(r'[i] 下一步：验证 → "C:\Users\Public\gesture-venv\Scripts\python.exe" tools\camera_check.py --backend yolo')
    return 0


if __name__ == "__main__":
    sys.exit(main())
