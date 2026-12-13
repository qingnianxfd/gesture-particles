# -*- coding: utf-8 -*-
"""手部关键点检测后端。

两个实现，接口一致：
  - YoloHandPoseDetector：ultralytics YOLO 手部 21 点 pose 模型（主路线）
  - MediaPipeHandDetector：开箱即用的兜底后端（CPU 实时）

统一输出 21 个归一化关键点，顺序与 MediaPipe 手部拓扑一致：
  0 手腕 | 1-4 拇指 | 5-8 食指 | 9-12 中指 | 13-16 无名指 | 17-20 小指
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np


@dataclass
class RawHand:
    landmarks: np.ndarray            # (21, 3) 归一化坐标
    score: float = 1.0               # 该手的置信度
    handedness: str = "Unknown"      # Left / Right / Unknown


class BaseDetector:
    name = "base"

    def detect(self, frame_bgr: np.ndarray) -> list[RawHand]:  # pragma: no cover
        raise NotImplementedError

    def close(self) -> None:
        pass


class MediaPipeHandDetector(BaseDetector):
    name = "mediapipe"

    def __init__(self, max_hands: int = 2, detect_conf: float = 0.5):
        import mediapipe as mp

        self._mp = mp
        self.hands = mp.solutions.hands.Hands(
            static_image_mode=False,
            max_num_hands=max_hands,
            model_complexity=1,
            min_detection_confidence=detect_conf,
            min_tracking_confidence=0.5,
        )

    def detect(self, frame_bgr: np.ndarray) -> list[RawHand]:
        rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        rgb.flags.writeable = False
        result = self.hands.process(rgb)
        hands: list[RawHand] = []
        if not result.multi_hand_landmarks:
            return hands

        for i, hand_landmarks in enumerate(result.multi_hand_landmarks):
            pts = np.array(
                [[p.x, p.y, p.z] for p in hand_landmarks.landmark], dtype=np.float32
            )
            score, label = 1.0, "Unknown"
            if result.multi_handedness and i < len(result.multi_handedness):
                cls = result.multi_handedness[i].classification[0]
                score, label = float(cls.score), str(cls.label)
            hands.append(RawHand(pts, score, label))
        return hands

    def close(self) -> None:
        self.hands.close()


class YoloHandPoseDetector(BaseDetector):
    """YOLO pose 后端。

    注意：ultralytics 官方 yolo11n-pose.pt 是 COCO 人体 17 点，只到手腕，
    做不了手指判定。必须换成在 hand-keypoints 数据集上训练的 21 点权重
    （训练脚本见 tools/train_hand_pose.py）。
    """

    name = "yolo"

    def __init__(self, model_path: str, device: str = "auto", imgsz: int = 640,
                 conf: float = 0.35):
        from ultralytics import YOLO

        self.model = YOLO(model_path)
        self.device = None if device in ("auto", "", None) else device
        self.imgsz = imgsz
        self.conf = conf
        self._warned = False
        try:
            import torch

            self.half = torch.cuda.is_available()
        except Exception:
            self.half = False
        self._warmup()

    def _warmup(self) -> None:
        """先跑一张空图：首次推理要 cuDNN autotune，不预热的话第一帧会卡好几秒。"""
        try:
            dummy = np.zeros((480, 640, 3), dtype=np.uint8)
            self.model.predict(source=dummy, imgsz=self.imgsz, conf=0.99,
                               device=self.device, verbose=False,
                               quantize=16 if self.half else None)
        except Exception:
            pass

    def detect(self, frame_bgr: np.ndarray) -> list[RawHand]:
        results = self.model.predict(
            source=frame_bgr,
            imgsz=self.imgsz,
            conf=self.conf,
            device=self.device,
            max_det=4,
            verbose=False,
            quantize=16 if self.half else None,  # ultralytics 8.4 起 half 改为 quantize
        )
        if not results:
            return []
        res = results[0]
        if res.keypoints is None or res.keypoints.xy is None:
            return []

        xy = res.keypoints.xy.cpu().numpy()  # (N, K, 2) 像素坐标
        if xy.shape[1] != 21:
            if not self._warned:
                print(
                    f"[YOLO] 当前权重输出 {xy.shape[1]} 个关键点，无法做手指判定。\n"
                    "       请把 21 点手部 pose 权重放到 config.yaml 里的 vision.model 路径；\n"
                    "       或把 vision.backend 改成 mediapipe。"
                )
                self._warned = True
            return []

        kconf = (
            res.keypoints.conf.cpu().numpy()
            if getattr(res.keypoints, "conf", None) is not None
            else np.ones(xy.shape[:2], dtype=np.float32)
        )
        h, w = frame_bgr.shape[:2]
        scale = np.array([max(w, 1), max(h, 1)], dtype=np.float32)
        hands: list[RawHand] = []
        for i in range(xy.shape[0]):
            norm_xy = xy[i] / scale
            z = np.zeros((21, 1), dtype=np.float32)
            landmarks = np.concatenate([norm_xy, z], axis=1).astype(np.float32)
            hands.append(RawHand(landmarks, float(np.mean(kconf[i])), "Unknown"))
        return hands

    def close(self) -> None:
        pass


def build_detector(cfg, force_backend: str | None = None) -> BaseDetector:
    """按配置挑后端；yolo 权重缺失时自动退回 mediapipe，保证一定能跑。"""
    backend = (force_backend or cfg.get("vision.backend", "auto")).lower()
    model_path = cfg.resolve(cfg.get("vision.model", "assets/models/hand_pose.pt"))
    max_hands = int(cfg.get("vision.max_hands", 2))
    conf = float(cfg.get("vision.conf", 0.35))

    def _mediapipe(reason: str | None = None):
        if reason:
            print(f"[vision] {reason}，改用 MediaPipe 后端")
        return MediaPipeHandDetector(max_hands=max_hands, detect_conf=max(0.35, conf))

    if backend == "mediapipe":
        return _mediapipe()

    if backend in ("auto", "yolo"):
        if not Path(model_path).exists():
            if backend == "yolo":
                print(
                    f"[vision] 找不到 YOLO 权重：{model_path}\n"
                    "         用 tools/train_hand_pose.py 训练，或把现成 .pt 放到该路径。"
                )
            return _mediapipe(f"未找到 YOLO 手部权重 {Path(model_path).name}")
        try:
            detector = YoloHandPoseDetector(
                str(model_path),
                device=cfg.get("vision.device", "auto"),
                imgsz=int(cfg.get("vision.imgsz", 640)),
                conf=conf,
            )
            print(f"[vision] 已加载 YOLO 权重：{model_path}")
            return detector
        except Exception as exc:  # 权重损坏 / 依赖缺失
            return _mediapipe(f"YOLO 加载失败({exc.__class__.__name__})")

    return _mediapipe(f"未知后端 {backend}")
