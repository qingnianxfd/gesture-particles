# -*- coding: utf-8 -*-
"""合成手：没有摄像头时也能跑通「识别 → 手势 → 粒子」全链路。

用参数化骨架生成 21 个关键点，姿态是几何真值，
所以还能顺手验证规则分类器有没有判错。
"""
from __future__ import annotations

import math

import numpy as np

from .detector import RawHand

WRIST = (0.0, 200.0)
PALM_CENTER = np.array([20.4, 63.6], dtype=np.float32)

FINGER_DEF = {
    # 名称: (MCP 坐标, 基准角度, 三段长度, 卷曲方向)
    "index": ((-58.0, 30.0), -100.0, (52.0, 34.0, 26.0), 1.0),
    "middle": ((0.0, 8.0), -92.0, (58.0, 40.0, 30.0), 1.0),
    "ring": ((56.0, 24.0), -85.0, (52.0, 36.0, 27.0), -1.0),
    "pinky": ((104.0, 56.0), -77.0, (40.0, 28.0, 22.0), -1.0),
}
MCP_ORDER = ("index", "middle", "ring", "pinky")

THUMB_CMC = (-60.0, 150.0)
THUMB_EXTENDED = (-140.0, 8.0, (50.0, 38.0, 26.0))
THUMB_FOLDED = (-100.0, 55.0, (37.5, 28.5, 19.5))

CURL = {"PALM": 4.0, "FIST": 92.0, "POINT": 92.0, "NONE": 40.0}

# 数字手势姿态：(伸直的四指, 拇指是否张开)
# D3A 是"拇指 + 食指 + 中指"，D3B 是"食指 + 中指 + 无名指"，两种比 3 都得认
DIGIT_POSES = {
    "D0": (frozenset(), False),
    "D1": (frozenset({"index"}), False),
    "D2": (frozenset({"index", "middle"}), False),
    "D3A": (frozenset({"index", "middle"}), True),
    "D3B": (frozenset({"index", "middle", "ring"}), False),
    "D5": (frozenset({"index", "middle", "ring", "pinky"}), True),
}


def _chain(base, angle_deg: float, lengths, curl_deg: float, curl_sign: float = 1.0):
    pts = [np.array(base, dtype=np.float32)]
    ang = math.radians(angle_deg)
    for i, length in enumerate(lengths):
        if i > 0:
            ang += math.radians(curl_deg) * curl_sign
        pts.append(pts[-1] + np.array([math.cos(ang), math.sin(ang)], dtype=np.float32) * length)
    return pts


def _foreshorten(lengths, curl_deg: float):
    """手指卷起来时投影会变短，2D 里必须压一下，否则像爪子。"""
    factor = 1.0 - 0.46 * min(1.0, curl_deg / 92.0)
    return tuple(length * factor for length in lengths)


def build_landmarks(gesture: str, width: int, height: int, scale: float = 1.15,
                    rotation: float = 0.0, offset=(0.0, 0.0), t: float = 0.0) -> np.ndarray:
    curl = CURL.get(gesture, CURL["NONE"])
    digit_pose = DIGIT_POSES.get(gesture)
    if digit_pose is not None:
        extend, thumb_up = digit_pose
        thumb_folded = not thumb_up
        per_curl = {name: (4.0 if name in extend else 92.0) for name in MCP_ORDER}
    else:
        thumb_folded = gesture in ("FIST", "POINT")
        per_curl = {
            name: (4.0 if (gesture == "POINT" and name == "index") else curl)
            for name in MCP_ORDER
        }
    points: list[np.ndarray] = []

    # 0 手腕
    points.append(np.array(WRIST, dtype=np.float32))

    # 1-4 拇指
    angle, curl_deg, lengths = THUMB_FOLDED if thumb_folded else THUMB_EXTENDED
    points.extend(_chain(THUMB_CMC, angle, lengths, curl_deg, 1.0))

    # 5-20 四指
    for name in MCP_ORDER:
        mcp, base_angle, lengths, sign = FINGER_DEF[name]
        finger_curl = per_curl[name]
        points.extend(_chain(mcp, base_angle, _foreshorten(lengths, finger_curl), finger_curl, sign))

    pts = np.stack(points, axis=0)
    pts -= PALM_CENTER

    # 旋转 + 呼吸位移
    cos_a, sin_a = math.cos(rotation), math.sin(rotation)
    rot = np.array([[cos_a, -sin_a], [sin_a, cos_a]], dtype=np.float32)
    pts = pts @ rot.T

    bob = math.sin(t * 1.4) * 6.0
    pts *= scale
    pts += np.array([width * 0.5 + offset[0], height * 0.54 + offset[1] + bob], dtype=np.float32)

    norm = pts / np.array([width, height], dtype=np.float32)
    return np.concatenate([norm, np.zeros((21, 1), dtype=np.float32)], axis=1)


class DemoDriver:
    """演示序列：3 → 2 → 1 → 握拳，正好把圣诞树倒数演一遍（不接摄像头也能看效果）。"""

    SEQUENCE = (
        ("D3A", 2.4),
        ("D2", 2.4),
        ("D1", 1.4),
        ("D0", 2.4),
        ("NONE", 0.8),
    )

    def __init__(self, width: int, height: int):
        self.width = width
        self.height = height
        self.t = 0.0
        self.elapsed = 0.0
        self.index = 0
        self._hands: list[RawHand] = []
        self.gesture = "PALM"

    def update(self, dt: float) -> list[RawHand]:
        self.t += dt
        self.elapsed += dt
        label, duration = self.SEQUENCE[self.index]
        if self.elapsed >= duration:
            self.elapsed -= duration
            self.index = (self.index + 1) % len(self.SEQUENCE)
            label, duration = self.SEQUENCE[self.index]
        self.gesture = label

        if label == "NONE":
            self._hands = []
            return self._hands

        sway = math.sin(self.t * 0.55) * 55.0
        if label == "POINT":
            # 指向姿态整体转一下，让光束横穿画面，便于观察效果
            rotation = -1.02 + math.sin(self.t * 0.6) * 0.05
        else:
            rotation = math.sin(self.t * 0.42) * 0.06
        if label == "POINT":
            offset = (sway + 30.0, math.sin(self.t * 0.9) * 24.0)
        elif label == "FIST" or label == "D0":
            offset = (sway * 0.6, math.cos(self.t * 0.8) * 14.0)
        else:
            offset = (sway * 0.8, math.sin(self.t * 1.1) * 12.0)

        landmarks = build_landmarks(
            label, self.width, self.height, scale=1.18,
            rotation=rotation, offset=offset, t=self.t,
        )
        self._hands = [RawHand(landmarks, 0.99, "Right")]
        return self._hands
