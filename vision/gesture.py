# -*- coding: utf-8 -*-
"""手势几何分析 + 规则分类 + 投票防抖。

思路：不算整图 CNN，直接从 21 个关键点算"手指伸直/弯曲"，
再组合成握拳 / 张手 / 指向 / 数字。好处是零训练、低延迟、可解释、好调参。
"""
from __future__ import annotations

from collections import Counter, deque
from dataclasses import dataclass, field

import numpy as np

# ---- MediaPipe 手部拓扑 ----
WRIST = 0
THUMB_CMC, THUMB_MCP, THUMB_IP, THUMB_TIP = 1, 2, 3, 4
INDEX_MCP, INDEX_PIP, INDEX_DIP, INDEX_TIP = 5, 6, 7, 8
MIDDLE_MCP, MIDDLE_PIP, MIDDLE_DIP, MIDDLE_TIP = 9, 10, 11, 12
RING_MCP, RING_PIP, RING_DIP, RING_TIP = 13, 14, 15, 16
PINKY_MCP, PINKY_PIP, PINKY_DIP, PINKY_TIP = 17, 18, 19, 20

FINGERS = {
    "index": (INDEX_MCP, INDEX_PIP, INDEX_TIP),
    "middle": (MIDDLE_MCP, MIDDLE_PIP, MIDDLE_TIP),
    "ring": (RING_MCP, RING_PIP, RING_TIP),
    "pinky": (PINKY_MCP, PINKY_PIP, PINKY_TIP),
}

PALM_IDS = (WRIST, INDEX_MCP, MIDDLE_MCP, RING_MCP, PINKY_MCP)

GESTURE_NONE = "NONE"
GESTURE_FIST = "FIST"
GESTURE_PALM = "PALM"
GESTURE_POINT = "POINT"

GESTURE_LABEL_CN = {
    GESTURE_NONE: "无",
    GESTURE_FIST: "握拳",
    GESTURE_PALM: "张手",
    GESTURE_POINT: "指向",
}


def angle_at(a: np.ndarray, b: np.ndarray, c: np.ndarray) -> float:
    """b 点处，ba 与 bc 的夹角（度）。伸直的手指接近 180°。"""
    v1 = a - b
    v2 = c - b
    n1 = float(np.linalg.norm(v1))
    n2 = float(np.linalg.norm(v2))
    if n1 < 1e-6 or n2 < 1e-6:
        return 180.0
    cos_v = float(np.clip(np.dot(v1, v2) / (n1 * n2), -1.0, 1.0))
    return float(np.degrees(np.arccos(cos_v)))


@dataclass
class HandGeometry:
    landmarks: np.ndarray                       # (21,2) 像素坐标
    palm: np.ndarray                            # 掌心
    palm_radius: float                          # 掌心尺度
    fingers: dict[str, bool] = field(default_factory=dict)   # 食指~小指是否伸直
    thumb_extended: bool = False
    thumb_open_ratio: float = 0.0
    extended_count: int = 0
    up: np.ndarray = field(default_factory=lambda: np.array([0.0, -1.0]))
    right: np.ndarray = field(default_factory=lambda: np.array([1.0, 0.0]))
    index_tip: np.ndarray = field(default_factory=lambda: np.zeros(2))
    index_dir: np.ndarray = field(default_factory=lambda: np.array([0.0, -1.0]))
    hand_scale: float = 1.0


def analyze(landmarks: np.ndarray, angle_extended: float = 148.0,
            thumb_min_ratio: float = 1.45) -> HandGeometry:
    pts = np.asarray(landmarks, dtype=np.float32)

    palm_points = pts[list(PALM_IDS)]
    palm = palm_points.mean(axis=0)
    palm_radius = float(np.mean(np.linalg.norm(palm_points - palm, axis=1)))
    palm_radius = max(palm_radius, 1e-3)

    wrist = pts[WRIST]
    fingers: dict[str, bool] = {}
    for name, (mcp, pip, tip) in FINGERS.items():
        ang = angle_at(pts[mcp], pts[pip], pts[tip])
        far_enough = np.linalg.norm(pts[tip] - wrist) > np.linalg.norm(pts[pip] - wrist) * 1.03
        fingers[name] = bool(ang > angle_extended and far_enough)

    thumb_ang = angle_at(pts[THUMB_CMC], pts[THUMB_MCP], pts[THUMB_TIP])
    thumb_spread = float(np.linalg.norm(pts[THUMB_TIP] - pts[PINKY_MCP]) / palm_radius)
    thumb_extended = bool(thumb_ang > 135.0 and thumb_spread > thumb_min_ratio)
    # 拇指是否"张在食指外侧"：比 3 时拇指会明显离开食指根，比 2 时拇指多半收在掌心侧
    thumb_open_ratio = float(np.linalg.norm(pts[THUMB_TIP] - pts[INDEX_MCP]) / palm_radius)

    # 手部朝向：手腕 → 中指根 为"上"
    up = pts[MIDDLE_MCP] - wrist
    norm = float(np.linalg.norm(up))
    up = up / norm if norm > 1e-6 else np.array([0.0, -1.0], dtype=np.float32)
    right = np.array([-up[1], up[0]], dtype=np.float32)

    index_dir = pts[INDEX_TIP] - pts[INDEX_DIP]
    norm = float(np.linalg.norm(index_dir))
    index_dir = index_dir / norm if norm > 1e-6 else up

    return HandGeometry(
        landmarks=pts,
        palm=palm,
        palm_radius=palm_radius,
        fingers=fingers,
        thumb_extended=thumb_extended,
        thumb_open_ratio=thumb_open_ratio,
        extended_count=sum(fingers.values()),
        up=up.astype(np.float32),
        right=right.astype(np.float32),
        index_tip=pts[INDEX_TIP].copy(),
        index_dir=index_dir.astype(np.float32),
        hand_scale=float(np.linalg.norm(pts[MIDDLE_MCP] - wrist)),
    )


def classify(geo: HandGeometry) -> str:
    """规则分类。优先级：指向 > 张手 > 握拳 > 无。"""
    idx = geo.fingers["index"]
    mid = geo.fingers["middle"]
    ring = geo.fingers["ring"]
    pinky = geo.fingers["pinky"]

    if idx and not mid and not ring and not pinky:
        return GESTURE_POINT
    if geo.extended_count >= 4:
        return GESTURE_PALM
    if geo.extended_count == 0 and not mid and not ring and not pinky:
        # 四指全弯即握拳（拇指张不张开都算，方便比 ✊ / 👍 都稳定命中）
        return GESTURE_FIST
    return GESTURE_NONE


def digit_of(geo: HandGeometry | None, is_fist: bool = False,
             thumb_open: float = 0.95) -> str:
    """把它认成哪个数字手势：3 / 2 / 1 / 0（握拳），认不出来返回空串。

    重点：**比"3"有两种常见手法**，都要能认
      - 拇指 + 食指 + 中指（OK 手势的变体，亚洲最常用）→ 四指只伸 2 根，靠拇指区分
      - 食指 + 中指 + 无名指（欧美常用）→ 四指伸 3 根
    只数四指根数会把第一种判成 2，倒数就变成 2-2-1，所以必须把拇指算进来。
    """
    if geo is None:
        return ""
    idx = geo.fingers["index"]
    mid = geo.fingers["middle"]
    ring = geo.fingers["ring"]
    pinky = geo.fingers["pinky"]
    n = int(geo.extended_count)
    thumb = geo.thumb_open_ratio >= float(thumb_open)

    if is_fist or n == 0:
        return "0"
    # 只伸食指 → 1（拇指张不张开都算）
    if idx and not mid and not ring and not pinky:
        return "1"
    # 食指 + 中指：拇指张开 = 3，否则 = 2
    if idx and mid and not ring and not pinky:
        return "3" if thumb else "2"
    # 食指 + 中指 + 无名指 → 3
    if idx and mid and ring and not pinky:
        return "3"
    # 四指全伸：张手，不参与倒数
    if idx and mid and ring and pinky:
        return ""
    # 少见的残缺姿势（比如小指、无名指伸出）按根数兜底
    if n >= 3:
        return "3"
    if n == 2:
        return "2"
    return ""


class GestureStabilizer:
    """最近 N 帧多数投票，避免手势在阈值边缘反复横跳。"""

    def __init__(self, hold_frames: int = 4):
        self.hold = max(1, int(hold_frames))
        self.buffer: deque[str] = deque(maxlen=self.hold)
        self.stable = GESTURE_NONE
        self._need = max(2, int(np.ceil(self.hold * 0.7)))

    def update(self, raw: str) -> str:
        self.buffer.append(raw)
        if self.hold == 1:
            self.stable = raw
            return self.stable
        label, count = Counter(self.buffer).most_common(1)[0]
        if count >= self._need:
            self.stable = label
        return self.stable
