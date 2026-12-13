# -*- coding: utf-8 -*-
"""手部追踪：把检测结果变成稳定的 track，处理平滑、丢手、双手匹配。"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .gesture import (GESTURE_NONE, GestureStabilizer, HandGeometry, analyze,
                      classify)


@dataclass
class HandTrack:
    tid: int
    landmarks: np.ndarray                 # (21,2) 像素坐标（已平滑）
    confidence: float
    handedness: str
    raw_gesture: str = GESTURE_NONE
    gesture: str = GESTURE_NONE
    prev_gesture: str = GESTURE_NONE
    geo: HandGeometry | None = None
    lost: float = 0.0
    age: float = 0.0
    stabilizer: GestureStabilizer = field(default=None, repr=False)
    entered: bool = False                 # 本帧刚进入当前手势
    visible: bool = True                  # 本帧是否真的检测到

    @property
    def palm(self) -> np.ndarray:
        return self.geo.palm if self.geo else self.landmarks[0]

    @property
    def palm_radius(self) -> float:
        return self.geo.palm_radius if self.geo else 40.0


PALM_IDS = (0, 5, 9, 13, 17)


def smooth_landmarks(prev: np.ndarray, new: np.ndarray,
                     alpha_pose: float = 0.25, alpha_shape: float = 0.62) -> np.ndarray:
    """把"整手怎么动"和"手指什么形状"分开平滑。

    原来 21 个点统一做 EMA，手一快整体就拖影；这里先按掌心+尺度把两帧对齐，
    刚性部分跟得紧（alpha_pose 小），局部形状压得稳（alpha_shape 大），
    合起来既跟手又不抖。
    """
    palm_prev = prev[list(PALM_IDS)].mean(axis=0)
    palm_new = new[list(PALM_IDS)].mean(axis=0)
    span_prev = float(np.linalg.norm(prev[9] - prev[0])) + 1e-6
    span_new = float(np.linalg.norm(new[9] - new[0])) + 1e-6

    palm = alpha_pose * palm_prev + (1.0 - alpha_pose) * palm_new
    span = alpha_pose * span_prev + (1.0 - alpha_pose) * span_new

    shape_prev = (prev - palm_prev) / span_prev
    shape_new = (new - palm_new) / span_new
    shape = alpha_shape * shape_prev + (1.0 - alpha_shape) * shape_new
    return (palm + shape * span).astype(np.float32)


class HandTracker:
    def __init__(self, cfg):
        self.smooth = float(cfg.get("vision.smooth", 0.55))
        self.smooth_pose = float(cfg.get("vision.smooth_pose", 0.25))
        self.smooth_shape = float(cfg.get("vision.smooth_shape", 0.62))
        self.grace = float(cfg.get("vision.lost_grace", 0.45))
        self.angle_extended = float(cfg.get("gesture.angle_extended", 148.0))
        self.thumb_min_ratio = float(cfg.get("gesture.thumb_min_ratio", 1.45))
        self.thumb_open = float(cfg.get("gesture.thumb_open", 0.95))
        self.hold = int(cfg.get("gesture.hold_frames", 4))
        self.tracks: list[HandTrack] = []
        self._next_id = 1

    def update(self, raw_hands, frame_size: tuple[int, int], dt: float) -> list[HandTrack]:
        w, h = frame_size
        matched = [False] * len(self.tracks)
        fresh: list[HandTrack] = []
        threshold = 0.28 * min(w, h)
        scale = np.array([w, h], dtype=np.float32)

        for raw in raw_hands:
            pts = np.asarray(raw.landmarks[:, :2], dtype=np.float32) * scale
            best, best_dist = -1, 1e9
            for i, track in enumerate(self.tracks):
                if matched[i]:
                    continue
                dist = float(np.linalg.norm(track.landmarks[0] - pts[0]))
                if dist < best_dist:
                    best, best_dist = i, dist
            if best >= 0 and best_dist < threshold:
                matched[best] = True
                track = self.tracks[best]
                track.landmarks = smooth_landmarks(
                    track.landmarks, pts, self.smooth_pose, self.smooth_shape
                )
                track.confidence = float(raw.score)
                track.handedness = raw.handedness
                track.lost = 0.0
                track.visible = True
            else:
                fresh.append(
                    HandTrack(
                        tid=self._next_id,
                        landmarks=pts,
                        confidence=float(raw.score),
                        handedness=raw.handedness,
                        stabilizer=GestureStabilizer(self.hold),
                    )
                )
                self._next_id += 1

        for i, track in enumerate(self.tracks):
            if not matched[i]:
                track.lost += dt
                track.visible = False

        self.tracks.extend(fresh)

        alive: list[HandTrack] = []
        for track in self.tracks:
            if track.lost >= self.grace and not track.visible:
                continue
            track.age += dt
            geo = analyze(track.landmarks, self.angle_extended, self.thumb_min_ratio)
            track.geo = geo
            track.raw_gesture = classify(geo)
            prev = track.gesture
            track.gesture = track.stabilizer.update(track.raw_gesture)
            track.entered = track.gesture != prev
            track.prev_gesture = prev
            alive.append(track)

        self.tracks = alive
        return alive
