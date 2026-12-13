# -*- coding: utf-8 -*-
"""把字符渲染成点阵坐标，供粒子沿笔画飞入组成数字。

思路：用字体渲染一张图 → 取笔画像素 → 随机采样 N 个点 → 归一化。
粒子只认这些目标点，不需要手写数字的笔画路径。
"""
from __future__ import annotations

import numpy as np
import pygame

_FONT_CACHE: dict[tuple[str, int], pygame.font.Font] = {}

# SysFont 在部分机器上会静默回退成"豆腐块"，数字就变成方块。
# 直接按文件加载粗体，找不到再退回 SysFont。
_FONT_FILES = (
    "C:/Windows/Fonts/impact.ttf",
    "C:/Windows/Fonts/ariblk.ttf",
    "C:/Windows/Fonts/arialbd.ttf",
    "C:/Windows/Fonts/msyhbd.ttc",
    "C:/Windows/Fonts/simhei.ttf",
    "/System/Library/Fonts/Supplemental/Impact.ttf",
)


def _font(size: int) -> pygame.font.Font:
    key = ("digit", size)
    font = _FONT_CACHE.get(key)
    if font is None:
        if not pygame.font.get_init():
            pygame.font.init()
        font = None
        for path in _FONT_FILES:
            try:
                font = pygame.font.Font(path, size)
                break
            except Exception:
                continue
        if font is None:
            names = "impact,arialblack,arial,microsoftyaheiui,simhei"
            try:
                font = pygame.font.SysFont(names, size, bold=True)
            except Exception:
                font = pygame.font.Font(None, size)
        _FONT_CACHE[key] = font
    return font


def sample_text_points(text: str, size: int = 320, n: int = 720,
                       seed: int = 0, threshold: int = 110) -> np.ndarray:
    """返回 (n,2) 归一化坐标，范围约 [-0.5,0.5]，原点在字形中心。"""
    font = _font(size)
    surf = font.render(text, True, (255, 255, 255))
    if surf.get_width() < 2 or surf.get_height() < 2:
        return np.zeros((n, 2), dtype=np.float32)

    # 取 alpha 通道。直接读 RGB 会踩坑：带 alpha 的表面背景 RGB 通常是 255，
    # 整块都被当成"笔画"，数字就糊成方块。
    try:
        mask = pygame.surfarray.array_alpha(surf).astype(np.float32)
    except Exception:
        flat = font.render(text, True, (255, 255, 255), (0, 0, 0))
        mask = pygame.surfarray.array3d(flat).astype(np.float32).mean(axis=2)

    xs, ys = np.nonzero(mask > threshold)
    if len(xs) == 0:
        return np.zeros((n, 2), dtype=np.float32)

    rng = np.random.default_rng(seed)
    pick = rng.integers(0, len(xs), n)
    pts = np.stack([xs[pick], ys[pick]], axis=1).astype(np.float32)

    w = float(surf.get_width())
    h = float(surf.get_height())
    # 关键：x/y 用同一个尺度归一化，否则竖长的数字会被压成方块
    span = max(w, h, 1.0)
    pts[:, 0] = (pts[:, 0] - w * 0.5) / span
    pts[:, 1] = (pts[:, 1] - h * 0.5) / span
    return pts
