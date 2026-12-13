# -*- coding: utf-8 -*-
"""粒子配色表 + 光晕精灵预渲染。

所有精灵都是"预乘颜色"的 RGB 图，绘制时用 BLEND_RGB_ADD 叠加，
天然得到叠加发光的效果，不需要逐粒子算 alpha。
"""
from __future__ import annotations

import numpy as np
import pygame

# 索引即 cidx
PALETTE: list[tuple[int, int, int]] = [
    (110, 215, 255),   # 0 冰青
    (55, 130, 255),    # 1 电蓝
    (170, 105, 255),   # 2 紫罗兰
    (255, 85, 200),    # 3 品红
    (255, 168, 60),    # 4 琥珀
    (255, 232, 175),   # 5 暖白
    (105, 255, 205),   # 6 青绿
    (255, 255, 255),   # 7 纯白
    (255, 120, 85),    # 8 珊瑚
    (150, 200, 255),   # 9 淡蓝
    (255, 72, 64),     # 10 圣诞红
    (74, 224, 128),    # 11 圣诞绿
]

SIZE_BUCKETS = (7, 11, 16, 22, 30, 42, 58, 78)
ALPHA_LEVELS = (0.32, 0.55, 0.78, 1.0)


def _glow_surface(size: int, color: tuple[int, int, int], gain: float = 1.0) -> pygame.Surface:
    """径向衰减的发光点：中心饱和，边缘 0。"""
    axis = np.linspace(-1.0, 1.0, size, dtype=np.float32)
    xx, yy = np.meshgrid(axis, axis)
    dist = np.sqrt(xx * xx + yy * yy)
    falloff = np.clip(1.0 - dist, 0.0, 1.0) ** 2.2
    rgb = np.array(color, dtype=np.float32)[None, None, :] * falloff[..., None] * gain
    arr = np.clip(rgb, 0, 255).astype(np.uint8)

    surf = pygame.Surface((size, size))
    pygame.surfarray.blit_array(surf, np.transpose(arr, (1, 0, 2)))
    return surf


class SpriteBank:
    """(颜色, 尺寸档, 亮度档) → 精灵。启动时一次性生成，运行时只查表。"""

    def __init__(self, scale: float = 1.0):
        self.scale = scale
        self._cache: dict[tuple[int, int, int], pygame.Surface] = {}

    def bucket_index(self, size_px: float) -> int:
        target = max(1.0, size_px)
        best = 0
        for i, s in enumerate(SIZE_BUCKETS):
            if target >= s * 0.8:
                best = i
        return best

    def get(self, cidx: int, bucket: int, alpha_level: int) -> pygame.Surface:
        cidx %= len(PALETTE)
        bucket = max(0, min(len(SIZE_BUCKETS) - 1, bucket))
        alpha_level = max(0, min(len(ALPHA_LEVELS) - 1, alpha_level))
        key = (cidx, bucket, alpha_level)
        sprite = self._cache.get(key)
        if sprite is None:
            size = max(3, int(round(SIZE_BUCKETS[bucket] * self.scale)))
            sprite = _glow_surface(size, PALETTE[cidx], ALPHA_LEVELS[alpha_level])
            self._cache[key] = sprite
        return sprite
