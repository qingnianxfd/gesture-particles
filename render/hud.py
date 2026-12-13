# -*- coding: utf-8 -*-
"""HUD：FPS / 当前手势 / 粒子数 / 操作提示。中文字体优先用微软雅黑。"""
from __future__ import annotations

from pathlib import Path

import pygame

from vision.gesture import GESTURE_LABEL_CN

_FONT_CANDIDATES = (
    "C:/Windows/Fonts/msyh.ttc",
    "C:/Windows/Fonts/msyhbd.ttc",
    "C:/Windows/Fonts/simhei.ttf",
    "/System/Library/Fonts/PingFang.ttc",
    "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
)


def _load_font(size: int, bold: bool = False) -> pygame.font.Font:
    for path in _FONT_CANDIDATES:
        if Path(path).exists():
            try:
                font = pygame.font.Font(path, size)
                if bold:
                    font.set_bold(True)
                return font
            except Exception:
                continue
    return pygame.font.SysFont("microsoftyahei,simhei,arial", size, bold=bold)


class Hud:
    def __init__(self, cfg):
        self.show = bool(cfg.get("debug.show_hud", True))
        self.font = _load_font(19)
        self.small = _load_font(15)
        self.big = _load_font(30, bold=True)
        self._panel = pygame.Surface((380, 182), pygame.SRCALPHA)
        self._panel.fill((6, 12, 20, 150))
        pygame.draw.rect(self._panel, (70, 130, 170, 90), self._panel.get_rect(), 1, border_radius=8)
        self._surfaces: list[tuple[pygame.Surface, tuple[int, int]]] = []
        self._stamp = -1.0

    def draw(self, screen: pygame.Surface, info: dict) -> None:
        if not self.show:
            return
        now = pygame.time.get_ticks() / 1000.0
        if now - self._stamp > 0.2:
            self._stamp = now
            self._surfaces = self._build(info)

        x, y = 20, 18
        screen.blit(self._panel, (x, y))
        for surf, pos in self._surfaces:
            screen.blit(surf, pos)

        hint = "1 握拳  2 张手  3 指向  4 圣诞树  0 自动  C 摄像头  D 骨骼  H 面板  S 截图  F 全屏  ESC 退出"
        hint_surf = self.small.render(hint, True, (130, 165, 195))
        screen.blit(hint_surf, (20, screen.get_height() - hint_surf.get_height() - 14))

    def _build(self, info: dict) -> list[tuple[pygame.Surface, tuple[int, int]]]:
        x, y, pad = 20, 18, 12
        fps = info.get("fps", 0.0)
        gesture = info.get("gesture", "NONE")
        cn = GESTURE_LABEL_CN.get(gesture, gesture)
        particles = info.get("particles", 0)
        backend = info.get("backend", "-")
        forced = info.get("forced")

        color_fps = (120, 255, 200) if fps >= 50 else (255, 200, 90) if fps >= 30 else (255, 110, 110)
        lines = [
            (f"FPS {fps:5.1f}", self.font, color_fps),
            (f"手势 {cn}" + ("  (强制)" if forced else ""), self.font, (215, 240, 255)),
            (f"粒子 {particles}", self.small, (150, 190, 225)),
            (f"识别 {backend}", self.small, (150, 190, 225)),
            (f"摄像头 {info.get('camera', '-')}", self.small, (150, 190, 225)),
            (f"圣诞 {info.get('christmas', '按 4 开始')}", self.small, (255, 205, 145)),
        ]
        out = []
        ty = y + pad
        for text, font, color in lines:
            surf = font.render(text, True, color)
            out.append((surf, (x + pad, ty)))
            ty += surf.get_height() + 3
        return out
