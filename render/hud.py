# -*- coding: utf-8 -*-
"""HUD：FPS / 数字 / 当前手势 / 粒子数 / 操作提示。中文字体优先用微软雅黑。"""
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
        self.font = _load_font(17)
        self.small = _load_font(13)
        self.tiny = _load_font(12)
        self.big = _load_font(26, bold=True)
        # HUD 放在摄像头那一侧，舞台留给动画：236 宽足够，不会压到居中的数字
        self._panel = pygame.Surface((236, 196), pygame.SRCALPHA)
        self._panel.fill((6, 12, 20, 120))
        pygame.draw.rect(self._panel, (70, 130, 170, 70), self._panel.get_rect(), 1, border_radius=8)
        self._surfaces: list[tuple[pygame.Surface, tuple[int, int]]] = []
        self._stamp = -1.0
        self._origin = (20, 18)
        self._flash_text = ""
        self._flash_until = 0.0

    def flash(self, text: str, seconds: float = 1.6) -> None:
        """右下角闪一条提示。没有这个，按键到底生效没有全靠猜。"""
        self._flash_text = text
        self._flash_until = pygame.time.get_ticks() / 1000.0 + float(seconds)

    def _draw_flash(self, screen: pygame.Surface, now: float) -> None:
        if not self._flash_text:
            return
        left = self._flash_until - now
        if left <= 0:
            self._flash_text = ""
            return
        surf = self.font.render(self._flash_text, True, (255, 245, 210))
        pad = 11
        w = surf.get_width() + pad * 2
        h = surf.get_height() + pad
        x = screen.get_width() - w - 24
        y = screen.get_height() - h - 58
        box = pygame.Surface((w, h), pygame.SRCALPHA)
        box.fill((10, 18, 28, min(220, int(80 + 140 * min(1.0, left)))))
        pygame.draw.rect(box, (255, 220, 150, 130), box.get_rect(), 1, border_radius=7)
        screen.blit(box, (x, y))
        screen.blit(surf, (x + pad, y + pad // 2))

    def draw(self, screen: pygame.Surface, info: dict, origin: tuple[int, int] | None = None) -> None:
        now = pygame.time.get_ticks() / 1000.0
        ox, oy = origin if origin else (20, 18)
        self._draw_flash(screen, now)
        if not self.show:
            return
        if now - self._stamp > 0.2 or (ox, oy) != self._origin:
            self._stamp = now
            self._origin = (ox, oy)
            self._surfaces = self._build(info, ox, oy)

        screen.blit(self._panel, (ox, oy))
        for surf, pos in self._surfaces:
            screen.blit(surf, pos)

        # 底部提示拆两行、压小字号：分屏后靠一侧放，一行放不下
        hint = str(info.get("hint") or "")
        hint2 = str(info.get("hint2") or "")
        base_y = screen.get_height() - 12
        if hint2:
            s2 = self.tiny.render(hint2, True, (115, 148, 178))
            screen.blit(s2, (ox, base_y - s2.get_height()))
            base_y -= s2.get_height() + 2
        if hint:
            s1 = self.tiny.render(hint, True, (140, 175, 205))
            screen.blit(s1, (ox, base_y - s1.get_height()))

    def _build(self, info: dict, ox: int = 20, oy: int = 18) -> list[tuple[pygame.Surface, tuple[int, int]]]:
        x, y, pad = ox, oy, 12
        fps = info.get("fps", 0.0)
        gesture = info.get("gesture", "NONE")
        cn = GESTURE_LABEL_CN.get(gesture, gesture)
        particles = info.get("particles", 0)
        backend = info.get("backend", "-")
        forced = info.get("forced")

        color_fps = (120, 255, 200) if fps >= 50 else (255, 200, 90) if fps >= 30 else (255, 110, 110)
        digit = str(info.get("digit") or "-")
        digit_cn = {"-": "未识别", "0": "0 (握拳)"}.get(digit, digit)
        lines = [
            (f"FPS {fps:5.1f}", self.font, color_fps),
            (f"数字 {digit_cn}", self.big if digit not in ("-",) else self.font, (255, 246, 200)),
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
