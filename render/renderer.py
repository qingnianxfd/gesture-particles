# -*- coding: utf-8 -*-
"""画面合成：摄像头 → 发光层 → 骨骼 → HUD。

发光层是持久的：每帧先做一次减法衰减，再叠加新粒子，
这样自然得到拖尾 / 残影，不需要保存历史帧。
"""
from __future__ import annotations

import itertools

import cv2
import numpy as np
import pygame

from particles.effects import Shockwave
from particles.palette import SIZE_BUCKETS, SpriteBank

HAND_CONNECTIONS = [
    (0, 1), (1, 2), (2, 3), (3, 4),
    (0, 5), (5, 6), (6, 7), (7, 8),
    (5, 9), (9, 10), (10, 11), (11, 12),
    (9, 13), (13, 14), (14, 15), (15, 16),
    (13, 17), (17, 18), (18, 19), (19, 20),
    (0, 17),
]

_TIP_IDS = {4, 8, 12, 16, 20}


class GlowSpriteBank:
    """归一化光斑：ring=柔光环，disc=实心辉光。用来给粒子云托底。"""

    BASE = 512

    def __init__(self, kind: str = "ring"):
        self.kind = kind
        self._base: dict[tuple[int, int, int], pygame.Surface] = {}
        self._scaled: dict[tuple[tuple[int, int, int], int], pygame.Surface] = {}

    def _make_base(self, color: tuple[int, int, int]) -> pygame.Surface:
        size = self.BASE
        axis = np.linspace(-1.0, 1.0, size, dtype=np.float32)
        xx, yy = np.meshgrid(axis, axis)
        dist = np.sqrt(xx * xx + yy * yy)
        if self.kind == "ring":
            falloff = np.exp(-((dist - 0.84) ** 2) / (2 * 0.030 ** 2))
        else:
            falloff = np.clip(1.0 - dist, 0.0, 1.0) ** 2.4
        arr = np.array(color, dtype=np.float32)[None, None, :] * falloff[..., None]
        arr = np.clip(arr, 0, 255).astype(np.uint8)
        surf = pygame.Surface((size, size))
        pygame.surfarray.blit_array(surf, np.transpose(arr, (1, 0, 2)))
        return surf

    def get(self, color: tuple[int, int, int], radius: float) -> pygame.Surface:
        diameter = max(16, int(radius * 2.0 / 4) * 4)
        key = (color, diameter)
        surf = self._scaled.get(key)
        if surf is None:
            base = self._base.get(color)
            if base is None:
                base = self._make_base(color)
                self._base[color] = base
            surf = pygame.transform.smoothscale(base, (diameter, diameter))
            if len(self._scaled) > 48:
                self._scaled.clear()
            self._scaled[key] = surf
        return surf


class Renderer:
    def __init__(self, screen: pygame.Surface, cfg):
        self.screen = screen
        self.w, self.h = screen.get_size()

        # 分屏：左边摄像头、右边粒子舞台，两边互不覆盖
        self.split = bool(cfg.get("layout.split", True))
        ratio = float(np.clip(cfg.get("layout.camera_ratio", 0.5), 0.2, 0.8))
        side = str(cfg.get("layout.side", "left")).lower()
        if self.split:
            cam_w = int(self.w * ratio)
            if side == "right":
                self.cam_rect = pygame.Rect(self.w - cam_w, 0, cam_w, self.h)
                self.stage_rect = pygame.Rect(0, 0, self.w - cam_w, self.h)
            else:
                self.cam_rect = pygame.Rect(0, 0, cam_w, self.h)
                self.stage_rect = pygame.Rect(cam_w, 0, self.w - cam_w, self.h)
        else:
            self.cam_rect = pygame.Rect(0, 0, self.w, self.h)
            self.stage_rect = pygame.Rect(0, 0, self.w, self.h)
        self.stage_w, self.stage_h = self.stage_rect.size

        self.glow = pygame.Surface((self.stage_w, self.stage_h)).convert()
        self.rings = pygame.Surface((self.stage_w, self.stage_h)).convert()
        self.skel = pygame.Surface((self.stage_w, self.stage_h)).convert()
        self.bank = SpriteBank(float(cfg.get("fx.scale", 1.0)))
        self.ring_bank = GlowSpriteBank("ring")
        self.glow_bank = GlowSpriteBank("disc")
        self.dim = float(cfg.get("camera.dim", 0.32))
        trail = float(cfg.get("fx.trail", 0.13))
        # 用黑色半透明遮罩做拖尾衰减：整屏 SUB 要 6ms，遮罩只要 0.9ms
        self._fade_surface = pygame.Surface((self.stage_w, self.stage_h)).convert()
        self._fade_surface.fill((0, 0, 0))
        self._fade_surface.set_alpha(int(np.clip(255 * trail * 2.2, 18, 130)))
        self.particle_count = 0
        self._bucket_edges = np.array(SIZE_BUCKETS, dtype=np.float32) * 0.8
        self._sprite_lut: list[tuple | None] = [None] * (len(SIZE_BUCKETS) * 4 * 16)

    def stage_size(self) -> tuple[int, int]:
        """粒子舞台的逻辑尺寸。手势坐标都换算到这个尺寸里。"""
        return self.stage_w, self.stage_h

    def camera_aspect(self) -> float:
        """摄像头窗口的宽高比，主循环据此把画面裁成同比例，保证骨骼不歪。"""
        cw, ch = self.cam_rect.size
        return cw / max(1, ch)

    # ---------- 背景 ----------
    def draw_camera(self, frame_bgr: np.ndarray) -> None:
        self.screen.fill((0, 0, 0))
        rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        if self.dim < 0.999:
            rgb = cv2.convertScaleAbs(rgb, alpha=self.dim, beta=0)
        cw, ch = self.cam_rect.size
        if rgb.shape[1] != cw or rgb.shape[0] != ch:
            rgb = cv2.resize(rgb, (cw, ch), interpolation=cv2.INTER_LINEAR)
        rgb = np.ascontiguousarray(rgb)
        surf = pygame.image.frombuffer(rgb, (cw, ch), "RGB")
        self.screen.blit(surf, self.cam_rect.topleft)
        if self.split:
            x = self.stage_rect.left
            pygame.draw.line(self.screen, (16, 28, 42), (x, 0), (x, self.h), 2)

    # ---------- 粒子 ----------
    def draw_particles(self, rig, extra_effects=()) -> None:
        self.glow.blit(self._fade_surface, (0, 0))
        seq = []
        lut = self._sprite_lut
        bank = self.bank
        for effect in itertools.chain(rig.iter_effects(), extra_effects):
            if isinstance(effect, Shockwave):
                continue
            mask = (effect.age < effect.ttl) & (effect.size > 1.4)
            if not mask.any():
                continue
            pos = effect.pos[mask]
            age = effect.age[mask]
            ttl = effect.ttl[mask]
            size = effect.size[mask]
            cidx = effect.cidx[mask]

            life = np.clip(age / np.maximum(ttl, 1e-3), 0.0, 1.0)
            level = np.where(life < 0.35, 2, np.where(life < 0.7, 1, 0)).astype(np.int32)
            scaled = size * (1.0 - 0.35 * life)
            buckets = np.digitize(scaled, self._bucket_edges).clip(0, len(SIZE_BUCKETS) - 1)
            keys = (cidx.astype(np.int32) * 32 + buckets * 4 + level).tolist()

            for x, y, k in zip(pos[:, 0].tolist(), pos[:, 1].tolist(), keys):
                entry = lut[k]
                if entry is None:
                    color_idx, rest = divmod(k, 32)
                    bucket, lv = divmod(rest, 4)
                    sprite = bank.get(color_idx, bucket, lv)
                    entry = (sprite, sprite.get_width() * 0.5, sprite.get_height() * 0.5)
                    lut[k] = entry
                sprite, half_w, half_h = entry
                seq.append((sprite, (x - half_w, y - half_h), None, pygame.BLEND_RGB_ADD))

        self.particle_count = len(seq)
        if seq:
            self.glow.blits(seq, doreturn=False)

    def draw_rings(self, rig, extra_overlays=(), extra_waves=()) -> None:
        self.rings.fill((0, 0, 0))
        drew = False
        for wave in itertools.chain(rig.iter_shockwaves(), extra_waves):
            alpha = wave.alpha
            if alpha <= 0.01:
                continue
            color = tuple(int(c * alpha) for c in wave.color)
            if max(color) <= 2:
                continue
            pygame.draw.circle(
                self.rings, color,
                (int(wave.center[0]), int(wave.center[1])),
                max(1, int(wave.radius)), wave.width,
            )
            drew = True

        for kind, a, b, color, alpha, _width in itertools.chain(rig.iter_halos(), extra_overlays):
            if alpha <= 0.01:
                continue
            if kind == "line":
                start = (int(a[0]), int(a[1]))
                end = (int(b[0]), int(b[1]))
                for width, gain in ((14, 0.10), (7, 0.24), (3, 0.85)):
                    line_color = tuple(int(v * alpha * gain) for v in color)
                    if max(line_color) <= 2:
                        continue
                    pygame.draw.line(self.rings, line_color, start, end, width)
                drew = True
                continue

            bank = self.ring_bank if kind == "ring" else self.glow_bank
            if b < 6:
                continue
            sprite = bank.get(color, b)
            faded = sprite.copy()
            value = int(255 * min(1.0, alpha))
            faded.fill((value, value, value), special_flags=pygame.BLEND_RGB_MULT)
            self.rings.blit(
                faded,
                (a[0] - faded.get_width() * 0.5, a[1] - faded.get_height() * 0.5),
                special_flags=pygame.BLEND_RGB_ADD,
            )
            if kind == "ring":
                # 叠一根细亮线，避免柔光环看起来发灰
                edge = tuple(int(v * alpha * 0.85) for v in color)
                if max(edge) > 3:
                    pygame.draw.circle(self.rings, edge, (int(a[0]), int(a[1])), max(2, int(b)), 1)
            drew = True

        if drew:
            self.screen.blit(self.rings, self.stage_rect.topleft, special_flags=pygame.BLEND_RGB_ADD)

    # ---------- 骨骼 ----------
    def draw_skeleton(self, tracks) -> None:
        self.skel.fill((0, 0, 0))
        drew = False
        for track in tracks:
            pts = [(int(x), int(y)) for x, y in track.landmarks]
            for a, b in HAND_CONNECTIONS:
                pygame.draw.line(self.skel, (22, 62, 82), pts[a], pts[b], 2)
            for i, p in enumerate(pts):
                radius = 4 if i in _TIP_IDS else 3
                pygame.draw.circle(self.skel, (85, 190, 235), p, radius)
            drew = True
        if drew:
            self.screen.blit(self.skel, self.stage_rect.topleft, special_flags=pygame.BLEND_RGB_ADD)

    # ---------- 收尾 ----------
    def compose_glow(self) -> None:
        self.screen.blit(self.glow, self.stage_rect.topleft, special_flags=pygame.BLEND_RGB_ADD)
