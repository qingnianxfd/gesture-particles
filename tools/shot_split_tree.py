# -*- coding: utf-8 -*-
"""分屏构图检查：把圣诞树画到右半舞台，输出一张整屏截图。

只用于看布局，不参与主流程。
"""
from __future__ import annotations

import os
import sys

os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

import numpy as np
import pygame

from core.config import load_config
from particles.christmas import TreeSequence
from render.renderer import Renderer


class _NoRig:
    """主循环里的 EffectsRig 替身：这里只要圣诞树的粒子。"""

    def iter_effects(self):
        return []

    def iter_shockwaves(self):
        return []

    def iter_halos(self):
        return []


def main() -> int:
    cfg = load_config(os.path.join(ROOT, "config.yaml"))
    pygame.init()
    screen = pygame.display.set_mode((int(cfg.get("window.width", 1280)),
                                      int(cfg.get("window.height", 720))))
    renderer = Renderer(screen, cfg)
    sw, sh = renderer.stage_size()
    seq = TreeSequence(cfg)
    seq.start()

    dt = 1.0 / 60.0

    def step(n: int, digit: str = "", fist: bool = False) -> None:
        for _ in range(n):
            seq.update(dt, digit, fist, sw, sh)

    step(2, "3")
    step(80)
    step(2, "2")
    step(80)
    step(2, "1")
    step(80)
    step(2, "", True)
    step(36)          # 白闪结束，树开始长
    step(300)         # 5 秒，树基本长满

    blank = np.zeros((720, 1280, 3), dtype=np.uint8)
    renderer.draw_camera(blank)
    renderer.draw_particles(_NoRig(), seq.effects())
    renderer.draw_rings(_NoRig(), seq.overlays(), seq.waves)
    renderer.compose_glow()

    out = os.path.join(ROOT, "outputs", "split_tree.png")
    os.makedirs(os.path.dirname(out), exist_ok=True)
    pygame.image.save(screen, out)
    print(f"[shot] {out} 舞台 {sw}x{sh} 粒子 {renderer.particle_count}")
    pygame.quit()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
