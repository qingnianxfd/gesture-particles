# -*- coding: utf-8 -*-
"""离屏跑一遍圣诞树演出，按关键时刻存图，用来检查效果。

用法：
    python tools/showcase_christmas.py
    python tools/showcase_christmas.py --duration 16 --out outputs/christmas
"""
from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
os.environ.setdefault("SDL_AUDIODRIVER", "dummy")

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np          # noqa: E402
import pygame               # noqa: E402

from core.config import load_config                     # noqa: E402
from particles.christmas import ST_PROMPT, TreeSequence  # noqa: E402
from render.renderer import Renderer                    # noqa: E402


class EmptyRig:
    def iter_effects(self):
        return iter(())

    def iter_shockwaves(self):
        return iter(())

    def iter_halos(self):
        return iter(())


def background(w: int, h: int) -> np.ndarray:
    """深蓝夜空，底部稍亮，方便看清粒子。"""
    yy = np.linspace(0.0, 1.0, h, dtype=np.float32)[:, None]
    base = np.zeros((h, w, 3), dtype=np.float32)
    base[..., 0] = 6 + 10 * (1 - yy)
    base[..., 1] = 8 + 14 * (1 - yy)
    base[..., 2] = 16 + 22 * (1 - yy)
    return base.astype(np.uint8)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=str(ROOT / "config.yaml"))
    ap.add_argument("--out", default=str(ROOT / "outputs" / "christmas"))
    ap.add_argument("--duration", type=float, default=15.0)
    args = ap.parse_args()

    cfg = load_config(args.config)
    w = int(cfg.get("window.width", 1280))
    h = int(cfg.get("window.height", 720))

    pygame.init()
    screen = pygame.display.set_mode((w, h))
    renderer = Renderer(screen, cfg)
    rig = EmptyRig()
    seq = TreeSequence(cfg)
    seq.start()

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    bg = background(w, h)

    dt = 1.0 / 60.0
    t = 0.0
    marks = [1.00, 2.18, 3.36, 3.80, 5.20, 8.20, 11.50]
    saved: list[str] = []
    shot_i = 0

    frames = int(args.duration / dt)
    for _ in range(frames):
        # 状态机自动喂拍：PROMPT 阶段直接给出它要的手势
        if seq.state == ST_PROMPT:
            digit = str(seq.need) if seq.need > 0 else ""
            fist = seq.need == 0
        else:
            digit, fist = "", False
        seq.update(dt, digit, fist, w, h)
        t += dt

        renderer.draw_camera(bg)
        renderer.draw_particles(rig, seq.effects())
        renderer.draw_rings(rig, seq.overlays(), seq.waves)
        renderer.compose_glow()

        if shot_i < len(marks) and t >= marks[shot_i]:
            path = out / f"tree_{shot_i + 1:02d}_t{t:05.2f}.png"
            pygame.image.save(screen, str(path))
            saved.append(str(path))
            print(f"[shot] {path}  粒子 {renderer.particle_count}  状态 {seq.state}")
            shot_i += 1

    if not saved:
        print("[!] 一张也没存，检查 duration 是否太短")
    pygame.quit()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
