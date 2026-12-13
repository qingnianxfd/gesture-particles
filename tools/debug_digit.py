# -*- coding: utf-8 -*-
"""检查数字点阵采样是否正确（字体回退成方块时会很明显）。"""
from __future__ import annotations

import os
import sys
from pathlib import Path

os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
os.environ.setdefault("SDL_AUDIODRIVER", "dummy")

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np      # noqa: E402
import pygame           # noqa: E402

from particles.bigdigit import _font, sample_text_points  # noqa: E402


def main() -> int:
    pygame.init()
    font = _font(320)
    print(f"[font] {font}  尺寸 {font.render('3', True, (255, 255, 255)).get_size()}")

    cell = 260
    surf = pygame.Surface((cell * 3, cell))
    surf.fill((0, 0, 0))
    for i, digit in enumerate("321"):
        pts = sample_text_points(digit, 320, 700, seed=7)
        cx = cell * i + cell * 0.5
        cy = cell * 0.5
        px = (cx + pts[:, 0] * 220.0).astype(np.int32)
        py = (cy + pts[:, 1] * 220.0).astype(np.int32)
        for x, y in zip(px.tolist(), py.tolist()):
            if 0 <= x < cell * 3 and 0 <= y < cell:
                surf.set_at((x, y), (255, 235, 190))

    out = ROOT / "outputs" / "christmas" / "debug_digits.png"
    out.parent.mkdir(parents=True, exist_ok=True)
    pygame.image.save(surf, str(out))
    print(f"[ok] {out}")
    pygame.quit()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
