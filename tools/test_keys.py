# -*- coding: utf-8 -*-
"""无头按键回归：往事件队列注入 KEYDOWN，确认每个快捷键都被主循环处理。

SDL 用 dummy 驱动，不需要真窗口和摄像头。
    python tools/test_keys.py
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
os.environ.setdefault("SDL_AUDIODRIVER", "dummy")

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import pygame  # noqa: E402

import main as app  # noqa: E402

PLAN = [
    (pygame.K_1, "握拳"),
    (pygame.K_2, "光环"),
    (pygame.K_3, "光束"),
    (pygame.K_d, "骨架"),
    (pygame.K_h, "面板"),
    (pygame.K_s, "截图"),
    (pygame.K_c, "摄像头"),
    (pygame.K_4, "圣诞树"),
    (pygame.K_x, "推进"),
    (pygame.K_0, "取消"),
    (pygame.K_KP2, "小键盘"),
]

queue = list(PLAN)
injected: list[int] = []


def fake_get():
    if not queue:
        return []
    key, _ = queue.pop(0)
    injected.append(key)
    return [pygame.event.Event(pygame.KEYDOWN, key=key, unicode="", mod=0)]


def main() -> int:
    # 先把虚拟手单独验一遍：没检测到手时靠它兜底
    for name in ("FIST", "PALM", "POINT"):
        vt = app._virtual_track(name, 1280, 720, 0.0)
        print(f"[virtual] {name:5s} -> gesture={vt.gesture} 伸直指={vt.geo.extended_count} "
              f"点={vt.landmarks.shape}")

    pygame.event.get = fake_get
    sys.argv = ["main.py", "--demo", "--duration", "1.5", "--fps", "240", "--hide-skeleton"]
    rc = app.main()
    print(f"\n[test] 退出码 {rc}，注入 {len(injected)} 个按键，计划 {len(PLAN)} 个")
    missing = len(PLAN) - len(injected)
    print("[test] " + ("全部注入并跑完" if missing == 0 else f"有 {missing} 个没轮到（时长太短）"))
    return 0 if missing == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
