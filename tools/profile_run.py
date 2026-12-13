# -*- coding: utf-8 -*-
"""性能分析：python tools/profile_run.py FIST 4

用 SDL dummy 驱动跑演示，统计各函数耗时。
"""
from __future__ import annotations

import cProfile
import pstats
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import os  # noqa: E402
os.environ.setdefault("SDL_VIDEODRIVER", "dummy")

import main as app  # noqa: E402


def run(gesture: str = "FIST", seconds: float = 4.0) -> None:
    sys.argv = ["main.py", "--demo", "--gesture", gesture, "--duration", str(seconds), "--fps", "240"]
    profiler = cProfile.Profile()
    profiler.enable()
    app.main()
    profiler.disable()
    stats = pstats.Stats(profiler).sort_stats("tottime")
    stats.print_stats(14)


if __name__ == "__main__":
    g = sys.argv[1] if len(sys.argv) > 1 else "FIST"
    s = float(sys.argv[2]) if len(sys.argv) > 2 else 4.0
    run(g, s)
