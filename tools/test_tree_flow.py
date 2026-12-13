# -*- coding: utf-8 -*-
"""无头验证：手势 3 → 2 → 1 → 握拳 能否走完整个圣诞树演出。

不依赖摄像头、不依赖 yolo，直接驱动 TreeSequence 的状态机，
确认每一步的等待/展示/爆发/长树都对得上。
"""
from __future__ import annotations

import os
import sys

os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np

from particles.christmas import (
    ST_BURST, ST_PROMPT, ST_SHOW, ST_TREE, TreeSequence,
)

W, H = 1280.0, 720.0
DT = 1.0 / 60.0


def step(seq: TreeSequence, frames: int, digit: str = "", fist: bool = False) -> None:
    for _ in range(frames):
        seq.update(DT, digit, fist, W, H)


def main() -> int:
    seq = TreeSequence()
    seq.start()
    assert seq.state == ST_PROMPT and seq.need == 3, (seq.state, seq.need)

    # 空等 0.5s，确认不会自己跳过去
    step(seq, 30)
    assert seq.state == ST_PROMPT and seq.need == 3, (seq.state, seq.need)

    for need in (3, 2, 1):
        # 先比个错的手势，不该被骗
        step(seq, 1, digit=str(need % 3 + 1))
        assert seq.need == need and seq.state == ST_PROMPT, ("误触发", need, seq.state)

        step(seq, 1, digit=str(need))
        assert seq.state == ST_SHOW, ("没进展示", need, seq.state)
        step(seq, int(seq.SHOW_TIME / DT) + 6)
        assert (seq.need, seq.state) == (need - 1, ST_PROMPT), (seq.need, seq.state)
        print(f"[flow] 比 {need} → 数字 {need} OK")

    # 握拳 → 白闪 → 长树
    step(seq, 1, fist=True)
    assert seq.state == ST_BURST, seq.state
    step(seq, int(seq.BURST_TIME / DT) + 6)
    assert seq.state == ST_TREE, seq.state
    assert seq.tree.active, "树没点燃"
    alive = int(np.count_nonzero(seq.tree.age < seq.tree.ttl))
    print(f"[flow] 握拳 → 白闪 → 圣诞树 OK，活粒子 {alive}/{seq.tree.cap}")

    # 树展示完自动回到倒数，方便连着再演一遍
    step(seq, int((seq.tree_total + 0.6) / DT))
    assert seq.state == ST_PROMPT and seq.need == 3, ("没回到倒数", seq.state, seq.need)
    print("[flow] 12s 后自动回到「比 3」 OK")

    print("[test] 圣诞树演出链全部通过")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
