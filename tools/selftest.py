# -*- coding: utf-8 -*-
"""自检：用合成手的几何真值验证规则分类器。

    python tools/selftest.py
"""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from vision.gesture import GESTURE_LABEL_CN, analyze, classify, GESTURE_NONE  # noqa: E402
from vision.synthetic import build_landmarks  # noqa: E402

W, H = 1280, 720


def run(label: str, angle_extended: float = 148.0, thumb_ratio: float = 1.45) -> str:
    norm = build_landmarks(label, W, H)
    pts = norm[:, :2] * [W, H]
    geo = analyze(pts, angle_extended, thumb_ratio)
    return classify(geo)


def main() -> int:
    expect = {"PALM": "PALM", "FIST": "FIST", "POINT": "POINT"}
    failed = 0
    for label, want in expect.items():
        got = run(label)
        flag = "OK " if got == want else "FAIL"
        if got != want:
            failed += 1
        print(f"[{flag}] 生成={label:5s} 识别={got:5s}({GESTURE_LABEL_CN.get(got, got)})")

    # 阈值敏感性：确认 140~160 之间都稳定
    print("\n-- 角度阈值扫描 --")
    for angle in (135, 140, 145, 148, 152, 158, 165):
        row = []
        for label in ("PALM", "FIST", "POINT"):
            row.append(f"{label}->{run(label, angle_extended=angle)}")
        print(f"  angle={angle}: " + "  ".join(row))

    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
