# -*- coding: utf-8 -*-
"""配置加载：yaml + 默认值深合并 + 点号取值。"""
from __future__ import annotations

import copy
from pathlib import Path
from typing import Any

import yaml

DEFAULTS: dict[str, Any] = {
    "window": {
        "width": 1280,
        "height": 720,
        "fps": 60,
        "vsync": True,
        "title": "手势粒子 · Gesture Particles",
    },
    "layout": {
        "split": True,        # 左摄像头 / 右粒子舞台，互不重叠
        "camera_ratio": 0.5,
        "side": "left",
    },
    "camera": {
        "index": "auto",
        "width": 1280,
        "height": 720,
        "mirror": True,
        "dim": 0.32,
        "backend": "auto",
    },
    "vision": {
        "backend": "auto",
        "model": "assets/models/hand_pose.pt",
        "device": "auto",
        "imgsz": 384,
        "conf": 0.35,
        "max_hands": 2,
        "detect_every": 2,
        "smooth": 0.55,
        "smooth_pose": 0.25,
        "smooth_shape": 0.62,
        "lost_grace": 0.45,
    },
    "gesture": {
        "hold_frames": 4,
        "angle_extended": 148.0,
        "thumb_min_ratio": 1.45,
        "thumb_open": 0.95,
    },
    "fx": {
        "classic": False,   # 是否启用经典三特效（漩涡/光环/光束）；默认只留圣诞树
        "scale": 1.0,
        "quality": 1.0,
        "trail": 0.13,
    },
    "christmas": {
        "duration": 12.0,
        "autostart": True,  # 启动即进入 3-2-1 倒数，等第一个手势
    },
    "debug": {
        "show_skeleton": True,
        "show_hud": True,
    },
}


def _deep_merge(base: dict, override: dict) -> dict:
    out = copy.deepcopy(base)
    for key, value in (override or {}).items():
        if isinstance(value, dict) and isinstance(out.get(key), dict):
            out[key] = _deep_merge(out[key], value)
        else:
            out[key] = value
    return out


class Config:
    """薄封装，支持 cfg.get("vision.backend", "auto") 这种点号路径。"""

    def __init__(self, data: dict, path: Path | None = None):
        self.data = data
        self.path = path
        self.root = path.parent if path else Path.cwd()

    def get(self, dotted: str, default: Any = None) -> Any:
        node: Any = self.data
        for part in dotted.split("."):
            if not isinstance(node, dict) or part not in node:
                return default
            node = node[part]
        return node

    def __getitem__(self, key: str) -> Any:
        return self.data[key]

    def resolve(self, relative: str) -> Path:
        """把配置里的相对路径解析成相对项目根目录的绝对路径。"""
        p = Path(relative)
        return p if p.is_absolute() else (self.root / p)


def load_config(path: str | Path | None) -> Config:
    cfg_path = Path(path).expanduser().resolve() if path else None
    data: dict = {}
    if cfg_path and cfg_path.exists():
        with open(cfg_path, "r", encoding="utf-8") as fh:
            data = yaml.safe_load(fh) or {}
    merged = _deep_merge(DEFAULTS, data)
    return Config(merged, cfg_path)
