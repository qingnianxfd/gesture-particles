# -*- coding: utf-8 -*-
"""摄像头采集：低延迟优先，镜像与缩放在这里一次做完。"""
from __future__ import annotations

import threading
import time
from typing import Optional

import cv2
import numpy as np


def _silence_cv_logs() -> None:
    """OpenCV 探测设备时会刷一堆 WARN/ERROR；老版本没有 logging 接口，只能靠环境变量。"""
    try:
        cv2.utils.logging.setLogLevel(cv2.utils.logging.LOG_LEVEL_ERROR)
    except Exception:
        pass


class CameraSource:
    def __init__(self, index: int = 0, width: int = 1280, height: int = 720,
                 mirror: bool = True, backend: str = "auto"):
        self.index = index
        self.width = width
        self.height = height
        self.mirror = mirror
        self.backend = backend
        self.cap: Optional[cv2.VideoCapture] = None
        self._fail_count = 0
        self._fps = 0.0
        self._api = 0
        self._last: Optional[np.ndarray] = None
        # 采集放独立线程：cap.read() 会阻塞到下一帧，放在主循环里会把帧率锁死在摄像头帧率
        self._lock = threading.Lock()
        self._frame: Optional[np.ndarray] = None
        self._thread: Optional[threading.Thread] = None
        self._running = False

    @property
    def label(self) -> str:
        names = {cv2.CAP_DSHOW: "DSHOW", cv2.CAP_MSMF: "MSMF", cv2.CAP_ANY: "ANY"}
        tail = names.get(self._api, "")
        fps = f" {self._fps:.0f}fps" if self._fps >= 1 else ""
        return f"#{self.index}" + (f" · {tail}" if tail else "") + fps

    # ---------- 设备枚举 ----------
    @staticmethod
    def _apis(backend: str) -> list[int]:
        if backend == "dshow":
            return [cv2.CAP_DSHOW]
        if backend == "msmf":
            return [cv2.CAP_MSMF]
        return [cv2.CAP_DSHOW, cv2.CAP_MSMF, cv2.CAP_ANY]

    @classmethod
    def list_available(cls, max_index: int = 5, backend: str = "auto") -> list[int]:
        """挨个探测 0..max_index，返回真正能出画面的编号。"""
        _silence_cv_logs()
        found: list[int] = []
        apis = cls._apis(backend)
        for index in range(max_index + 1):
            for api in apis:
                cap = cv2.VideoCapture(index, api)
                if not cap.isOpened():
                    cap.release()
                    continue
                ok, frame = cap.read()
                cap.release()
                if ok and frame is not None and frame.size:
                    found.append(index)
                    break
        return found

    def open(self, index: int | None = None) -> bool:
        if index is not None and index != self.index:
            self.release()
            self.index = index
        elif self.cap is not None:
            self.release()
        self._last = None

        apis = self._apis(self.backend)
        if self.backend == "auto" and len(apis) > 1:
            # 同一台机器不同后端帧率能差 3 倍（本机 DSHOW 10fps / MSMF 28fps），实测挑最快的。
            # 必须逐个测完就释放，否则第二个后端会因为设备被占用而打不开。
            scored: list[tuple[float, int]] = []
            for api in apis:
                got = self._try_open(api, measure=True)
                if got is None:
                    continue
                cap, fps = got
                scored.append((fps, api))
                cap.release()
            scored.sort(reverse=True)
            for fps, api in scored:
                got = self._try_open(api, measure=False)
                if got is not None:
                    self.cap, self._fps, self._api = got[0], fps, api
                    self._fail_count = 0
                    self._start_thread()
                    self._prime()
                    return True
            return False

        for api in apis:
            got = self._try_open(api, measure=False)
            if got is not None:
                self.cap, self._fps, self._api = got[0], got[1], api
                self._fail_count = 0
                self._start_thread()
                self._prime()
                return True
        return False

    # ---------- 采集线程 ----------
    def _start_thread(self) -> None:
        with self._lock:
            self._frame = None
        self._running = True
        self._thread = threading.Thread(target=self._capture_loop, name="camera", daemon=True)
        self._thread.start()

    def _capture_loop(self) -> None:
        cap = self.cap
        while self._running and cap is not None:
            ok, frame = cap.read()
            if not ok or frame is None:
                time.sleep(0.003)
                continue
            if self.mirror:
                frame = cv2.flip(frame, 1)
            if frame.shape[1] != self.width or frame.shape[0] != self.height:
                frame = cv2.resize(frame, (self.width, self.height), interpolation=cv2.INTER_LINEAR)
            with self._lock:
                self._frame = frame

    def _prime(self, timeout: float = 0.5) -> None:
        """等采集线程吐出第一帧，切换设备时画面不会空一拍。"""
        t0 = time.perf_counter()
        while time.perf_counter() - t0 < timeout:
            with self._lock:
                if self._frame is not None:
                    self._last = self._frame
                    return
            time.sleep(0.005)

    def _try_open(self, api: int, measure: bool = False):
        """打开并确认能出画面；measure=True 时顺便估一下真实帧率。"""
        cap = cv2.VideoCapture(self.index, api)
        if not cap.isOpened():
            cap.release()
            return None
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, self.width)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self.height)
        cap.set(cv2.CAP_PROP_FPS, 60)
        cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)  # 只留最新帧，降延迟

        ok, frame = cap.read()
        if not ok or frame is None:
            cap.release()
            return None
        self.width, self.height = frame.shape[1], frame.shape[0]

        fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
        if measure:
            for _ in range(2):  # 预热，丢掉刚开流那几帧
                cap.read()
            t0 = time.perf_counter()
            got = 0
            while time.perf_counter() - t0 < 0.35 and got < 18:
                if cap.read()[0]:
                    got += 1
            dt = time.perf_counter() - t0
            if dt > 0.02 and got:
                fps = got / dt
        return cap, fps

    def read(self) -> np.ndarray | None:
        """只取采集线程最新的一帧，立刻返回，不阻塞主循环。"""
        if self.cap is None:
            return None
        with self._lock:
            frame = self._frame
        if frame is None:
            self._fail_count += 1
            if self._fail_count > 120:
                return None
            return self._last
        self._fail_count = 0
        self._last = frame
        return frame

    def release(self) -> None:
        self._running = False
        if self._thread is not None:
            self._thread.join(timeout=0.6)
            self._thread = None
        if self.cap is not None:
            self.cap.release()
            self.cap = None
        with self._lock:
            self._frame = None
        self._last = None


class DemoSource:
    """无摄像头演示源：造一块深色舞台背景，配合同步生成的合成手。"""

    def __init__(self, width: int = 1280, height: int = 720):
        self.width = width
        self.height = height
        self._bg = self._make_background()

    def _make_background(self) -> np.ndarray:
        h, w = self.height, self.width
        yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
        cx, cy = w * 0.5, h * 0.55
        radius = np.sqrt((xx - cx) ** 2 + (yy - cy) ** 2) / (0.75 * max(w, h))
        falloff = np.clip(1.0 - radius, 0.0, 1.0) ** 2.2
        base = np.zeros((h, w, 3), np.float32)
        base[..., 0] = 10 + 26 * falloff * 0.35   # B
        base[..., 1] = 12 + 40 * falloff * 0.35   # G
        base[..., 2] = 18 + 58 * falloff * 0.45   # R
        # 细网格，给画面一点科技感
        grid = ((xx.astype(np.int32) % 80 == 0) | (yy.astype(np.int32) % 80 == 0)).astype(np.float32)
        base += (grid * 6.0)[..., None]
        return np.clip(base, 0, 255).astype(np.uint8)

    def read(self) -> np.ndarray:
        return self._bg.copy()

    def release(self) -> None:
        pass
