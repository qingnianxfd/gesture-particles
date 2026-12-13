# -*- coding: utf-8 -*-
"""圣诞树演出：3-2-1 粒子倒数 → 握拳 → 粒子聚成圣诞树。

三段结构：
    CountdownFX   数字由粒子从四周飞入组成，停一下再炸开
    ChristmasTree 锥形树体 + 螺旋彩灯 + 树顶星 + 全屏飘雪，绕轴 3D 旋转
    TreeSequence  状态机：比 3 → 比 2 → 比 1 → 握拳 → 长树

坐标全部跟随窗口尺寸，换分辨率不用改参数。
"""
from __future__ import annotations

import numpy as np

from .bigdigit import sample_text_points
from .effects import TAU, BaseEffect, Shockwave

# 状态
ST_IDLE = 0
ST_PROMPT = 1      # 等手势
ST_SHOW = 2        # 数字正在展示
ST_BURST = 3       # 爆发白闪
ST_TREE = 4        # 圣诞树


def _ease_out(p: np.ndarray | float):
    return 1.0 - (1.0 - p) ** 3


class CountdownFX(BaseEffect):
    """粒子数字：从屏幕外飞入 → 组成字形 → 停留 → 向四周炸开。"""

    capacity = 1350
    GROW = 0.40
    HOLD = 0.95
    OUT = 0.55

    def __init__(self, seed: int = 0):
        super().__init__(self.capacity, seed)
        self.tgt = np.zeros((self.cap, 2), dtype=np.float32)
        self.start = np.zeros((self.cap, 2), dtype=np.float32)
        self.phase = np.zeros(self.cap, dtype=np.float32)
        self.spin = np.zeros(self.cap, dtype=np.float32)
        self.speed = np.zeros(self.cap, dtype=np.float32)
        self.duration = self.GROW + self.HOLD + self.OUT
        self.t = 0.0
        self.playing = False

    def play(self, text: str, center, pixel_size: float, accent: int = 4) -> None:
        r = self.rng
        n = self.cap
        pts = sample_text_points(text, 320, n, seed=int(r.integers(0, 99999)))
        self.tgt[:] = np.asarray(center, dtype=np.float32)[None, :] + pts * float(pixel_size)

        # 起点：屏幕外一圈，飞进来才有"汇聚"感
        ang = r.uniform(0, TAU, n).astype(np.float32)
        rad = r.uniform(0.65, 1.35, n).astype(np.float32)
        self.start[:, 0] = center[0] + np.cos(ang) * rad * 1100.0
        self.start[:, 1] = center[1] + np.sin(ang) * rad * 760.0

        self.phase[:] = r.uniform(0, TAU, n)
        self.spin[:] = r.uniform(-1.0, 1.0, n)
        self.speed[:] = r.uniform(180.0, 420.0, n)

        main = r.random(n)
        self.cidx[:] = np.where(main < 0.52, 5, np.where(main < 0.84, accent, 7))
        self.size[:] = r.uniform(5.0, 10.5, n)
        self.age[:] = 0.0
        self.ttl[:] = self.duration
        self.t = 0.0
        self.playing = True

    def update(self, dt: float) -> None:
        if not self.playing:
            return
        self.t += dt
        n = self.cap
        tt = self.t

        grow = np.clip(tt / self.GROW, 0.0, 1.0)
        ease = _ease_out(grow).astype(np.float32)

        # 停稳后的呼吸抖动
        wobble = (np.sin(tt * 9.0 + self.phase) * 2.2).astype(np.float32)
        self.pos[:, 0] = self.start[:, 0] + (self.tgt[:, 0] - self.start[:, 0]) * ease + wobble
        self.pos[:, 1] = self.start[:, 1] + (self.tgt[:, 1] - self.start[:, 1]) * ease \
            + np.cos(tt * 8.0 + self.phase) * 2.2

        out_t = tt - (self.GROW + self.HOLD)
        if out_t > 0:
            k = float(out_t) * float(out_t) * 0.5
            ang = self.phase + tt * 0.6
            self.pos[:, 0] += np.cos(ang) * self.speed * k * dt * 6.0
            self.pos[:, 1] += (np.sin(ang) * self.speed * k - 90.0 * out_t) * dt * 2.4

        self.age[:] = tt
        if tt >= self.duration:
            self.playing = False
            self.ttl[:] = 0.0


class ChristmasTreeFX(BaseEffect):
    """锥形粒子圣诞树。绕轴旋转靠对每颗粒子算 sin/cos，天然有前后景深。"""

    capacity = 3900
    K_BODY = 0
    K_LIGHT = 1
    K_SNOW = 2
    K_STAR = 3

    def __init__(self, seed: int = 0):
        super().__init__(self.capacity, seed)
        self.kind = np.zeros(self.cap, dtype=np.int8)
        self.lr = np.zeros(self.cap, dtype=np.float32)     # 局部半径
        self.la = np.zeros(self.cap, dtype=np.float32)     # 局部角度
        self.lh = np.zeros(self.cap, dtype=np.float32)     # 高度 0..H
        self.delay = np.zeros(self.cap, dtype=np.float32)  # 生长延迟
        self.base_size = np.zeros(self.cap, dtype=np.float32)
        self.phase = np.zeros(self.cap, dtype=np.float32)
        self.snow_sway = np.zeros(self.cap, dtype=np.float32)
        self.center = np.array([640.0, 700.0], dtype=np.float32)
        self.height = 500.0
        self.grow_time = 0.9
        self.spin_speed = 0.5
        self.live = 0.0
        self.active = False
        self._fade = 0.0

    # ---------- 布点 ----------
    def ignite(self, center, height: float, view_w: float = 1280.0,
               view_h: float = 720.0) -> None:
        r = self.rng
        cx, cy = float(center[0]), float(center[1])
        H = float(height)
        R = H * 0.33
        self.center[:] = (cx, cy)
        self.height = H
        self.live = 0.0
        self.active = True
        self._fade = 0.0
        self.ttl[:] = 1e6      # 先整体复活，上一轮 scatter() 压短的 ttl 必须清掉

        cursor = 0
        # --- 树体 ---
        n_body = 2300
        u = (r.random(n_body) ** 0.90).astype(np.float32)
        r_max = (R * (1.0 - u) ** 0.95).astype(np.float32)
        idx = np.arange(cursor, cursor + n_body)
        self.kind[idx] = self.K_BODY
        self.lh[idx] = u * H
        self.lr[idx] = r_max * r.uniform(0.80, 1.0, n_body).astype(np.float32)
        spiral = r.random(n_body) < 0.28
        la = r.uniform(0, TAU, n_body).astype(np.float32)
        la[spiral] = (u[spiral] * 7.0 * TAU).astype(np.float32)
        self.la[idx] = la
        self.delay[idx] = (0.80 * (1.0 - u) + r.uniform(0.0, 0.10, n_body)).astype(np.float32)
        self.base_size[idx] = r.uniform(3.0, 5.6, n_body).astype(np.float32)
        self.phase[idx] = r.uniform(0, TAU, n_body).astype(np.float32)
        body_c = r.random(n_body)
        self.cidx[idx] = np.where(body_c < 0.62, 11, np.where(body_c < 0.85, 6, 1))
        cursor += n_body

        # --- 螺旋彩灯 ---
        n_light = 190
        idx = np.arange(cursor, cursor + n_light)
        lu = np.linspace(0.04, 0.965, n_light).astype(np.float32)
        self.kind[idx] = self.K_LIGHT
        self.lh[idx] = lu * H
        self.lr[idx] = (R * (1.0 - lu) * 1.02).astype(np.float32)
        self.la[idx] = (lu * 7.0 * TAU).astype(np.float32)
        self.delay[idx] = (0.80 * (1.0 - lu) + 0.10).astype(np.float32)
        self.base_size[idx] = r.uniform(7.0, 11.5, n_light).astype(np.float32)
        self.phase[idx] = r.uniform(0, TAU, n_light).astype(np.float32)
        light_pick = r.integers(0, 4, n_light)
        self.cidx[idx] = np.array([10, 4, 0, 7], dtype=np.int16)[light_pick]
        cursor += n_light

        # --- 雪 ---
        n_snow = 820
        idx = np.arange(cursor, cursor + n_snow)
        self.kind[idx] = self.K_SNOW
        self.pos[idx, 0] = r.uniform(0, view_w, n_snow).astype(np.float32)
        self.pos[idx, 1] = r.uniform(-view_h * 0.6, view_h, n_snow).astype(np.float32)
        self.vel[idx, 0] = r.uniform(-14, 14, n_snow).astype(np.float32)
        self.vel[idx, 1] = r.uniform(26, 78, n_snow).astype(np.float32)
        self.base_size[idx] = r.uniform(2.0, 4.6, n_snow).astype(np.float32)
        self.size[idx] = self.base_size[idx]
        self.snow_sway[idx] = r.uniform(0, TAU, n_snow).astype(np.float32)
        self.phase[idx] = self.snow_sway[idx]
        self.cidx[idx] = np.where(r.random(n_snow) < 0.75, 9, 7)
        self.age[idx] = 0.0
        self.ttl[idx] = 1e6
        cursor += n_snow

        # --- 树顶星 ---
        n_star = 46
        idx = np.arange(cursor, cursor + n_star)
        self.kind[idx] = self.K_STAR
        self.lh[idx] = H
        self.lr[idx] = r.uniform(0.0, 1.0, n_star) ** 0.6 * H * 0.045
        self.la[idx] = r.uniform(0, TAU, n_star).astype(np.float32)
        self.delay[idx] = 0.86
        self.base_size[idx] = r.uniform(5.0, 11.0, n_star).astype(np.float32)
        self.phase[idx] = r.uniform(0, TAU, n_star).astype(np.float32)
        self.cidx[idx] = np.where(r.random(n_star) < 0.5, 5, 7)
        cursor += n_star

        for i in range(cursor, self.cap):
            self.kind[i] = self.K_BODY
            self.lh[i] = 0.0
            self.lr[i] = 0.0
            self.la[i] = 0.0
            self.delay[i] = 0.0
            self.base_size[i] = 0.0
            self.age[i] = 0.0
            self.ttl[i] = 0.0     # 空槽不参与渲染

    def release(self) -> None:
        self._fade = 0.0

    def scatter(self) -> None:
        """立刻收尾：给一个短 ttl，让粒子自然熄灭。"""
        self.active = False
        self.ttl = np.minimum(self.ttl, self.age + 0.7)

    # ---------- 更新 ----------
    def update(self, dt: float, view_w: float = 1280.0, view_h: float = 720.0) -> None:
        if not self.active:
            self.age += dt
            return
        self.live += dt
        t = self.live
        cx, cy = float(self.center[0]), float(self.center[1])
        H = self.height
        spin = t * self.spin_speed

        body = self.kind != self.K_SNOW
        if body.any():
            idx = np.flatnonzero(body)
            grow = np.clip((t - self.delay[idx]) / self.grow_time, 0.0, 1.0)
            ease = (1.0 - (1.0 - grow) ** 3).astype(np.float32)

            angle = self.la[idx] + spin
            depth = np.cos(angle)                      # 1=靠近观众 -1=背面
            radius = self.lr[idx] * ease * (0.86 + 0.14 * depth)
            breathe = np.sin(t * 0.85 + self.lh[idx] * 0.01) * 1.6

            self.pos[idx, 0] = cx + np.sin(angle) * radius
            self.pos[idx, 1] = cy - self.lh[idx] * ease + breathe
            self.age[idx] = t

            near = 0.58 + 0.42 * (depth * 0.5 + 0.5)
            size = self.base_size[idx] * near
            lights = self.kind[idx] == self.K_LIGHT
            if lights.any():
                flick = 0.72 + 0.42 * np.sin(t * 3.4 + self.phase[idx])
                size = np.where(lights, size * flick, size)
            stars = self.kind[idx] == self.K_STAR
            if stars.any():
                pulse = 1.0 + 0.55 * np.sin(t * 4.6 + self.phase[idx])
                size = np.where(stars, self.base_size[idx] * pulse, size)
            self.size[idx] = size.astype(np.float32)

        snow = self.kind == self.K_SNOW
        if snow.any():
            idx = np.flatnonzero(snow)
            self.pos[idx, 1] += self.vel[idx, 1] * dt
            self.pos[idx, 0] += (self.vel[idx, 0]
                                 + np.sin(t * 1.3 + self.snow_sway[idx]) * 18.0) * dt
            below = self.pos[idx, 1] > view_h + 30
            if below.any():
                reset = idx[below]
                self.pos[reset, 1] = -30.0
                self.pos[reset, 0] = self.rng.uniform(0, view_w, len(reset)).astype(np.float32)
            off = self.pos[idx, 0] < -40
            if off.any():
                self.pos[idx[off], 0] += view_w + 80
            off = self.pos[idx, 0] > view_w + 40
            if off.any():
                self.pos[idx[off], 0] -= view_w + 80
            self.age[idx] = t
            self.size[idx] = self.base_size[idx]

    # ---------- 附加图形 ----------
    def overlays(self) -> list[tuple]:
        if not self.active or self.live < 0.55:
            return []
        out: list[tuple] = []
        t = self.live
        cx, cy = float(self.center[0]), float(self.center[1])
        H = self.height

        star_p = 0.65 + 0.35 * np.sin(t * 4.2)
        tip = np.array([cx, cy - H], dtype=np.float32)
        out.append(("disc", tip, H * 0.045, (255, 246, 210), 0.85 * star_p, 0))
        for ang in (0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0):
            a = ang * np.pi / 4.0
            d = np.array([np.cos(a), np.sin(a)], dtype=np.float32)
            length = H * (0.105 if ang % 2 == 0 else 0.055)
            out.append(("line", tip - d * length, tip + d * length,
                        (255, 238, 180), (0.80 if ang % 2 == 0 else 0.45) * star_p, 0))
        # 树底地面光
        out.append(("disc", np.array([cx, cy + H * 0.012], dtype=np.float32),
                    H * 0.30, (40, 90, 70), 0.10, 0))
        return out


class TreeSequence:
    """3-2-1 倒数 → 握拳 → 圣诞树 的状态机。"""

    PROMPT_TIMEOUT = 4.5
    SHOW_TIME = 1.20
    BURST_TIME = 0.42
    TREE_TIME = 12.0

    def __init__(self, cfg=None):
        self.countdown = CountdownFX(seed=77)
        self.tree = ChristmasTreeFX(seed=1234)
        self.waves: list[Shockwave] = []
        self.state = ST_IDLE
        self.need = 3
        self.timer = 0.0
        self.last_digit = ""
        self.tree_total = self.TREE_TIME
        self._clock = 0.0
        self._vw = 1280.0
        self._vh = 720.0
        if cfg is not None:
            self.tree_total = float(cfg.get("christmas.duration", self.TREE_TIME))

    # ---------- 控制 ----------
    @property
    def active(self) -> bool:
        return self.state != ST_IDLE

    def start(self) -> None:
        self.state = ST_PROMPT
        self.need = 3
        self.timer = 0.0
        self.countdown.playing = False
        self.countdown.ttl[:] = 0.0
        self.tree.scatter()
        self.waves.clear()

    def cancel(self) -> None:
        self.state = ST_IDLE
        self.timer = 0.0
        self.countdown.playing = False
        self.countdown.ttl[:] = 0.0
        self.tree.scatter()
        self.waves.clear()

    def skip(self, view_w: float, view_h: float) -> None:
        """手动推进一格：手势认不出来时也能把演出走完。"""
        if self.state == ST_PROMPT:
            if self.need > 0:
                self._play_digit(self.need, view_w, view_h)
                self.state = ST_SHOW
            else:
                self._burst(view_w, view_h)
            self.timer = 0.0
        elif self.state == ST_SHOW:
            self.need -= 1
            self.state = ST_PROMPT
            self.timer = 0.0

    def _play_digit(self, digit: int, view_w: float, view_h: float) -> None:
        size = min(view_h * 0.62, 460.0)
        self.countdown.play(str(digit), (view_w * 0.5, view_h * 0.40), size, accent=4)
        self.waves.append(Shockwave(
            np.array([view_w * 0.5, view_h * 0.40], dtype=np.float32),
            20.0, 900.0, 2, 0.45, (255, 220, 150),
        ))

    def _burst(self, view_w: float, view_h: float) -> None:
        """握拳瞬间：只放白光和冲击环，数字炸开，树等闪光过了再长。"""
        self.state = ST_BURST
        self.timer = 0.0
        # 注意：不能只把 playing 设 False——update 会直接 return，age 不再增长，
        # age < ttl 永远成立，数字会永久留在画面上。必须同时清 ttl。
        self.countdown.playing = False
        self.countdown.ttl[:] = 0.0
        self.waves.append(Shockwave(
            np.array([view_w * 0.5, view_h * 0.92], dtype=np.float32),
            30.0, 1500.0, 3, 0.8, (190, 255, 220),
        ))
        self.waves.append(Shockwave(
            np.array([view_w * 0.5, view_h * 0.92], dtype=np.float32),
            10.0, 820.0, 2, 1.0, (255, 240, 200),
        ))

    # ---------- 每帧 ----------
    def update(self, dt: float, digit: str, is_fist: bool,
               view_w: float, view_h: float) -> None:
        self._clock += dt
        self._vw, self._vh = float(view_w), float(view_h)
        for wave in self.waves:
            wave.update(dt)
        self.waves = [w for w in self.waves if not w.dead]
        self.countdown.update(dt)
        self.tree.update(dt, view_w, view_h)

        if self.state == ST_IDLE:
            return

        self.timer += dt

        if self.state == ST_PROMPT:
            if self.need > 0:
                matched = digit == str(self.need)
            else:
                matched = is_fist
            if matched:
                if self.need > 0:
                    self._play_digit(self.need, view_w, view_h)
                    self.state = ST_SHOW
                else:
                    self._burst(view_w, view_h)
                self.timer = 0.0
                return
            if self.timer >= self.PROMPT_TIMEOUT:
                # 手势一直没识别到，自动往下走，避免卡死
                if self.need > 0:
                    self._play_digit(self.need, view_w, view_h)
                    self.state = ST_SHOW
                else:
                    self._burst(view_w, view_h)
                self.timer = 0.0

        elif self.state == ST_SHOW:
            if self.timer >= self.SHOW_TIME:
                self.need -= 1
                self.state = ST_PROMPT
                self.timer = 0.0

        elif self.state == ST_BURST:
            if self.timer >= self.BURST_TIME:
                self.tree.ignite((view_w * 0.5, view_h * 0.955), min(view_h * 0.80, 620.0),
                                 view_w, view_h)
                self.state = ST_TREE
                self.timer = 0.0

        elif self.state == ST_TREE:
            if self.timer >= self.tree_total:
                self.cancel()

    # ---------- 给渲染层 ----------
    def effects(self) -> list:
        out = []
        if self.countdown.playing or self.countdown.age[0] < self.countdown.ttl[0]:
            out.append(self.countdown)
        if self.tree.active or self.tree.age[0] < self.tree.ttl[0]:
            out.append(self.tree)
        return out

    def overlays(self) -> list[tuple]:
        out: list[tuple] = list(self.tree.overlays())
        # 等手势时给一个呼吸的引导环，不然数字消失后画面全黑，不知道要做什么
        if self.state == ST_PROMPT:
            cx = self._vw * 0.5
            cy = self._vh * 0.40
            r = min(self._vh * 0.26, 190.0)
            pulse = 0.10 + 0.12 * (np.sin(self._clock * 2.6) * 0.5 + 0.5)
            color = (255, 226, 168) if self.need > 0 else (255, 190, 140)
            out.append(("ring", np.array([cx, cy], dtype=np.float32), r, color, pulse, 0))
            out.append(("ring", np.array([cx, cy], dtype=np.float32), r * 0.62,
                        color, pulse * 0.55, 0))
        elif self.state == ST_BURST:
            # 握拳瞬间整屏一闪，视觉上把数字吃掉、给树腾场
            k = max(0.0, 1.0 - self.timer / max(self.BURST_TIME, 1e-3))
            out.append(("disc", np.array([self._vw * 0.5, self._vh * 0.55], dtype=np.float32),
                        max(self._vw, self._vh) * 0.75, (255, 252, 235), 0.50 * k, 0))
        return out

    def hint(self) -> str:
        if self.state == ST_PROMPT:
            if self.need > 0:
                return f"比出 {self.need} 根手指"
            return "握拳！"
        if self.state == ST_SHOW:
            return "…"
        if self.state == ST_BURST:
            return "圣诞快乐"
        if self.state == ST_TREE:
            return "圣诞树"
        return ""
