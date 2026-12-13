# -*- coding: utf-8 -*-
"""三套核心粒子效果：握拳漩涡 / 张手光环 / 指向光束。

设计原则：不靠随机布朗运动堆"热闹"，而是给每种效果一个稳定的几何结构
（螺线盘 / 同心环 / 轴向流），再加少量噪声和呼吸感。
这样画面始终"成型"，手一动整体跟着走，看起来才像特效而不是灰尘。

所有粒子用 SoA（结构体数组）存，更新走 numpy 向量化，运行时不分配对象。
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

TAU = float(np.pi * 2.0)


def _unit(v: np.ndarray) -> np.ndarray:
    n = np.linalg.norm(v, axis=-1, keepdims=True)
    return v / np.maximum(n, 1e-6)


def _perp(v: np.ndarray) -> np.ndarray:
    return np.stack([-v[..., 1], v[..., 0]], axis=-1)


@dataclass
class HandFXContext:
    palm: np.ndarray
    up: np.ndarray
    right: np.ndarray
    index_tip: np.ndarray
    index_dir: np.ndarray
    palm_radius: float
    gesture: str
    entered: bool
    t: float


class BaseEffect:
    capacity = 1024

    def __init__(self, capacity: int | None = None, seed: int = 0):
        self.cap = int(capacity or self.capacity)
        self.rng = np.random.default_rng(seed)
        self.pos = np.zeros((self.cap, 2), dtype=np.float32)
        self.vel = np.zeros((self.cap, 2), dtype=np.float32)
        self.age = np.zeros(self.cap, dtype=np.float32)
        self.ttl = np.zeros(self.cap, dtype=np.float32)
        self.size = np.zeros(self.cap, dtype=np.float32)
        self.cidx = np.zeros(self.cap, dtype=np.int16)
        self.cursor = 0
        self.intensity = 0.0
        self._released = True

    # ---------- 对象池 ----------
    def alive_mask(self) -> np.ndarray:
        return self.age < self.ttl

    def alive_count(self) -> int:
        return int(np.count_nonzero(self.age < self.ttl))

    def _alloc(self, n: int) -> np.ndarray:
        idx = (self.cursor + np.arange(n)) % self.cap
        self.cursor = int((self.cursor + n) % self.cap)
        return idx

    def emit(self, pos, vel, ttl, size, cidx) -> np.ndarray:
        p = np.asarray(pos, dtype=np.float32).reshape(-1, 2)
        n = len(p)
        if n == 0:
            return np.empty(0, dtype=np.int64)
        idx = self._alloc(n)
        self.pos[idx] = p
        self.vel[idx] = np.broadcast_to(np.asarray(vel, dtype=np.float32), (n, 2))
        self.age[idx] = 0.0
        self.ttl[idx] = np.broadcast_to(np.asarray(ttl, dtype=np.float32), (n,))
        self.size[idx] = np.broadcast_to(np.asarray(size, dtype=np.float32), (n,))
        self.cidx[idx] = np.broadcast_to(np.asarray(cidx, dtype=np.int16), (n,))
        return idx

    def begin_update(self, dt: float, active: bool, attack: float = 7.0) -> None:
        """更新强度包络；松开手势时给存量粒子一个 0.55s 的收尾。"""
        target = 1.0 if active else 0.0
        self.intensity += (target - self.intensity) * min(1.0, attack * dt)
        if not active and not self._released:
            self.ttl = np.minimum(self.ttl, self.age + 0.55)
            self._released = True
        elif active:
            self._released = False


class VortexEffect(BaseEffect):
    """握拳：真正的吸积盘——极坐标下按开普勒速度绕掌心旋进，落心后回外圈。"""

    capacity = 2000

    def __init__(self, seed: int = 0):
        super().__init__(self.capacity, seed)
        self.rate = 620.0
        self.ang = np.zeros(self.cap, dtype=np.float32)
        self.rad = np.zeros(self.cap, dtype=np.float32)
        self.omega = np.zeros(self.cap, dtype=np.float32)
        self.infall = np.zeros(self.cap, dtype=np.float32)
        self._acc = 0.0

    def _seed_particles(self, idx: np.ndarray, ctx: HandFXContext, scale: float) -> None:
        r = self.rng
        n = len(idx)
        radius_px = ctx.palm_radius * scale
        rad = (radius_px * r.uniform(1.15, 2.85, n)).astype(np.float32)
        # 三条旋臂：角度随半径线性缠绕，整体读起来才像漩涡而不是星云
        arm = r.integers(0, 3, n)
        ang = (arm * (TAU / 3.0) + 1.15 * (rad / max(radius_px, 1.0))
               + r.normal(0, 0.22, n)).astype(np.float32)
        self.ang[idx] = ang
        self.rad[idx] = rad
        self.omega[idx] = (-(0.75 + 0.95 * radius_px / np.maximum(rad, 20.0))).astype(np.float32)
        self.infall[idx] = r.uniform(50.0, 110.0, n).astype(np.float32)
        self.cidx[idx] = 2
        self.size[idx] = r.uniform(3.5, 9.0, n)
        self.age[idx] = 0.0
        self.ttl[idx] = 6.0
        self._sync_pos(idx, ctx)

    def _sync_pos(self, idx: np.ndarray, ctx: HandFXContext) -> None:
        ang = self.ang[idx]
        rad = self.rad[idx]
        direction = np.stack([np.cos(ang), np.sin(ang)], axis=1)
        self.pos[idx] = ctx.palm[None, :] + direction * rad[:, None]

    def update(self, dt: float, ctx: HandFXContext, active: bool, scale: float = 1.0,
               quality: float = 1.0) -> None:
        self.begin_update(dt, active, attack=6.0)
        if self.intensity > 0.03:
            self._acc += self.rate * quality * self.intensity * dt
            n = int(self._acc)
            if n > 0:
                self._acc -= n
                self._seed_particles(self._alloc(n), ctx, scale)

        mask = self.alive_mask()
        if not mask.any():
            return
        idx = np.flatnonzero(mask)
        self.ang[idx] += self.omega[idx] * dt
        self.rad[idx] -= self.infall[idx] * dt

        radius_px = ctx.palm_radius * scale
        done_mask = self.rad[idx] < radius_px * 0.22
        done = idx[done_mask]
        rest = idx[~done_mask]
        if len(rest):
            self._sync_pos(rest, ctx)
            self.age[rest] += dt
        if len(done):
            if self.intensity > 0.05:
                self._seed_particles(done, ctx, scale)
            else:
                self.ttl[done] = np.minimum(self.ttl[done], self.age[done] + 0.2)

        # 颜色随半径变化：外圈紫 → 品红 → 青 → 白热核心
        if len(rest):
            ratio = self.rad[rest] / max(radius_px, 1.0)
            self.cidx[rest] = np.where(
                ratio > 0.55, 2, np.where(ratio > 0.30, 3, np.where(ratio > 0.16, 0, 7))
            )

        self.size[idx] *= (1.0 - 0.02 * dt)


class AuraEffect(BaseEffect):
    """张手：同心光环 + 放射光线 + 两侧光翼，整体像展开的能量场。"""

    capacity = 1700
    MODE_RING = 0
    MODE_RAY = 1
    MODE_WING = 2

    def __init__(self, seed: int = 0):
        super().__init__(self.capacity, seed)
        self.ring_rate = 320.0
        self.ray_rate = 120.0
        self.wing_rate = 110.0
        self.mode = np.zeros(self.cap, dtype=np.int8)
        self.ang = np.zeros(self.cap, dtype=np.float32)
        self.rad = np.zeros(self.cap, dtype=np.float32)
        self.rad_amp = np.zeros(self.cap, dtype=np.float32)
        self.phase = np.zeros(self.cap, dtype=np.float32)
        self.omega = np.zeros(self.cap, dtype=np.float32)
        self._a = [0.0, 0.0, 0.0]

    def _spawn_ring(self, n: int, ctx: HandFXContext, scale: float) -> None:
        r = self.rng
        idx = self._alloc(n)
        radius_px = ctx.palm_radius * scale
        layer = r.choice([0, 1], n, p=[0.62, 0.38])
        self.rad[idx] = radius_px * np.where(layer == 0, r.uniform(1.20, 1.42, n),
                                             r.uniform(1.80, 2.15, n))
        self.ang[idx] = r.uniform(0, TAU, n)
        self.omega[idx] = (r.uniform(0.35, 0.8, n) * np.where(layer == 0, 1.0, -0.75)).astype(np.float32)
        self.rad_amp[idx] = radius_px * r.uniform(0.02, 0.07, n)
        self.phase[idx] = r.uniform(0, TAU, n)
        self.mode[idx] = self.MODE_RING
        self.cidx[idx] = r.choice([4, 5, 4, 0], size=n, p=[0.45, 0.3, 0.18, 0.07])
        self.size[idx] = r.uniform(4.5, 10.0, n)
        self.age[idx] = 0.0
        self.ttl[idx] = r.uniform(1.6, 3.0, n)
        self.vel[idx] = 0.0
        self._sync_ring(idx, ctx, 0.0)

    def _sync_ring(self, idx: np.ndarray, ctx: HandFXContext, t: float) -> None:
        radius = self.rad[idx] + self.rad_amp[idx] * np.sin(t * 2.4 + self.phase[idx])
        direction = np.stack([np.cos(self.ang[idx]), np.sin(self.ang[idx])], axis=1)
        self.pos[idx] = ctx.palm[None, :] + direction * radius[:, None]

    def _spawn_ray(self, n: int, ctx: HandFXContext, scale: float) -> None:
        r = self.rng
        radius_px = ctx.palm_radius * scale
        ang = r.uniform(0, TAU, n).astype(np.float32)
        direction = np.stack([np.cos(ang), np.sin(ang)], axis=1)
        pos = ctx.palm[None, :] + direction * (radius_px * r.uniform(0.35, 0.8, n))[:, None]
        speed = r.uniform(180, 380, n).astype(np.float32)
        idx = self.emit(pos, (direction * speed[:, None]).astype(np.float32),
                        r.uniform(0.45, 0.85, n), r.uniform(3.5, 8.0, n),
                        r.choice([5, 4, 0], size=n, p=[0.45, 0.4, 0.15]))
        self.mode[idx] = self.MODE_RAY

    def _spawn_wing(self, n: int, ctx: HandFXContext, scale: float) -> None:
        r = self.rng
        side = r.choice([-1.0, 1.0], n).astype(np.float32)
        span = ctx.palm_radius * scale
        pos = (ctx.palm[None, :]
               + ctx.right[None, :] * (side * r.uniform(0.55, 1.35, n) * span)[:, None]
               + ctx.up[None, :] * (r.uniform(-0.15, 0.85, n) * span)[:, None])
        vel = (ctx.right[None, :] * (side * r.uniform(55, 120, n))[:, None]
               + ctx.up[None, :] * (r.uniform(-5, 75, n))[:, None])
        idx = self.emit(pos, vel.astype(np.float32), r.uniform(0.7, 1.4, n),
                        r.uniform(4.0, 9.0, n), r.choice([5, 4], size=n, p=[0.6, 0.4]))
        self.mode[idx] = self.MODE_WING

    def update(self, dt: float, ctx: HandFXContext, active: bool, scale: float = 1.0,
               quality: float = 1.0) -> None:
        self.begin_update(dt, active, attack=5.0)
        if self.intensity > 0.03:
            for i, (rate, fn) in enumerate((
                (self.ring_rate, self._spawn_ring),
                (self.ray_rate, self._spawn_ray),
                (self.wing_rate, self._spawn_wing),
            )):
                self._a[i] += rate * quality * self.intensity * dt
                n = int(self._a[i])
                if n > 0:
                    self._a[i] -= n
                    fn(n, ctx, scale)

        mask = self.alive_mask()
        if not mask.any():
            return
        idx = np.flatnonzero(mask)
        ring = idx[self.mode[idx] == self.MODE_RING]
        if len(ring):
            self.ang[ring] += self.omega[ring] * dt
            self._sync_ring(ring, ctx, ctx.t)
            ratio = self.rad[ring] / max(ctx.palm_radius * scale, 1.0)
            self.cidx[ring] = np.where(ratio < 1.55, 5, 4)

        moving = idx[self.mode[idx] != self.MODE_RING]
        if len(moving):
            vel = self.vel[moving]
            vel += (ctx.up[None, :] * (-18.0 * dt))
            vel *= np.exp(-1.5 * dt)
            self.pos[moving] += vel * dt
            self.vel[moving] = vel

        self.age[idx] += dt


class BeamEffect(BaseEffect):
    """指向：食指指尖的流光拖尾 + 定向粒子束 + 指尖电离环。"""

    capacity = 1000
    KIND_TRAIL = 0
    KIND_BEAM = 1
    KIND_ION = 2

    def __init__(self, seed: int = 0):
        super().__init__(self.capacity, seed)
        self.trail_rate = 320.0
        self.beam_rate = 620.0
        self.ion_rate = 110.0
        self.kind = np.zeros(self.cap, dtype=np.int8)
        self._a = [0.0, 0.0, 0.0]

    def _emit_trail(self, n: int, ctx: HandFXContext, scale: float) -> None:
        r = self.rng
        back = r.uniform(0, 46, n)[:, None]
        jitter = r.normal(0, 3.5, size=(n, 2)).astype(np.float32)
        pos = ctx.index_tip[None, :] - ctx.index_dir[None, :] * back + jitter
        perp = _perp(ctx.index_dir)
        vel = (-ctx.index_dir[None, :] * r.uniform(10, 45, n)[:, None]
               + perp[None, :] * r.normal(0, 26, (n, 1)).astype(np.float32))
        idx = self.emit(pos, vel, r.uniform(0.28, 0.6, n),
                        r.uniform(4.0, 9.5, n), r.choice([0, 6, 7], size=n, p=[0.45, 0.3, 0.25]))
        self.kind[idx] = self.KIND_TRAIL

    def _emit_beam(self, n: int, ctx: HandFXContext, scale: float) -> None:
        r = self.rng
        pos = ctx.index_tip[None, :] + ctx.index_dir[None, :] * r.uniform(0, 12, n)[:, None]
        speed = r.uniform(420, 900, n)[:, None]
        perp = _perp(ctx.index_dir)
        spread = r.normal(0, 0.07, (n, 1)).astype(np.float32)
        direction = _unit(ctx.index_dir[None, :] + perp[None, :] * spread)
        idx = self.emit(pos, (direction * speed).astype(np.float32), r.uniform(0.20, 0.40, n),
                        r.uniform(4.5, 11.0, n), r.choice([7, 0, 6], size=n, p=[0.45, 0.35, 0.2]))
        self.kind[idx] = self.KIND_BEAM

    def _emit_ion(self, n: int, ctx: HandFXContext, scale: float) -> None:
        r = self.rng
        perp = _perp(ctx.index_dir)
        phase = r.uniform(0, TAU, n)
        radius = r.uniform(9.0, 20.0, n)[:, None]
        pos = (ctx.index_tip[None, :]
               + perp[None, :] * (np.cos(phase)[:, None] * radius)
               + ctx.index_dir[None, :] * (np.sin(phase)[:, None] * radius))
        vel = (-perp[None, :] * (np.sin(phase)[:, None] * radius * 5.0)
               + ctx.index_dir[None, :] * (np.cos(phase)[:, None] * radius * 5.0))
        idx = self.emit(pos, vel.astype(np.float32), r.uniform(0.25, 0.45, n),
                        r.uniform(3.5, 7.0, n), np.full(n, 7))
        self.kind[idx] = self.KIND_ION

    def update(self, dt: float, ctx: HandFXContext, active: bool, scale: float = 1.0,
               quality: float = 1.0) -> None:
        self.begin_update(dt, active, attack=9.0)
        if self.intensity > 0.03:
            for i, (rate, fn) in enumerate((
                (self.trail_rate, self._emit_trail),
                (self.beam_rate, self._emit_beam),
                (self.ion_rate, self._emit_ion),
            )):
                self._a[i] += rate * quality * self.intensity * dt
                n = int(self._a[i])
                if n > 0:
                    self._a[i] -= n
                    fn(n, ctx, scale)

        mask = self.alive_mask()
        if not mask.any():
            return
        idx = np.flatnonzero(mask)
        vel = self.vel[idx]
        vel *= np.exp(-2.2 * dt)
        self.pos[idx] += vel * dt
        self.vel[idx] = vel
        self.age[idx] += dt


@dataclass
class Shockwave:
    center: np.ndarray
    radius: float
    speed: float
    width: int
    ttl: float
    color: tuple[int, int, int]
    age: float = 0.0

    def update(self, dt: float) -> None:
        self.age += dt
        self.radius += self.speed * dt

    @property
    def dead(self) -> bool:
        return self.age >= self.ttl

    @property
    def alpha(self) -> float:
        return max(0.0, (1.0 - self.age / self.ttl) ** 2.0)


class HandEffects:
    """一只手的全部特效：三套粒子 + 冲击波。"""

    def __init__(self, seed: int = 0):
        self.vortex = VortexEffect(seed)
        self.aura = AuraEffect(seed + 11)
        self.beam = BeamEffect(seed + 23)
        self.shockwaves: list[Shockwave] = []
        self.tid: int | None = None
        self.prev_gesture = "NONE"
        self.last_ctx: HandFXContext | None = None

    def _on_enter(self, gesture: str, ctx: HandFXContext) -> None:
        radius = ctx.palm_radius
        if gesture == "FIST":
            self.shockwaves.append(
                Shockwave(ctx.palm.copy(), radius * 0.7, 620.0, 2, 0.5, (120, 70, 220))
            )
        elif gesture == "PALM":
            self.shockwaves.append(
                Shockwave(ctx.palm.copy(), radius * 0.9, 780.0, 2, 0.55, (255, 180, 80))
            )
        elif gesture == "POINT":
            self.shockwaves.append(
                Shockwave(ctx.index_tip.copy(), 6.0, 520.0, 2, 0.35, (110, 220, 255))
            )

    def update(self, ctx: HandFXContext, dt: float, scale: float = 1.0,
               quality: float = 1.0) -> None:
        if ctx.gesture != self.prev_gesture:
            self._on_enter(ctx.gesture, ctx)
            self.prev_gesture = ctx.gesture
        self.last_ctx = ctx
        self.vortex.update(dt, ctx, ctx.gesture == "FIST", scale, quality)
        self.aura.update(dt, ctx, ctx.gesture == "PALM", scale, quality)
        self.beam.update(dt, ctx, ctx.gesture == "POINT", scale, quality)
        for wave in self.shockwaves:
            wave.update(dt)
        self.shockwaves = [w for w in self.shockwaves if not w.dead]

    def idle(self, dt: float, quality: float = 1.0) -> None:
        """手离开画面：停止生成，存量粒子 0.55s 内收尾。"""
        ctx = self.last_ctx
        if ctx is not None:
            frozen = HandFXContext(
                palm=ctx.palm, up=ctx.up, right=ctx.right,
                index_tip=ctx.index_tip, index_dir=ctx.index_dir,
                palm_radius=ctx.palm_radius, gesture="NONE", entered=False, t=ctx.t,
            )
            self.vortex.update(dt, frozen, False, 1.0, quality)
            self.aura.update(dt, frozen, False, 1.0, quality)
            self.beam.update(dt, frozen, False, 1.0, quality)
        for wave in self.shockwaves:
            wave.update(dt)
        self.shockwaves = [w for w in self.shockwaves if not w.dead]
        self.prev_gesture = "NONE"

    def alive_particles(self) -> list[BaseEffect]:
        return [self.vortex, self.aura, self.beam]

    def overlays(self) -> list[tuple]:
        """特效的"底光"：柔光环 / 实心辉光 / 光束线，给粒子云一个骨架。

        统一格式：(kind, a, b, color, alpha, width)
          ring/disc: a=中心, b=半径
          line:      a=起点, b=终点
        """
        ctx = self.last_ctx
        if ctx is None:
            return []
        out: list[tuple] = []
        radius = ctx.palm_radius

        if self.vortex.intensity > 0.02:
            i = self.vortex.intensity
            out.append(("disc", ctx.palm, radius * 0.15, (255, 255, 255), 0.95 * i, 0))
            out.append(("ring", ctx.palm, radius * 1.62, (168, 118, 255), 0.38 * i, 0))

        if self.aura.intensity > 0.02:
            i = self.aura.intensity
            out.append(("ring", ctx.palm, radius * 1.31, (255, 196, 124), 1.0 * i, 0))
            out.append(("ring", ctx.palm, radius * 1.95, (255, 210, 150), 0.45 * i, 0))
            out.append(("disc", ctx.palm, radius * 0.16, (255, 246, 226), 0.55 * i, 0))

        if self.beam.intensity > 0.02:
            i = self.beam.intensity
            out.append(("disc", ctx.index_tip, radius * 0.34, (150, 235, 255), 0.85 * i, 0))
            out.append(("line", ctx.index_tip, ctx.index_tip + ctx.index_dir * (radius * 2.6),
                        (120, 225, 255), 0.70 * i, 0))
        return out


def build_context(track, t: float) -> HandFXContext:
    geo = track.geo
    return HandFXContext(
        palm=geo.palm.copy(),
        up=geo.up.copy(),
        right=geo.right.copy(),
        index_tip=geo.index_tip.copy(),
        index_dir=geo.index_dir.copy(),
        palm_radius=float(geo.palm_radius),
        gesture=track.gesture,
        entered=track.entered,
        t=t,
    )


class EffectsRig:
    """管理最多 N 只手的特效槽位，按 tid 稳定绑定，手走了就淡出。"""

    def __init__(self, cfg):
        max_hands = int(cfg.get("vision.max_hands", 2))
        self.scale = float(cfg.get("fx.scale", 1.0))
        self.quality = float(cfg.get("fx.quality", 1.0))
        self.slots = [HandEffects(seed=i * 97 + 1) for i in range(max_hands)]

    def update(self, tracks, dt: float, t: float) -> None:
        by_tid = {track.tid: track for track in tracks}
        for slot in self.slots:
            if slot.tid is not None and slot.tid not in by_tid:
                slot.tid = None
        free = [s for s in self.slots if s.tid is None]
        bound = {s.tid for s in self.slots if s.tid is not None}
        for track in tracks:
            if track.tid in bound:
                continue
            if not free:
                break
            slot = free.pop(0)
            slot.tid = track.tid
            slot.prev_gesture = "NONE"
            bound.add(track.tid)

        for slot in self.slots:
            track = by_tid.get(slot.tid) if slot.tid is not None else None
            if track is None:
                slot.idle(dt, self.quality)
            else:
                slot.update(build_context(track, t), dt, self.scale, self.quality)

    def total_particles(self) -> int:
        return sum(e.alive_count() for s in self.slots for e in s.alive_particles())

    def iter_effects(self):
        for slot in self.slots:
            for effect in slot.alive_particles():
                yield effect

    def iter_shockwaves(self):
        for slot in self.slots:
            for wave in slot.shockwaves:
                yield wave

    def iter_halos(self):
        for slot in self.slots:
            for halo in slot.overlays():
                yield halo
