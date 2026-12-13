# -*- coding: utf-8 -*-
"""手势粒子交互 · 入口

运行：
    python main.py                 # 摄像头实时
    python main.py --demo          # 无摄像头演示
    python main.py --gesture FIST  # 强制某个特效，方便调参
"""
from __future__ import annotations

import argparse
import os
import sys
import time
from pathlib import Path

import pygame

os.environ.setdefault("OPENCV_LOG_LEVEL", "SILENT")  # 探测摄像头时会刷一堆无害的 WARN/ERROR

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from core.camera import CameraSource, DemoSource       # noqa: E402
from core.config import load_config                     # noqa: E402
from particles.christmas import TreeSequence             # noqa: E402
from particles.effects import EffectsRig                # noqa: E402
from render.hud import Hud                              # noqa: E402
from render.renderer import Renderer                    # noqa: E402
from vision.detector import build_detector              # noqa: E402
from vision.gesture import (GESTURE_FIST, GESTURE_LABEL_CN, GESTURE_NONE,  # noqa: E402
                            analyze, digit_of)
from vision.synthetic import DemoDriver, build_landmarks  # noqa: E402
from vision.tracker import HandTrack, HandTracker        # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="手势识别 + 粒子特效")
    parser.add_argument("--config", default=str(ROOT / "config.yaml"))
    parser.add_argument("--demo", action="store_true", help="合成手演示，不用摄像头")
    parser.add_argument("--no-camera", action="store_true", help="同 --demo")
    parser.add_argument("--camera", type=int, default=None, help="摄像头编号")
    parser.add_argument("--list-cameras", action="store_true", help="列出可用摄像头后退出")
    parser.add_argument("--backend", choices=["auto", "yolo", "mediapipe"], default=None)
    parser.add_argument("--fullscreen", action="store_true")
    parser.add_argument("--gesture", choices=["FIST", "PALM", "POINT"], default=None,
                        help="强制某个手势特效，方便单独调参数")
    parser.add_argument("--capture", default=None, help="截图目录")
    parser.add_argument("--capture-every", type=int, default=60)
    parser.add_argument("--duration", type=float, default=0.0, help="运行秒数，0 为一直运行")
    parser.add_argument("--record", default=None, help="录制 mp4 路径")
    parser.add_argument("--fps", type=int, default=None, help="目标帧率（默认读配置）")
    parser.add_argument("--hide-skeleton", action="store_true")
    parser.add_argument("--christmas", action="store_true",
                        help="启动即进入 3-2-1 圣诞树演出（录屏/展示用）")
    return parser.parse_args()


def _focus_window() -> None:
    """把窗口提到最前并抢焦点。

    Windows 下从终端启动时，焦点常常还留在终端窗口上，
    pygame 收不到任何 KEYDOWN，表现就是"按什么键都没反应"。
    """
    if sys.platform != "win32":
        return
    try:
        import ctypes

        hwnd = pygame.display.get_wm_info().get("window")
        if not hwnd:
            return
        user32 = ctypes.windll.user32
        user32.ShowWindow(hwnd, 5)          # SW_SHOW
        user32.SetForegroundWindow(hwnd)
        user32.BringWindowToTop(hwnd)
        ctypes.windll.kernel32.SetLastError(0)
    except Exception:
        pass


def _virtual_track(gesture: str, width: int, height: int, t: float) -> HandTrack:
    """画面里没有手时，造一只屏幕中央的虚拟手。

    强制手势（按 1/2/3）原本只作用在已检测到的手上，
    摄像头没画面 / 手不在框里时按了完全没反馈，看起来像按键坏了。
    """
    norm = build_landmarks(gesture, width, height)
    pts = (norm[:, :2] * [width, height]).astype("float32")
    return HandTrack(
        tid=-1,
        landmarks=pts,
        confidence=1.0,
        handedness="Right",
        raw_gesture=gesture,
        gesture=gesture,
        prev_gesture=gesture,
        geo=analyze(pts),
        lost=0.0,
        age=t,
        entered=True,
        visible=True,
    )


def _crop_to_aspect(frame: np.ndarray, aspect: float) -> np.ndarray:
    """把画面居中裁成指定宽高比。

    摄像头窗口是竖长条，直接缩会把画面压扁、骨骼也会跟着歪；
    先裁成同样的比例再缩放，画面里手的位置和舞台上的骨骼才对得上。
    """
    h, w = frame.shape[:2]
    if w <= 0 or h <= 0 or aspect <= 0:
        return frame
    cur = w / h
    if abs(cur - aspect) < 0.002:
        return frame
    if cur > aspect:                       # 画面太宽：裁左右
        nw = int(round(h * aspect))
        x0 = max(0, (w - nw) // 2)
        return frame[:, x0:x0 + nw]
    nh = int(round(w / aspect))            # 画面太高：裁上下
    y0 = max(0, (h - nh) // 2)
    return frame[y0:y0 + nh, :]


def main() -> int:
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass

    args = parse_args()
    cfg = load_config(args.config)

    width = int(cfg.get("window.width", 1280))
    height = int(cfg.get("window.height", 720))
    fps = int(args.fps or cfg.get("window.fps", 60))
    title = str(cfg.get("window.title", "Gesture Particles"))

    os.environ.setdefault("SDL_VIDEO_CENTERED", "1")
    pygame.init()
    pygame.display.set_caption(title)
    flags = pygame.FULLSCREEN if args.fullscreen else 0
    screen = pygame.display.set_mode((width, height), flags)
    _focus_window()
    pygame.event.pump()

    renderer = Renderer(screen, cfg)
    stage_w, stage_h = renderer.stage_size()
    camera_aspect = renderer.camera_aspect()
    hud = Hud(cfg)
    tracker = HandTracker(cfg)
    rig = EffectsRig(cfg)
    seq = TreeSequence(cfg)

    use_demo = args.demo or args.no_camera
    camera: CameraSource | None = None
    demo = None
    detector = None
    available: list[int] = []

    if args.list_cameras:
        available = CameraSource.list_available(5, str(cfg.get("camera.backend", "auto")))
        print(f"[camera] 可用摄像头编号：{available}" if available else "[camera] 没找到可用摄像头")
        pygame.quit()
        return 0

    if not use_demo:
        backend = str(cfg.get("camera.backend", "auto"))
        cfg_index = cfg.get("camera.index", "auto")
        auto_pick = str(cfg_index).lower() == "auto"

        # 启动时就把设备列表枚举好：否则第一次按 C 要现场探测 6×3 个组合，
        # 主循环会被卡十几秒，看起来就是"按什么都没反应"
        available = CameraSource.list_available(3, backend)
        if available:
            print(f"[camera] 检测到摄像头：{available}")
        else:
            print("[camera] 没枚举到设备，尝试 0 号")

        if args.camera is not None:
            index = args.camera
        elif auto_pick:
            index = available[0] if available else 0
        else:
            index = int(cfg_index)

        camera = CameraSource(
            index=index,
            width=int(cfg.get("camera.width", width)),
            height=int(cfg.get("camera.height", height)),
            mirror=bool(cfg.get("camera.mirror", True)),
            backend=backend,
        )
        if not camera.open() and auto_pick is False:
            # 指定编号不可用：再枚举一次，自动换到第一个能用的
            available = CameraSource.list_available(3, backend)
            if available:
                camera = CameraSource(
                    index=available[0],
                    width=int(cfg.get("camera.width", width)),
                    height=int(cfg.get("camera.height", height)),
                    mirror=bool(cfg.get("camera.mirror", True)),
                    backend=backend,
                )
                camera.open()
        if camera.cap is None:
            print("[camera] 没打开摄像头，自动切到演示模式（--demo 可手动进入）")
            camera = None
            use_demo = True
        else:
            print(f"[camera] 使用 {camera.label}（按 C 切换下一个）")

    if use_demo:
        # 合成手必须按"舞台"尺寸生成：分屏后 tracker 用 stage 坐标反算像素，
        # 拿窗口尺寸生成会被横向压扁，拇指张开度失真，比 3 会被认成 2
        demo = DemoDriver(int(stage_w), int(stage_h))
    else:
        detector = build_detector(cfg, args.backend)
        print(f"[vision] 后端：{detector.name}")

    show_skeleton = bool(cfg.get("debug.show_skeleton", True)) and not args.hide_skeleton
    classic = bool(cfg.get("fx.classic", False))   # 经典三特效总开关；关掉就只剩圣诞树
    forced = args.gesture

    capture_dir = Path(args.capture) if args.capture else None
    if capture_dir:
        capture_dir.mkdir(parents=True, exist_ok=True)

    writer = None
    if args.record:
        import cv2
        record_path = Path(args.record)
        record_path.parent.mkdir(parents=True, exist_ok=True)
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        writer = cv2.VideoWriter(str(record_path), fourcc, fps, (width, height))
        print(f"[record] 录制到 {record_path}")

    clock = pygame.time.Clock()
    running = True
    t = 0.0
    frame_count = 0
    start_time = time.perf_counter()
    last_frame = None
    cached_hands: list = []
    last_forced_seen: str | None = None
    manual_digit = ""       # 键盘手动喂给演出的数字，手势识别不出来时用
    manual_fist = False
    manual_ttl = 0.0
    detect_every = max(1, int(cfg.get("vision.detect_every", 1)))

    if classic:
        print("[keys] 1/2/3 强制手势  4 圣诞树  X 推进一格  0 取消  D 骨骼  H 面板  S 截图  F 全屏  ESC 退出")
    else:
        print("[keys] 比 3/2/1/握拳 走演出；也可 1/2/3 喂数字、空格 喂握拳、4 重开、X 推进、0 重置")
    if args.christmas or (not classic and bool(cfg.get("christmas.autostart", True))):
        seq.start()
    if renderer.split:
        print(f"[layout] 分屏：摄像头 {renderer.cam_rect.size} / 舞台 {stage_w}x{stage_h}")

    while running:
        dt = clock.tick(fps) / 1000.0
        dt = min(max(dt, 1e-4), 0.05)
        t += dt
        frame_count += 1

        notice = ""
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                running = False
            elif event.type == pygame.KEYDOWN:
                key = event.key
                if key in (pygame.K_ESCAPE, pygame.K_q):
                    running = False
                elif key in (pygame.K_1, pygame.K_KP1):
                    if classic:
                        forced = "FIST"
                        notice = "强制特效：握拳漩涡"
                    else:
                        manual_digit, manual_fist, manual_ttl = "1", False, 1.0
                        notice = "喂给演出：数字 1"
                elif key in (pygame.K_2, pygame.K_KP2):
                    if classic:
                        forced = "PALM"
                        notice = "强制特效：能量光环"
                    else:
                        manual_digit, manual_fist, manual_ttl = "2", False, 1.0
                        notice = "喂给演出：数字 2"
                elif key in (pygame.K_3, pygame.K_KP3):
                    if classic:
                        forced = "POINT"
                        notice = "强制特效：指尖光束"
                    else:
                        manual_digit, manual_fist, manual_ttl = "3", False, 1.0
                        notice = "喂给演出：数字 3"
                elif key == pygame.K_SPACE:
                    if not classic:
                        manual_digit, manual_fist, manual_ttl = "", True, 1.0
                        notice = "喂给演出：握拳"
                elif key in (pygame.K_4, pygame.K_KP4):
                    forced = None
                    seq.start()
                    notice = "圣诞树开始：比 3 → 2 → 1 → 握拳"
                elif key == pygame.K_x:
                    seq.skip(stage_w, stage_h)
                    notice = "演出推进一步"
                elif key in (pygame.K_0, pygame.K_KP0):
                    forced = None
                    seq.cancel()
                    notice = "已取消强制 / 演出"
                elif key == pygame.K_d:
                    show_skeleton = not show_skeleton
                    notice = "骨架：开" if show_skeleton else "骨架：关"
                elif key == pygame.K_h:
                    hud.show = not hud.show
                    notice = "面板：开" if hud.show else "面板：关"
                elif key == pygame.K_c:
                    if camera is None:
                        notice = "演示模式没有摄像头，去掉 --demo 再试"
                    else:
                        if not available:
                            available = CameraSource.list_available(5, str(cfg.get("camera.backend", "auto")))
                        if not available:
                            notice = "没枚举到摄像头"
                        else:
                            try:
                                pos = (available.index(camera.index) + 1) % len(available)
                            except ValueError:
                                pos = 0
                            nxt = available[pos]
                            if camera.open(nxt):
                                cached_hands = []
                                last_frame = None
                                print(f"[camera] 已切到 {camera.label}")
                                notice = f"已切到 {camera.label}"
                            else:
                                notice = f"切换 {nxt} 号失败"
                elif key == pygame.K_s:
                    shots = ROOT / "outputs"
                    shots.mkdir(exist_ok=True)
                    path = shots / f"shot_{time.strftime('%H%M%S')}.png"
                    pygame.image.save(screen, str(path))
                    print(f"[shot] {path}")
                    notice = f"已截图 {path.name}"
                elif key == pygame.K_f:
                    args.fullscreen = not args.fullscreen
                    flags = pygame.FULLSCREEN if args.fullscreen else 0
                    screen = pygame.display.set_mode((width, height), flags)
                    renderer.screen = screen
                    _focus_window()
                    notice = "全屏" if args.fullscreen else "窗口模式"
                else:
                    print(f"[keys] 未绑定的键：{pygame.key.name(key)}")
        if notice:
            hud.flash(notice)
            print(f"[keys] {notice}")

        # ---- 取帧 ----
        if use_demo:
            frame = demo_src_frame(renderer, cfg, width, height)
        else:
            frame = camera.read()
            if frame is None:
                frame = last_frame
        if frame is None:
            frame = _blank_frame(width, height)
        # 先裁成摄像头窗口的比例，再拿去识别，保证骨骼和画面里的手重叠
        frame = _crop_to_aspect(frame, camera_aspect)
        last_frame = frame

        # ---- 识别 ----
        if use_demo:
            hands = demo.update(dt)
        else:
            if frame_count % detect_every == 0:
                cached_hands = detector.detect(frame)
            hands = cached_hands

        tracks = tracker.update(hands, (stage_w, stage_h), dt)

        if forced and classic:
            if tracks:
                for track in tracks:
                    if track.gesture != forced:
                        track.prev_gesture = track.gesture
                        track.gesture = forced
                        track.entered = True
            else:
                # 画面里没检测到手时也要有反馈，否则按 1/2/3 看起来就像按键坏了
                virtual = _virtual_track(forced, stage_w, stage_h, t)
                virtual.entered = forced != last_forced_seen
                tracks = [virtual]
        last_forced_seen = forced

        # 经典特效关掉后，普通手势不再驱动粒子；演出期间也压住，免得和圣诞树叠在一起
        if classic and not seq.active:
            rig.update(tracks, dt, t)
        else:
            rig.update([], dt, t)

        # ---- 圣诞树演出：手势 3/2/1 → 数字 3/2/1，握拳 → 长树 ----
        main_gesture = tracks[0].gesture if tracks else GESTURE_NONE
        if tracks:
            feed_digit = digit_of(tracks[0].geo, main_gesture == GESTURE_FIST, tracker.thumb_open)
        else:
            feed_digit = ""
        feed_fist = main_gesture == GESTURE_FIST or feed_digit == "0"
        if manual_ttl > 0.0:
            manual_ttl -= dt
            if manual_digit:
                feed_digit, feed_fist = manual_digit, False
            elif manual_fist:
                feed_fist = True
            if manual_ttl <= 0.0:
                manual_digit, manual_fist = "", False
        seq.update(dt, feed_digit, feed_fist, stage_w, stage_h)

        # ---- 渲染 ----
        renderer.draw_camera(frame)
        renderer.draw_particles(rig, seq.effects())
        renderer.draw_rings(rig, seq.overlays(), seq.waves)
        renderer.compose_glow()
        if show_skeleton and not seq.active:
            renderer.draw_skeleton(tracks)

        hud.draw(screen, {
            "fps": clock.get_fps(),
            "gesture": main_gesture,
            "gesture_cn": GESTURE_LABEL_CN.get(main_gesture, main_gesture),
            "digit": feed_digit,
            "particles": renderer.particle_count,
            "backend": "demo" if use_demo else detector.name,
            "forced": forced,
            "camera": "-" if camera is None else camera.label,
            "christmas": seq.hint() or ("按 4 重开" if not classic else "按 4 开始"),
            "stage_w": stage_w,
            "hint": "" if seq.showing_tree else (
                "1 握拳  2 张手  3 指向  4 圣诞树  0 自动  D 骨骼  H 面板  S 截图  F 全屏  ESC 退出"
                if classic else
                "比 3 → 2 → 1 → 握拳 出圣诞树"
            ),
            "hint2": (
                "" if (classic or seq.showing_tree) else
                "1/2/3 喂数字  空格 握拳   4 重开   X 推进"
            ),
        }, origin=(renderer.cam_rect.left + 16, 16))
        pygame.display.flip()

        if writer is not None:
            import cv2
            import numpy as np
            arr = pygame.surfarray.array3d(screen)
            arr = np.transpose(arr, (1, 0, 2))[:, :, ::-1]
            writer.write(np.ascontiguousarray(arr))

        if capture_dir and frame_count % max(1, args.capture_every) == 0:
            pygame.image.save(screen, str(capture_dir / f"frame_{frame_count:05d}.png"))

        if args.duration > 0 and (time.perf_counter() - start_time) >= args.duration:
            running = False

    if writer is not None:
        writer.release()
    if camera is not None:
        camera.release()
    if detector is not None:
        detector.close()
    elapsed = max(1e-6, time.perf_counter() - start_time)
    print(f"[perf] 共 {frame_count} 帧 / {elapsed:.1f}s = {frame_count / elapsed:.1f} FPS")
    pygame.quit()
    return 0


def demo_src_frame(renderer: Renderer, cfg, width: int, height: int):
    if not hasattr(demo_src_frame, "_src"):
        demo_src_frame._src = DemoSource(width, height)
    return demo_src_frame._src.read()


def _blank_frame(width: int, height: int):
    import numpy as np
    return np.zeros((height, width, 3), dtype=np.uint8)


if __name__ == "__main__":
    raise SystemExit(main())
