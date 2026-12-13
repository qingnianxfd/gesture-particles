# -*- coding: utf-8 -*-
"""小块基准：验证填充 / 缩放 / blits 的开销，用来决定渲染策略。"""
import os
import time

os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
import pygame

pygame.init()
pygame.display.set_mode((1280, 720))

full = pygame.Surface((1280, 720)).convert()
half = pygame.Surface((640, 360)).convert()


def bench(fn, n=100):
    fn()
    t0 = time.perf_counter()
    for _ in range(n):
        fn()
    return (time.perf_counter() - t0) / n * 1000


print(f"fill 全屏 plain      {bench(lambda: full.fill((5, 5, 5))):.3f} ms")
print(f"fill 半屏 plain      {bench(lambda: half.fill((5, 5, 5))):.3f} ms")
print(f"fill 全屏 SUB        {bench(lambda: full.fill((10,10,10), special_flags=pygame.BLEND_RGB_SUB)):.3f} ms")
print(f"fill 半屏 SUB        {bench(lambda: half.fill((10,10,10), special_flags=pygame.BLEND_RGB_SUB)):.3f} ms")
print(f"smoothscale 640->1280 {bench(lambda: pygame.transform.smoothscale(half, (1280,720))):.3f} ms")
print(f"scale 640->1280       {bench(lambda: pygame.transform.scale(half, (1280,720))):.3f} ms")
print(f"blit add 全屏         {bench(lambda: full.blit(half, (0,0), special_flags=pygame.BLEND_RGB_ADD)):.3f} ms")

sprite = pygame.Surface((16, 16))
seq = [(sprite, (i * 3 % 1200, i * 7 % 700), None, pygame.BLEND_RGB_ADD) for i in range(2000)]
print(f"blits 2000 大图       {bench(lambda: full.blits(seq, doreturn=False), 30):.3f} ms")
seq_half = [(sprite, (i * 3 % 600, i * 7 % 350), None, pygame.BLEND_RGB_ADD) for i in range(2000)]
print(f"blits 2000 半图       {bench(lambda: half.blits(seq_half, doreturn=False), 30):.3f} ms")
