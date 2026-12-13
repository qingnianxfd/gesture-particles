# -*- coding: utf-8 -*-
"""对比几种"拖尾衰减"实现的成本。"""
import os
import time

os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
import pygame

pygame.init()
pygame.display.set_mode((1280, 720))
full = pygame.Surface((1280, 720)).convert()
half = pygame.Surface((640, 360)).convert()
quarter = pygame.Surface((320, 180)).convert()
black = pygame.Surface((1280, 720)).convert()
black.fill((0, 0, 0))
black.set_alpha(40)

# 先给点内容，避免全黑时优化
for i in range(400):
    full.set_at((i % 1280, (i * 7) % 720), (200, 120, 80))


def bench(fn, n=60):
    fn()
    t0 = time.perf_counter()
    for _ in range(n):
        fn()
    return (time.perf_counter() - t0) / n * 1000


print(f"SUB fill 全屏            {bench(lambda: full.fill((10,10,10), special_flags=pygame.BLEND_RGB_SUB)):.2f} ms")
print(f"MULT fill 全屏           {bench(lambda: full.fill((219,219,219), special_flags=pygame.BLEND_RGB_MULT)):.2f} ms")
print(f"黑矩形 alpha blit 全屏    {bench(lambda: full.blit(black, (0,0))):.2f} ms")
print(f"SUB fill 半屏            {bench(lambda: half.fill((10,10,10), special_flags=pygame.BLEND_RGB_SUB)):.2f} ms")
print(f"SUB fill 1/4 屏          {bench(lambda: quarter.fill((10,10,10), special_flags=pygame.BLEND_RGB_SUB)):.2f} ms")
print(f"scale 320->1280          {bench(lambda: pygame.transform.scale(quarter, (1280,720))):.2f} ms")
print(f"scale2x 640->1280        {bench(lambda: pygame.transform.scale2x(half)):.2f} ms")
