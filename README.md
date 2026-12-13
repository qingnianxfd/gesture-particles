# 手势粒子交互 · Gesture Particles

用摄像头识别手势，驱动纯粒子特效。纯 Python 桌面程序，单文件主循环，1280×720 下稳定 60 FPS。

无需 GPU 也能跑（MediaPipe 后端）；有 NVIDIA 显卡时用 YOLO pose 后端，关键点更稳。

**默认左右分屏**：左边是摄像头原画面，右边是粒子舞台，两边互不遮挡。想回到全屏叠加的旧观感，把 `layout.split` 设成 `false`。

**默认只保留一套圣诞树演出：比 3 → 2 → 1 → 握拳。** 粒子依次拼出倒数数字，握拳瞬间白光炸开，长出会自转的圣诞树。早期做的漩涡 / 光环 / 光束三套常规特效收进了开关 `fx.classic`，默认关闭，画面里除了数字和树不会有别的东西。

| 手势 | 画面 |
|---|---|
| 比 3 / 2 / 1 | 粒子拼出数字 3 / 2 / 1 |
| ✊ 握拳 | 白光爆闪 → 圣诞树生成（树体 + 彩灯 + 树顶星 + 飘雪） |
| 树 12 秒后 | 自动回到「比 3」，可以接着再演一遍 |

> 数字按「伸出四指的根数」判定，拇指不参与计数；4.5 秒没认出来会自动往下走一格，不会卡死。
> 认不出来也能用键盘：`1`/`2`/`3` 喂数字，`空格` 喂握拳，`X` 手动推进。

---

## 特性

- **双识别后端**：YOLO pose（21 点手部关键点）或 MediaPipe，`auto` 模式自动选可用的那个
- **纯规则分类**：不依赖分类模型，靠关节夹角 + 手掌尺度判定，调试直观、无额外权重
- **手势防抖**：多帧投票 + 状态机，阈值边缘不会反复横跳
- **向量化粒子引擎**：SoA 内存布局，运行时不分配对象，2000+ 粒子不掉帧
- **持久发光层**：遮罩衰减做拖尾，无需保存历史帧
- **摄像头自动探测**：枚举设备 × 三种后端，实测选帧率最高的组合，运行中可热切换
- **左右分屏**：摄像头与粒子舞台各占一半，识别用同一张裁剪图，骨骼和画面里的手严丝合缝
- **圣诞树演出**：纯粒子构成，绕轴 3D 旋转带景深，数值全部随窗口自适应

---

## 环境要求

- Python **3.10+**（开发环境 3.12）
- 一个能用的摄像头（演示模式不需要）
- Windows / macOS / Linux 均可；Windows 下摄像头后端自动择优
- 可选：NVIDIA GPU + CUDA，用于 YOLO 后端实时推理

---

## 安装

```bash
git clone https://github.com/qingnianxfd/gesture-particles.git
cd gesture-particles

python -m venv .venv
# Windows
.venv\Scripts\activate
# macOS / Linux
source .venv/bin/activate

pip install -r requirements.txt
```

> **中文路径 / 用户名警告**：如果你的项目路径或用户名包含中文，MediaPipe 的 C++ 层可能报
> `The path does not exist: ...binarypb`。解决办法：把虚拟环境建在纯英文路径（例如
> `C:\Users\Public\gesture-venv`），代码目录可以不动。

可选：想要 GPU 加速的 YOLO 后端，先确认 CUDA 版本再装对应 torch：

```bash
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128
```

---

## 快速开始

```bash
python main.py
```

启动后会自动枚举摄像头，挑第一个能出画面的设备，并在左上角面板显示实际在用的设备与识别后端。

没有摄像头 / 想先看效果：

```bash
python main.py --demo              # 合成手驱动，不需要摄像头
python main.py --demo --christmas  # 直接看圣诞树演出
```

### 模型权重

仓库**不包含**训练好的 `hand_pose.pt`（二进制权重不进 Git）。两种用法：

1. **不准备权重**：`vision.backend: auto` 会自动回退到 MediaPipe，开箱即用（CPU 实时）。
2. **用 YOLO 后端**：按下文「自己训练权重」跑一遍，或在 `assets/models/` 放入你自己的 21 点手部 pose 权重。

程序会校验 `kpt_shape`：低于 21 点的权重（比如 COCO 人体 17 点）会被拒绝并提示，不会偷偷跑错。

---

## 快捷键

| 键 | 作用 |
|---|---|
| `1` / `2` / `3` | 给演出喂数字 1 / 2 / 3（手势认不出来时用；`fx.classic` 打开时是强制切特效） |
| `空格` | 给演出喂「握拳」 |
| `4` | 重新开始圣诞树演出 |
| `X` | 手动推进演出一步 |
| `0` | 取消演出，回到空白待机 |
| `C` | 切换到下一个摄像头 |
| `D` | 显示 / 隐藏手部骨架 |
| `H` | 显示 / 隐藏信息面板 |
| `S` | 截图到 `outputs/` |
| `F` | 全屏 |
| `ESC` / `Q` | 退出 |

---

## 命令行参数

```bash
python main.py --demo                        # 合成手演示
python main.py --list-cameras                # 列出可用摄像头编号后退出
python main.py --camera 1                    # 指定摄像头
python main.py --backend mediapipe           # 强制识别后端：auto / yolo / mediapipe
python main.py --gesture FIST                # 启动即锁定某个特效（仅 fx.classic 打开时有效）
python main.py --christmas                   # 启动即进圣诞树演出
python main.py --capture outputs/shots --capture-every 60 --duration 10   # 自动截图
python main.py --record outputs/demo.mp4     # 录制视频
```

`--demo` 是**无摄像头模式**：用合成手驱动，界面、特效、HUD 全都在，适合先看效果。

---

## 圣诞树演出

`config.yaml` 里的 `christmas.autostart: true`（默认）时启动即进倒数；也可以随时按 `4` 重开。按提示依次比手势：

1. 比 **3** 根手指 → 粒子飞入拼出数字 `3`
2. 比 **2** 根 → `2`
3. 比 **1** 根（食指）→ `1`
4. **握拳** → 白光炸开、冲击环扩散，粒子从地面向上长出圣诞树

- 数字按**伸出四指的根数**判定：3 根=`3`、2 根=`2`、1 根=`1`、全弯=`握拳`；拇指不参与计数
- 每步最多等 **4.5 秒**，超时自动往下走，不会卡死
- `X` 手动推进，`0` 取消，树 12 秒后自动回到「比 3」接着循环
- 树停留时长在 `config.yaml` 的 `christmas.duration` 调（默认 12 秒）

---

## 配置

所有可调参数集中在 `config.yaml`，改完重启生效。

```yaml
layout:
  split: true        # 左右分屏；false = 全屏叠加
  camera_ratio: 0.5  # 摄像头占窗口宽度的比例
  side: left         # left / right，摄像头放哪边

camera:
  index: auto        # auto / 0 / 1 / 2
  backend: auto      # auto / dshow / msmf
  dim: 0.32          # 摄像头亮度，越低粒子越突出

vision:
  backend: auto      # auto / yolo / mediapipe
  imgsz: 384         # 推理尺寸，需与训练一致
  conf: 0.35
  detect_every: 2    # 隔帧识别，靠追踪器插值补帧
  smooth_pose: 0.25  # 整手位移平滑（小=跟手紧）
  smooth_shape: 0.62 # 手指形状平滑（大=稳定）
  lost_grace: 0.45   # 丢手后粒子收尾时间

gesture:
  hold_frames: 4     # 投票帧数，误触多就调大
  angle_extended: 148
  thumb_min_ratio: 1.45

fx:
  classic: false     # 经典三特效（漩涡/光环/光束）开关；false = 只留圣诞树
  scale: 1.0         # 粒子大小
  quality: 1.0       # 粒子密度，卡顿就降到 0.6
  trail: 0.13        # 拖尾长度（大=拖尾短）

christmas:
  duration: 12.0     # 圣诞树停留时长（秒）
  autostart: true    # 启动即进 3-2-1 倒数
```

`fx.classic: true` 会打开早期的三套常规特效：✊ 握拳→吸积漩涡、🖐 张手→能量光环、☝️ 指向→指尖光束，和圣诞树演出并存（演出期间自动让位）。
单个效果的密度 / 颜色 / 速度在 `particles/effects.py` 对应效果类的 `__init__` 里；
圣诞树的树体、彩灯、雪花数量在 `particles/christmas.py` 的 `ChristmasTreeFX.ignite()` 里。

---

## 识别原理

```
摄像头帧
  → 21 点手部关键点（YOLO pose / MediaPipe）
  → 几何分析：关节夹角、掌心尺度、手掌朝向
  → 规则分类：握拳 / 张手 / 指向
  → 多帧投票防抖
  → 手势状态机（进入 / 保持 / 退出）
  → 粒子事件 + 锚点坐标
  → 粒子引擎与渲染合成
```

关键点顺序与 MediaPipe 手部拓扑一致：

```
0      手腕
1-4    拇指（CMC, MCP, IP, TIP）
5-8    食指（MCP, PIP, DIP, TIP）
9-12   中指
13-16  无名指
17-20  小指
```

**手指伸直判定**：`∠(MCP-PIP-TIP) > 148°`，且指尖比 PIP 离手腕更远。

**手势规则**（优先级从高到低）：

- `POINT`：只有食指伸直
- `PALM`：四指全伸（拇指另算）
- `FIST`：四指全弯
- 其余为 `NONE`，不触发特效

**防抖**：最近 4 帧里至少 3 帧同意才切换手势。

---

## 自己训练权重

数据集：[ultralytics hand-keypoints](https://docs.ultralytics.com/zh/datasets/pose/hand-keypoints/)（18776 训练 / 7992 验证，每只手 21 点）。

```bash
# 1. 装 ultralytics
pip install ultralytics

# 2. 下载数据集（传 hand-keypoints.yaml 时 ultralytics 会自动下载）
# 3. 训练
python tools/train_hand_pose.py --model yolo11s-pose.pt --data hand-keypoints.yaml --epochs 26 --batch 32 --workers 6 --imgsz 384 --pose 20 --close-mosaic 6 --project runs --name hand_pose_v5
```

训完脚本会自动把 `best.pt` 复制到 `assets/models/hand_pose.pt` 并打印 `kpt_shape`。

### 两个必须知道的坑

**1. `flip_idx` 必须按 MediaPipe 拓扑写**

```yaml
flip_idx: [0, 1, 2, 3, 4, 17, 18, 19, 20, 13, 14, 15, 16, 9, 10, 11, 12, 5, 6, 7, 8]
```

水平翻转（`fliplr`，默认 0.5 概率）是 pose 训练标配增强。`flip_idx` 写错时，
翻转后的样本关键点会错位，模型学到"指尖偏短"的错误形状：训练集 mAP 看着还行，
实际手势判定大面积出错。

**2. 训练关闭 AMP**

`--amp` 不要开。ultralytics 的 AMP 自检会去 GitHub 下 coco8 小数据集，网络不通时会永久卡在
`running Automatic Mixed Precision (AMP) checks`。脚本默认已关。

### 评估端到端准不准

关键点 mAP 高不代表手势判得准，所以仓库带了一个"用预测关键点再算一次手势"的脚本：

```bash
python tools/eval_gesture_accuracy.py --weights assets/models/hand_pose.pt --split val --n 2000 --imgsz 384
```

它会打印：检出率、手势判定一致率、指尖误差（相对手掌尺度归一）、主要混淆类型。

---

## 目录结构

```
gesture-particles/
├── main.py                 主循环：采集 → 识别 → 手势 → 粒子 → 渲染
├── config.yaml             全部可调参数
├── run.bat / run_demo.bat  Windows 启动脚本
├── requirements.txt
├── core/
│   ├── camera.py           摄像头枚举、后端择优、镜像与缩放
│   └── config.py           配置加载（点号路径取值）
├── vision/
│   ├── detector.py         YOLO / MediaPipe 双后端
│   ├── gesture.py          几何分析、规则分类、投票防抖
│   ├── tracker.py          手部追踪、位置/形状分离平滑
│   └── synthetic.py        合成手（演示与自检）
├── particles/
│   ├── effects.py          三套粒子效果 + 冲击波 + 底光
│   ├── christmas.py        3-2-1 倒数 + 圣诞树演出
│   ├── bigdigit.py         字符点阵采样
│   └── palette.py          配色表与发光精灵
├── render/
│   ├── renderer.py         发光层合成、骨架、光环
│   └── hud.py              信息面板
├── tools/
│   ├── train_hand_pose.py       训练手部 pose 权重
│   ├── eval_gesture_accuracy.py 端到端手势一致率评估
│   ├── verify_hand_pose.py      权重可视化验证
│   ├── camera_check.py          摄像头与识别链路自检
│   ├── camera_probe.py          逐设备测真实帧率
│   ├── showcase_christmas.py    离屏跑演出并存图
│   ├── shot_split_tree.py       分屏构图检查
│   ├── debug_digit.py           数字点阵采样检查
│   ├── selftest.py              合成手验证分类器
│   ├── bench_fade.py / bench_render.py  渲染基准
│   └── profile_run.py           性能热点分析
└── assets/models/          权重放这里（不入库）
```

---

## 性能

1280×720、约 2000 粒子，实测 104–142 FPS（纯渲染）；接真摄像头后端到端 45–60 FPS。

关键优化点，改代码时别改回去：

- 拖尾衰减用「黑色半透明遮罩叠加」而非整屏 `BLEND_RGB_SUB`：6.1 ms → 0.9 ms
- 粒子精灵查表（LUT），免掉逐粒子的字典查找与边界裁剪
- 粒子用 SoA numpy 数组更新，热路径不分配对象
- HUD 文本 5 Hz 刷新，不每帧渲染字体
- 摄像头后端实测择优（同一台机器 DSHOW 与 MSMF 可差 3 倍）
- `detect_every: 2` 隔帧识别，中间帧由追踪器补

---

## 常见问题

**杀软报 `Trojan/Python.ShellLoader`**

pip 安装时生成的 `.pyc` 字节码缓存被启发式命中的误报，本项目没有可执行文件、没有下载器、没有网络回连。
判断依据：报毒路径在 `...\pyc-cache\...\Lib\site-...`，触发进程是 `python.exe -m pip install ...`。加白名单即可。

**MediaPipe 报 `The path does not exist: ...binarypb`**

中文路径问题，把虚拟环境（或整个项目）放到纯英文路径。

**摄像头打不开 / 开错**

多半被其他程序占用（微信、会议软件、浏览器）。关掉后重试，按 `C` 轮换，或 `--list-cameras` 看设备列表。
如果挑到了虚拟摄像头（OBS 等），按 `C` 切到真摄像头。

**画面卡**

先把 `fx.quality` 降到 0.6；还卡就关骨架显示、把窗口降到 1280×720 以下。

**手势识别不灵**

- 先确认画面不是全黑：镜头挡板未开、环境太暗时，什么都识别不到
- 掌心朝镜头，别逆光；手要完整进画面，掌心约占画面 1/5
- 张手时五指分开，别并太拢
- 误触多：`hold_frames` 调 6，`angle_extended` 调 155

---

## 贡献

Issue 和 PR 都欢迎。提 PR 前建议先跑一遍：

```bash
python tools/selftest.py     # 规则分类器自检
python main.py --demo        # 主循环能跑
```

涉及识别逻辑的改动，请同时说明对 `eval_gesture_accuracy.py` 结果的影响。

---

## 许可

MIT License，可自由用于个人与商业项目，保留版权声明即可。

## 致谢

- [Ultralytics YOLO](https://github.com/ultralytics/ultralytics) —— pose 训练与推理
- [MediaPipe](https://github.com/google-ai-edge/mediapipe) —— 手部关键点
- [pygame](https://www.pygame.org/) / [OpenCV](https://opencv.org/) / [NumPy](https://numpy.org/)
