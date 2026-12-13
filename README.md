# 手势粒子交互 · Gesture Particles

摄像头识别手势，不同手势触发不同粒子特效。Python 桌面端，实时 60 FPS。

当前版本做三个核心效果，外加一个圣诞树演出：

| 手势 | 效果 | 说明 |
|---|---|---|
| ✊ 握拳 | **吸积漩涡** | 粒子沿三条旋臂绕掌心旋转并螺旋落入中心，外圈紫、内圈白热 |
| 🖐 张手 | **能量光环** | 双层金环绕掌旋转 + 放射光线 + 两侧光翼 |
| ☝️ 指向 | **指尖光束** | 指尖等离子核心 + 定向粒子束 + 拖尾流光 |

### 🎄 圣诞树演出（按 `4`）

比出 **3 → 2 → 1 → 握拳**，屏幕依次用粒子拼出倒数数字，握拳瞬间白光炸开，
粒子从地面向上汇聚成一棵会自转的圣诞树：锥形树体 + 螺旋彩灯 + 树顶星芒 + 全屏飘雪。

- 数字按伸出四指的根数判定：3 根=`3`、2 根=`2`、1 根（食指）=`1`、全弯=`握拳`
- 拇指不参与计数，比"3"时拇指张不张都认
- 每步最多等 4.5 秒，超时自动往下走，不会卡死
- `X` 手动推进一格（手势认不出来时用），`0` 取消演出
- `main.py --christmas` 可以启动直接进演出，方便录屏

---

## 一、怎么运行

双击 `run.bat`（摄像头模式），或 `run_demo.bat`（不用摄像头的演示模式）。

命令行：

```bat
cd /d "项目目录"
"C:\Users\Public\gesture-venv\Scripts\python.exe" main.py
```

> 为什么用 `C:\Users\Public\gesture-venv` 而不是项目里的 `.venv`：
> MediaPipe 的 C++ 层读取模型文件时不支持中文路径，而当前用户目录是中文名（周志鹏），
> 所以运行环境放在纯英文目录，项目代码仍可放在中文路径下。

### 快捷键

| 键 | 作用 |
|---|---|
| `1` / `2` / `3` | 强制切到 握拳 / 张手 / 指向 特效（调参数时不用一直做手势） |
| `4` | 开始圣诞树演出（比 3-2-1 再握拳） |
| `X` | 手动推进演出一步 |
| `0` | 取消强制、取消演出，回到自动识别 |
| `C` | 切换下一个摄像头（笔记本内置 / 外接 / 虚拟摄像头） |
| `D` | 显示 / 隐藏手部骨架 |
| `H` | 显示 / 隐藏左上角面板 |
| `S` | 截图到 `outputs/` |
| `F` | 全屏 |
| `ESC` / `Q` | 退出 |

### 命令行参数

```bat
python main.py --demo                     :: 合成手演示
python main.py --list-cameras             :: 只列出本机可用摄像头编号，然后退出
python main.py --camera 1                 :: 指定摄像头
python main.py --gesture FIST             :: 启动即锁定某个特效
python main.py --backend mediapipe        :: 强制识别后端
python main.py --capture outputs\shots --capture-every 60 --duration 10   :: 自动截图
python main.py --record outputs\demo.mp4  :: 录制 mp4
python main.py --christmas                :: 启动即进圣诞树演出（录屏用）
python tools\showcase_christmas.py        :: 离屏跑一遍演出，按关键时刻存图
```

### 摄像头怎么选

程序启动时会自动枚举 0~3 号设备，挑**第一个能出画面**的用，并在面板上显示实际在用的设备：

```
[camera] 自动检测到：[0, 1]
[camera] 使用 #0 · MSMF 28fps（按 C 切换下一个）
```

- 想固定用某个：`config.yaml` 里 `camera.index: 1`（或 `--camera 1`）
- 想永远自动挑：`camera.index: auto`（默认）
- 运行中想换：按 `C`，按编号顺序轮换，切换时粒子会清空重来
- 先看看有几个设备：`python main.py --list-cameras` 或 `python tools/camera_probe.py`（后者还会量每个设备的真实帧率）

`camera.backend: auto` 会同时试 DirectShow / MediaShow / 默认三种后端，实测挑帧率最高的那个——
同一台机器上这两个后端能差 3 倍（本机 DSHOW 10 FPS、MSMF 28 FPS），所以别写死。

---

## 二、识别原理

```
摄像头帧
  → 手部 21 关键点（YOLO pose 或 MediaPipe）
  → 几何分析：手指关节夹角、掌心尺度、朝向
  → 规则分类：握拳 / 张手 / 指向
  → 多帧投票防抖
  → 手势状态机（进入 / 保持 / 退出）
  → 粒子事件 + 锚点坐标
  → 粒子引擎与合成
```

关键点顺序与 MediaPipe 手部拓扑一致：

```
0 手腕
1-4   拇指（CMC, MCP, IP, TIP）
5-8   食指（MCP, PIP, DIP, TIP）
9-12  中指
13-16 无名指
17-20 小指
```

**手指伸直判定**：`∠(MCP-PIP-TIP) > 148°` 且 指尖离手腕比 PIP 更远。
**手势规则**（命中优先级从高到低）：

- `POINT`：只有食指伸直
- `PALM`：四指全伸（拇指另算）
- `FIST`：四指全弯
- 其余为 `NONE`，不触发特效

**防抖**：最近 4 帧里至少 3 帧同意才切换，避免阈值边缘反复横跳。

---

## 三、关于 YOLO

`vision/detector.py` 里有两个后端，接口一致：

- `YoloHandPoseDetector`：ultralytics YOLO，读 21 点手部 pose 权重
- `MediaPipeHandDetector`：开箱即用，CPU 实时

**权重已经本地训练好了**：`assets/models/hand_pose.pt`（21 点，`kpt_shape: [21, 3]`）。
在 ultralytics [hand-keypoints 数据集](https://docs.ultralytics.com/zh/datasets/pose/hand-keypoints/)
（18776 训练 / 7992 验证）上从 `yolo11n-pose.pt` 迁移训练，20 轮、8000 张子集、RTX 5070 Ti 上 27 分钟：

| 指标 | Box | Pose |
|---|---|---|
| mAP50 | 0.986 | **0.760** |
| mAP50-95 | 0.858 | 0.556 |
| 单帧推理 | — | 18.6 ms（FP32）/ 45.9 FPS 端到端（FP16） |

`vision.backend: auto` 会自动优先用 YOLO，`--backend mediapipe` 可强制切回。
低于 21 点的权重（比如官方 `yolo11n-pose.pt` 的 COCO 人体 17 点）会被拒绝并提示，不会崩。

重训 / 加训（权重、数据集都在本机，不用再下载）：

```bat
:: 全量 18776 张、50 轮（更准，约 2 小时）
"C:\Users\Public\gesture-venv\Scripts\python.exe" tools\train_hand_pose.py ^
  --data C:\Users\Public\gesture-datasets\hand-keypoints\data.yaml ^
  --epochs 50 --batch 24 --workers 8 --name hand_pose_full

:: 用现有权重续训
"C:\Users\Public\gesture-venv\Scripts\python.exe" tools\train_hand_pose.py ^
  --data C:\Users\Public\gesture-datasets\hand-keypoints\data_subset.yaml ^
  --epochs 10 --batch 24 --workers 8 --name hand_pose_sub --resume
```

训练输出在 `C:\Users\Public\gesture-runs\<name>`（英文路径，避免 OpenCV 写图中文字符失败），
脚本结束会自动把 `best.pt` 复制成 `assets/models/hand_pose.pt`。

验证权重：`python tools\verify_hand_pose.py --n 3`，会在 `C:\Users\Public\gesture-runs\verify\` 画好 21 点骨架。

> 注意：训练一定关 AMP（`--amp` 不开）。ultralytics 的 AMP 自检会去 GitHub 下 coco8 小数据集，
> 网络不通时会永久卡在 "running Automatic Mixed Precision (AMP) checks"。

> 装 ultralytics 时如果杀软报警（`Trojan/Python.ShellLoader` 之类），基本都是 pip 引导代码的启发式误报，
> 详见下面「常见问题」。

---

## 四、目录结构

```
gesture-particles/
├── main.py                 主循环：采集 → 识别 → 手势 → 粒子 → 渲染
├── config.yaml             所有可调参数
├── run.bat / run_demo.bat  启动脚本
├── core/
│   ├── camera.py           摄像头采集、镜像、缩放；演示模式背景
│   └── config.py           配置加载与点号取值
├── vision/
│   ├── detector.py         YOLO / MediaPipe 两个识别后端
│   ├── gesture.py          几何分析 + 规则分类 + 投票防抖
│   ├── tracker.py          手部追踪、平滑、丢手处理
│   └── synthetic.py        合成手（演示 + 自检用）
├── particles/
│   ├── effects.py          三套粒子效果 + 冲击波 + 底光
│   ├── christmas.py        3-2-1 倒数 + 圣诞树演出
│   ├── bigdigit.py         字符点阵采样（数字粒子化）
│   └── palette.py          配色表与发光精灵
├── render/
│   ├── renderer.py         发光层合成、骨架、光环
│   └── hud.py              FPS / 手势 / 粒子数面板
├── tools/
│   ├── selftest.py         合成手验证分类器
│   ├── camera_check.py     摄像头与识别链路自检
│   ├── camera_probe.py     逐个设备测分辨率与真实帧率
│   ├── eval_gesture_accuracy.py  端到端手势一致率评估
│   ├── train_hand_pose.py  YOLO 手部关键点训练
│   ├── verify_hand_pose.py 权重可视化验证
│   ├── showcase_christmas.py     离屏跑演出并存图
│   ├── debug_digit.py      数字点阵采样检查
│   ├── bench_render.py     渲染基准
│   └── profile_run.py      性能热点分析
└── assets/models/          模型权重放这里（不上传仓库）
```

---

## 五、常用调参

改 `config.yaml`，重启生效。

```yaml
camera:
  dim: 0.32          # 摄像头亮度，越低粒子越突出
  mirror: true       # 镜像

vision:
  imgsz: 384         # 推理尺寸，要和训练时一致
  smooth_pose: 0.25  # 整手位移平滑，小=跟手紧
  smooth_shape: 0.62 # 手指形状平滑，大=稳定
  lost_grace: 0.45   # 丢手后粒子收尾时间

gesture:
  hold_frames: 4     # 投票帧数，误触多就调大
  angle_extended: 148
  thumb_min_ratio: 1.45

fx:
  scale: 1.0         # 粒子整体大小
  quality: 1.0       # 粒子密度，卡就降到 0.6
  trail: 0.13        # 拖尾长度，大=拖尾短

christmas:
  duration: 12.0     # 圣诞树停留时长（秒）
```

单个效果的数量/颜色/速度在 `particles/effects.py` 各效果类的 `__init__` 里：

- `VortexEffect.rate` 生成速率、`omega` 旋臂强度、`infall` 向心速度
- `AuraEffect.ring_rate / ray_rate / wing_rate` 三层结构的密度
- `BeamEffect.trail_rate / beam_rate / ion_rate`
- `ChristmasTreeFX.ignite()` 里的 `n_body / n_light / n_snow` 控制树体、彩灯、雪花数量

---

## 六、常见问题

**1. 杀软报 `Trojan/Python.ShellLoader`**

这是 pip 执行时生成的 `.pyc` 字节码缓存被启发式命中的典型误报，项目本身没有可执行文件、
没有下载器、没有网络回连。判断依据：报毒路径在 `...\pyc-cache\...\Lib\site-...` 下，
触发进程命令行是 `python.exe -m pip install ...`。把这个目录加白名单即可。
本项目运行时不会触发——只有装包时才会。

**2. MediaPipe 报 `The path does not exist: ...binarypb`**

文件名存在但打不开，是中文路径导致 C++ 层读不到。用英文路径的解释器运行，
或者把整个 `.venv` 复制到纯英文目录。

**3. 摄像头打不开 / 开错**

被其他程序占用（微信、腾讯会议、浏览器）。关掉后重试，按 `C` 换一个，或 `--list-cameras` 看有哪些设备。
程序默认会自动挑第一个能用的；如果挑到的是虚拟摄像头（OBS、会议软件），按 `C` 轮换到真摄像头。

**4. 画面卡**

先把 `fx.quality` 降到 0.6；还卡就关掉 `debug.show_skeleton`、把窗口调到 1280×720 以下。

**5. 手势识别不灵**

- 先看画面是不是全黑：镜头被遮挡（防窥挡板）或环境太暗，摄像头帧平均亮度只有个位数时
  MediaPipe 什么都看不到。开灯 / 打开挡板再看面板第 2 行有没有 `手势` 变化。
- 光线不足：掌心朝向镜头，别逆光
- 离镜头太近：手要完整进画面，掌心约占画面 1/5
- 手指并太拢：张手时把五指分开
- 误触多：`hold_frames` 调到 6，`angle_extended` 调到 155

---

## 七、性能

1280×720、约 2000 粒子，本机实测 104–142 FPS（纯渲染），接上真摄像头后端到端 45–60 FPS。

关键优化：

- 拖尾衰减从「整屏 `BLEND_RGB_SUB`」改成「黑色半透明遮罩叠加」，6.1 ms → 0.9 ms
- 粒子精灵查表（320 项 LUT），去掉每个粒子的字典查找与边界裁剪
- 粒子用 SoA numpy 数组更新，运行时不分配对象
- HUD 文本 5 Hz 刷新，不再每帧渲染 5 次字体
- 摄像头后端自动实测择优（DSHOW 10 FPS → MSMF 28 FPS，端到端 9.7 → 40 FPS）
- `vision.detect_every: 2` 隔帧识别，识别耗时减半，靠追踪器插值补中间帧

---

## 八、模型权重说明

本仓库**不包含训练好的权重**（`*.pt` / `*.onnx` / `*.engine` 已在 `.gitignore` 中排除）。
需要 `assets/models/hand_pose.pt` 或有其他技术问题，请邮件联系：**wanttosee@qq.com**
