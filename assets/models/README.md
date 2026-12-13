# 模型权重

> **本仓库不包含 `*.pt` 权重文件**（`.gitignore` 已排除 `*.pt` / `*.onnx` / `*.engine`）。
> 需要 `hand_pose.pt`，或遇到其他技术问题，请邮件联系：**wanttosee@qq.com**

## 权重规格

`hand_pose.pt` 是本地训练出来的 21 点手部 pose 权重。

| 项目 | 值 |
|---|---|
| 任务 | ultralytics pose |
| kpt_shape | `[21, 3]`，顺序 = MediaPipe 手部拓扑（0 手腕、1-4 拇指、5-8 食指…17-20 小指） |
| 起训权重 | `yolo11s-pose.pt`（COCO 17 点，迁移后重训 21 点） |
| 数据 | ultralytics hand-keypoints，18776 训练 / 7992 验证（全量） |
| 训练 | 26 轮、batch 32、imgsz 384、FP32、RTX 5070 Ti Laptop 12G |

## 怎么用

把 `hand_pose.pt` 放到本目录，`config.yaml` 里 `vision.backend: auto` 就会优先用 YOLO，
面板第 4 行会显示 `识别 yolo`。

强制后端：

```bat
"C:\Users\Public\gesture-venv\Scripts\python.exe" main.py --backend yolo
"C:\Users\Public\gesture-venv\Scripts\python.exe" main.py --backend mediapipe
```

## 重训

```bat
"C:\Users\Public\gesture-venv\Scripts\python.exe" tools\train_hand_pose.py ^
  --model yolo11s-pose.pt ^
  --data C:\Users\Public\gesture-datasets\hand-keypoints\data_full.yaml ^
  --epochs 26 --batch 32 --workers 6 --imgsz 384 --pose 20 --close-mosaic 6 ^
  --name hand_pose_v5
```

训完脚本自动把 `best.pt` 复制回本目录，并打印 `kpt_shape` 确认是 21 点。

## 注意

- **别放 17 点的 `yolo11n-pose.pt`**：只到手腕，判定不了手指。detector 会拒绝并提示。
- **`flip_idx` 必须对**：数据集三个 yaml 里的 `flip_idx` 要按 MediaPipe 拓扑写
  `[0,1,2,3,4,17,18,19,20,13,14,15,16,9,10,11,12,5,6,7,8]`。
  写错（比如把 thumb_ip 和 thumb_tip 互换）时，水平翻转增强会把一半样本的指尖标签弄反，
  训练集 mAP 看着不低，实际指尖偏短、手势判定大面积出错。
- 训练必须关 AMP（默认已关），否则会卡在 AMP 自检的 coco8 下载。
- 数据集在 `C:\Users\Public\gesture-datasets\hand-keypoints`（英文路径，中文路径下 OpenCV 读图会炸）。
- 重训输出在 `C:\Users\Public\gesture-runs\<name>`，脚本自动复制 best.pt 回来。
- 推理的 `imgsz` 要和训练一致（当前 384），否则精度会掍。
