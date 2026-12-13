# 模型权重

> 本仓库不提交二进制权重（`.gitignore` 已排除 `*.pt` / `*.onnx` / `*.engine`）。
> `vision.backend: auto` 在找不到权重时会自动回退到 MediaPipe，不装权重也能直接用。

## 权重规格

如果能自己训一个，放本目录下命名 `hand_pose.pt`，规格应该是：

| 项目 | 值 |
|---|---|
| 任务 | ultralytics pose |
| kpt_shape | `[21, 3]`，顺序 = MediaPipe 手部拓扑（0 手腕、1-4 拇指、5-8 食指…17-20 小指） |
| 推荐骨干 | `yolo11s-pose.pt`（比 n 稳，比 m 快） |
| 数据集 | ultralytics hand-keypoints，18776 训练 / 7992 验证 |
| 推荐参数 | 26 轮、batch 32、imgsz 384、FP32、`pose=20`、`close_mosaic=6` |

## 怎么用

放好 `hand_pose.pt` 后，`config.yaml` 里 `vision.backend: auto` 就会优先用 YOLO，
信息面板第 4 行会显示 `识别 yolo`。

强制后端：

```bash
python main.py --backend yolo
python main.py --backend mediapipe
```

## 训练

```bash
python tools/train_hand_pose.py \
  --model yolo11s-pose.pt \
  --data hand-keypoints.yaml \
  --epochs 26 --batch 32 --workers 6 --imgsz 384 \
  --pose 20 --close-mosaic 6 \
  --project runs --name hand_pose_v5
```

训完脚本自动把 `best.pt` 复制回本目录，并打印 `kpt_shape` 确认是 21 点。

## 参考训练结果

`yolo11s-pose`，26 轮 / 全量 18776 张 / `imgsz 384` / `pose=20`，RTX 5070 Ti Laptop（12G）：

| 指标 | 值 |
|---|---|
| Box mAP50 / mAP50-95 | 0.987 / 0.880 |
| Pose mAP50 / mAP50-95 | **0.848 / 0.694** |
| 检出率 | 100%（val 2000 张） |
| 端到端手势一致率 | **80.14%** |
| 指尖误差中位数 | 0.098（相对手掌尺度归一） |
| 单帧推理 | 1.2 ms（384、FP32、batch=1） |

剩下的 20% 错判高度集中：真值“无”的 300 张里 248 张被判成“张手”——非标准手势和标准张手
在“只看手指夹角”的规则下本来就不可分；另外“指向”只有 75 个样本，单个指节点抖一点就掉。
用 63 组阈值组合扫过一遍（`tools/tune_gesture.py`），最好只到 80.39%，说明**调阈值已到顶**，
继续提精度得换 `yolo11m-pose`，或在关键点后接一个小型分类头。

## 注意

- **别放 17 点的 `yolo11n-pose.pt`**：只到手腕，判定不了手指。detector 会拒绝并提示。
- **`flip_idx` 必须对**：数据集 yaml 里要按 MediaPipe 拓扑写
  `[0,1,2,3,4,17,18,19,20,13,14,15,16,9,10,11,12,5,6,7,8]`。
  写错（比如把 thumb_ip 和 thumb_tip 互换）时，水平翻转增强会把一半样本的指尖标签弄反，
  训练损失看着正常，实际指尖偏短、手势判定大面积出错。
- 训练必须关 AMP（默认已关），否则会卡在 AMP 自检的 coco8 下载。
- 数据集与训练输出都建议放纯英文路径，中文路径下 OpenCV 读写会失败。
- 推理的 `imgsz` 要和训练一致（推荐 384），不一致会掍精度。
