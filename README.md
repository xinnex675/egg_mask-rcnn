# Egg Mask R-CNN

这是一个按你当前真实数据集重新设计的鸡蛋实例分割项目，核心模型是 `torchvision` 的 `Mask R-CNN (ResNet50-FPN)`。

这次不是简单的“两阶段硬拆”，而是按你数据本身的难度做成了三阶段：

1. `eggs` 作为基础识别阶段
2. `eggs_dense_tiles_v1` 作为中密度强化阶段
3. `eggs_occlusion_v2` + `eggs_dense_tiles_v1` 作为高重叠强化阶段

## 数据理解

你当前仓库里的主要训练数据有这几套：

- `data/eggs`
  低密度基础集，`640x640` 为主，平均每张约 `1.3` 个实例。
  但它不是单类，而是 `egg / egg-chicken / egg-chicken-crack / egg-duck / egg-duck-crack` 这 5 类。
- `data/eggs_dense_tiles_v1`
  中密度切片集，`1024x1024`，平均每张约 `6.4` 个实例。
- `data/eggs_occlusion`
  原始高遮挡大图集，平均每张约 `19.6` 个实例，分辨率高而且波动大。
- `data/eggs_occlusion_v2`
  更适合作为高重叠训练主力，平均每张约 `47.8` 个实例，难度最高。

## 这次重设计的重点

- 把 `egg*` 类统一合并成单类 `egg`
  这样 `data/eggs` 可以直接作为鸡蛋识别预训练数据用，不会和后面的单类数据冲突。
- 支持多数据源训练
  第三阶段可以同时喂 `eggs_occlusion_v2` 和 `eggs_dense_tiles_v1`。
- 保留在线重叠增强
  但不再把它当成唯一办法，而是和真实高重叠数据一起用。
- 默认配置偏向 RTX 5060
  以 `AMP + batch_size 2/4 + max_size 768/1024/1280` 为主，兼顾速度和显存。

## 三阶段方案

### 阶段 1：基础识别

配置文件：`configs/stage1.yaml`

数据：

- `data/eggs/train`
- `data/eggs/val`

目的：

- 先学会鸡蛋外观、边界和基础掩码能力。
- 把 `egg*` 五类统一映射成一个 `egg`。

建议命令：

```bash
python train.py --config configs/stage1.yaml
```

### 阶段 2：中密度强化

配置文件：`configs/stage2.yaml`

数据：

- `data/eggs_dense_tiles_v1/train`
- `data/eggs_dense_tiles_v1/val`

目的：

- 从“单个或少量鸡蛋”过渡到“同图多个鸡蛋”。
- 让模型适应更小的实例、更密集的分布和 1024 切片尺度。

建议命令：

```bash
python train.py --config configs/stage2.yaml
```

### 阶段 3：高重叠强化

配置文件：`configs/stage3.yaml`

数据：

- 主训练：`data/eggs_occlusion_v2/train`
- 辅助训练：`data/eggs_dense_tiles_v1/train`
- 验证：`data/eggs_occlusion_v2/val`

目的：

- 强化高度遮挡、密集接触、实例边界黏连场景。
- 同时保留一部分 dense tiles，避免模型只记住最极端场景。

建议命令：

```bash
python train.py --config configs/stage3.yaml
```

## 一键训练

如果你想从阶段 1 一直顺序训练到阶段 3，可以直接运行：

```bash
python train.py --config configs/stage1.yaml && \
python train.py --config configs/stage2.yaml && \
python train.py --config configs/stage3.yaml
```

说明：

- `stage2.yaml` 默认会接着读取 `outputs/stage1_base/best.pth`
- `stage3.yaml` 默认会接着读取 `outputs/stage2_dense/best.pth`
- 所以前一阶段完成后，后一阶段会自动继续 fine-tune

## 为什么暂时不把 `eggs_occlusion` 直接放主流程

`eggs_occlusion` 的图像分辨率跨度很大，而且很多图是超大图，直接拿它做主训练会让显存和吞吐更不稳定。现在更稳的做法是：

- 主流程先用 `eggs_occlusion_v2`
- 后续如果第三阶段结果已经不错，再把 `eggs_occlusion` 做成可选第四阶段或专项评估集

如果你愿意，下一步我可以继续把它补成 `stage4_fullres.yaml`。

## 数据检查

基础集可视化：

```bash
python check_dataset.py \
  --images data/eggs/train/images \
  --annotations data/eggs/train/annotations.json \
  --include-categories egg egg-chicken egg-chicken-crack egg-duck egg-duck-crack \
  --output outputs/check_eggs
```

高重叠集可视化：

```bash
python check_dataset.py \
  --images data/eggs_occlusion_v2/train/images \
  --annotations data/eggs_occlusion_v2/train/annotations.json \
  --include-categories egg \
  --output outputs/check_occlusion_v2
```

## 运行识别命令

推荐使用第三阶段训练得到的权重做识别：

识别整个图片目录：

```bash
python predict.py \
  --config configs/stage3.yaml \
  --weights outputs/stage3_occlusion/best.pth \
  --input test/ \
  --output outputs/predict_stage3
```

如果你想测试单张图片，也可以把 `--input` 指向单个文件：

```bash
python predict.py \
  --config configs/stage3.yaml \
  --weights outputs/stage3_occlusion/best.pth \
  --input test/2026-4-27.jpg \
  --output outputs/predict_single
```

说明：

- `--config`：推理时使用的配置文件
- `--weights`：训练完成后导出的模型权重
- `--input`：可以是单张图片，也可以是图片目录
- `--output`：保存识别结果图的输出目录
- 运行后终端会逐张打印 `图片名: 鸡蛋数量`
- 输出目录里除了识别结果图，还会额外生成 `counts.json`，保存每张图识别出的鸡蛋数量

例如输出会类似这样：

```text
3.jpg: 12
demo_01.jpg: 27
Saved visualized predictions to outputs/predict_stage3
Saved egg counts to outputs/predict_stage3/counts.json
```

## 运行提醒

- 当前代码支持直接运行 `python train.py` 和 `python predict.py`。
- 如果你之后想把 `eggs_occlusion` 也纳入主流程，我建议再加一个第四阶段，而不是硬塞进第三阶段。
- `data/eggs/test/_annotations.coco.json` 里的类别和前面训练集不完全一致，建议它先作为推理可视化集，不要直接拿来做核心验证指标。
