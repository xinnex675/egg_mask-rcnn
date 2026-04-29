# Egg Mask R-CNN
鸡蛋实例分割项目，核心模型是 `torchvision` 的 `Mask R-CNN (ResNet50-FPN)`。
## 运行识别命令

使用best权重做识别：

识别test目录：

```bash
python predict.py \
  --config configs/stage3.yaml \
  --weights model/best.pth \
  --input test/ \
  --output outputs/
```



