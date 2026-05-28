import warnings
warnings.filterwarnings('ignore')
from ultralytics import YOLO

if __name__ == '__main__':
    # 1. 建议直接加载 .pt 文件进行微调，不要先加载 .yaml
    # 如果 Person_old.pt 是基于 yolov8n/11n 训练的，直接加载它即可
    try:
        model = YOLO('weights/yolo11n.pt')
    except:
        print("未找到预训练权重，使用官方权重开始训练")
        model = YOLO('weights/yolo11n.pt')  # 推荐使用官方预训练权重作为起点，比纯 yaml 从头训练效果好

    results = model.train(
        data='yaml/Glasses.yaml',

        # --- 基础训练参数 ---
        epochs=150,  # 建议稍微加大，配合 patience 使用
        patience=50,  # 如果50轮内精度没有提升，提前停止
        batch=16,  # 如果显存允许(如3060以上)，建议改为 32 或 64，Batch Norm 会更稳定
        imgsz=640,
        device=0,
        workers=8,

        optimizer='auto',  # 让 YOLO 自动选择 (通常是 AdamW)
        amp=False,  # 混合精度, 小模型不要开！！！
        cos_lr=True,

        # --- 数据增强---

        hsv_h=0.02,
        hsv_s=0.4,
        hsv_v=0.4,
        degrees=0.0,  # 旋转
        flipud=0.0,   #

        # --- 缓存设置 ---
        cache=False,  # 如果你内存(RAM)大于 32G，改为 True 可以极大加速训练

        # --- 高级技巧 ---
        #close_mosaic=10,  # 最后 10 个 epoch 关闭马赛克增强。这能让模型在最后阶段看到更真实的图片，提升 mAP
    )