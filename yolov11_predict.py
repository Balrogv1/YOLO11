from ultralytics import YOLO
import cv2
import os

# --- 配置您的文件路径 ---
# 模型权重文件路径
model_weights_path = 'runs/detect/glasses1/weights/best.pt'
# model_weights_path = 'runs/detect/train14/weights/best.pt'
# 要预测的图片路径
image_path = 'data/glasses/2.jpg'

# 确保输出目录存在
output_dir = 'runs/detect/predict_custom_model'
os.makedirs(output_dir, exist_ok=True)

print(f"尝试加载模型: {model_weights_path}")
print(f"尝试预测图片: {image_path}")

try:
    # 1. 加载您训练好的YOLO模型
    model = YOLO(model_weights_path)
    print("模型加载成功！")

    # 2. 对图片进行预测
    results = model.predict(
        source=image_path,
        conf=0.8,
        iou=0.2,
        save=True,
        show=True,
        project='runs/detect',
        name='predict_custom_model',
        exist_ok=True,
        device = 0,
    )

    print("\n预测完成！")

    # 3. 解析和处理预测结果
    for r in results:
        # 打印检测到的框数量
        print(f"在 {r.path} 中检测到 {len(r.boxes)} 个目标。")

        # 遍历每个检测到的对象
        for box in r.boxes:
            # 边界框坐标 (xmin, ymin, xmax, ymax)
            x1, y1, x2, y2 = box.xyxy[0].cpu().numpy().astype(int)

            # 置信度
            confidence = box.conf[0].cpu().numpy()

            # 类别ID
            class_id = int(box.cls[0].cpu().numpy())

            # 类别名称
            class_name = model.names[class_id]

            print(f"  - 类别: {class_name}, 置信度: {confidence:.2f}, 框: [{x1}, {y1}, {x2}, {y2}]")
    cv2.waitKey(0)
except FileNotFoundError:
    print(f"错误: 找不到文件。请检查路径 '{model_weights_path}' 或 '{image_path}' 是否正确。")
except Exception as e:
    print(f"发生错误: {e}")
    print("请确保您的模型权重文件 'best.pt' 是有效的YOLO模型，并且 'ultralytics' 库已正确安装。")