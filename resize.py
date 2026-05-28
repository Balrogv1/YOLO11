from ultralytics import YOLO
import os

# 加载模型
model = YOLO('ultralytics/cfg/models/11/yolo11n.yaml')

# 打印模型配置文件的实际来源路径
print(f"配置文件实际读取路径: {model.cfg}")