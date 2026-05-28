import os
import cv2
import random
import numpy as np

# 设置路径
image_dir = "E:\\ROSc1\\AIC\\DATA\\Person\\data\\images"
label_dir = "E:\\ROSc1\\AIC\\DATA\\Person\\data\\labels"
augmented_image_dir = "E:\\ROSc1\\AIC\\DATA\\Person\\data_expend\\images"
augmented_label_dir = "E:\\ROSc1\\AIC\\DATA\\Person\\data_expend\\labels"

# 创建增广后图像和标签的保存目录
os.makedirs(augmented_image_dir, exist_ok=True)
os.makedirs(augmented_label_dir, exist_ok=True)

def adjust_brightness(image, factor):
    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
    hsv = np.array(hsv, dtype=np.float64)
    hsv[:, :, 2] = hsv[:, :, 2] * factor
    hsv[:, :, 2][hsv[:, :, 2] > 255] = 255
    hsv = np.array(hsv, dtype=np.uint8)
    return cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)

def adjust_saturation(image, factor):
    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
    hsv = np.array(hsv, dtype=np.float64)
    hsv[:, :, 1] = hsv[:, :, 1] * factor
    hsv[:, :, 1][hsv[:, :, 1] > 255] = 255
    hsv = np.array(hsv, dtype=np.uint8)
    return cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)

image_files = [f for f in os.listdir(image_dir) if f.endswith('.jpg')]

for image_file in image_files:
    # 读取每张图片
    image_path = os.path.join(image_dir, image_file)
    image = cv2.imread(image_path)

    # 读取对应标签
    label_path = os.path.join(label_dir, image_file.replace('.jpg', '.txt'))
    with open(label_path, 'r') as f:
        label_content = f.read()

    # 随机选择亮度变化或者饱和度变化进行增广
    if random.choice([True, False]):
        factor = random.choice([0.85, 1.15])
        augmented_image = adjust_brightness(image, factor)
    else:
        factor = random.choice([0.85, 1.15])
        augmented_image = adjust_saturation(image, factor)

    augmented_image_file = f"aug_{image_file}"
    augmented_image_path = os.path.join(augmented_image_dir, augmented_image_file)
    cv2.imwrite(augmented_image_path, augmented_image)

    # 生成扩展标签文件（增广后的标签）
    augmented_label_file = f"aug_{image_file.replace('.jpg', '.txt')}"
    augmented_label_path = os.path.join(augmented_label_dir, augmented_label_file)
    with open(augmented_label_path, 'w') as f:
        f.write(label_content)

    # 原图及标签复制到增广目录
    cv2.imwrite(os.path.join(augmented_image_dir, image_file), image)
    original_label_path = os.path.join(augmented_label_dir, image_file.replace('.jpg', '.txt'))
    with open(original_label_path, 'w') as f:
        f.write(label_content)

print("增广完成！图像和标签文件数量扩展到两倍。")