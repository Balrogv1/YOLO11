import os
from PIL import Image


def resize_images_half(input_folder="data/pic", output_folder="data/JPEGimages"):
    """
    将指定文件夹中的图片长宽都缩小一半，并保存到另一个文件夹。

    Args:
        input_folder (str): 包含原始图片的文件夹路径。
        output_folder (str): 用于保存缩小后图片的文件夹路径。
    """
    # 确保输出文件夹存在，如果不存在则创建
    if not os.path.exists(output_folder):
        os.makedirs(output_folder)
        print(f"已创建输出文件夹: {output_folder}")

    print(f"开始处理 {input_folder} 文件夹中的图片...")

    # 假设图片命名为 1.jpg 到 40.jpg
    for i in range(1, 61):  # 遍历 a 到 b-1
        image_name = f"{i}.jpg"
        input_path = os.path.join(input_folder, image_name)
        output_path = os.path.join(output_folder, image_name)

        if not os.path.exists(input_path):
            print(f"警告: 文件 {input_path} 不存在，跳过。")
            continue

        try:
            # 打开图片
            with Image.open(input_path) as img:
                original_width, original_height = img.size

                # 计算新的尺寸（长宽各一半）
                new_width = original_width // 2
                new_height = original_height // 2

                # 调整图片大小
                resized_img = img.resize((new_width, new_height))

                # 保存调整大小后的图片
                resized_img.save(output_path)
                print(
                    f"已处理 {image_name}: 从 ({original_width}x{original_height}) 调整为 ({new_width}x{new_height}) 并保存到 {output_path}")

        except Exception as e:
            print(f"处理文件 {image_name} 时发生错误: {e}")


# 调用函数
if __name__ == "__main__":
    resize_images_half()
    print("所有图片处理完毕。")
