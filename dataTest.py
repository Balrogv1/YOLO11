import os
import yaml


def check_yolo_dataset(data_yaml_path):
    """
    检查YOLO格式数据集的完整性和配置。

    Args:
        data_yaml_path (str): Person_data.yaml 文件的路径。
    """
    print(f"--- 开始检查数据集: {data_yaml_path} ---")

    # 1. 检查 Person_data.yaml 文件是否存在
    if not os.path.exists(data_yaml_path):
        print(f"错误: Person_data.yaml 文件不存在于 {data_yaml_path}")
        return False

    try:
        with open(data_yaml_path, 'r', encoding='utf-8') as f:
            data = yaml.safe_load(f)
    except Exception as e:
        print(f"错误: 无法加载或解析 Person_data.yaml 文件。请检查YAML格式。错误信息: {e}")
        return False

    required_keys = ['train', 'val', 'nc', 'names']
    for key in required_keys:
        if key not in data:
            print(f"警告: Person_data.yaml 中缺少必需的键 '{key}'。")

    nc = data.get('nc')
    names = data.get('names')

    # 2. 检查 nc 和 names 的一致性
    if nc is not None and names is not None:
        if len(names) != nc:
            print(f"错误: Person_data.yaml 中的 'nc' ({nc}) 与 'names' 列表长度 ({len(names)}) 不一致。")
            return False
        else:
            print(f"类别数量 (nc={nc}) 与类别名称列表匹配。")
            print(f"类别名称: {names}")
    elif nc is None and names is not None:
        print(f"警告: Person_data.yaml 中 'nc' 未定义，但 'names' 已定义。将尝试从 'names' 推断 nc。")
        nc = len(names)
    elif nc is not None and names is None:
        print(f"警告: Person_data.yaml 中 'names' 未定义，但 'nc' 已定义。请确保您的模型知道类别名称。")

    # 3. 检查 train, val, test 路径
    datasets_to_check = {
        'train': data.get('train'),
        'val': data.get('val'),
        'test': data.get('test')  # test 是可选的
    }

    base_path_prefix = os.path.dirname(data_yaml_path)  # 通常data.yaml的父目录是数据集的基路径

    all_checks_passed = True

    for dataset_type, image_dir_relative in datasets_to_check.items():
        if image_dir_relative is None:
            if dataset_type != 'test':  # train和val是必需的
                print(f"警告: Person_data.yaml 中缺少 '{dataset_type}' 图像路径。")
            continue

        # 构建完整的图像目录路径
        # 考虑到用户提供的路径是绝对路径 E:/ROSc1/yolo11-ros/VOCdevkit1/train/images
        # 或者相对路径，这里直接使用 provided path
        if os.path.isabs(image_dir_relative):
            images_dir = image_dir_relative
        else:
            images_dir = os.path.join(base_path_prefix, image_dir_relative)

        print(f"\n--- 检查 {dataset_type} 数据集 ---")
        print(f"图像目录: {images_dir}")

        if not os.path.exists(images_dir):
            print(f"错误: {dataset_type} 图像目录不存在于 {images_dir}")
            all_checks_passed = False
            continue

        # 尝试寻找标签目录
        # 尝试1: 图像目录的父目录下的 'labels' 文件夹 (e.g., VOCdevkit1/train/labels)
        labels_dir_attempt1 = os.path.join(os.path.dirname(images_dir), 'labels')
        # 尝试2: 图像目录内部的 'labels' 子文件夹 (e.g., VOCdevkit1/images/labels)
        labels_dir_attempt2 = os.path.join(images_dir, 'labels')

        labels_dir = None
        if os.path.exists(labels_dir_attempt1) and os.path.isdir(labels_dir_attempt1):
            labels_dir = labels_dir_attempt1
        elif os.path.exists(labels_dir_attempt2) and os.path.isdir(labels_dir_attempt2):
            labels_dir = labels_dir_attempt2
        else:
            print(
                f"警告: 未找到 {dataset_type} 对应的标签目录。期望在 '{labels_dir_attempt1}' 或 '{labels_dir_attempt2}'。")
            all_checks_passed = False
            continue

        print(f"标签目录: {labels_dir}")

        image_files = [f for f in os.listdir(images_dir) if
                       f.lower().endswith(('.png', '.jpg', '.jpeg', '.gif', '.bmp', '.tiff'))]
        print(f"找到 {len(image_files)} 个 {dataset_type} 图像文件。")

        if not image_files and dataset_type != 'test':  # test集可以没有图像（不常用）
            print(f"警告: {dataset_type} 图像目录 '{images_dir}' 为空。这可能导致训练/验证问题。")
            # all_checks_passed = False # 不作为致命错误，但发出警告

        missing_labels_count = 0
        valid_labels_count = 0
        invalid_label_content_count = 0

        for img_file in image_files:
            img_name_without_ext = os.path.splitext(img_file)[0]
            label_file = os.path.join(labels_dir, img_name_without_ext + '.txt')

            if not os.path.exists(label_file):
                print(f"警告: 图像 '{img_file}' 缺少对应的标签文件: '{label_file}'")
                missing_labels_count += 1
            else:
                valid_labels_count += 1
                # 检查标签文件内容
                try:
                    with open(label_file, 'r', encoding='utf-8') as lf:
                        lines = lf.readlines()
                        if not lines:
                            print(f"警告: 标签文件 '{label_file}' 为空。")  # <-- 确保这一行是活动的
                            invalid_label_content_count += 1
                            continue
                        for line_num, line in enumerate(lines):
                            parts = line.strip().split()
                            if len(parts) != 5:
                                print(
                                    f"警告: 标签文件 '{label_file}' 第 {line_num + 1} 行格式不正确 ({len(parts)} 列而不是5列): '{line.strip()}'")  # <-- 确保这一行是活动的
                                invalid_label_content_count += 1
                                break  # 发现一行错误就跳过该文件后续检查
                            try:
                                class_id = int(parts[0])
                                bbox_coords = [float(p) for p in parts[1:]]
                                if not (0 <= class_id < nc):
                                    print(
                                        f"警告: 标签文件 '{label_file}' 第 {line_num + 1} 行的类别ID ({class_id}) 超出范围 [0, {nc - 1}]。")  # <-- 确保这一行是活动的
                                    invalid_label_content_count += 1
                                    break
                                if not all(0.0 <= coord <= 1.0 for coord in bbox_coords):
                                    print(
                                        f"警告: 标签文件 '{label_file}' 第 {line_num + 1} 行的边界框坐标超出 [0.0, 1.0] 范围。")  # <-- 确保这一行是活动的
                                    invalid_label_content_count += 1
                                    break
                            except ValueError:
                                print(
                                    f"警告: 标签文件 '{label_file}' 第 {line_num + 1} 行包含非数字数据: '{line.strip()}'。")  # <-- 确保这一行是活动的
                                invalid_label_content_count += 1
                                break
                except Exception as e:
                    print(f"警告: 读取或解析标签文件 '{label_file}' 时发生错误: {e}")  # <-- 确保这一行是活动的
                    invalid_label_content_count += 1

        if missing_labels_count > 0:
            print(f"发现 {missing_labels_count} 个图像文件缺少对应的标签文件。")
            all_checks_passed = False
        if invalid_label_content_count > 0:
            print(f"发现 {invalid_label_content_count} 个标签文件存在内容格式或范围错误。")
            all_checks_passed = False

        print(f"{dataset_type} 数据集检查摘要: ")
        print(f"  - 图像文件总数: {len(image_files)}")
        print(f"  - 找到匹配的标签文件数: {valid_labels_count}")
        print(f"  - 缺少标签文件数: {missing_labels_count}")
        print(f"  - 标签文件内容异常数: {invalid_label_content_count}")
        if len(image_files) > 0 and valid_labels_count == 0:
            print(f"严重警告: {dataset_type} 集中所有图像都缺少标签文件！")
            all_checks_passed = False

    if all_checks_passed:
        print("\n--- 数据集所有主要检查通过！ ---")
        return True
    else:
        print("\n--- 数据集检查发现问题，请根据上述错误和警告进行修复。 ---")
        return False


if __name__ == "__main__":
    # 请将这里的 'path/to/your/Person_data.yaml' 替换为你的实际 Person_data.yaml 文件路径
    # 例如:
    # yaml_file = "E:/ROSc1/yolo11-ros/Person_data.yaml" # 假设你的 Person_data.yaml 就在 yolov11_train.py 的同级目录下

    # 假设你的 Person_data.yaml 在项目的根目录或者当前脚本的同级目录
    # 如果你的 Person_data.yaml 位于 E:\ROSc1\yolo11-ros\Person_data.yaml
    yaml_file_path = r"yaml/Glasses.yaml"  # 使用原始字符串避免转义问题

    check_yolo_dataset(yaml_file_path)