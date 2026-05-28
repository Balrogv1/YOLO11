import os

# --- 配置参数 ---
# 包含图片的目录
source_directory = 'data/picPC/pic2'

# 原始文件名序列的起始和结束数字
original_start_num = 1
original_end_num = 60

# 新文件名序列的起始数字
new_start_num = 81

# --- 可选：干运行模式（Dry Run） ---
# 设置为 True 会只打印重命名操作，而不会实际修改文件。
# 设置为 False 才会实际执行重命名。
DRY_RUN = False

# --- 脚本开始 ---
print(f"正在准备重命名目录: {os.path.abspath(source_directory)}")
if DRY_RUN:
    print("\n--- 处于【干运行模式】，文件不会被实际修改，只会打印操作。 ---")
    print("如需执行重命名，请将 DRY_RUN = True 改为 DRY_RUN = False。\n")

# 检查源目录是否存在
if not os.path.isdir(source_directory):
    print(f"错误: 目录 '{source_directory}' 不存在。请检查路径是否正确。")
else:
    rename_count = 0
    for i in range(original_start_num, original_end_num + 1):
        # 构建原始文件名和路径
        original_filename = f"{i}.jpg"
        original_filepath = os.path.join(source_directory, original_filename)

        # 构建新的文件名和路径
        # 新数字 = 新的起始数字 + (当前原始数字 - 原始起始数字)
        new_num = new_start_num + (i - original_start_num)
        new_filename = f"{new_num}.jpg"
        new_filepath = os.path.join(source_directory, new_filename)

        # 检查原始文件是否存在
        if os.path.exists(original_filepath):
            if not DRY_RUN:
                try:
                    os.rename(original_filepath, new_filepath)
                    print(f"成功重命名: '{original_filename}' 为 '{new_filename}'")
                    rename_count += 1
                except OSError as e:
                    print(f"错误: 无法重命名 '{original_filename}' 到 '{new_filename}'。原因: {e}")
            else:
                print(f"干运行: 将重命名 '{original_filename}' 为 '{new_filename}'")
                rename_count += 1 # 在干运行模式下也计数，表示如果运行会执行的操作
        else:
            print(f"警告: 文件 '{original_filename}' 不存在于 '{source_directory}'，已跳过。")

    if not DRY_RUN:
        print(f"\n--- 重命名完成！共成功重命名 {rename_count} 张图片。---")
    else:
        print(f"\n--- 干运行模式完成！如果实际运行，将重命名 {rename_count} 张图片。---")
