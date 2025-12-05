import os
import shutil

def extract_ir_images(source_folder, target_folder):
    # 确保源文件夹路径有效
    if not os.path.exists(source_folder):
        print("源文件夹路径无效，请检查。")
        return

    # 如果目标文件夹不存在，则创建
    os.makedirs(target_folder, exist_ok=True)

    # 遍历源文件夹中的所有文件
    for file_name in os.listdir(source_folder):
        # 检查文件是否以 "_ir.png" 结尾
        if file_name.endswith("_ir.png"):
            # 构造源文件路径和目标文件路径
            source_path = os.path.join(source_folder, file_name)
            target_path = os.path.join(target_folder, file_name)
            
            # 将文件复制到目标文件夹
            shutil.copy(source_path, target_path)
            print(f"已复制 {file_name} 到 {target_folder}")

    print("所有 '_ir.png' 图片已提取完成。")

# 使用示例
extract_ir_images("VEDAI/images", "ir_images")

