import torch
from torch.utils.data import Dataset
from PIL import Image
import torchvision.transforms as transforms
import os
import shutil
from pathlib import Path
import numpy as np


class CustomDataset(Dataset):
    def __init__(self, images_dir, annotations_dir, transform=None):
        self.images_dir = images_dir
        self.annotations_dir = annotations_dir
        self.transform = transform
        self.data = self.load_data()

    def load_data(self):
        # 定义目录路径
        color_dir = self.images_dir
        ir_dir = self.images_dir
        annotation_dir = self.annotations_dir
        output_dir = "/mnt/sda/hyperyolo/output"  # 目标输出目录

        # 确保输出目录存在
        os.makedirs(output_dir, exist_ok=True)

        # 遍历彩色图像目录中的文件
        for filename in os.listdir(color_dir):
            if filename.endswith("_co.png"):  # 只处理彩色图像
                base_name = filename.replace("_co.png", "")  # 提取文件编号

                # 构建对应文件的路径
                color_image_path = os.path.join(color_dir, filename)
                ir_image_path = os.path.join(ir_dir, f"{base_name}_ir.png")
                annotation_path = os.path.join(annotation_dir, f"{base_name}.txt")

                # 确认红外图像和标注文件存在
                if os.path.exists(ir_image_path) and os.path.exists(annotation_path):
                    # 创建目标子文件夹
                    target_folder = os.path.join(output_dir, base_name)
                    os.makedirs(target_folder, exist_ok=True)

                    # 将文件复制到目标子文件夹
                    shutil.copy(color_image_path, target_folder)
                    shutil.copy(ir_image_path, target_folder)
                    shutil.copy(annotation_path, target_folder)

                    print(f"Processed: {base_name}")
                else:
                    print(f"Missing files for: {base_name}")

        print("Processing complete.")

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        # 根据索引获取数据
        rgb_image_path, ir_image_path, loc_label, obj_label, cls_label = self.data[idx]

        # 加载图像
        rgb_image = Image.open(rgb_image_path).convert('RGB')
        ir_image = Image.open(ir_image_path).convert('L')

        # 如果需要，应用变换
        if self.transform:
            rgb_image = self.transform(rgb_image)
            ir_image = self.transform(ir_image)

        # 将标签转换为张量
        loc_label = torch.tensor(loc_label, dtype=torch.float32)
        obj_label = torch.tensor(obj_label, dtype=torch.float32)
        cls_label = torch.tensor(cls_label, dtype=torch.long)

        return rgb_image, ir_image, loc_label, obj_label, cls_label

        # 根据文件名判断是否为红外图像


class CustomFolderDataset(Dataset):
    def __init__(self, root_dir, transform=None):
        self.root_dir = root_dir
        self.transform = transform
        self.folders = [os.path.join(root_dir, d) for d in os.listdir(root_dir) if
                        os.path.isdir(os.path.join(root_dir, d))]

    def __len__(self):
        return len(self.folders)

    def __getitem__(self, idx):
        folder_path = self.folders[idx]

        # 假设每个文件夹中都有_co.png, _ir.png 和 .txt 文件
        base_name = os.path.basename(folder_path)

        color_image_path = os.path.join(folder_path, f"{base_name}_co.png")
        ir_image_path = os.path.join(folder_path, f"{base_name}_ir.png")
        annotation_path = os.path.join(folder_path, f"{base_name}.txt")

        # 加载图像
        color_image = Image.open(color_image_path).convert('RGB')
        ir_image = Image.open(ir_image_path).convert('L')

        # 如果需要，应用变换
        if self.transform:
            color_image = self.transform(color_image)
            ir_image = self.transform(ir_image)

        # 读取并处理标注文件
        # with open(annotation_path, 'r') as f:
        #     label_content = f.read().strip()
        # label = torch.tensor([float(x) for x in label_content.split()], dtype=torch.float32)
        return color_image, ir_image, annotation_path


class CustomFolderDataset_new(Dataset):
    def __init__(self, root_dir, train, transform=None):
        self.root_dir = root_dir
        self.transform = transform
        # self.folders = [os.path.join(root_dir, d) for d in os.listdir(root_dir) if
        #                 os.path.isdir(os.path.join(root_dir, d))]
        self.image_path = []
        self.label_path = []
        if train:
            for file_path in Path('VEDAI').iterdir():  # 路径改为你自己的
                if file_path.is_file() and file_path.suffix == '.txt' and 'test' not in file_path.name and '01' in file_path.name:
                    with open(file_path, 'r') as txt_file:
                        lines = [line for line in txt_file]
                        for line in lines:
                            self.image_path.append('VEDAI/images/' + line.replace('\n', ''))
                            self.label_path.append('VEDAI/labels/' + line.replace('\n', ''))
        else:
            for file_path in Path('VEDAI').iterdir():  # 路径改为你自己的
                if file_path.is_file() and file_path.suffix == '.txt' and 'test' in file_path.name and '01' in file_path.name:
                    with open(file_path, 'r') as txt_file:
                        lines = [line for line in txt_file]
                        for line in lines:
                            self.image_path.append('VEDAI/images/' + line.replace('\n', ''))
                            self.label_path.append('VEDAI/labels/' + line.replace('\n', ''))

        self.image_path.sort()
        self.label_path.sort()
        # print(self.image_path)

    def __len__(self):
        return len(self.image_path)

    def __getitem__(self, idx):
        base_image = self.image_path[idx]
        base_label = self.label_path[idx]
        color_image_path = base_image + '_co.png'
        ir_image_path = base_image + '_ir.png'
        label_path = base_label + '.txt'

        # 加载图像
        color_image = Image.open(color_image_path).convert('RGB')
        ir_image = Image.open(ir_image_path).convert('L')
        gt = load_annotation_file(label_path)  # gt文件我给处理成[类别，x相对坐标，y相对坐标，相对长度，相对宽度]的形式了
        # if gt.shape[1] != 5:
        #     print(label_path)
        n = len(gt)
        labels_out = torch.zeros((n, 6))
        if n:
            labels_out[:, 1:] = torch.from_numpy(gt)

        # 如果需要，应用变换
        if self.transform:
            color_image = self.transform(color_image)
            ir_image = self.transform(ir_image)

        # if labels_out.shape[1] != 6:
        #     print(label_path)
        #
        # print(labels_out)

        # print(gt)
        return color_image, ir_image, labels_out

    @staticmethod
    def collate_fn(batch):
        img, ir, label = zip(*batch)
        # print(label)
        for i, l in enumerate(label):
            l[:, 0] = i  # label的第一列表示batch
        return torch.stack(img, 0), torch.stack(ir, 0), torch.cat(label, 0)


# 数据清洗
def delectdatas(directory):
    # 遍历目录中的所有文件
    for filename in os.listdir(directory):
        if "png2" in filename:  # 检查文件名中是否包含 'png2'
            file_path = os.path.join(directory, filename)
            os.remove(file_path)  # 删除文件
            print(f"Deleted: {file_path}")
    print("Cleanup completed.")


def determine_if_rgb(image_path):
    # 如果文件名中包含 'ir'，则认为是红外图像
    if 'ir' in image_path.lower():
        return False
    # 其他情况下，认为是RGB图像
    else:
        return True


# 加载并预处理图像
def load_image(image_path, image_size):
    is_rgb = determine_if_rgb(image_path)

    image = Image.open(image_path)
    if is_rgb:
        image = image.convert('RGB')  # 转换为RGB模式
    else:
        image = image.convert('L')  # 转换为灰度模式

    transform = transforms.Compose([
        transforms.Resize((image_size, image_size)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]) if is_rgb else transforms.Normalize(
            mean=[0.485], std=[0.229])
    ])

    image = transform(image)
    image = image.unsqueeze(0)  # 增加批次维度
    return image


# 定义加载标注文件的函数
def load_annotation_file(file_path):
    annotations = []
    with open(file_path, 'r') as file:
        lines = file.readlines()
        for line in lines:
            # 去掉每行的首尾空白字符（包括换行符）
            line = line.strip()
            # 将行中的数据分割成多个部分
            parts = line.split()
            # 将所有部分转换为浮点数并存储在一个列表中
            data = [float(value) for value in parts]
            # 将解析好的数据加入annotations列表
            annotations.append(data)
    return np.array(annotations)
