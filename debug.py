import pandas as pd
import torch
import torch.optim as optim
from torch.utils.data import DataLoader
from datasets import load_image
from datasets import CustomDataset, CustomFolderDataset_new
import torch.nn as nn
import matplotlib.pyplot as plt
import matplotlib.patches as patches
import torchvision.transforms as transforms
import math
from eval import test
import tqdm

class_names = ['car', 'truck', 'van', 'person']

transform = transforms.Compose([
    transforms.Resize((512, 512)),
    transforms.ToTensor(),
])


def visualize_bbox(image, loc_pred, obj_pred, cls_pred, class_names):
    """
    显示图像和预测的边界框
    :param image: 输入的图像 (tensor)
    :param loc_pred: 预测的定位框 (bounding box)
    :param obj_pred: 置信度预测
    :param cls_pred: 类别预测
    :param class_names: 类别名称列表
    """
    fig, ax = plt.subplots(1)
    image = image.squeeze(0).permute(1, 2, 0).cpu().numpy()
    image = (image - image.min()) / (image.max() - image.min())

    ax.imshow(image)

    for i in range(loc_pred.size(1)):
        if obj_pred[0, i, 0] > 0.5:
            box = loc_pred[0, i].cpu().detach().numpy()
            cls_idx = torch.argmax(cls_pred[0, i]).item()

            cx, cy, w, h = box
            cx, cy, w, h = cx * image.shape[1], cy * image.shape[0], w * image.shape[1], h * image.shape[0]
            x_min = cx - w / 2
            y_min = cy - h / 2

            rect = patches.Rectangle((x_min, y_min), w, h, linewidth=2, edgecolor='r', facecolor='none')
            ax.add_patch(rect)

            plt.text(x_min, y_min, class_names[cls_idx], color='white', fontsize=12, backgroundcolor='red')

    plt.show()


from nets.yolo import YoloBody


def test_model(num_epochs=50, batch_size=16, learning_rate=0.001):
    # 定义设备
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    anchors_mask = [[6, 7, 8], [3, 4, 5], [0, 1, 2]]
    num_classes = 8
    # 加载模型
    model = YoloBody(anchors_mask, num_classes).to(device)
    path_weights = "checkpoints_without_fpnsr/model_epoch_50.pth"
    # path_weights = "checkpoints/checkointsmodel_epoch_50.pth"

    # 创建数据集和数据加载器

    eval_dataset = CustomFolderDataset_new('/mnt/sda/hyperyolo/output', train=False, transform=transform)
    eval_dataloader = DataLoader(eval_dataset, batch_size=batch_size, shuffle=False, num_workers=4,
                                 collate_fn=CustomFolderDataset_new.collate_fn)

    results = []
    for i in range(70, 75):
        path_weights = "checkpoints_without_fpnsr/model_epoch_" + str(i) + ".pth"
        model_pretrained = torch.load(path_weights)
        model.load_state_dict(model_pretrained)
        ap,ar = test(model, eval_dataloader)
        results.append([i, ap,ar])
    print(results)
    pd.DataFrame(results).to_csv("results.csv", index=False)


if __name__ == "__main__":
    test_model(num_epochs=50, batch_size=1, learning_rate=0.001)
