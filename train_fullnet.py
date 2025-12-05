import time

import numpy as np
import os
import torch
import torch.optim as optim
from torch.utils.data import DataLoader
from datasets import load_image
# from network import FullModel
from datasets import CustomDataset, CustomFolderDataset_new
import torch.nn as nn
import matplotlib.pyplot as plt
import matplotlib.patches as patches
import torchvision.transforms as transforms
import math
from eval_binary import evaluate_dataset  # 使用类无关评估（仅objectness+NMS）

from nets.yolo_training import YOLOLoss

class_names = ['car', 'truck', 'van', 'person']

transform = transforms.Compose([
    transforms.Resize((512, 512)),
    transforms.ToTensor(),
])


def calculate_Ls(I_rgb, I_ir, fpnsr_out):
    # 假设 output 的形状是 (batch_size, num_channels, height, width)
    # 将 output 切分为 RGB 和 IR 部分
    S_rgb = fpnsr_out[:, :3, :, :]  # 取前3个通道作为 S_rgb
    S_ir = fpnsr_out[:, 3, :, :]  # 取第4个通道作为 S_ir

    # 计算 L1 损失
    L_rgb = torch.mean(torch.abs(I_rgb - S_rgb))  # RGB 通道的 L1 损失
    L_ir = torch.mean(torch.abs(I_ir - S_ir))  # 红外通道的 L1 损失

    # 总损失 L_s
    L_s = L_rgb + L_ir

    return L_s


from tqdm import tqdm


def train_one_epoch(model, dataloader, optimizer, criterion, device, train_flag=False):
    model.train()
    running_loss = 0.0
    for batch_idx, (rgb_image, ir_image, labels) in tqdm(enumerate(dataloader), total=len(dataloader)):
        # print(labels)

        rgb_image, ir_image, labels = rgb_image.to(device), ir_image.to(device), labels.to(device)
        optimizer.zero_grad()

        if train_flag == True:
            pre, fpnsr_out = model(rgb_image, ir_image, train_flag)
            lo = criterion(pre, labels, rgb_image)
            ls = calculate_Ls(rgb_image, ir_image, fpnsr_out)
            loss = 0.5 * lo + 0.5 * ls
        else:
            pre = model(rgb_image, ir_image, train_flag)
            # print()
            loss = criterion(pre, labels, rgb_image)
            # print(loss)

        loss.backward()
        optimizer.step()

        running_loss += loss.item()
        # if batch_idx % 10 == 0:
        #     print(f'Batch {batch_idx}, Loss: {loss.item()}')
        # visualize_bbox(rgb_image, loc_pred, obj_pred, cls_pred, class_names)

    return running_loss / len(dataloader)


# ---------------------------------------------------#
#   获得先验框
# ---------------------------------------------------#
def get_anchors(anchors_path):
    '''loads the anchors from a file'''
    with open(anchors_path, encoding='utf-8') as f:
        anchors = f.readline()
    anchors = [float(x) for x in anchors.split(',')]
    anchors = np.array(anchors).reshape(-1, 2)
    return anchors, len(anchors)


from nets.yolo import YoloBody


def train_model(num_epochs=50, batch_size=16, learning_rate=0.001,
                checkpath='model_checkpoint/', train_flag=False):
    os.makedirs(checkpath, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = YoloBody(anchors_mask=[[6, 7, 8], [3, 4, 5], [0, 1, 2]], num_classes=8).to(device)

    train_dataset = CustomFolderDataset_new('/mnt/sda/hyperyolo/output', train=True, transform=transform)
    train_dataloader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True, num_workers=4,
                                  collate_fn=CustomFolderDataset_new.collate_fn)

    optimizer = optim.Adam(model.parameters(), lr=learning_rate)
    anchors_path = 'model_data/yolo_anchors.txt'
    anchors, num_anchors = get_anchors(anchors_path)
    criterion = YOLOLoss(anchors, num_classes=8, input_shape=(512, 512))

    eval_dataset = CustomFolderDataset_new('/mnt/sda/hyperyolo/output', train=False, transform=transform)
    eval_dataloader = DataLoader(eval_dataset, batch_size=1, shuffle=False, num_workers=4,
                                 collate_fn=CustomFolderDataset_new.collate_fn)

    # 初始化学习率调度器
    # scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='min', factor=0.1, patience=5, verbose=True)
    scheduler = optim.lr_scheduler.CosineAnnealingWarmRestarts(optimizer, T_0=20, T_mult=2, eta_min=0.0000001)
    # scheduler = optim.lr_scheduler.MultiStepLR(optimizer, milestones=[30, 40], gamma=0.1)

    losses = []
    aps = []
    mrs = []
    overall_map_50_best = 0
    overall_mr_best = 0
    for epoch in range(num_epochs):
        print(f'start Epoch {epoch + 1}')
        epoch_loss = train_one_epoch(model, train_dataloader, optimizer, criterion, device, train_flag=train_flag)
        print(f'Epoch [{epoch + 1}/{num_epochs}], Loss: {epoch_loss}')
        losses.append(epoch_loss)
        # scheduler.step(epoch_loss)
        scheduler.step()
        torch.save(model.state_dict(), checkpath + f'model_epoch_{epoch + 1}.pth')

        # 使用类无关评估：仅基于objectness筛选并进行类无关NMS，忽略类别（与 eval_binary.py 保持一致）
        metrics = evaluate_dataset(model, eval_dataloader, iou_th=0.5, conf_thres=0.01, nms_iou=0.45, device=device)
        overall_map_50 = metrics['map50']
        overall_mr = metrics['recall']

        aps.append(overall_map_50)
        mrs.append(overall_mr)

        if overall_map_50 > overall_map_50_best:
            overall_map_50_best = overall_map_50
            torch.save(model.state_dict(), checkpath + f'model_epoch_map50.pth')
        if overall_mr > overall_mr_best:
            overall_mr_best = overall_mr
            torch.save(model.state_dict(), checkpath + f'model_epoch_mr.pth')

    plt.plot(losses)
    plt.xlabel('Epoch')
    plt.ylabel('Loss')
    plt.savefig('loss.png')
    plt.close()

    plt.plot(aps, label='AP')
    plt.plot(mrs, label='MR')
    plt.legend()
    plt.xlabel('Epoch')
    plt.ylabel('AP/MR')
    plt.savefig('ap-mr.png')
    plt.close()


if __name__ == "__main__":
    b = time.time()
    train_flag = True
    train_model(num_epochs=100, batch_size=16, learning_rate=0.01, checkpath='checkpoints_without_fpnsr/',
                train_flag=train_flag)
    e = time.time()
    print(f'Time: {(e - b) / 3600}h')
