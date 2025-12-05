import numpy as np
from tqdm import tqdm
from utils.general import coco80_to_coco91_class, check_dataset, check_file, check_img_size, check_requirements, \
    box_iou, non_max_suppression,weighted_boxes, scale_coords, xyxy2xywh, xywh2xyxy, set_logging, increment_path, colorstr
from utils.metrics import ap_per_class, ConfusionMatrix
import torch
from torch.utils.data import DataLoader
from network import FullModel
from datasets import CustomDataset, CustomFolderDataset_new
import torchvision.transforms as transforms
import math
import tqdm
import cv2
from PIL import Image
import matplotlib.pyplot as plt
import matplotlib.patches as patches

if __name__ == "__main__":
    transform = transforms.Compose([
        transforms.Resize((512, 512)),
        transforms.ToTensor(),
    ])
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    transform = transforms.Compose([
        transforms.Resize((512, 512)),
        transforms.ToTensor(),
    ])
    shapes = [(512, 512), ((1, 1), (0, 0))]

    model = FullModel().to(device)
    path_weights = "D:/vscodeproject1/HyperYOLO/weights/model_epoch_9.pth"
    model_pretrained = torch.load(path_weights)
    model.load_state_dict(model_pretrained)
    model.eval()

    image_path = 'D:/vscodeproject1/HyperYOLO/VEDAI/images/00000111_co.png'
    ir_path = 'D:/vscodeproject1/HyperYOLO/VEDAI/images/00000111_ir.png'
    img = Image.open(image_path).convert('RGB')
    ir_image = Image.open(ir_path).convert('L')
    img = transform(img).unsqueeze(0)
    ir_image = transform(ir_image).unsqueeze(0)
    rgb_image, ir_image = img.to(device), ir_image.to(device)
    out, _ = model(rgb_image, ir_image)
    out = non_max_suppression(out, conf_thres=0.001, iou_thres=0.6, labels=[], multi_label=True)
    predn = out[0].clone()
    scale_coords(rgb_image[0].shape[1:], predn[:, :4], shapes[0], shapes[1])
    pbox = xywh2xyxy(predn[:, :4]).detach().cpu().numpy()

    image = cv2.imread(image_path)
    image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

    fig, ax = plt.subplots(1)
    ax.imshow(image)
    for box in pbox:
        x1, y1, x2, y2 = box
        rect = patches.Rectangle((x1, y1), x2 - x1, y2 - y1,
                                 linewidth=2, edgecolor='r', facecolor='none')

        ax.add_patch(rect)
    plt.axis('off')  # 关闭坐标轴
    plt.show()


