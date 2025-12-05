import matplotlib.pyplot as plt
import torch
import matplotlib.patches as patches
from PIL import Image
import torchvision.transforms as transforms



def visualize_bbox(image, loc_pred):
    """
    显示图像和预测的边界框
    :param image: 输入的图像 (tensor)
    :param loc_pred: 预测的定位框 (bounding box)，格式为左上角和右下角像素坐标
    """
    fig, ax = plt.subplots(1)
    image = image.squeeze(0).permute(1, 2, 0).cpu().numpy()
    image = (image - image.min()) / (image.max() - image.min())

    ax.imshow(image)

    # 遍历所有预测框，仅绘制检测框
    for i in range(loc_pred.size(1)):
        box = loc_pred[0, i].cpu().detach().numpy()

        # 使用真实的像素坐标绘制框
        x_min, y_min, x_max, y_max = box
        
        # 计算宽度和高度
        w = x_max - x_min
        h = y_max - y_min

        # 绘制边界框
        rect = patches.Rectangle((x_min, y_min), w, h, linewidth=2, edgecolor='r', facecolor='none')
        ax.add_patch(rect)

    plt.show()



if __name__ == "__main__":
    image_path = 'D:/vscodeproject1/HyperYoloNew/VEDAI/images/00000027_co.png'  # 替换为你的图像路径
    image = Image.open(image_path).convert('RGB')

    # 转换图像为张量
    transform = transforms.Compose([
        transforms.Resize((512, 512)),
        transforms.ToTensor(),
    ])
    image_tensor = transform(image).unsqueeze(0)  # 形状为 (1, 3, 512, 512)

    # 示例输入
    loc_pred = torch.tensor([[[407, 348, 419, 369], [47, 247, 67, 257],[302, 269, 328, 279],[101, 271, 131, 286]]])  # 两个预测框的左上角和右下角坐标
    #obj_pred = torch.tensor([[[0.7453], [0.6567],[0.6672],[0.5913]]])  # 置信度预测
    #cls_pred = torch.tensor([[[0], [0],[1],[2]]])  # 类别预测，格式为 [类别编号, 概率]

    # 调用 visualize_bbox 函数
    visualize_bbox(image_tensor, loc_pred)