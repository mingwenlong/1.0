import os
import numpy as np
from tqdm import tqdm
import torch
from torch.utils.data import DataLoader
from datasets import CustomDataset, CustomFolderDataset_new
import torchvision.transforms as transforms
from utils.utils_bbox import DecodeBox
from sklearn.metrics import precision_score, recall_score, average_precision_score
def convert_label(label, img_size=(512, 512)):
    _,category, x_rel, y_rel, width_rel, height_rel = label
    
    # 将相对坐标转换为绝对坐标
    x_center = x_rel * img_size[0]
    y_center = y_rel * img_size[1]
    width = width_rel * img_size[0]
    height = height_rel * img_size[1]
    
    left = x_center - (width / 2)
    top = y_center - (height / 2)
    right = x_center + (width / 2)
    bottom = y_center + (height / 2)
    
    return (category, left, top, right, bottom)
def get_anchors(anchors_path):
    '''loads the anchors from a file'''
    with open(anchors_path, encoding='utf-8') as f:
        anchors = f.readline()
    anchors = [float(x) for x in anchors.split(',')]
    anchors = np.array(anchors).reshape(-1, 2)
    return anchors, len(anchors)

def get_map_txt(net, bbox_util, image_id, rgb_image, ir_image, class_names):
    with torch.no_grad():
        outputs = net(rgb_image, ir_image)
        outputs = bbox_util.decode_box(outputs)
        results = bbox_util.non_max_suppression(torch.cat(outputs, 1), 8, (512, 512), (512, 512), False, conf_thres=0.5, nms_thres=0.3)
        
        if results[0] is None:
            return
        
        top_label = np.array(results[0][:, 6], dtype='int32')
        top_conf = results[0][:, 4] * results[0][:, 5]
        top_boxes = results[0][:, :4]

    resuls=[]
    for i, c in list(enumerate(top_label)):
        predicted_class = class_names[int(c)]
        box = top_boxes[i]
        score = str(top_conf[i])
        top, left, bottom, right = box
        if predicted_class not in class_names:
            continue
        # print("%s %s %s %s %s %s\n" % (predicted_class, score[:6], str(int(left)), str(int(top)), str(int(right)), str(int(bottom))))
        resuls.append((predicted_class, score[:6], left, top,right, bottom))
    return resuls

def compute_iou(box1, box2):
    x1, y1, x2, y2 = box1
    x3, y3, x4, y4 = box2
    xi1 = max(x1, x3)
    yi1 = max(y1, y3)
    xi2 = min(x2, x4)
    yi2 = min(y2, y4)
    inter_area = max(0, xi2 - xi1) * max(0, yi2 - yi1)
    box1_area = (x2 - x1) * (y2 - y1)
    box2_area = (x4 - x3) * (y4 - y3)
    return inter_area / float(box1_area + box2_area - inter_area)

def calculate_map_and_mr(predictions, ground_truths, iou_threshold=0.5):
    def calculate_iou(pred, gt):
        x1 = max(pred[2], gt[1])
        y1 = max(pred[3], gt[2])
        x2 = min(pred[4], gt[3])
        y2 = min(pred[5], gt[4])
        
        if x1 < x2 and y1 < y2:
            intersection = (x2 - x1) * (y2 - y1)
            pred_area = (pred[4] - pred[2]) * (pred[5] - pred[3])
            gt_area = (gt[3] - gt[1]) * (gt[4] - gt[2])
            union = pred_area + gt_area - intersection
            return intersection / union if union > 0 else 0
        return 0

    true_positive = 0
    false_positive = 0
    false_negative = 0
    
    matched_gt = set()
    
    for pred in predictions:
        pred_label = pred[0]
        pred_confidence = float(pred[1])
        
        best_iou = 0
        best_gt_index = -1
        
        for idx, gt in enumerate(ground_truths):
            if gt[0] == pred_label and idx not in matched_gt:
                iou = calculate_iou(pred, gt)
                if iou > best_iou:
                    best_iou = iou
                    best_gt_index = idx
        
        if best_iou >= iou_threshold:
            true_positive += 1
            matched_gt.add(best_gt_index)
        else:
            false_positive += 1

    false_negative = len(ground_truths) - len(matched_gt)

    # 计算 mAP
    precision = true_positive / (true_positive + false_positive) if (true_positive + false_positive) > 0 else 0
    recall = true_positive / len(ground_truths) if len(ground_truths) > 0 else 0

    # 计算 AP
    ap = precision * (true_positive / (true_positive + false_positive)) if (true_positive + false_positive) > 0 else 0

    # 计算 mAP
    map_50 = ap  # 如果要根据多个置信度计算 mAP，可以在这里扩展
    mr = recall
    
    return map_50, mr


def test(model, dataloader):
    anchors_path = 'model_data/yolo_anchors.txt'
    input_shape = (512, 512)
    anchors_mask = [[6, 7, 8], [3, 4, 5], [0, 1, 2]]
    anchors, num_anchors = get_anchors(anchors_path)
    bbox_util = DecodeBox(anchors, 8, (input_shape[0], input_shape[1]), anchors_mask)

    model.eval()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    class_names = range(8)

    all_pred_boxes = []
    all_true_boxes = []
    all_map_50 = []
    all_mr = []

    for batch_idx, (rgb_image, ir_image, labels) in tqdm(enumerate(dataloader), total=len(dataloader)):
        trus_boxes = []
        for label in labels:
            true_box = convert_label(label, (512, 512))  # 获取真实框
            trus_boxes.append(true_box)

        rgb_image, ir_image, labels = rgb_image.to(device), ir_image.to(device), labels.to(device)
        
        # 获取预测框
        pred_results = get_map_txt(model, bbox_util, batch_idx, rgb_image, ir_image, class_names)
        # print(pred_results)
        if pred_results is not None:
            map_50, mr = calculate_map_and_mr(pred_results, trus_boxes)
            all_map_50.append(map_50)
            all_mr.append(mr)

    # 计算整体的 mAP@0.5 和 mR
    overall_map_50 = sum(all_map_50) / len(all_map_50) if all_map_50 else 0
    overall_mr = sum(all_mr) / len(all_mr) if all_mr else 0

    print(f"Overall mAP@0.5: {overall_map_50:.4f}, Overall mR: {overall_mr:.4f}")
    return overall_map_50,overall_mr

    # print(f'mAP@50: {mAP:.4f}, mp: {mp:.4f}, mr: {mr:.4f}')

# if __name__ == "__main__":
#     device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
#     transform = transforms.Compose([
#         transforms.Resize((512, 512)),
#         transforms.ToTensor(),
#     ])

#     model = FullModel().to(device)
#     path_weights = "D:/vscodeproject1/HyperYOLO/weights/model_epoch_9.pth"
#     model_pretrained = torch.load(path_weights)
#     model.load_state_dict(model_pretrained)

#     # 创建数据集和数据加载器
#     eval_dataset = CustomFolderDataset_new('/mnt/sda/hyperyolo/output', train=False, transform=transform)
#     eval_dataloader = DataLoader(eval_dataset, batch_size=2, shuffle=False, num_workers=4,
#                                  collate_fn=CustomFolderDataset_new.collate_fn)
#     test(model, eval_dataloader)
