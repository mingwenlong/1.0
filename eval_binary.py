import os
import numpy as np
import torch
from torch.utils.data import DataLoader
import torchvision.transforms as transforms
from tqdm import tqdm

from datasets import CustomFolderDataset_new
from nets.yolo import YoloBody
from utils.utils_bbox import DecodeBox


def xywh_rel_to_xyxy_abs(labels_tensor, img_size=(512, 512)):
    """
    将标签中的相对坐标 (xc, yc, w, h) 转为绝对像素坐标 (x1, y1, x2, y2)，忽略类别信息。
    参数:
        labels_tensor: shape 为 [N, 6] 的张量，每一行 [batch_idx, cls, xc_rel, yc_rel, w_rel, h_rel]
        img_size: (W, H) 输入尺寸，默认与模型一致 512x512
    返回:
        gt_boxes: List[np.ndarray]，每个元素为 [x1, y1, x2, y2]
    """
    W, H = img_size
    gt_boxes = []
    if labels_tensor is None or labels_tensor.numel() == 0:
        return gt_boxes
    labels = labels_tensor.cpu().numpy()
    for row in labels:
        _, _cls, xc, yc, w, h = row
        x1 = (xc - w / 2.0) * W
        y1 = (yc - h / 2.0) * H
        x2 = (xc + w / 2.0) * W
        y2 = (yc + h / 2.0) * H
        gt_boxes.append(np.array([x1, y1, x2, y2], dtype=np.float32))
    return gt_boxes


def get_predictions(model, bbox_util, rgb_image, ir_image, conf_thres=0.5, nms_iou=0.3):
    """
    前向推理并进行解码与NMS，返回检测框与置信度（忽略类别）。
    参数:
        model: 已加载权重的模型
        bbox_util: DecodeBox 实例，用于解码和NMS
        rgb_image, ir_image: 预处理后的输入图像张量，shape [1, C, 512, 512]
        conf_thres: 置信度阈值（与 NMS 一致）
        nms_iou: NMS 的 IoU 阈值
    返回:
        pred_boxes: np.ndarray，形状 [M, 4] 的检测框 (x1, y1, x2, y2)
        scores: np.ndarray，形状 [M] 的对应得分
    """
    model.eval()
    with torch.no_grad():
        outputs = model(rgb_image, ir_image)
        decoded = bbox_util.decode_box(outputs)
        results = bbox_util.non_max_suppression(
            torch.cat(decoded, 1),
            num_classes=8,  # 架构使用的类别数，推理时仍需保持一致
            input_shape=(512, 512),
            image_shape=(512, 512),
            letterbox_image=False,
            conf_thres=conf_thres,
            nms_thres=nms_iou,
        )
        if results[0] is None:
            return np.zeros((0, 4), dtype=np.float32), np.zeros((0,), dtype=np.float32)
        det = results[0]
        # 原实现返回顺序为 [top, left, bottom, right]，需重排为 [x1(left), y1(top), x2(right), y2(bottom)]
        raw_boxes = det[:, :4]
        boxes = raw_boxes[:, [1, 0, 3, 2]]  # [left, top, right, bottom]
        # 类无关评估：仅使用objectness作为得分，避免未进行分类训练时cls_conf过低导致被过滤
        scores = det[:, 4]
        return boxes.astype(np.float32), scores.astype(np.float32)


def iou_matrix(pred_boxes, gt_boxes):
    """
    计算预测框与GT框之间的IoU矩阵。
    参数:
        pred_boxes: np.ndarray [M, 4]
        gt_boxes: List[np.ndarray]，每个为 [4]
    返回:
        ious: np.ndarray [M, N]
    """
    if len(pred_boxes) == 0 or len(gt_boxes) == 0:
        return np.zeros((len(pred_boxes), len(gt_boxes)), dtype=np.float32)
    gt = np.stack(gt_boxes, axis=0).astype(np.float32)
    pb = pred_boxes.astype(np.float32)
    M = pb.shape[0]
    N = gt.shape[0]

    ious = np.zeros((M, N), dtype=np.float32)
    for i in range(M):
        x1, y1, x2, y2 = pb[i]
        pb_area = max(0.0, x2 - x1) * max(0.0, y2 - y1)
        for j in range(N):
            gx1, gy1, gx2, gy2 = gt[j]
            gt_area = max(0.0, gx2 - gx1) * max(0.0, gy2 - gy1)
            ix1 = max(x1, gx1)
            iy1 = max(y1, gy1)
            ix2 = min(x2, gx2)
            iy2 = min(y2, gy2)
            inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
            union = pb_area + gt_area - inter
            ious[i, j] = inter / union if union > 0 else 0.0
    return ious


def compute_ap(recall, precision):
    """
    计算Average Precision(AP)，使用插值法（与常见实现一致）。
    参数:
        recall: np.ndarray，递增的召回率
        precision: np.ndarray，对应的精确率
    返回:
        ap: float，平均精度
    """
    # 在两端补点
    mrec = np.concatenate(([0.0], recall, [1.0]))
    mpre = np.concatenate(([0.0], precision, [0.0]))

    # 使得 precision 单调非增
    for i in range(mpre.size - 1, 0, -1):
        mpre[i - 1] = np.maximum(mpre[i - 1], mpre[i])

    # 计算面积
    idx = np.where(mrec[1:] != mrec[:-1])[0]
    ap = np.sum((mrec[idx + 1] - mrec[idx]) * mpre[idx + 1])
    return float(ap)


def evaluate_dataset(model, dataloader, iou_th=0.5, conf_thres=0.5, nms_iou=0.3, device=None):
    """
    在整个数据集上进行二分类（是否存在目标）范式下的评估：忽略类别，仅关注是否正确检测到目标。
    指标包含：AP、mAP(=AP)、Precision、Recall、F1、混淆矩阵(TP/FP/FN/TN=0)。
    参数:
        model: 检测模型
        dataloader: 数据加载器（batch_size=1 更直观）
        iou_th: 匹配阈值（默认0.5）
        conf_thres: 置信度阈值（传入NMS）
        nms_iou: NMS的IoU阈值
        device: torch.device
    返回:
        metrics: dict，包含 ap, map50, precision, recall, f1, confusion_matrix
    """
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # 使用脚本目录作为基路径，避免工作目录变化导致的相对路径问题
    base_dir = os.path.dirname(os.path.abspath(__file__))
    anchors_path = os.path.join(base_dir, 'model_data', 'yolo_anchors.txt')

    anchors = None
    with open(anchors_path, encoding='utf-8') as f:
        anchors = f.readline()
    anchors = [float(x) for x in anchors.split(',')]
    anchors = np.array(anchors).reshape(-1, 2)

    anchors_mask = [[6, 7, 8], [3, 4, 5], [0, 1, 2]]
    bbox_util = DecodeBox(anchors, 8, (512, 512), anchors_mask)

    # 累计所有预测（用于PR曲线与AP）
    all_scores = []
    all_matches = []  # 1=TP, 0=FP，按全局置信度降序堆叠
    total_gt = 0

    # 用于单一阈值下的混淆矩阵统计
    TP_total, FP_total = 0, 0

    for rgb_image, ir_image, labels in tqdm(dataloader, total=len(dataloader)):
        rgb_image = rgb_image.to(device)
        ir_image = ir_image.to(device)

        gt_boxes = xywh_rel_to_xyxy_abs(labels, (512, 512))
        total_gt += len(gt_boxes)

        pred_boxes, scores = get_predictions(model, bbox_util, rgb_image, ir_image, conf_thres=conf_thres, nms_iou=nms_iou)

        # 若无预测
        if pred_boxes.shape[0] == 0:
            continue  # 所有GT在最后会变成FN统计

        # 匹配：对当前图像内，按 score 降序逐一匹配GT（每个GT最多匹配一次）
        order = np.argsort(-scores)
        pred_boxes = pred_boxes[order]
        scores = scores[order]

        ious = iou_matrix(pred_boxes, gt_boxes)
        gt_matched = set()

        for k in range(pred_boxes.shape[0]):
            # 默认该预测为FP
            assigned = False
            if len(gt_boxes) > 0:
                iou_row = ious[k]
                j = int(np.argmax(iou_row))
                if iou_row[j] >= iou_th and j not in gt_matched:
                    assigned = True
                    gt_matched.add(j)

            if assigned:
                all_scores.append(float(scores[k]))
                all_matches.append(1)
                TP_total += 1
            else:
                all_scores.append(float(scores[k]))
                all_matches.append(0)
                FP_total += 1

    # 计算 FN（在所选阈值下）
    FN_total = max(0, total_gt - TP_total)
    TN_total = 0  # 检测任务中“背景为负样本”的TN不可量化，这里置0以形成2x2矩阵

    # 计算 PR 曲线与 AP（全局排序）
    if len(all_scores) == 0:
        precision_curve = np.array([0.0], dtype=np.float32)
        recall_curve = np.array([0.0], dtype=np.float32)
        ap = 0.0
    else:
        order_global = np.argsort(-np.array(all_scores))
        matches_sorted = np.array(all_matches)[order_global]

        tp_cum = np.cumsum(matches_sorted)
        fp_cum = np.cumsum(1 - matches_sorted)
        recall_curve = tp_cum / max(1, total_gt)
        precision_curve = tp_cum / np.maximum(1, tp_cum + fp_cum)
        ap = compute_ap(recall_curve, precision_curve)

    # 单一阈值下的 P/R/F1（使用通过NMS筛选后的预测）
    precision = TP_total / max(1, TP_total + FP_total)
    recall = TP_total / max(1, total_gt)
    f1 = (2 * precision * recall / max(1e-12, precision + recall)) if (precision + recall) > 0 else 0.0

    confusion = np.array([[TN_total, FP_total], [FN_total, TP_total]], dtype=np.int64)

    metrics = {
        'ap': float(ap),
        'map50': float(ap),  # 类无关 => mAP@0.5 即为 AP
        'precision': float(precision),
        'recall': float(recall),
        'f1': float(f1),
        'confusion_matrix': confusion,
        'precision_curve': precision_curve,
        'recall_curve': recall_curve,
        'total_gt': int(total_gt),
        'tp': int(TP_total),
        'fp': int(FP_total),
        'fn': int(FN_total),
    }
    return metrics


def main():
    """
    加载第73个权重，构建数据集并进行评估，打印各项指标。
    注意：本评估脚本是“类无关”的，只关心是否检测到目标。
    """
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # 使用脚本目录作为基路径，确保在不同工作目录下都能正确访问资源
    base_dir = os.path.dirname(os.path.abspath(__file__))

    # 确保datasets.py中相对路径(如 Path('VEDAI'))可用
    os.chdir(base_dir)

    # 数据变换与数据集
    transform = transforms.Compose([
        transforms.Resize((512, 512)),
        transforms.ToTensor(),
    ])
    eval_dataset = CustomFolderDataset_new('/mnt/sda/hyperyolo/output', train=False, transform=transform)
    eval_dataloader = DataLoader(
        eval_dataset,
        batch_size=1,
        shuffle=False,
        num_workers=0,  # Windows 环境更稳妥
        collate_fn=CustomFolderDataset_new.collate_fn,
    )

    # 构建模型并加载第73个权重
    anchors_mask = [[6, 7, 8], [3, 4, 5], [0, 1, 2]]
    num_classes = 8
    model = YoloBody(anchors_mask, num_classes).to(device)
    weights_path = os.path.join(base_dir, 'checkpoints_without_fpnsr', 'model_epoch_73.pth')
    state = torch.load(weights_path, map_location=device)
    model.load_state_dict(state)
    model.to(device)

    # 评估
    # 已移除初始的高阈值评估，统一在下方使用较低conf_thres与更宽NMS
    # metrics = evaluate_dataset(model, eval_dataloader, iou_th=0.5, conf_thres=0.5, nms_iou=0.3, device=device)
    # 降低NMS过滤阈值（conf_thres）以避免obj*cls过滤过严，这里我们后续仅使用obj作为score
    metrics = evaluate_dataset(model, eval_dataloader, iou_th=0.5, conf_thres=0.01, nms_iou=0.45, device=device)

    # 打印结果
    print('================= Class-agnostic Evaluation @IoU=0.5 =================')
    print(f"AP: {metrics['ap']:.4f}")
    print(f"mAP@0.5: {metrics['map50']:.4f}")
    print(f"Precision: {metrics['precision']:.4f}")
    print(f"Recall: {metrics['recall']:.4f}")
    print(f"F1: {metrics['f1']:.4f}")
    print(f"GT count: {metrics['total_gt']}  TP: {metrics['tp']}  FP: {metrics['fp']}  FN: {metrics['fn']}")
    print('Confusion Matrix [ [TN, FP], [FN, TP] ] (TN置0，仅统计可量化项):')
    print(metrics['confusion_matrix'])


if __name__ == '__main__':
    main()