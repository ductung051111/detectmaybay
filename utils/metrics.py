from typing import Tuple
import torch


def xywh_to_xyxy(box: torch.Tensor) -> torch.Tensor:
    # box: (..., 4) normalized [0,1]
    x, y, w, h = box.unbind(-1)
    x1 = (x - w / 2).clamp(0.0, 1.0)
    y1 = (y - h / 2).clamp(0.0, 1.0)
    x2 = (x + w / 2).clamp(0.0, 1.0)
    y2 = (y + h / 2).clamp(0.0, 1.0)
    return torch.stack([x1, y1, x2, y2], dim=-1)


def iou_xywh(box1: torch.Tensor, box2: torch.Tensor) -> torch.Tensor:
    # box1, box2: (..., 4) normalized xywh
    b1 = xywh_to_xyxy(box1)
    b2 = xywh_to_xyxy(box2)
    x1 = torch.max(b1[..., 0], b2[..., 0])
    y1 = torch.max(b1[..., 1], b2[..., 1])
    x2 = torch.min(b1[..., 2], b2[..., 2])
    y2 = torch.min(b1[..., 3], b2[..., 3])
    inter = (x2 - x1).clamp(min=0) * (y2 - y1).clamp(min=0)
    area1 = (b1[..., 2] - b1[..., 0]).clamp(min=0) * (b1[..., 3] - b1[..., 1]).clamp(min=0)
    area2 = (b2[..., 2] - b2[..., 0]).clamp(min=0) * (b2[..., 3] - b2[..., 1]).clamp(min=0)
    union = area1 + area2 - inter + 1e-6
    return inter / union


def giou_xywh(box1: torch.Tensor, box2: torch.Tensor) -> torch.Tensor:
    # Generalized IoU for normalized xywh boxes
    b1 = xywh_to_xyxy(box1)
    b2 = xywh_to_xyxy(box2)

    x1 = torch.max(b1[..., 0], b2[..., 0])
    y1 = torch.max(b1[..., 1], b2[..., 1])
    x2 = torch.min(b1[..., 2], b2[..., 2])
    y2 = torch.min(b1[..., 3], b2[..., 3])
    inter = (x2 - x1).clamp(min=0) * (y2 - y1).clamp(min=0)
    area1 = (b1[..., 2] - b1[..., 0]).clamp(min=0) * (b1[..., 3] - b1[..., 1]).clamp(min=0)
    area2 = (b2[..., 2] - b2[..., 0]).clamp(min=0) * (b2[..., 3] - b2[..., 1]).clamp(min=0)
    union = area1 + area2 - inter + 1e-6
    iou = inter / union

    # Smallest enclosing box
    cx1 = torch.min(b1[..., 0], b2[..., 0])
    cy1 = torch.min(b1[..., 1], b2[..., 1])
    cx2 = torch.max(b1[..., 2], b2[..., 2])
    cy2 = torch.max(b1[..., 3], b2[..., 3])
    c_area = (cx2 - cx1).clamp(min=0) * (cy2 - cy1).clamp(min=0) + 1e-6

    giou = iou - (c_area - union) / c_area
    return giou