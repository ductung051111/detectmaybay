from pathlib import Path
from typing import Tuple
import cv2


def draw_box_and_save(image_path: str, xyxy: Tuple[int, int, int, int], out_path: str, color=(0, 255, 0), thickness: int = 2) -> None:
    img = cv2.imread(image_path)
    if img is None:
        return
    x1, y1, x2, y2 = xyxy
    cv2.rectangle(img, (x1, y1), (x2, y2), color, thickness)
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(out_path, img)


def draw_gt_only(image_path: str, gt_xyxy: Tuple[int, int, int, int], out_path: str) -> None:
    """Chỉ vẽ ground truth bounding box màu xanh lá"""
    img = cv2.imread(image_path)
    if img is None:
        return
    
    # Vẽ ground truth màu xanh lá
    x1, y1, x2, y2 = gt_xyxy
    cv2.rectangle(img, (x1, y1), (x2, y2), (0, 255, 0), 3)
    cv2.putText(img, 'Airplane', (x1, y1-10), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)
    
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(out_path, img)


def draw_gt_vs_pred(image_path: str, gt_xyxy: Tuple[int, int, int, int], pred_xyxy: Tuple[int, int, int, int], out_path: str) -> None:
    """Vẽ ground truth vs prediction để so sánh"""
    img = cv2.imread(image_path)
    if img is None:
        return
    
    # Vẽ ground truth màu xanh lá
    x1, y1, x2, y2 = gt_xyxy
    cv2.rectangle(img, (x1, y1), (x2, y2), (0, 255, 0), 3)
    cv2.putText(img, 'GT', (x1, y1-10), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)
    
    # Vẽ prediction màu đỏ
    x1, y1, x2, y2 = pred_xyxy
    cv2.rectangle(img, (x1, y1), (x2, y2), (0, 0, 255), 3)
    cv2.putText(img, 'Pred', (x1, y1-10), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 2)
    
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(out_path, img)
