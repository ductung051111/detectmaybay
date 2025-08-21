from typing import Tuple
import numpy as np


def xywh_norm_to_xyxy_pixel(x: float, y: float, w: float, h: float, width: int, height: int) -> Tuple[int, int, int, int]:
    x1 = (x - w / 2.0) * width
    y1 = (y - h / 2.0) * height
    x2 = (x + w / 2.0) * width
    y2 = (y + h / 2.0) * height
    x1 = int(max(0, min(width - 1, x1)))
    y1 = int(max(0, min(height - 1, y1)))
    x2 = int(max(0, min(width - 1, x2)))
    y2 = int(max(0, min(height - 1, y2)))
    return x1, y1, x2, y2
